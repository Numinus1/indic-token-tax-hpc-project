// count_words_flat.cpp — stage ①, OpenMP counting with the word map chosen at
// run time: std::unordered_map or flat::FlatMap (bpe/flat_map.hpp).
//
// usage: count_words_flat <corpus.txt> <out.counts.tsv> <std|flat>
//                         [reserve=1048576] [pieces=256]
// Threads: OMP_NUM_THREADS (1 = serial).
//
// Output is byte-identical to count_words, count_words_par, count_words_par2
// and count_words_mpi (same order, same format), so files compare with cmp.
//
// Strategy: exactly OpenMP v2's (count_words_par2.cpp), so the only thing that
// changes between `std` and `flat` is the hash map:
//   phase 1  count      each thread counts whole pieces of the corpus into ONE
//                       map of its own (one hash per occurrence);
//   phase 2  partition  each thread sends every DISTINCT word it saw to that
//                       word's owner thread, hash(word) % T (plain vectors);
//   phase 3  merge      owner t adds up everything sent to it into one map;
//   phase 4  sort       owner t sorts its shard (count desc, then bytes);
//   phase 5  write      one thread merges the T sorted shards into the file.
//
// The `reserve` argument sizes the maps before any word is inserted:
//   reserve > 0  "reserved once": every per-thread map in phase 1 is pre-sized
//                for `reserve` keys, and every owner map in phase 3 for the
//                exact number of entries it will receive. A big enough
//                reserve means no map ever grows.
//   reserve = 0  "grows as needed": every map starts small (16 slots for the
//                flat map) and doubles whenever it passes 3/4 full; each
//                doubling re-inserts everything already in it.
// The report counts how many times the flat maps grew, so a run can confirm
// that a reserve was big enough.
//
// History: until 5 Dec 2026 this file was a serial copy of count_words with
// the same map switch (the 17.03 s flat result). OMP_NUM_THREADS=1 runs the
// same counting loop, plus the (cheap) partition and merge of one shard.
#include "flat_map.hpp"
#include "io.hpp"
#include "pretok.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <omp.h>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// One (unit, count) pair. The unit is a view into the memory-mapped corpus:
// no word is ever copied, and the view stays valid in every thread.
using Entry = std::pair<std::string_view, uint64_t>;

// The two maps being compared. Both map a word (a view) to its count.
using StdMap = std::unordered_map<std::string_view, uint64_t>;
using FlatMap = flat::FlatMap<std::string_view, uint64_t>;

// The final order of the counts file (decision D8): most frequent first, ties
// broken by the word's bytes, so every counter writes the same file.
static bool comes_first(const Entry &a, const Entry &b) {
  return a.second != b.second ? a.second > b.second : a.first < b.first;
}

// Peak resident memory of this process in MB. macOS reports ru_maxrss in
// bytes, Linux in kilobytes.
static double peak_rss_mb() {
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
  return ru.ru_maxrss / 1e6;
#else
  return ru.ru_maxrss / 1e3;
#endif
}

// How many times a map doubled its table. Only the flat map keeps count;
// std::unordered_map does not expose it, so it reports 0.
static size_t grows_of(const FlatMap &m) { return m.grows(); }
static size_t grows_of(const StdMap &) { return 0; }

// Everything the run measured, for the report at the end.
struct Report {
  int threads = 0;
  size_t pieces = 0;
  uint64_t units = 0;           // unit occurrences counted
  size_t unique = 0;            // distinct units written
  double busy_min = 0, busy_max = 0; // fastest / slowest thread in phase 1
  double t_count = 0, t_partition = 0, t_merge = 0, t_sort = 0, t_write = 0;
  size_t grows_count = 0;       // doublings of the phase-1 maps, all threads
  size_t grows_merge = 0;       // doublings of the phase-3 owner maps
};

// Phases 1 to 5 for one map type. Map is StdMap or FlatMap; the code is
// identical for both, so any difference in time comes from the map alone.
// Returns false if the output file cannot be opened.
template <class Map>
static bool count_and_write(std::string_view text,
                            const std::vector<size_t> &cuts, size_t reserve,
                            const char *out_path, double t0, Report &r) {
  const int T = omp_get_max_threads(); // team size, from OMP_NUM_THREADS
  const size_t P = cuts.size() - 1;    // number of pieces
  const bool grow = reserve == 0;      // the "grows as needed" variant

  // Data for the phases, shared by all threads. Each thread touches only its
  // own slots, so no locks are needed.
  std::vector<Map> local(T); // phase 1: one counting map per thread
  std::vector<std::vector<std::vector<Entry>>> bucket(
      T, std::vector<std::vector<Entry>>(T)); // phase 2: bucket[from][owner]
  std::vector<std::vector<Entry>> shard(T);   // phases 3-4: owner t's shard
  std::vector<double> busy(T, 0.0);           // phase-1 time of each thread
  std::vector<uint64_t> units(T, 0);          // occurrences counted per thread
  std::vector<size_t> grew1(T, 0), grew3(T, 0); // map doublings per thread

  // The owner of a word is chosen with std::hash in both modes, so `std` and
  // `flat` runs split the words into exactly the same shards.
  const std::hash<std::string_view> owner_hash;

  // t0 is the program's start, so `count` includes mapping and cutting the
  // corpus, as in count_words_par2.
  double t1 = 0, t2 = 0, t3 = 0, t4 = 0;

  // One parallel region for phases 1-4: the threads start once. Barriers
  // separate the phases; after each barrier one thread (`single`) records the
  // time, and the implicit barrier at the end of `single` keeps the rest
  // waiting until it has.
#pragma omp parallel
  {
    const int t = omp_get_thread_num(); // counter in phases 1-2, owner in 3-4

    // ------------------------------------------------- phase 1: count
    // This thread's own map; `mine` is a reference, so no copy is made.
    Map &mine = local[t];

    // "Reserved once": size the table for `reserve` keys now, before any
    // insertion, so it never has to grow while counting. "Grows as needed":
    // leave it at its small default size.
    if (!grow)
      mine.reserve(reserve);

    uint64_t u = 0;
    const double start = omp_get_wtime();

    // Hand out the pieces one at a time to whichever thread is free
    // (dynamic, 1). nowait drops the loop's own barrier; the explicit barrier
    // below replaces it once the timings are stored.
#pragma omp for schedule(dynamic, 1) nowait
    for (size_t p = 0; p < P; ++p) {
      for (size_t i = cuts[p]; i < cuts[p + 1];) {
        // The unit that starts at i ends at `end` (pretok.hpp's rule).
        const size_t end = pretok::unit_end(text, i);
        ++mine[text.substr(i, end - i)]; // the only hash per occurrence
        ++u;
        i = end;
      }
    }

    busy[t] = omp_get_wtime() - start;
    units[t] = u;
    grew1[t] = grows_of(mine);

    // Nobody partitions until every thread has finished counting.
#pragma omp barrier
#pragma omp single
    t1 = omp_get_wtime();

    // ------------------------------------------------- phase 2: partition
    // Once per DISTINCT word in this thread's map: append it to the bucket of
    // its owner. Appending to a vector needs no hashing into a map.
    for (const auto &[w, c] : mine)
      bucket[t][owner_hash(w) % T].push_back({w, c});

    mine = Map(); // free this thread's counting map

    // No owner reads a bucket until every bucket is complete.
#pragma omp barrier
#pragma omp single
    t2 = omp_get_wtime();

    // ------------------------------------------------- phase 3: merge
    // Thread t owns shard t: add up column t of the bucket grid, i.e. what
    // every thread sent to t. The number of entries arriving is known
    // exactly, so the reserved variant sizes the owner map for it once.
    size_t expected = 0;

    for (int from = 0; from < T; ++from)
      expected += bucket[from][t].size();

    Map owned;

    if (!grow)
      owned.reserve(expected);

    for (int from = 0; from < T; ++from) {
      for (const auto &[w, c] : bucket[from][t])
        owned[w] += c; // one hash per arriving entry

      std::vector<Entry>().swap(bucket[from][t]); // free this bucket now
    }

    grew3[t] = grows_of(owned);

#pragma omp barrier
#pragma omp single
    t3 = omp_get_wtime();

    // ------------------------------------------------- phase 4: sort
    // Every owner sorts its own shard, all at the same time.
    shard[t].assign(owned.begin(), owned.end());
    owned = Map(); // free the owner map
    std::sort(shard[t].begin(), shard[t].end(), comes_first);

#pragma omp barrier
#pragma omp single
    t4 = omp_get_wtime();
  } // end of the parallel region (implicit barrier)

  // --------------------------------------------------- phase 5: write
  // One thread merges the T sorted shards. A min-heap holds the current head
  // (best unwritten entry) of each shard, tagged with its shard number.
  using Head = std::pair<Entry, int>;
  auto later = [](const Head &a, const Head &b) {
    return comes_first(b.first, a.first); // the heap's top is the best entry
  };
  std::priority_queue<Head, std::vector<Head>, decltype(later)> heads(later);
  std::vector<size_t> pos(T, 0); // next unread position in each shard
  size_t unique = 0;

  for (int k = 0; k < T; ++k) {
    unique += shard[k].size();

    if (!shard[k].empty())
      heads.push({shard[k][0], k}); // seed with each shard's first entry
  }

  std::FILE *f = std::fopen(out_path, "wb");

  if (!f) {
    std::perror(out_path);
    return false;
  }

  // Write the best head of all T lists, then advance that list.
  while (!heads.empty()) {
    const auto [e, k] = heads.top();
    heads.pop();
    std::fprintf(f, "%llu\t%s\n", static_cast<unsigned long long>(e.second),
                 escape(e.first).c_str());

    if (++pos[k] < shard[k].size())
      heads.push({shard[k][pos[k]], k});
  }

  std::fclose(f);
  const double t5 = omp_get_wtime();

  // --------------------------------------------------- fill in the report
  r.threads = T;
  r.pieces = P;
  r.unique = unique;

  for (int k = 0; k < T; ++k) {
    r.units += units[k];
    r.grows_count += grew1[k];
    r.grows_merge += grew3[k];
  }

  const auto [bmin, bmax] = std::minmax_element(busy.begin(), busy.end());
  r.busy_min = *bmin;
  r.busy_max = *bmax;
  r.t_count = t1 - t0;
  r.t_partition = t2 - t1;
  r.t_merge = t3 - t2;
  r.t_sort = t4 - t3;
  r.t_write = t5 - t4;
  return true;
}

int main(int argc, char **argv) {
  // Arguments: corpus, output, which map, then the optional reserve and
  // number of pieces.
  const bool ok_args = argc >= 4 && argc <= 6 &&
                       (!std::strcmp(argv[3], "std") ||
                        !std::strcmp(argv[3], "flat"));

  if (!ok_args) {
    std::fprintf(stderr,
                 "usage: %s <corpus.txt> <out.counts.tsv> <std|flat> "
                 "[reserve=1048576, 0 = grow as needed] [pieces=256]\n"
                 "threads: OMP_NUM_THREADS\n",
                 argv[0]);
    return 1;
  }

  const std::string map = argv[3];
  const size_t reserve =
      argc >= 5 ? std::strtoull(argv[4], nullptr, 10) : (size_t{1} << 20);
  const size_t pieces = argc >= 6 ? std::strtoull(argv[5], nullptr, 10) : 256;

  // Map the whole corpus (no copy) and cut it into pieces just after
  // newlines, so every piece splits into exactly the units a serial pass
  // would find.
  const double t_start = omp_get_wtime();
  const MappedFile in(argv[1]);
  const std::string_view text = in.view();
  const std::vector<size_t> cuts = pretok::cut_points(text, pieces);

  // Run the five phases with the chosen map. Both versions are compiled in;
  // the choice is made here, at run time.
  Report r;
  const bool ok =
      map == "flat"
          ? count_and_write<FlatMap>(text, cuts, reserve, argv[2], t_start, r)
          : count_and_write<StdMap>(text, cuts, reserve, argv[2], t_start, r);

  if (!ok)
    return 1;

  const double total = omp_get_wtime() - t_start;

  // Report on stderr; the phase lines match count_words_par2's, so the
  // existing benchmark notes can be compared line by line.
  std::fprintf(stderr,
               "map        %s | reserve %zu (%s)\n"
               "threads %d | pieces %zu\n"
               "units      %llu\n"
               "unique     %zu\n"
               "count      %.2f s  (thread busy min %.2f s / max %.2f s)\n"
               "partition  %.2f s\n"
               "merge      %.2f s\n"
               "sort       %.2f s  (each thread sorts its shard)\n"
               "write      %.2f s  (merge %d sorted lists + write)\n"
               "total      %.2f s\n"
               "map grows  count %zu | merge %zu  (flat map only)\n"
               "peak RSS   %.0f MB\n",
               map.c_str(), reserve,
               reserve ? "reserved once" : "grows as needed", r.threads,
               r.pieces, static_cast<unsigned long long>(r.units), r.unique,
               r.t_count, r.busy_min, r.busy_max, r.t_partition, r.t_merge,
               r.t_sort, r.t_write, r.threads, total, r.grows_count,
               r.grows_merge, peak_rss_mb());
  return 0;
}
