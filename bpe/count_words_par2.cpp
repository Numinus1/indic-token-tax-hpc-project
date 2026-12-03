// count_words_par2.cpp — stage ①, OpenMP, using the same strategy as
// count_words_mpi so that threads and processes can be compared fairly.
// Output is byte-identical to count_words.
//
// usage: count_words_par2 <corpus.txt> <out.counts.tsv> [pieces]
// Threads: OMP_NUM_THREADS.
//
// Differences from count_words_par (v1):
//   - each thread counts into ONE map (v1: T shard maps, picked per
//     occurrence, i.e. an extra hash for every unit);
//   - words are assigned to owner threads per DISTINCT word, after counting;
//   - each owner sorts its own shard, and the writer merges T sorted lists
//     (v1: one serial sort of everything).
// Differences from count_words_mpi: nothing is packed or sent. Keys are
// string_views into the single shared mapping, valid in every thread.
#include "io.hpp"
#include "pretok.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <omp.h>
#include <queue>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

using Entry = std::pair<std::string_view, uint64_t>;
using Map = std::unordered_map<std::string_view, uint64_t>;

// The final order of the counts file (decision D8).
static bool comes_first(const Entry &a, const Entry &b) {
  return a.second != b.second ? a.second > b.second : a.first < b.first;
}

int main(int argc, char **argv) {
  if (argc < 3 || argc > 4) {
    std::fprintf(stderr, "usage: %s <corpus.txt> <out.counts.tsv> [pieces]\n",
                 argv[0]);
    return 1;
  }

  // Arguments, then map the file and cut it at line starts.
  const size_t pieces = argc == 4 ? std::strtoul(argv[3], nullptr, 10) : 256;
  const int T = omp_get_max_threads();

  const double t0 = omp_get_wtime();
  const MappedFile in(argv[1]);
  const std::string_view text = in.view();
  const std::vector<size_t> cuts = pretok::cut_points(text, pieces);
  const size_t P = cuts.size() - 1;

  // Data for the five phases (see the header).
  std::vector<Map> local(T); // phase 1: one per thread
  std::vector<std::vector<std::vector<Entry>>> bucket(
      T, std::vector<std::vector<Entry>>(T)); // phase 2: [from][owner]
  std::vector<std::vector<Entry>> shard(T);   // phases 3–4: per owner
  std::vector<double> busy(T, 0.0);
  std::vector<uint64_t> units(T, 0);
  double t1 = 0, t2 = 0, t3 = 0, t4 = 0;
  const std::hash<std::string_view> hasher;

  // One parallel region for phases 1-4; barriers separate the phases, and each
  // `single` records the time.
#pragma omp parallel
  {
    const int t = omp_get_thread_num();

    // ----------------------------------------------- phase 1: count
    Map &mine = local[t];
    mine.reserve(1 << 20);
    uint64_t u = 0;
    const double start = omp_get_wtime();

#pragma omp for schedule(dynamic, 1) nowait
    for (size_t p = 0; p < P; ++p) {
      for (size_t i = cuts[p]; i < cuts[p + 1];) {
        const size_t end = pretok::unit_end(text, i);
        ++mine[text.substr(i, end - i)];
        ++u;
        i = end;
      }
    }

    busy[t] = omp_get_wtime() - start;
    units[t] = u;

#pragma omp barrier
#pragma omp single
    t1 = omp_get_wtime();

    // ----------------------------------------------- phase 2: partition
    // Once per DISTINCT word in this thread's map (the MPI "pack" step,
    // without serialising: the views stay valid in every thread).
    for (const auto &[w, c] : mine)
      bucket[t][hasher(w) % T].push_back({w, c});

    mine = Map(); // free this thread's map

#pragma omp barrier
#pragma omp single
    t2 = omp_get_wtime();

    // ----------------------------------------------- phase 3: merge
    // Thread t owns shard t: add up every thread's bucket for it.
    size_t expected = 0;

    for (int from = 0; from < T; ++from)
      expected += bucket[from][t].size();

    Map owned;
    owned.reserve(expected);

    for (int from = 0; from < T; ++from) {
      for (const auto &[w, c] : bucket[from][t])
        owned[w] += c;

      std::vector<Entry>().swap(bucket[from][t]);
    }

#pragma omp barrier
#pragma omp single
    t3 = omp_get_wtime();

    // ----------------------------------------------- phase 4: sort
    shard[t].assign(owned.begin(), owned.end());
    owned = Map();
    std::sort(shard[t].begin(), shard[t].end(), comes_first);

#pragma omp barrier
#pragma omp single
    t4 = omp_get_wtime();
  }

  // ------------------------------------------------- phase 5: write
  // Merge the T sorted shards with a min-heap of their current heads.
  using Head = std::pair<Entry, int>;
  auto later = [](const Head &a, const Head &b) {
    return comes_first(b.first, a.first);
  };
  std::priority_queue<Head, std::vector<Head>, decltype(later)> heads(later);
  std::vector<size_t> pos(T, 0);
  size_t unique = 0;

  for (int k = 0; k < T; ++k) {
    unique += shard[k].size();

    if (!shard[k].empty())
      heads.push({shard[k][0], k});
  }

  std::FILE *f = std::fopen(argv[2], "wb");

  if (!f) {
    std::perror(argv[2]);
    return 1;
  }

  // Always write the best head among the T lists, then advance that list.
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

  // ------------------------------------------------- report
  uint64_t total = 0;

  for (uint64_t u : units)
    total += u;

  const auto [bmin, bmax] = std::minmax_element(busy.begin(), busy.end());

  std::fprintf(stderr,
               "threads %d | pieces %zu\n"
               "units      %llu\n"
               "unique     %zu\n"
               "count      %.2f s  (thread busy min %.2f s / max %.2f s)\n"
               "partition  %.2f s\n"
               "merge      %.2f s\n"
               "sort       %.2f s  (each thread sorts its shard)\n"
               "write      %.2f s  (merge %d sorted lists + write)\n"
               "total      %.2f s\n",
               T, P, static_cast<unsigned long long>(total), unique, t1 - t0,
               *bmin, *bmax, t2 - t1, t3 - t2, t4 - t3, t5 - t4, T, t5 - t0);
  return 0;
}
