// count_words_par.cpp — stage ①, parallel: pre-tokenise a corpus with OpenMP
// and write cached word counts. Output is byte-identical to count_words.
//
// usage: count_words_par <corpus.txt> <out.counts.tsv> [pieces]
// [static|dynamic]
//   pieces    number of pieces the text is cut into (default 256)
//   schedule  how pieces are handed to threads (default dynamic)
// Threads: OMP_NUM_THREADS.
//
// Phase 1 (count): each thread counts its pieces into T shard maps, one per
//                  owner thread, chosen by hash(unit) mod T.
// Phase 2 (fold):  thread s folds shard s from every thread into one map —
//                  all T folds run at once, and no two touch the same unit.
// Phase 3 (write): gather, sort (count desc, bytes asc), write.
#include "io.hpp"
#include "pretok.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <omp.h>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

using Map = std::unordered_map<std::string_view, uint64_t>;

int main(int argc, char **argv) {
  if (argc < 3 || argc > 5) {
    std::fprintf(stderr,
                 "usage: %s <corpus.txt> <out.counts.tsv> [pieces] "
                 "[static|dynamic]\n",
                 argv[0]);
    return 1;
  }

  // Arguments: number of pieces, and how they are scheduled.
  const size_t pieces = argc >= 4 ? std::strtoul(argv[3], nullptr, 10) : 256;
  const bool dynamic = argc < 5 || std::strcmp(argv[4], "static") != 0;
  const int T = omp_get_max_threads();

  // schedule(runtime) below reads this: static = contiguous blocks of pieces
  // per thread; dynamic = each free thread takes the next piece.
  omp_set_schedule(dynamic ? omp_sched_dynamic : omp_sched_static, 1);

  const double t0 = omp_get_wtime();
  const MappedFile in(argv[1]);
  const std::string_view text = in.view();
  const std::vector<size_t> cuts = pretok::cut_points(text, pieces);
  const size_t P = cuts.size() - 1;
  const double t1 = omp_get_wtime();

  // ---------------------------------------------------- phase 1: count
  // local[t][s]: units counted by thread t that belong to shard s.
  std::vector<std::vector<Map>> local(T, std::vector<Map>(T));
  std::vector<uint64_t> units(T, 0);
  std::vector<double> busy(T, 0.0);
  const std::hash<std::string_view> hasher;

#pragma omp parallel
  {
    const int t = omp_get_thread_num();
    // Each thread counts whole pieces into its own row of T shard maps.
    std::vector<Map> &mine = local[t];
    uint64_t u = 0;
    const double start = omp_get_wtime();

#pragma omp for schedule(runtime) nowait
    for (size_t p = 0; p < P; ++p) {
      for (size_t i = cuts[p]; i < cuts[p + 1];) {
        const size_t end = pretok::unit_end(text, i);
        const std::string_view unit = text.substr(i, end - i);
        ++mine[hasher(unit) % T][unit];
        ++u;
        i = end;
      }
    }

    // nowait: record this thread's finish time before waiting for the others
    busy[t] = omp_get_wtime() - start;
    units[t] = u;
  }

  const double t2 = omp_get_wtime();

  // ---------------------------------------------------- phase 2: fold
  std::vector<Map> shard(T);

#pragma omp parallel for schedule(dynamic, 1)
  for (int s = 0; s < T; ++s) {
    size_t expected = 0;

    for (int t = 0; t < T; ++t)
      expected += local[t][s].size();

    Map &g = shard[s];
    g.reserve(expected);

    for (int t = 0; t < T; ++t) {
      for (const auto &[k, c] : local[t][s])
        g[k] += c;

      Map().swap(local[t][s]); // free this thread-shard map now
    }
  }

  const double t3 = omp_get_wtime();

  // ---------------------------------------------------- phase 3: write
  size_t unique = 0;

  for (const Map &g : shard)
    unique += g.size();

  std::vector<std::pair<std::string_view, uint64_t>> sorted;
  sorted.reserve(unique);

  for (const Map &g : shard)
    sorted.insert(sorted.end(), g.begin(), g.end());

  std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
    return a.second != b.second ? a.second > b.second : a.first < b.first;
  });

  std::FILE *out = std::fopen(argv[2], "wb");

  if (!out) {
    std::perror(argv[2]);
    return 1;
  }

  for (const auto &[w, c] : sorted)
    std::fprintf(out, "%llu\t%s\n", static_cast<unsigned long long>(c),
                 escape(w).c_str());

  std::fclose(out);
  const double t4 = omp_get_wtime();

  // ---------------------------------------------------- report
  uint64_t total = 0;

  for (uint64_t u : units)
    total += u;

  const auto [bmin, bmax] = std::minmax_element(busy.begin(), busy.end());

  std::fprintf(stderr,
               "threads %d | pieces %zu | schedule %s\n"
               "input      %.1f MB\n"
               "units      %llu\n"
               "unique     %zu\n"
               "cut        %.3f s\n"
               "count      %.2f s  (%.1f MB/s)  thread busy min %.2f s / max "
               "%.2f s\n"
               "fold       %.2f s\n"
               "sort+write %.2f s\n"
               "total      %.2f s\n",
               T, P, dynamic ? "dynamic" : "static", text.size() / 1e6,
               static_cast<unsigned long long>(total), unique, t1 - t0, t2 - t1,
               text.size() / 1e6 / (t2 - t1), *bmin, *bmax, t3 - t2, t4 - t3,
               t4 - t0);

  std::fprintf(stderr, "per-thread busy (s):");

  for (int t = 0; t < T; ++t)
    std::fprintf(stderr, " %.2f", busy[t]);

  std::fprintf(stderr, "\n");
  return 0;
}
