// bpe_train_t.hpp — train_incremental_par with the hash-map type as a
// template parameter, so std::unordered_map and flat::FlatMap can be compared
// in one binary (train_flat).
//
// GENERATED COPY of train_incremental_par in bpe_train.hpp (which is left
// unchanged): the only edits are the template header, `Map` in place of
// std::unordered_map (counts, index, per-thread deltas), and an optional
// reserve of counts and index. With Map = std::unordered_map it must
// reproduce train's final-splits checksum exactly.
#pragma once

#include "bpe_train.hpp"
#include "flat_map.hpp"

namespace bpe {

// Same structures as train_incremental, but each merge's word updates run in
// parallel when the winner's index card holds at least `threshold` words
// (decision D16). Threads never write shared data: each records count deltas
// and new (pair, word) index entries locally; these are folded in serially
// after the merge (decision D17). Returns the number of merges made.
template <template <class, class, class...> class Map>
inline int train_incremental_par_t(std::vector<Word> &words, int num_merges,
                                   Output &out, size_t threshold,
                                   size_t reserve_pairs) {
  const auto t0 = clk::now();
  const int T = omp_get_max_threads();

  Map<Pair, int64_t> counts;              // ① running tally
  Map<Pair, std::vector<uint32_t>> index; // ② lazy index

  // Pre-size the two long-lived maps (0 = start small and grow).
  counts.reserve(reserve_pairs);
  index.reserve(reserve_pairs);

  auto for_each_pair = [](const std::vector<Sym> &s, auto &&f) {
    for (size_t i = 0; i + 1 < s.size(); ++i)
      f(pack(s[i], s[i + 1]));
  };

  // Build: one pass over every word, adding each adjacent pair's count
  // (weighted by the word's count) and filing the word under that pair in the
  // index.
  for (uint32_t w = 0; w < words.size(); ++w) {
    for_each_pair(words[w].syms, [&](Pair p) {
      counts[p] += static_cast<int64_t>(words[w].count);
      index[p].push_back(w);
    });
  }

  auto worse = [](const Cand &x, const Cand &y) { return better(y, x); };
  std::priority_queue<Cand, std::vector<Cand>, decltype(worse)> heap(worse);

  auto rebuild_heap = [&] {
    std::vector<Cand> v;
    v.reserve(counts.size());

    for (const auto &[p, c] : counts)
      v.push_back({p, static_cast<uint64_t>(c)});

    heap = decltype(heap)(worse, std::move(v));
  };

  rebuild_heap();
  const auto t1 = clk::now();
  std::fprintf(stderr, "incremental_par build: %.2f s  (%zu pairs)\n",
               secs(t0, t1), counts.size());

  // Per-thread scratch, reused across merges.
  std::vector<Map<Pair, int64_t>> delta(T);
  std::vector<std::vector<std::pair<Pair, uint32_t>>> adds(T);
  std::vector<size_t> touched_by(T, 0);
  std::vector<Pair> changed;

  // Merge loop: pop the best pair, de-duplicate its word list, apply (in
  // parallel if large), fold the threads' deltas, push fresh heap cards.
  double t_pop = 0, t_dedupe = 0, t_apply = 0, t_fold = 0, t_push = 0;
  size_t words_touched = 0, rebuilds = 0, parallel_merges = 0;
  int m = 0;

  for (; m < num_merges; ++m) {
    const auto a0 = clk::now();

    // Pop the top 3 valid, distinct entries (identical to the serial loop).
    Top3 top;

    while (top.n < 3 && !heap.empty()) {
      const Cand e = heap.top();
      heap.pop();

      const auto it = counts.find(e.pair);

      if (it == counts.end() || static_cast<uint64_t>(it->second) != e.count)
        continue;

      bool dup = false;

      for (int i = 0; i < top.n; ++i)
        dup |= (top.c[i].pair == e.pair);

      if (!dup)
        top.offer(e);
    }

    if (top.n == 0)
      break;

    for (int i = 1; i < top.n; ++i)
      heap.push(top.c[i]);

    const Pair best = top.c[0].pair;
    const Sym a = first(best);
    const Sym b = second(best);
    const Sym id = out.record(m, top);
    const auto a1 = clk::now();

    // Line A — required here: a duplicate word index could otherwise be
    // given to two threads, which would rewrite the same word concurrently.
    std::vector<uint32_t> ws = std::move(index[best]);
    index.erase(best);
    std::sort(ws.begin(), ws.end());
    ws.erase(std::unique(ws.begin(), ws.end()), ws.end());
    const auto a2 = clk::now();

    // Apply: in parallel only if this merge has enough words (D16).
    const bool parallel = ws.size() >= threshold && T > 1;
    int used = 1;

    // Each thread rewrites a share of the words: subtract the word's old pairs,
    // merge, add its new pairs, all into its own delta map D (no shared
    // writes).
#pragma omp parallel if (parallel)
    {
      const int t = omp_get_thread_num();

#pragma omp single
      used = omp_get_num_threads();

      auto &D = delta[t];
      auto &A = adds[t];
      size_t touched = 0;
      D.clear();
      A.clear();

#pragma omp for schedule(dynamic, 1024)
      for (size_t k = 0; k < ws.size(); ++k) {
        Word &w = words[ws[k]];

        if (!contains(w.syms, a, b))
          continue; // line B: stale entry

        ++touched;
        const int64_t c = static_cast<int64_t>(w.count);

        for_each_pair(w.syms, [&](Pair p) { D[p] -= c; });

        merge_in_place(w.syms, a, b, id);

        for_each_pair(w.syms, [&](Pair p) {
          D[p] += c;

          // Only pairs containing the new ID are new to this word; every
          // other pair was already in the word, so it is already indexed.
          if (first(p) == id || second(p) == id)
            A.push_back({p, ws[k]});
        });
      }

      touched_by[t] = touched;
    }

    if (parallel)
      ++parallel_merges;

    const auto a3 = clk::now();

    // Fold: apply every thread's deltas and index additions (serial).
    changed.clear();

    for (int t = 0; t < used; ++t) {
      words_touched += touched_by[t];

      for (const auto &[p, d] : delta[t]) {
        if (d == 0)
          continue; // unchanged pairs cancel out

        counts[p] += d;
        changed.push_back(p);
      }

      for (const auto &[p, wi] : adds[t])
        index[p].push_back(wi);
    }

    const auto a4 = clk::now();

    // Post fresh cards only for pairs whose count actually changed.
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());

    for (Pair p : changed) {
      const auto it = counts.find(p);

      if (it == counts.end())
        continue;

      if (it->second == 0) {
        counts.erase(it);
        index.erase(p);
      } else {
        heap.push({p, static_cast<uint64_t>(it->second)});
      }
    }

    // Keep stale cards from growing without bound.
    if (heap.size() > 4 * counts.size() + 1'000'000) {
      rebuild_heap();
      ++rebuilds;
    }

    const auto a5 = clk::now();
    t_pop += secs(a0, a1);
    t_dedupe += secs(a1, a2);
    t_apply += secs(a2, a3);
    t_fold += secs(a3, a4);
    t_push += secs(a4, a5);

    if ((m + 1) % 1000 == 0)
      std::fprintf(stderr, "  merge %d\n", m + 1);
  }

  std::fprintf(stderr,
               "incremental_par phases: pop %.2f s | dedupe %.2f s | apply "
               "%.2f s | fold %.2f s | push %.2f s\n"
               "  (threads=%d, threshold=%zu, parallel merges %zu, words "
               "touched %zu, heap rebuilds %zu)\n",
               t_pop, t_dedupe, t_apply, t_fold, t_push, T, threshold,
               parallel_merges, words_touched, rebuilds);
  return m;
}

} // namespace bpe
