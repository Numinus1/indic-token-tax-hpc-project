// bpe_train.hpp — the BPE merge loops and their output, shared by train
// (ordinary BPE) and train_xw (cross-word stage 2).
//
//   train_naive            recount all pairs every merge (OpenMP)
//   train_incremental      persistent pair counts + lazy index + lazy heap
//   train_incremental_par  as incremental, OpenMP for merges above a
//                          word-count threshold
//
// Moved unchanged from train.cpp, except that Output can start at a given
// rank with a given vocabulary.
#pragma once

#include "bpe_core.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#else
// Serial fallback when compiled without OpenMP.
inline int omp_get_max_threads() { return 1; }
inline int omp_get_thread_num() { return 0; }
#endif

namespace bpe {

using clk = std::chrono::steady_clock;

// Seconds between two time points.
inline double secs(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

// ===================================================================== output

// Owns the vocabulary and the three output files. record() is the only place
// a merge is committed, so all loops log and number merges identically.
//
// first_rank and vocab let a run continue an earlier one (cross-word stage 2
// starts at rank N with the N stage-1 tokens already in the vocabulary). The
// defaults give an ordinary run from rank 0.
struct Output {
  std::vector<std::string> vocab;
  int first_rank; // rank of this run's first merge
  std::FILE *merges;
  std::FILE *log;

  explicit Output(const std::string &prefix, int first_rank_ = 0,
                  std::vector<std::string> vocab_ = initial_vocab())
      : vocab(std::move(vocab_)), first_rank(first_rank_) {
    // The vocabulary must hold exactly the 256 bytes plus the earlier merges.
    if (vocab.size() != static_cast<size_t>(256 + first_rank)) {
      std::fprintf(stderr, "Output: vocab size %zu != 256 + first_rank %d\n",
                   vocab.size(), first_rank);
      std::exit(1);
    }

    // Open the merges and log files; write the log's header line.
    merges = std::fopen((prefix + ".merges.tsv").c_str(), "wb");
    log = std::fopen((prefix + ".log.tsv").c_str(), "wb");

    if (!merges || !log) {
      std::perror(prefix.c_str());
      std::exit(1);
    }

    std::fprintf(log, "rank\ta\tb\tid\tcount\ttoken\t"
                      "r2_pair\tr2_count\tr2_token\t"
                      "r3_pair\tr3_count\tr3_token\n");
  }

  // The bytes a pair would merge into.
  std::string text(Pair p) const { return vocab[first(p)] + vocab[second(p)]; }

  // Commits this run's merge m (the winner is top.c[0]): writes it to the
  // merges file and the log under rank first_rank + m, extends the
  // vocabulary, and returns the new ID 0x100 + first_rank + m.
  Sym record(int m, const Top3 &top) {
    const Pair best = top.c[0].pair;
    const int rank = first_rank + m;
    const Sym id = static_cast<Sym>(256 + rank);

    std::fprintf(merges, "%d\t%u\t%u\n", rank, first(best), second(best));

    std::fprintf(log, "%d\t%u\t%u\t%u\t%llu\t%s", rank, first(best),
                 second(best), id,
                 static_cast<unsigned long long>(top.c[0].count),
                 render(text(best)).c_str());

    // Runners-up (or "-" if fewer than three candidates exist).
    for (int i = 1; i < 3; ++i) {
      if (i < top.n) {
        const Cand &r = top.c[i];
        std::fprintf(log, "\t%u,%u\t%llu\t%s", first(r.pair), second(r.pair),
                     static_cast<unsigned long long>(r.count),
                     render(text(r.pair)).c_str());
      } else {
        std::fprintf(log, "\t-\t-\t-");
      }
    }

    std::fputc('\n', log);
    vocab.push_back(text(best));
    return id;
  }

  // Closes the merge files and writes the final vocabulary.
  void finish(const std::string &prefix) {
    std::fclose(merges);
    std::fclose(log);

    std::FILE *v = std::fopen((prefix + ".vocab.tsv").c_str(), "wb");

    for (size_t i = 0; i < vocab.size(); ++i)
      std::fprintf(v, "%zu\t%s\n", i, escape(vocab[i]).c_str());

    std::fclose(v);
  }
};

// ============================================================ naive (§3c)

// Every merge: ① count all pairs in all words (OpenMP, one map per thread),
// fold the thread maps together, ② pick the top 3, ③ apply the merge to all
// words (OpenMP). Returns the number of merges made.
inline int train_naive(std::vector<Word> &words, int num_merges, Output &out) {
  const int T = omp_get_max_threads();
  std::vector<std::unordered_map<Pair, uint64_t>> local(T); // reused
  double t_count = 0, t_reduce = 0, t_pick = 0, t_apply = 0;
  int m = 0;

  for (; m < num_merges; ++m) {
    const auto t0 = clk::now();

    // ① count: each thread writes only to its own map (no shared writes).
#pragma omp parallel
    {
      auto &L = local[omp_get_thread_num()];
      L.clear();

#pragma omp for schedule(dynamic, 4096)
      for (size_t w = 0; w < words.size(); ++w) {
        const auto &s = words[w].syms;
        const uint64_t c = words[w].count;

        for (size_t i = 0; i + 1 < s.size(); ++i)
          L[pack(s[i], s[i + 1])] += c;
      }
    }

    const auto t1 = clk::now();

    // Reduction: fold the thread maps into map 0 (serial).
    auto &G = local[0];

    for (int t = 1; t < T; ++t) {
      for (const auto &[p, c] : local[t])
        G[p] += c;
    }

    const auto t2 = clk::now();

    // ② pick: one scan, top 3 by the total order (map order is irrelevant).
    Top3 top;

    for (const auto &[p, c] : G)
      top.offer({p, c});

    const auto t3 = clk::now();

    if (top.n == 0)
      break; // every word is a single token: nothing left to merge

    const Sym id = out.record(m, top);
    const Sym a = first(top.c[0].pair);
    const Sym b = second(top.c[0].pair);

    // ③ apply: each thread rewrites only its own words.
#pragma omp parallel for schedule(dynamic, 4096)
    for (size_t w = 0; w < words.size(); ++w)
      merge_in_place(words[w].syms, a, b, id);

    const auto t4 = clk::now();
    t_count += secs(t0, t1);
    t_reduce += secs(t1, t2);
    t_pick += secs(t2, t3);
    t_apply += secs(t3, t4);

    if ((m + 1) % 1000 == 0)
      std::fprintf(stderr, "  merge %d\n", m + 1);
  }

  std::fprintf(stderr,
               "naive phases: count %.2f s | reduce %.2f s | pick %.2f s | "
               "apply %.2f s  (threads=%d)\n",
               t_count, t_reduce, t_pick, t_apply, T);
  return m;
}

// ====================================================== incremental (§3d)

// Builds ① pair counts and ② a pair → words index once, plus ③ a max-heap
// with lazy deletion. Each merge then touches only the words that contain the
// winning pair. Returns the number of merges made.
inline int train_incremental(std::vector<Word> &words, int num_merges,
                             Output &out) {
  const auto t0 = clk::now();

  std::unordered_map<Pair, int64_t> counts;              // ① running tally
  std::unordered_map<Pair, std::vector<uint32_t>> index; // ② lazy index

  // Calls f on every adjacent pair of a word.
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

  // ③ leaderboard: the top is the best candidate by `better`.
  auto worse = [](const Cand &x, const Cand &y) { return better(y, x); };
  std::priority_queue<Cand, std::vector<Cand>, decltype(worse)> heap(worse);

  // Replaces the heap with one fresh entry per live pair (drops stale cards).
  auto rebuild_heap = [&] {
    std::vector<Cand> v;
    v.reserve(counts.size());

    for (const auto &[p, c] : counts)
      v.push_back({p, static_cast<uint64_t>(c)});

    heap = decltype(heap)(worse, std::move(v));
  };

  rebuild_heap();
  const auto t1 = clk::now();
  std::fprintf(stderr, "incremental build: %.2f s  (%zu pairs)\n", secs(t0, t1),
               counts.size());

  // Merge loop. Each iteration pops the best pair, updates only the words that
  // contain it, and posts fresh heap cards for pairs whose counts changed.
  double t_pop = 0, t_apply = 0, t_push = 0;
  size_t words_touched = 0, rebuilds = 0;
  std::vector<Pair> touched; // pairs whose count changed this merge
  int m = 0;

  for (; m < num_merges; ++m) {
    const auto a0 = clk::now();

    // Pop the top 3 valid, distinct entries; discard stale ones.
    Top3 top;

    while (top.n < 3 && !heap.empty()) {
      const Cand e = heap.top();
      heap.pop();

      const auto it = counts.find(e.pair);

      if (it == counts.end() || static_cast<uint64_t>(it->second) != e.count)
        continue; // stale card

      bool dup = false;

      for (int i = 0; i < top.n; ++i)
        dup |= (top.c[i].pair == e.pair);

      if (!dup)
        top.offer(e);
    }

    if (top.n == 0)
      break; // nothing left to merge

    for (int i = 1; i < top.n; ++i)
      heap.push(top.c[i]); // runners-up go back on the leaderboard

    const auto a1 = clk::now();

    const Pair best = top.c[0].pair;
    const Sym a = first(best);
    const Sym b = second(best);
    const Sym id = out.record(m, top);

    // Take the winner's index card, de-duplicated (line A).
    std::vector<uint32_t> ws = std::move(index[best]);
    index.erase(best);
    std::sort(ws.begin(), ws.end());
    ws.erase(std::unique(ws.begin(), ws.end()), ws.end());

    // Whole-word update: subtract every pair, merge, add every pair back.
    touched.clear();

    for (uint32_t wi : ws) {
      Word &w = words[wi];

      if (!contains(w.syms, a, b))
        continue; // line B: stale entry

      ++words_touched;
      const int64_t c = static_cast<int64_t>(w.count);

      for_each_pair(w.syms, [&](Pair p) {
        counts[p] -= c;
        touched.push_back(p);
      });

      merge_in_place(w.syms, a, b, id);

      for_each_pair(w.syms, [&](Pair p) {
        counts[p] += c;
        touched.push_back(p);
        index[p].push_back(wi);
      });
    }

    const auto a2 = clk::now();

    // Post a fresh card for every changed pair; forget pairs that vanished.
    std::sort(touched.begin(), touched.end());
    touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

    for (Pair p : touched) {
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

    const auto a3 = clk::now();
    t_pop += secs(a0, a1);
    t_apply += secs(a1, a2);
    t_push += secs(a2, a3);

    if ((m + 1) % 1000 == 0)
      std::fprintf(stderr, "  merge %d\n", m + 1);
  }

  std::fprintf(stderr,
               "incremental phases: pop %.2f s | apply %.2f s | push %.2f s  "
               "(words touched %zu, heap rebuilds %zu)\n",
               t_pop, t_apply, t_push, words_touched, rebuilds);
  return m;
}

// ================================================ parallel incremental (§3d)

// Same structures as train_incremental, but each merge's word updates run in
// parallel when the winner's index card holds at least `threshold` words
// (decision D16). Threads never write shared data: each records count deltas
// and new (pair, word) index entries locally; these are folded in serially
// after the merge (decision D17). Returns the number of merges made.
inline int train_incremental_par(std::vector<Word> &words, int num_merges,
                                 Output &out, size_t threshold) {
  const auto t0 = clk::now();
  const int T = omp_get_max_threads();

  std::unordered_map<Pair, int64_t> counts;              // ① running tally
  std::unordered_map<Pair, std::vector<uint32_t>> index; // ② lazy index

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
  std::vector<std::unordered_map<Pair, int64_t>> delta(T);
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
