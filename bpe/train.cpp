// train.cpp — the BPE merge loop: naive (OpenMP), incremental (serial), or
// incremental_par (OpenMP for merges above a word-count threshold).
//
// usage: train <counts.tsv> <out_prefix> <num_merges>
//              <naive|incremental|incremental_par> [threshold]
//
// writes:
//   <out_prefix>.merges.tsv  rank  a  b          (the tokenizer itself)
//   <out_prefix>.vocab.tsv   id    escaped bytes
//   <out_prefix>.log.tsv     merge log: winner + two runners-up per merge
//
// Threads (naive, incremental_par): OMP_NUM_THREADS.
// threshold (incremental_par): minimum words in a merge to run it in parallel
// (default 1000, the optimum of the threshold sweep).
//
// The merge loops themselves live in bpe_train.hpp (shared with train_xw).
#include "bpe_train.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace bpe;

// ======================================================================= main

int main(int argc, char **argv) {
  const bool ok_args =
      (argc == 5 || argc == 6) &&
      (!std::strcmp(argv[4], "naive") || !std::strcmp(argv[4], "incremental") ||
       !std::strcmp(argv[4], "incremental_par"));

  if (!ok_args) {
    std::fprintf(stderr,
                 "usage: %s <counts.tsv> <out_prefix> <num_merges> "
                 "<naive|incremental|incremental_par> [threshold]\n",
                 argv[0]);
    return 1;
  }

  // Arguments.
  const std::string prefix = argv[2];
  const int num_merges = std::atoi(argv[3]);
  const std::string algo = argv[4];
  const size_t threshold =
      argc == 6 ? std::strtoull(argv[5], nullptr, 10) : 1000;

  // Load the counts file: one Word per line, split into bytes.
  const auto t0 = clk::now();
  std::vector<Word> words = words_from_counts(read_counts(argv[1]));
  const auto t1 = clk::now();
  std::fprintf(stderr, "loaded %zu words in %.2f s\n", words.size(),
               secs(t0, t1));

  // Run the chosen merge loop; it writes the merges and the log as it goes.
  Output out(prefix);
  const int done =
      algo == "naive" ? train_naive(words, num_merges, out)
      : algo == "incremental"
          ? train_incremental(words, num_merges, out)
          : train_incremental_par(words, num_merges, out, threshold);
  const auto t2 = clk::now();

  out.finish(prefix);

  // Fingerprint of the final splits (checked against the encoder, test 3).
  SplitChecksum sum;

  for (const Word &w : words)
    sum.add(w.syms, w.count);

  std::fprintf(stderr, "final splits: tokens %llu, checksum %016llx\n",
               static_cast<unsigned long long>(sum.tokens),
               static_cast<unsigned long long>(sum.hash));
  std::fprintf(stderr, "%s: %d merges in %.2f s  (vocab %zu)\n", algo.c_str(),
               done, secs(t1, t2), out.vocab.size());
  return 0;
}
