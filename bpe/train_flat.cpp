// train_flat.cpp — incremental_par training with the hash map chosen at run
// time: std::unordered_map (as train) or flat::FlatMap (open addressing).
//
// usage: train_flat <counts.tsv> <out_prefix> <num_merges> <std|flat>
//                   [threshold=1000] [reserve_pairs=0]
//
// reserve_pairs pre-sizes the pair-count and index maps (0 = grow as
// needed). Output files and the final-splits fingerprint are the same as
// train's, so `train_flat … std`, `train_flat … flat` and `train …
// incremental_par` must all print the same checksum.
#include "bpe_train_t.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace bpe;

// std::unordered_map with the template shape <K, V, …> expected by
// train_incremental_par_t.
template <class K, class V, class... Rest>
using StdMap = std::unordered_map<K, V, Rest...>;

int main(int argc, char **argv) {
  const bool ok_args = argc >= 5 && argc <= 7 &&
                       (!std::strcmp(argv[4], "std") ||
                        !std::strcmp(argv[4], "flat"));

  if (!ok_args) {
    std::fprintf(stderr,
                 "usage: %s <counts.tsv> <out_prefix> <num_merges> "
                 "<std|flat> [threshold=1000] [reserve_pairs=0]\n",
                 argv[0]);
    return 1;
  }

  // Arguments.
  const std::string prefix = argv[2];
  const int num_merges = std::atoi(argv[3]);
  const std::string map = argv[4];
  const size_t threshold =
      argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 1000;
  const size_t reserve_pairs =
      argc > 6 ? std::strtoull(argv[6], nullptr, 10) : 0;

  // Load the counts file: one Word per line, split into bytes.
  const auto t0 = clk::now();
  std::vector<Word> words = words_from_counts(read_counts(argv[1]));
  const auto t1 = clk::now();
  std::fprintf(stderr, "loaded %zu words in %.2f s\n", words.size(),
               secs(t0, t1));

  // Run the templated loop with the chosen map type (both are compiled in).
  Output out(prefix);
  const int done =
      map == "flat"
          ? train_incremental_par_t<flat::FlatMap>(words, num_merges, out,
                                                   threshold, reserve_pairs)
          : train_incremental_par_t<StdMap>(words, num_merges, out, threshold,
                                            reserve_pairs);
  const auto t2 = clk::now();

  out.finish(prefix);

  // Fingerprint of the final splits (as train prints).
  SplitChecksum sum;

  for (const Word &w : words)
    sum.add(w.syms, w.count);

  std::fprintf(stderr, "final splits: tokens %llu, checksum %016llx\n",
               static_cast<unsigned long long>(sum.tokens),
               static_cast<unsigned long long>(sum.hash));
  std::fprintf(stderr, "incremental_par (%s map): %d merges in %.2f s\n",
               map.c_str(), done, secs(t1, t2));
  return 0;
}
