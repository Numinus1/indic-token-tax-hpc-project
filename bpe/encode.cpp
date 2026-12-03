// encode.cpp — applies a trained tokenizer (merges.tsv) to new text.
//
// usage: encode <merges.tsv> count              < lines   → tokens per line
//        encode <merges.tsv> ids                < lines   → token IDs per line
//        encode <merges.tsv> check              < lines   → round-trip test
//        encode <merges.tsv> checksum <counts.tsv>        → splits fingerprint
//
// Input text is split into units with the SAME pre-tokeniser as count_words
// (pretok.hpp), so there is one implementation of the splitting rule. Each
// unit is encoded by repeatedly merging the adjacent pair with the lowest
// merge rank — equivalent to replaying the merges in order (§3a). Encoded
// units are cached: the same unit always encodes the same way.
#include "tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

using namespace bpe;

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <merges.tsv> count|ids|check < lines\n"
                 "       %s <merges.tsv> checksum <counts.tsv>\n",
                 argv[0], argv[0]);
    return 1;
  }

  // Load the tokenizer, then dispatch on the mode.
  Tokenizer tok(argv[1]);
  const std::string mode = argv[2];

  // count: tokens per input line (what bench/fertility.py reads).
  if (mode == "count") {
    for_each_line([&](std::string_view line) {
      std::printf("%zu\n", tok.encode_line(line).size());
    });
  } else if (mode == "ids") {
    for_each_line([&](std::string_view line) {
      const auto ids = tok.encode_line(line);

      for (size_t k = 0; k < ids.size(); ++k)
        std::printf(k ? " %u" : "%u", ids[k]);

      std::printf("\n");
    });
  } else if (mode == "check") {
    // Test 2: encoding is lossless — decode(encode(line)) == line.
    size_t lines = 0, bad = 0;

    for_each_line([&](std::string_view line) {
      ++lines;

      if (tok.decode(tok.encode_line(line)) != line) {
        if (++bad <= 5)
          std::fprintf(stderr, "round-trip mismatch on line %zu\n", lines);
      }
    });

    std::printf("%zu lines, %zu round-trip mismatches\n", lines, bad);
    return bad ? 1 : 0;
  } else if (mode == "checksum" && argc == 4) {
    // Test 3: encode every training word (in counts-file order) and
    // fingerprint the splits, exactly as `train` does with its own words.
    SplitChecksum sum;

    for (const auto &wc : read_counts(argv[3]))
      sum.add(tok.encode_unit(wc.word), wc.count);

    std::printf("final splits: tokens %llu, checksum %016llx\n",
                static_cast<unsigned long long>(sum.tokens),
                static_cast<unsigned long long>(sum.hash));
  } else {
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 1;
  }

  return 0;
}
