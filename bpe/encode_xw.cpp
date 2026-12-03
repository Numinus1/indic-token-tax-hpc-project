// encode_xw.cpp — applies a cross-word tokenizer (train_xw) to new text.
//
// usage: encode_xw <merges.tsv> <N> count|ids|check   < lines
//        encode_xw <merges.tsv> <N> checksum <chunks.counts.tsv>
//
// N = the number of stage-1 merges. A line is cut into spans: maximal runs
// of word units (chunk::is_word, the rule count_chunks uses, with no K
// limit), and every other unit on its own. Each word is encoded with the
// stage-1 merges only (cached); then all merges are applied across the span,
// lowest rank first. This reproduces training's order: stage-1 merges never
// span a word boundary and all rank below every stage-2 merge.
#include "chunk.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

using namespace bpe;

// A cross-word tokenizer: stage-1 merges per word, then all merges per span.
// Both tokenizers read the same file, so ranks and IDs agree.
struct XwTokenizer {
  Tokenizer stage1; // first N merges: never cross a word boundary
  Tokenizer full;   // all merges

  XwTokenizer(const char *path, size_t N) : stage1(path, N), full(path) {}

  // Encodes one span: each unit with stage 1 (cached), then the remaining
  // merges across the whole span. Appends the tokens to out.
  void encode_span(std::string_view span, std::vector<Sym> &out) {
    std::vector<Sym> s;

    for (size_t i = 0; i < span.size();) {
      const size_t end = pretok::unit_end(span, i);
      const auto &ids = stage1.encode_unit(span.substr(i, end - i));
      s.insert(s.end(), ids.begin(), ids.end());
      i = end;
    }

    full.apply_merges(s);
    out.insert(out.end(), s.begin(), s.end());
  }

  // Encodes one line: a run of words is one span; every other unit is a
  // span of its own.
  std::vector<Sym> encode_line(std::string_view line) {
    std::vector<Sym> out;
    size_t span_begin = 0;
    bool in_span = false;

    for (size_t i = 0; i < line.size();) {
      const size_t end = pretok::unit_end(line, i);

      // A word opens or extends the current span; anything else first flushes
      // the open span, then is encoded as a span of its own.
      if (chunk::is_word(line, i, end)) {
        if (!in_span) {
          span_begin = i;
          in_span = true;
        }
      } else {
        if (in_span) {
          encode_span(line.substr(span_begin, i - span_begin), out);
          in_span = false;
        }

        encode_span(line.substr(i, end - i), out);
      }

      i = end;
    }

    if (in_span)
      encode_span(line.substr(span_begin), out);

    return out;
  }
};

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s <merges.tsv> <N> count|ids|check < lines\n"
                 "       %s <merges.tsv> <N> checksum <chunks.counts.tsv>\n",
                 argv[0], argv[0]);
    return 1;
  }

  // Load stage 1 (first N merges) and the full tokenizer from the same file.
  const size_t N = std::strtoull(argv[2], nullptr, 10);
  XwTokenizer tok(argv[1], N);

  if (tok.stage1.rank.size() != N) {
    std::fprintf(stderr, "merges file has fewer than N = %zu merges\n", N);
    return 1;
  }

  const std::string mode = argv[3];

  // Modes as in encode.cpp. count: tokens per input line.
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
    // Encoding is lossless: decode(encode(line)) == line.
    size_t lines = 0, bad = 0;

    for_each_line([&](std::string_view line) {
      ++lines;

      if (tok.full.decode(tok.encode_line(line)) != line) {
        if (++bad <= 5)
          std::fprintf(stderr, "round-trip mismatch on line %zu\n", lines);
      }
    });

    std::printf("%zu lines, %zu round-trip mismatches\n", lines, bad);
    return bad ? 1 : 0;
  } else if (mode == "checksum" && argc == 5) {
    // Encode every chunk (in counts-file order) and fingerprint the splits,
    // exactly as train_xw does with its own entries.
    SplitChecksum sum;

    for (const auto &wc : read_counts(argv[4]))
      sum.add(tok.encode_line(wc.word), wc.count);

    std::printf("final splits: tokens %llu, checksum %016llx\n",
                static_cast<unsigned long long>(sum.tokens),
                static_cast<unsigned long long>(sum.hash));
  } else {
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 1;
  }

  return 0;
}
