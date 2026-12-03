// train_xw.cpp — cross-word BPE, stage 2: continue a word-level tokenizer
// with merges that may join whole words across a space.
//
// usage: train_xw <stage1.merges.tsv> <out_prefix> <total_merges> <threshold>
//                 <chunks.counts.tsv>:<share> [<chunks.counts.tsv>:<share> ...]
//
// Stage 1 is the given merges file: N merges whose tokens never cross units.
// Each chunk (from count_chunks) is split into its units and each unit is
// encoded with the stage-1 merges. The same incremental_par loop as train
// then learns the remaining total_merges - N merges on these chunks, where a
// pair may now span two words.
//
// Several chunk files (one per language) are mixed at the given shares of
// chunk occurrences, by the same rule as mix_counts.py (smallest multiplier
// 1, counts rounded), but here, without building one merged table: a chunk
// present in several files simply appears several times. Pair counts are
// sums over all entries, so this gives the same merges as adding them first.
//
// Writes the same three files as train. <out_prefix>.merges.tsv holds all
// total_merges merges (stage 1 copied first), so it is a complete tokenizer;
// the log covers stage 2 only. Threads: OMP_NUM_THREADS.
#include "bpe_train.hpp"
#include "tokenizer.hpp"

#include <sys/types.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace bpe;

// One input: a chunk-counts file and its target share of chunk occurrences.
struct Input {
  std::string path;
  double share;
  uint64_t total = 0;       // sum of its counts
  uint64_t lines = 0;       // number of entries
  double mult = 1;          // count multiplier
  uint64_t contributed = 0; // sum of its scaled counts
};

// Streams a counts file once, recording the sum of its counts and its
// number of lines (nothing is kept in memory).
static void scan_counts(Input &in) {
  std::FILE *f = std::fopen(in.path.c_str(), "rb");

  if (!f) {
    std::perror(in.path.c_str());
    std::exit(1);
  }

  char *buf = nullptr;
  size_t cap = 0;
  ssize_t len;

  while ((len = ::getline(&buf, &cap, f)) > 0) {
    uint64_t c = 0;
    std::from_chars(buf, buf + len, c);
    in.total += c;
    ++in.lines;
  }

  std::free(buf);
  std::fclose(f);
}

// Total tokens over all chunks, each weighted by its count.
static uint64_t total_tokens(const std::vector<Word> &words) {
  uint64_t n = 0;

  for (const Word &w : words)
    n += w.syms.size() * w.count;

  return n;
}

// Copies every line of the stage-1 merges file into the output merges file,
// so the output starts with ranks 0 .. N-1.
static void copy_merges(const char *path, std::FILE *out) {
  std::FILE *in = std::fopen(path, "rb");

  if (!in) {
    std::perror(path);
    std::exit(1);
  }

  char buf[1 << 16];
  size_t n;

  while ((n = std::fread(buf, 1, sizeof buf, in)) > 0)
    std::fwrite(buf, 1, n, out);

  std::fclose(in);
}

int main(int argc, char **argv) {
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s <stage1.merges.tsv> <out_prefix> <total_merges> "
                 "<threshold> <chunks.tsv>:<share> [<chunks.tsv>:<share> "
                 "...]\n",
                 argv[0]);
    return 1;
  }

  // Arguments.
  const std::string prefix = argv[2];
  const int total = std::atoi(argv[3]);
  const size_t threshold = std::strtoull(argv[4], nullptr, 10);

  const auto t0 = clk::now();

  // Stage 1: the word-level merges.
  Tokenizer stage1(argv[1]);
  const int N = static_cast<int>(stage1.rank.size());

  if (total <= N) {
    std::fprintf(stderr, "total_merges %d must exceed stage-1 merges %d\n",
                 total, N);
    return 1;
  }

  // Inputs: path:share, shares normalised to sum to 1.
  std::vector<Input> inputs;
  double share_sum = 0;

  for (int a = 5; a < argc; ++a) {
    const std::string arg = argv[a];
    const size_t colon = arg.rfind(':');

    if (colon == std::string::npos) {
      std::fprintf(stderr, "expected <file>:<share>, got %s\n", argv[a]);
      return 1;
    }

    inputs.push_back({arg.substr(0, colon), std::stod(arg.substr(colon + 1))});
    share_sum += inputs.back().share;
  }

  // Multipliers as in mix_counts.py: k makes the smallest multiplier 1.
  double k = 0;
  uint64_t all_lines = 0;

  for (Input &in : inputs) {
    in.share /= share_sum;
    scan_counts(in);
    k = std::max(k, in.total / in.share);
    all_lines += in.lines;
  }

  for (Input &in : inputs)
    in.mult = k * in.share / in.total;

  // Starting point of stage 2: every chunk of every input, count scaled,
  // split by the stage-1 merges (encode_line encodes each unit, cached).
  std::vector<Word> words;
  words.reserve(all_lines);

  for (Input &in : inputs) {
    const std::vector<WordCount> counts = read_counts(in.path);

    for (const WordCount &wc : counts) {
      const uint64_t c = std::llround(wc.count * in.mult);
      words.push_back({stage1.encode_line(wc.word), c});
      in.contributed += c;
    }
  }

  decltype(stage1.cache)().swap(stage1.cache); // free the unit cache

  const auto t1 = clk::now();
  const uint64_t before = total_tokens(words);

  // Report the mix, as mix_counts.py does.
  uint64_t all_contributed = 0;

  for (const Input &in : inputs)
    all_contributed += in.contributed;

  std::fprintf(stderr, "%-40s %14s %10s %7s\n", "input", "chunks",
               "multiplier", "share");

  for (const Input &in : inputs)
    std::fprintf(stderr, "%-40s %14llu %10.3f %6.1f%%  (target %.1f%%)\n",
                 in.path.c_str(), static_cast<unsigned long long>(in.total),
                 in.mult, 100.0 * in.contributed / all_contributed,
                 100.0 * in.share);

  std::fprintf(stderr,
               "stage 1: %d merges; loaded + split %zu entries in %.2f s "
               "(%llu tokens)\n",
               N, words.size(), secs(t0, t1),
               static_cast<unsigned long long>(before));

  // Stage 2: the same loop, numbering merges from rank N.
  Output out(prefix, N, stage1.vocab);
  copy_merges(argv[1], out.merges);

  const int done = train_incremental_par(words, total - N, out, threshold);
  const auto t2 = clk::now();

  out.finish(prefix);

  // How many stage-2 tokens span a word boundary (a space after byte 0)?
  int cross = 0;

  for (size_t id = 256 + N; id < out.vocab.size(); ++id) {
    if (out.vocab[id].find(' ', 1) != std::string::npos)
      ++cross;
  }

  const uint64_t after = total_tokens(words);

  // Fingerprint of the final splits (as train prints).
  SplitChecksum sum;

  for (const Word &w : words)
    sum.add(w.syms, w.count);

  std::fprintf(stderr, "final splits: tokens %llu, checksum %016llx\n",
               static_cast<unsigned long long>(sum.tokens),
               static_cast<unsigned long long>(sum.hash));

  std::fprintf(stderr,
               "stage 2: %d merges in %.2f s (vocab %zu); %d cross-word "
               "tokens; tokens %llu -> %llu (%.1f%% fewer)\n",
               done, secs(t1, t2), out.vocab.size(), cross,
               static_cast<unsigned long long>(before),
               static_cast<unsigned long long>(after),
               100.0 * (before - after) / before);

  return 0;
}
