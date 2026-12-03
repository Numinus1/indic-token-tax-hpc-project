// count_words.cpp — stage ①: pre-tokenise a corpus and write cached word
// counts.
//
// usage: count_words <corpus.txt> <out.counts.tsv>
//
// Output is sorted by (count desc, bytes asc), so the file — and every later
// stage that reads it — is identical on every machine (decision D8).
#include "io.hpp"
#include "pretok.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <unordered_map>
#include <utility>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <corpus.txt> <out.counts.tsv>\n", argv[0]);
    return 1;
  }

  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();

  // The whole corpus, memory-mapped (no copy).
  const MappedFile in(argv[1]);
  const std::string_view text = in.view();

  // Count every unit. Keys are string_views INTO the mapped file, so no
  // string is allocated per word; they stay valid while `in` is alive.
  std::unordered_map<std::string_view, uint64_t> counts;
  counts.reserve(1 << 20);
  uint64_t units = 0;

  for (size_t i = 0; i < text.size();) {
    const size_t end = pretok::unit_end(text, i);
    ++counts[text.substr(i, end - i)];
    ++units;
    i = end;
  }

  const auto t1 = clk::now();

  // Deterministic order: most frequent first; ties by bytes.
  std::vector<std::pair<std::string_view, uint64_t>> sorted(counts.begin(),
                                                            counts.end());

  std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
    return a.second != b.second ? a.second > b.second : a.first < b.first;
  });

  // Write the counts file: <count>\t<escaped word>\n
  std::FILE *out = std::fopen(argv[2], "wb");

  if (!out) {
    std::perror(argv[2]);
    return 1;
  }

  for (const auto &[w, c] : sorted)
    std::fprintf(out, "%llu\t%s\n", static_cast<unsigned long long>(c),
                 escape(w).c_str());

  std::fclose(out);
  const auto t2 = clk::now();

  // Report.
  auto secs = [](auto a, auto b) {
    return std::chrono::duration<double>(b - a).count();
  };

  std::fprintf(stderr,
               "input      %.1f MB\n"
               "units      %llu\n"
               "unique     %zu\n"
               "count pass %.2f s  (%.1f MB/s)\n"
               "sort+write %.2f s\n",
               text.size() / 1e6, static_cast<unsigned long long>(units),
               counts.size(), secs(t0, t1), text.size() / 1e6 / secs(t0, t1),
               secs(t1, t2));

  return 0;
}
