// count_words_flat.cpp — serial count_words with the word map chosen at run
// time: std::unordered_map (as count_words) or flat::FlatMap.
//
// usage: count_words_flat <corpus.txt> <out.counts.tsv> <std|flat>
//                         [reserve=1048576]
//
// Output is identical to count_words' (same sort, same format), so the two
// files can be compared with cmp.
#include "flat_map.hpp"
#include "io.hpp"
#include "pretok.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

using Entry = std::pair<std::string_view, uint64_t>;

// Peak resident memory of this process, in MB (macOS reports bytes).
static double peak_rss_mb() {
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);

  return ru.ru_maxrss / 1e6;
}

// Counts every unit of text into a map of type Map (pre-sized for
// `reserve` keys) and returns the (unit, count) entries, unsorted.
template <class Map>
static std::vector<Entry> count_units(std::string_view text, size_t reserve,
                                      uint64_t &units) {
  Map counts;
  counts.reserve(reserve);

  for (size_t i = 0; i < text.size();) {
    const size_t end = pretok::unit_end(text, i);
    ++counts[text.substr(i, end - i)];
    ++units;
    i = end;
  }

  return std::vector<Entry>(counts.begin(), counts.end());
}

int main(int argc, char **argv) {
  const bool ok_args = (argc == 4 || argc == 5) &&
                       (!std::strcmp(argv[3], "std") ||
                        !std::strcmp(argv[3], "flat"));

  if (!ok_args) {
    std::fprintf(stderr,
                 "usage: %s <corpus.txt> <out.counts.tsv> <std|flat> "
                 "[reserve=1048576]\n",
                 argv[0]);
    return 1;
  }

  // Arguments: which map, and how many keys to pre-size it for.
  const std::string map = argv[3];
  const size_t reserve =
      argc == 5 ? std::strtoull(argv[4], nullptr, 10) : (1u << 20);

  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();

  // The whole corpus, memory-mapped (no copy).
  const MappedFile in(argv[1]);
  const std::string_view text = in.view();

  // Count with the chosen map. Both versions are compiled in; the choice is
  // made here, at run time.
  uint64_t units = 0;
  std::vector<Entry> sorted =
      map == "flat"
          ? count_units<flat::FlatMap<std::string_view, uint64_t>>(
                text, reserve, units)
          : count_units<std::unordered_map<std::string_view, uint64_t>>(
                text, reserve, units);

  const auto t1 = clk::now();

  // Deterministic order: most frequent first; ties by bytes.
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
               "map        %s (reserve %zu)\n"
               "input      %.1f MB\n"
               "units      %llu\n"
               "unique     %zu\n"
               "count pass %.2f s  (%.1f MB/s)  [includes copying the map "
               "out]\n"
               "sort+write %.2f s\n"
               "peak RSS   %.0f MB\n",
               map.c_str(), reserve, text.size() / 1e6,
               static_cast<unsigned long long>(units), sorted.size(),
               secs(t0, t1), text.size() / 1e6 / secs(t0, t1), secs(t1, t2),
               peak_rss_mb());

  return 0;
}
