// count_chunks.cpp — stage-2 input for cross-word merges: count chunks of up
// to K adjacent words.
//
// usage: count_chunks <corpus.txt> <out.counts.tsv> [K=3] [min_count=1]
//
// A chunk is a run of at most K consecutive word units (optional space +
// letters). Any other unit (punctuation, digits, newline, other whitespace)
// closes the open chunk and is counted as a chunk of its own. Chunks never
// overlap, so every unit occurrence lands in exactly one chunk, and pair
// counts inside chunks match the full text exactly.
//
// Output format and order match count_words, so read_counts and
// mix_counts.py work unchanged. Chunks with count < min_count are not
// written; the report shows how many occurrences that drops.
#include "chunk.hpp"
#include "io.hpp"
#include "pretok.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Peak resident memory of this process, in MB (macOS reports bytes).
static double peak_rss_mb() {
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);

  return ru.ru_maxrss / 1e6;
}

int main(int argc, char **argv) {
  if (argc < 3 || argc > 5) {
    std::fprintf(stderr,
                 "usage: %s <corpus.txt> <out.counts.tsv> [K=3] "
                 "[min_count=1]\n",
                 argv[0]);
    return 1;
  }

  // Arguments: K (max words per chunk) and min_count (drop rarer chunks).
  const int K = argc > 3 ? std::stoi(argv[3]) : 3;
  const uint64_t min_count = argc > 4 ? std::stoull(argv[4]) : 1;

  if (K < 1) {
    std::fprintf(stderr, "K must be >= 1\n");
    return 1;
  }

  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();

  // The whole corpus, memory-mapped (no copy).
  const MappedFile in(argv[1]);
  const std::string_view text = in.view();

  // Keys are string_views into the mapped file: a chunk's words are adjacent
  // in the text, so a chunk is one contiguous byte range.
  std::unordered_map<std::string_view, uint64_t> counts;
  counts.reserve(1 << 22);

  uint64_t units = 0;
  uint64_t chunks = 0;

  size_t chunk_begin = 0; // start of the open chunk
  int chunk_words = 0;    // words in the open chunk; 0 = no chunk open

  // Counts the open chunk [chunk_begin, end), if there is one, and closes it.
  auto close_chunk = [&](size_t end) {
    if (chunk_words == 0)
      return;

    ++counts[text.substr(chunk_begin, end - chunk_begin)];
    ++chunks;
    chunk_words = 0;
  };

  // One pass over the units: a word extends the open chunk; anything else
  // closes it and is counted on its own.
  for (size_t i = 0; i < text.size();) {
    const size_t end = pretok::unit_end(text, i);
    ++units;

    if (chunk::is_word(text, i, end)) {
      if (chunk_words == 0)
        chunk_begin = i;

      ++chunk_words;

      if (chunk_words == K)
        close_chunk(end);
    } else {
      // A non-word unit ends the open chunk and is a chunk of its own.
      close_chunk(i);
      ++counts[text.substr(i, end - i)];
      ++chunks;
    }

    i = end;
  }

  close_chunk(text.size());

  const auto t1 = clk::now();

  // Keep chunks with count >= min_count; total what is dropped.
  std::vector<std::pair<std::string_view, uint64_t>> sorted;
  uint64_t dropped_occ = 0;

  for (const auto &[w, c] : counts) {
    if (c >= min_count)
      sorted.emplace_back(w, c);
    else
      dropped_occ += c;
  }

  // Deterministic order: most frequent first; ties by bytes.
  std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
    return a.second != b.second ? a.second > b.second : a.first < b.first;
  });

  // Write the counts file: <count>\t<escaped chunk>\n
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
               "K          %d\n"
               "units      %llu\n"
               "chunks     %llu\n"
               "unique     %zu\n"
               "written    %zu  (min_count %llu; drops %.2f%% of chunk "
               "occurrences)\n"
               "count pass %.2f s  (%.1f MB/s)\n"
               "sort+write %.2f s\n"
               "peak RSS   %.0f MB\n",
               text.size() / 1e6, K, static_cast<unsigned long long>(units),
               static_cast<unsigned long long>(chunks), counts.size(),
               sorted.size(), static_cast<unsigned long long>(min_count),
               100.0 * dropped_occ / chunks, secs(t0, t1),
               text.size() / 1e6 / secs(t0, t1), secs(t1, t2), peak_rss_mb());

  return 0;
}
