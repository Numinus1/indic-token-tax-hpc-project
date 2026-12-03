// tokenizer.hpp — a trained tokenizer (merges.tsv) that encodes text,
// shared by encode, train_xw (stage-1 splits of chunks) and encode_xw.
//
// Moved unchanged from encode.cpp, except that the merge loop of encode_unit
// is its own function, apply_merges, so it can run on any symbol sequence.
#pragma once

#include "bpe_core.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bpe {

// A trained tokenizer: merge ranks for encoding, the vocabulary for decoding.
struct Tokenizer {
  std::unordered_map<Pair, uint32_t> rank; // (a, b) → merge rank
  std::vector<std::string> vocab = initial_vocab();
  std::unordered_map<std::string, std::vector<Sym>> cache;

  // Loads the merges file; with max_merges, only its first max_merges merges
  // (e.g. stage 1 of a cross-word tokenizer).
  explicit Tokenizer(const char *path,
                     size_t max_merges = std::numeric_limits<size_t>::max()) {
    std::FILE *f = std::fopen(path, "rb");

    if (!f) {
      std::perror(path);
      std::exit(1);
    }

    // Each line "rank a b" merges tokens a and b into ID 256 + rank. Lines must
    // come in rank order, and a and b must already exist.
    unsigned m, a, b;

    while (rank.size() < max_merges &&
           std::fscanf(f, "%u\t%u\t%u\n", &m, &a, &b) == 3) {
      if (m != rank.size() || a >= vocab.size() || b >= vocab.size()) {
        std::fprintf(stderr, "malformed merges file at rank %u\n", m);
        std::exit(1);
      }

      rank[pack(a, b)] = m;
      vocab.push_back(vocab[a] + vocab[b]);
    }

    std::fclose(f);
  }

  // Repeatedly applies the lowest-ranked learned merge present in s until
  // none applies — equivalent to replaying the merges in rank order.
  void apply_merges(std::vector<Sym> &s) const {
    while (s.size() > 1) {
      uint32_t best = std::numeric_limits<uint32_t>::max();
      Pair best_pair = 0;

      // Find the adjacent pair with the lowest rank (the earliest-learned
      // merge).
      for (size_t i = 0; i + 1 < s.size(); ++i) {
        const auto it = rank.find(pack(s[i], s[i + 1]));

        if (it != rank.end() && it->second < best) {
          best = it->second;
          best_pair = it->first;
        }
      }

      if (best == std::numeric_limits<uint32_t>::max())
        break; // no learned merge applies

      // Apply it everywhere in s, left to right, then look again.
      merge_in_place(s, first(best_pair), second(best_pair), 256 + best);
    }
  }

  // Encodes one unit: start from its bytes, then repeatedly apply the
  // lowest-ranked merge present until none applies.
  const std::vector<Sym> &encode_unit(std::string_view unit) {
    const auto hit = cache.find(std::string(unit));

    if (hit != cache.end())
      return hit->second;

    std::vector<Sym> s(unit.begin(), unit.end());

    for (auto &x : s)
      x &= 0xFF; // bytes 0x00–0xFF, whatever the signedness of char

    apply_merges(s);

    return cache.emplace(std::string(unit), std::move(s)).first->second;
  }

  // Encodes one line of text: pre-tokenise, then encode each unit.
  std::vector<Sym> encode_line(std::string_view line) {
    std::vector<Sym> out;

    for (size_t i = 0; i < line.size();) {
      const size_t end = pretok::unit_end(line, i);
      const auto &ids = encode_unit(line.substr(i, end - i));
      out.insert(out.end(), ids.begin(), ids.end());
      i = end;
    }

    return out;
  }

  // Token IDs → the original bytes.
  std::string decode(const std::vector<Sym> &ids) const {
    std::string out;

    for (Sym id : ids)
      out += vocab[id];

    return out;
  }
};

} // namespace bpe
