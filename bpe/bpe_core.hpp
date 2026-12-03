// bpe_core.hpp — types and helpers shared by both merge loops.
//
// Anything that decides *what* gets merged (the merge rule, the ranking of
// candidates) lives here once, so the naive and incremental loops cannot
// disagree.
#pragma once

#include "io.hpp"
#include "pretok.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace bpe {

// A token ID: 0x00–0xFF are the raw bytes, 0x100 + m is the token created by
// merge m (decision D9).
using Sym = uint32_t;

// Two token IDs packed into one 64-bit key: (a << 32) | b.
using Pair = uint64_t;

// Packs (a, b) into one key. Widening a to 64 bits before the shift matters:
// shifting a 32-bit value by 32 is undefined behaviour.
inline Pair pack(Sym a, Sym b) { return (static_cast<Pair>(a) << 32) | b; }

// The left ID of a packed pair (high 32 bits).
inline Sym first(Pair p) { return static_cast<Sym>(p >> 32); }

// The right ID of a packed pair (low 32 bits).
inline Sym second(Pair p) { return static_cast<Sym>(p & 0xFFFFFFFFu); }

// One unique word: its current split into token IDs, and how often it occurs
// in the corpus (the count never changes).
struct Word {
  std::vector<Sym> syms;
  uint64_t count;
};

// A candidate merge: a pair and its corpus-wide count.
struct Cand {
  Pair pair;
  uint64_t count;
};

// Does x rank ahead of y? Higher count first; on a tie, the smaller pair key
// (decision D10). A total order: two different pairs are never equal.
inline bool better(const Cand &x, const Cand &y) {
  return x.count != y.count ? x.count > y.count : x.pair < y.pair;
}

// A three-place podium, kept sorted best-first. Each offer is O(1), so one
// scan over N candidates finds the top 3 in O(N) without sorting.
struct Top3 {
  std::array<Cand, 3> c{};
  int n = 0; // places filled (0–3)

  void offer(const Cand &x) {
    if (n < 3)
      c[n++] = x; // a free place: take it at the bottom
    else if (better(x, c[2]))
      c[2] = x; // beats third place: replace it
    else
      return; // not on the podium

    // Move the newcomer up past anyone it beats.
    for (int i = n - 1; i > 0 && better(c[i], c[i - 1]); --i)
      std::swap(c[i], c[i - 1]);
  }
};

// Turns the counts file into starting words: every word split into its
// bytes (IDs 0x00–0xFF). Words keep the file's order, so word indices are the
// same on every run.
inline std::vector<Word> words_from_counts(const std::vector<WordCount> &wc) {
  std::vector<Word> out;
  out.reserve(wc.size());

  for (const auto &x : wc) {
    Word w{{}, x.count};
    w.syms.reserve(x.word.size()); // words only shrink, so this is enough

    // unsigned char: plain char is signed on Apple Silicon, and byte 0xE0
    // would otherwise become the ID 0xFFFFFFE0.
    for (unsigned char ch : x.word)
      w.syms.push_back(ch);

    out.push_back(std::move(w));
  }

  return out;
}

// The starting vocabulary: ID i stands for the single byte i.
inline std::vector<std::string> initial_vocab() {
  std::vector<std::string> v(256);

  for (int i = 0; i < 256; ++i)
    v[i] = std::string(1, static_cast<char>(i));

  return v;
}

// Applies one merge to one word: every (a, b) becomes id, scanning left to
// right without overlaps (decision D11). Rewrites in place with a read index
// i and a write index out; out never overtakes i because merging only
// shrinks.
inline void merge_in_place(std::vector<Sym> &s, Sym a, Sym b, Sym id) {
  size_t out = 0;
  const size_t n = s.size();

  for (size_t i = 0; i < n; ++i) {
    if (i + 1 < n && s[i] == a && s[i + 1] == b) {
      s[out++] = id; // write the merged token
      ++i;           // and skip b
    } else {
      s[out++] = s[i]; // copy unchanged
    }
  }

  s.resize(out);
}

// Does the word still contain the pair (a, b)? Used by the incremental loop
// to skip stale index entries.
inline bool contains(const std::vector<Sym> &s, Sym a, Sym b) {
  for (size_t i = 0; i + 1 < s.size(); ++i) {
    if (s[i] == a && s[i + 1] == b)
      return true;
  }

  return false;
}

// Turns a token's bytes into readable text for the merge log: complete
// characters as text, space as ␣, newline/tab/CR escaped, and bytes that are
// not a complete character (or are control bytes) as <XX>. For people only:
// no training decision uses it.
inline std::string render(std::string_view t) {
  static const char *hex = "0123456789ABCDEF";
  std::string out;

  for (size_t i = 0; i < t.size();) {
    const pretok::Decoded d = pretok::decode(t, i);
    const auto b = static_cast<unsigned char>(t[i]);
    const bool control =
        d.len == 1 && b < 0x20 && b != '\n' && b != '\t' && b != '\r';

    // Not a complete character, or a control byte: show its value as <XX>.
    if (d.cp >= 0x110000 || control) {
      out += '<';
      out += hex[b >> 4];
      out += hex[b & 15];
      out += '>';
      i += 1;
      continue;
    }

    // Otherwise show the character itself, making invisible ones visible.
    if (b == ' ')
      out += "␣"; // ␣
    else if (b == '\n')
      out += "\\n";
    else if (b == '\t')
      out += "\\t";
    else if (b == '\r')
      out += "\\r";
    else
      out.append(t.substr(i, d.len));

    i += d.len;
  }

  return out;
}

// A fingerprint of how a list of words is split into tokens, for checking
// that the encoder reproduces the trainer's splits exactly. Feed every word's
// final symbols (and count) in counts-file order; two runs agree on `hash`
// only if every word is split identically. `tokens` is the corpus token
// count: sum over words of count × number of tokens.
struct SplitChecksum {
  uint64_t hash = 1469598103934665603ull; // FNV-1a offset basis
  uint64_t tokens = 0;

  void add(const std::vector<Sym> &s, uint64_t count) {
    for (Sym x : s)
      mix(x);

    mix(0xFFFFFFFFu); // word separator
    tokens += count * s.size();
  }

private:
  void mix(uint64_t x) {
    hash ^= x;
    hash *= 1099511628211ull; // FNV-1a prime
  }
};

} // namespace bpe
