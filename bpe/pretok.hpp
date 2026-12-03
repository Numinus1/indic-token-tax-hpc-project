// pretok.hpp — UTF-8 decoding, character classes, and the pre-tokenisation
// rule that splits raw text into "units" (words) before BPE runs.
//
// Unit rule (decision D7):
//   optional single leading ' '
//     + ( a run of letters | up to 3 digits | one punctuation character )
//   any other whitespace character is a unit on its own.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace pretok {

// The four kinds of character the unit rule distinguishes.
enum class Cls : uint8_t { Space, Digit, Punct, Letter };

// One decoded character: its Unicode code point and its length in bytes.
struct Decoded {
  uint32_t cp;
  uint32_t len;
};

// Decodes the UTF-8 character that starts at byte position i of t.
//
// The lead byte's high bits give the length (0xxxxxxx = 1, 110xxxxx = 2,
// 1110xxxx = 3, 11110xxx = 4); every continuation byte must look like
// 10xxxxxx. The marker bits are masked off and the data bits are shifted
// into place. A byte that does not start a valid character decodes as a
// 1-byte "letter" with a code point above U+10FFFF, so arbitrary bytes can
// never crash the pass.
inline Decoded decode(std::string_view t, size_t i) {
  const auto b0 = static_cast<unsigned char>(t[i]);

  // Is byte i+k present and a continuation byte (10xxxxxx)?
  auto cont = [&](size_t k) {
    return i + k < t.size() &&
           (static_cast<unsigned char>(t[i + k]) & 0xC0) == 0x80;
  };

  // The 6 data bits of continuation byte i+k.
  auto cb = [&](size_t k) {
    return static_cast<uint32_t>(static_cast<unsigned char>(t[i + k]) & 0x3F);
  };

  if (b0 < 0x80)
    return {b0, 1}; // ASCII

  if ((b0 & 0xE0) == 0xC0 && cont(1))
    return {((b0 & 0x1Fu) << 6) | cb(1), 2};

  if ((b0 & 0xF0) == 0xE0 && cont(1) && cont(2))
    return {((b0 & 0x0Fu) << 12) | (cb(1) << 6) | cb(2), 3}; // e.g. Devanagari

  if ((b0 & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3))
    return {((b0 & 0x07u) << 18) | (cb(1) << 12) | (cb(2) << 6) | cb(3), 4};

  return {0x110000u + b0, 1}; // invalid byte: treated as a letter
}

// Classifies a code point for the unit rule. Order matters: ZWJ/ZWNJ are
// checked before the General Punctuation range that contains them.
inline Cls classify(uint32_t cp) {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' ||
      cp == '\f')
    return Cls::Space;

  // ASCII digits and Devanagari digits ० to ९
  if ((cp >= '0' && cp <= '9') || (cp >= 0x0966 && cp <= 0x096F))
    return Cls::Digit;

  // Remaining ASCII: letters, or else punctuation/symbols
  if (cp < 0x80) {
    const bool letter = (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    return letter ? Cls::Letter : Cls::Punct;
  }

  // ZWNJ / ZWJ control conjunct shaping mid-word in Indic scripts
  if (cp == 0x200C || cp == 0x200D)
    return Cls::Letter;

  if ((cp >= 0x00A0 && cp <= 0x00BF) || // Latin-1 punctuation and symbols
      cp == 0x0964 || cp == 0x0965 ||   // danda, double danda
      (cp >= 0x2000 && cp <= 0x206F) || // General Punctuation
      (cp >= 0x20A0 && cp <= 0x20CF))   // currency symbols (₹ …)
    return Cls::Punct;

  // Everything else, including Devanagari letters, vowel signs and virama:
  // keep unknown scripts whole rather than shattering them.
  return Cls::Letter;
}

// Returns the end position (exclusive) of the unit that starts at byte i.
inline size_t next_unit_end(std::string_view t, size_t i) {
  const size_t n = t.size();

  // Leading whitespace: a space attaches to what follows unless that is
  // whitespace too; any other whitespace character is a unit on its own.
  if (t[i] == ' ') {
    if (i + 1 >= n)
      return i + 1;

    if (classify(decode(t, i + 1).cp) == Cls::Space)
      return i + 1; // lone space

    ++i; // attach the space to the following unit
  } else {
    const Decoded d = decode(t, i);

    if (classify(d.cp) == Cls::Space)
      return i + d.len; // \n, \t, … on its own
  }

  // The body of the unit, decided by the class of its first character.
  const Decoded d = decode(t, i);

  switch (classify(d.cp)) {
  case Cls::Punct:
    return i + d.len; // one punctuation character

  case Cls::Digit: {
    for (int k = 0; k < 3 && i < n; ++k) { // at most 3 digits
      const Decoded e = decode(t, i);

      if (classify(e.cp) != Cls::Digit)
        break;

      i += e.len;
    }

    return i;
  }

  default: { // a run of letters
    while (i < n) {
      const Decoded e = decode(t, i);

      if (classify(e.cp) != Cls::Letter)
        break;

      i += e.len;
    }

    return i;
  }
  }
}

// Cuts text into about `pieces` ranges, moving every cut forward to just
// after a '\n'. The byte after a newline always starts a new unit (a newline
// is a unit on its own, and 0x0A never occurs inside a multi-byte UTF-8
// character), so the pieces split into exactly the same units as a serial
// scan.
inline std::vector<size_t> cut_points(std::string_view text, size_t pieces) {
  std::vector<size_t> cuts{0};

  for (size_t k = 1; k < pieces; ++k) {
    // Aim at an even split, then move forward to the next line start.
    const size_t target = text.size() / pieces * k;

    if (target <= cuts.back())
      continue;

    const size_t nl = text.find('\n', target);

    if (nl == std::string_view::npos)
      break;

    if (nl + 1 > cuts.back() && nl + 1 < text.size())
      cuts.push_back(nl + 1);
  }

  cuts.push_back(text.size());
  return cuts;
}

// ============================================================ experimental

namespace experimental {

// Pre-tokeniser ablation: GPT-4 (cl100k) treats only Unicode *letters* as part
// of a word. Devanagari vowel signs, virama, nukta etc. are *marks*, so GPT-4
// cuts words at them. Everything else (spaces, digits, punctuation) is kept
// exactly as in our rule, so that marks are the only difference.
namespace gpt4 {

// Combining marks (and ZWJ/ZWNJ, which cl100k also does not count as
// letters). Devanagari ranges exclude the avagraha U+093D and OM U+0950,
// which are letters.
inline bool is_mark(uint32_t cp) {
  return (cp >= 0x0300 && cp <= 0x036F) || // combining diacritics
         (cp >= 0x0900 && cp <= 0x0903) || // candrabindu, anusvara, visarga
         (cp >= 0x093A && cp <= 0x093C) || // vowel signs oe/ooe, nukta
         (cp >= 0x093E && cp <= 0x094F) || // vowel signs, virama
         (cp >= 0x0951 && cp <= 0x0957) || // stress signs, vowel signs
         (cp >= 0x0962 && cp <= 0x0963) || // vowel signs vocalic l/ll
         cp == 0x200C || cp == 0x200D;     // ZWNJ, ZWJ
}

// Is cp a letter in the cl100k sense (our Letter class minus marks)?
inline bool is_letter(uint32_t cp) {
  return !is_mark(cp) && classify(cp) == Cls::Letter;
}

// Same as pretok::next_unit_end, except for marks, which follow cl100k's
// `[^\r\n\p{L}\p{N}]?\p{L}+` pattern:
//   - a run of letters stops at a mark;
//   - a mark directly followed by a letter becomes the prefix of that run;
//   - otherwise, a run of marks is a unit of its own.
// e.g. " नमस्ते" -> [" नमस"] ["्त"] ["े"]
inline size_t next_unit_end(std::string_view t, size_t i) {
  const size_t n = t.size();

  // Whitespace: handled exactly as in pretok::next_unit_end.
  if (t[i] == ' ') {
    if (i + 1 >= n)
      return i + 1;

    if (classify(decode(t, i + 1).cp) == Cls::Space)
      return i + 1; // lone space

    ++i; // attach the space to the following unit
  } else {
    const Decoded d = decode(t, i);

    if (classify(d.cp) == Cls::Space)
      return i + d.len;
  }

  // A run of letters (marks excluded) starting at i.
  auto letter_run = [&](size_t j) {
    while (j < n) {
      const Decoded e = decode(t, j);

      if (!is_letter(e.cp))
        break;

      j += e.len;
    }

    return j;
  };

  const Decoded d = decode(t, i);

  if (is_mark(d.cp)) {
    const size_t after = i + d.len;

    // mark + letters: the mark prefixes the letter run
    if (after < n && is_letter(decode(t, after).cp))
      return letter_run(after);

    // otherwise a run of marks on its own
    size_t j = after;

    while (j < n) {
      const Decoded e = decode(t, j);

      if (!is_mark(e.cp))
        break;

      j += e.len;
    }

    return j;
  }

  // Not a mark: punctuation and digits as in our rule; letters as a run.
  switch (classify(d.cp)) {
  case Cls::Punct:
    return i + d.len;

  case Cls::Digit: {
    for (int k = 0; k < 3 && i < n; ++k) {
      const Decoded e = decode(t, i);

      if (classify(e.cp) != Cls::Digit)
        break;

      i += e.len;
    }

    return i;
  }

  default:
    return letter_run(i);
  }
}

} // namespace gpt4

// True when the environment variable BPE_PRETOK is "gpt4". Read once.
inline bool gpt4_enabled() {
  static const bool on = [] {
    const char *e = std::getenv("BPE_PRETOK");
    return e && std::string_view(e) == "gpt4";
  }();
  return on;
}

} // namespace experimental

// The splitting rule every tool calls: ours by default, the experimental
// GPT-4 mark rule when BPE_PRETOK=gpt4.
inline size_t unit_end(std::string_view t, size_t i) {
  return experimental::gpt4_enabled() ? experimental::gpt4::next_unit_end(t, i)
                                      : next_unit_end(t, i);
}

// The rule in use, for reports.
inline const char *rule_name() {
  return experimental::gpt4_enabled() ? "gpt4 (marks split off)" : "ours";
}

} // namespace pretok
