// chunk.hpp — what counts as a word for cross-word merges. Shared by
// count_chunks (training data) and encode_xw (encoding), so text is split
// into chunks by one rule.
#pragma once

#include "pretok.hpp"

#include <cstddef>
#include <string_view>

namespace chunk {

// Is the unit [b, e) of t a word, i.e. an optional space followed by a
// letter run? (A lone space, digits, punctuation and other whitespace are
// not.)
inline bool is_word(std::string_view t, size_t b, size_t e) {
  size_t i = b;

  if (t[i] == ' ')
    ++i;

  if (i >= e)
    return false; // a lone space

  return pretok::classify(pretok::decode(t, i).cp) == pretok::Cls::Letter;
}

} // namespace chunk
