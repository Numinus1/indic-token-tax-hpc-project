// flat_map.hpp — an open-addressing ("flat") hash map, as an alternative to
// std::unordered_map for the hot maps in counting and training.
//
// Layout: entries are stored densely in a vector (insertion order); the hash
// table is an array of 4-byte slots holding entry index + 1 (0 = empty).
//
//   table  (power-of-two slots)       entries (dense)
//   · · · #0 #2 #1 · ·                #0 (key, value)  #1 …  #2 …
//
// - Lookup: hash → home slot → probe forward (linear probing) until the key
//   or an empty slot; 16 slots share a cache line, and no node pointers are
//   chased.
// - Iteration walks the entries vector: O(size), contiguous.
// - clear() zeroes only the slots in use when the map is sparse: O(size), so
//   small per-merge scratch maps stay cheap to reset.
// - erase() closes the gap by backward shift (no tombstones), then moves the
//   last entry into the hole so entries stay dense.
// - The table grows (doubles) above 3/4 full; reserve(n) pre-sizes it so a
//   map whose size is known never grows.
//
// Differences from std::unordered_map: value_type is std::pair<K, V> (key not
// const — do not modify it); erase invalidates iterators and moves the last
// entry; references are invalidated by insertion (entries may reallocate).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace flat {

// Spreads the bits of a 64-bit hash (the murmur3 finaliser). The table index
// uses only the low bits, and std::hash<uint64_t> is the identity in libc++,
// so without mixing, pairs that differ only in high bits would collide.
inline uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

// Default hasher: std::hash, then mixed.
template <class K> struct Hash {
  size_t operator()(const K &k) const {
    return static_cast<size_t>(mix(std::hash<K>{}(k)));
  }
};

template <class K, class V, class H = Hash<K>> class FlatMap {
public:
  using value_type = std::pair<K, V>;
  using iterator = typename std::vector<value_type>::iterator;
  using const_iterator = typename std::vector<value_type>::const_iterator;

  FlatMap() : FlatMap(16) {}

  // Pre-sizes the map for `expected` keys.
  explicit FlatMap(size_t expected) { reserve(expected); }

  size_t size() const { return entries_.size(); }
  bool empty() const { return entries_.empty(); }
  size_t capacity() const { return table_.size(); }
  size_t grows() const { return grows_; } // doublings after construction

  iterator begin() { return entries_.begin(); }
  iterator end() { return entries_.end(); }
  const_iterator begin() const { return entries_.begin(); }
  const_iterator end() const { return entries_.end(); }

  // Makes room for n keys without growing (load factor <= 3/4).
  void reserve(size_t n) {
    size_t cap = 16;

    while (cap / 4 * 3 < n)
      cap *= 2;

    if (cap > table_.size())
      rehash(cap);

    entries_.reserve(n);
  }

  // The entry for k, or end().
  iterator find(const K &k) {
    const uint32_t e = table_[probe(k)];
    return e ? entries_.begin() + (e - 1) : entries_.end();
  }

  const_iterator find(const K &k) const {
    const uint32_t e = table_[probe(k)];
    return e ? entries_.begin() + (e - 1) : entries_.end();
  }

  // The value for k, inserting a value-initialised one if k is absent.
  V &operator[](const K &k) {
    size_t s = probe(k);

    if (table_[s] != 0)
      return entries_[table_[s] - 1].second;

    // Inserting: grow first if this would exceed 3/4 full.
    if ((entries_.size() + 1) * 4 > table_.size() * 3) {
      rehash(table_.size() * 2);
      ++grows_;
      s = probe(k);
    }

    entries_.emplace_back(k, V{});
    table_[s] = static_cast<uint32_t>(entries_.size());
    return entries_.back().second;
  }

  // Removes the entry it points to.
  void erase(iterator it) { erase_at(static_cast<size_t>(it - entries_.begin())); }

  // Removes k if present; returns the number of entries removed (0 or 1).
  size_t erase(const K &k) {
    const uint32_t e = table_[probe(k)];

    if (e == 0)
      return 0;

    erase_at(e - 1);
    return 1;
  }

  // Removes every entry; keeps the table's capacity.
  void clear() {
    if (entries_.size() * 8 >= table_.size()) {
      std::fill(table_.begin(), table_.end(), 0u); // dense: zero everything
    } else {
      for (size_t i = 0; i < entries_.size(); ++i)
        table_[slot_of(i)] = 0; // sparse: zero only the slots in use
    }

    entries_.clear();
  }

private:
  std::vector<uint32_t> table_;     // entry index + 1, or 0 = empty
  std::vector<value_type> entries_; // dense, insertion order
  size_t mask_ = 0;                 // table_.size() - 1
  size_t grows_ = 0;
  H hasher_;

  // The slot where k's probe starts.
  size_t home(const K &k) const { return hasher_(k) & mask_; }

  // The slot holding k, or the empty slot where k would be inserted.
  size_t probe(const K &k) const {
    size_t s = home(k);

    while (true) {
      const uint32_t e = table_[s];

      if (e == 0 || entries_[e - 1].first == k)
        return s;

      s = (s + 1) & mask_;
    }
  }

  // The slot that points to entry i (entry i must be in the table).
  size_t slot_of(size_t i) const {
    size_t s = home(entries_[i].first);

    while (table_[s] != i + 1)
      s = (s + 1) & mask_;

    return s;
  }

  // Rebuilds the table with `cap` slots (a power of two) from the entries.
  void rehash(size_t cap) {
    table_.assign(cap, 0u);
    mask_ = cap - 1;

    for (size_t i = 0; i < entries_.size(); ++i) {
      size_t s = home(entries_[i].first);

      while (table_[s] != 0)
        s = (s + 1) & mask_;

      table_[s] = static_cast<uint32_t>(i + 1);
    }
  }

  // Removes entry i: free its slot by backward shift, then move the last
  // entry into position i so the entries stay dense.
  void erase_at(size_t i) {
    size_t hole = slot_of(i);

    for (size_t j = (hole + 1) & mask_; table_[j] != 0; j = (j + 1) & mask_) {
      const size_t h = home(entries_[table_[j] - 1].first);

      // The entry at j may move back into the hole only if the hole lies on
      // its probe path, i.e. cyclically between its home h and j.
      if (((j - h) & mask_) >= ((j - hole) & mask_)) {
        table_[hole] = table_[j];
        hole = j;
      }
    }

    table_[hole] = 0;

    // Keep entries dense: move the last entry into position i and repoint its
    // table slot.
    const size_t last = entries_.size() - 1;

    if (i != last) {
      table_[slot_of(last)] = static_cast<uint32_t>(i + 1);
      entries_[i] = std::move(entries_[last]);
    }

    entries_.pop_back();
  }
};

} // namespace flat
