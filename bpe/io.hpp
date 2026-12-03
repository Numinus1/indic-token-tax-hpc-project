// io.hpp — memory-mapped input and the escaped word-count file format.
//
// Counts file: one line per unique word, <count>\t<escaped bytes>\n
// Escaping: backslash → \\, newline → \n, tab → \t, carriage return → \r;
// every other byte is written raw.
#pragma once

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// Maps a whole file into memory, read-only, for the lifetime of the object
// (RAII). Bytes are fetched from disk by the OS on first access; nothing is
// copied up front. string_views into view() stay valid while this object
// lives.
struct MappedFile {
  const char *data = nullptr;
  size_t size = 0;

  explicit MappedFile(const std::string &path) {
    // Open the file, find its size, map it, then close the descriptor.
    int fd = ::open(path.c_str(), O_RDONLY);

    if (fd < 0)
      throw std::runtime_error("cannot open " + path);

    struct stat st{};

    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      throw std::runtime_error("cannot stat " + path);
    }

    size = static_cast<size_t>(st.st_size);

    if (size) {
      void *p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);

      if (p == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed: " + path);
      }

      ::madvise(p, size, MADV_SEQUENTIAL); // hint: read front to back
      data = static_cast<const char *>(p);
    }

    ::close(fd); // the mapping outlives the file descriptor
  }

  // Unmaps the file when the object goes out of scope.
  ~MappedFile() {
    if (data)
      ::munmap(const_cast<char *>(data), size);
  }

  // Not copyable: two copies would unmap the same memory twice.
  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;

  // The whole file as one string_view.
  std::string_view view() const { return {data, size}; }
};

// Escapes backslash, newline, tab and carriage return so that any word fits
// on one line of the counts file.
inline std::string escape(std::string_view s) {
  std::string out;
  out.reserve(s.size());

  // Copy each byte, replacing the four special ones by two-character escapes.
  for (char c : s) {
    switch (c) {
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\t':
      out += "\\t";
      break;
    case '\r':
      out += "\\r";
      break;
    default:
      out += c;
    }
  }

  return out;
}

// Reverses escape(): turns \\, \n, \t, \r back into their bytes.
inline std::string unescape(std::string_view s) {
  std::string out;
  out.reserve(s.size());

  // A backslash and the character after it become one byte again.
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size()) {
      const char c = s[++i];
      out += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c;
    } else {
      out += s[i];
    }
  }

  return out;
}

// One line of the counts file.
struct WordCount {
  std::string word;
  uint64_t count;
};

// Loads a counts file written by count_words. Lines without a tab, or with a
// count that does not parse, are skipped.
inline std::vector<WordCount> read_counts(const std::string &path) {
  std::FILE *f = std::fopen(path.c_str(), "rb");

  if (!f)
    throw std::runtime_error("cannot open " + path);

  std::vector<WordCount> out;
  char *line = nullptr; // POSIX getline grows and reuses this buffer
  size_t cap = 0;
  ssize_t len;

  // One entry per line: <count>\t<escaped word>\n.
  while ((len = ::getline(&line, &cap, f)) > 0) {
    std::string_view l(line, static_cast<size_t>(len));

    if (l.back() == '\n')
      l.remove_suffix(1);

    // The first raw tab separates count from word (tabs inside words are
    // escaped, so they never appear raw).
    const size_t tab = l.find('\t');

    if (tab == std::string_view::npos)
      continue;

    uint64_t count = 0;
    const auto [ptr, ec] = std::from_chars(l.data(), l.data() + tab, count);

    if (ec != std::errc() || ptr != l.data() + tab)
      continue;

    out.push_back({unescape(l.substr(tab + 1)), count});
  }

  std::free(line);
  std::fclose(f);
  return out;
}

// Calls f on every line of stdin (without its trailing newline).
template <class F> inline void for_each_line(F &&f) {
  char *buf = nullptr;
  size_t cap = 0;
  ssize_t len;

  // getline reuses (and grows) one buffer for every line.
  while ((len = ::getline(&buf, &cap, stdin)) > 0) {
    std::string_view line(buf, static_cast<size_t>(len));

    if (line.back() == '\n')
      line.remove_suffix(1);

    f(line);
  }

  std::free(buf);
}
