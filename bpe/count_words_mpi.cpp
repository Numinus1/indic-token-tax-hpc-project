// count_words_mpi.cpp — stage ①, distributed: pre-tokenise a corpus with MPI
// ranks (separate processes, no shared memory) and write cached word counts.
// Output is byte-identical to count_words.
//
// usage: mpirun -np R count_words_mpi <corpus.txt> <out.counts.tsv> [pieces]
//
// Phase 1 (count):    each rank maps the file itself and counts its pieces.
// Phase 2 (exchange): each rank packs its counts into R buffers by owner =
//                     hash(word) mod R; MPI_Alltoall exchanges the sizes,
//                     MPI_Alltoallv the buffers. Words travel as bytes:
//                     pointers mean nothing in another process.
// Phase 3 (merge):    each rank adds up the counts for the words it owns.
// Phase 4 (sort):     each rank sorts its own shard (in parallel).
// Phase 5 (gather):   MPI_Gatherv sends the sorted shards to rank 0, which
//                     merges the R sorted lists and writes the file.
#include "io.hpp"
#include "pretok.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mpi.h>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// One word and its count; the word's bytes live in some buffer we keep alive.
using Entry = std::pair<std::string_view, uint64_t>;

// The final order of the counts file (decision D8).
static bool comes_first(const Entry &a, const Entry &b) {
  return a.second != b.second ? a.second > b.second : a.first < b.first;
}

// Appends one record, [uint64 count][uint32 length][bytes], to buf.
static void pack(std::string &buf, std::string_view word, uint64_t count) {
  const auto len = static_cast<uint32_t>(word.size());
  buf.append(reinterpret_cast<const char *>(&count), sizeof count);
  buf.append(reinterpret_cast<const char *>(&len), sizeof len);
  buf.append(word);
}

// Calls f(word, count) for every record in [p, end). The word views point
// into the buffer itself, so they are valid while the buffer lives.
template <class F> static void unpack(const char *p, const char *end, F &&f) {
  while (p < end) {
    uint64_t count;
    uint32_t len;
    std::memcpy(&count, p, sizeof count);
    p += sizeof count;
    std::memcpy(&len, p, sizeof len);
    p += sizeof len;
    f(std::string_view(p, len), count);
    p += len;
  }
}

// MPI buffer counts and offsets are plain ints: abort clearly rather than
// silently overflowing past 2 GB.
static int as_int(size_t n) {
  if (n > static_cast<size_t>(INT32_MAX)) {
    std::fprintf(stderr, "buffer of %zu bytes exceeds MPI int limit\n", n);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  return static_cast<int>(n);
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);

  int rank, R;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &R);

  if (argc < 3 || argc > 4) {
    if (rank == 0)
      std::fprintf(stderr,
                   "usage: mpirun -np R %s <corpus.txt> <out.counts.tsv> "
                   "[pieces]\n",
                   argv[0]);

    MPI_Finalize();
    return 1;
  }

  // Arguments, then start the clock on all ranks together.
  const size_t pieces = argc == 4 ? std::strtoul(argv[3], nullptr, 10) : 256;
  double ph[6] = {0}; // per-phase seconds on this rank
  MPI_Barrier(MPI_COMM_WORLD);
  double t = MPI_Wtime();

  // ------------------------------------------------- phase 1: count
  // Every rank maps the file and computes the same cut points; rank r takes
  // pieces r, r + R, r + 2R, …
  const MappedFile in(argv[1]);
  const std::string_view text = in.view();
  const std::vector<size_t> cuts = pretok::cut_points(text, pieces);
  const size_t P = cuts.size() - 1;

  std::unordered_map<std::string_view, uint64_t> local;
  local.reserve(1 << 20);
  uint64_t units = 0;

  for (size_t p = rank; p < P; p += R) {
    for (size_t i = cuts[p]; i < cuts[p + 1];) {
      const size_t end = pretok::unit_end(text, i);
      ++local[text.substr(i, end - i)];
      ++units;
      i = end;
    }
  }

  ph[0] = MPI_Wtime() - t;
  MPI_Barrier(MPI_COMM_WORLD);
  t = MPI_Wtime();

  // ------------------------------------------------- phase 2: exchange
  // Pack into one buffer per owner rank. Every rank runs the same binary on
  // the same machine, so std::hash gives every rank the same owner.
  const std::hash<std::string_view> hasher;
  std::vector<std::string> out(R);

  for (const auto &[w, c] : local)
    pack(out[hasher(w) % R], w, c);

  const size_t local_unique = local.size();
  local = {}; // free before receiving

  // Concatenate the R buffers into one send buffer, recording each one's size
  // and offset (what MPI_Alltoallv needs).
  std::vector<int> send_n(R), send_off(R), recv_n(R), recv_off(R);
  std::string send_buf;

  for (int k = 0; k < R; ++k) {
    send_off[k] = as_int(send_buf.size());
    send_n[k] = as_int(out[k].size());
    send_buf += out[k];
    out[k] = {};
  }

  // Everyone tells everyone how many bytes are coming…
  MPI_Alltoall(send_n.data(), 1, MPI_INT, recv_n.data(), 1, MPI_INT,
               MPI_COMM_WORLD);

  size_t recv_total = 0;

  for (int k = 0; k < R; ++k) {
    recv_off[k] = as_int(recv_total);
    recv_total += recv_n[k];
  }

  // …then everyone sends buffer k to rank k.
  std::string recv_buf(recv_total, '\0');
  MPI_Alltoallv(send_buf.data(), send_n.data(), send_off.data(), MPI_BYTE,
                recv_buf.data(), recv_n.data(), recv_off.data(), MPI_BYTE,
                MPI_COMM_WORLD);

  const uint64_t bytes_sent = send_buf.size();
  send_buf = {};
  ph[1] = MPI_Wtime() - t;
  t = MPI_Wtime();

  // ------------------------------------------------- phase 3: merge
  // Keys are views into recv_buf, which stays alive until the end.
  std::unordered_map<std::string_view, uint64_t> owned;
  owned.reserve(recv_total / 24);
  unpack(recv_buf.data(), recv_buf.data() + recv_buf.size(),
         [&](std::string_view w, uint64_t c) { owned[w] += c; });

  ph[2] = MPI_Wtime() - t;
  t = MPI_Wtime();

  // ------------------------------------------------- phase 4: sort
  std::vector<Entry> shard(owned.begin(), owned.end());
  owned = {};
  std::sort(shard.begin(), shard.end(), comes_first);

  std::string sorted_buf;

  for (const auto &[w, c] : shard)
    pack(sorted_buf, w, c);

  ph[3] = MPI_Wtime() - t;
  MPI_Barrier(MPI_COMM_WORLD);
  t = MPI_Wtime();

  // ------------------------------------------------- phase 5: gather + write
  const int my_n = as_int(sorted_buf.size());
  std::vector<int> all_n(R), all_off(R);
  MPI_Gather(&my_n, 1, MPI_INT, all_n.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

  std::string all_buf;

  if (rank == 0) {
    size_t total = 0;

    for (int k = 0; k < R; ++k) {
      all_off[k] = as_int(total);
      total += all_n[k];
    }

    all_buf.resize(total);
  }

  MPI_Gatherv(sorted_buf.data(), my_n, MPI_BYTE, all_buf.data(), all_n.data(),
              all_off.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
  ph[4] = MPI_Wtime() - t;
  t = MPI_Wtime();

  size_t unique = 0;

  if (rank == 0) {
    // Rebuild the R sorted lists (views into all_buf)…
    std::vector<std::vector<Entry>> runs(R);

    for (int k = 0; k < R; ++k) {
      const char *p = all_buf.data() + all_off[k];
      unpack(p, p + all_n[k], [&](std::string_view w, uint64_t c) {
        runs[k].push_back({w, c});
      });
      unique += runs[k].size();
    }

    // …and merge them: a min-heap holding the current head of each list.
    using Head = std::pair<Entry, int>; // (entry, which list)
    auto later = [](const Head &a, const Head &b) {
      return comes_first(b.first, a.first);
    };
    std::priority_queue<Head, std::vector<Head>, decltype(later)> heads(later);
    std::vector<size_t> pos(R, 0);

    for (int k = 0; k < R; ++k) {
      if (!runs[k].empty())
        heads.push({runs[k][0], k});
    }

    std::FILE *f = std::fopen(argv[2], "wb");

    if (!f) {
      std::perror(argv[2]);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Write in global order: always take the best head among the R lists, then
    // advance that list.
    while (!heads.empty()) {
      const auto [e, k] = heads.top();
      heads.pop();
      std::fprintf(f, "%llu\t%s\n", static_cast<unsigned long long>(e.second),
                   escape(e.first).c_str());

      if (++pos[k] < runs[k].size())
        heads.push({runs[k][pos[k]], k});
    }

    std::fclose(f);
  }

  ph[5] = MPI_Wtime() - t;

  // ------------------------------------------------- report
  // Slowest rank per phase (phases end at barriers or collectives, so the
  // slowest rank sets the pace), plus totals across ranks.
  double ph_max[6];
  uint64_t sums[3] = {units, bytes_sent, local_unique}, tot[3];
  MPI_Reduce(ph, ph_max, 6, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  // Per-rank spread of the count phase: shows load imbalance.
  double count_min, count_sum;
  MPI_Reduce(&ph[0], &count_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
  MPI_Reduce(&ph[0], &count_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(sums, tot, 3, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);

  if (rank == 0) {
    double all = 0;

    for (double x : ph_max)
      all += x;

    std::fprintf(stderr,
                 "ranks %d | pieces %zu | pre-tokeniser %s\n"
                 "units      %llu\n"
                 "unique     %zu  (sum of per-rank unique: %llu)\n"
                 "exchanged  %.1f MB\n"
                 "count      %.2f s  (fastest rank %.2f s, mean %.2f s)\n"
                 "exchange   %.2f s  (pack + Alltoall + Alltoallv)\n"
                 "merge      %.2f s\n"
                 "sort       %.2f s  (each rank sorts its shard)\n"
                 "gather     %.2f s\n"
                 "write      %.2f s  (rank 0: merge %d sorted lists + write)\n"
                 "total      %.2f s  (sum of slowest-rank phases)\n",
                 R, P, pretok::rule_name(),
                 static_cast<unsigned long long>(tot[0]), unique,
                 static_cast<unsigned long long>(tot[2]), tot[1] / 1e6,
                 ph_max[0], count_min, count_sum / R, ph_max[1], ph_max[2],
                 ph_max[3], ph_max[4], ph_max[5], R, all);
  }

  MPI_Finalize();
  return 0;
}
