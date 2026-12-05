#!/usr/bin/env bash
# bench/flat_counting.sh — times count_words_flat (OpenMP v2's strategy) with
# three maps at 1, 2, 4, 8 and 12 threads on the full Hindi corpus:
#
#   std  1048576   std::unordered_map, 1M keys reserved per thread
#                  (the same settings as count_words_par2: a same-day baseline)
#   flat 0         flat map, grows as needed
#   flat 4500000   flat map, reserved once: 4.5M keys per thread is more than
#                  the corpus's 4.33M distinct words, so no map ever grows
#
# usage (from the project root, after `source env.sh`):
#   bash bench/flat_counting.sh [corpus=data/sangraha/hin.train.txt] \
#                               [reference=work/hin.counts.tsv]
#
# Writes one line per run to results/count_flat.csv and the full report of
# every run to results/count_flat_logs/. If the reference counts file exists,
# every output is compared with it byte for byte (cmp).
set -euo pipefail

corpus="${1:-data/sangraha/hin.train.txt}"
reference="${2:-work/hin.counts.tsv}"
out_csv="results/count_flat.csv"
log_dir="results/count_flat_logs"
tmp_out="work/count_flat.tmp.tsv"

if [[ ! -f "$corpus" ]]; then
  echo "corpus not found: $corpus (pass its path as the first argument)" >&2
  exit 1
fi

# Build the counter (OpenMP flags come from the Makefile rule).
make -C bpe count_words_flat

mkdir -p "$log_dir" work

# Read the corpus once so every run starts from a warm file cache, as in the
# earlier counting runs.
cat "$corpus" > /dev/null

echo "map,reserve,variant,threads,count_s,partition_s,merge_s,sort_s,write_s,total_s,grows_count,grows_merge,peak_rss_mb,identical" > "$out_csv"

# Pulls the first number after a label out of a report, e.g. `field count`.
field() { grep -E "^$1 " "$log" | head -1 | sed -E "s/^$1 +//" | grep -oE '[0-9]+(\.[0-9]+)?' | head -1; }

for threads in 1 2 4 8 12; do
  for setting in "std 1048576" "flat 0" "flat 4500000"; do
    read -r map reserve <<< "$setting"
    variant="reserved once"
    [[ "$reserve" == 0 ]] && variant="grows as needed"
    log="$log_dir/${map}_${reserve}_t${threads}.txt"

    echo "== $map, $variant, $threads threads"
    OMP_NUM_THREADS="$threads" ./bpe/count_words_flat "$corpus" "$tmp_out" \
      "$map" "$reserve" 2> "$log"
    cat "$log"

    identical="no reference"
    if [[ -f "$reference" ]]; then
      if cmp -s "$tmp_out" "$reference"; then identical="yes"; else identical="NO"; fi
    fi

    grows=$(grep -E '^map grows' "$log" | grep -oE '[0-9]+' | tr '\n' ' ')
    read -r g_count g_merge <<< "$grows"

    echo "$map,$reserve,$variant,$threads,$(field count),$(field partition),$(field merge),$(field sort),$(field write),$(field total),$g_count,$g_merge,$(field 'peak RSS'),$identical" >> "$out_csv"
  done
done

rm -f "$tmp_out"
echo
echo "Results: $out_csv"
column -s, -t "$out_csv" 2>/dev/null || cat "$out_csv"
