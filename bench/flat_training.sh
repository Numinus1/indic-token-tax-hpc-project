#!/usr/bin/env bash
# bench/flat_training.sh — times 32,000-merge training (train_flat, the
# templated incremental_par loop) at 1, 2, 4, 8 and 12 threads with three maps:
#
#   std  1000 0          std::unordered_map, parallel threshold 1,000
#                        (the best threshold; same code as train incremental_par)
#   flat 1000 0          flat map, grows as needed
#   flat 1000 33554432   flat map, reserved once for 2^25 pairs
#
# usage (from the project root, after `source env.sh`):
#   bash bench/flat_training.sh [counts=work/hin.counts.tsv] \
#                               [reference=work/hin32k.merges.tsv]
#
# Writes one line per run to results/train_flat.csv and the full report of
# every run to results/train_flat_logs/. Every merges file is compared with
# the reference (cmp): training is deterministic, so all must be identical.
set -euo pipefail

counts="${1:-work/hin.counts.tsv}"
reference="${2:-work/hin32k.merges.tsv}"
merges=32000
out_csv="results/train_flat.csv"
log_dir="results/train_flat_logs"
prefix="work/train_flat.tmp"

if [[ ! -f "$counts" ]]; then
  echo "counts file not found: $counts (pass its path as the first argument)" >&2
  exit 1
fi

# Build the trainer (OpenMP flags come from the Makefile rule).
make -C bpe train_flat

mkdir -p "$log_dir" work

echo "map,threshold,reserve_pairs,variant,threads,merge_loop_s,build_s,apply_s,fold_s,parallel_merges,checksum,identical" > "$out_csv"

for threads in 1 2 4 8 12; do
  for setting in "std 1000 0" "flat 1000 0" "flat 1000 33554432"; do
    read -r map threshold reserve <<< "$setting"
    variant="grows as needed"
    [[ "$reserve" != 0 ]] && variant="reserved once"
    log="$log_dir/${map}_${reserve}_t${threads}.txt"

    echo "== $map, $variant, $threads threads"
    OMP_NUM_THREADS="$threads" ./bpe/train_flat "$counts" "$prefix" "$merges" \
      "$map" "$threshold" "$reserve" 2> "$log"
    # Show the report without the per-merge progress lines.
    grep -v '^  merge ' "$log"

    identical="no reference"
    if [[ -f "$reference" ]]; then
      if cmp -s "$prefix.merges.tsv" "$reference"; then identical="yes"; else identical="NO"; fi
    fi

    # Pull the numbers out of the report.
    loop=$(grep -oE 'merges in [0-9.]+ s' "$log" | grep -oE '[0-9.]+ s' | grep -oE '[0-9.]+')
    build=$(grep -oE 'build: [0-9.]+ s' "$log" | grep -oE '[0-9.]+' | head -1)
    apply=$(grep -oE 'apply [0-9.]+ s' "$log" | grep -oE '[0-9.]+')
    fold=$(grep -oE 'fold [0-9.]+ s' "$log" | grep -oE '[0-9.]+')
    pmerges=$(grep -oE 'parallel merges [0-9]+' "$log" | grep -oE '[0-9]+')
    checksum=$(grep -oE 'checksum [0-9a-f]+' "$log" | awk '{print $2}')

    echo "$map,$threshold,$reserve,$variant,$threads,$loop,$build,$apply,$fold,$pmerges,$checksum,$identical" >> "$out_csv"
  done
done

rm -f "$prefix".*
echo
echo "Results: $out_csv"
column -s, -t "$out_csv" 2>/dev/null || cat "$out_csv"
