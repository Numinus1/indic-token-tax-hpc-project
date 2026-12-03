"""Mix cached word-count tables into one, at target shares of units.

usage: python mix_counts.py <out.counts.tsv> <a.counts.tsv>:<share> <b.counts.tsv>:<share> ...

Each input's counts are multiplied so that its share of all units in the mix
matches the target. The multipliers are chosen so that none is below 1: the
smaller tables are scaled UP (equivalent to repeating their text), and no
count is ever scaled down, which would round rare words to 0 and delete them.
Words that occur in several inputs (e.g. English words inside Hindi text) are
added together. The output has the same format and order as count_words:
<count>\\t<escaped word>, sorted by (count desc, raw bytes asc).
"""
import sys


def unescape(s):
    """Reverses io.hpp's escape(): \\\\ \\n \\t \\r back to their bytes."""
    out, i = [], 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            c = s[i + 1]
            out.append({"n": "\n", "t": "\t", "r": "\r"}.get(c, c))
            i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def read_counts(path):
    """Yields (escaped word, count) for every line of a counts file."""
    with open(path, encoding="utf-8", newline="\n") as f:
        for line in f:
            line = line.rstrip("\n")
            tab = line.find("\t")
            if tab > 0:
                yield line[tab + 1:], int(line[:tab])


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)

    out_path = sys.argv[1]
    inputs = []
    for arg in sys.argv[2:]:
        path, _, share = arg.rpartition(":")
        inputs.append((path, float(share)))

    if len({p for p, _ in inputs}) != len(inputs):
        sys.exit("each input file may appear only once")

    total_share = sum(s for _, s in inputs)
    inputs = [(p, s / total_share) for p, s in inputs]   # normalise to 1

    # Pass 1: total units per input, to work out the multipliers.
    units = {p: sum(c for _, c in read_counts(p)) for p, _ in inputs}
    k = max(units[p] / s for p, s in inputs)              # so every multiplier >= 1
    mult = {p: k * s / units[p] for p, s in inputs}

    # Pass 2: add the scaled counts together.
    mixed = {}
    contributed = {p: 0 for p, _ in inputs}
    for p, _ in inputs:
        m = mult[p]
        for w, c in read_counts(p):
            scaled = round(c * m)
            mixed[w] = mixed.get(w, 0) + scaled
            contributed[p] += scaled

    # Same order as count_words: count desc, then raw UTF-8 bytes asc.
    order = sorted(mixed.items(), key=lambda kv: (-kv[1], unescape(kv[0]).encode("utf-8")))
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for w, c in order:
            f.write(f"{c}\t{w}\n")

    total = sum(contributed.values())
    print(f"{'input':40s} {'units':>14s} {'multiplier':>10s} {'share':>7s}", file=sys.stderr)
    for p, s in inputs:
        print(f"{p:40s} {units[p]:14,d} {mult[p]:10.3f} {contributed[p] / total:7.1%}"
              f"  (target {s:.1%})", file=sys.stderr)
    print(f"mixed: {len(mixed):,} unique units, {total:,} units -> {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
