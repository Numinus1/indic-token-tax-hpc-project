"""Run every tokenizer over every language and write one CSV row per (tokenizer, language).

Input: parallel text files, one sentence per line, same line count per language:
    <data_dir>/<lang>.txt      e.g. eng.txt, hin.txt, mar.txt
Line i of every file must be a translation of the same sentence (e.g. FLORES+ devtest).

Usage:
    python run.py --data ../data/flores --out ../results/fertility.csv
"""
import argparse
import csv
import os
import statistics
import time

from fertility import measure

TOKENIZERS = [
    "tiktoken:cl100k_base",           # GPT-4 era
    "tiktoken:o200k_base",            # GPT-4o era
    "hf:bigscience/bloom",            # multilingual, trained with Indic data
    "hf:FacebookAI/xlm-roberta-base", # multilingual SentencePiece
]
LANGS = ["eng", "hin", "mar"]
BASE = "eng"


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def p90(xs):
    return statistics.quantiles(xs, n=10)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)   # worker processes for the library tokenizers
    ap.add_argument("--tokenizers", nargs="*", default=TOKENIZERS)
    ap.add_argument("--langs", nargs="*", default=LANGS)
    args = ap.parse_args()

    data_dir = os.path.expanduser(args.data)
    texts = {lang: read_lines(os.path.join(data_dir, f"{lang}.txt")) for lang in args.langs}
    sizes = {len(v) for v in texts.values()}
    if len(sizes) != 1:
        raise SystemExit(f"language files are not aligned: line counts {sizes}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = []
    for tok in args.tokenizers:
        res = {}
        for lang in args.langs:
            t0 = time.perf_counter()
            res[lang] = measure(tok, texts[lang], procs=args.procs)
            res[lang]["secs"] = time.perf_counter() - t0
        base = res.get(BASE)
        for lang, r in res.items():
            row = {
                "tokenizer": tok,
                "lang": lang,
                "sentences": len(r["per_sentence"]),
                "words": r["words"],
                "tokens": r["tokens"],
                "bytes": r["bytes"],
                "fertility": round(r["tokens"] / r["words"], 3),
                "bytes_per_token": round(r["bytes"] / r["tokens"], 3),
                "secs": round(r["secs"], 3),
            }
            if base is not None:
                # headline: ratio of sums (what you actually pay for the whole text)
                row["parity"] = round(r["tokens"] / base["tokens"], 3)
                # distribution: per-sentence ratios (skip empty English lines)
                ratios = [a / b for a, b in zip(r["per_sentence"], base["per_sentence"]) if b]
                row["parity_median"] = round(statistics.median(ratios), 3)
                row["parity_p90"] = round(p90(ratios), 3)
            rows.append(row)
            print(f"{tok:32s} {lang}  fertility={row['fertility']:.2f}  "
                  f"parity={row.get('parity', float('nan')):.2f}")

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
