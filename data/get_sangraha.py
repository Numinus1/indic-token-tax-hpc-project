"""Stream Sangraha (verified) for one language into train/test text files.

Every 100th document goes to the held-out test file (until its budget is full),
so the test set is spread across all sources read, not just the first one.
Streaming means we download only what we keep and never hold more than one
document in memory.

Usage:
    python get_sangraha.py --lang hin --train-gb 5   --test-mb 50
    python get_sangraha.py --lang eng --train-gb 1   --test-mb 10
    python get_sangraha.py --lang mar --train-gb 1.5 --test-mb 15
Output: data/sangraha/<lang>.train.txt and <lang>.test.txt (next to this script)
"""
import argparse
import os
import time
import unicodedata
from pathlib import Path

from datasets import load_dataset

OUT = str(Path(__file__).resolve().parent / "sangraha")
TEST_EVERY = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, help="Sangraha split code: hin, eng, mar, tam, ...")
    ap.add_argument("--train-gb", type=float, required=True)
    ap.add_argument("--test-mb", type=float, required=True)
    args = ap.parse_args()

    train_budget = int(args.train_gb * 1e9)
    test_budget = int(args.test_mb * 1e6)
    os.makedirs(OUT, exist_ok=True)
    train_path = os.path.join(OUT, f"{args.lang}.train.txt")
    test_path = os.path.join(OUT, f"{args.lang}.test.txt")

    ds = load_dataset("ai4bharat/sangraha", data_dir=f"verified/{args.lang}",
                      split="train", streaming=True)

    train_bytes = test_bytes = docs = 0
    next_report = 100_000_000
    t0 = time.time()
    with open(train_path, "w", encoding="utf-8") as ftrain, \
         open(test_path, "w", encoding="utf-8") as ftest:
        for i, row in enumerate(ds):
            text = unicodedata.normalize("NFC", row["text"]).strip()
            if not text:
                continue
            line = text + "\n"
            n = len(line.encode("utf-8"))
            if i % TEST_EVERY == 0 and test_bytes < test_budget:
                ftest.write(line)
                test_bytes += n
            else:
                ftrain.write(line)
                train_bytes += n
            docs += 1
            if train_bytes >= next_report:
                rate = train_bytes / 1e6 / (time.time() - t0)
                print(f"{args.lang}: {train_bytes/1e9:.2f} GB train, {test_bytes/1e6:.1f} MB test, "
                      f"{docs:,} docs, {rate:.1f} MB/s", flush=True)
                next_report += 100_000_000
            if train_bytes >= train_budget and test_bytes >= test_budget:
                break
        else:
            print(f"{args.lang}: stream ended before budget was reached", flush=True)

    print(f"done {args.lang}: {train_bytes/1e9:.2f} GB train -> {train_path}\n"
          f"     {test_bytes/1e6:.1f} MB test  -> {test_path}\n"
          f"     {docs:,} docs in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
