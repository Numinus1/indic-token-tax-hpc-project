"""Download FLORES+ devtest for eng/hin/mar as aligned one-sentence-per-line files.

Requires: Hugging Face login (`hf auth login`) and accepting the FLORES+ terms at
https://huggingface.co/datasets/openlanguagedata/flores_plus

FLORES+ is EVALUATION-ONLY: never put these files into a training corpus.

Usage:  python get_flores.py            -> data/flores/{eng,hin,mar}.txt (next to this script)
"""
import os
import unicodedata
from pathlib import Path

from datasets import load_dataset

LANGS = {"eng": "eng_Latn", "hin": "hin_Deva", "mar": "mar_Deva"}
SPLIT = "devtest"
OUT = str(Path(__file__).resolve().parent / "flores")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = {}
    for short, code in LANGS.items():
        ds = load_dataset("openlanguagedata/flores_plus", code, split=SPLIT)
        missing = {"id", "text"} - set(ds.column_names)
        if missing:
            raise SystemExit(f"{code}: expected columns id/text, got {ds.column_names}")
        rows[short] = sorted(((r["id"], r["text"]) for r in ds), key=lambda x: x[0])
        print(f"{short}: {len(rows[short])} sentences")

    # Alignment check: line i must be the same sentence id in every language.
    ids = {short: [i for i, _ in r] for short, r in rows.items()}
    ref = ids["eng"]
    for short, lst in ids.items():
        if lst != ref:
            diff = set(lst) ^ set(ref)
            raise SystemExit(f"ALIGNMENT FAILURE: {short} ids differ from eng "
                             f"({len(lst)} vs {len(ref)} sentences, {len(diff)} ids differ)")

    for short, r in rows.items():
        path = os.path.join(OUT, f"{short}.txt")
        with open(path, "w", encoding="utf-8") as f:
            for _, text in r:
                # NFC: one canonical byte form per character (e.g. nukta letters like ज़)
                f.write(unicodedata.normalize("NFC", text).replace("\n", " ").strip() + "\n")
        print(f"wrote {path}")
    print(f"aligned: {len(ref)} sentences x {len(rows)} languages")


if __name__ == "__main__":
    main()
