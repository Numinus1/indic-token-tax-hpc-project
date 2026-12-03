"""Benchmark harness core: measure token counts for one tokenizer over a list of sentences.

Every tokenizer is reduced to one function: str -> token count, so all tokenizers
(including ours) go through identical measuring code.
"""
import os

# One level of parallelism only: we parallelise with processes, so stop the Rust
# tokenizer libraries from also spawning their own thread pools (oversubscription).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import subprocess
import unicodedata
from multiprocessing import Pool
from pathlib import Path


def count_words(text):
    """A word = whitespace chunk containing at least one letter (L*) or mark (M*).

    Regex \\w+ would split Devanagari words at vowel signs / virama (category M*).
    """
    return sum(1 for w in text.split()
               if any(unicodedata.category(c)[0] in "LM" for c in w))


def load(name):
    """Return a function str -> token count for the named tokenizer."""
    kind, _, arg = name.partition(":")
    if kind == "tiktoken":                      # e.g. tiktoken:o200k_base
        import tiktoken
        enc = tiktoken.get_encoding(arg)
        return lambda s: len(enc.encode(s, disallowed_special=()))
    if kind == "hf":                            # e.g. hf:bigscience/bloom
        from tokenizers import Tokenizer
        tok = Tokenizer.from_pretrained(arg)
        return lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    if kind == "ours":
        raise ValueError("ours: is handled in measure() by calling bpe/encode once per file")
    raise ValueError(f"unknown tokenizer kind: {name}")


_count = None


def _init(name):
    """Runs once per worker process: load the tokenizer once, not once per chunk."""
    global _count
    _count = load(name)


def _work(lines):
    """Map step: token counts per sentence, plus word and byte totals for the chunk."""
    per = [_count(s) for s in lines]
    words = sum(count_words(s) for s in lines)
    nbytes = sum(len(s.encode("utf-8")) for s in lines)
    return per, words, nbytes


ENCODE = Path(__file__).resolve().parent.parent / "bpe" / "encode"
ENCODE_XW = Path(__file__).resolve().parent.parent / "bpe" / "encode_xw"


def _measure_ours(merges_path, lines, pretok_rule="ours", stage1_merges=None):
    """Our tokenizer: send every sentence to the C++ encoder in ONE call.

    The encoder uses the same pre-tokeniser (pretok.hpp) as training, so the
    splitting rule has a single implementation. Text is NFC-normalised first
    (decision D3), matching the training data. With stage1_merges set, the
    tokenizer is a cross-word one (train_xw) and encode_xw is called with that
    stage boundary.
    """
    text = "\n".join(unicodedata.normalize("NFC", s).replace("\n", " ") for s in lines) + "\n"
    env = dict(os.environ)
    env.pop("BPE_PRETOK", None)
    if pretok_rule == "gpt4":
        env["BPE_PRETOK"] = "gpt4"   # experimental: split words at marks, as GPT-4 does
    if stage1_merges is None:
        cmd = [str(ENCODE), os.path.expanduser(merges_path), "count"]
    else:
        cmd = [str(ENCODE_XW), os.path.expanduser(merges_path), str(stage1_merges), "count"]
    res = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True,
                         check=True, env=env)
    per = [int(x) for x in res.stdout.split()]
    if len(per) != len(lines):
        raise RuntimeError(f"encoder returned {len(per)} counts for {len(lines)} lines")
    return {
        "tokens": sum(per),
        "words": sum(count_words(s) for s in lines),
        "bytes": sum(len(s.encode("utf-8")) for s in lines),
        "per_sentence": per,
    }


def measure(name, lines, procs=8, chunk=2000):
    """Scatter sentences in chunks, map over workers, reduce to totals.

    pool.map preserves order, so per_sentence[i] stays aligned with sentence i
    (required for per-sentence parity against English).
    """
    if name.startswith("ours:"):
        return _measure_ours(name.partition(":")[2], lines)
    if name.startswith("ours-gpt4:"):
        return _measure_ours(name.partition(":")[2], lines, pretok_rule="gpt4")
    if name.startswith("ours-xw:"):
        # ours-xw:<merges.tsv>@<N>, N = number of stage-1 (word-level) merges
        path, _, n = name.partition(":")[2].rpartition("@")
        return _measure_ours(path, lines, stage1_merges=int(n))

    chunks = [lines[i:i + chunk] for i in range(0, len(lines), chunk)]
    if procs <= 1 or len(chunks) == 1:          # tiny inputs: process startup isn't worth it
        _init(name)
        parts = [_work(c) for c in chunks]
    else:
        with Pool(procs, initializer=_init, initargs=(name,)) as pool:
            parts = pool.map(_work, chunks)
    per = [n for p, _, _ in parts for n in p]   # reduce step
    return {
        "tokens": sum(per),
        "words": sum(w for _, w, _ in parts),
        "bytes": sum(b for _, _, b in parts),
        "per_sentence": per,
    }
