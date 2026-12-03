# Indic Token Tax × HPC

Tools for measuring and reducing the "token tax" that Indian languages pay with
LLM tokenizers, built as a high-performance-computing project. A byte-level
BPE tokenizer is trained from scratch on Hindi, Marathi and English text in C++,
with OpenMP and MPI used for counting and training, and compared with GPT-4,
GPT-4o, BLOOM and XLM-R tokenizers on FLORES+.

Results, analysis and design decisions are in the final report in `reports/`,
alongside the implementation report and code walkthroughs (v1 and v2 counting,
training, tokenizer).

---

## 1. Layout

| Path | Contents |
|---|---|
| `env.sh` | Shell setup: Homebrew clang with OpenMP, link flags, Python venv. `source` it in every new terminal. |
| `bpe/` | C++ sources, `Makefile`, `mix_counts.py` |
| `bench/` | Python benchmark harness (`fertility.py`, `run.py`) |
| `data/` | Download scripts; they create `flores/` (test sets) and `sangraha/` (training corpora) |
| `work/` | Generated files: counts, merges, logs, vocabularies. Only three example tokenizers are in the repository (merges + vocab): `hin32k` (Hindi only), `mixM1` (60:20:20 mix) and `xwM1S_28k` (M1 + cross-word, use with N = 28000) |
| `results/` | Benchmark CSVs |
| `reports/` | Report PDFs (the final report's appendix lists design decisions D1–D20, cited in code comments) |
| `requirements.txt` | Python packages for the venv |

## 2. Setup

Tested on macOS (Apple Silicon) with Homebrew `llvm` (clang with OpenMP) and
`open-mpi`, plus Python 3 with the packages in `requirements.txt` (`datasets`,
`tiktoken`, `tokenizers`, …). On Linux, any OpenMP-capable compiler and MPI
should work; `env.sh` is then not needed (it only points at Homebrew's clang).

From the project root:

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt   # once
source env.sh            # run from the project root; sets CXX, OMPI_CXX, LDFLAGS; activates venv/
cd bpe && make           # builds every target (see section 4)
```

`env.sh` exists because Homebrew's libc++ headers must be linked against
Homebrew's libc++ (not the system one); every link line in the Makefile ends
with `$(LDFLAGS)` for that reason.

## 3. The pipeline at a glance

```
corpus.txt ──count_words*──► <x>.counts.tsv ──train──► <x>.merges.tsv ──encode──► token counts
  (NFC text)   (unit → count)                  (BPE merges)               (bench/run.py → CSV)

cross-word variant:
corpus.txt ──count_chunks──► <x>.chunks.tsv ─┐
first N merges of a word-level tokenizer ────┴─train_xw──► merges.tsv ──encode_xw──► token counts
```

A minimal end-to-end run (Hindi only, 32k merges), from the project root after
downloading the data (section 5):

```bash
cd bpe
mpirun -np 12 ./count_words_mpi ../data/sangraha/hin.train.txt ../work/hin.counts.tsv
OMP_NUM_THREADS=8 ./train ../work/hin.counts.tsv ../work/hin32k 32000 incremental_par
cd ../bench
python run.py --data ../data/flores --out ../results/demo.csv \
  --tokenizers ours:../work/hin32k.merges.tsv tiktoken:o200k_base
```

---

## 4. Make targets (`bpe/Makefile`)

`make` builds all of them; `make <target>` builds one; `make clean` removes the
binaries. Programs that use OpenMP take their thread count from
`OMP_NUM_THREADS` (default: all cores). On a CPU with performance and
efficiency cores, using only the performance cores was fastest for training
(8 on the machine used for the results).

### 4.1 Counting: corpus → counts file

All counters produce the **same** file, `<count>\t<escaped unit>` per line,
sorted by count (descending) then bytes (ascending), so outputs can be compared
with `cmp`. A *unit* is what the pre-tokeniser (`pretok.hpp`) cuts out: an
optional single space plus a run of letters, or up to 3 digits, or one
punctuation mark, or one other whitespace character.

| Target | Usage | Purpose |
|---|---|---|
| `count_words` | `count_words <corpus.txt> <out.counts.tsv>` | Serial reference counter. |
| `count_words_par` | `count_words_par <corpus> <out> [pieces] [static\|dynamic]` | OpenMP **v1**: each thread keeps T shard maps (shard = hash(unit) mod T) and counts every occurrence into one; then thread s folds shard s from all threads. |
| `count_words_par2` | `count_words_par2 <corpus> <out> [pieces]` | OpenMP **v2** (MPI's strategy in shared memory): one map per thread → partition each *distinct* unit to its owner → owners merge → each owner sorts its shard → k-way merge. |
| `count_words_mpi` | `mpirun -np R count_words_mpi <corpus> <out> [pieces]` | MPI with R ranks: count, pack + `MPI_Alltoall`/`MPI_Alltoallv` to owners, merge, sort shards, `MPI_Gatherv` to rank 0, k-way merge. Fastest on one machine (12 ranks). |
| `count_words_flat` | `count_words_flat <corpus> <out> <std\|flat> [reserve]` | Serial counter with the hash map chosen at run time: `std::unordered_map` or our open-addressing `flat::FlatMap`. `reserve` = keys to pre-size for (default 1,048,576; 8,388,608 suits 5 GB of Hindi). |
| `count_chunks` | `count_chunks <corpus> <out> [K] [min_count]` | Cross-word input: counts **chunks** of up to `K` consecutive words (default 3), non-overlapping; any non-word unit closes a chunk and is a chunk of its own. Chunks with count < `min_count` (default 1 = keep all) are not written; the program prints the share of occurrences that drops. Also prints peak memory. |

Parameters:
- `pieces` — the corpus is cut into this many ranges (default 256), each cut
  moved to just after a newline so no unit is split; threads/ranks take pieces.
- `static|dynamic` — OpenMP schedule for the pieces (default dynamic).
- Pre-tokeniser variant: `BPE_PRETOK=gpt4` makes `count_words*` and `encode`
  split words at vowel signs/virama like GPT-4 (the ablation in Experiment 3).
  Not supported by the cross-word tools.

### 4.2 Training: counts file → tokenizer

Every trainer writes three files and prints a **checksum** of the final word
splits; identical checksums mean identical tokenizers.

- `<prefix>.merges.tsv` — `rank  a  b`: merge tokens a and b into ID 256 + rank (the tokenizer itself)
- `<prefix>.vocab.tsv` — `id  escaped bytes`
- `<prefix>.log.tsv` — per merge: winner, its count and text, and the two runners-up

| Target | Usage | Purpose |
|---|---|---|
| `train` | `train <counts.tsv> <prefix> <num_merges> <naive\|incremental\|incremental_par> [threshold]` | Byte-level BPE. `naive`: recount all pairs every merge (OpenMP) — the correctness reference. `incremental`: persistent pair counts + pair→word index + lazy max-heap (serial). `incremental_par`: incremental with each merge's word updates in parallel when the merge touches at least `threshold` words (default 1000, the measured optimum). |
| `train_flat` | `train_flat <counts.tsv> <prefix> <num_merges> <std\|flat> [threshold] [reserve_pairs]` | `incremental_par` with the hash map chosen at run time (a templated copy in `bpe_train_t.hpp`). `reserve_pairs` pre-sizes the pair maps (0 = grow; 33554432 for full Hindi). `std` reproduces `train` exactly. |
| `train_xw` | `train_xw <stage1.merges.tsv> <prefix> <total_merges> <threshold> <chunks.tsv>:<share> [...]` | Cross-word BPE, stage 2. Stage 1 = the given merges file (its N merges never cross words; usually the first N lines of a word-level tokenizer). Splits every chunk with stage 1, then learns `total_merges − N` more merges that may join words across a space. Several chunk files (one per language) are mixed at the given shares inside the program. The output merges file holds all `total_merges` merges. |

`num_merges` = vocabulary size − 256 (e.g. 32000 → a 32,256-token vocabulary).

### 4.3 Encoding: tokenizer + text → tokens

| Target | Usage | Purpose |
|---|---|---|
| `encode` | `encode <merges.tsv> count\|ids\|check < lines`<br>`encode <merges.tsv> checksum <counts.tsv>` | Applies a word-level tokenizer: same pre-tokeniser as training, then lowest-rank merge first, cached per unit. `count`: tokens per line; `ids`: token IDs per line; `check`: decode(encode(line)) == line for every line; `checksum`: fingerprint of the splits of every unit in a counts file (must equal the trainer's). |
| `encode_xw` | `encode_xw <merges.tsv> <N> count\|ids\|check < lines`<br>`encode_xw <merges.tsv> <N> checksum <chunks.tsv>` | Applies a cross-word tokenizer; `N` = number of stage-1 merges. Each run of words is a span: every word is encoded with stage 1, then the remaining merges apply across the span. Same modes as `encode`. |

### 4.4 Headers

| Header | Contents |
|---|---|
| `pretok.hpp` | UTF-8 decoding, character classes, the unit rule (and the experimental GPT-4 rule), newline-aligned cut points |
| `io.hpp` | Memory-mapped files, escaping, reading counts files, reading stdin lines |
| `bpe_core.hpp` | Symbols and pairs, candidate ordering (count desc, pair asc), merging a word, the split checksum |
| `bpe_train.hpp` | `Output` (merges/log/vocab files) and the three merge loops |
| `bpe_train_t.hpp` | Templated copy of `incremental_par` (map type as a parameter) |
| `tokenizer.hpp` | `Tokenizer`: loads merges (optionally only the first N), encodes units and lines |
| `chunk.hpp` | `is_word`: the word test shared by `count_chunks` and `encode_xw` |
| `flat_map.hpp` | `flat::FlatMap`: open addressing, dense entries, backward-shift erase |

---

## 5. Python scripts

Run inside the venv (`source env.sh` from the project root, or activate `venv/`).

### `data/get_sangraha.py` — training corpora
```bash
python get_sangraha.py --lang hin --train-gb 5   --test-mb 50
python get_sangraha.py --lang eng --train-gb 1   --test-mb 10
python get_sangraha.py --lang mar --train-gb 1.5 --test-mb 15
```
Streams AI4Bharat Sangraha (verified) for one language; NFC-normalises each
document; every 100th document goes to the held-out test file until its budget
is full. `--lang`: Sangraha language code; `--train-gb` / `--test-mb`: size
budgets. Output (next to the script): `data/sangraha/<lang>.train.txt`, `<lang>.test.txt`. Needs a
Hugging Face login.

### `data/get_flores.py` — evaluation set
```bash
python get_flores.py
```
Downloads FLORES+ devtest for English, Hindi and Marathi into
`data/flores/{eng,hin,mar}.txt`, one sentence per line, aligned (line i is the
same sentence in all three; checked). Needs a Hugging Face login and acceptance
of the FLORES+ terms. Evaluation only — never train on it.

### `bpe/mix_counts.py` — mix word-level counts files
```bash
python mix_counts.py <out.counts.tsv> <a.counts.tsv>:<share> <b.counts.tsv>:<share> ...
```
Combines per-language counts files at target shares of units (e.g. Hindi 0.6,
Marathi 0.2, English 0.2). Counts are scaled up, never down (smallest
multiplier = 1); units present in several files are added. Output has the same
format and order as `count_words`. Holds everything in memory — fine for word
counts (~8M units), not for chunk files (`train_xw` mixes those itself).

### `bench/run.py` — the benchmark
```bash
python run.py --data ../data/flores --out ../results/x.csv \
  [--tokenizers T1 T2 ...] [--langs eng hin mar] [--procs 8]
```
Runs every tokenizer over every language file `<data>/<lang>.txt` (aligned line
by line) and writes one CSV row per (tokenizer, language): sentences, words,
tokens, bytes, fertility (tokens ÷ words), bytes per token, time, and parity
against English (ratio of sums, plus per-sentence median and p90). Default
tokenizers: cl100k (GPT-4), o200k (GPT-4o), BLOOM, XLM-R.

Tokenizer names:

| Name | Meaning |
|---|---|
| `tiktoken:<encoding>` | an OpenAI tokenizer, e.g. `tiktoken:o200k_base` |
| `hf:<repo>` | a Hugging Face tokenizer, e.g. `hf:bigscience/bloom` |
| `ours:<merges.tsv>` | our word-level tokenizer, via `bpe/encode` |
| `ours-gpt4:<merges.tsv>` | ours with the GPT-4 pre-tokeniser (`BPE_PRETOK=gpt4`) |
| `ours-xw:<merges.tsv>@<N>` | our cross-word tokenizer with N stage-1 merges, via `bpe/encode_xw` (quote it in zsh) |

`--procs`: worker processes for the library tokenizers (default 8; ours runs as
one C++ call per file).

### `bench/fertility.py` — harness core (imported by `run.py`)
`measure(name, lines)` returns token, word and byte totals plus per-sentence
counts for one tokenizer; library tokenizers run in a process pool, ours in one
encoder call. Text is NFC-normalised for our tokenizers. Words are counted the
same way for every tokenizer, so fertility is comparable.

---

## 6. Results files (`results/`)

Each CSV is one `bench/run.py` run on FLORES+ devtest; columns as described for `run.py`.

| File | Contents |
|---|---|
| `fertility.csv` | Baselines: GPT-4 (cl100k), GPT-4o (o200k), BLOOM, XLM-R |
| `fertility_ours.csv` | First result: `hin32k` (Hindi-only, 32k merges) |
| `fertility_mix.csv` | Experiment 1: data mixes M0–M3 (32k) |
| `fertility_vocab.csv` | Experiment 2: vocabulary sizes 16k–128k for M1. **Its 128k row is invalid** (measured with a truncated merges file); use `fertility_vocab128.csv` for 128k. |
| `fertility_vocab128.csv` | Experiment 2: the corrected 128k row |
| `fertility_pretok.csv` | Experiment 3: our pre-tokeniser vs GPT-4's split at vowel signs (M1 data) |
| `fertility_xw.csv` | Experiment 4: M1 vs cross-word tokenizers (transition points 28k and 24k) |

---

## 7. Reproducing the main results

From the project root, after downloading the data (section 5):

```bash
cd bpe
# Word counts per language (12 MPI ranks)
for L in hin eng mar; do
  mpirun -np 12 ./count_words_mpi ../data/sangraha/$L.train.txt ../work/$L.counts.tsv
done

# M1: Hindi : Marathi : English = 60 : 20 : 20, 32k merges
python mix_counts.py ../work/mixM1.counts.tsv ../work/hin.counts.tsv:0.6 \
  ../work/mar.counts.tsv:0.2 ../work/eng.counts.tsv:0.2
OMP_NUM_THREADS=8 ./train ../work/mixM1.counts.tsv ../work/mixM1 32000 incremental_par

# Cross-word: line-spread 1 GB samples, K = 3 chunks, stage 1 = first 28k M1 merges
awk 'NR % 5 == 0' ../data/sangraha/hin.train.txt > ../data/sangraha/hin.spread1g.txt
awk 'NR % 3 != 0' ../data/sangraha/mar.train.txt > ../data/sangraha/mar.spread1g.txt
./count_chunks ../data/sangraha/hin.spread1g.txt ../work/hinS.k3.chunks.tsv 3
./count_chunks ../data/sangraha/mar.spread1g.txt ../work/marS.k3.chunks.tsv 3
./count_chunks ../data/sangraha/eng.train.txt     ../work/eng1g.k3.chunks.tsv 3
awk 'NR<=28000' ../work/mixM1.merges.tsv > ../work/xwM1.stage1.tsv
OMP_NUM_THREADS=8 ./train_xw ../work/xwM1.stage1.tsv ../work/xwM1S_28k 32000 1000 \
  ../work/hinS.k3.chunks.tsv:0.6 ../work/marS.k3.chunks.tsv:0.2 ../work/eng1g.k3.chunks.tsv:0.2

# Benchmark on FLORES+
cd ../bench
python run.py --data ../data/flores --out ../results/final.csv --tokenizers \
  tiktoken:cl100k_base tiktoken:o200k_base hf:bigscience/bloom hf:FacebookAI/xlm-roberta-base \
  ours:../work/mixM1.merges.tsv "ours-xw:../work/xwM1S_28k.merges.tsv@28000"
```

Correctness checks used throughout (see sections 5 and 7 of the final report): equal checksums
between trainers and between trainer and encoder, `cmp` of counts files across
counters, and `encode … check` round trips.

Caution: never write a command's output over its own input
(`head -n 128000 X > X` empties X before reading it).
