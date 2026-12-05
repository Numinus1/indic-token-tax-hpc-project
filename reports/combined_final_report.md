---
title: "Indic Token Tax × HPC: Fewer Tokens, and What Each Token Costs to Serve"
---
<p class="byline">Rajas Joshi and Ekta Mourya · December 2026</p>

## Introduction

Large language models read and write text as tokens. For the same sentence, Indian languages need several times as many tokens as English, so they pay more per request, fit less text into a context window and wait longer for answers. This is the Indic token tax. This report attacks it from two sides, which multiply:

**cost per answer, relative to English = token ratio × serving penalty**

- **Part 1, the C++ tokenizer (Rajas Joshi), reduces the token ratio.** A byte-level BPE tokenizer was built from scratch in C++, made fast with OpenMP, MPI, a better algorithm and a cache-friendly hash map, and used to test what reduces the tax at its source. A 32,000-token tokenizer brings Hindi to 1.08 times a fixed English reference, against 4.8 times for GPT-4's tokenizer.
- **Part 2, GPU serving (Ekta Mourya), measures and reduces the serving penalty.** A real model was served with vLLM on one NVIDIA T4 under load. Malayalam needs 7.2 times English's tokens but costs 18.9 times as much to serve; prefill scheduling and a content-fair scheduler recover much of the difference.

|  | Part 1: C++ tokenizer | Part 2: GPU serving |
| --- | --- | --- |
| Question | How few tokens can a language need? | What does each token cost to serve? |
| Hardware | One 12-core laptop CPU | One NVIDIA T4 GPU |
| Languages | Hindi, Marathi, English | English, Hindi, Bengali, Tamil, Malayalam |
| Benchmark | FLORES+ devtest, 1,012 aligned sentences | FLORES+ devtest, same sentence IDs |
| HPC methods | OpenMP, MPI, Amdahl's law, profiling, data layout | Roofline, KV cache, chunked prefill, quantisation, scheduling |
| Code | HindiOptimizedTokenizer: [github.com/Numinus1/indic-token-tax-hpc-project](https://github.com/Numinus1/indic-token-tax-hpc-project) | IndicFairServing: [github.com/ekta-mourya/tokenizer-tax-t4](https://github.com/ekta-mourya/tokenizer-tax-t4) |

Each part is self-contained, with its own numbering. A shared conclusion joins them. Appendix A supports Part 1 only, and Appendix B supports Part 2 only.


<h1 class="part">Part 1 · The C++ tokenizer: reducing the tax at its source</h1>
<p class="byline">Rajas Joshi</p>

## 1.1 Summary

**The problem.** LLM tokenizers split Indian-language text into far more tokens than English. On the FLORES+ benchmark, GPT-4's tokenizer needs 4.77 times as many tokens for Hindi as for the same sentences in English, and GPT-4o's still needs 1.57 times as many.

**The approach.** A byte-level BPE tokenizer was built from scratch in C++ and trained on 5.1 GB of Hindi, 1.5 GB of Marathi and 1 GB of English, with OpenMP and MPI for counting, an incremental, parallel merge loop for training, and a cache-friendly hash map. Four experiments then tested what reduces the tax: the training-data mix, the vocabulary size, the pre-tokenizer rule, and merges that cross word boundaries.

| Result | Number |
| --- | --- |
| Hindi tokens on FLORES+ (32k vocabulary): word-level M1 → cross-word | 33,629 → 28,894 (−14.1%) |
| Hindi cost relative to a fixed English reference | 1.25 → 1.08 (GPT-4o: 1.57) |
| Hindi tokens vs. BLOOM (~250k vocabulary) and GPT-4o (~200k) | 28,894 vs. 35,039 and 42,247 |
| Training a 32k tokenizer on full Hindi: serial incremental → parallel → + flat hash map | 32.25 s → 7.52 s → 5.18 s (6.2×) |
| Naive merge loop (8 threads) vs. serial incremental loop, 10 MB sample | 67.6 s vs. 0.37 s (about 180×) |
| Counting 5.1 GB of Hindi: serial → 12 OpenMP threads → 12 MPI ranks → 12 threads with a flat hash map | 28.1 s → 5.12 s → 4.55 s → 4.10 s |

**What mattered most.** On the engineering side, a better algorithm gave far more than any number of threads, and memory layout gave the last 1.5×. On the tokenizer side, the pre-tokenizer rule mattered most: splitting words at vowel signs, as GPT-4's tokenizer does, doubles Hindi's token count on its own. Cross-word merges gave Hindi its largest single gain (14%).

## 1.2 The Indic token tax

A language that needs more tokens for the same content pays more per request, fits less text into a fixed context window, and takes longer to generate. Two measures capture this:

**fertility = tokens ÷ words**

**parity(language) = total tokens for all sentences in that language ÷ total tokens for the same sentences in English**

FLORES+ provides the same 1,012 sentences in each language, so parity compares identical content. It is a ratio of sums, so short sentences with extreme ratios do not dominate; parity 1 means no tax.

<figure><img src="fig1.png"/><figcaption>results/fertility.csv · FLORES+ devtest, 1,012 sentences per language</figcaption></figure>

| Tokenizer | Vocabulary | English fertility | Hindi fertility | Marathi fertility |
| --- | --- | --- | --- | --- |
| GPT-4 (cl100k) | ~100k | 1.26 | 5.12 | 7.36 |
| GPT-4o (o200k) | ~200k | 1.24 | 1.67 | 2.62 |
| BLOOM | ~250k | 1.27 | 1.38 | 1.79 |
| XLM-R | ~250k | 1.42 | 1.51 | 2.00 |

1. **The tax comes from what a tokenizer learned, not from the script.** All four read the same 3-byte Devanagari characters, yet GPT-4 needs 5.12 tokens per Hindi word and BLOOM 1.38. What differs is how many vocabulary slots each spent on Hindi, which its training data and pre-tokenizer decide.
2. **GPT-4's pre-tokenizer splits Hindi words apart.** Its word rule accepts only Unicode letters, and Devanagari vowel signs and the virama are marks, so `␣नमस्ते` is cut into `␣नमस`, `्त` and `े` before BPE runs. GPT-4o's rule includes marks.
3. **Vocabulary slots are shared, and fertility can mislead.** XLM-R spreads its vocabulary over about 100 languages and has the worst English fertility. Marathi has higher fertility than Hindi but lower parity under BLOOM and XLM-R, because it says the same thing in fewer, longer words.

The best of these use 200,000 to 250,000 tokens. The question for this part: how far can a much smaller tokenizer, trained with a fair share of Indic text, reduce the tax, and how fast can it be built?

## 1.3 How BPE works

Byte-pair encoding (BPE) learns a vocabulary by repeatedly merging the most frequent pair of adjacent symbols in the training text. A byte-level tokenizer starts from the 256 possible bytes, so any text can be encoded; an English letter is 1 byte in UTF-8 and a Devanagari letter 3. On the sequence `A B C D A B Y Q A B F E F E A B F E`:

| Step | Most frequent pair (count) | New token | Sequence after the step |
| --- | --- | --- | --- |
| 1 | A B (4) | Z1 = `0x100` | `Z1 C D Z1 Y Q Z1 F E F E Z1 F E` |
| 2 | F E (3) | Z2 = `0x101` | `Z1 C D Z1 Y Q Z1 Z2 Z2 Z1 Z2` |
| 3 | Z1 Z2 (2) | Z3 = `0x102` | `Z1 C D Z1 Y Q Z3 Z2 Z3` |

Merges build on earlier merges; ties go to the smaller pair, so the same input always gives the same merges; N merges give a vocabulary of 256 + N. The tokenizer is simply the ordered list of merges.

**Units.** Before counting pairs, a fixed rule, the pre-tokenizer, cuts the text into units, and tokens never cross a unit boundary. A unit is an optional single space plus a run of letters, or up to 3 digits, or one punctuation mark, or one other whitespace character (examples in A1). Vowel signs, the virama and the nukta count as part of the word, unlike GPT-4's rule. Because pairs never cross units, training needs only each distinct unit and its count: 5.1 GB of Hindi becomes 4.33 million distinct units instead of 447 million occurrences.

## 1.4 Data, evaluation and system design

Training text comes from the verified subset of AI4Bharat's Sangraha corpus (sizes in A2); every 100th document is held out. All text is normalised to Unicode NFC. Evaluation uses FLORES+ devtest, never used for training. Parity divides by each tokenizer's own English count, which flatters a tokenizer that is bad at English, so results also report Hindi tokens ÷ a **fixed English reference**: the 26,873 tokens GPT-4o needs for the English sentences. All runs used one Apple Silicon laptop with 12 cores (8 performance, 4 efficiency) and 24 GB of RAM, clang++ with OpenMP, Open MPI and C++20 at -O3; timings are single runs from a warm file cache.

The system is a chain of small C++ programs joined by plain text files: counters turn a corpus into a counts file, trainers turn counts into merges, encoders turn text into tokens, and a Python harness benchmarks the result.

<figure><img src="fig2.png"/><figcaption>pipeline · word-level path on the left, cross-word branch on the right</figcaption></figure>

Every counter writes the same lines in the same order, so outputs can be compared byte for byte. Counters memory-map the corpus and use views into it as hash-map keys, so no string is allocated per word. Ties between pairs break on the smaller pair key, so merges never depend on thread count. Every faster version was checked against a slower reference before its timings were trusted (A3).

## 1.5 Parallel counting

The serial counter reads 447 million units into a hash map of 4.33 million distinct ones in 28.1 s. Each unit cost about 75 ns on the full corpus but 46 ns on a 10 MB sample, whose small map fits in the CPU caches: most lookups on the full corpus wait for main memory.

Three parallel designs cut the corpus into 256 pieces at line breaks and give workers whole pieces. OpenMP v1 shards every occurrence into per-thread shard maps; OpenMP v2 and MPI count into one map per worker and then give each distinct word to an owner, hash(word) mod T. v2 is MPI's strategy in shared memory, so the two differ only in shared memory against messages (`MPI_Alltoallv`). All three produce a file byte-identical to the serial one.

|  | OpenMP v1 | OpenMP v2 | MPI |
| --- | --- | --- | --- |
| Counting | T shard maps per thread; each occurrence hashed twice | one map per thread | one map per rank |
| Sharding | per occurrence | per distinct word, after counting | per distinct word, after counting |
| Combining | thread s adds up shard s from every thread | each word's owner adds up its entries | entries exchanged with `MPI_Alltoallv`, added by the owner |
| Sort and write | one serial sort | owners sort shards; writer merges | ranks sort shards; rank 0 merges |

<figure><img src="fig3_flat.png"/><figcaption>measured · full Hindi corpus (5.11 GB), single warm runs; flat-map lines from section 1.7</figcaption></figure>

| Phase at 12 workers (s) | OpenMP v1 | OpenMP v2 | MPI | v2 + flat map |
| --- | --- | --- | --- | --- |
| Count | 4.13 | 3.46 | 3.26 | 2.54 |
| Combine | 0.27 | 0.22 | 0.24 | 0.14 |
| Sort and write | 2.07 | 1.43 | 1.01 | 1.42 |
| **Total** | **6.52** | **5.12** | **4.55** | **4.10** |

- **The serial tail sets the limit.** v1's count phase ran 6.8 times faster on 12 threads, the whole program only 4.8 times: one thread sorting and writing 4.33 million words takes about 2 s at every thread count, 32% of the 12-thread run, which by Amdahl's law caps v1 near 15×.
- **Shard per distinct word, not per occurrence.** v1 hashes every occurrence twice; v2 once. That saved 2.2 s at one thread and, with parallel sorting, took 12 threads from 6.52 s to 5.12 s.
- **MPI still won with matched designs,** until the flat map (section 1.7). Messages were cheap on one machine (159 to 319 MB in under 0.8 s). MPI's count phase pulled ahead as workers were added, which fits contention on something threads share and processes do not, such as the memory allocator; this was not profiled.
- **Scheduling.** Static scheduling was expected to leave the 4 threads on efficiency cores far behind, but all 12 finished within 2.5% of each other. The efficiency cores really are slower (4 threads took 56.8 s confined to them, 9.1 s on performance cores); macOS moves threads between core types, so the imbalance averages out. On a cluster with pinned threads this would differ, and dynamic scheduling remains the safe default.

## 1.6 Parallel training

The naive merge loop recounts every pair in every word for each merge. Counting parallelises well, but the per-thread maps must then be combined on one thread:

| Threads (10 MB sample, 3,000 merges) | Count | Combine | Total | Speedup |
| --- | --- | --- | --- | --- |
| 1 | 7.02 s | 0.00 s | 8.46 s | 1.00× |
| 4 | 3.21 s | 2.72 s | 6.66 s | 1.27× |
| 8 | 2.45 s | 3.53 s | 6.54 s | 1.29× |
| 12 | 2.63 s | 3.74 s | 6.96 s | 1.22× |

The serial combine grew from nothing to the largest phase; for 32,000 merges, 8 threads took 67.6 s with fewer than 3 threads busy on average. The naive loop was not run on the full corpus: its cost grows with the number of distinct words (59,895 in the sample, 4.33 million in full), which projects to about 1–2 hours on one thread.

The **incremental loop** counts pairs once, keeps the counts up to date, and on each merge rewrites only the words that contain the winning pair, found through an index from pairs to words, with a heap giving the next winner. Serially it ran the same 32,000 merges in 0.37 s, about 180 times faster, visiting about 23 words per merge instead of all 59,895. On the full corpus it took 32.25 s. Three changes then made it parallel and faster:

- **Update only what changed:** this alone took one thread from 32.25 s to 15.00 s.
- **Private deltas:** each thread records count changes in its own map, folded into the shared counts after the merge, so no locks are needed.
- **Parallel only when it pays:** a merge's word updates run on all threads only if it touches at least a threshold number of words (an OpenMP `if` clause, checked per merge).

With a threshold of 20,000, scaling stopped near 8 threads (15.00 s on one thread, 8.00 s on 12; figure in section 1.7): only 351 merges were large enough to run in parallel, and the 1.9 s fold stayed serial.

<figure><img src="fig4.png"/><figcaption>measured, threshold sweep · full Hindi corpus, 32,000 merges, 8 threads, single runs</figcaption></figure>

Starting a parallel region costs about 72 µs, measured from the 27,557 extra parallel merges between thresholds 1,000 and 1. Above the optimum, big merges are left serial; below it, that fixed cost outweighs the work. A sampling profile of the 1-thread run put 88% of the time in applying merges, and 59% of that in `unordered_map` lookups walking linked bucket chains, which led to section 1.7.

## 1.7 A flat hash map

`std::unordered_map` stores every entry in its own heap node, so each lookup makes at least two jumps to unrelated memory. Our `flat::FlatMap` keeps a dense vector of entries and a power-of-two table of 4-byte indices into it; a lookup hashes the key and probes forward slot by slot, usually within one cache line. Three details matter for training:

- **Backward-shift erase,** so lookups do not slow down as merges remove pairs.
- **Clear in proportion to size,** so the per-thread delta maps, emptied after every merge, cost only the entries they used.
- **Reserve once,** so the shared pair map never rehashes mid-run.

The training loop was templated on the map type, so both maps run identical logic, and timed at 1 to 12 threads with threshold 1,000 (all 15 runs gave identical merges):

<figure><img src="fig_train_flat.png"/><figcaption>measured · full Hindi counts, 32,000 merges, single runs; threshold-20,000 line and serial loop from the earlier runs</figcaption></figure>

| At 12 threads | Apply merges (s) | Fold deltas (s) | Merge loop total (s) |
| --- | --- | --- | --- |
| Templated copy, standard map | 3.05 | 2.04 | 7.72 |
| Flat map, grows as needed | 2.35 | 2.23 | 6.55 |
| Flat map, reserved for 2^25 pairs | **2.33** | **0.95** | **5.22** |

- **The flat map made applying merges about 24% faster,** with or without a reserve.
- **Reserving halved the fold:** without it, each doubling of the table happens inside the fold, which is serial. The reserved flat map is the fastest trainer at every thread count.
- **Every version stops scaling after about 4 threads:** only 4,443 of the 32,000 merges are large enough to run in parallel, and popping, de-duplicating, folding and pushing stay serial.

An earlier 8-thread run gave 7.59, 6.39 and 5.18 s; the sweep reproduced it within 4%. The whole training history went from 32.25 s serial to about 5.2 s (6.2×).

**The flat map in parallel counting.** `count_words_flat` runs OpenMP v2's design with either map. Against a same-day `std` run, the flat map counted 1.45× faster on 1 thread (29.73 → 20.47 s) and 1.25× faster on 12 (5.11 → 4.10 s), beating MPI's 4.55 s; it is the fastest counter at every thread count. With no allocation per word, threads now beat processes, which fits the allocator-contention explanation in section 1.5 without proving it. Unlike in training, reserving did not help (within 5%): doublings re-insert about 9M entries against 447M lookups, and they happen in parallel inside each thread's count rather than in a serial step. The one-thread write, 1.3 s at every thread count, is now 32% of the 12-thread run. A fuzz test of 10 million random operations against `std::unordered_map` confirmed correctness.

## 1.8 Reducing the tax

Each experiment changes one thing, trains new 32k tokenizers in seconds, and measures them on FLORES+. Hindi is the target; Marathi and English are tracked so that Hindi's gain is not bought silently from them. A Hindi-only tokenizer is best on Hindi but poor on English (A5).

**Experiment 1: the data mix.** Per-language counts were combined at target shares of word occurrences.

| Tokenizer (32k) | Hindi : Marathi : English | Hindi tokens | Marathi tokens | English tokens | All three |
| --- | --- | --- | --- | --- | --- |
| hin32k (M0) | 100 : 0 : 0 | **32,290** | 45,656 | 47,736 | 125,682 |
| **M1** | 60 : 20 : 20 | 33,629 | 31,624 | 32,960 | 98,213 |
| M2 | 40 : 30 : 30 | 34,602 | 31,306 | 32,130 | 98,038 |
| BLOOM (~250k) |  | 35,039 | 33,415 | 27,416 | 95,870 |
| GPT-4o (~200k) |  | 42,247 | 48,783 | 26,873 | 117,903 |

Giving up 40% of the training data costs Hindi only 4%: the merges it loses are for rare words. M1 at 32k beats BLOOM at ~250k on both Indic languages and loses on English by about 20%. M1 became the reference.

**Experiment 2: vocabulary size.** The first k lines of one 128k merges file are exactly a k-merge tokenizer, so one 16.7 s run gave every size.

| Vocabulary | Hindi fertility | Marathi fertility | English fertility | Hindi ÷ fixed English |
| --- | --- | --- | --- | --- |
| 16k | 1.44 | 1.90 | 1.74 | 1.35 |
| 32k | 1.33 | 1.70 | 1.52 | 1.25 |
| 64k | 1.26 | 1.54 | 1.39 | 1.18 |
| 128k | 1.22 | 1.43 | 1.30 | 1.14 |
| BLOOM ~250k | 1.38 | 1.79 | 1.27 | 1.30 |

Each doubling gains less, and the language furthest from one token per word gains most (32k to 128k: Marathi −16%, English −14%, Hindi −8%; we had predicted Hindi would gain most). At half BLOOM's vocabulary, ours matches it on English and beats it clearly on Hindi and Marathi.

**Experiment 3: the pre-tokenizer rule.** Retraining the M1 data with GPT-4's mark-splitting rule, everything else fixed, took Hindi from 33,629 to 66,660 tokens (×1.98) and Marathi ×2.11, while English improved slightly (A4). The rule alone is worth about two times.

**Experiment 4: cross-word merges.** Hindi expresses much of its grammar with separate short words (`के`, `को`, `में`, `है`), so letting tokens cross a space should help it most. Stage 1 is ordinary BPE for the first N merges; stage 2 learns the remaining merges on chunks of up to three words, so the vocabulary stays at 32,000 (design in A6).

| 32k tokenizer | Hindi tokens | Marathi tokens | English tokens | Hindi ÷ fixed English | All three |
| --- | --- | --- | --- | --- | --- |
| M1 (word-level) | 33,629 | 31,624 | 32,960 | 1.25 | 98,213 |
| **Cross-word, N = 28,000 (4k phrase slots)** | 28,894 | **31,813** | **31,293** | 1.08 | **92,000** |
| Cross-word, N = 24,000 (8k phrase slots) | **28,642** | 31,923 | 31,472 | **1.07** | 92,037 |

- **Hindi drops 14.1% and English 5.1%;** Hindi now needs fewer tokens than the same text in English with the same tokenizer. Marathi, which builds grammar into words, loses 0.6%.
- **The first 4,000 phrase slots capture almost all the benefit;** N = 28,000 was kept.
- **The top merges are Hindi grammar words:** `␣के␣लिए` (for), `␣है␣कि` (is that), `␣के␣साथ` (with), with `␣of␣the` among them.

<figure><img src="fig5.png"/><figcaption>results/fertility*.csv · FLORES+ devtest, Hindi, 1,012 sentences</figcaption></figure>

**What fewer tokens buy at inference.** No model was trained, so this is arithmetic. A model's work per text scales with its token count: 14.1% fewer Hindi tokens than M1 (32% fewer than GPT-4o) means 14% less per-token computation and key-value cache, 1.16 times as much Hindi in a fixed context window, and about 26% less attention work (0.859 × 0.859 = 0.74). Vocabulary size has its own cost: the embedding table and output layer each hold **vocabulary size × model width** parameters, and the output layer costs about **2 × vocabulary size × model width** operations per token. At width 4,096 that is 132M parameters and 0.26 GFLOP per token at 32k, against 1.02B and 2.05 GFLOP at 250k, roughly 15% of a 7B model's 14 GFLOP per token. A small vocabulary that spends its slots well is cheaper twice over. Part 2 measures what tokens actually cost on a GPU.

## 1.9 Limitations and conclusion

No model was trained, so the savings are arithmetic until a model uses this tokenizer. Timings are single runs; repeat runs of the same settings agreed within 2–4%, and token counts are deterministic. There is one test set, one data source, three languages and one 12-core laptop. Further limitations, dropped ideas and skipped measurements are in A7.

The Indic token tax is large in older tokenizers and largely a design choice. With everything else fixed, the pre-tokenizer rule alone doubled Hindi's token count; a 32,000-entry tokenizer trained on a sensible mix beat 200k- and 250k-entry tokenizers on Hindi and Marathi; and spending 4,000 of its slots on phrases brought Hindi to 1.08 times the English reference. The engineering made these experiments cheap: first a better algorithm, then parallelism, then memory layout, and every faster version produced exactly the same tokenizer as the one before it.


<h1 class="part">Part 2 · Measuring and reducing the tokenizer tax in Indian-language LLM serving on an NVIDIA T4</h1>
<p class="byline">Ekta Mourya</p>

## Abstract

On one NVIDIA T4, serving the same content in Malayalam costs 18.9× what it costs in English, although Malayalam needs only 7.2× as many tokens.

We served Qwen2.5-1.5B-Instruct (FP16) with vLLM 0.32.0 on a free Colab T4 and load-tested content-matched FLORES+ prompts in English, Hindi, Bengali, Tamil and Malayalam at 1 to 64 concurrent users. The slope of log(cost multiplier) against log(token ratio) rises from 1.07 at one user to 1.49 at 64 users, so cost grows faster than token count (H1 supported). Long Indian-language prompts also slow English users on the same GPU: English p95 time to first token rose from 0.52 s to 5.34 s (H2 supported). The bottleneck is prefill compute, not KV-cache memory, which never passed 39% use.

A 512-token chunked-prefill budget cut that delay by 82–83% for both languages at no throughput cost. We then built a language-aware scheduling gateway: a published token-fair scheduler (VTC) gave English 59% of content throughput (Jain index 0.51), while our content-fair version kept all five languages near equal shares (Jain 0.98–1.00). That was free under balanced demand (+11.3% throughput) but cost 56.8% of throughput when 60% of users were English, so H3 is only partly supported.

## 2.1 Project objective: measure what the tokenizer tax really costs a GPU server, and reduce it

The goal is to measure how the tokenizer tax on Indian languages turns into latency, capacity and cost on a real LLM server, explain it with HPC reasoning, and test which serving changes reduce it.

**Problem.** Open-weight LLM tokenizers split Indian-language text into several times more tokens than English for the same content. Earlier work treats this tax as a linear cost (Petrov et al., 2023; Ahia et al., 2023). On a server, longer sequences need more prefill compute, more KV-cache memory and longer batch steps, so cost per answer may grow faster than token count, and long requests may slow other users on the same GPU.

| Hypothesis (fixed before the runs) | Supported if |
| --- | --- |
| H1: cost per answer grows faster than the token ratio under load | 95% CI of the slope of log(cost multiplier) on log(token ratio) lies above 1 at high load |
| H2: long Indian-language requests raise English latency in mixed batches | English p95 latency is worse in a mixed batch |
| H3: a content-fair scheduler is the fairest policy across languages | Content-VTC has the highest Jain index with ≤ 10% loss of total throughput vs first come, first served |

**Scope.** One model, one GPU, five languages, the vLLM engine. Out of scope: changing tokenizers, answer quality, other GPUs.

## 2.2 Starting point: on vLLM's defaults, every Indian language breaks the latency target at just 8 users

The baseline (A0) is vLLM 0.32.0 with default settings (prefix caching on, chunked prefill on, 92% of GPU memory, a 362,912-token KV cache). Every approach is compared with A0 at the same language, load and workload.

**Workload.** Each request asks the model to continue 8 consecutive FLORES+ devtest sentences, with the same sentence IDs in every language. English output is 128 tokens, scaled by each language's token ratio, with end-of-sequence ignored, so every language generates the same amount of content. Users run a closed loop at 1, 8, 32 and 64 concurrency: 15 s warm-up, 60 s measured. The target (SLO) is p95 time to first token (TTFT) ≤ 2 s and p95 time per output token (TPOT) ≤ 100 ms.

| Language | Tokens vs English | Content tok/s, 1 user | Content tok/s, 64 users | p95 TTFT, 8 users | Most users within SLO |
| --- | --- | --- | --- | --- | --- |
| English | 1.00× | 62.8 | 1,441.0 | 0.33 s | ≥ 64 |
| Hindi | 4.42× | 12.9 | 162.2 | 2.08 s | 1 |
| Bengali | 5.03× | 11.3 | 114.1 | 2.43 s | 1 |
| Tamil | 6.11× | 9.2 | 102.3 | 3.52 s | 1 |
| Malayalam | 7.23× | 7.5 | 76.2 | 4.97 s | 1 |

Content throughput is output tokens divided by the language's token ratio, so every row is measured per unit of meaning. At 64 users English serves 18.9× more content per second than Malayalam.

<figure><img src="ek_fig1.png"/><figcaption>Figure 1. Content served per second at 1–64 users, baseline A0. English scales with load; the Indian languages flatten early.</figcaption></figure>

## 2.3 Hardware: one free Colab T4, whose ridge point of about 203 FLOP/byte frames every result

| Item | Value |
| --- | --- |
| GPU | 1 × NVIDIA Tesla T4 (Turing), 15 GiB GDDR6, compute capability 7.5, 40 SMs, 70 W |
| Peak FP16 / memory bandwidth | 65 TFLOP/s / 320 GB/s (NVIDIA datasheet) |
| CPU / RAM | Intel Xeon 2.0 GHz, 2 vCPUs / 12 GiB, no swap |
| Software | Ubuntu 24.04, Python 3.13, driver 580.82.07 (CUDA 13.0), vLLM 0.32.0 |
| Model | Qwen/Qwen2.5-1.5B-Instruct, FP16 (`--dtype half`), max length 4,096 |

Three hardware limits shape the results. The T4 has no BF16 and no FlashAttention 2, so the model runs in FP16 with a Triton attention kernel. It has no FP8, which ruled out an FP8 KV cache. The client, HTTP server and vLLM scheduler share 2 vCPUs, which can add CPU-side delay at 64 users. Its ridge point is 65 TFLOP/s ÷ 320 GB/s ≈ 203 FLOP/byte: below that arithmetic intensity, a kernel is memory-bound.

## 2.4 Approaches attempted: five changes, each tested alone against the baseline

| ID | Change | HPC reason | Outcome |
| --- | --- | --- | --- |
| A1 | AWQ 4-bit weights | Fewer bytes read per decode step; more room for KV cache | Helped English far more than Malayalam |
| A2 | Chunked-prefill budget of 2,048 and 512 tokens | Load balancing: split long prefills so other users' decode steps keep running | Best fix: −81% to −83% English first-token wait |
| A3 | Prefix caching off (it is on by default) | Measures the value of reusing a shared prompt prefix | The default cache is worth 34% of English throughput |
| A4a / A4b | GPU memory 0.95 / FP8 KV cache | More KV capacity | No benefit / engine fails on a T4 |
| A5 | Language-aware scheduling gateway (ours) | Fair queueing: charge each language per unit of content | Fair in both workloads; costs throughput under skew |

**A5 design.** Fair schedulers such as VTC (Sheng et al., 2024) keep a counter per client and serve the least-served client next, charging prompt tokens + 2 × output tokens. Charged per token, a Malayalam user uses up a fair share about 7× sooner than an English user for the same content. Our gateway sits in front of vLLM, treats each language as a client, keeps at most 16 requests on the GPU and queues the rest. It runs three policies: first come, first served (FCFS); token-VTC, the published method; and content-VTC, which divides each charge by the language's token ratio. A client returning from idle has its counter lifted to the lowest active counter, so idle time cannot be saved up. The gateway also serves a live dashboard and can switch policy while running.

**A5 setup.** 50 users, each fixed to one language; 30 s warm-up and 90 s measured per policy; two workloads: equal demand (10 users per language) and skewed demand (30 English, 5 per Indian language). Fairness is the Jain index of content throughput across the five languages: 1 means every language gets the same, 1/5 means one gets all.

## 2.5 Performance analysis: Indian-language serving is limited by prefill compute, not memory

### 2.5.1 Methodology

- **Tokenizer tax:** Qwen2.5 tokens for all 1,012 FLORES+ devtest sentences per language. Malayalam needs 13.4 tokens per word and 0.75 characters per token; below one character per token, the tokenizer is falling back to byte-level pieces.
- **Benchmark:** an asynchronous streaming client records the first and last token of every request; vLLM's /metrics (KV-cache use, running and waiting requests, preemptions) is sampled every second.
- **Windowed throughput:** only tokens generated inside the measured window count, spread evenly between a request's first and last token. Counting by send time gave identical numbers at different loads, because one Malayalam request could last almost the whole window.
- **H1 test:** cost multiplier = English content throughput ÷ the language's, at the same load; slope b of log(multiplier) on log(token ratio); 95% CI from 1,000 bootstrap resamples of languages.
- **Capacity model:** KV cache per token = 2 × 28 layers × 2 KV heads × 128 head dim × 2 bytes = 28,672 bytes.

### 2.5.2 Before optimisation: where the time goes

KV memory was never the bottleneck: peak KV use was 6% for English and 39% for Malayalam at 64 users, with no preemptions in any run. Prefill was. An 8-sentence prompt is about 220 tokens in English and about 1,580 in Malayalam, and Malayalam p95 TTFT rose from 0.61 s at 1 user to 16.6 s at 32 users, against 0.08 s to 0.44 s for English.

The roofline explains why. A decode step at batch size B does about 2 × 1.54 B × B FLOPs while reading about 3.1 GB of FP16 weights: an intensity of roughly B FLOP/byte, far below the 203 FLOP/byte ridge even at 64 users, so decode is memory-bound. Prefill of a 1,580-token Malayalam prompt has an intensity of about 1,580 FLOP/byte, well past the ridge, so it is compute-bound and batching cannot hide it.

<figure><img src="ek_fig2.png"/><figcaption>Figure 2. Decode steps (circles) sit far left of the 203 FLOP/byte ridge (dotted): memory-bound. Indian-language prefills (triangles) sit near 1,000 FLOP/byte and beyond: compute-bound.</figcaption></figure>

### 2.5.3 After optimisation

| Change vs A0 | Workload | English | Malayalam |
| --- | --- | --- | --- |
| A1 AWQ 4-bit | 8 users | Content +69.5%, TPOT −41.9% | Content +33.2%, TPOT −28.2% |
| A1 AWQ 4-bit | 64 users | Content +23.1% | Content +7.3% |
| A2 budget 2,048 | Mixed, 32 users | TTFT 5.34 → 1.01 s (−81%) | TTFT 8.01 → 1.90 s (−76%) |
| A2 budget 512 | Mixed, 32 users | TTFT 5.34 → 0.91 s (−83%) | TTFT 8.01 → 1.45 s (−82%), content −2.3% |
| A3 caching off | 16 users, shared prefix | Content −34%, TTFT +27%, TPOT +44% | Within run-to-run noise |
| A4a memory 0.95 | 64 users | Content −14.6% | Content −24.7% |

AWQ speeds up memory-bound decode, a bigger share of English work, so it widens the gap. The shared prefix is about 550 of 770 tokens in an English prompt but 550 of 2,130 in Malayalam, so caching saves English far more. More KV memory had nothing to fix.

## 2.6 Results and observations: H1 and H2 hold; H3 holds only when demand is balanced

**H1: the tax compounds with load.** The slope b is 1.07 (95% CI 1.04–1.13) at 1 user, 1.25 (1.23–1.43) at 8, 1.41 (1.36–1.65) at 32 and 1.49 (1.01–1.57) at 64. The interval stays above 1 at every load, so H1 is supported. At 64 users the cost multipliers are 8.9× (Hindi), 12.6× (Bengali), 14.1× (Tamil) and 18.9× (Malayalam), against token ratios of 4.4× to 7.2×. The 64-user interval is wider because Tamil and Malayalam completed few requests per window at that load.

**H2: Indian-language requests slow English users.** With 16 English users alone, English p95 TTFT was 0.52 s and p95 TPOT 24.5 ms. Mixed with Malayalam at 32 users, they rose to 5.34 s (+918%) and 95.3 ms (+289%). H2 is supported. A2's 512-token budget removed most of this spillover (Section 2.5.3).

**H3: content-fair scheduling equalises languages, at a cost under skew.**

| Workload | Policy | Jain index | Total content tok/s | Worst language tok/s |
| --- | --- | --- | --- | --- |
| Equal demand | FCFS | 0.998 | 74.4 | 13.8 |
| Equal demand | Token-VTC | 0.514 | 142.4 | 10.8 |
| Equal demand | Content-VTC (ours) | 0.999 | 82.8 | 15.7 |
| 60% English | FCFS | 0.367 | 179.8 | 9.3 |
| 60% English | Token-VTC | 0.513 | 142.8 | 10.4 |
| 60% English | Content-VTC (ours) | 0.984 | 77.6 | 11.8 |

<figure><img src="ek_fig3.png"/><figcaption>Figure 3. 60% English demand. FCFS and token-VTC hand most of the GPU to English; content-VTC evens it out (Jain 0.98).</figcaption></figure>

**Equal demand.** FCFS was already fair, because equal users per language get equal slots. Content-VTC matched it, raised total throughput by 11.3% and lifted Malayalam from 13.8 to 16.2 tok/s. Token-VTC was the unfair policy: English took 58.7% of content throughput because its tokens are cheap, so measuring fairness in tokens builds the tax into the scheduler.

**Skewed demand.** FCFS gave English 72.6% of content throughput. Content-VTC brought every language to 15–22% and lifted Malayalam from 9.3 to 11.8 tok/s (+27%), but total throughput fell 56.8%, from 179.8 to 77.6 tok/s. Strict equality slows the cheap language to the pace of the most expensive one; fairness is per language, so the 30 English users shared one share and their p95 TTFT rose to 100 s.

TPOT stayed between 0.032 and 0.056 s under every policy: the GPU did the same work, and the scheduler only changed who got it. Verdict: H3 is partly supported. Gateway TTFT includes queueing behind the 16-slot cap, so it is not comparable with Section 2.2. Each policy ran once, so Jain differences below about 0.01 are within noise.

## 2.7 Conclusion: scheduling, not hardware, is the lever for fair Indian-language serving

On a T4, Malayalam costs up to 18.9× English to serve against a 7.2× token ratio, and the gap widens with load. The cause is prefill compute on prompts 4–7× longer, not KV memory. Those prefills also delay English users from 0.52 s to 5.34 s. A 512-token chunked-prefill budget removed 82–83% of that delay at no throughput cost, while quantisation widened the gap and extra memory did nothing. A scheduler that charges per unit of content made the GPU fair across languages, free under balanced demand but at 57% of throughput under skew, because a scheduler can redistribute GPU time but cannot add it.

**What we learnt about HPC.**

- **Measure in the unit that matters.** Per-token metrics hid most of the tax; per-content metrics exposed it and decided whether a scheduler was fair.
- **Find the bound before optimising.** The roofline predicted that AWQ would help English most and that more KV memory would help no one.
- **Scheduling is load balancing.** 512-token prefill chunks beat every memory and precision setting.
- **A fixed resource forces a trade-off.** On a saturated GPU, equal shares for an expensive client cost total throughput.
- **Method decides the result.** Counting throughput inside a fixed window, warm-up excluded, corrected numbers that send-time counts got wrong.

**Limits.** One run per setting, so only H1 has a confidence interval; one 1.5B model on one GPU; two CPU threads may inflate latency at 64 users.

**Future scope.** Give each language a guaranteed minimum share instead of strict equality, to bound the throughput cost under skew. Extend the gateway into a fair access layer over frontier-model APIs, whose tokenizers cannot be changed from outside: content-fair queueing (tested here), content-fair billing, routing each language to the model with the lowest cost per unit of content, and translating with a small Indic model so fewer tokens go upstream (designed). The first experiment is each provider's token ratio on the same FLORES+ sentences, and direct against translated answer quality.

### References

1. Petrov et al. (2023). Language Model Tokenizers Introduce Unfairness Between Languages. arXiv:2305.15425.
2. Ahia et al. (2023). Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models. arXiv:2305.13707.
3. Kwon et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP. arXiv:2309.06180.
4. Agrawal et al. (2024). Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. OSDI. arXiv:2403.02310.
5. Sheng et al. (2024). Fairness in Serving Large Language Models (VTC). OSDI. arXiv:2401.00588.
6. Williams, Waterman and Patterson (2009). Roofline: An Insightful Visual Performance Model for Multicore Architectures. Communications of the ACM.
7. NVIDIA Tesla T4 datasheet; FLORES+ dataset, openlanguagedata/flores_plus (Hugging Face).

**Reproducibility.** Code, summary results, figures and 41 tests: github.com/ekta-mourya/tokenizer-tax-t4 (release v1.0). run_capstone.ipynb runs every experiment in order on a Colab T4; the tests run without a GPU. Raw per-request data is kept outside the repository and is available on request.


<h1 class="part">Conclusion: the two parts together</h1>

**The tax is not fixed by the script, and it is not linear.** Part 1 showed that how many tokens a language needs is a design choice: the pre-tokenizer rule alone doubled Hindi's tokens, and a 32,000-entry tokenizer with a fair share of Hindi beat tokenizers six to eight times its size. Part 2 showed that each extra token costs more than the last under load: Malayalam's 7.2× token ratio became an 18.9× serving cost, because long prompts make prefill compute-bound.

**The two levers multiply.** On FLORES+, Qwen2.5's tokenizer needs 4.42 times English's tokens for Hindi, and at 64 users Hindi cost 8.9 times English to serve (Part 2). Part 1's cross-word tokenizer needs 28,894 tokens for the same Hindi sentences, 1.05 times the 27,621 that Qwen2.5 needs for English. If the 64-user slope of 1.49 held at that ratio, Hindi's serving cost would fall to about 1.05^1.49 ≈ 1.07 times English. This is a projection, not a measurement: it needs a model trained with Part 1's tokenizer, it assumes Part 2's slope holds for small ratios, and Part 1's tokenizer covers only Hindi, Marathi and English.

| Hindi vs English | Token ratio | Serving cost multiplier, 64 users |
| --- | --- | --- |
| Qwen2.5 tokenizer (Part 2, measured) | 4.42× | 8.9× |
| Part 1 cross-word tokenizer (projected) | about 1.05× | about 1.07× |

**Shared lessons.**

- **Measure in the unit that matters.** Part 1 divides by a fixed English reference because parity flatters a tokenizer that is poor at English; Part 2 measures content served, not tokens.
- **Find the bottleneck before optimising.** A serial sort-and-write capped parallel counting, and a profile pointed at hash-map bucket chains (Part 1); the roofline showed that prefill, not KV memory, limits Indian-language serving (Part 2).
- **Algorithm and scheduling beat more hardware.** The incremental merge loop was about 180 times faster than the naive loop on 8 threads, and 512-token prefill chunks cut English's first-token wait by 83%, while more threads (1.29×) and more GPU memory (no benefit) did little.

**Next step.** Train a small model with Part 1's tokenizer and serve it with Part 2's harness and gateway, to replace the projection above with a measurement.


<h1 class="part">Appendix A · C++ tokenizer (Part 1 only)</h1>
<p class="byline">Supporting material for Part 1 (Rajas Joshi). Not part of the GPU serving work in Part 2, whose appendix is Appendix B.</p>

## A1 Units and encoding

| Text | Units | Why |
| --- | --- | --- |
| `␣पास।` | `␣पास` · `।` | Punctuation, including the danda, is its own unit |
| `abc123` | `abc` · `123` | Letters and digits split |
| `2026` | `202` · `6` | Digit runs are capped at 3 |
| `␣␣के` | `␣` · `␣के` | Only one space attaches to a word |

The invisible joiners ZWJ and ZWNJ, which sit inside Indic words, also count as letters. Merge m gets ID `0x100` + m. In the 32k Hindi tokenizer, `␣सभी` (all) goes from 10 bytes to 1 token in 8 merges, at ranks 0, 1, 2, 10, 17, 113, 237 and 470: the first merges rebuild characters from bytes, later ones join characters into syllables and words. **Encoding** cuts text with the same rule and, in each unit, applies the lowest-ranked available merge until none applies, which reproduces the training order exactly.

## A2 Data

| Corpus (Sangraha, verified) | Size | Units | Distinct units | Distinct ÷ units |
| --- | --- | --- | --- | --- |
| Hindi | 5.11 GB | 447.2M | 4.33M | 1.0% |
| English | 1.0 GB | 203.4M | 1.55M | 0.8% |
| Marathi | 1.5 GB | 99.1M | 2.60M | 2.6% |

Marathi has about three times as many distinct word forms per running word as English, consistent with it attaching grammar to words as suffixes. Where an experiment needed a 1 GB sample, it took evenly spaced lines rather than the first gigabyte, because the file is grouped by source website. NFC normalisation gives a character such as `ज़` one byte form instead of two.

## A3 Correctness checks

| Check | What it compares |
| --- | --- |
| Answer key | Naive merge loop at 1 thread vs. N threads, then incremental vs. naive |
| Split fingerprint | A checksum of every training word's final split, from every trainer and from the encoder |
| Byte comparison | `cmp` of counts files from different counters |
| Round trip | decode(encode(line)) == line for every FLORES+ line |
| Fuzz test | 10 million random operations on the flat hash map against `std::unordered_map` |

Parallel counters cut the corpus only just after a newline, so pieces split into exactly the same units as a serial pass. The pre-tokenizer is one header shared by every counter and encoder. Each training loop was checked against the one before (identical merge logs, then identical split checksums at 1 and 12 threads).

## A4 Experiment 3: the pre-tokenizer rule

| Rule (M1 data, 32k) | Hindi tokens | Marathi tokens | English tokens |
| --- | --- | --- | --- |
| Ours | 33,629 | 31,624 | 32,960 |
| GPT-4's | 66,660 | 66,608 | 29,688 |

GPT-4's rule more than doubles the number of Indic units (Hindi 447M to 1,001M) while cutting distinct units by 84%: thousands of words break into the same few fragments. English improves because the fragments need few merges. GPT-4o also changed its vocabulary and data, so this is not a breakdown of its improvement. A first version mixed by unit shares, which silently gave English 2.2 times more weight under this rule; it was rerun holding the text constant.

## A5 Hindi only, and the full data mix

The first tokenizer, hin32k, trained on Hindi alone, encodes the Hindi text in 32,290 tokens (fertility 1.28), the best of all tokenizers at an eighth of BLOOM's vocabulary. But its English fertility collapses to 2.21, and its Hindi parity of 0.68 looks excellent only because its own English is so poor, which is why the fixed English reference is needed. A further mix, M3 (34 : 33 : 33), gave Hindi 34,924, Marathi 31,235 and English 31,953 tokens (98,112 in all): Marathi and English recover most of the way at the first step away from Hindi only, and further shifts change little.

## A6 Cross-word merges: design

- **Two stages.** Stage 1 is ordinary BPE for the first N merges, taken directly from M1's merges file. Stage 2 learns the remaining merges on units that may span words. Without stage 1, word endings would fuse with the following space before words form.
- **Chunks of up to three words,** non-overlapping, ended by any punctuation, digit or newline, so every word occurrence is counted exactly once and no token crosses a sentence end. Rare chunks are not pruned, since glue phrases are spread over many of them.
- **Line-spread 1 GB samples,** because distinct chunks grow almost in proportion to the text (Heaps exponent about 0.89, against 0.69 for words), mixed 60 : 20 : 20 inside the trainer.
- **Two-phase encoding:** each word is encoded with stage 1 first, then all merges apply across the run of words in rank order, matching training exactly (checked by checksum and round trip).

Doubling the phrase slots to 8,000 gains Hindi only 252 tokens. Some phrase tokens start inside a word (`ों␣के`), where stage 1 left a word ending unmerged. An earlier run on the first 1 GB of Hindi learned three loanword merges from a few dominant websites; they vanished with the spread sample.

## A7 Considered, dropped, skipped, and further limitations

- **Single-byte Devanagari encoding (dropped).** Remapping the 128 Devanagari code points to one byte each would barely change tokens: BPE spends only about 130 of 32,000 merges rebuilding characters from bytes. Counting cost is one hash operation per unit, which remapping leaves unchanged, so the compute gain would be 20 to 40%, not 3×.
- **No GPU.** Counting and training are irregular hash-map lookups with branches. After the first few hundred merges each merge takes microseconds, less than one kernel launch (about 5 to 10 µs), and merges are sequential. The machine's GPU also uses Metal, not CUDA.
- **Two-machine MPI (designed, not run).** Two machines would count 5 GB in about 2.3 s instead of 4.5 s, but exchanging counts takes about 3 s over gigabit Ethernet and copying half the corpus about 25 s. A second machine pays off only for corpora already stored across machines, from roughly 10 to 20 GB.
- **Skipped measurements:** a corpus-size plateau sweep, a 12-thread profile to test the allocator-contention hypothesis, and systematic repeated timings.
- **Cross-word variants:** sliding windows (they miscount words) and pruning rare chunks (it undercounts glue phrases) were rejected; phrases ending in a danda, restricted stage-2 merges and a parallel stage-2 pair-count build (now its slowest step, 28 s) were not tried.
- **Further limitations.** FLORES+ is translated news and encyclopedia-style text; conversational or code-mixed text and other Indic scripts may behave differently. Marathi is upsampled about 2× in the mix, so the trainer sees repeated text; more distinct Marathi text is the proper fix. Scaling curves are for one laptop with two kinds of core.
- **Future work:** train a small model on each tokenizer to measure quality per token; add Claude's tokenizer as a baseline via Anthropic's token-counting API; try the variants and skipped measurements above.

## A8 Design decisions

Code comments cite these by number. The project's README describes setup, every program and its parameters, and how to reproduce these results.

| # | Decision | Reason |
| --- | --- | --- |
| D1 | FLORES+ for evaluation only | Avoid leakage; licence condition |
| D2 | Held-out text = every 100th document | The data is grouped by source |
| D3 | NFC normalisation | One byte form per character |
| D4 | Parity as a ratio of sums | Short sentences would dominate a mean |
| D5 | Words by Unicode letter and mark categories | Regex \w splits Devanagari words |
| D6 | Harness uses processes, library threading off | No oversubscription |
| D7 | Unit rule: optional space + letters, ≤3 digits, or one punctuation mark; ZWJ/ZWNJ are letters | Matches tiktoken/BLOOM conventions; joiners occur inside words |
| D8 | Counts computed once and cached | Identical input for every trainer |
| D9 | Merge ID = 256 + rank | Byte-identical outputs; truncation gives smaller vocabularies |
| D10 | Ties: count descending, then pair ascending | Deterministic for any thread count |
| D11 | Overlapping pairs counted as in standard BPE | Matches original BPE |
| D12 | Incremental loop: re-add whole words; lazy index and heap | Correct with overlaps; no costly deletions |
| D13 | Naive loop at 1 thread is the answer key | Validated as 1 thread = N threads |
| D14 | Speedups also against the best serial algorithm | Honest speedups |
| D15 | MPI despite one machine | Designed for data larger than one machine |
| D16 | Parallel merge only above a word threshold (1,000) | Fixed cost per parallel region |
| D17 | Per-thread deltas folded serially | Atomics cannot make map inserts safe |
| D18 | Fixed English reference (26,873) | Parity flatters poor English |
| D19 | Single-byte encoding dropped | Token effect ~0; compute effect modest |
| D20 | Cross-word: 3-word chunks, no pruning, spread samples, N = 28,000 | Exact counts; representative data; best total |


<h1 class="part">Appendix B · GPU serving (Part 2 only)</h1>
<p class="byline">Supporting material for Part 2 (Ekta Mourya). Not part of the C++ tokenizer work in Part 1.</p>

## B1 HPC concepts and where each appears

Every finding in this report rests on a standard HPC idea applied to LLM serving.

| HPC concept | Where it appears | What it showed |
| --- | --- | --- |
| Roofline model and arithmetic intensity | Section 2.5.2, Figure 2 | Decode is memory-bound (about B FLOP/byte at batch B); a 1,580-token prefill is compute-bound (about 1,580 FLOP/byte vs a 203 ridge) |
| Memory capacity planning | KV bytes per token (28,672), peak KV use per run | KV memory was never the limit: 39% peak, no preemptions |
| Load balancing | A2, chunked-prefill budget of 2,048 and 512 tokens | Splitting long work items let other users' steps run: −81% to −83% English first-token wait |
| Data movement and precision | A1, AWQ 4-bit weights; A4b, FP8 KV cache | Fewer bytes per step speeds memory-bound decode, which favours English; FP8 is unsupported on a T4 |
| Caching and reuse | A3, prefix caching | Reusing a shared prefix saves English 34% of throughput, Malayalam almost nothing |
| Batching and throughput vs latency | Baseline sweep, 1–64 users | English throughput scales 23× from 1 to 64 users; Indian languages break the latency target at 8 |
| Admission control and queueing | A5 gateway, 16 GPU slots plus a queue | Bounded work on the GPU and moved waiting into a queue the scheduler controls |
| Fair-share scheduling | A5, token-VTC vs content-VTC | Fairness depends on the unit charged: per token favours English, per content equalises languages |
| Resource trade-offs on a fixed machine | A5 under skewed demand | Equal shares for an expensive client cost 56.8% of total throughput |
| Benchmark methodology | Closed loop, warm-up, windowed counting, bootstrap CI | Counting throughput inside a fixed window corrected numbers that send-time counting got wrong |

## B2 Glossary

| Term | Meaning in this report |
| --- | --- |
| Token ratio | Tokens a language needs for the same FLORES+ sentences, divided by English's count |
| Content throughput | Output tokens per second divided by the token ratio: English-equivalent tokens, so languages are compared per unit of meaning |
| Prefill / decode | Prefill is the first pass over the whole prompt, which builds the KV cache; decode then generates one output token per step |
| TTFT / TPOT | Time to first token (at the gateway, including time queued) / time per output token after the first |
| SLO | Service-level objective: p95 TTFT ≤ 2 s and p95 TPOT ≤ 100 ms |
| KV cache | Stored attention keys and values for every token in flight: 28,672 bytes per token for this model in FP16 |
| Preemption | vLLM evicting a running request when KV memory runs out; none occurred in any run |
| Continuous batching / chunked prefill | vLLM adds and removes requests from the batch at every step / processes a long prompt over several steps, at most a set number of tokens per step |
| VTC | Virtual Token Counter (Sheng et al., 2024): serve the client that has received the least weighted service |
| Jain index | Fairness of a set of shares: 1 when all are equal, 1/n when one client gets everything |

## B3 Formulas behind every metric

Content throughput of language ℓ with token ratio rℓ, over a measured window of length T:

contentℓ = (tokens generated inside the window by all requests of language ℓ) ÷ (rℓ × T)

Tokens inside the window. Request i produces nᵢ tokens between its first token at fᵢ and its last at eᵢ; only the part inside the window [a, b] counts:

window tokensᵢ = nᵢ × max(0, min(eᵢ, b) − max(fᵢ, a)) ÷ (eᵢ − fᵢ)

Cost multiplier and the H1 slope, fitted across the five languages at each load c, with a 95% interval from 1,000 bootstrap resamples of languages:

Mℓ(c) = content of English(c) ÷ contentℓ(c), and log Mℓ(c) = a + b(c) × log rℓ

Jain fairness index over the content throughputs x₁ … xₙ of n languages:

J = (x₁ + … + xₙ)² ÷ (n × (x₁² + … + xₙ²)), which lies between 1/n and 1

Scheduler charges. A request with P prompt tokens and Q output tokens adds to its language's counter, with weights wp = 1 and wq = 2:

Token-VTC charge = wp × P + wq × Q; content-VTC charge = (wp × P + wq × Q) ÷ rℓ

KV cache per token for Qwen2.5-1.5B (28 layers, 2 KV heads, head dimension 128, FP16):

2 (keys and values) × 28 layers × 2 KV heads × 128 dimensions × 2 bytes = 28,672 bytes per token

Roofline. With 1.54 B parameters (about 3.1 GB of FP16 weights), a decode step at batch B and a prefill of L tokens have arithmetic intensities of roughly:

Decode: (2 × 1.54 billion × B) FLOPs ÷ 3.1 GB ≈ B FLOP/byte. Prefill: ≈ L FLOP/byte. Ridge: 65 TFLOP/s ÷ 320 GB/s ≈ 203 FLOP/byte.

## B4 Full tokenizer tax measurements

Qwen2.5 tokenizer on all 1,012 FLORES+ devtest sentences per language (`results/tokenizer_tax.csv`). The ratio is the total over all sentences; the per-sentence columns show how much it varies.

| Language | Tokens (total) | Ratio vs English | Per-sentence mean | Median | 90th percentile | Tokens per word | Characters per token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| English | 27,621 | 1.000 | 1.000 | 1.000 | 1.000 | 1.26 | 4.78 |
| Hindi | 121,957 | 4.415 | 4.490 | 4.444 | 5.600 | 4.76 | 1.08 |
| Bengali | 138,814 | 5.026 | 5.104 | 5.040 | 6.367 | 7.12 | 0.93 |
| Tamil | 168,828 | 6.112 | 6.232 | 6.203 | 7.810 | 10.06 | 0.91 |
| Malayalam | 199,583 | 7.226 | 7.351 | 7.270 | 9.286 | 13.37 | 0.75 |

Bengali, Tamil and Malayalam average under one character per token: the tokenizer splits their characters into byte-level pieces. One in ten Malayalam sentences needs over 9.3× English's tokens.

## B5 Every baseline run, by language and load

A0, vLLM 0.32.0 defaults, one language at a time, 60 s measured after 15 s warm-up (`results/master_table.csv`). No run had any preemption.

| Language | Users | Content tok/s | p95 TTFT (s) | p95 TPOT (ms) | Peak KV use |
| --- | --- | --- | --- | --- | --- |
| English | 1 | 62.8 | 0.08 | 16.9 | 0.1% |
| English | 8 | 394.6 | 0.33 | 19.8 | 0.9% |
| English | 32 | 928.4 | 0.44 | 35.4 | 3.1% |
| English | 64 | 1,441.0 | 0.50 | 47.5 | 5.9% |
| Hindi | 1 | 12.9 | 0.32 | 17.0 | 0.4% |
| Hindi | 8 | 65.6 | 2.08 | 26.8 | 3.4% |
| Hindi | 32 | 113.7 | 6.19 | 62.9 | 13.4% |
| Hindi | 64 | 162.2 | 7.37 | 94.1 | 26.6% |
| Bengali | 1 | 11.3 | 0.38 | 17.3 | 0.5% |
| Bengali | 8 | 53.5 | 2.43 | 28.5 | 3.9% |
| Bengali | 32 | 102.7 | 7.16 | 65.7 | 15.1% |
| Bengali | 64 | 114.1 | 18.65 | 115.9 | 30.4% |
| Tamil | 1 | 9.2 | 0.47 | 17.5 | 0.6% |
| Tamil | 8 | 41.2 | 3.52 | 29.8 | 4.6% |
| Tamil | 32 | 71.0 | 13.38 | 75.9 | 18.3% |
| Tamil | 64 | 102.3 | not reliable* | 102.5 | 35.9% |
| Malayalam | 1 | 7.5 | 0.61 | 17.8 | 0.7% |
| Malayalam | 8 | 32.5 | 4.97 | 30.8 | 5.5% |
| Malayalam | 32 | 57.5 | 16.61 | 83.9 | 21.8% |
| Malayalam | 64 | 76.2 | not reliable* | 116.5 | 39.1% |

*At 64 users almost no Tamil or Malayalam request started inside the measured window, so the analysis fell back to all completed requests, which are mostly warm-up requests sent before the queue built up. The recorded values (0.81 s and 0.95 s) understate the real wait and are not used anywhere in this report.

**Workload checks.** Two extra A0 runs supply the baselines for A2 and A3. Spillover (tag `spill`): 16 English users alone gave 642.0 content tok/s, p95 TTFT 0.52 s, TPOT 24.5 ms; a 32-user mix of English and Malayalam gave English p95 TTFT 5.34 s and Malayalam 8.01 s, with 20.7% peak KV use. Shared prefix (tag `prefix`, 16 users): English 425.4 content tok/s, p95 TTFT 1.22 s; Malayalam 35.3 tok/s, 6.61 s.

## B6 Every approach run against its baseline

Each row is compared with the A0 run at the same language, load and workload. Changes are percentages against A0; a negative TTFT or TPOT change is an improvement.

| Approach | Workload | Language | Users | Content tok/s (change) | p95 TTFT (change) | p95 TPOT (change) |
| --- | --- | --- | --- | --- | --- | --- |
| A1 AWQ 4-bit | Single language | English | 8 | 668.8 (+69.5%) | 0.34 s (+3.8%) | 11.5 ms (−41.9%) |
| A1 AWQ 4-bit | Single language | English | 32 | 1,326.7 (+42.9%) | 0.37 s (−17.1%) | 26.2 ms (−26.0%) |
| A1 AWQ 4-bit | Single language | English | 64 | 1,774.2 (+23.1%) | 0.32 s (−36.9%) | 41.4 ms (−12.8%) |
| A1 AWQ 4-bit | Single language | Malayalam | 8 | 43.3 (+33.2%) | 4.53 s (−9.0%) | 22.1 ms (−28.2%) |
| A1 AWQ 4-bit | Single language | Malayalam | 32 | 59.8 (+4.0%) | 19.02 s (+14.5%) | 74.3 ms (−11.4%) |
| A1 AWQ 4-bit | Single language | Malayalam | 64 | 81.8 (+7.3%) | not reliable* | 108.5 ms (−6.9%) |
| A2 budget 2,048 | English alone | English | 16 | 644.2 (+0.3%) | 0.51 s (−2.7%) | 24.4 ms (−0.4%) |
| A2 budget 2,048 | English + Malayalam | English | 32 | 29.1 (+27.6%) | 1.01 s (−81.0%) | 70.8 ms (−25.7%) |
| A2 budget 2,048 | English + Malayalam | Malayalam | 32 | 56.3 (−0.4%) | 1.90 s (−76.3%) | 66.6 ms (−16.1%) |
| A2 budget 512 | English alone | English | 16 | 649.1 (+1.1%) | 0.27 s (−48.3%) | 24.3 ms (−0.8%) |
| A2 budget 512 | English + Malayalam | English | 32 | 30.1 (+32.0%) | 0.91 s (−83.0%) | 71.6 ms (−24.9%) |
| A2 budget 512 | English + Malayalam | Malayalam | 32 | 55.2 (−2.3%) | 1.45 s (−81.9%) | 68.4 ms (−13.9%) |
| A3 caching off | Shared prefix | English | 16 | 280.3 (−34.1%) | 1.55 s (+26.8%) | 52.8 ms (+43.9%) |
| A3 caching off | Shared prefix | Malayalam | 16 | 33.5 (−5.1%) | 6.27 s (−5.1%) | 58.0 ms (−1.4%) |
| A4a memory 0.95 | Single language | English | 64 | 1,231.1 (−14.6%) | 1.03 s (+106.8%) | 50.7 ms (+6.7%) |
| A4a memory 0.95 | Single language | Malayalam | 64 | 57.4 (−24.7%) | not reliable* | 148.1 ms (+27.1%) |

*Same fallback as Appendix B5: too few requests started inside the window at 64 users. A4b (`--kv-cache-dtype fp8`) is not listed: the engine fails to start on a T4, which has no FP8 support.

In the mixed workload, English content per second is low (about 23–30 tok/s) because Malayalam requests last much longer and hold most of the 32 slots; latency per request, not throughput, is the fair comparison there.

## B7 Gateway results per language

50 closed-loop users behind a 16-slot gateway, two 90 s runs per policy, averaged (`results/gateway_table.csv`, `results/gateway_table_gw_skew.csv`). Each cell is content throughput in tok/s, with the language's share of the total; 20% each would be equal. Time per output token stayed between 32 and 56 ms in every cell.

| Workload | Language | FCFS | Token-VTC | Content-VTC (ours) |
| --- | --- | --- | --- | --- |
| Equal demand | English | 14.9 (20.0%) | 83.5 (58.7%) | 16.9 (20.5%) |
| Equal demand | Hindi | 15.2 (20.5%) | 18.4 (12.9%) | 16.9 (20.4%) |
| Equal demand | Bengali | 15.1 (20.3%) | 16.8 (11.8%) | 17.1 (20.6%) |
| Equal demand | Tamil | 15.4 (20.7%) | 12.8 (9.0%) | 15.7 (19.0%) |
| Equal demand | Malayalam | 13.8 (18.5%) | 10.8 (7.6%) | 16.2 (19.6%) |
| 60% English | English | 130.4 (72.6%) | 84.0 (58.8%) | 16.9 (21.7%) |
| 60% English | Hindi | 14.2 (7.9%) | 18.1 (12.7%) | 17.4 (22.4%) |
| 60% English | Bengali | 12.9 (7.2%) | 16.8 (11.7%) | 16.4 (21.1%) |
| 60% English | Tamil | 12.9 (7.2%) | 13.6 (9.5%) | 15.3 (19.7%) |
| 60% English | Malayalam | 9.3 (5.2%) | 10.4 (7.3%) | 11.8 (15.1%) |

p95 time to first token, including time queued at the gateway: 62–65 s for every language under FCFS with equal demand; 14 s for English against 52–90 s for the others under token-VTC; under content-VTC with 60% English demand, 14–27 s for the Indian languages and 100 s for English.

Under content-VTC with skewed demand, English waits longest (100 s) because its 30 users share one language's fifth of the GPU: fairness here is per language, not per user.

## B8 Experiment parameters

| Parameter | Value |
| --- | --- |
| Model, precision | Qwen/Qwen2.5-1.5B-Instruct, FP16 (`--dtype half`); AWQ variant Qwen/Qwen2.5-1.5B-Instruct-AWQ for A1 |
| Server | vLLM 0.32.0, `--max-model-len 4096`; defaults otherwise (prefix caching on, chunked prefill on, GPU memory 0.92) |
| Dataset | FLORES+ devtest (openlanguagedata/flores_plus), 1,012 sentences per language, sorted by sentence ID |
| Languages | eng_Latn, hin_Deva, ben_Beng, tam_Taml, mal_Mlym |
| Prompt | "Continue the following text in the same language:" + 8 consecutive sentences; the same start positions in every language (fixed seed) |
| Output length | 128 tokens × the language's token ratio, temperature 0, end-of-sequence ignored |
| Load | Closed loop, 1, 8, 32, 64 users; 15 s warm-up, 60 s measured |
| Spillover workload (H2, A2) | 16 English users alone vs 32 users split 50/50 English and Malayalam |
| Shared-prefix workload (A3) | 20 English FLORES+ sentences prepended to every prompt, 16 users |
| Server metrics | vLLM /metrics every second: KV-cache use, running and waiting requests, preemptions |
| SLO | p95 TTFT ≤ 2 s and p95 TPOT ≤ 100 ms |
| H1 statistics | Least-squares slope on log scales, 1,000 bootstrap resamples of the 5 languages |
| Gateway (A5) | 16 requests in flight; charge weights wp = 1, wq = 2; prompt tokens estimated from characters per token |
| Gateway workloads | 50 users fixed to one language each; equal (10 per language) or skewed (30 English, 5 each); 30 s warm-up, 90 s measured, two runs per policy averaged |
| H3 bar | Content-VTC has the highest Jain index with ≤ 10% loss of total content throughput vs FCFS |

## B9 Challenges and threats to validity

| Issue | Effect on the results | How it was handled |
| --- | --- | --- |
| Free-tier GPU time | One run per baseline and approach setting, so only H1 has a confidence interval | Two runs per gateway policy; differences under ~0.01 in the Jain index treated as noise |
| Requests as long as the window | At 64 users one Tamil or Malayalam request lasted almost the whole 60 s window; counting by send time gave identical throughput at different loads | Tokens counted inside the window, spread between first and last token; unreliable latencies marked and not used |
| Two CPU threads | Client, HTTP server and vLLM scheduler share 2 vCPUs, which may add delay at 64 users | Same machine for every run, so comparisons stay like for like |
| Session-to-session variance | A4a's slowdown may be partly a different Colab session | Reported as a single run; not used to rank approaches |
| One model, one GPU | Larger models may become memory-bound, changing which fix matters | Stated as a scope limit; future work |
| Token ratios differ from published figures | Our Malayalam ratio is 7.2× on FLORES+ devtest with Qwen2.5; other papers report different values for other tokenizers and data | Only our own measured ratios are used |
| Answer quality not measured | Output length is fixed (end-of-sequence ignored), so speed is compared, not usefulness | Out of scope; translated-answer quality is the first future experiment |
| Gateway prompt estimate | Prompt tokens are estimated from characters per token, not tokenised | Same estimate for every policy; exact output tokens, weighted 2, make up over half of each charge |
| Per-language fairness | Content-VTC equalises languages, not users: 30 English users shared one share under skew | Reported as a finding; a two-level scheduler is future work |

## B10 Reproducing the results

Everything is in github.com/ekta-mourya/tokenizer-tax-t4 under the MIT licence.

| File | Role |
| --- | --- |
| `run_capstone.ipynb` | Runs every experiment in order on a Colab T4 |
| `tokenizer_tax.py` | Downloads FLORES+ devtest; writes token ratios and KV bytes per token |
| `serve.py` | Starts and stops vLLM; waits until the GPU is free between configurations |
| `bench.py` | Closed-loop streaming benchmark; appends one row per language to results/summary.csv |
| `analyze.py` | Windowed recount, capacity table, H1 and H2 tests, master table, Figures 1–5 |
| `gateway.py`, `tokentax/scheduler.py` | The scheduling gateway (A5) and its three policies, with a live dashboard |
| `analyze_gateway.py` | The H3 comparison and Figure 6 |
| `tests/` | Unit and end-to-end tests that run without a GPU |

**Steps.** (1) Accept the FLORES+ terms on Hugging Face and add an HF_TOKEN secret in Colab. (2) Open run_capstone.ipynb on a T4 runtime and run the cells in order: about 45 minutes for the baseline and 40 for the approaches. (3) Without a GPU, `python analyze.py` and `python analyze_gateway.py --tag gw` rebuild the tables from the committed results. (4) `pytest` runs the tests.

### Additional figure

Latency as load grows, from the baseline sweep; the H1 slope values it supports are in Section 2.6.

<figure><img src="ek_figB.png"/><figcaption>Figure 4. p95 time to first token (left) and per output token (right) from 1 to 64 users, baseline A0; dashed lines are the SLO.</figcaption></figure>
