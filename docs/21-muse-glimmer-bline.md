# Muse Glimmer 1.5 30B at 100K context on one Arc Pro B70 (B-Line + patches 0065-0069)

Goal: 150 tok/s decode at ~100K tokens of context without losing accuracy. **Result: 144.6 tok/s pooled. The goal was not met.**
llama.cpp on the same tasks makes 58.2. Patches 0066 and 0067 (same day) are about prefill: a cold 100K prompt in 34.5-36 s instead
of 60-64, see [Prefill](#prefill-patch-0066) and [Prefill, second round](#prefill-second-round-patch-0067). The decode numbers below were
measured with 0065 alone; the later patches do not change decode speed. Patch 0068 fixes a tool-call problem and makes image input safe to
use, 0069 keeps the text behind an image cached, see [Tool calls and images](#tool-calls-and-images-patches-0068-0069). **Do not turn on `--vision` with 0065-0067 alone: the server can stop.**

![Decode and prefill speed against context, one Arc Pro B70](img/glimmer-speed-vs-context.png)

*Speed: 10 graded tasks per point, pooled (all tokens / all decode seconds), one run each. Prefill: single cold reads. Two different scales.*

- Model: Meta's official INT4 QAT release (4-bit codes, group 256, fractional offsets), 29.6B dense, 52 layers.
- Engine: [B-Line](https://github.com/nxtlvlyt/b-line) `013c4c7` (Apache-2.0) with
  [`patches/0065-b-line-muse-glimmer-100k-decode.patch`](../patches/0065-b-line-muse-glimmer-100k-decode.patch), INT8 KV.
- Drafter: `nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8` (DFlash-2, block 16).
- Machine: one 32 GB B70 at its default 230 W cap, Ryzen 9 7945HX, oneAPI DPC++ 2026.2, oneDNN 2026.1. Date: 2026-12-23.

## Decode speed

11 tasks that were never used for tuning (3 code, 2 science, 3 operations, 3 open prose). Prompts are 98.7-102.7K tokens; 1,500 output
tokens; temperature 1.0, top-p 0.95, top-k 64; effort high; one request at a time. Pooled = all tokens / all decode seconds. The set, the
seeds and the measure were written down before each B-Line benchmark.

| tok/s | pooled | code | science | operations | prose | runs |
|---|---:|---:|---:|---:|---:|---:|
| **B-Line + 0065 (this patch)** | **144.6** | 144.6 | 182.9 | 193.2 | 104.5 | 66 |
| previous build, same tasks, other seeds | 145.4 | 148.6 | 173.3 | 195.1 | 105.4 | 66 |
| llama.cpp SYCL (Q4_K, q8_0 KV, DFlash-2 n = 8) | 58.2 | 59.6 | 69.9 | 70.6 | 44.3 | 11 |

- Bootstrap over tasks and seeds, 95 %: 123-172 tok/s. Most of that width is the task mix, not run noise.
- 55 % of the 132 runs of the two builds are at or above 150 tok/s; the median run is 157.7.
- **Against unmodified B-Line, use the code row:** same 3 tasks and same 6 seeds, 18 runs each: 107.4 -> 144.6 tok/s (+35 %). All 11 tasks
  were run only once on the unmodified engine (117.3 pooled). That number is not reliable: its code part came out at 167.7 in the single
  run and at 107.4 over 18 runs.
- Median step at 100K: 52.7 -> 38.2 ms.
- Cold prefill of a 100K prompt with 0065 alone: 60-64 s. Unmodified B-Line 55-59 s, so 0065 makes prefill about 8 % slower (the weights
  are unpacked for oneDNN per chunk). llama.cpp 88-92 s. Patches 0066 and 0067 below bring it to 34.5-36 s.

## Accuracy

- Teacher-forced on the same tokens at ~100K, 640 positions each, against llama.cpp: prose NLL +0.0044 +- 0.0036 nats, top-1 agreement
  97.8 %; code -0.0012 +- 0.0014, top-1 99.7 %. The budget was 0.01 nats (about 1 % of perplexity).
- Drafts only propose. The target samples every token, so the draft changes do not change the output distribution.
- Greedy text with and without drafts: one of four tasks identical over 800 tokens; the other three part where the two best tokens are
  0.03, 0.06 and 0.27 nats apart (rounding between batch shapes).
- 39-task suite, one run each: 38/39 at 152.9 tok/s; llama.cpp 39/39 at 89.8.
- 8 graded 100K tasks run to the end, one run each: 6/8 at 168.7 tok/s; llama.cpp 7/8 at 72.4.
- The two tasks that only this engine had missed, 6 new samples each: 4/6 and 4/6; llama.cpp 4/6 and 0/6. No sign of a loss, but these
  samples are too small to rule out a small one.

## Prefill (patch 0066)

| | 0065 | 0065 + 0066 |
|---|---:|---:|
| engine alone, prose, 102,456 tokens | 61.9 s | **42.9 s** (2,389 tok/s) |
| engine alone, code, 98,767 tokens | 59.2 s | **41.3 s** (2,394 tok/s) |
| server, cold prompt, time to first token | 60-64 s | **41.7 / 42.2 / 43.8 s** (98.8K / 99.6K / 102.6K tokens) |
| decode, same 22 runs (11 tasks, 2 seeds), pooled | 151.0 tok/s | 151.2 tok/s |

The engine rows are one run each. About 4 s of the gain only recovers what the strip layout of 0065 had cost.

**The limit is power.** The card sits at its 230 W cap for the whole prefill and clocks at 2.2-2.4 GHz instead of 2.8. Time follows energy
per token, so what helps is moving less data, not keeping the units busier.

1. **One-pass matrix kernel on the strip layout** (`qat_many.cpp`): no unpacking, no second product for the group offsets. Activations are
   stored in the order the kernel reads them (blocks of 32 rows): loading them was the largest cost after the multiplications.
   All matrices of a 1,024-row chunk: 336 -> 274 ms in a microbenchmark at the power limit.
2. **Attention kernel for many rows** (`muse_pf.cpp`): 16 rows per hardware thread, INT8 queries, one BF16 value product, and no running
   maximum per row. Global layers, mean over the prompt: 222 -> 96 ms per chunk.
3. ESIMD versions of the two small kernels between the matrices: -9 ms per chunk.

Accuracy, new against old build on the same tokens (negative = better): prose at 100K -0.0037 +- 0.0039 nats, code -0.0019 +- 0.0015 (640
tokens). After 1.5K, 4.1K and 20K tokens (2,048 tokens each): code -0.002 +- 0.005, -0.008 +- 0.008, -0.003 +- 0.009; prose -0.005 +- 0.019,
+0.010 +- 0.034, -0.21 +- 0.035. No loss seen, but the prose rows are a weak test: that file is mostly unpredictable filler at those depths,
and the old build moves by 0.06 there when only the chunk size changes.

No gain: chunks of 2,048 rows, offsets through a BF16 systolic pass, other prefetch distances. Switches: `XEN_QAT_MANY=0` and
`XEN_MUSE_PF_ATTN=0` go back to the kernels of 0065 (bit-identical results).

## Prefill, second round (patch 0067)

| | 0065 | + 0066 | + 0067 |
|---|---:|---:|---:|
| engine alone, prose, 102,456 tokens | 61.9 s | 42.9 s | **35.5 s** (2,885 tok/s) |
| engine alone, code, 98,767 tokens | 59.2 s | 41.3 s | **34.1 s** (2,898 tok/s) |
| server, cold prompt, time to first token (98.8K / 99.6K / 102.6K tokens) | 60-64 s | 41.8 / 42.2 / 43.9 s | **34.5 / 34.9 / 36.2 s** |
| decode step at 100K, 8 / 24 rows | | 36.3 / 40.8 ms | 36.2 / 40.8 ms |

One run per cell. Decode is unchanged.

What helped, mean time of a 1,024-row chunk at 4K, 50K and 100K:

1. **Attention without an overflow check, instructions interleaved: 414 -> 387 ms.** The systolic unit and the ALUs of a core overlap only when
   their instructions alternate inside one thread. Queries and keys are RMS-normalised here, so exp(score) fits plain fp32, and the rare rescale
   branch that split the loop could go.
2. **Matrix kernel on packed 4-bit operands, no branch in the loop: -> 366 ms.** `dpas` takes the u4 weights as they are, which costs less
   power than unpacking. One `if` that is never taken costs 7 %.
3. **The last layer stops after its keys and values** when more prompt follows: -> 354 ms.
4. **The matrix kernel applies the MLP's activation, and all outputs are BF16** (every reader rounded them to BF16 first): -> 342 ms.
5. The drafter's pass over the prompt uses its 4-bit weights: -> 339 ms.

### Accuracy, including a failed check

The limit was: at most 1 % worse NLL. After ~100K tokens (640 scored tokens per text) 0067 against the unpatched prefill of 0065: prose
-0.003 +- 0.004 nats, code +0.000 +- 0.002.

At short context the first version **failed**. It also had a faster decode attention (`muse_glob2.cpp`). Six sections of source code, scored
after 4,100 tokens, 86,016 tokens in all, each with chunk sizes 1,024 and 700, NLL (errors from 2,048-token blocks):

| | against 0065 + 0066 | against 0065 |
|---|---:|---:|
| with the new decode attention | +1.00 +- 0.58 % (just over the limit) | +0.48 +- 0.19 % |
| **as published, old decode attention** | **+0.68 +- 0.43 %** | **+0.16 +- 0.15 %** |

- The first three sections alone had given +1.31 % for the first version. The other three were added after that result, with the rule for all six
  written down first. One of the six is nearly pure repetition and tells little.
- 0066 against itself with chunk size 700 instead of 1,024 moves by -0.8, +1.0, -3.5, +0.2 and -0.4 % on the five useful sections (12-16K tokens
  each), so differences of this size are near what the test can resolve. **A loss of a few tenths of a percent at short context cannot be ruled out.**
- Compared directly with a double-precision reference (48 cases), the old and new decode attention have the same error (1.06 %), so the new
  one is probably not the cause. It stays off because the rule was set before the test. `XEN_MUSE_GLOB=2` turns it on: median step
  38.5 -> 36.6 ms at 100K, pooled speed over 22 runs each 151.2 -> 153.4 tok/s (+1.4 %, 95 % interval -7 to +9 %: not separable). Those runs
  also used a step-time table fitted to it, which is not in the patch (`draft_tree.hpp`: t0 = 32.3, 33.6, 34.9, 36.0; t1 = 1.5, 2.2, 3.7, 4.3).
- The published version was not scored on prose at short context. The first version was: +0.43 +- 0.43 % against 0066 over 16,384 tokens.

No gain: two staging banks in the prompt attention, chunks of 2,048 rows, prefetch variants, skipping the accumulator clear.
Switches: `XEN_MUSE_PF_KV_ONLY=0`, `XEN_QAT_MANY_SWIGLU=0`, `XEN_QAT_MANY_B16=0`, `XEN_DFLASH_PF_STRIP=0`.

## Long context: 256K, 512K, 1M

The server starts with the model's full 1,048,576 tokens on one B70 (about 24 of 30 GiB in use, INT8 KV). Measured on 2026-12-23/24 with
0065-0067 and `CTX=1048576`. Graded tasks (operations, code, science, logistics, astronomy), one run each, temperature 1.0, effort high. The
documents always come in the same order and the question last, so the core tasks' documents move further from the question as the prompt grows.

| prompt tokens | same 10 core tasks correct | all tasks correct | reading the prompt from nothing | decode, 10 core tasks, pooled |
|---:|---:|---:|---:|---:|
| 36-67K (only the task's own documents) | 9/10 | 9/10 | 11-22 s | 177 tok/s |
| 103-126K | 8/10 | 8/10 | 36-47 s (2,880-2,700 tok/s) | 162 tok/s |
| 228K | 8/10 | 8/10 | 101 s (2,270 tok/s) | 144 tok/s |
| 505K | 9/10 | 13/14 | 323 s (1,560 tok/s) | 114 tok/s |
| 938K | 9/10 | 15/17 | 885 s (1,060 tok/s) | 87 tok/s |

- No sign that length hurts correctness, but with 10 tasks and one run each a difference of one or two tasks means nothing. One code task
  (`h10`) failed at every size except 103-126K, each time on a compile error. The other four
  misses (three compile errors, one wrong amount) came at one size each.
- The 103-126K row was added on 2026-12-24 (`CTX=524288`). Its speed is not comparable with the 144.6 tok/s above: that benchmark has other
  tasks, among them open prose, which is the slowest kind of text here.
- The 505K time is the sum of two stages (101 + 222 s). The 938K time was measured in one go.
- Another question about the same documents usually starts after 0.3-4 s. Once, in 16 follow-ups at 938K, the cached prompt had been lost and
  was read again (885 s). The cause is not known.
- **Do not cap the output.** The first run allowed 16,384 output tokens, and one science task hit that limit at every size (8, 7, 8 and 8 of 10
  correct). Rerun with all remaining context allowed, it was correct at every size, with 14,000-27,000 tokens. The table has the rerun. Without
  `max_tokens` the server uses all the context that is left.
- Accuracy against a reference (NLL) was only checked up to ~100K.

## Tool calls and images (patches 0068, 0069)

Measured on 2026-12-24. The table is for 0065-0068; the results with 0069 are below it.

**Tool calls.** The model sometimes writes `Read.Read` for a tool declared as `Read`. The engine then returned the call as text and an agent
stopped. The fix is B-Line's own (`9dc436d`, issue #109), taken over for this base version.

**Images.** B-Line has the vision code; it needs the `Vision-Q8` pack (folder of `nxtlvltech/Muse-Glimmer-1.5-30B-B-Line`, 1.9 GiB of video
memory). Set `VISION_DIR` in the serve script. Two bugs came up and are fixed:

1. **The server stopped with `verify: token id out of range`.** Caused by 0065: the draft tree copies what followed the same words earlier in the
   prompt, and could copy an image position as if it were a word. Text-only use was never affected.
2. **A new image could be answered from an older one, without an error.** This was in B-Line itself. With `--kv-spill-dir`, saved contexts
   named an image by its row number, not by its content, so another image of the same size behind the same text matched. It happened after a
   restart, and without one as soon as the older chat had moved to disk. On unmodified v1.5.3, four flat-colour images in a row were answered
   red, blue, red, blue (sent: red, blue, yellow, green). 0068 saves only the part in front of the first image; with that change alone on
   v1.5.3 all four were right. **B-Line v1.5.4 (`01ec886`) fixes
   it properly:** it names images by content, so it was right in the same test and also reuses the text behind an image it has seen.

| Check, one run each | Result |
|---|---|
| six images with random content (shapes, 64 px and 17 px codes, table, bar chart, counting) | 6/6, also at `CTX=1048576` |
| 330 image requests on one server | none failed, 11 of 11 graded answers right |
| tool calls, live | 12/12, and an image returned by a tool is read |
| ten graded text tasks at 103-126K, images on / off | 8/10 and 163.4 tok/s / 8/10 and 161.6 tok/s |
| cold read of 103K tokens, images on / off | 36.1-36.2 s / 35.6-35.9 s |

**Text behind an image stays cached (patch 0069).** With 0068 alone, everything behind the first image was read again on every turn. 0069 is
B-Line's own change from v1.5.4 (`01ec886`), taken over for this base version: images are named by a hash of their content. It replaces the
workaround of 0068 for the second bug; the fix for the first one stays.

| One run each | 0068 | 0069 |
|---|---:|---:|
| turn 2, one image and then 32K tokens of text, time to first token | 9.9 s | **0.18 s** |
| same question again, one image and then 7K tokens, time to first token | 2.5 s | **0.31 s** |
| cold read / decode, 103K tokens of text | 35.9 s / 145.2 tok/s | 36.2 s / 144.9 tok/s |

It never answered from a wrong image: same-size images in a row, two images in one prompt, swapped order, a new image in turn 2, and all of
the restart tests. At temperature 0, the answer behind a cached image was identical to the uncached one (2 of 2). 330 image requests: none
failed. Live tool calls 12/12, the six images 6/6.

Limit: very small text can be misread. Behind 9.5K tokens of documents, two letters of one 17 px code came back swapped, every time (always the same seed).

## What made decode faster

1. **Weights in contiguous strips, scale and offset applied in the same pass** (`qat_rows.cpp`). Every matrix read runs at about 90 % of the
   card's memory bandwidth. `o` and `down` have only 416 strips for 1,024 hardware threads, so two threads share a strip and the post-norm
   adds the halves.
2. **Global attention as one dense pass over the INT8 KV** (`muse_glob.cpp`), K, V and scales staged through SLM: 24 rows at 100K from about
   950 to 505 us per layer. Skipping blocks by score does not pay: attention is diffuse and nearly every 16-token block is needed.
3. **The draft tree is grown on the host** (`draft_tree.cpp`), which picks 8, 16, 24 or 32 rows per step by expected tokens against measured
   step time. Its evidence: calibrated drafter scores, n-grams of the context, and the target's own top-8 lists on rejected branches.
4. **The drafter's noise is shared with the target's sampler at half weight.** Full coupling was worse than none: the drafter's logits are
   only an estimate of the target's.
5. **Draft head on 65,536 columns**: the 57,344 most frequent tokens plus 8,192 columns refilled from the context. -0.9 ms per step for
   -0.4 % accepted tokens. Without the context columns it loses 13 %.
6. Small ones: one GRF mode for neighbouring kernels, uncompressed allocations, bf16 straight out of the gate|up product.

## Tried and dropped

| Idea | Result |
|---|---|
| L2 prefetch of the next matrix, during a product or during attention | slower, 0.3-3.7 ms per step |
| Skipping KV blocks by score | nearly every block is needed |
| FP16 value product, INT8 V widened in registers, cheaper exp | slower or no gain |
| Relaxed acceptance (bonus for drafted tokens) | +0.3 to +1.0 % for 0.1-0.4 % changed tokens; not worth an inexact output |
| Fine-tuning the drafter (LoRA, 100K tokens of the model's output) | cross-entropy: -0.09 tokens per step; accepted-length loss: +0.008 +- 0.018 |
| Fewer bytes per weight | the codes hold 3.4-3.5 bits of entropy: at most 13 % before decode cost |
| Copying past the drafter's block, 32 candidates per position | +3.6 % and +1.7 % in offline replay of the tuning tasks; no gain on the clean tasks. Still in the patch |

Lessons: tuning on 4 prompts gave 151-158 tok/s and the clean set 142-145. Offline replay gains on tuning tasks did not carry over. One run per
task can be wrong by half: speed follows how predictable the sampled text is.

## Reproduce

```sh
git clone https://github.com/nxtlvlyt/b-line && cd b-line && git checkout 013c4c7
git apply ../b70-llm-notes/patches/0065-b-line-muse-glimmer-100k-decode.patch
git apply ../b70-llm-notes/patches/0066-b-line-muse-glimmer-prefill.patch
git apply ../b70-llm-notes/patches/0067-b-line-muse-glimmer-prefill-2.patch
git apply ../b70-llm-notes/patches/0068-b-line-muse-glimmer-tools-and-images.patch
git apply ../b70-llm-notes/patches/0069-b-line-muse-glimmer-image-cache.patch
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx && cmake --build build --target bline-server
# weights: codes from the official Q4_K GGUF, scales / offsets / norms from meta-models/Muse-Glimmer-1.5-30B-INT4, checked against it
PYTHONPATH=llama.cpp/gguf-py python3 scripts/make-glimmer-pack.py $MODELS_DIR/qat-pack Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
python3 scripts/make-glimmer-base.py $MODELS_DIR/qat-pack
BLINE_DIR=/path/to/b-line MODELS_DIR=/path/to/models API_KEY_FILE=~/inference.key scripts/serve-glimmer-bline.sh
```

The measured setup also sets `DRAFT_VOCAB`: an int32 file with all 202,048 token ids, most frequent first, counted on source code,
documentation and the model's own output. Without it the full draft head is used (about 1 ms more per step).

Limits: one request at a time. Images are off unless `VISION_DIR` is set. The script starts with 128K of context; `CTX` goes up to 1,048,576 (see [Long context](#long-context-256k-512k-1m)).
