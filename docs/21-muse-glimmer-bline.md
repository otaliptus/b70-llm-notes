# Muse Glimmer 1.5 30B at 100K context on one Arc Pro B70 (B-Line + patch 0065)

Goal: 150 tok/s decode at ~100K tokens of context without losing accuracy. **Result: 144.6 tok/s pooled. The goal was not met.**
llama.cpp on the same tasks makes 58.2.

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
- Cold prefill of a 100K prompt: 60-64 s. Unmodified B-Line 55-59 s, so the patch makes prefill about 8 % slower (the weights are unpacked
  for oneDNN per chunk). llama.cpp 88-92 s.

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

## What made it faster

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
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx && cmake --build build --target bline-server
# weights: codes from the official Q4_K GGUF, scales / offsets / norms from meta-models/Muse-Glimmer-1.5-30B-INT4, checked against it
PYTHONPATH=llama.cpp/gguf-py python3 scripts/make-glimmer-pack.py $MODELS_DIR/qat-pack Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
python3 scripts/make-glimmer-base.py $MODELS_DIR/qat-pack
BLINE_DIR=/path/to/b-line MODELS_DIR=/path/to/models API_KEY_FILE=~/inference.key scripts/serve-glimmer-bline.sh
```

The measured setup also sets `DRAFT_VOCAB`: an int32 file with all 202,048 token ids, most frequent first, counted on source code,
documentation and the model's own output. Without it the full draft head is used (about 1 ms more per step).

Limits: text only, one request at a time, up to 128K of context.
