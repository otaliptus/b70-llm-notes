# Empirical Engineering Report: `pi` + Inkling 2 Mini Inference on 1x Intel Arc Pro B70 (32 GB)

Standalone companion repository: **[`pinkling-b70`](https://github.com/otaliptus/pinkling-b70)** · Engine patch: [`patches/0064-nextsycl-inkling-pi-agent-cache-and-tok.patch`](../patches/0064-nextsycl-inkling-pi-agent-cache-and-tok.patch) (stacked on [`0054–0063`](../patches/)) · Companion scripts: [`scripts/build-pi-adapted-gguf.py`](../scripts/build-pi-adapted-gguf.py), [`scripts/pi-inkling-ext.js`](../scripts/pi-inkling-ext.js), [`scripts/serve-inkling-nextsycl.sh`](../scripts/serve-inkling-nextsycl.sh)

- **Hardware:** 1x Intel Arc Pro B70 32 GB (`BMG-G31`, Xe2, `31.5 GiB` usable Level Zero VRAM, `1.5 GiB` reserved headroom, `578 GB/s` GDDR6)
- **Runtime:** `maxfridbe/nextsycl` @ `e3f1fd891b7fda6f478a326d913d28893a4e9811` + patches `0054–0059`, `0061–0064` (tree `8acdce12676ac705d5fa36da7a89cd76cf2a80d4`), compiled AOT (`-device bmg-g31`, `0` register spills) inside `strata-sycl-dev`
- **Target & Drafter:** `Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf` + `dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf` (`DRAFTS=6`, `DRAFT_PMIN=0.65`, `MAX_OOV=8192`)
- **Harness:** `@earendil-works/pi-coding-agent` (`openai-completions`, `stream: true`, `reasoning_effort = "high"`)

---

## 1. Multi-Turn `pi` Tool-Loop Latency & Throughput Ablation

Single-turn `nextsycl llm generate` benchmarks do not exercise the multi-turn `/v1/chat/completions` state path used by `pi` (`anchor` prompt prefill $\to$ streaming `<|content_thinking|>` + `<|content_invoke_tool_json|>` $\to$ `<|message_tool|>` result append $\to$ incremental KV reuse).

Using a deterministic multi-turn tool-loop benchmark (`seed = 1`, `temperature = 1.0`, `reasoning_effort = "high"`, `pi` 4-tool schema, `anchor` + `3` consecutive tool turns per depth), each engine/server change was isolated and measured on the same B70 GPU:

- **`c20` (Baseline):** Patches `0054–0063`, `KV=f16`, `CTX=131072`
- **`c22` (`0064` GPU/Server state):** Ring-shared `DSpark` INT8 Layer-1 KV (`save_ring`/`restore_ring` + `dirty_end` + queued single-sync DMA) + post-EOS draft rollback (`Engine::trim_session`) + `1` checkpoint/tool-turn + `TCP_NODELAY` (`KV=f16`)
- **`c24` (`0064` + Tokenizer):** Adds monotonic active-special offset tracking + special-boundary `Tokenizer::encode_extending` (`Server::tok_cache`) (`KV=f16`)
- **`c25` (`0064` + `KV=q8`, `256K`):** Promotes `NS_INK2_KV=q8` + `CTX=262144`

### Controlled Depth Sweep (`8K` to `150K`)

| Depth (`anchor_tokens`) | Stage | Anchor Prefill (`s`) | Mean TTFT (`s`) | Median TTFT (`s`) | Mean / Med Turn Wall (`s`) | Mean / Med Engine Decode (`tok/s`) | KV Reuse Sources (`3` turns) | Drafts Accepted |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **`8K`** (`9,636`) | `c20` (`0063 f16`) | `4.9 s` | `0.577 s` | `0.489 s` | `1.09 s` / `0.98 s` | `176.82` / `179.53` | `live, live, cache` | `211/230` (`91.7 %`) |
| **`8K`** (`9,636`) | `c22` (`+ring/trim f16`) | `4.6 s` | — | `0.488 s` | — / `1.11 s` | — / `147.82` | `live, live, live` | `238/280` (`85.0 %`) |
| **`8K`** (`9,636`) | `c24` (`+tok_cache f16`) | `4.6 s` | `0.453 s` | `0.457 s` | — / `1.07 s` | — / `149.39` | `live, live, live` | `238/280` (`85.0 %`) |
| **`8K`** (`9,636`) | **`c25` (`0064 q8 256K`)** | **`4.6 s`** | **`0.450 s`** | **`0.455 s`** | **`1.63 s` / `1.57 s`** | **`136.94` / `131.35`** | **`live, live, live`** | `305/389` (`78.4 %`) |
| **`40K`** (`41,638`) | `c20` (`0063 f16`) | `16.2 s` | `1.161 s` | `1.151 s` | `2.01 s` / `2.21 s` | `125.92` / `126.62` | `cache, cache, cache` | `272/316` (`86.1 %`) |
| **`40K`** (`41,638`) | `c22` (`+ring/trim f16`) | `15.9 s` | — | `0.723 s` | — / `2.03 s` | — / `122.88` | `live, live, live` | `294/359` (`81.9 %`) |
| **`40K`** (`41,638`) | `c24` (`+tok_cache f16`) | `15.5 s` | `0.503 s` | `0.509 s` | — / `1.77 s` | — / `124.16` | `live, live, live` | `294/359` (`81.9 %`) |
| **`40K`** (`41,638`) | **`c25` (`0064 q8 256K`)** | **`15.1 s`** | **`0.663 s`** | **`0.671 s`** | **`1.06 s` / `0.81 s`** | **`174.26` / `181.26`** | **`live, live, live`** | `212/237` (`89.5 %`) |
| **`80K`** (`82,291`) | `c20` (`0063 f16`) | `24.8 s` | `1.630 s` | `1.440 s` | `2.41 s` / `2.09 s` | `116.16` / `112.09` | `live, live, cache` | `252/290` (`86.9 %`) |
| **`80K`** (`82,291`) | `c22` (`+ring/trim f16`) | `24.7 s` | — | `1.572 s` | — / `1.95 s` | — / `108.59` | `live, live, cache` | `144/170` (`84.7 %`) |
| **`80K`** (`82,291`) | `c24` (`+tok_cache f16`) | `24.4 s` | `0.803 s` | `0.835 s` | — / `1.21 s` | — / `109.18` | `live, live, cache` | `144/170` (`84.7 %`) |
| **`80K`** (`82,291`) | **`c25` (`0064 q8 256K`)** | **`23.1 s`** | **`0.667 s`** | **`0.598 s`** | **`1.23 s` / `1.08 s`** | **`147.16` / `154.29`** | **`live, live, cache`** | `194/227` (`85.5 %`) |
| **`108K`** (`109,273`) | `c20` (`0063 f16`) | `19.9 s` | `2.271 s` | `2.298 s` | `2.85 s` / `2.41 s` | `125.34` / `137.08` | `live, live, cache` | `208/234` (`88.9 %`) |
| **`108K`** (`109,273`) | `c22` (`+ring/trim f16`) | `19.6 s` | — | `1.925 s` | — / `3.08 s` | — / `104.26` | `live, live, live` | `221/247` (`89.5 %`) |
| **`108K`** (`109,273`) | `c24` (`+tok_cache f16`) | `19.4 s` | `0.725 s` | `0.639 s` | — / `1.75 s` | — / `107.81` | `live, live, live` | `221/247` (`89.5 %`) |
| **`108K`** (`109,273`) | **`c25` (`0064 q8 256K`)** | **`18.0 s`** | **`0.796 s`** | **`0.826 s`** | **`1.10 s` / `1.00 s`** | **`153.23` / `159.78`** | **`live, live, live`** | `161/178` (`90.4 %`) |
| **`150K`** (`153,320`) | **`c25` (`0064 q8 256K`)** | **`33.6 s`** | **`0.681 s`** | **`0.672 s`** | **`3.07 s` / `3.30 s`** | **`103.46` / `105.33`** | **`live, live, live`** | `481/586` (`82.1 %`) |

---

## 2. Target LoRA Merge (`scripts/build-pi-adapted-gguf.py`)

`harness-hub/Inkling-2-Mini-pi-adapted` is a rank-32 (`alpha = 64`, `scale = 2.0`) LoRA trained on `pi` (`EFFORT=high`, `temperature=1.0`) across all 96 language-model attention projections (`blk.0..23.attn_{q,k,v,output}`).

To avoid double-quantization error while keeping AtomicChat's imatrix `Q4_K`/`Q5_0` MoE expert weights and `nextsycl` silo tensor layout intact:
1. `attn_q`, `attn_k`, `attn_v` (`72` tensors): dequantizes exact **BF16** tensors from `Inkling-2-Mini-UD-Q8_K_XL.gguf`, adds `2.0 * (B @ A)` in FP32, and quantizes once to `Q8_0`.
2. `attn_output` (`24` tensors): dequantizes `AD-Q4_K` `attn_output`, adds `2.0 * (B @ A)` in FP32, and quantizes to `Q8_0` (`0.00617` max relative Frobenius error across all 96 tensors).
3. All remaining **583 tensors** (`output.weight`, `token_embd.weight`, norms, loop controllers, MoE experts) remain **byte-identical** to `AD-Q4_K`, keeping `dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf`'s `output.weight` sub-vocabulary rows exact without rebuilding the drafter.

On the 100-task polyglot coding + reasoning benchmark (`max_tokens = 65,536`, `EFFORT=high`, `KV=q8`), `Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf` rises from **`64 / 100`** (unadapted `AD-Q4_K`) to **`73 / 100` at `114.0 tok/s`**, and scores **`38 / 39` (`97.4 %`) at `122.6 tok/s`** on `KV=f16` (`35 / 39` at **`133.9 tok/s`** and **`24 / 24` (`100 %`)** `convo` on `KV=q8` `256K`).

---

## 3. Root-Cause Breakdown of Patch `0064`

1. **`role: "developer"` System-Prompt Handling (`crates/tok/src/lib.rs` + `models.json`):** Mapped `"system" | "developer" => "<|message_system|>"` in `inkling_chat` (`21/21` `nextsycl-tok` unit tests pass, `--developer-probe` `canary_present: true`) and set `supportsDeveloperRole: false` in `pi`'s `models.json`.
2. **Ring-Shared `DSpark` INT8 Layer-1 KV Checkpoints & Queued DMA (`dspark.rs`, `core`):** Switched `ds_save` / `ds_restore` (`dl.win == 0 && use_i8`) from flat un-shared `~211 MB` copies to `save_ring` / `restore_ring` over INT8 (`qb`) and F32-scale (`sb`) views with `dirty_end` resident skipping + `DevBuf::read_queued` / `write_queued` single-sync Level Zero DMA (`dspark-v2`).
3. **Post-EOS Speculative Draft Rollback & Single Tool-Turn Checkpoint (`serve.rs`):** Guarded `commit` prior to pushing post-stop tokens, added `Engine::trim_session` (`rollback`) to rewind `sl.sess.pos()` to the exact pre-EOS length, restricted `assistant_turn_marks.last()` in `stops()` to open generation tails (`<= 16` tokens, reducing tool-turn checkpoints `2 -> 1`), and set `TCP_NODELAY`.
4. **Monotonic Special-Token Scanner & `Tokenizer::encode_extending` (`crates/tok`, `serve.rs`):** Pruned absent specials once per `encode_from` call (`~1,000 -> ~8` active specials), maintained monotonic next-match byte offsets per active special, and added `Tokenizer::encode_extending` + `Server::tok_cache` anchored at `<|end_message|>`, cutting `108K` incremental prompt tokenization from **`1,270 ms` to `< 0.1 ms`** while remaining bit-identical to full `Tokenizer::encode`.
5. **Zero-Invalidation `ThinkCap::Ink` (`glue/serve/src/serve.rs`):** Tracks tokens inside `<|content_thinking|>` and forces `<|end_message|>` when `think_budget` (`NS_THINK_BUDGET` or `"think_budget"`) is reached without mutating `Thinking effort level:` in the cached prompt prefix.

---

## 4. Harness Extension Ablation (`scripts/pi-inkling-ext.js`)

Across `3` alternating live `pi -p --mode json` runs against `c25` (`KV=q8`, `256K`):
- **Stock `pi` (`role: "developer"` dropped by `0063`):** `39.75 s` (`15` turns, `3,082` output tokens).
- **`c25` without extension (`n = 3`):** `26.12 s, 31.02 s, 32.09 s` — mean **`29.74 s`**, median **`31.02 s`** (`11.3` mean turns, `2,161` mean generated tokens).
- **`c25` with `pi-inkling-ext.js` (`n = 3`):** `27.34 s, 24.72 s, 25.11 s` — mean **`25.72 s` (`-13.5 %` vs no-ext, `-35.3 %` vs baseline)**, median **`25.11 s` (`-19.1 %`)**, **`9.7` mean turns**, `1,702` mean generated tokens (`-21.2 %`), `100 %` `live` KV hits (`26/26`).

---

## 5. Tested and Dropped Candidates (Negative A/B Results)

| Candidate | Hypothesis | 3-Pair Alternating A/B Result | Reason Rejected |
|---|---|---|---|
| **`sub32k-pi.gguf` drafter head rebuild** | Re-rank DSpark's `32,768`-row static head using `pi` multi-turn coding token frequencies (`5.4–9.5 %` static OOV) | `CLI 40K q8`: `144.69 -> 151.06 tok/s` (`+4.4 %`), **but** `CLI 8K q8`: `168.18 -> 163.65 tok/s` (`-2.7 %`) and `Served 40K`: `175.39 -> 174.33 tok/s` (`-0.6 %`) | Patch `0062`'s dynamic GPU `DsOov` (`MAX_OOV = 8,192`) already loads session OOV rows into VRAM after Turn 1; replacing general BPE tokens hurt Turn-1/short-context coverage. |
| **`DRAFTS = 5, PMIN = 0.65`** | Shorter verify batch (`T = 6`) reduces wasted FLOPs on rejections | CLI geomean (`8K/40K/100K`): `153.82 -> 148.62 tok/s` (**`-3.4 %`**) | High `82–90 %` DSpark acceptance makes `6` proposals net-positive at every depth. |
| **`DRAFTS = 7, PMIN = 0.60`** | Wider verify batch (`T = 8`) amortizes `100K` KV reads | `CLI 100K q8`: `114.24 -> 117.77 tok/s` (`+3.1 %`), **but** `CLI 40K q8`: `151.99 -> 139.04 tok/s` (**`-8.5 %`**) and served turn wall: `1.66 s -> 1.71 s` (`+3.0 %`) | Extra `T = 8` SYCL graph capture + wider verify compute when acceptance dips below `0.65` outweighed the `100K` bandwidth saving. Kept `(DRAFTS = 6, DRAFT_PMIN = 0.65)`. |
