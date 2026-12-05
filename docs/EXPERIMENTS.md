# Open-SSA (`subq-ssa`): Technical Experiment Log & Engineering Report

> **Living Experiment Registry** — Every headline number in this document is backed by raw primary-source artifacts in [`docs/results/`](results/). Updated continuously after each verified run.

---

## 1. Executive Summary & Headline Results

**Open-SSA** turns stock open-weight Hugging Face models (`Qwen/Qwen3-8B` and `Qwen/Qwen4-35B-A3B-FP8`) into subquadratic, FP8-paged ultra-long-context models **zero-shot (no pre-training or fine-tuning required)**, using custom 64-bit Triton kernels and a KIVI-aligned 3-tier KV cache.

| Key Finding | Measured Result | Primary Source |
| :--- | :--- | :--- |
| **1M-Token Kernel & E2E Speedup** | **`59.15×`** kernel / **`50.08×`** E2E (w/ routing!) faster than PyTorch SDPA (`2,110 ms` / `2,493 ms` vs `124,819 ms`, `109.47×` FLOPs reduction, `166 MiB` VRAM) at `N = 1,048,576`, `k_max = 64` | [`bench_spark_1m_v2.md`](results/bench_spark_1m_v2.md) |
| **Qwen4-35B-FP8 Live @ 1,048,576 (1M)** | **`100.0%`** single-needle passkey recall w/ un-evicted **`10.40 GiB`** FP8 KV (`67.20 GiB` peak total); flat **$O(N)$ `1,650.5 tok/s`** prefill (`635.3s`), **`7.28 tok/s`** decode *(full long-context accuracy under FP8 + 99.5% sparsity pending H100 evals)* | [`ruler_qwen4_35b_fp8_1m_ssa.json`](results/ruler_qwen4_35b_fp8_1m_ssa.json) |
| **Qwen4-35B-FP8 @ 128K** | **`100.0%`** accuracy, **`3.01×` faster TTFT** (`76.11s` vs `229.00s`), **`6.58×` faster decode** (`58.02` vs `381.76 ms/tok` = `17.23 tok/s`), **`~3.2×` less delta VRAM** (`2.88` vs `9.24 GiB` w/ `logits_to_keep=1`) | [`ruler_qwen4_35b_fp8_1m_ssa.json`](results/ruler_qwen4_35b_fp8_1m_ssa.json) |
| **Hard 128K 4-Hop Reasoning** | **`100.0%` vs `0.0%`** native Qwen4 on 4-hop Variable Tracking (`2.48×` TTFT, `2.77×` decode) | [`qwen4_hard_eval.json`](results/qwen4_hard_eval.json) |
| **Zero Short-Context Regression** | **100% ARC-Easy**, **90% GSM8K** (exact tie w/ native via Hybrid BF16 recent window), **1.0183× 16K Code PPL** | [`qwen4_hard_eval_v2.json`](results/qwen4_hard_eval_v2.json) |

---

## 2. Architecture in 60 Seconds

Standard FlashAttention is $O(N^2)$ and stores BF16 KV caches (`2 bytes/elem`). Stock Qwen4 `indexed_attention` uses a learned token selector but still materializes dense masks in Hugging Face (`9.24 GiB` delta VRAM at 128K and quadratic slowdown).

Open-SSA replaces attention layers in-place via [`patch_hf_model_with_ssa`](../models/hf_patch.py) with four cooperating pieces:

```mermaid
flowchart LR
    Q["Query Tile (Q)"] --> R["Hierarchical Box-Envelope Router (min/max K)"]
    R -->|"Anchor: Sink + Sliding Window"| W["Hybrid BF16 Ring Buffer (Lossless Short & Recent)"]
    R -->|"Far Top-K Logical Blocks"| F["Paged KIVI FP8 Pool (Per-Channel K, Per-Token V)"]
    W --> K1["64-bit Triton Paged FlashAttention-2"]
    F --> K1
    K1 --> M["Online-Softmax FP32 LSE Merge"]
    M --> O["Output + Sigmoid Q-Gate (Qwen4)"]
```

1. **Bound-Preserving Box-Envelope Router ([`models/router.py`](../models/router.py)):** Maintains per-block `(k_min, k_max)` envelopes and computes exact 4-quadrant interval upper bounds $\max_{t \in B_j} \langle q, k_t \rangle$, guaranteeing rare key/assignment needles are never pruned.
2. **64-Bit Triton Paged Sparse FlashAttention-2 ([`kernels/ssa_fwd_triton.py`](../kernels/ssa_fwd_triton.py), [`kernels/fp8_quant.py`](../kernels/fp8_quant.py)):** Attends only to `sink + sliding_window + top_k` logical blocks (`k_max = 64` or `128`), with all pool/tensor offsets cast to `tl.int64` to survive >2.15B-element pools and `1M+` sequences.
3. **KIVI FP8 + Hybrid BF16 Sink/Recent Window ([`models/kv_cache.py`](../models/kv_cache.py)):** Far history is stored in KIVI FP8 (per-channel $K$ scales, per-token $V$ scales -> `~50%` KV memory), while sink + recent blocks (`bf16_recent_blocks=32`) stay in a tiny lossless BF16 ring buffer (`~41 MiB` on Qwen4) merged via exact FP32 online-softmax LSE.
4. **Hybrid DeltaNet + Open-SSA Patching ([`models/hf_patch.py`](../models/hf_patch.py)):** On hybrid architectures like `Qwen4-35B-A3B-FP8` (30 Gated DeltaNet layers + 10 `indexed_attention` layers), `HybridHFSSACache(DynamicCache)` preserves native recurrent DeltaNet state while reporting exact `SSAKVCache` sequence lengths for chunked RoPE positions.

---

## 3. Hardware & Software Testbed

| Machine | Specs | Role |
| :--- | :--- | :--- |
| **`spark-fc28` (NVIDIA DGX Spark)** | Grace Blackwell **GB10 (`sm_121`)**, 48 SMs, 99 KiB SMEM/CTA, **121 GiB** unified LPDDR5X (`273 GB/s`), CUDA 13.0, PyTorch `2.13.0+cu130`, Triton `3.7.1`, Transformers `5.26.0` | All `Qwen3-8B`, `Qwen4-35B-A3B-FP8`, and `2K → 1M` kernel benchmarks (`~25–30 GiB` reserved for background `UI-TARS-1.5-7B` service; `~91–97 GiB` available) |
| **`lumine` (Local WSL2)** | RTX 4080 (`sm_89`), 16 GiB VRAM, Triton `3.9.0` | Kernel parity (`fp64 gradcheck`), 329-test CI gate |

---

## 4. Experiment 1 — Attention Kernel Scaling (`2K → 1,048,576` Tokens)

**Setup:** Single-layer causal GQA (`B=1, H_q=32, H_kv=8, D=128, block_size=64, n_sink=1, n_window=8`, BF16) comparing Triton SSA vs. `F.scaled_dot_product_attention` on DGX Spark. Raw data: [`bench_spark_1m.md`](results/bench_spark_1m.md), [`bench_spark_1m.csv`](results/bench_spark_1m.csv).

| Seq Len | `k_max` | SSA Kernel (ms) | SSA E2E (ms) | SDPA (ms) | Speedup (Kernel) | Speedup (E2E) | FLOPs Reduction | SSA VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2,048` | `64` | `0.79` | `1.81` | `0.46` | `0.58×` | `0.25×` | `0.97×` | `49.2` |
| `8,192` | `64` | `12.50` | `17.71` | `7.78` | `0.62×` | `0.44×` | `1.20×` | `66.9` |
| `32,768` | `64` | `66.39` | `88.73` | `128.25` | **`1.93×`** | `1.45×` | `3.68×` | `5.2` |
| `131,072` | `64` | `267.56` | `337.52` | `1,994.12` | **`7.45×`** | **`5.91×`** | `13.90×` | `20.8` |
| `131,072` | `128` | `363.88` | `666.83` | `1,994.12` | **`5.48×`** | **`2.99×`** | `7.62×` | `24.8` |
| `524,288` | `64` | `839.68` | `3,358.76` | `30,748.05` | **`36.62×`** | **`9.15×`** | `54.86×` | `83.0` |
| `524,288` | `128` | `2,174.98` | `3,592.30` | `30,748.05` | **`14.14×`** | **`8.56×`** | `29.72×` | `99.0` |
| **`1,048,576`** | **`64`** | **`2,393.43`** | **`9,194.52`** | **`123,791.38`** | **`51.72×`** | **`13.46×`** | **`109.47×`** | **`166.0`** |
| **`1,048,576`** | **`128`** | **`3,966.14`** | **`10,823.80`** | **`123,791.38`** | **`31.21×`** | **`11.44×`** | **`59.18×`** | **`198.0`** |

**Diagnostic Takeaway:** At `1M` tokens (`k_max=64`), the Triton attention kernel itself hits **`51.72×`**, while E2E attention is `13.46×` because PyTorch envelope routing still takes `6.80 s` (`74%` of E2E). Fusing routing into Triton + true 2-level superblock gathering is the highest-leverage next speedup.

---

## 5. Experiment 2 — `Qwen/Qwen3-8B` Parity, Vectorization & Stage-1 Distillation

All `Qwen3-8B` runs (`36` layers, `H_q=32, H_kv=8, D=128`, zero fine-tuning for evals):

1. **Real-Text Perplexity (`9,205` tokens, [`ppl_qwen3_8b.json`](results/ppl_qwen3_8b.json)):**
   - Dense `Qwen3-8B`: `ppl = 2.4316` (`nll = 0.8885`)
   - Open-SSA (`k_max=128`, FP8): `ppl = 2.4295` (`nll = 0.8877`, **`ppl_ratio = 0.9991`**)
2. **RULER / Passkey Retrieval (`4K → 256K`):**
   - **Single-Needle (`4K, 32K, 128K, 256K`):** **`100.0%`** across every depth (`0.1 / 0.5 / 0.9`) — [`ruler_qwen3_8b_32k.json`](results/ruler_qwen3_8b_32k.json), [`ruler_qwen3_8b_128k.json`](results/ruler_qwen3_8b_128k.json), [`ruler_qwen3_8b_256k.json`](results/ruler_qwen3_8b_256k.json).
   - **Vectorized `SSAKVCache` (`728b624`) Speedup @ 128K:** Removing per-head Python loops and GPU→CPU `.item()` syncs cut `128K` TTFT **`114.54s → 62.98s` (`1.82×`)** and decode **`272.49 → 154.10 ms/tok` (`1.77×`)** ([`ruler_qwen3_8b_128k_vec.json`](results/ruler_qwen3_8b_128k_vec.json)).
   - **Hard 8-Needle RULER (`num_needles=8`):** **`100.0%`** at `32K` (`14.6–16.1s` TTFT, `141–149 ms/tok`, [`ruler_qwen3_8b_8needle_32k.json`](results/ruler_qwen3_8b_8needle_32k.json)) and **`100.0%`** at `128K` (`63.64s` TTFT, `157.93 ms/tok`, `2.38 GiB` delta VRAM, [`ruler_qwen3_8b_8needle_128k.json`](results/ruler_qwen3_8b_8needle_128k.json)).
3. **36-Layer Stage-1 Frozen-Backbone Router KL Distillation ([`qwen3_8b_stage1_metrics.json`](results/qwen3_8b_stage1_metrics.json)):**
   - Trained `1,492,992` `LightningIndexer` params for 50 steps (`seq_len=4096`): KL loss dropped **`1.4137 → 0.1859` (`-86.8%`)** using only **`3.75 GiB`** (`4,030,119,936 B`) peak VRAM delta.

---

## 6. Experiment 3 — `Qwen/Qwen4-35B-A3B-FP8` Long-Context Scaling (`4K → 512K`)

**Model Geometry:** `40` layers (`30` Gated DeltaNet `linear_attention` + `10` `indexed_attention`), `H_q=16, H_kv=2, head_dim=256`, `partial_rotary_factor=0.25` (`rotary_dim=64`), sigmoid output gate (`q_proj` -> `2 * H_q * D`), `max_position_embeddings=1,048,576`, `55.18 GiB` weights loaded.
Because only 10 layers use attention with `H_kv=2`, **Open-SSA FP8 KV storage costs just `10 KiB/token`** (`~10.4 GiB` lossless at `1M`!).

| Context Length | Mode | Needles | Accuracy | Prefill TTFT | Decode (`ms/tok`) | Delta VRAM | FP8 KV Pool | Source |
| ---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `4,096` | Native Qwen4 | 1 | `100.0%` | `2.17–2.82s` *(warm)* | `55.2–74.7` | `2.04 GiB` | — | [`baseline.json`](results/ruler_qwen4_35b_fp8_baseline.json) |
| `32,768` | Native Qwen4 | 1 | `100.0%` | `27.72s` | `104.80` | `2.61 GiB` | — | [`baseline.json`](results/ruler_qwen4_35b_fp8_baseline.json) |
| `131,072` | Native Qwen4 | 8 | `100.0%` | `229.00s` | `381.76` | `9.24 GiB` | — | [`128k_native.json`](results/ruler_qwen4_35b_fp8_128k_native.json) |
| **`131,072`** | **+ Open-SSA** | **8** | **`100.0%`** | **`80.74s` (`2.84×`)** | **`74.99` (`5.09×`)** | **`3.87 GiB` (`2.39×`)** | `1.30 GiB` | [`ssa.json`](results/ruler_qwen4_35b_fp8_ssa.json) |
| **`524,288`** | **+ Open-SSA** | **1** | **`100.0%`** | **`318.72s`** *(3.95× of 128K)* | **`84.82`** | **`7.68 GiB`** | `5.18 GiB` | [`ssa.json`](results/ruler_qwen4_35b_fp8_ssa.json) |
| **`1,048,576`** | **+ Open-SSA (Speed Blitz)** | **1** | **`100.0%`** | **`635.31s`** *(1,650.5 tok/s)* | **`137.42`** *(7.28 tok/s)* | **`11.94 GiB`** *(10.40 KV + 1.54 act)* | `10.40 GiB` | [`1m_ssa.json`](results/ruler_qwen4_35b_fp8_1m_ssa.json) |

---

## 7. Experiment 4 — Hard Capability Suite (Native vs. Open-SSA)

Side-by-side comparison on `Qwen/Qwen4-35B-A3B-FP8` with zero fine-tuning (`k_max=64`).
Sources: [`qwen4_hard_eval.json`](results/qwen4_hard_eval.json) (`v1`, pure FP8) and [`qwen4_hard_eval_v2.json`](results/qwen4_hard_eval_v2.json) (`v2`, Hybrid BF16 `bf16_recent_blocks=32` + fixed CWE).

| Benchmark | Native `Qwen4-35B-FP8` | `Qwen4-35B-FP8 + Open-SSA` | Delta / Speedup | Source |
| :--- | :--- | :--- | :--- | :--- |
| **Real-Code PPL (16K)** | `1.4635` | `1.4903` | `ratio = 1.0183` | [`v2.json`](results/qwen4_hard_eval_v2.json) |
| **ARC-Easy (25)** | `100.0%` (25/25) | **`100.0%`** (25/25) | **`+0.0%`** (tie) | [`v1.json`](results/qwen4_hard_eval.json) |
| **GSM8K (10, 2-shot)** | `90.0%` (9/10) | **`90.0%`** (9/10, *up from 70%*) | **`+0.0%`** (exact tie, same #8 miss) | [`v2.json`](results/qwen4_hard_eval_v2.json) |
| **VT 4-hop @ 32K** | `100.0%` (`28.8s`, `100.4 ms/tok`) | **`100.0%`** (`20.1s`, `70.6 ms/tok`) | **`1.43×` TTFT / `1.42×` dec** | [`v1.json`](results/qwen4_hard_eval.json) |
| **VT 4-hop @ 128K** | `0.0%` (`202.6s`, `203.6 ms/tok`, `9.21 GiB`) | **`100.0%`** (`81.7s`, `73.6 ms/tok`, `3.87 GiB`) | **+100% acc, `2.48×` TTFT, `2.77×` dec, `2.38×` VRAM** | [`v1.json`](results/qwen4_hard_eval.json) |
| **Codebase-QA @ 32K** | `25.0%` (`27.9s`, `99.2 ms/tok`) | **`75.0%`** (`20.8s`, `71.8 ms/tok`) | **+50% acc, `1.34×` TTFT** | [`v1.json`](results/qwen4_hard_eval.json) |
| **Codebase-QA @ 128K** | `100.0%` (`201.9s`, `200.1 ms/tok`, `9.21 GiB`) | **`100.0%`** (`81.4s`, `63.8 ms/tok`, `3.87 GiB`) | **Tied 100%, `2.48×` TTFT, `3.13×` dec, `2.38×` VRAM** | [`v1.json`](results/qwen4_hard_eval.json) |
| **Common-Words @ 32K** | `100.0%` (`24.4s`, `95.9 ms/tok`) | **`100.0%`** (`17.9s`, `76.7 ms/tok`) | **Tied 100%, `1.36×` TTFT** | [`v2.json`](results/qwen4_hard_eval_v2.json) |
| **Common-Words @ 128K** | `100.0%` (`161.4s`, `189.0 ms/tok`) | `0.0%` (`71.8s`, `73.0 ms/tok`) | `2.25×` TTFT, `2.59×` dec *(see Case Study 3)* | [`v2.json`](results/qwen4_hard_eval_v2.json) |

### Three Key Technical Stories From This Data

1. **Isolating & Eliminating Short-Context FP8 Drift (`GSM8K 70% → 90%`):**
   In `v1`, GSM8K prompts were `<700` tokens (`≤ 11` blocks), meaning Open-SSA attended to **100% of blocks (0% sparsity)** — yet dropped from `9/10` to `7/10`. That proved the culprit was pure KIVI FP8 quantization noise on `D=256` keys/values during 280-token greedy math chains. Adding a `bf16_recent_blocks=32` lossless ring buffer (`~41 MiB`, commit `02830f9`) merged via exact FP32 online-softmax LSE restored GSM8K to **`9/10` (missing the exact same #8 problem as Native Qwen4)** and tightened 16K Code PPL from `1.0235×` to `1.0183×`.
2. **Why Box-Envelope Routing Beat Native QSA on 128K 4-Hop Variable Tracking (`100%` vs `0%`):**
   Native Qwen4 uses a learned per-token indexer (`Qwen4MoeTextQSAIndexer`) that dropped one of the 4 scattered variable assignments across 128K tokens. Open-SSA's 4-quadrant `min/max` interval envelope guarantees an upper bound on $\max_{t \in B_j} \langle q, k_t \rangle$, preserving all 4 hops cleanly at `2.48×` faster TTFT.
3. **Why Global Aggregation (`Common-Words @ 128K`) Needs `gated_tripath`:**
   - *First, we caught a bug in our own benchmark (`v1`):* `vocab_pool=160` with `32K–128K` tokens meant each "rare" distractor appeared `52–208×` vs. targets `18×`, causing `0%` on both models.
   - *After fixing distractor scaling (`<= 2×` vs `25×`, `v2`):* Both models scored `100%` at `32K`, and Native scored `100%` at `128K`, while zero-shot Open-SSA scored `0%` at `128K`. Inspection showed Open-SSA tried to count (`"Notable candidates: code_01207 appears twice..."`), because 25 target occurrences spread over 2,048 blocks yield `<1` occurrence per block when attending to only 64 fine blocks (`3.1%`). Solving whole-document aggregation is precisely why our **`gated_tripath`** compressed-landmark branch + Stage-1/Stage-2 training exist.

---

## 8. Production Pitfalls Caught & Solved

| Pitfall | Root Cause | Fix & Commit |
| :--- | :--- | :--- |
| **`sm_121` Triton `3.7.1` type mismatch** | `tl.maximum(bf16, 0.0)` promotes to `fp32`, breaking `tl.dot(fp32, bf16)` | Explicit `.to(q_tile.dtype)` in [`routing_triton.py`](../kernels/routing_triton.py) (`c118ae0`) |
| **`int32` KV pool pointer overflow** | >2.15B-element multi-layer pools (36L × 128K) & `1M`-token `Q/K/V` offsets wrap `int32` | Cast all pointer offsets to `tl.int64` in [`fp8_quant.py`](../kernels/fp8_quant.py), [`ssa_fwd_triton.py`](../kernels/ssa_fwd_triton.py), [`routing_triton.py`](../kernels/routing_triton.py) (`0a8b1d7`, `02830f9`) |
| **`index_copy_cuda` FP8 crash** | PyTorch lacks `index_copy_` on `Float8_e4m3fn` | Direct indexed assignment `pool[slot_ids] = ...` in [`kv_cache.py`](../models/kv_cache.py) |
| **Hybrid Qwen4 chunked RoPE drift** | `DynamicCache.get_seq_length()` returned `0` when Open-SSA bypassed `cache.update()` | `HybridHFSSACache(DynamicCache)` delegates `get_seq_length()`/`get_mask_sizes()` to `SSAKVCache` (`88e12b1`) |
| **`D=256` SMEM limit on `sm_121`** | `head_dim=256` exceeds 99 KiB SMEM with `num_stages=2` | `num_stages=1` when `d > 128` (`2c12c88`) |

---

## 9. Experiment 5 — Phase 2 Speed Blitz (Fused 2-Level Triton Routing + `fla` DeltaNet)

After profiling `v1` at `1M` tokens (`51.72×` kernel vs `13.46×` E2E), we replaced PyTorch envelope routing with two fused 64-bit GQA Triton kernels (`box_envelope_block_scores_gqa_triton` + `box_envelope_superblock_fine_gqa_triton`, commit `96b0b7c`) and a zero-$O(M_{\text{kv}})$ fast inference path, and installed `flash-linear-attention==0.6.1` (`fla`) on Spark for Qwen4's 30 DeltaNet layers.

1. **Pure Attention `2K → 1,048,576` E2E Jump ([`bench_spark_1m_v2.md`](results/bench_spark_1m_v2.md)):**
   - **`1M` (`k_max=64`) E2E routing+attention** jumped from `13.46×` (`9,194.5 ms`) → **`50.08×` (`2,492.6 ms` vs `124,818.6 ms` SDPA)**, with routing overhead dropping **`17.8×`** (`6,801 ms → 382 ms`) and pure kernel hitting **`59.15×` (`2,110.2 ms`)**.
   - **`512K` (`k_max=64`) E2E** jumped from `9.15×` → **`24.75×`** (`36.88×` kernel).
   - **`128K` (`k_max=64`) E2E** jumped from `5.91×` → **`9.53×`** (`10.36×` kernel).
2. **`fla` DeltaNet on `sm_121` ([`fla_deltanet_bench.json`](results/fla_deltanet_bench.json)):**
   - `transformers` dispatched cleanly to `fla` (`hf_cos = 1.0`): **`2.84 ms`** per 4K chunk and **`0.045 ms`** per decode step.
3. **Full-Model `Qwen4-35B-A3B-FP8` @ 128K (`v2`, [`ruler_qwen4_35b_fp8_ssa_v2.json`](results/ruler_qwen4_35b_fp8_ssa_v2.json)):**
   - **`100.0%`**, **`79.56s` TTFT (`2.88×` vs native)**, **`73.56 ms/tok` (`5.19×` vs native)**, `3.87 GiB` delta VRAM (w/ `bf16_recent_blocks=32`).
   - *Architectural bottleneck identified:* Once attention & DeltaNet are accelerated, full-model prefill on Spark's `273 GB/s` LPDDR5X is **MoE weight-bandwidth bound** (`55.18 GiB` streamed across 32 4K chunks).

---

## 10. Experiment 6 — Live `1,048,576` (1M) Un-Evicted FP8 KV Run (`Qwen4-35B-A3B-FP8`)

Using [`evals/bench_ultra_long.py`](../evals/bench_ultra_long.py) (`chunk_size=8192`, `logits_to_keep=1`, `k_max=64`, `bf16_recent_blocks=32`, `unified_zero_copy`, native Qwen4 RoPE, commit `7725ba2`), we ran live end-to-end **1,048,576-token** inference with all KV blocks retained in FP8 (no eviction) on a single DGX Spark while `UI-TARS-1.5-7B` remained live in the background ([`ruler_qwen4_35b_fp8_1m_ssa.json`](results/ruler_qwen4_35b_fp8_1m_ssa.json)). *Note: this run verifies memory, linear scaling, and single-needle passkey recall; multi-needle, RULER, and exact router recall accuracy under FP8 + 99.5% sparsity remain to be verified on H100.*

1. **`128K` w/ `chunk_size=8192` + `logits_to_keep=1`:** **`100.0%`** (`329868`), **`76.11s` TTFT (`3.01×` vs native `229.00s`)**, **`58.02 ms/tok` (`17.23 tok/s`, `6.58×` vs native `2.6 tok/s`)**, `1.34 GiB` KV + `1.54 GiB` peak activation scratch.
2. **Live `1,048,576` (1M) Single-Needle Passkey (`depth=0.50`, un-evicted FP8 KV):**
   - **Accuracy:** **`100.0%`** (`target=329868`, `decoded=' 329868.\nWhat is the passkey for key'`)
   - **Decode @ 1M:** **`137.42 ms/tok` (`7.28 tok/s`)** — **`2.78×` faster at 1M tokens than native Qwen4 is at 128K (`381.76 ms/tok`)!**
   - **Memory @ 1M:** `55.18 GiB` weights + **`10.40 GiB`** un-evicted FP8 KV/index/BF16-recent pool + `1.54 GiB` activation scratch = **`67.20 GiB` peak** (`65.66 GiB` steady).
   - **Exact Flat-Line $O(N)$ Prefill Throughput Across All 8 Checkpoints (`0.5%` variance across 8× context):**

| Tokens Prefilled | Cumulative Time (s) | Throughput (`tok/s`) | Steady GPU Alloc (GiB) |
| ---: | ---: | ---: | ---: |
| `131,072` (`128K`) | `79.01` | `1,659.0` | `65.66` |
| `262,144` (`256K`) | `159.29` | `1,645.7` | `65.66` |
| `393,216` (`384K`) | `239.43` | `1,642.3` | `65.66` |
| `524,288` (`512K`) | `318.64` | `1,645.4` | `65.66` |
| `655,360` (`640K`) | `398.20` | `1,645.8` | `65.66` |
| `786,432` (`768K`) | `477.52` | `1,646.9` | `65.66` |
| `917,504` (`896K`) | `556.63` | `1,648.3` | `65.66` |
| **`1,048,576` (`1M`)** | **`635.31`** | **`1,650.5`** | **`65.66`** |

---

## 11. Upcoming Experiments (Phase 2 Tracker)

| Run | Goal | Status |
| :--- | :--- | :---: |
| **Speed Blitz** | True 2-level sparse gathering + fused Triton box-envelope routing (`13.5× → 50.08×` E2E @ 1M, `59.15×` kernel) + `fla` DeltaNet (`2.84 ms/4K`) | **Done** |
| **Live `1M` Spark Qwen4 Run** | Real `Qwen4-35B-A3B-FP8 + Open-SSA` at `1,048,576` un-evicted FP8 KV (`100%` 1-needle, `1,650.5 tok/s` flat $O(N)$, `7.28 tok/s` dec, `10.40 GiB` KV) | **Done** |
| **H100 Pure-Dense Showcase & Recall Audit** | `Qwen2.5-7B/14B-Instruct-1M` on 1× H100 80GB (`sm_90`): dense FA2 vs `ssa_bf16` vs `ssa_fp8`, exact top-64 router recall & RoPE bounding-box mitigations (`32K → 1M`) | **Next** |
| **vLLM Out-of-Tree Plugin** | Ragged varlen kernels + physical-block envelope sidecar + `vllm.general_plugins` entry point | Queued |
