# Open-SSA (`subq-ssa`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch + Triton](https://img.shields.io/badge/PyTorch_%2B_Triton-Zero_Compile-0E7C7B.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-0.1.0-green.svg)](pyproject.toml)

**Drop-in, zero-compile (pure Triton + PyTorch) 1M-context sparse attention and asymmetric INT8 KV archive for HuggingFace Transformers on a single GPU.**

Open-SSA patches stock HuggingFace models (`Qwen2.5`, `Qwen3`, `Qwen4` hybrid DeltaNet+Attention) in-place with a 2-level hierarchical block-sparse router and a 3-tier demand-paged INT8 KV cache—requiring **no C++/CUDA extension builds** and **no fine-tuning** for long-context inference.

![Open-SSA on 1x NVIDIA H100 80GB: Latency & Memory Scaling](docs/assets/h100_scaling.png)

---

## 5-Line Quickstart

```bash
pip install subq-ssa
# or from source:
# git clone https://github.com/drewsungg/subq-ssa.git && cd subq-ssa && pip install -e .
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from subq_ssa import SSAConfig, patch_hf_model_with_ssa, create_ssa_cache_for_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct-1M", torch_dtype="bfloat16", device_map="cuda")
cfg = SSAConfig.from_hf_model(model)  # H100-verified defaults: int8 KV, hybrid_center, SB=1024, K0=64
patch_hf_model_with_ssa(model, cfg)
cache = create_ssa_cache_for_model(model, cfg, max_seq_len=1_048_576)
out = model.generate(**inputs, past_key_values=cache, use_cache=True, max_new_tokens=64)
```

To reproduce a full **1,048,576-token** multi-needle passkey run in one command (auto-selecting `unified_zero_copy` on 7B or `offload_lossless` on 14B):

```bash
python examples/quickstart_1m.py --model Qwen/Qwen2.5-7B-Instruct-1M --context-len 1048576
```

---

## H100 80GB Benchmark Summary

All numbers below are measured on **1× NVIDIA H100 80GB HBM3** with zero fine-tuning (`block_size=64`, `superblock_size=1024`, `top_k_superblocks=64`, `k_max=64`, `hybrid_center`, `chunk_size=8192`). Primary logs: [`h100_tier1_7b.md`](docs/results/h100_tier1_7b.md) and [`h100_tier2_14b.md`](docs/results/h100_tier2_14b.md).

### `Qwen/Qwen2.5-7B-Instruct-1M` — Pure-GPU (`unified_zero_copy` vs. `dense_fa2`)

| Context | Mode | Median TTFT (s) | Speedup vs. Dense | Peak VRAM (GiB) | 4-Task Avg Acc* | 5-Task Avg Acc |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `32,768` | `dense_fa2` | `1.48` | `1.0×` | `17.10` | `87.5%` | `83.3%` |
| `32,768` | `ssa_int8` | `1.45` | `1.0×` | `16.60` | `87.5%` | `83.3%` |
| `131,072` | `dense_fa2` | `13.31` | `1.0×` | `22.35` | `87.5%` | `76.7%` |
| `131,072` | `ssa_int8` | `5.97` | **`2.2×`** | `20.31` | `87.5%` | `70.0%` |
| `262,144` | `dense_fa2` | `46.29` | `1.0×` | `29.35` | `87.5%` | `83.3%` |
| `262,144` | `ssa_int8` | `12.13` | **`3.8×`** | `25.26` | `87.5%` | `70.0%` |
| `524,288` | `dense_fa2` | `170.98` | `1.0×` | `43.35` | `62.5%` | `50.0%` |
| `524,288` | `ssa_int8` | `26.15` | **`6.5×`** | `35.31` | **`81.3%`** (`+18.8`) | **`65.0%`** (`+15.0`) |
| `1,048,576` | `dense_fa2` | `658.31` | `1.0×` | `71.50` | `62.5%` | `50.0%` |
| `1,048,576` | `ssa_bf16` | `OOM` | `-` | `>79.2` | `-` | `-` |
| `1,048,576` | `ssa_int8` | **`55.69`** | **`11.8×`** (`11.6×` mean) | **`55.10`** (`-16.4`) | `31.3%` | `25.0%` |

*\*4-Task Avg: `multi_niah`, `ruler_vt`, `ruler_multihop_qa`, `repo_qa`. 5-Task Avg adds `ruler_cwe` (global word-frequency counting).*

### `Qwen/Qwen2.5-14B-Instruct-1M` — Pure-GPU & Beyond-VRAM CPU Offload (`262K → 1M`)

| Context | Mode | Storage Tier | Median TTFT (s) | Peak VRAM (GiB) | 4-Task Avg Acc | Key Result |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| `262,144` | `dense_fa2` | `pure_gpu` | `111.65` | `76.64` | `87.5%` | Near 80 GiB H100 ceiling |
| `262,144` | `ssa_int8` | `pure_gpu` | **`26.70`** (`4.2×`) | **`57.72`** (`-18.9`) | `81.3%` | `100%` NIAH / VT / Multi-Hop |
| `524,288` | `dense_fa2` | `pure_gpu` | **`OOM`** | `>79.2` | `-` | Fails on 80 GB H100 |
| `524,288` | `ssa_int8` | `cpu_offload` | `146.72` | `61.95` | `56.3%` | `100%` VT & Multi-Hop QA |
| `1,048,576` | `dense_fa2` | `pure_gpu` | **`OOM`** | `>79.2` | `-` | Fails on 80 GB H100 |
| `1,048,576` | `ssa_int8` | `cpu_offload` | **`418.96`** | **`67.57`** | **`81.3%`** | **`100%` NIAH, `100%` VT, `100%` Multi-Hop** |

![Open-SSA Long-Context Retrieval & Reasoning Accuracy](docs/assets/accuracy_summary.png)

---

## Technical Highlights

1. **2-Level Chapter → Page Triton Router (`models/router.py`, `kernels/ssa_fwd_triton.py`):**
   Groups 64-token KV pages into 1,024-token superblocks (`SB=1024`, `K0=64`) using bound-preserving `(k_min, k_max)` box envelopes, then gathers `k_max=64` fine blocks per query tile. All Triton pool offsets use 64-bit pointer arithmetic (`tl.int64`) to survive >2.15B-element KV pools at 1M+ tokens.
2. **RoPE `hybrid_center` Mitigation (`λ = 0.5`):**
   Mitigates bounding-box inflation on high-frequency RoPE dimensions during envelope scoring without modifying attention weights or KV states.
3. **Asymmetric Per-Channel `int8` KV Archive (`kernels/fp8_quant.py`):**
   Dense Qwen2.5 models exhibit large `k_proj.bias` DC offsets (measured up to `k_max = 422` and `lse ~ 3763`), which collapse 3-bit-mantissa FP8 E4M3 (`cos = 0.064`). Open-SSA stores keys with per-channel asymmetric `int8` `(scale, zero)` and values with per-token asymmetric `int8`, fusing exact algebraic dot decomposition $\langle q, k_{\text{zero}} \rangle_{\text{fp32}} + \langle q \odot k_{\text{scale}}, k_q \rangle_{\text{tf32}}$ inside Triton (`cos = 0.999` vs. BF16 at 1 byte/element).
4. **3-Tier Demand-Paged KV Cache (`models/kv_cache.py`):**
   Supports `unified_zero_copy` (pure GPU / unified memory), `offload_lossless` (batched GPU top-k utility eviction + pinned H2D staging + demand-paged CPU cold pool), and `evict_sublinear` (landmark-backed fixed-VRAM).

---

## Honest Limitations & v0.2 Roadmap

- **Global aggregation tasks (`ruler_cwe`):** Selecting `k_max=64` blocks out of 16,384 (99.6% sparsity at 1M) cannot count global word frequencies across an entire document.
- **1M sparsity curve on 7B:** At `k_max=64`, `Qwen2.5-7B` holds strong through `524K` (`81.3%` 4-task / `65.0%` 5-task, beating dense FA2) before dropping at `1M` (`31.3%` / `25.0%`), whereas `14B` holds `100%` on NIAH, VT, and Multi-Hop QA at `1M`. Raising `k_max` or using Stage-1 router distillation trades latency for higher 1M recall.
- **Single-token decode dispatch on H100 vs. bandwidth-bound hardware:** On H100 (`3.35 TB/s` HBM3), per-layer Python dispatch + routing overhead makes 1-token decode slower than dense FA2 (`~68–92 ms/tok` on 7B, `~152 ms/tok` on 14B pure-GPU). On memory-bandwidth-bound unified memory (DGX Spark `273 GB/s`, `Qwen4-35B-A3B-FP8 @ 128K`), Open-SSA achieves **`5.1×–6.6×` faster decode** (see [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)).
- **v0.2 Roadmap:**
  - Fused single-token decode kernel & `torch.compile` / CUDA-graph support to cut H100 decode latency
  - Continuous batching (`batch_size > 1`)
  - vLLM / SGLang custom attention backend plugin
  - Adaptive `k_max` and distilled router checkpoints

---

## Reproducing Benchmarks & Running Tests

```bash
# Run the test suite (requires CUDA + Triton)
pytest -q

# Verify the 1M quickstart script without downloading weights
python examples/quickstart_1m.py --smoke-test

# Reproduce the H100 evaluation suite (resumable JSONL checkpoints)
python -m evals.eval_h100_suite \
  --tier tier1_7b_full \
  --model Qwen/Qwen2.5-7B-Instruct-1M \
  --config configs/ssa_qwen25_7b_1m.yaml \
  --output-jsonl docs/results/h100_tier1_7b.jsonl \
  --output-md docs/results/h100_tier1_7b.md
```

For earlier DGX Spark (`Qwen3-8B`, `Qwen4-35B-A3B-FP8`) and kernel microbenchmarks, see [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).
