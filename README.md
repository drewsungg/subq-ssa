# Open-SSA (`subq-ssa`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch + Triton](https://img.shields.io/badge/PyTorch_%2B_Triton-Zero_Compile-E85D2A.svg)](pyproject.toml)

Drop-in, zero-compile 1M-context sparse attention and asymmetric INT8 KV archive for HuggingFace Transformers on a single GPU.

Open-SSA patches stock `Qwen2.5`, `Qwen3`, and `Qwen4` models in-place with a 2-level Triton block-sparse router and a 3-tier demand-paged KV cache—no C++/CUDA extensions and no fine-tuning required.

![Open-SSA H100 Scaling](docs/assets/h100_scaling.png)

## Quickstart

```bash
pip install subq-ssa
```

```python
from transformers import AutoModelForCausalLM
from subq_ssa import SSAConfig, patch_hf_model_with_ssa, create_ssa_cache_for_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct-1M", torch_dtype="bfloat16", device_map="cuda")
cfg = SSAConfig.from_hf_model(model)  # int8 KV, hybrid_center, SB=1024, K0=64
patch_hf_model_with_ssa(model, cfg)
cache = create_ssa_cache_for_model(model, cfg, max_seq_len=1_048_576)
out = model.generate(**inputs, past_key_values=cache, use_cache=True, max_new_tokens=64)
```

Reproduce a full 1M-token passkey run in one command (auto-selects pure GPU on 7B or CPU offload on 14B):

```bash
python examples/quickstart_1m.py --model Qwen/Qwen2.5-7B-Instruct-1M --context-len 1048576
```

## H100 80GB Results

Measured on 1× NVIDIA H100 80GB HBM3 (`block_size=64`, `SB=1024`, `K0=64`, `k_max=64`, `hybrid_center`, `chunk_size=8192`). All latency values are task means; VRAM is peak allocated GiB. Raw logs: [`h100_tier1_7b.md`](docs/results/h100_tier1_7b.md), [`h100_tier2_14b.md`](docs/results/h100_tier2_14b.md).

### Qwen2.5-7B-Instruct-1M (Pure GPU)

| Context | Mode | Mean TTFT | Speedup | Peak VRAM | 4-Task Acc* | 5-Task Acc |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `32K` | `dense_fa2` | `1.52s` | `1.0x` | `17.1 GiB` | `87.5%` | `83.3%` |
| `32K` | `ssa_int8` | `2.64s` | `0.6x` | `16.6 GiB` | `87.5%` | `83.3%` |
| `128K` | `dense_fa2` | `12.80s` | `1.0x` | `22.4 GiB` | `87.5%` | `76.7%` |
| `128K` | `ssa_int8` | `5.95s` | **`2.2x`** | `20.3 GiB` | `87.5%` | `70.0%` |
| `262K` | `dense_fa2` | `44.32s` | `1.0x` | `29.4 GiB` | `87.5%` | `83.3%` |
| `262K` | `ssa_int8` | `11.83s` | **`3.7x`** | `25.3 GiB` | `87.5%` | `70.0%` |
| `524K` | `dense_fa2` | `163.54s` | `1.0x` | `43.4 GiB` | `62.5%` | `50.0%` |
| `524K` | `ssa_int8` | `25.45s` | **`6.4x`** | `35.3 GiB` | **`81.3%`** | **`65.0%`** |
| `1M` | `dense_fa2` | `628.59s` | `1.0x` | `71.5 GiB` | `62.5%` | `50.0%` |
| `1M` | `ssa_bf16` | `OOM` | `-` | `>79.2 GiB` | `-` | `-` |
| `1M` | `ssa_int8` | **`54.18s`** | **`11.6x`** | **`55.1 GiB`** | `31.3%` | `25.0%` |

*\*4-Task Acc: `multi_niah`, `ruler_vt`, `ruler_multihop_qa`, `repo_qa`. 5-Task Acc adds `ruler_cwe`.*

### Qwen2.5-14B-Instruct-1M (Pure GPU → CPU Offload)

| Context | Mode | Storage | Mean TTFT | Peak VRAM | 4-Task Acc | Notes |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| `262K` | `dense_fa2` | `pure_gpu` | `111.82s` | `76.6 GiB` | `87.5%` | Near 80 GiB ceiling |
| `262K` | `ssa_int8` | `pure_gpu` | **`28.74s`** (`3.9x`) | **`57.7 GiB`** | `81.3%` | `100%` NIAH / VT / Multi-Hop |
| `524K` | `dense_fa2` | `pure_gpu` | **`OOM`** | `>79.2 GiB` | `-` | Fails on 80 GB H100 |
| `524K` | `ssa_int8` | `cpu_offload` | `149.82s` | `62.0 GiB` | `56.3%` | `100%` VT & Multi-Hop |
| `1M` | `dense_fa2` | `pure_gpu` | **`OOM`** | `>79.2 GiB` | `-` | Fails on 80 GB H100 |
| `1M` | `ssa_int8` | `cpu_offload` | **`408.94s`** | **`67.6 GiB`** | **`81.3%`** | **`100%` NIAH / VT / Multi-Hop** |

![Open-SSA Retrieval and Reasoning Accuracy](docs/assets/accuracy_summary.png)

## Technical Highlights

- **2-level chapter → page Triton router:** `models/router.py` scores 1,024-token superblocks (`K0=64`) using bound-preserving `(k_min, k_max)` envelopes before selecting `k_max=64` 64-token pages. All pool offsets in `kernels/ssa_fwd_triton.py` use `tl.int64` to address >2.15B-element 1M KV pools.
- **RoPE `hybrid_center` mitigation:** At 1M tokens, 40–47% of RoPE channels wrap past $\pm\pi$, inflating interval upper bounds. Setting `rope_mitigation="hybrid_center"` (`λ=0.5`) suppresses wrapped-frequency envelope inflation without modifying attention weights.
- **Qwen2.5 `k_max = 422` FP8 → INT8 fix:** Real Qwen2.5 `k_proj.bias` channels reach `|k| = 422` (`lse ~ 3763`), breaking 3-bit-mantissa FP8 E4M3 (`cos = 0.064`). Fusing asymmetric per-channel `int8` `(scale, zero)` via $\langle q, k_{\text{zero}} \rangle_{\text{fp32}} + \langle q \odot k_{\text{scale}}, k_q \rangle_{\text{tf32}}$ in `kernels/fp8_quant.py` restores `cos = 0.999` BF16 parity at 1 byte/element.
- **Demand-paged 3-tier KV cache:** `models/kv_cache.py` pairs batched GPU top-k utility eviction with pinned H2D staging and a demand-paged CPU cold archive (`offload_lossless`), fitting 14B @ 1M inside `67.6 GiB` VRAM.

## Limitations & v0.2 Roadmap

- **Global counting (`ruler_cwe`):** 99.5% block sparsity (`64 / 16,384` blocks) cannot aggregate global word frequencies across an entire document.
- **7B @ 1M recall ceiling:** At `k_max=64`, 7B holds `81.3%` 4-task accuracy at `524K` before dropping to `31.3%` at `1M`; 14B holds `81.3%` (`100%` NIAH/VT/Multi-Hop) at `1M`. Raising `k_max` or Stage-1 router distillation trades speed for higher 1M recall.
- **H100 single-token decode overhead:** Per-layer Python dispatch makes 1-token decode slower than dense FA2 on H100 (`68–92 ms/tok` on 7B, `152 ms/tok` on 14B), whereas on bandwidth-bound unified memory (DGX Spark `273 GB/s`, `Qwen4-35B-A3B-FP8`), Open-SSA reaches **`5.1x–6.6x` decode speedup** ([`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)).
- **v0.2 targets:** Fused single-token decode kernel + CUDA graphs, continuous batching (`batch > 1`), and a vLLM attention backend plugin.

## Reproduce & Test

```bash
pytest -q
python examples/quickstart_1m.py --smoke-test
python -m evals.eval_h100_suite --tier tier1_7b_full --model Qwen/Qwen2.5-7B-Instruct-1M --config configs/ssa_qwen25_7b_1m.yaml
```
