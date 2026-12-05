# Open-SSA (`subq-ssa`)

**Repository:** https://github.com/drewsungg/subq-ssa

An open-source, reproducible ultra-long-context language model architecture inspired by **SubQ Savant**, **DeepSeek NSA/DSA**, **MoBA**, **Quest**, **SeerAttention-R**, and **DuoAttention**:

- **Subquadratic Sparse Attention (SSA):** GQA-aligned 2-level hierarchical block-sparse attention (`block_size=64`, `superblock_size=4096`) with bound-preserving `min/max` envelopes, learned compressed landmarks, and sink + sliding-window anchors.
- **Sublinear 3-Tier Paged KV Cache:** FP8 (per-channel K / per-token V) hot pool + compressed routing index + `unified_zero_copy` (DGX Spark), `offload_lossless` (discrete GPU + pinned host RAM), or `evict_sublinear` policies.
- **Qwen Donor Surgery:** Non-invasive Hugging Face attention patching (`Qwen/Qwen3-8B` baseline & `Qwen/Qwen4-35B-A3B-FP8` hybrid DeltaNet+QSA) with YaRN RoPE scaling for 1M–4M token contexts.

> **Early Spark Benchmarks & Engineering Log (WIP — H100 long-context accuracy & router recall verification in progress):** See [**`docs/EXPERIMENTS.md`**](docs/EXPERIMENTS.md) (raw outputs in [`docs/results/`](docs/results/)) — **`59.15×` kernel / `50.08×` E2E** speedup over PyTorch SDPA at **1,048,576 tokens**, **`3.01×` TTFT / `6.58×` decode** on `Qwen4-35B-A3B-FP8` at 128K, and live **`1,048,576`-token (1M)** un-evicted FP8 KV single-needle passkey inference (`1,650.5 tok/s` prefill, `7.28 tok/s` decode, `10.40 GiB` FP8 KV on DGX Spark).

## Quickstart

### 1. Local WSL2 (`lumine`, RTX 4080 `sm_89`)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_wsl_pytest.ps1 tests/test_m0_env.py
```

### 2. NVIDIA DGX Spark (`sm_121`, 128 GB Unified Memory)
```bash
source scripts/env_spark.sh
pytest -v -s tests/test_m0_env.py
```

### 3. GCP A100 / H100 (`sm_80` / `sm_90`)
```bash
pip install -e .
pytest -v -s tests/test_m0_env.py
```

## Milestone Roadmap

| Milestone | Scope | Status |
| :--- | :--- | :---: |
| **M0** | Repo scaffold, WSL2/Spark/CUDA env, `SSAConfig`, Triton smoke test | **Done** |
| **M1** | Pure PyTorch reference SSA (`seq_len=512`, `fp64` `gradcheck`) | **Done** |
| **M2** | Triton forward & hierarchical routing kernels (prefill + GQA decode) | **Done** |
| **M3** | Triton split atomic-free backward (`dQ`, inverted-CSR `dK/dV`) & autograd | **Done** |
| **M4** | FP8 KIVI-aligned quant & 3-tier paged KV cache (1M–4M stress test) | **Done** |
| **M5** | YaRN RoPE + HF `Qwen3-8B` attention patch | **Done** |
| **M6** | Stage-1 KL router distillation, curriculum training, RULER & FA2/FA3 bench | **Done** |

## Training & Evaluation CLI

```bash
# Stage-1: Freeze backbone and distill dense block mass into SSA routers
python -m training.train_ssa --model Qwen/Qwen3-8B --config configs/ssa_qwen3_8b_4m.yaml --stage 1_distill --apply-yarn --steps 500 --seq-len 4096

# Stage-2: Sparse end-to-end adaptation (gated_tripath + auxiliary KL loss)
python -m training.train_ssa --model Qwen/Qwen3-8B --config configs/ssa_qwen3_8b_4m.yaml --stage 2_adapt --apply-yarn --gradient-checkpointing --steps 500 --seq-len 32768

# RULER / Multi-key Passkey NIAH evaluation
python -m evals.ruler_niah --model Qwen/Qwen3-8B --config configs/ssa_qwen3_8b_4m.yaml --apply-yarn --context-lens 4096,32768,131072,1048576 --depths 0.1,0.5,0.9

# Chunked Perplexity (dense vs. SSA delta)
python -m evals.perplexity --model Qwen/Qwen3-8B --config configs/ssa_qwen3_8b_4m.yaml --apply-yarn --compare-dense --synthetic-len 8192

# Triton SSA vs. PyTorch SDPA kernel benchmark
python -m evals.bench_kernels --config configs/ssa_qwen3_8b_4m.yaml --seq-lens 2048,8192,32768,131072 --output-csv bench.csv --output-md bench.md
```
