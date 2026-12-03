# Open-SSA (`subq-ssa`)

**Repository:** https://github.com/drewsungg/subq-ssa

An open-source, reproducible ultra-long-context language model architecture inspired by **SubQ Savant**, **DeepSeek NSA/DSA**, **MoBA**, **Quest**, **SeerAttention-R**, and **DuoAttention**:

- **Subquadratic Sparse Attention (SSA):** GQA-aligned 2-level hierarchical block-sparse attention (`block_size=64`, `superblock_size=4096`) with bound-preserving `min/max` envelopes, learned compressed landmarks, and sink + sliding-window anchors.
- **Sublinear 3-Tier Paged KV Cache:** FP8 (per-channel K / per-token V) hot pool + compressed routing index + `unified_zero_copy` (DGX Spark), `offload_lossless` (discrete GPU + pinned host RAM), or `evict_sublinear` policies.
- **Qwen Donor Surgery:** Non-invasive Hugging Face attention patching (`Qwen/Qwen3-8B` baseline) with YaRN RoPE scaling for 1M–4M token contexts.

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
| **M6** | Stage-1 KL router distillation, curriculum training, RULER & FA2/FA3 bench | Pending |
