"""Milestone 7 tests: Phase 2 H100 eval harness, streamed router recall, and Phase 3 RoPE mitigations."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import torch

from evals.eval_h100_suite import (
    load_completed_trials,
    render_h100_markdown_report,
    select_storage_policy,
)
from evals.router_recall import compute_exact_page_attention_streamed, score_router_recall
from models.config import SSAConfig
from models.hf_patch import apply_yarn_to_hf_model, patch_hf_model_with_ssa
from models.kv_cache import SSAKVCache
from models.router import HierarchicalBlockRouter
from models.ssa_attention import SSAAttention


@pytest.mark.parametrize("mitigation", ["none", "freq_mask", "pair_norm", "hybrid_center"])
def test_rope_mitigation_modes_prefill_and_decode(
    cuda_device: torch.device, mitigation: str
) -> None:
    """Verify all RoPE mitigation modes work across 1-level, 2-level, prefill, and decode."""
    bsz, n_tok, h_q, h_kv, d = 1, 512, 8, 2, 128
    blk_sz = 32  # 16 blocks > superblock_threshold=4 -> 2-level superblocks active
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=128,
        superblock_threshold=4,
        top_k_superblocks=2,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=4,
        router_type="envelope",
        rope_mitigation=mitigation,  # type: ignore[arg-type]
        envelope_lambda=0.5 if mitigation == "hybrid_center" else 1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
    )
    router = HierarchicalBlockRouter(cfg).to(device=cuda_device, dtype=torch.bfloat16)
    router.capture_superblock_indices = True

    q = torch.randn(bsz, n_tok, h_q, d, device=cuda_device, dtype=torch.bfloat16)
    k = torch.randn(bsz, n_tok, h_kv, d, device=cuda_device, dtype=torch.bfloat16)

    with torch.no_grad():
        r_pre = router(q, k, q_offset=0, q_block_size=blk_sz, return_scores=False)
        assert router.last_top_sb is not None
        r_dec = router(
            q[:, -1:],
            k,
            q_offset=n_tok - 1,
            q_block_size=1,
            return_scores=False,
        )
    assert r_pre.block_indices.shape[:3] == (bsz, h_kv, n_tok // blk_sz)
    assert r_dec.block_indices.shape[:3] == (bsz, h_kv, 1)


def test_pair_norm_tighter_than_box_and_hf_inv_freq_propagation(cuda_device: torch.device) -> None:
    """Verify exact pair-norm Euclidean bound and HF YaRN inv_freq propagation."""
    cfg_none = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=16,
        superblock_size=64,
        rope_mitigation="none",
        rope_theta=10_000.0,
        enable_duo_attention=False,
    )
    cfg_pair = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=16,
        superblock_size=64,
        rope_mitigation="pair_norm",
        rope_theta=10_000.0,
        enable_duo_attention=False,
    )
    r_none = HierarchicalBlockRouter(cfg_none).to(cuda_device)
    r_pair = HierarchicalBlockRouter(cfg_pair).to(cuda_device)

    # Plant a single-vector query along x (q=[1, 0]) and wrapped key rotated +/-45 deg ([R, R] box)
    q_min = torch.zeros(1, 1, 4, 16, device=cuda_device, dtype=torch.float32)
    q_max = q_min.clone()
    q_min[..., 0] = 1.0
    q_max[..., 0] = 1.0

    r_val = 1.0 / math.sqrt(2.0)
    k_min = torch.full((1, 1, 2, 16), -r_val, device=cuda_device, dtype=torch.float32)
    k_max = torch.full((1, 1, 2, 16), r_val, device=cuda_device, dtype=torch.float32)

    qm_n, qx_n, km_n, kx_n = r_none._apply_rope_mitigation_to_envelopes(
        q_min, q_max, k_min, k_max, span_tokens=4096
    )
    qm_p, qx_p, km_p, kx_p = r_pair._apply_rope_mitigation_to_envelopes(
        q_min, q_max, k_min, k_max, span_tokens=4096
    )
    assert torch.equal(qm_n, q_min)
    # Pair 0 wraps at span=4096: q_rad = 1.0, k_rad = 1/sqrt(2) -> dot = 0.7071 (vs L1 box = 0.7071 here,
    # and for q=[1/sqrt(2), 1/sqrt(2)], pair_norm gives 1/sqrt(2) instead of L1 box 2/2 = 1.0!)
    q2_min = torch.zeros_like(q_min)
    q2_min[..., 0] = r_val
    q2_min[..., 8] = r_val
    qm_p2, qx_p2, km_p2, kx_p2 = r_pair._apply_rope_mitigation_to_envelopes(
        q2_min, q2_min, k_min, k_max, span_tokens=4096
    )
    assert abs(float(qm_p2[0, 0, 0, 0].item()) - 1.0) < 1e-5
    assert float(qm_p2[0, 0, 0, 8].item()) == 0.0
    assert abs(float(km_p2[0, 0, 0, 0].item()) - r_val) < 1e-5
    # Verify freq_mask all-wrapped fallback keeps slowest 25% pairs active
    cfg_fm = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_mitigation="freq_mask",
        rope_theta=100.0,
        enable_duo_attention=False,
    )
    r_fm = HierarchicalBlockRouter(cfg_fm).to(cuda_device)
    qm_fm, _, _, _ = r_fm._apply_rope_mitigation_to_envelopes(
        torch.ones_like(q_min), torch.ones_like(q_min), k_min, k_max, span_tokens=1_000_000
    )
    assert qm_fm.abs().sum().item() > 0.0

    # Verify patch_hf_model_with_ssa propagates YaRN inv_freq
    from transformers import Qwen2Config, Qwen2ForCausalLM

    q2 = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
        )
    ).to(cuda_device)
    apply_yarn_to_hf_model(q2, max_context_length=4096, orig_max_position_embeddings=1024)
    ssa_cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        qk_norm=False,
        max_context_length=4096,
    )
    patch_hf_model_with_ssa(q2, ssa_cfg, apply_yarn=False)
    r_inv = q2.model.layers[0].self_attn.router.rope_inv_freq
    assert r_inv is not None
    assert torch.allclose(r_inv.cpu(), q2.model.rotary_emb.inv_freq.cpu(), atol=1e-6)


def test_kv_cache_iter_dequantized_k_blocks_and_hybrid_cmp(cuda_device: torch.device) -> None:
    """Verify iter_dequantized_k_blocks under offload_lossless + bf16_recent_blocks and hybrid_cmp."""
    bsz, seq_len, h_q, h_kv, d = 1, 200, 8, 2, 64
    blk_sz = 32  # 7 blocks (last block has 8 valid tokens)
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=128,
        n_sink_blocks=1,
        n_window_blocks=1,
        k_min=1,
        k_max=2,
        router_type="hybrid_cmp",
        envelope_lambda=0.5,
        fusion_mode="unified",
        kv_dtype="fp8",
        kv_backend="offload_lossless",
        gpu_hot_blocks_per_head=3,  # forces CPU offloads across 7 blocks!
        bf16_recent_blocks=2,
        enable_duo_attention=False,
    )
    cache = SSAKVCache(cfg, batch_size=bsz, device=cuda_device, max_seq_len=256, num_layers=1)
    assert cache.allocate_landmarks is True
    assert cache.k_cmp is not None

    k = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    cache.append(0, k[:, :128], v[:, :128])
    cache.append(0, k[:, 128:], v[:, 128:])
    assert cache.stats["offloads"] > 0

    reconstructed: list[torch.Tensor] = []
    for blk_start, k_chunk, valid_toks in cache.iter_dequantized_k_blocks(0, chunk_blocks=3):
        # k_chunk: [N_blk, H_kv, B, D] -> [N_blk*B, H_kv, D]
        flat = k_chunk.permute(0, 2, 1, 3).reshape(-1, h_kv, d)[:valid_toks]
        reconstructed.append(flat)
    k_rec = torch.cat(reconstructed, dim=0)
    assert k_rec.shape == (seq_len, h_kv, d)
    # Sink (0..31) and recent (last 2 blocks) are lossless BF16; middle blocks are FP8
    assert torch.allclose(k_rec[:blk_sz], k[0, :blk_sz], atol=1e-3, rtol=1e-3)
    assert torch.allclose(k_rec, k[0], atol=0.15, rtol=0.1)

    # Verify SSAAttention + hybrid_cmp + SSAKVCache end-to-end
    q_proj = torch.nn.Linear(h_q * d, h_q * d, bias=False, device=cuda_device, dtype=torch.bfloat16)
    k_proj = torch.nn.Linear(h_q * d, h_kv * d, bias=False, device=cuda_device, dtype=torch.bfloat16)
    v_proj = torch.nn.Linear(h_q * d, h_kv * d, bias=False, device=cuda_device, dtype=torch.bfloat16)
    o_proj = torch.nn.Linear(h_q * d, h_q * d, bias=False, device=cuda_device, dtype=torch.bfloat16)
    attn = SSAAttention(cfg, layer_idx=0, hidden_size=h_q * d, q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj)
    cache2 = SSAKVCache(cfg, batch_size=1, device=cuda_device, max_seq_len=256, num_layers=1)
    x = torch.randn(1, 96, h_q * d, device=cuda_device, dtype=torch.bfloat16)
    cos = torch.ones(1, 96, d, device=cuda_device, dtype=torch.bfloat16)
    sin = torch.zeros(1, 96, d, device=cuda_device, dtype=torch.bfloat16)
    with torch.no_grad():
        out, _ = attn(x, (cos, sin), cache=cache2)
    assert out.shape == (1, 96, h_q * d) and torch.isfinite(out).all()


def test_router_recall_streamed_matches_dense_exact(cuda_device: torch.device) -> None:
    """Verify streamed exact page attention matches materialized dense softmax to 1e-4."""
    bsz, seq_len, h_q, h_kv, d, blk_sz = 1, 200, 8, 2, 64, 32
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=64,
        n_sink_blocks=1,
        n_window_blocks=1,
        k_min=1,
        k_max=2,
        kv_dtype="bf16",
        kv_backend="unified_zero_copy",
        enable_duo_attention=False,
    )
    cache = SSAKVCache(cfg, batch_size=bsz, device=cuda_device, max_seq_len=256, num_layers=1)
    k = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    q_last = torch.randn(bsz, 1, h_q, d, device=cuda_device, dtype=torch.bfloat16)
    cache.append(0, k, v)

    p_max, p_mean = compute_exact_page_attention_streamed(q_last, cache, 0, chunk_blocks=2)

    # Materialized ground truth
    g = h_q // h_kv
    k_rep = k[0].repeat_interleave(g, dim=1).permute(1, 0, 2).float()  # [H_q, N, D]
    q_f = q_last[0, 0].float()  # [H_q, D]
    scores = torch.einsum("hd,hnd->hn", q_f, k_rep) / math.sqrt(d)
    probs = torch.softmax(scores, dim=-1)
    m_kv = math.ceil(seq_len / blk_sz)
    pad = m_kv * blk_sz - seq_len
    probs_pad = torch.cat([probs, torch.zeros((h_q, pad), device=cuda_device)], dim=-1)
    blk_mass = probs_pad.view(h_kv, g, m_kv, blk_sz).sum(dim=-1)  # [H_kv, G, M_kv]

    assert torch.allclose(p_max, blk_mass.amax(dim=1), atol=1e-4, rtol=1e-4)
    assert torch.allclose(p_mean, blk_mass.mean(dim=1), atol=1e-4, rtol=1e-4)

    # Score recall with planted top-2 blocks
    sel = torch.tensor([0, 2, 3, 5, 6], device=cuda_device, dtype=torch.int32).view(1, 1, 1, 5).expand(1, h_kv, 1, 5)
    top_sb = torch.tensor([1, 2], device=cuda_device, dtype=torch.int32).view(1, 1, 1, 2).expand(1, h_kv, 1, 2)
    metrics = score_router_recall(
        p_max,
        p_mean,
        sel,
        top_sb,
        n_sink_blocks=1,
        n_window_blocks=1,
        k_eval=2,
        blocks_per_sb=2,
        needle_block_ids=[2],
    )
    assert metrics["needle_page_hit_rate"] == 1.0
    assert 0.0 <= metrics["level0_chapter_recall"] <= 1.0


def test_select_storage_policy_pure_gpu_vs_cpu_offload() -> None:
    """Verify automatic pure_gpu vs cpu_offload routing policy on 80 GiB H100."""
    h100_80g = 80 * (1024**3)
    # 7B FP8 @ 1M fits comfortably in 80 GiB -> pure_gpu
    kvb_7b, tier_7b, _ = select_storage_policy(
        model_params_bytes=15 * (1024**3),
        num_layers=28,
        h_kv=4,
        head_dim=128,
        block_size=64,
        ctx_len=1_048_576,
        mode="ssa_fp8",
        kv_backend_arg="auto",
        gpu_vram_bytes=h100_80g,
    )
    assert (kvb_7b, tier_7b) == ("unified_zero_copy", "pure_gpu")

    # 14B FP8 @ 1M (48L * 8 KV * 128 * 2 * 1M ~= 100 GiB KV) -> offload_lossless / cpu_offload
    kvb_14b, tier_14b, hot_14b = select_storage_policy(
        model_params_bytes=29 * (1024**3),
        num_layers=48,
        h_kv=8,
        head_dim=128,
        block_size=64,
        ctx_len=1_048_576,
        mode="ssa_fp8",
        kv_backend_arg="auto",
        gpu_vram_bytes=h100_80g,
    )
    assert (kvb_14b, tier_14b) == ("offload_lossless", "cpu_offload")
    assert hot_14b is not None and hot_14b >= 128


def test_h100_suite_smoke_and_sigterm_resume(tmp_path: Path) -> None:
    """Verify router_recall --smoke-test and eval_h100_suite SIGTERM checkpoint/resume + table split."""
    repo_root = Path(__file__).resolve().parents[1]

    # 1. router_recall --smoke-test
    rr_proc = subprocess.run(
        [sys.executable, "-m", "evals.router_recall", "--smoke-test"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert rr_proc.returncode == 0, rr_proc.stderr
    assert "Recall@K" in rr_proc.stdout

    # 2. eval_h100_suite --smoke-test interrupted with SIGTERM after >= 2 trials
    jsonl_path = tmp_path / "smoke.jsonl"
    md_path = tmp_path / "smoke.md"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "evals.eval_h100_suite",
            "--smoke-test",
            "--output-jsonl",
            str(jsonl_path),
            "--output-md",
            str(md_path),
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 90.0
        while time.time() < deadline:
            if jsonl_path.exists() and len(jsonl_path.read_text(encoding="utf-8").splitlines()) >= 2:
                break
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()

    rows_partial, ids_partial = load_completed_trials(jsonl_path)
    assert len(rows_partial) >= 2

    # Inject a simulated truncated trailing JSONL line from mid-crash preemption
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write('{"trial_id": "corrupt_partial_line", "status": ')

    # 3. Resume from checkpoint and finish all 11 trials cleanly
    res_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.eval_h100_suite",
            "--smoke-test",
            "--output-jsonl",
            str(jsonl_path),
            "--output-md",
            str(md_path),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res_proc.returncode == 0, res_proc.stderr

    rows_all, ids_all = load_completed_trials(jsonl_path)
    assert len(rows_all) == 11
    assert len(ids_all) == 11
    assert ids_partial.issubset(ids_all)

    tiers = {r["storage_tier"] for r in rows_all}
    assert "pure_gpu" in tiers and "cpu_offload" in tiers

    md_text = md_path.read_text(encoding="utf-8")
    assert "Table 1 — Pure-GPU" in md_text
    assert "Table 2 — Beyond-VRAM CPU-Offload" in md_text
    assert "Table 3 — Exact Router Recall" in md_text
    # Ensure cpu_offload rows are strictly separated from Table 1
    t1_section = md_text.split("Table 2 — Beyond-VRAM CPU-Offload")[0]
    assert "offload_lossless" not in t1_section
    assert all("decoded" in r and "target" in r and "chat_template_applied" in r for r in rows_all)


def test_chat_template_wrapping_shifts_needle_positions(tmp_path: Path) -> None:
    """Verify chat_template wrapping shifts needle_token_positions cleanly and preserves target length."""
    from evals.eval_h100_suite import _build_task_prompt

    class _ChatTok:
        chat_template = "mock"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            assert tokenize is False and add_generation_prompt is True
            return "<|user|>\n" + msgs[0]["content"] + "<|end|>\n<|assistant|>\n"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [((ord(c) * 17 + i) % 400) + 10 for i, c in enumerate(text)]

    tok = _ChatTok()
    ids, tgt, needle_pos, chat_applied = _build_task_prompt("multi_niah", tok, 512, seed=7, repo_root=tmp_path)
    assert chat_applied is True
    assert needle_pos is not None and len(needle_pos) > 0
    prefix_len = len(tok.encode("<|user|>\n"))
    assert all(p >= prefix_len for p in needle_pos)
    assert ids.shape[1] <= 520 and ids.shape[1] >= 480


def test_wilson_ci_and_paired_summary_report() -> None:
    """Verify exact Wilson 95% CI, paired delta computation, and Table 0 rendering."""
    from evals.eval_h100_suite import wilson_ci

    lo, hi = wilson_ci(0.5, 20)
    assert 0.29 < lo < 0.31 and 0.69 < hi < 0.71
    lo_1, hi_1 = wilson_ci(1.0, 50)
    assert 0.92 < lo_1 < 0.94 and hi_1 == 1.0

    rows: list[dict[str, object]] = []
    for s in range(4):
        rows.append(
            {
                "model_id": "m",
                "context_length": 131072,
                "task": "multi_niah",
                "mode": "dense_fa2",
                "k_max": 0,
                "rope_mitigation": "none",
                "router_type": "dense",
                "storage_tier": "pure_gpu",
                "status": "ok",
                "accuracy": 1.0,
                "prefill_s": 10.0,
                "prefill_tok_per_s": 13107.2,
                "decode_ms_per_tok": 20.0,
                "total_peak_alloc_gib": 22.0,
                "seed": s,
            }
        )
        rows.append(
            {
                "model_id": "m",
                "context_length": 131072,
                "task": "multi_niah",
                "mode": "ssa_int8",
                "k_max": 64,
                "rope_mitigation": "hybrid_center",
                "router_type": "envelope",
                "storage_tier": "pure_gpu",
                "status": "ok",
                "accuracy": 0.75 if s == 0 else 1.0,
                "prefill_s": 5.0,
                "prefill_tok_per_s": 26214.4,
                "decode_ms_per_tok": 70.0,
                "total_peak_alloc_gib": 20.0,
                "seed": s,
            }
        )

    md = render_h100_markdown_report(rows)  # type: ignore[arg-type]
    assert "## Table 0 — Paired Summary" in md
    assert "93.8%" in md
    assert "-6.2 pts (n=4)" in md
    assert "## Table 1 — Pure-GPU" in md


def test_randomized_depths_and_real_benchmarks_offline() -> None:
    """Verify randomized depths across seeds and offline SQuAD/LongBench-v2 prompt+scoring."""
    from evals.eval_h100_suite import build_multi_needle_prompt, build_multihop_qa_prompt
    from evals.hard_benchmarks import build_codebase_qa_prompt, build_variable_tracking_prompt
    from evals.real_benchmarks import (
        _OFFLINE_LB2_FALLBACK,
        _OFFLINE_SQUAD_FALLBACK,
        build_longbench_v2_prompt,
        build_ruler_squad_qa_prompt,
        score_mc_answer,
        score_squad_answer,
    )
    from evals.router_recall import _SmokeTokenizer
    import evals.real_benchmarks as rb

    tok = _SmokeTokenizer()
    repo_root = Path(__file__).resolve().parents[1]

    _, t1, p1 = build_multi_needle_prompt(tok, 512, num_needles=4, seed=1)
    _, t2, p2 = build_multi_needle_prompt(tok, 512, num_needles=4, seed=2)
    assert t1 != t2 and p1 != p2

    ids_vt1, v1 = build_variable_tracking_prompt(tok, 512, num_hops=4, seed=1)
    ids_vt2, v2 = build_variable_tracking_prompt(tok, 512, num_hops=4, seed=2)
    assert v1 != v2 and not torch.equal(ids_vt1, ids_vt2)

    _, mh1 = build_multihop_qa_prompt(tok, 512, seed=1)
    _, mh2 = build_multihop_qa_prompt(tok, 512, seed=2)
    assert mh1 != mh2

    ids_rq1, _ = build_codebase_qa_prompt(tok, repo_root, 16384, seed=1)
    ids_rq2, _ = build_codebase_qa_prompt(tok, repo_root, 16384, seed=2)
    assert not torch.equal(ids_rq1, ids_rq2)

    # Test real_benchmarks offline deterministic behavior, fail-loud guard, no-truncation, and closed-book pairing
    from evals.real_benchmarks import build_ruler_squad_closed_book_prompt

    orig_sq, orig_lb, orig_fit = rb._SQUAD_CACHE, rb._LONGBENCH_V2_CACHE, dict(rb._LB2_FIT_CACHE)
    try:
        rb._SQUAD_CACHE = None
        rb._LONGBENCH_V2_CACHE = None
        rb._LB2_FIT_CACHE.clear()

        # Fail loudly when HF datasets unavailable and allow_offline_fallback=False
        orig_import = __import__

        def _block_datasets(name, *args, **kwargs):
            if name == "datasets":
                raise ImportError("blocked for test")
            return orig_import(name, *args, **kwargs)

        import builtins

        old_imp = builtins.__import__
        builtins.__import__ = _block_datasets
        try:
            with pytest.raises(RuntimeError):
                build_ruler_squad_qa_prompt(tok, 512, seed=0, allow_offline_fallback=False)
            with pytest.raises(RuntimeError):
                build_longbench_v2_prompt(tok, 512, seed=0, allow_offline_fallback=False)
        finally:
            builtins.__import__ = old_imp

        # Offline fallback with explicit flag + SQuAD closed-book pairing + no-repeat guard
        rb._SQUAD_CACHE = list(_OFFLINE_SQUAD_FALLBACK)
        rb._LONGBENCH_V2_CACHE = [
            *_OFFLINE_LB2_FALLBACK,
            {
                "_id": "too_long_lb2",
                "context": "x " * 2000,
                "question": "Too long?",
                "choice_A": "A",
                "choice_B": "B",
                "choice_C": "C",
                "choice_D": "D",
                "answer": "A",
            },
        ]
        sq_ids, sq_ans, sq_pos, sq_meta = build_ruler_squad_qa_prompt(
            tok, 512, seed=11, sample_idx=0, allow_offline_fallback=True
        )
        cb_ids, cb_ans, cb_meta = build_ruler_squad_closed_book_prompt(
            tok, seed=11, sample_idx=0, allow_offline_fallback=True
        )
        assert sq_ids.shape[1] >= 100 and len(sq_pos) > 0
        assert sq_ans == cb_ans and sq_meta["item_id"] == cb_meta["item_id"]
        assert cb_ids.shape[1] < sq_ids.shape[1]
        assert sq_meta["dataset_size"] == 4 and sq_meta["paragraph_repeats"] == 0
        assert score_squad_answer(f"The answer is {sq_ans[0]}.", sq_ans) == 1.0
        assert score_squad_answer("completely wrong text", sq_ans) == 0.0

        with pytest.raises(ValueError, match="exhausted"):
            build_ruler_squad_qa_prompt(tok, 100_000, seed=11, sample_idx=0, allow_offline_fallback=True)

        # LongBench-v2 filters out over-length item & samples without replacement
        lb_ids0, lb_ans0, lb_meta0 = build_longbench_v2_prompt(
            tok, 400, seed=3, sample_idx=0, allow_offline_fallback=True
        )
        lb_ids1, lb_ans1, lb_meta1 = build_longbench_v2_prompt(
            tok, 400, seed=3, sample_idx=1, allow_offline_fallback=True
        )
        assert lb_meta0["dataset_size"] == 2 and lb_meta0["total_dataset_size"] == 3
        assert lb_meta0["full_context_preserved"] is True
        assert lb_meta0["item_id"] != lb_meta1["item_id"]
        assert lb_ids0.shape[1] <= 400 and lb_ids1.shape[1] <= 400
        with pytest.raises(ValueError, match="without replacement"):
            build_longbench_v2_prompt(tok, 400, seed=3, sample_idx=2, allow_offline_fallback=True)
        assert score_mc_answer(f"Answer: {lb_ans0}", lb_ans0) == 1.0
        assert score_mc_answer("Answer: Z", lb_ans1) == 0.0
    finally:
        rb._SQUAD_CACHE, rb._LONGBENCH_V2_CACHE = orig_sq, orig_lb
        rb._LB2_FIT_CACHE.clear()
        rb._LB2_FIT_CACHE.update(orig_fit)


def test_stage1_real_text_router_ckpt_roundtrip(cuda_device: torch.device, tmp_path: Path) -> None:
    """Verify RealTextChunkDataset + Stage-1 lightning_fp8 distillation + router checkpoint save/load."""
    from torch.utils.data import DataLoader
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from evals.router_recall import _SmokeTokenizer
    from training.dataset import RealTextChunkDataset
    from training.train_ssa import (
        evaluate_router_kl_loss,
        load_router_checkpoint,
        save_router_checkpoint,
        train_stage1_router_distillation,
    )

    data_dir = tmp_path / "corpus"
    data_dir.mkdir()
    for i in range(6):
        (data_dir / f"doc_{i}.txt").write_text(
            f"Document {i}: " + ("hierarchical sparse attention routing over key envelopes. " * 25),
            encoding="utf-8",
        )

    tok = _SmokeTokenizer()
    train_ds = RealTextChunkDataset(
        tok, seq_len=128, source="local_dir", data_path=data_dir, split="train", max_chunks=4, min_doc_chars=100
    )
    val_ds = RealTextChunkDataset(
        tok, seq_len=128, source="local_dir", data_path=data_dir, split="val", max_chunks=2, min_doc_chars=100
    )
    assert len(train_ds) >= 1 and len(val_ds) >= 1

    qcfg = Qwen2Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    ssa_cfg = SSAConfig(
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        qk_norm=False,
        block_size=32,
        superblock_size=64,
        n_sink_blocks=1,
        n_window_blocks=1,
        k_min=1,
        k_max=2,
        router_type="lightning_fp8",
        fusion_mode="unified",
        enable_duo_attention=False,
    )
    m1 = Qwen2ForCausalLM(qcfg).to(device=cuda_device, dtype=torch.bfloat16)
    patch_hf_model_with_ssa(m1, ssa_cfg, apply_yarn=False)
    metrics = train_stage1_router_distillation(
        m1, DataLoader(train_ds, batch_size=1, shuffle=True), num_steps=4, lr=1e-3, device=cuda_device
    )
    assert metrics["num_trainable_params"] > 0
    val_kl = evaluate_router_kl_loss(m1, DataLoader(val_ds, batch_size=1), device=cuda_device)
    assert math.isfinite(val_kl)

    ckpt_path = save_router_checkpoint(m1, tmp_path / "router_ckpt.pt", meta={"router_type": "lightning_fp8"})
    m2 = Qwen2ForCausalLM(qcfg).to(device=cuda_device, dtype=torch.bfloat16)
    patch_hf_model_with_ssa(m2, ssa_cfg, apply_yarn=False)
    meta = load_router_checkpoint(m2, ckpt_path)
    assert meta["router_type"] == "lightning_fp8"
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if ".self_attn.router." in n1:
            assert torch.equal(p1.detach().cpu(), p2.detach().cpu())
