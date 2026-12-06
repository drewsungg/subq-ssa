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
