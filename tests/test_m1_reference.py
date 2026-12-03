"""Milestone 1 verification: pure PyTorch reference SSA, router, gradcheck, and VRAM."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from kernels.reference import SSAReferenceAttention, ssa_sparse_attention_ref
from models.config import SSAConfig
from models.router import HierarchicalBlockRouter
from tests.conftest import track_peak_vram


def _sdpa_gqa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
) -> torch.Tensor:
    """Call PyTorch SDPA in [B, H, N, D] layout and return [B, N, H, D]."""
    q_t = q.permute(0, 2, 1, 3)
    k_t = k.permute(0, 2, 1, 3)
    v_t = v.permute(0, 2, 1, 3)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=is_causal, enable_gqa=True)
    return out.permute(0, 2, 1, 3)


@pytest.mark.parametrize("seq_len", [512, 500])
@pytest.mark.parametrize("gqa_ratio", [1, 3, 4, 7])
def test_dense_equivalence_fp64_and_bf16(
    seq_len: int,
    gqa_ratio: int,
    cuda_device: torch.device,
) -> None:
    """When k_max covers all blocks, unified SSA matches dense SDPA."""
    bsz, h_kv, d = 1, 2, 32
    h_q = h_kv * gqa_ratio
    block_size = 64
    m_kv = math.ceil(seq_len / block_size)

    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=block_size,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=m_kv,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
    )

    # 1) Exact fp64 CPU parity
    ssa_fp64 = SSAReferenceAttention(cfg).to(torch.float64)
    q_64 = torch.randn(bsz, seq_len, h_q, d, dtype=torch.float64)
    k_64 = torch.randn(bsz, seq_len, h_kv, d, dtype=torch.float64)
    v_64 = torch.randn(bsz, seq_len, h_kv, d, dtype=torch.float64)

    out_ssa, _ = ssa_fp64(q_64, k_64, v_64)
    out_dense = _sdpa_gqa_ref(q_64, k_64, v_64, is_causal=True)
    assert torch.allclose(out_ssa, out_dense, atol=1e-12, rtol=1e-12)

    # Incremental single-token decode at final position matches last prefill token
    out_dec, _ = ssa_fp64(q_64[:, -1:], k_64, v_64, q_offset=seq_len - 1)
    assert torch.allclose(out_dec, out_dense[:, -1:], atol=1e-12, rtol=1e-12)

    # 2) bf16 GPU parity
    ssa_bf16 = SSAReferenceAttention(cfg).to(device=cuda_device, dtype=torch.bfloat16)
    q_bf = q_64.to(device=cuda_device, dtype=torch.bfloat16)
    k_bf = k_64.to(device=cuda_device, dtype=torch.bfloat16)
    v_bf = v_64.to(device=cuda_device, dtype=torch.bfloat16)
    out_ssa_bf, _ = ssa_bf16(q_bf, k_bf, v_bf)
    out_dense_bf = _sdpa_gqa_ref(q_bf, k_bf, v_bf, is_causal=True)
    assert torch.allclose(out_ssa_bf, out_dense_bf, atol=1e-2, rtol=1e-2)


def test_autograd_gradcheck_fp64() -> None:
    """Verify exact analytical gradients in fp64 via torch.autograd.gradcheck."""
    bsz, n, h_q, h_kv, d, blk_sz = 1, 32, 4, 2, 16, 8
    m = n // blk_sz

    # 1) ssa_sparse_attention_ref with sparse block_indices + -1 sentinels
    q = torch.randn(bsz, n, h_q, d, dtype=torch.float64, requires_grad=True)
    k = torch.randn(bsz, n, h_kv, d, dtype=torch.float64, requires_grad=True)
    v = torch.randn(bsz, n, h_kv, d, dtype=torch.float64, requires_grad=True)
    block_indices = torch.tensor(
        [
            [0, -1, -1],
            [0, 1, -1],
            [0, 2, -1],
            [0, 2, 3],
        ],
        dtype=torch.int32,
    ).view(1, 1, m, 3).expand(bsz, h_kv, m, 3).contiguous()

    def _sparse_fn(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        out = ssa_sparse_attention_ref(q_in, k_in, v_in, block_indices, blk_sz, causal=True)
        assert isinstance(out, torch.Tensor)
        return out

    assert torch.autograd.gradcheck(_sparse_fn, (q, k, v), eps=1e-6, atol=1e-4, rtol=1e-3)

    # 2) Full SSAReferenceAttention in gated_tripath mode with non-zero compressor/gate weights
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=16,
        n_sink_blocks=1,
        n_window_blocks=1,
        k_min=1,
        k_max=1,
        router_type="hybrid_cmp",
        envelope_lambda=0.5,
        fusion_mode="gated_tripath",
        enable_duo_attention=False,
    )
    mod = SSAReferenceAttention(cfg).to(torch.float64)
    with torch.no_grad():
        for p in mod.parameters():
            p.copy_(torch.randn_like(p) * 0.25)

    q2 = torch.randn(bsz, n, h_q, d, dtype=torch.float64, requires_grad=True)
    k2 = torch.randn(bsz, n, h_kv, d, dtype=torch.float64, requires_grad=True)
    v2 = torch.randn(bsz, n, h_kv, d, dtype=torch.float64, requires_grad=True)
    params = [p for p in mod.parameters() if p.requires_grad]

    def _tripath_fn(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, *_) -> torch.Tensor:
        out, _ = mod(q_in, k_in, v_in)
        return out

    assert torch.autograd.gradcheck(
        _tripath_fn, (q2, k2, v2, *params), eps=1e-6, atol=1e-4, rtol=1e-3
    )


@pytest.mark.parametrize("fusion_mode", ["unified", "gated_tripath"])
def test_zero_future_leakage_causality(fusion_mode: str) -> None:
    """Mutating tokens >= 256 must have zero effect on outputs[:256]."""
    bsz, n, h_q, h_kv, d = 1, 512, 8, 2, 32
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=64,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=2,
        router_type="hybrid_cmp",
        envelope_lambda=0.5,
        fusion_mode=fusion_mode,  # type: ignore[arg-type]
        enable_duo_attention=False,
    )
    mod = SSAReferenceAttention(cfg).to(torch.float64)
    with torch.no_grad():
        for p in mod.parameters():
            p.copy_(torch.randn_like(p) * 0.1)

    q = torch.randn(bsz, n, h_q, d, dtype=torch.float64)
    k = torch.randn(bsz, n, h_kv, d, dtype=torch.float64)
    v = torch.randn(bsz, n, h_kv, d, dtype=torch.float64)

    out1, _ = mod(q, k, v)
    q_mut, k_mut, v_mut = q.clone(), k.clone(), v.clone()
    q_mut[:, 256:] += 5.0
    k_mut[:, 256:] += 5.0
    v_mut[:, 256:] += 5.0
    out2, _ = mod(q_mut, k_mut, v_mut)

    assert (out1[:, :256] - out2[:, :256]).abs().max().item() == 0.0


@pytest.mark.parametrize("superblock_threshold", [4096, 2])
def test_needle_in_haystack_envelope_recall_512(superblock_threshold: int) -> None:
    """Envelope routing recovers a single needle inside a cancelling 64-token block."""
    bsz, n, h_q, h_kv, d, blk_sz = 1, 512, 8, 2, 64, 64
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=128,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=1,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
    )
    router = HierarchicalBlockRouter(
        cfg, superblock_threshold=superblock_threshold, top_k_superblocks=2
    )

    k = torch.randn(bsz, n, h_kv, d, dtype=torch.float32) * 0.1
    v = torch.randn(bsz, n, h_kv, d, dtype=torch.float32)
    q = torch.randn(bsz, n, h_q, d, dtype=torch.float32) * 0.1

    # Plant needle at token 97 (block 1) and force block 1's other tokens to cancel to ~0 mean
    needle_dir = F.normalize(torch.randn(h_kv, d), dim=-1)
    k[:, 64:128] = 0.0
    k[:, 97] = needle_dir * 8.0
    # Opposing vector in same block won't cancel min/max envelope, and makes mean near zero
    k[:, 98] = -needle_dir * 8.0
    v[:, 97] = 10.0

    # Query 511 (in final tile m=7) aligns with needle_dir
    q[:, 511] = needle_dir.repeat_interleave(cfg.gqa_group_size, dim=0) * 8.0

    rout = router(q, k, v)
    final_tile_blocks = rout.block_indices[0, :, -1, :]  # [H_kv, K_tot]
    for h in range(h_kv):
        assert 1 in final_tile_blocks[h].tolist(), (
            f"Head {h} failed to recall needle block 1: {final_tile_blocks[h].tolist()}"
        )


def test_nucleus_selection_duo_attention_and_lightning_indexer() -> None:
    """Verify dynamic tau-nucleus invariants, DuoAttention head budget, and LightningIndexer grads."""
    bsz, n, h_q, h_kv, d, blk_sz = 2, 512, 8, 2, 32, 64

    # 1) Nucleus + DuoAttention
    cfg_nuc = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=1,
        k_min=1,
        k_max=3,
        selection_mode="nucleus",
        nucleus_tau=0.90,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=True,
    )
    router = HierarchicalBlockRouter(cfg_nuc)
    q = torch.randn(bsz, n, h_q, d)
    k = torch.randn(bsz, n, h_kv, d)
    v = torch.randn(bsz, n, h_kv, d)
    duo_mask = torch.tensor([True, False])  # head 0 Retrieval, head 1 Streaming

    rout = router(q, k, v, duo_head_mask=duo_mask)
    idx = rout.block_indices  # [B, H_kv, M_q, K_tot]
    assert idx.dtype == torch.int32

    # Check strictly ascending valid indices + trailing -1 sentinels, and Streaming head has no far blocks
    m_q = idx.shape[2]
    for b in range(bsz):
        for m in range(m_q):
            row0 = idx[b, 0, m].tolist()
            valid0 = [x for x in row0 if x >= 0]
            assert row0 == valid0 + [-1] * (len(row0) - len(valid0))
            assert valid0 == sorted(set(valid0))

            row1 = idx[b, 1, m].tolist()
            valid1 = [x for x in row1 if x >= 0]
            # Streaming head only attends sink (0) + window ([m-1, m])
            allowed_streaming = {0, max(0, m - 1), m}
            assert set(valid1).issubset(allowed_streaming)

    # 2) Lightning Indexer gradient flow
    cfg_li = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=1,
        k_min=1,
        k_max=2,
        router_type="lightning_fp8",
        fusion_mode="unified",
    )
    li_router = HierarchicalBlockRouter(cfg_li)
    rout_li = li_router(q, k, v)
    assert torch.isfinite(rout_li.block_scores).all()
    loss = rout_li.block_scores.sum()
    loss.backward()
    assert li_router.lightning_indexer is not None
    for name, p in li_router.lightning_indexer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"


def test_peak_vram_m1_reference_512(cuda_device: torch.device) -> None:
    """Verify Qwen3-8B head dims at N=512 forward+backward fit cleanly in VRAM."""
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        block_size=64,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=3,
        router_type="hybrid_cmp",
        envelope_lambda=0.5,
        fusion_mode="gated_tripath",
        enable_duo_attention=True,
    )
    mod = SSAReferenceAttention(cfg).to(device=cuda_device, dtype=torch.bfloat16)

    bsz, n = 2, 512
    q = torch.randn(bsz, n, 32, 128, device=cuda_device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(bsz, n, 8, 128, device=cuda_device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(bsz, n, 8, 128, device=cuda_device, dtype=torch.bfloat16, requires_grad=True)

    with track_peak_vram(cuda_device) as vram:
        out, rout = mod(q, k, v)
        assert out.shape == (bsz, n, 32, 128)
        assert rout.block_indices.shape[:3] == (bsz, 8, n // 64)
        loss = out.square().mean()
        loss.backward()

    for t in (q, k, v):
        assert t.grad is not None and torch.isfinite(t.grad).all()
        assert t.grad.abs().sum().item() > 0.0

    # Pure PyTorch materializes [B, H_q, N, N] fp32 scores/probs + bwd grads (64 MiB/tensor)
    # for both o_sel and o_win (~540 MiB); Triton eliminates O(N^2) materialization in M2-M3.
    peak_mib = vram["delta_bytes"] / (1024**2)
    print(f"\n[M1 Reference N=512 Qwen3-8B dims] Peak VRAM delta: {peak_mib:.1f} MiB")
    assert vram["delta_bytes"] < 768 * 1024 * 1024, (
        f"Peak VRAM delta too high: {peak_mib:.1f} MiB"
    )
