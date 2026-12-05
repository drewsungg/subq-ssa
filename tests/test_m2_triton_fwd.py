"""Milestone 2 verification: Triton routing, prefill/decode forward parity, and O(N) VRAM."""

from __future__ import annotations

import math
import time

import pytest
import torch
import torch.nn.functional as F

from kernels.reference import ssa_sparse_attention_ref
from kernels.routing_triton import (
    box_envelope_block_scores_gqa_triton,
    box_envelope_superblock_fine_gqa_triton,
    compute_block_envelopes_triton,
    envelope_block_scores_triton,
)
from kernels.ssa_fwd_triton import ssa_sparse_attention_fwd_triton
from models.config import SSAConfig
from models.router import (
    HierarchicalBlockRouter,
    box_envelope_block_scores,
    compute_block_envelopes,
    envelope_block_scores,
)
from tests.conftest import track_peak_vram


@pytest.mark.parametrize("seq_len", [500, 512, 2048])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("gqa_ratio", [1, 4, 7])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.bfloat16, 1e-2, 1e-2), (torch.float32, 1e-4, 1e-4)])
def test_triton_block_envelopes_and_scores_parity(
    seq_len: int,
    head_dim: int,
    gqa_ratio: int,
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    cuda_device: torch.device,
) -> None:
    """Verify Triton block min/max envelopes and upper-bound scores match PyTorch ref."""
    bsz, h_kv, blk_sz = 2, 2, 64
    h_q = h_kv * gqa_ratio
    q = torch.randn(bsz, seq_len, h_q, head_dim, device=cuda_device, dtype=dtype)
    k = torch.randn(bsz, seq_len, h_kv, head_dim, device=cuda_device, dtype=dtype)

    k_min_ref, k_max_ref = compute_block_envelopes(k, blk_sz)
    k_min_tri, k_max_tri = compute_block_envelopes_triton(k, blk_sz)
    assert torch.equal(k_min_tri, k_min_ref)
    assert torch.equal(k_max_tri, k_max_ref)

    s_ref = envelope_block_scores(q, k_min_ref, k_max_ref)
    s_tri = envelope_block_scores_triton(q, k_min_tri, k_max_tri)
    assert torch.allclose(s_tri, s_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("seq_len", [500, 512, 2048])
@pytest.mark.parametrize("gqa_ratio", [1, 3, 4, 7, 8])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("selection_mode", ["topk", "nucleus"])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.bfloat16, 1e-2, 1e-2), (torch.float32, 1e-4, 1e-4)])
def test_triton_prefill_fwd_parity_sparse_and_sentinels(
    seq_len: int,
    gqa_ratio: int,
    head_dim: int,
    selection_mode: str,
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    cuda_device: torch.device,
) -> None:
    """Verify Triton prefill O and LSE match pure PyTorch reference with -1 sentinels."""
    bsz, h_kv, blk_sz = 1, 2, 64
    h_q = h_kv * gqa_ratio

    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=head_dim,
        block_size=blk_sz,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=4,
        selection_mode=selection_mode,  # type: ignore[arg-type]
        nucleus_tau=0.90,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
    )
    router = HierarchicalBlockRouter(cfg).to(device=cuda_device, dtype=dtype)
    q = torch.randn(bsz, seq_len, h_q, head_dim, device=cuda_device, dtype=dtype)
    k = torch.randn(bsz, seq_len, h_kv, head_dim, device=cuda_device, dtype=dtype)
    v = torch.randn(bsz, seq_len, h_kv, head_dim, device=cuda_device, dtype=dtype)

    with torch.no_grad():
        rout = router(q, k, v)
        o_ref, lse_ref = ssa_sparse_attention_ref(
            q, k, v, rout.block_indices, blk_sz, causal=True, return_lse=True
        )
        o_tri, lse_tri = ssa_sparse_attention_fwd_triton(
            q, k, v, rout.block_indices, blk_sz, causal=True, return_lse=True
        )

    assert torch.allclose(o_tri, o_ref, atol=atol, rtol=rtol)
    assert torch.allclose(lse_tri, lse_ref, atol=atol, rtol=rtol)
    cos = F.cosine_similarity(o_tri.float().flatten(), o_ref.float().flatten(), dim=0)
    assert cos > 0.9999


@pytest.mark.parametrize("seq_len", [512, 2048, 8192])
def test_triton_prefill_dense_limit_matches_sdpa(
    seq_len: int,
    cuda_device: torch.device,
) -> None:
    """When k_max covers all blocks, Triton sparse prefill matches PyTorch SDPA."""
    bsz, h_q, h_kv, d, blk_sz = 1, 8, 2, 128, 64
    m_kv = math.ceil(seq_len / blk_sz)

    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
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
    router = HierarchicalBlockRouter(cfg).to(device=cuda_device, dtype=torch.bfloat16)
    q = torch.randn(bsz, seq_len, h_q, d, device=cuda_device, dtype=torch.bfloat16)
    k = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)

    with torch.no_grad():
        rout = router(q, k, v)
        o_tri = ssa_sparse_attention_fwd_triton(
            q, k, v, rout.block_indices, blk_sz, causal=True
        )
        o_sdpa = F.scaled_dot_product_attention(
            q.permute(0, 2, 1, 3),
            k.permute(0, 2, 1, 3),
            v.permute(0, 2, 1, 3),
            is_causal=True,
            enable_gqa=True,
        ).permute(0, 2, 1, 3)

    assert torch.allclose(o_tri, o_sdpa, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("n_kv", [500, 512, 4096])
@pytest.mark.parametrize("gqa_ratio", [1, 3, 4, 7, 8])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("num_splits", [1, 4])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.bfloat16, 1e-2, 1e-2), (torch.float32, 1e-4, 1e-4)])
def test_triton_decode_gqa_packed_parity(
    n_kv: int,
    gqa_ratio: int,
    head_dim: int,
    num_splits: int,
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    cuda_device: torch.device,
) -> None:
    """Verify GQA-packed Split-KV decode kernel matches reference O and LSE."""
    bsz, h_kv, blk_sz = 2, 2, 64
    h_q = h_kv * gqa_ratio
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=head_dim,
        block_size=blk_sz,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=6,
        selection_mode="nucleus",
        nucleus_tau=0.90,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
    )
    router = HierarchicalBlockRouter(cfg).to(device=cuda_device, dtype=dtype)
    q = torch.randn(bsz, 1, h_q, head_dim, device=cuda_device, dtype=dtype)
    k = torch.randn(bsz, n_kv, h_kv, head_dim, device=cuda_device, dtype=dtype)
    v = torch.randn(bsz, n_kv, h_kv, head_dim, device=cuda_device, dtype=dtype)

    with torch.no_grad():
        rout = router(q, k, v, q_offset=n_kv - 1)
        o_ref, lse_ref = ssa_sparse_attention_ref(
            q, k, v, rout.block_indices, blk_sz, causal=True, q_offset=n_kv - 1, return_lse=True
        )
        o_tri, lse_tri = ssa_sparse_attention_fwd_triton(
            q,
            k,
            v,
            rout.block_indices,
            blk_sz,
            causal=True,
            q_offset=n_kv - 1,
            return_lse=True,
            decode_num_splits=num_splits,
        )

    assert torch.allclose(o_tri, o_ref, atol=atol, rtol=rtol)
    assert torch.allclose(lse_tri, lse_ref, atol=atol, rtol=rtol)


def test_triton_prefill_linear_vram_scaling_and_speed(cuda_device: torch.device) -> None:
    """Verify O(N) VRAM scaling and speedup vs dense SDPA on Qwen3-8B dims up to N=32768."""
    bsz, h_q, h_kv, d, blk_sz = 1, 32, 8, 128, 64
    k_tot = 25  # e.g. 1 sink + 8 window + 16 far blocks = 1600 active tokens

    def _bench_ms(fn) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize(cuda_device)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize(cuda_device)
            times.append((time.perf_counter() - t0) * 1e3)
        times.sort()
        return times[len(times) // 2]

    print()
    for seq_len in (2048, 8192, 32768):
        m_q = seq_len // blk_sz
        q = torch.randn(bsz, seq_len, h_q, d, device=cuda_device, dtype=torch.bfloat16)
        k = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
        v = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)

        # Construct valid causal ascending block indices [B, H_kv, M_q, K_tot]
        block_indices = torch.full((bsz, h_kv, m_q, k_tot), -1, device=cuda_device, dtype=torch.int32)
        for m in range(m_q):
            cnt = min(m + 1, k_tot)
            block_indices[:, :, m, :cnt] = torch.arange(cnt, device=cuda_device, dtype=torch.int32)

        with track_peak_vram(cuda_device) as vram:
            out_tri = ssa_sparse_attention_fwd_triton(
                q, k, v, block_indices, blk_sz, causal=True
            )
        assert out_tri.shape == q.shape
        peak_mib = vram["delta_bytes"] / (1024**2)

        tri_ms = _bench_ms(
            lambda: ssa_sparse_attention_fwd_triton(q, k, v, block_indices, blk_sz, causal=True)
        )
        if seq_len >= 8192:
            q_s = q.permute(0, 2, 1, 3)
            k_s = k.permute(0, 2, 1, 3)
            v_s = v.permute(0, 2, 1, 3)
            sdpa_ms = _bench_ms(
                lambda: F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True, enable_gqa=True)
            )
            print(
                f"[M2 N={seq_len} Qwen3-8B dims] Peak VRAM delta: {peak_mib:.1f} MiB | "
                f"Triton SSA: {tri_ms:.2f} ms vs Dense SDPA: {sdpa_ms:.2f} ms "
                f"({sdpa_ms / tri_ms:.2f}x)"
            )
        else:
            print(f"[M2 N={seq_len} Qwen3-8B dims] Peak VRAM delta: {peak_mib:.1f} MiB | Triton SSA: {tri_ms:.2f} ms")

        if seq_len == 32768:
            assert vram["delta_bytes"] < 512 * 1024 * 1024, (
                f"Peak VRAM delta at N=32768 exceeded 512 MiB: {peak_mib:.1f} MiB"
            )


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("gqa_ratio", [1, 4, 7, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triton_box_envelope_gqa_and_2level_sparse_routing_parity(
    head_dim: int,
    gqa_ratio: int,
    dtype: torch.dtype,
    cuda_device: torch.device,
) -> None:
    """Verify fused GQA box-envelope & 2-level superblock-sparse Triton routing match PyTorch ref."""
    bsz, h_kv, m_q, m_kv = 2, 2, 18, 28
    h_q = h_kv * gqa_ratio
    q_min = torch.randn(bsz, m_q, h_q, head_dim, device=cuda_device, dtype=dtype)
    q_max = q_min + torch.rand_like(q_min).abs() * 0.5
    k_min = torch.randn(bsz, m_kv, h_kv, head_dim, device=cuda_device, dtype=dtype)
    k_max = k_min + torch.rand_like(k_min).abs() * 0.5

    # 1. Full GQA box-envelope scores parity
    ref_full = (
        box_envelope_block_scores(q_min, q_max, k_min, k_max)
        .view(bsz, h_kv, gqa_ratio, m_q, m_kv)
        .amax(dim=2)
        .float()
    )
    tri_full = box_envelope_block_scores_gqa_triton(q_min, q_max, k_min, k_max)
    atol = 5e-2 if dtype == torch.bfloat16 else 1e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-3
    assert torch.allclose(tri_full, ref_full, atol=atol, rtol=rtol)

    # 2. Superblock-sparse fine-block scoring parity
    blocks_per_sb = 4
    k0 = 3
    m_0 = math.ceil(m_kv / blocks_per_sb)
    top_sb = torch.randint(0, m_0, (bsz, h_kv, m_q, k0), device=cuda_device, dtype=torch.int32)
    top_sb[:, :, 0, -1] = -1  # exercise -1 sentinel

    tri_sb = box_envelope_superblock_fine_gqa_triton(
        q_min, q_max, k_min, k_max, top_sb, blocks_per_sb
    )
    for b in range(bsz):
        for h in range(h_kv):
            for m in range(m_q):
                for s in range(k0):
                    sb_id = int(top_sb[b, h, m, s].item())
                    sl = slice(s * blocks_per_sb, (s + 1) * blocks_per_sb)
                    if sb_id < 0:
                        assert torch.all(tri_sb[b, h, m, sl] == float("-inf"))
                    else:
                        for loc in range(blocks_per_sb):
                            fk = sb_id * blocks_per_sb + loc
                            got = float(tri_sb[b, h, m, s * blocks_per_sb + loc].item())
                            if fk >= m_kv:
                                assert got == float("-inf")
                            else:
                                exp = float(ref_full[b, h, m, fk].item())
                                assert abs(got - exp) <= atol + rtol * abs(exp)

    # 3. End-to-end HierarchicalBlockRouter fast inference path vs standard path + needle recall
    if head_dim == 128 and gqa_ratio == 4 and dtype == torch.bfloat16:
        n_tok, blk_sz = 1024, 64  # 16 blocks, 4 superblocks
        cfg = SSAConfig(
            num_hidden_layers=1,
            num_attention_heads=h_q,
            num_key_value_heads=h_kv,
            head_dim=head_dim,
            block_size=blk_sz,
            superblock_size=256,
            n_sink_blocks=1,
            n_window_blocks=2,
            k_min=1,
            k_max=2,
            router_type="envelope",
            envelope_lambda=1.0,
            fusion_mode="unified",
            enable_duo_attention=False,
        )
        router = HierarchicalBlockRouter(cfg, superblock_threshold=4, top_k_superblocks=2).to(
            device=cuda_device, dtype=dtype
        )
        q = torch.randn(1, n_tok, h_q, head_dim, device=cuda_device, dtype=dtype) * 0.1
        k = torch.randn(1, n_tok, h_kv, head_dim, device=cuda_device, dtype=dtype) * 0.1
        needle = F.normalize(torch.randn(h_kv, head_dim, device=cuda_device, dtype=dtype), dim=-1)
        k[:, 150] = needle * 8.0  # block 2
        q[:, -1] = needle.repeat_interleave(gqa_ratio, dim=0) * 8.0

        with torch.no_grad():
            r_std = router(q, k, return_scores=True)
            r_fast = router(q, k, return_scores=False)
        assert r_std.block_scores is not None
        assert r_fast.block_scores is None
        assert torch.equal(r_fast.block_indices, r_std.block_indices)
        for h in range(h_kv):
            assert 2 in r_fast.block_indices[0, h, -1].tolist()


def test_hopper_sm90_autotune_pruning_and_decode_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Hopper (sm_90, 228 KiB SMEM, 132 SMs) autotune pruning & Split-KV scaling."""
    from types import SimpleNamespace

    from kernels.routing_triton import (
        _BOX_GQA_AUTOTUNE_CONFIGS,
        _BOX_SB_AUTOTUNE_CONFIGS,
        _prune_box_gqa_configs,
        _prune_box_sb_configs,
    )
    from kernels.ssa_fwd_triton import (
        _PREFILL_AUTOTUNE_CONFIGS,
        _prune_prefill_configs,
        select_decode_num_splits,
    )

    monkeypatch.delenv("SUBQ_SSA_AUTOTUNE", raising=False)
    h100_props = SimpleNamespace(
        major=9,
        minor=0,
        multi_processor_count=132,
        shared_memory_per_block=49_152,
        shared_memory_per_block_optin=232_448,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: h100_props)

    dummy_bf16 = torch.empty((1,), dtype=torch.bfloat16)

    # 1. Prefill pruning enforces BLOCK_M <= Q_BLOCK_SIZE and returns multi-config Hopper list
    pruned_64 = _prune_prefill_configs(
        _PREFILL_AUTOTUNE_CONFIGS,
        {"Q_ptr": dummy_bf16},
        Q_BLOCK_SIZE=64,
        BLOCK_N=64,
        BLOCK_D=128,
        IS_FP8=False,
    )
    assert len(pruned_64) >= 4
    assert all(cfg.kwargs["BLOCK_M"] <= 64 and 64 % cfg.kwargs["BLOCK_M"] == 0 for cfg in pruned_64)
    assert any(cfg.num_stages >= 3 for cfg in pruned_64)

    pruned_128 = _prune_prefill_configs(
        _PREFILL_AUTOTUNE_CONFIGS,
        {"Q_ptr": dummy_bf16},
        Q_BLOCK_SIZE=128,
        BLOCK_N=64,
        BLOCK_D=128,
        IS_FP8=False,
    )
    assert any(cfg.kwargs["BLOCK_M"] == 128 for cfg in pruned_128)

    # 2. Box-envelope GQA routing unlocks larger Hopper (64, 128) & (64, 64) tiles on 228 KiB SMEM
    pruned_box = _prune_box_gqa_configs(
        _BOX_GQA_AUTOTUNE_CONFIGS,
        {"Q_min_ptr": dummy_bf16},
        BLOCK_D=128,
    )
    assert len(pruned_box) >= 4
    assert any(cfg.kwargs["BLOCK_M"] == 64 and cfg.kwargs["BLOCK_K"] == 128 for cfg in pruned_box)

    pruned_sb = _prune_box_sb_configs(
        _BOX_SB_AUTOTUNE_CONFIGS,
        {"Q_min_ptr": dummy_bf16},
        BLOCK_G=16,
        BLOCK_D=128,
        BLOCKS_PER_SB=64,
    )
    assert len(pruned_sb) >= 4
    assert any(cfg.kwargs["BLOCK_K"] == 64 and cfg.num_stages == 2 for cfg in pruned_sb)

    # 3. Split-KV decode scales up to saturate H100's 132 SMs (Qwen2.5-7B h_kv=4 -> 18 splits; 14B h_kv=8 -> 16 splits)
    assert select_decode_num_splits(torch.device("cpu"), bsz=1, h_kv=4, k_tot=74) == 18
    assert select_decode_num_splits(torch.device("cpu"), bsz=1, h_kv=8, k_tot=74) == 16
    assert select_decode_num_splits(torch.device("cpu"), bsz=1, h_kv=4, k_tot=8) == 1
