"""Milestone 4 verification: FP8 KIVI quant, paged attention, 3-tier KV cache, and 4M VRAM stress."""

from __future__ import annotations

import gc
import math

import pytest
import torch
import torch.nn.functional as F

from kernels.fp8_quant import (
    dequantize_k_block_ref,
    dequantize_v_block_ref,
    quantize_k_block_ref,
    quantize_kv_blocks_triton,
    quantize_v_block_ref,
    ssa_paged_attention_fwd_triton,
    ssa_paged_attention_ref,
)
from kernels.reference import ssa_sparse_attention_ref
from models.config import SSAConfig
from models.kv_cache import SSAKVCache
from models.router import HierarchicalBlockRouter
from tests.conftest import track_peak_vram


@pytest.mark.parametrize("head_dim", [64, 128])
def test_kivi_fp8_quant_dequant_triton_vs_ref(
    head_dim: int,
    cuda_device: torch.device,
) -> None:
    """Verify Triton KIVI FP8 quantization matches PyTorch ref and beats naive FP8 on outliers."""
    num_blks, blk_sz = 16, 64
    k = torch.randn(num_blks, blk_sz, head_dim, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(num_blks, blk_sz, head_dim, device=cuda_device, dtype=torch.bfloat16)

    # Inject 100,000x channel outliers on K and 100,000x token outliers on V
    # (saturates naive per-tensor FP8 dynamic range while KIVI preserves N(0,1) precision)
    k[:, :, 0] *= 100000.0
    v[:, 7, :] *= 100000.0

    k_fp8_ref, k_sc_ref = quantize_k_block_ref(k)
    v_fp8_ref, v_sc_ref = quantize_v_block_ref(v)
    k_fp8_tri, k_sc_tri, v_fp8_tri, v_sc_tri = quantize_kv_blocks_triton(k, v)

    assert torch.equal(k_sc_tri, k_sc_ref)
    assert torch.equal(v_sc_tri, v_sc_ref)

    k_dq_ref = dequantize_k_block_ref(k_fp8_ref, k_sc_ref)
    k_dq_tri = dequantize_k_block_ref(k_fp8_tri, k_sc_tri)
    v_dq_ref = dequantize_v_block_ref(v_fp8_ref, v_sc_ref)
    v_dq_tri = dequantize_v_block_ref(v_fp8_tri, v_sc_tri)

    # Allow up to 1 FP8 E4M3 ULP boundary flip from IEEE vs fast-math division
    assert torch.allclose(k_dq_tri, k_dq_ref, atol=1.0, rtol=0.07)
    assert torch.allclose(v_dq_tri, v_dq_ref, atol=1.0, rtol=0.07)
    assert F.cosine_similarity(k_dq_tri.float().flatten(), k_dq_ref.float().flatten(), dim=0) > 0.99999
    assert F.cosine_similarity(v_dq_tri.float().flatten(), v_dq_ref.float().flatten(), dim=0) > 0.99999

    # KIVI RMSE on non-outlier entries vs naive per-tensor FP8
    def _naive_fp8_dq(x: torch.Tensor) -> torch.Tensor:
        sc = (x.abs().amax() / 448.0).clamp_min(1e-8)
        q = (x.float() / sc.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return (q.float() * sc.float()).to(x.dtype)

    k_rmse_kivi = (k_dq_tri[:, :, 1:] - k[:, :, 1:]).float().pow(2).mean().sqrt().item()
    k_rmse_naive = (_naive_fp8_dq(k)[:, :, 1:] - k[:, :, 1:]).float().pow(2).mean().sqrt().item()
    assert k_rmse_naive > 10.0 * k_rmse_kivi

    v_rmse_kivi = (v_dq_tri[:, 8:, :] - v[:, 8:, :]).float().pow(2).mean().sqrt().item()
    v_rmse_naive = (_naive_fp8_dq(v)[:, 8:, :] - v[:, 8:, :]).float().pow(2).mean().sqrt().item()
    assert v_rmse_naive > 10.0 * v_rmse_kivi


@pytest.mark.parametrize("seq_len", [500, 512])
@pytest.mark.parametrize("gqa_ratio", [1, 4, 7])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
def test_paged_attention_bf16_and_fp8_parity(
    seq_len: int,
    gqa_ratio: int,
    head_dim: int,
    kv_dtype: str,
    cuda_device: torch.device,
) -> None:
    """Verify Triton paged prefill and decode match reference in both bf16 and fp8."""
    bsz, h_kv, blk_sz = 1, 2, 64
    h_q = h_kv * gqa_ratio
    m_kv = math.ceil(seq_len / blk_sz)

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
        k_max=3,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype=kv_dtype,  # type: ignore[arg-type]
        kv_backend="unified_zero_copy",
        enable_duo_attention=False,
    )
    router = HierarchicalBlockRouter(cfg).to(device=cuda_device, dtype=torch.bfloat16)
    cache = SSAKVCache(cfg, batch_size=bsz, device=cuda_device, max_seq_len=seq_len)

    q = torch.randn(bsz, seq_len, h_q, head_dim, device=cuda_device, dtype=torch.bfloat16)
    k = torch.randn(bsz, seq_len, h_kv, head_dim, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(bsz, seq_len, h_kv, head_dim, device=cuda_device, dtype=torch.bfloat16)

    with torch.no_grad():
        cache.append(0, k, v)
        rout_pref = router(q, k, v)
        slots_pref = cache.resolve_slots(0, rout_pref.block_indices)

        o_ref = ssa_sparse_attention_ref(q, k, v, rout_pref.block_indices, blk_sz, causal=True)
        o_paged_ref = ssa_paged_attention_ref(
            q,
            cache.k_pool,
            cache.v_pool,
            slots_pref,
            rout_pref.block_indices,
            seq_len=seq_len,
            block_size=blk_sz,
            k_scales=cache.k_scales,
            v_scales=cache.v_scales,
            causal=True,
        )
        o_paged_tri = ssa_paged_attention_fwd_triton(
            q,
            cache.k_pool,
            cache.v_pool,
            slots_pref,
            rout_pref.block_indices,
            seq_len=seq_len,
            block_size=blk_sz,
            k_scales=cache.k_scales,
            v_scales=cache.v_scales,
            causal=True,
        )

    atol_ref = 1e-2 if kv_dtype == "bf16" else 1.2e-1
    rtol_ref = 1e-2 if kv_dtype == "bf16" else 8e-2
    assert torch.allclose(o_paged_tri, o_paged_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(o_paged_tri, o_ref, atol=atol_ref, rtol=rtol_ref)
    cos = F.cosine_similarity(o_paged_tri.float().flatten(), o_ref.float().flatten(), dim=0)
    assert cos > (0.9999 if kv_dtype == "bf16" else 0.999)

    # Single-token decode at final position
    with torch.no_grad():
        rout_dec = router(q[:, -1:], k, v, q_offset=seq_len - 1)
        o_dec_ref = ssa_sparse_attention_ref(
            q[:, -1:], k, v, rout_dec.block_indices, blk_sz, causal=True, q_offset=seq_len - 1
        )
        o_dec_tri = cache.attend(0, q[:, -1:], rout_dec.block_indices, q_offset=seq_len - 1)
    assert torch.allclose(o_dec_tri, o_dec_ref, atol=atol_ref, rtol=rtol_ref)


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
@pytest.mark.parametrize("kv_backend", ["unified_zero_copy", "offload_lossless"])
def test_chunked_prefill_plus_incremental_decode_equivalence(
    kv_dtype: str,
    kv_backend: str,
    cuda_device: torch.device,
) -> None:
    """Verify chunked prefill + token-by-token decode matches full prefill & triggers CPU reload."""
    bsz, seq_len, h_q, h_kv, d, blk_sz = 1, 512, 8, 2, 64, 64
    cfg = SSAConfig(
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
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype=kv_dtype,  # type: ignore[arg-type]
        kv_backend=kv_backend,  # type: ignore[arg-type]
        gpu_hot_blocks_per_head=4,
        enable_duo_attention=False,
    )
    hot_cap = 8 if kv_backend == "unified_zero_copy" else 4
    cache_full = SSAKVCache(
        cfg, batch_size=bsz, device=cuda_device, max_seq_len=seq_len, gpu_hot_blocks_per_head=8
    )
    cache_inc = SSAKVCache(
        cfg, batch_size=bsz, device=cuda_device, max_seq_len=seq_len, gpu_hot_blocks_per_head=hot_cap
    )

    q = torch.randn(bsz, seq_len, h_q, d, device=cuda_device, dtype=torch.bfloat16)
    k = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)

    # Include an offloaded middle block (block 2) in the final decode query so reload triggers
    dec_blocks = torch.tensor([0, 2, 6, 7], device=cuda_device, dtype=torch.int32).view(
        1, 1, 1, 4
    ).expand(bsz, h_kv, 1, 4).contiguous()

    with torch.no_grad():
        cache_full.append(0, k, v)
        o_full = cache_full.attend(0, q[:, -1:], dec_blocks, q_offset=seq_len - 1)

        cache_inc.append(0, k[:, :200], v[:, :200])
        cache_inc.append(0, k[:, 200:450], v[:, 200:450])
        for t in range(450, seq_len):
            cache_inc.append(0, k[:, t : t + 1], v[:, t : t + 1])
        o_inc = cache_inc.attend(0, q[:, -1:], dec_blocks, q_offset=seq_len - 1)

    if kv_dtype == "bf16":
        assert torch.allclose(o_inc, o_full, atol=1e-2, rtol=1e-2)
    else:
        cos = F.cosine_similarity(o_inc.float().flatten(), o_full.float().flatten(), dim=0)
        assert cos > 0.999

    if kv_backend == "offload_lossless":
        assert cache_inc.stats["offloads"] > 0
        assert cache_inc.stats["reloads"] > 0


def test_evict_sublinear_policy_and_utility_ordering(cuda_device: torch.device) -> None:
    """Verify evict_sublinear preserves sink/window, evicts lowest-utility block, and keeps landmarks."""
    bsz, n, h_q, h_kv, d, blk_sz = 1, 640, 8, 2, 64, 64  # 10 blocks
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
        k_max=2,
        fusion_mode="gated_tripath",
        kv_dtype="fp8",
        kv_backend="evict_sublinear",
        gpu_hot_blocks_per_head=5,
        enable_duo_attention=False,
    )
    cache = SSAKVCache(
        cfg, batch_size=bsz, device=cuda_device, max_seq_len=n, gpu_hot_blocks_per_head=5
    )

    k = torch.randn(bsz, n, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(bsz, n, h_kv, d, device=cuda_device, dtype=torch.bfloat16)

    # Append first 5 blocks (0..4) -> fills cap=5 without eviction
    cache.append(0, k[:, :320], v[:, :320])
    # Boost utility of block 2 strongly so block 1 is lowest utility among non-pinned
    high_util_idx = torch.tensor([2], device=cuda_device, dtype=torch.int32).view(1, 1, 1, 1).expand(
        bsz, h_kv, 1, 1
    )
    cache.update_utility(0, high_util_idx)

    # Append block 5 -> forces 1 eviction: must evict block 1 (not sink 0, not high-util 2, not window)
    cache.append(0, k[:, 320:384], v[:, 320:384])

    assert int(cache.gpu_block_table[0, 0, 0].item()) >= 0  # Sink 0 pinned
    assert int(cache.gpu_block_table[0, 0, 1].item()) == -2  # Low-utility block 1 evicted
    assert int(cache.gpu_block_table[0, 0, 2].item()) >= 0  # High-utility block 2 retained
    assert int(cache.gpu_block_table[0, 0, 5].item()) >= 0  # Newest block resident
    assert len(cache._resident_blocks[(0, 0)]) <= 5
    assert cache.stats["evictions"] > 0

    # Retained landmarks & envelopes remain valid for evicted block 1
    k_min, k_max = cache.get_envelopes(0)
    assert k_min.shape == (bsz, 6, h_kv, d)
    assert torch.isfinite(k_min[:, 1]).all() and torch.isfinite(k_max[:, 1]).all()
    assert cache.k_cmp is not None and torch.isfinite(cache.k_cmp[0, 0, 1].float()).all()


def test_sublinear_vram_stress_1m_and_4m_tokens(cuda_device: torch.device) -> None:
    """Stress-test real CUDA VRAM allocation up to 4M tokens under sublinear eviction + DuoAttention."""
    print()
    for profile_name, layers, h_q, h_kv, duo_ret, cap_4m_gib in [
        ("Qwen2.5-7B (L=28, H_kv=4)", 28, 28, 4, 4, 3.2),
        ("Qwen3-8B + 50% DuoAttn (L=36, H_kv=8->4 ret)", 36, 32, 8, 4, 4.2),
    ]:
        duo_mask = torch.zeros((layers, h_kv), dtype=torch.bool)
        duo_mask[:, :duo_ret] = True

        for seq_len in (65_536, 262_144, 1_048_576, 4_194_304):
            gc.collect()
            torch.cuda.empty_cache()

            cfg = SSAConfig(
                num_hidden_layers=layers,
                num_attention_heads=h_q,
                num_key_value_heads=h_kv,
                head_dim=128,
                block_size=64,
                superblock_size=4096,
                n_sink_blocks=1,
                n_window_blocks=8,
                k_min=16,
                k_max=128,
                fusion_mode="unified",
                kv_dtype="fp8",
                kv_backend="evict_sublinear",
                gpu_hot_blocks_per_head=512,
                max_context_length=seq_len,
            )
            with track_peak_vram(cuda_device) as vram:
                cache = SSAKVCache(
                    cfg,
                    batch_size=1,
                    device=cuda_device,
                    max_seq_len=seq_len,
                    allocate_landmarks=False,
                    duo_head_mask=duo_mask if duo_ret < h_kv else None,
                )
                stats = cache.memory_stats()

            dense_bf16_gib = (2 * layers * seq_len * h_kv * 128 * 2) / (1024**3)
            actual_gib = stats["gpu_total_bytes"] / (1024**3)
            peak_gib = vram["delta_bytes"] / (1024**3)
            compression = dense_bf16_gib / actual_gib
            print(
                f"[{profile_name} | N={seq_len:,}] "
                f"Dense BF16: {dense_bf16_gib:.1f} GiB -> SSA GPU: {actual_gib:.2f} GiB "
                f"(peak delta {peak_gib:.2f} GiB, {compression:.1f}x compression)"
            )
            assert abs(actual_gib - peak_gib) < 0.15

            del cache
            gc.collect()
            torch.cuda.empty_cache()

            if seq_len == 4_194_304:
                assert actual_gib < cap_4m_gib, (
                    f"{profile_name} @ 4M exceeded {cap_4m_gib} GiB: {actual_gib:.2f} GiB"
                )


def test_fp8_with_bf16_sink_and_recent_window_parity(cuda_device: torch.device) -> None:
    """Verify hybrid BF16 sink+recent window gives lossless short-context & accurate long-context parity."""
    bsz, h_q, h_kv, d, blk_sz = 1, 8, 2, 128, 64

    # 1. Short context (seq_len=512, 8 blocks <= sink(1) + recent(8)): Fast Path 1 matches exact BF16
    seq_short = 512
    cfg_short = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=4,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype="fp8",
        kv_backend="unified_zero_copy",
        bf16_recent_blocks=8,
        enable_duo_attention=False,
    )
    router_s = HierarchicalBlockRouter(cfg_short).to(device=cuda_device, dtype=torch.bfloat16)
    cache_s = SSAKVCache(cfg_short, batch_size=bsz, device=cuda_device, max_seq_len=seq_short)

    q_s = torch.randn(bsz, seq_short, h_q, d, device=cuda_device, dtype=torch.bfloat16)
    k_s = torch.randn(bsz, seq_short, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    v_s = torch.randn(bsz, seq_short, h_kv, d, device=cuda_device, dtype=torch.bfloat16)

    with torch.no_grad():
        cache_s.append(0, k_s, v_s)
        rout_s = router_s(q_s, k_s, v_s)
        o_ref_s = ssa_sparse_attention_ref(q_s, k_s, v_s, rout_s.block_indices, blk_sz, causal=True)
        o_hyb_s = cache_s.attend(0, q_s, rout_s.block_indices)
        assert torch.allclose(o_hyb_s, o_ref_s, atol=1e-2, rtol=1e-2)
        assert F.cosine_similarity(o_hyb_s.float().flatten(), o_ref_s.float().flatten(), dim=0) > 0.9999

        rout_dec_s = router_s(q_s[:, -1:], k_s, v_s, q_offset=seq_short - 1)
        o_dec_ref_s = ssa_sparse_attention_ref(
            q_s[:, -1:], k_s, v_s, rout_dec_s.block_indices, blk_sz, causal=True, q_offset=seq_short - 1
        )
        o_dec_hyb_s = cache_s.attend(0, q_s[:, -1:], rout_dec_s.block_indices, q_offset=seq_short - 1)
        assert torch.allclose(o_dec_hyb_s, o_dec_ref_s, atol=1e-2, rtol=1e-2)

    # 2. Long context (seq_len=1000, 16 blocks > sink(1) + recent(4)): Fast Path 2 chunked prefill + decode
    seq_long = 1000
    cfg_long = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=4,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype="fp8",
        kv_backend="unified_zero_copy",
        bf16_recent_blocks=4,
        enable_duo_attention=False,
    )
    router_l = HierarchicalBlockRouter(cfg_long).to(device=cuda_device, dtype=torch.bfloat16)
    cache_l = SSAKVCache(cfg_long, batch_size=bsz, device=cuda_device, max_seq_len=seq_long)
    cache_fp8 = SSAKVCache(
        SSAConfig(
            num_hidden_layers=1,
            num_attention_heads=h_q,
            num_key_value_heads=h_kv,
            head_dim=d,
            block_size=blk_sz,
            superblock_size=256,
            n_sink_blocks=1,
            n_window_blocks=2,
            k_min=1,
            k_max=4,
            router_type="envelope",
            envelope_lambda=1.0,
            fusion_mode="unified",
            kv_dtype="fp8",
            kv_backend="unified_zero_copy",
            bf16_recent_blocks=0,
            enable_duo_attention=False,
        ),
        batch_size=bsz,
        device=cuda_device,
        max_seq_len=seq_long,
    )

    q_l = torch.randn(bsz, seq_long, h_q, d, device=cuda_device, dtype=torch.bfloat16)
    k_l = torch.randn(bsz, seq_long, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    v_l = torch.randn(bsz, seq_long, h_kv, d, device=cuda_device, dtype=torch.bfloat16)

    with torch.no_grad():
        for start in range(0, seq_long - 5, 320):
            end = min(seq_long - 5, start + 320)
            cache_l.append(0, k_l[:, start:end], v_l[:, start:end])
            cache_fp8.append(0, k_l[:, start:end], v_l[:, start:end])
        for t in range(seq_long - 5, seq_long):
            cache_l.append(0, k_l[:, t : t + 1], v_l[:, t : t + 1])
            cache_fp8.append(0, k_l[:, t : t + 1], v_l[:, t : t + 1])

        rout_l = router_l(q_l[:, -1:], k_l, v_l, q_offset=seq_long - 1)
        o_ref_l = ssa_sparse_attention_ref(
            q_l[:, -1:], k_l, v_l, rout_l.block_indices, blk_sz, causal=True, q_offset=seq_long - 1
        )
        o_hyb_l = cache_l.attend(0, q_l[:, -1:], rout_l.block_indices, q_offset=seq_long - 1)
        o_fp8_l = cache_fp8.attend(0, q_l[:, -1:], rout_l.block_indices, q_offset=seq_long - 1)

        assert torch.isfinite(o_hyb_l).all()
        cos_hyb = F.cosine_similarity(o_hyb_l.float().flatten(), o_ref_l.float().flatten(), dim=0)
        assert cos_hyb > 0.999
        err_hyb = (o_hyb_l.float() - o_ref_l.float()).abs().mean().item()
        err_fp8 = (o_fp8_l.float() - o_ref_l.float()).abs().mean().item()
        assert err_hyb <= err_fp8 + 1e-3
