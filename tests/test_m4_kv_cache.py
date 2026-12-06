"""Milestone 4 verification: FP8 KIVI quant, paged attention, 3-tier KV cache, and 4M VRAM stress."""

from __future__ import annotations

import gc
import math

import pytest
import torch
import torch.nn.functional as F

from kernels.fp8_quant import (
    dequantize_k_block_int8_ref,
    dequantize_k_block_ref,
    dequantize_v_block_int8_ref,
    dequantize_v_block_ref,
    quantize_k_block_int8_ref,
    quantize_k_block_ref,
    quantize_kv_blocks_int8_triton,
    quantize_kv_blocks_triton,
    quantize_v_block_int8_ref,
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
@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8", "int8"])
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
            k_zeros=cache.k_zeros,
            v_zeros=cache.v_zeros,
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
            k_zeros=cache.k_zeros,
            v_zeros=cache.v_zeros,
            causal=True,
        )

    atol_ref = 1e-2 if kv_dtype == "bf16" else (2.5e-2 if kv_dtype == "int8" else 1.2e-1)
    rtol_ref = 1e-2 if kv_dtype == "bf16" else (2e-2 if kv_dtype == "int8" else 8e-2)
    assert torch.allclose(o_paged_tri, o_paged_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(o_paged_tri, o_ref, atol=atol_ref, rtol=rtol_ref)
    cos = F.cosine_similarity(o_paged_tri.float().flatten(), o_ref.float().flatten(), dim=0)
    assert cos > (0.9999 if kv_dtype in ("bf16", "int8") else 0.999)

    # Single-token decode at final position
    with torch.no_grad():
        rout_dec = router(q[:, -1:], k, v, q_offset=seq_len - 1)
        o_dec_ref = ssa_sparse_attention_ref(
            q[:, -1:], k, v, rout_dec.block_indices, blk_sz, causal=True, q_offset=seq_len - 1
        )
        o_dec_tri = cache.attend(0, q[:, -1:], rout_dec.block_indices, q_offset=seq_len - 1)
    assert torch.allclose(o_dec_tri, o_dec_ref, atol=atol_ref, rtol=rtol_ref)


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8", "int8"])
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


@pytest.mark.parametrize("head_dim", [64, 128])
def test_kivi_int8_quant_dequant_triton_vs_ref(
    head_dim: int,
    cuda_device: torch.device,
) -> None:
    """Verify Triton asymmetric INT8 quantization matches ref and beats FP8 >10x on DC outliers."""
    num_blks, blk_sz = 16, 64
    k = torch.randn(num_blks, blk_sz, head_dim, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(num_blks, blk_sz, head_dim, device=cuda_device, dtype=torch.bfloat16)
    k[:, :, 0] += 422.0
    k[:, :, 1] -= 172.0
    v[:, :, 0] += 25.0

    k_i8_ref, k_sc_ref, k_zr_ref = quantize_k_block_int8_ref(k)
    v_i8_ref, v_sc_ref, v_zr_ref = quantize_v_block_int8_ref(v)
    k_i8_tri, k_sc_tri, k_zr_tri, v_i8_tri, v_sc_tri, v_zr_tri = quantize_kv_blocks_int8_triton(k, v)

    assert torch.allclose(k_sc_tri, k_sc_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(k_zr_tri, k_zr_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(v_sc_tri, v_sc_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(v_zr_tri, v_zr_ref, atol=1e-6, rtol=1e-6)

    k_dq_ref = dequantize_k_block_int8_ref(k_i8_ref, k_sc_ref, k_zr_ref)
    k_dq_tri = dequantize_k_block_int8_ref(k_i8_tri, k_sc_tri, k_zr_tri)
    v_dq_ref = dequantize_v_block_int8_ref(v_i8_ref, v_sc_ref, v_zr_ref)
    v_dq_tri = dequantize_v_block_int8_ref(v_i8_tri, v_sc_tri, v_zr_tri)

    assert F.cosine_similarity(k_dq_tri.float().flatten(), k_dq_ref.float().flatten(), dim=0) > 0.999999
    assert F.cosine_similarity(v_dq_tri.float().flatten(), v_dq_ref.float().flatten(), dim=0) > 0.999999

    k_fp8, k_sc_fp8, _, _ = quantize_kv_blocks_triton(k, v)
    k_dq_fp8 = dequantize_k_block_ref(k_fp8, k_sc_fp8)
    rmse_int8 = (k_dq_tri.float() - k.float()).pow(2).mean().sqrt().item()
    rmse_fp8 = (k_dq_fp8.float() - k.float()).pow(2).mean().sqrt().item()
    assert rmse_fp8 > 10.0 * rmse_int8


def test_high_lse_outlier_fp8_and_int8_parity(cuda_device: torch.device) -> None:
    """Reproduce Qwen2.5-7B k_max=422 / lse~5000 regime and verify FP8/INT8 prefill + decode parity."""
    bsz, n_tok, h_q, h_kv, d, blk_sz = 1, 4096, 28, 4, 128, 64
    m_kv = n_tok // blk_sz
    torch.manual_seed(0)

    q = torch.randn(bsz, n_tok, h_q, d, device=cuda_device, dtype=torch.bfloat16) * 2.0
    k = torch.randn(bsz, n_tok, h_kv, d, device=cuda_device, dtype=torch.bfloat16) * 1.5
    v = torch.randn(bsz, n_tok, h_kv, d, device=cuda_device, dtype=torch.bfloat16) * 1.5
    k[:, :, :, 0] += 172.0
    k[:, :, :, 1] -= 422.0
    k[:, :, :, 2] += 120.0
    q[:, :, :, 0] += 160.0
    q[:, :, :, 1] -= 40.0
    q[:, :, :, 2] += 80.0

    def _run_cache(kv_dtype: str, rec_blks: int) -> tuple[SSAKVCache, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = SSAConfig(
            num_hidden_layers=1,
            num_attention_heads=h_q,
            num_key_value_heads=h_kv,
            head_dim=d,
            qk_norm=False,
            block_size=blk_sz,
            superblock_size=256,
            n_sink_blocks=1,
            n_window_blocks=8,
            k_min=16,
            k_max=64,
            router_type="envelope",
            fusion_mode="unified",
            kv_dtype=kv_dtype,  # type: ignore[arg-type]
            kv_backend="unified_zero_copy",
            bf16_recent_blocks=rec_blks,
            max_context_length=n_tok + 64,
        )
        c = SSAKVCache(cfg, batch_size=bsz, device=cuda_device, max_seq_len=n_tok + 64, num_layers=1)
        c.append(0, k, v)
        idx_pre = torch.arange(m_kv, device=cuda_device, dtype=torch.int32).view(1, 1, 1, m_kv).expand(
            bsz, h_kv, 1, m_kv
        ).contiguous()
        o_pre, lse_pre = c.attend(
            0, q[:, -blk_sz:], idx_pre, q_offset=n_tok - blk_sz, causal=True, q_block_size=blk_sz, return_lse=True
        )
        o_dec, lse_dec = c.attend(
            0, q[:, -1:], idx_pre, q_offset=n_tok - 1, causal=True, q_block_size=1, return_lse=True
        )
        return c, o_pre, lse_pre, o_dec, lse_dec

    with torch.no_grad():
        _, o_bf_pre, lse_bf_pre, o_bf_dec, lse_bf_dec = _run_cache("bf16", 0)
        c_fp8, _, _, _, _ = _run_cache("fp8", 16)
        c_i8_r16, o_i8_r16_pre, lse_i8_r16_pre, o_i8_r16_dec, lse_i8_r16_dec = _run_cache("int8", 16)
        _, o_i8_r0_pre, lse_i8_r0_pre, o_i8_r0_dec, lse_i8_r0_dec = _run_cache("int8", 0)

        far_log = torch.arange(1, 48, device=cuda_device, dtype=torch.int32).view(1, 1, 1, -1).expand(
            bsz, h_kv, 1, -1
        ).contiguous()
        for c_obj in (c_fp8, c_i8_r16):
            far_slots = c_obj.resolve_slots(0, far_log)
            for q_in, q_off, qb in [(q[:, -blk_sz:], n_tok - blk_sz, blk_sz), (q[:, -1:], n_tok - 1, 1)]:
                o_t, lse_t = ssa_paged_attention_fwd_triton(
                    q_in,
                    c_obj.k_pool,
                    c_obj.v_pool,
                    far_slots,
                    far_log,
                    seq_len=n_tok,
                    block_size=blk_sz,
                    k_scales=c_obj.k_scales,
                    v_scales=c_obj.v_scales,
                    k_zeros=c_obj.k_zeros,
                    v_zeros=c_obj.v_zeros,
                    causal=True,
                    q_offset=q_off,
                    q_block_size=qb,
                    return_lse=True,
                )
                o_r, lse_r = ssa_paged_attention_ref(
                    q_in,
                    c_obj.k_pool,
                    c_obj.v_pool,
                    far_slots,
                    far_log,
                    seq_len=n_tok,
                    block_size=blk_sz,
                    k_scales=c_obj.k_scales,
                    v_scales=c_obj.v_scales,
                    k_zeros=c_obj.k_zeros,
                    v_zeros=c_obj.v_zeros,
                    causal=True,
                    q_offset=q_off,
                    q_block_size=qb,
                    return_lse=True,
                )
                assert (lse_t - lse_r).abs().max().item() < 0.1
                assert F.cosine_similarity(o_t.float().reshape(-1, d), o_r.float().reshape(-1, d), dim=-1).min().item() > 0.999

        for o_i8, lse_i8, o_bf, lse_bf in [
            (o_i8_r16_pre, lse_i8_r16_pre, o_bf_pre, lse_bf_pre),
            (o_i8_r0_pre, lse_i8_r0_pre, o_bf_pre, lse_bf_pre),
            (o_i8_r16_dec, lse_i8_r16_dec, o_bf_dec, lse_bf_dec),
            (o_i8_r0_dec, lse_i8_r0_dec, o_bf_dec, lse_bf_dec),
        ]:
            cos = F.cosine_similarity(o_i8.float().reshape(-1, d), o_bf.float().reshape(-1, d), dim=-1)
            assert cos.mean().item() > 0.999
            assert cos.min().item() > 0.98
            assert (lse_i8 - lse_bf).abs().max().item() < 0.25


def test_offload_lossless_int8_batched_subtiled_parity(cuda_device: torch.device) -> None:
    """Verify batched offload_lossless INT8 + sub-tiled attend() parity and bounded CPU pool."""
    bsz, seq_len, chunk_size, h_q, h_kv, d, blk_sz = 1, 8192, 2048, 8, 2, 128, 64
    c_ret = 48  # 128 total blocks > c_ret=48 -> forces heavy offload & sub-tiled attend()
    cfg_base = dict(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=4,
        k_min=8,
        k_max=16,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype="int8",
        bf16_recent_blocks=0,
        enable_duo_attention=False,
        max_context_length=seq_len + 64,
    )
    cfg_gpu = SSAConfig(**cfg_base, kv_backend="unified_zero_copy")  # type: ignore[arg-type]
    cfg_off = SSAConfig(**cfg_base, kv_backend="offload_lossless", gpu_hot_blocks_per_head=c_ret)  # type: ignore[arg-type]

    router = HierarchicalBlockRouter(cfg_gpu).to(device=cuda_device, dtype=torch.bfloat16)
    cache_gpu = SSAKVCache(cfg_gpu, batch_size=bsz, device=cuda_device, max_seq_len=seq_len + 64)
    cache_off = SSAKVCache(
        cfg_off,
        batch_size=bsz,
        device=cuda_device,
        max_seq_len=seq_len + 64,
        gpu_hot_blocks_per_head=c_ret,
    )

    torch.manual_seed(7)
    q = torch.randn(bsz, seq_len + 4, h_q, d, device=cuda_device, dtype=torch.bfloat16)
    k = torch.randn(bsz, seq_len + 4, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(bsz, seq_len + 4, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    k[:, :, :, 0] += 120.0

    with torch.no_grad():
        outs_gpu: list[torch.Tensor] = []
        outs_off: list[torch.Tensor] = []
        for s in range(0, seq_len, chunk_size):
            e = min(seq_len, s + chunk_size)
            qc, kc, vc = q[:, s:e], k[:, s:e], v[:, s:e]
            cache_gpu.append(0, kc, vc)
            cache_off.append(0, kc, vc)
            km, kx = cache_off.get_envelopes(0)
            rout = router.route_from_envelopes(
                qc, km, kx, seq_len_kv=e, q_offset=s, q_block_size=blk_sz, return_scores=False
            )
            cache_off.update_utility(0, rout.block_indices, None)
            outs_gpu.append(cache_gpu.attend(0, qc, rout.block_indices, q_offset=s, q_block_size=blk_sz))
            outs_off.append(cache_off.attend(0, qc, rout.block_indices, q_offset=s, q_block_size=blk_sz))

        # Also exercise multi-step decode forcing reloads from CPU
        for t in range(seq_len, seq_len + 4):
            qt, kt, vt = q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1]
            cache_gpu.append(0, kt, vt)
            cache_off.append(0, kt, vt)
            km, kx = cache_off.get_envelopes(0)
            rout = router.route_from_envelopes(
                qt, km, kx, seq_len_kv=t + 1, q_offset=t, q_block_size=1, return_scores=False
            )
            # Explicitly force block 2 (likely offloaded) into selection to guarantee reload
            blk_idx = rout.block_indices.clone()
            blk_idx[:, :, :, 1] = 2
            cache_off.update_utility(0, blk_idx, None)
            outs_gpu.append(cache_gpu.attend(0, qt, blk_idx, q_offset=t, q_block_size=1))
            outs_off.append(cache_off.attend(0, qt, blk_idx, q_offset=t, q_block_size=1))

    o_gpu = torch.cat(outs_gpu, dim=1)
    o_off = torch.cat(outs_off, dim=1)
    assert torch.allclose(o_off, o_gpu, atol=1e-2, rtol=1e-2)
    assert F.cosine_similarity(o_off.float().flatten(), o_gpu.float().flatten(), dim=0) > 0.9999
    assert cache_off.stats["offloads"] > 0
    assert cache_off.stats["reloads"] > 0
    # Verify CPU pool stays bounded (<= max_blks * num_ret_heads slots)
    max_cpu_pool_bytes = (
        cache_off.num_ret_heads * bsz * cache_off.max_blks * (2 * blk_sz * d + 2 * 4 * (d + blk_sz))
    )
    assert cache_off.memory_stats()["cpu_cold_pool_bytes"] <= max_cpu_pool_bytes + 4096
