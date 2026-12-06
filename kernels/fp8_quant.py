"""KIVI-aligned FP8 quantization (per-channel K, per-token V) and paged sparse attention."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from kernels.ssa_fwd_triton import (
    _PREFILL_AUTOTUNE_CONFIGS,
    _prune_prefill_configs,
    select_decode_num_splits,
)

_FP8_E4M3_MAX = 448.0


def quantize_k_block_ref(k_blks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize key blocks [..., B, D] to float8_e4m3fn with per-channel bf16 scales [..., D]."""
    k_scale = (
        (k_blks.abs().amax(dim=-2).float() / _FP8_E4M3_MAX)
        .clamp_min(1e-8)
        .to(torch.bfloat16)
    )
    k_fp8 = (
        (k_blks.float() / k_scale.float().unsqueeze(-2))
        .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return k_fp8, k_scale


def quantize_v_block_ref(v_blks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize value blocks [..., B, D] to float8_e4m3fn with per-token bf16 scales [..., B]."""
    v_scale = (
        (v_blks.abs().amax(dim=-1).float() / _FP8_E4M3_MAX)
        .clamp_min(1e-8)
        .to(torch.bfloat16)
    )
    v_fp8 = (
        (v_blks.float() / v_scale.float().unsqueeze(-1))
        .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return v_fp8, v_scale


def dequantize_k_block_ref(
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize per-channel FP8 key blocks [..., B, D]."""
    return (k_fp8.float() * k_scale.float().unsqueeze(-2)).to(out_dtype)


def dequantize_v_block_ref(
    v_fp8: torch.Tensor,
    v_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize per-token FP8 value blocks [..., B, D]."""
    return (v_fp8.float() * v_scale.float().unsqueeze(-1)).to(out_dtype)


def quantize_tensor_per_block_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize index/landmark vectors [..., D] to float8_e4m3fn with bf16 scale [...]."""
    scale = (
        (x.abs().amax(dim=-1).float() / _FP8_E4M3_MAX)
        .clamp_min(1e-8)
        .to(torch.bfloat16)
    )
    x_fp8 = (
        (x.float() / scale.float().unsqueeze(-1))
        .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return x_fp8, scale


def dequantize_tensor_per_block_fp8(
    x_fp8: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize [..., D] FP8 index/landmark vectors."""
    return (x_fp8.float() * scale.float().unsqueeze(-1)).to(out_dtype)


def quantize_k_block_int8_ref(
    k_blks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric per-channel INT8 quantization for key blocks [..., B, D]."""
    k_f = k_blks.float()
    k_lo = k_f.amin(dim=-2)
    k_hi = k_f.amax(dim=-2)
    k_zero = 0.5 * (k_lo + k_hi)
    k_scale = ((k_hi - k_lo) / 254.0).clamp_min(1e-8)
    k_i8 = ((k_f - k_zero.unsqueeze(-2)) / k_scale.unsqueeze(-2)).round().clamp(-127.0, 127.0).to(torch.int8)
    return k_i8, k_scale, k_zero


def quantize_v_block_int8_ref(
    v_blks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric per-token INT8 quantization for value blocks [..., B, D]."""
    v_f = v_blks.float()
    v_lo = v_f.amin(dim=-1)
    v_hi = v_f.amax(dim=-1)
    v_zero = 0.5 * (v_lo + v_hi)
    v_scale = ((v_hi - v_lo) / 254.0).clamp_min(1e-8)
    v_i8 = ((v_f - v_zero.unsqueeze(-1)) / v_scale.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
    return v_i8, v_scale, v_zero


def dequantize_k_block_int8_ref(
    k_i8: torch.Tensor,
    k_scale: torch.Tensor,
    k_zero: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize asymmetric per-channel INT8 key blocks [..., B, D]."""
    return (k_zero.float().unsqueeze(-2) + k_i8.float() * k_scale.float().unsqueeze(-2)).to(out_dtype)


def dequantize_v_block_int8_ref(
    v_i8: torch.Tensor,
    v_scale: torch.Tensor,
    v_zero: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize asymmetric per-token INT8 value blocks [..., B, D]."""
    return (v_zero.float().unsqueeze(-1) + v_i8.float() * v_scale.float().unsqueeze(-1)).to(out_dtype)


@triton.jit
def _quantize_kv_blocks_kernel(
    K_ptr,
    V_ptr,
    K_fp8_ptr,
    K_scale_ptr,
    V_fp8_ptr,
    V_scale_ptr,
    D,
    stride_kb,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vd,
    stride_kfb,
    stride_kfn,
    stride_kfd,
    stride_ksb,
    stride_ksd,
    stride_vfb,
    stride_vfn,
    stride_vfd,
    stride_vsb,
    stride_vsn,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused KIVI FP8 quantization: per-channel K scales, per-token V scales."""
    blk_id = tl.program_id(0).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n_i64 = offs_n.to(tl.int64)
    offs_d_i64 = offs_d.to(tl.int64)
    mask_d = offs_d < D
    mask_nd = mask_d[None, :]

    k_f32 = tl.load(
        K_ptr + blk_id * stride_kb + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd,
        mask=mask_nd,
        other=0.0,
    ).to(tl.float32)
    v_f32 = tl.load(
        V_ptr + blk_id * stride_vb + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd,
        mask=mask_nd,
        other=0.0,
    ).to(tl.float32)

    k_scale_bf16 = tl.maximum(tl.max(tl.abs(k_f32), axis=0) / 448.0, 1e-8).to(tl.bfloat16)
    v_scale_bf16 = tl.maximum(tl.max(tl.abs(v_f32), axis=1) / 448.0, 1e-8).to(tl.bfloat16)

    k_scale_f32 = k_scale_bf16.to(tl.float32)
    v_scale_f32 = v_scale_bf16.to(tl.float32)

    k_q = tl.clamp(k_f32 / k_scale_f32[None, :], -448.0, 448.0).to(K_fp8_ptr.dtype.element_ty)
    v_q = tl.clamp(v_f32 / v_scale_f32[:, None], -448.0, 448.0).to(V_fp8_ptr.dtype.element_ty)

    tl.store(
        K_scale_ptr + blk_id * stride_ksb + offs_d_i64 * stride_ksd,
        k_scale_bf16,
        mask=mask_d,
    )
    tl.store(
        V_scale_ptr + blk_id * stride_vsb + offs_n_i64 * stride_vsn,
        v_scale_bf16,
    )
    tl.store(
        K_fp8_ptr + blk_id * stride_kfb + offs_n_i64[:, None] * stride_kfn + offs_d_i64[None, :] * stride_kfd,
        k_q,
        mask=mask_nd,
    )
    tl.store(
        V_fp8_ptr + blk_id * stride_vfb + offs_n_i64[:, None] * stride_vfn + offs_d_i64[None, :] * stride_vfd,
        v_q,
        mask=mask_nd,
    )


def quantize_kv_blocks_triton(
    k_blks: torch.Tensor,
    v_blks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton KIVI FP8 quantization for [num_blocks, block_size, D] blocks."""
    if not (k_blks.is_cuda and v_blks.is_cuda):
        raise ValueError("quantize_kv_blocks_triton requires CUDA tensors.")
    num_blocks, block_size, d = k_blks.shape
    k_fp8 = torch.empty((num_blocks, block_size, d), device=k_blks.device, dtype=torch.float8_e4m3fn)
    v_fp8 = torch.empty((num_blocks, block_size, d), device=v_blks.device, dtype=torch.float8_e4m3fn)
    k_scale = torch.empty((num_blocks, d), device=k_blks.device, dtype=torch.bfloat16)
    v_scale = torch.empty((num_blocks, block_size), device=v_blks.device, dtype=torch.bfloat16)

    if num_blocks == 0:
        return k_fp8, k_scale, v_fp8, v_scale

    block_d = max(16, triton.next_power_of_2(d))
    _quantize_kv_blocks_kernel[(num_blocks,)](
        k_blks,
        v_blks,
        k_fp8,
        k_scale,
        v_fp8,
        v_scale,
        d,
        k_blks.stride(0),
        k_blks.stride(1),
        k_blks.stride(2),
        v_blks.stride(0),
        v_blks.stride(1),
        v_blks.stride(2),
        k_fp8.stride(0),
        k_fp8.stride(1),
        k_fp8.stride(2),
        k_scale.stride(0),
        k_scale.stride(1),
        v_fp8.stride(0),
        v_fp8.stride(1),
        v_fp8.stride(2),
        v_scale.stride(0),
        v_scale.stride(1),
        BLOCK_N=block_size,
        BLOCK_D=block_d,
    )
    return k_fp8, k_scale, v_fp8, v_scale


@triton.jit
def _quantize_kv_blocks_int8_kernel(
    K_ptr,
    V_ptr,
    K_i8_ptr,
    K_scale_ptr,
    K_zero_ptr,
    V_i8_ptr,
    V_scale_ptr,
    V_zero_ptr,
    D,
    stride_kb,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vd,
    stride_kfb,
    stride_kfn,
    stride_kfd,
    stride_ksb,
    stride_ksd,
    stride_kzb,
    stride_kzd,
    stride_vfb,
    stride_vfn,
    stride_vfd,
    stride_vsb,
    stride_vsn,
    stride_vzb,
    stride_vzn,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused asymmetric INT8 quantization: per-channel K (scale, zero), per-token V (scale, zero)."""
    blk_id = tl.program_id(0).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n_i64 = offs_n.to(tl.int64)
    offs_d_i64 = offs_d.to(tl.int64)
    mask_d = offs_d < D
    mask_nd = mask_d[None, :]

    k_f32 = tl.load(
        K_ptr + blk_id * stride_kb + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd,
        mask=mask_nd,
        other=0.0,
    ).to(tl.float32)
    v_f32 = tl.load(
        V_ptr + blk_id * stride_vb + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd,
        mask=mask_nd,
        other=0.0,
    ).to(tl.float32)

    k_lo = tl.min(k_f32, axis=0)
    k_hi = tl.max(k_f32, axis=0)
    k_zero = 0.5 * (k_lo + k_hi)
    k_scale = tl.maximum((k_hi - k_lo) / 254.0, 1e-8)

    v_f32_min = tl.where(mask_nd, v_f32, float("inf"))
    v_f32_max = tl.where(mask_nd, v_f32, float("-inf"))
    v_lo = tl.min(v_f32_min, axis=1)
    v_hi = tl.max(v_f32_max, axis=1)
    v_zero = 0.5 * (v_lo + v_hi)
    v_scale = tl.maximum((v_hi - v_lo) / 254.0, 1e-8)

    k_q = tl.clamp(
        tl.math.floor((k_f32 - k_zero[None, :]) / k_scale[None, :] + 0.5),
        -127.0,
        127.0,
    ).to(tl.int8)
    v_q = tl.clamp(
        tl.math.floor((v_f32 - v_zero[:, None]) / v_scale[:, None] + 0.5),
        -127.0,
        127.0,
    ).to(tl.int8)

    tl.store(K_scale_ptr + blk_id * stride_ksb + offs_d_i64 * stride_ksd, k_scale, mask=mask_d)
    tl.store(K_zero_ptr + blk_id * stride_kzb + offs_d_i64 * stride_kzd, k_zero, mask=mask_d)
    tl.store(V_scale_ptr + blk_id * stride_vsb + offs_n_i64 * stride_vsn, v_scale)
    tl.store(V_zero_ptr + blk_id * stride_vzb + offs_n_i64 * stride_vzn, v_zero)
    tl.store(
        K_i8_ptr + blk_id * stride_kfb + offs_n_i64[:, None] * stride_kfn + offs_d_i64[None, :] * stride_kfd,
        k_q,
        mask=mask_nd,
    )
    tl.store(
        V_i8_ptr + blk_id * stride_vfb + offs_n_i64[:, None] * stride_vfn + offs_d_i64[None, :] * stride_vfd,
        v_q,
        mask=mask_nd,
    )


def quantize_kv_blocks_int8_triton(
    k_blks: torch.Tensor,
    v_blks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton asymmetric INT8 quantization for [num_blocks, block_size, D] blocks."""
    if not (k_blks.is_cuda and v_blks.is_cuda):
        raise ValueError("quantize_kv_blocks_int8_triton requires CUDA tensors.")
    num_blocks, block_size, d = k_blks.shape
    k_i8 = torch.empty((num_blocks, block_size, d), device=k_blks.device, dtype=torch.int8)
    v_i8 = torch.empty((num_blocks, block_size, d), device=v_blks.device, dtype=torch.int8)
    k_scale = torch.empty((num_blocks, d), device=k_blks.device, dtype=torch.float32)
    k_zero = torch.empty((num_blocks, d), device=k_blks.device, dtype=torch.float32)
    v_scale = torch.empty((num_blocks, block_size), device=v_blks.device, dtype=torch.float32)
    v_zero = torch.empty((num_blocks, block_size), device=v_blks.device, dtype=torch.float32)

    if num_blocks == 0:
        return k_i8, k_scale, k_zero, v_i8, v_scale, v_zero

    block_d = max(16, triton.next_power_of_2(d))
    _quantize_kv_blocks_int8_kernel[(num_blocks,)](
        k_blks,
        v_blks,
        k_i8,
        k_scale,
        k_zero,
        v_i8,
        v_scale,
        v_zero,
        d,
        k_blks.stride(0),
        k_blks.stride(1),
        k_blks.stride(2),
        v_blks.stride(0),
        v_blks.stride(1),
        v_blks.stride(2),
        k_i8.stride(0),
        k_i8.stride(1),
        k_i8.stride(2),
        k_scale.stride(0),
        k_scale.stride(1),
        k_zero.stride(0),
        k_zero.stride(1),
        v_i8.stride(0),
        v_i8.stride(1),
        v_i8.stride(2),
        v_scale.stride(0),
        v_scale.stride(1),
        v_zero.stride(0),
        v_zero.stride(1),
        BLOCK_N=block_size,
        BLOCK_D=block_d,
    )
    return k_i8, k_scale, k_zero, v_i8, v_scale, v_zero


def ssa_paged_attention_ref(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_indices: torch.Tensor,
    logical_indices: torch.Tensor,
    seq_len: int,
    block_size: int,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    k_zeros: torch.Tensor | None = None,
    v_zeros: torch.Tensor | None = None,
    sm_scale: float | None = None,
    causal: bool = True,
    q_offset: int = 0,
    q_block_size: int | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for paged FP8/INT8/BF16 block-sparse GQA attention."""
    bsz, n_q, h_q, d = q.shape
    h_kv = slot_indices.shape[1]
    g = h_q // h_kv
    qb = (1 if n_q == 1 else block_size) if q_block_size is None else q_block_size
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)
    is_fp8 = k_pool.dtype == torch.float8_e4m3fn
    is_int8 = k_pool.dtype == torch.int8

    out = torch.zeros_like(q)
    lse = torch.full((bsz, h_q, n_q), float("-inf"), device=q.device, dtype=torch.float32)

    for b in range(bsz):
        for hkv in range(h_kv):
            for t in range(n_q):
                m_idx = t // qb
                q_pos = q_offset + t
                slots = slot_indices[b, hkv, m_idx]
                logs = logical_indices[b, hkv, m_idx]
                valid = (slots >= 0) & (logs >= 0)
                if not valid.any():
                    continue
                act_slots = slots[valid].long()
                act_logs = logs[valid].long()

                k_sel = k_pool[act_slots]
                v_sel = v_pool[act_slots]
                if is_fp8:
                    assert k_scales is not None and v_scales is not None
                    k_sel = dequantize_k_block_ref(k_sel, k_scales[act_slots], out_dtype=torch.float32)
                    v_sel = dequantize_v_block_ref(v_sel, v_scales[act_slots], out_dtype=torch.float32)
                elif is_int8:
                    assert k_scales is not None and v_scales is not None
                    assert k_zeros is not None and v_zeros is not None
                    k_sel = dequantize_k_block_int8_ref(
                        k_sel, k_scales[act_slots], k_zeros[act_slots], out_dtype=torch.float32
                    )
                    v_sel = dequantize_v_block_int8_ref(
                        v_sel, v_scales[act_slots], v_zeros[act_slots], out_dtype=torch.float32
                    )
                else:
                    k_sel = k_sel.float()
                    v_sel = v_sel.float()

                k_flat = k_sel.reshape(-1, d)  # [K*B, D]
                v_flat = v_sel.reshape(-1, d)

                kv_pos = (
                    act_logs.unsqueeze(1) * block_size
                    + torch.arange(block_size, device=q.device).unsqueeze(0)
                ).reshape(-1)
                mask = kv_pos < seq_len
                if causal:
                    mask = mask & (kv_pos <= q_pos)
                if not mask.any():
                    continue

                q_g = q[b, t, hkv * g : (hkv + 1) * g, :].float()  # [G, D]
                scores = (q_g @ k_flat.t()) * scale
                scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
                lse[b, hkv * g : (hkv + 1) * g, t] = torch.logsumexp(scores, dim=-1)
                probs = torch.softmax(scores, dim=-1).masked_fill(~mask.unsqueeze(0), 0.0)
                out[b, t, hkv * g : (hkv + 1) * g, :] = (probs @ v_flat).to(q.dtype)

    if return_lse:
        return out, lse
    return out


@triton.autotune(
    configs=_PREFILL_AUTOTUNE_CONFIGS,
    key=["D", "BLOCK_N", "Q_BLOCK_SIZE", "QUANT_MODE", "DOT_PRECISION"],
    prune_configs_by={"early_config_prune": _prune_prefill_configs},
)
@triton.jit
def _ssa_paged_prefill_fwd_kernel(
    Q_ptr,
    KPool_ptr,
    VPool_ptr,
    KScales_ptr,
    VScales_ptr,
    KZeros_ptr,
    VZeros_ptr,
    SlotIdx_ptr,
    LogicalIdx_ptr,
    NSteps_ptr,
    O_ptr,
    LSE_ptr,
    N_q,
    N_kv,
    D,
    q_offset,
    sm_scale_log2,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kp0,
    stride_kp1,
    stride_kp2,
    stride_vp0,
    stride_vp1,
    stride_vp2,
    stride_ks0,
    stride_ks1,
    stride_vs0,
    stride_vs1,
    stride_kz0,
    stride_kz1,
    stride_vz0,
    stride_vz1,
    stride_sb,
    stride_sh,
    stride_sm,
    stride_sk,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_lk,
    stride_nb,
    stride_nh,
    stride_nm,
    stride_ob,
    stride_on,
    stride_oh,
    stride_od,
    stride_lseb,
    stride_lseh,
    stride_lsen,
    H_q,
    G,
    Q_BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    QUANT_MODE: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """Paged-pool sparse FlashAttention-2 prefill kernel with optional in-register FP8/INT8 dequant."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_q
    h_q = pid_bh % H_q
    h_kv = h_q // G

    b_i64 = b_idx.to(tl.int64)
    hq_i64 = h_q.to(tl.int64)
    hkv_i64 = h_kv.to(tl.int64)

    q_start = pid_m * BLOCK_M
    route_m = q_start // Q_BLOCK_SIZE
    route_m_i64 = route_m.to(tl.int64)

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_m_i64 = offs_m.to(tl.int64)
    offs_d_i64 = offs_d.to(tl.int64)
    mask_m = offs_m < N_q
    mask_d = offs_d < D

    q_tile = tl.load(
        Q_ptr + b_i64 * stride_qb + hq_i64 * stride_qh + offs_m_i64[:, None] * stride_qn + offs_d_i64[None, :] * stride_qd,
        mask=mask_m[:, None] & mask_d[None, :],
        other=0.0,
    )

    n_steps = tl.load(NSteps_ptr + b_i64 * stride_nb + hkv_i64 * stride_nh + route_m_i64 * stride_nm)
    s_base = SlotIdx_ptr + b_i64 * stride_sb + hkv_i64 * stride_sh + route_m_i64 * stride_sm
    l_base = LogicalIdx_ptr + b_i64 * stride_lb + hkv_i64 * stride_lh + route_m_i64 * stride_lm

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    offs_n_local = tl.arange(0, BLOCK_N)
    offs_n_local_i64 = offs_n_local.to(tl.int64)
    q_pos = q_offset + offs_m
    if QUANT_MODE != 0:
        q_tile_f32 = q_tile.to(tl.float32)

    for step in range(0, n_steps):
        step_i64 = step.to(tl.int64)
        slot_id = tl.load(s_base + step_i64 * stride_sk)
        if slot_id >= 0:
            slot_i64 = slot_id.to(tl.int64)
            logical_blk = tl.load(l_base + step_i64 * stride_lk)
            offs_n = logical_blk * BLOCK_N + offs_n_local
            mask_kv = (offs_n[:, None] < N_kv) & mask_d[None, :]

            k_raw = tl.load(
                KPool_ptr + slot_i64 * stride_kp0 + offs_n_local_i64[:, None] * stride_kp1 + offs_d_i64[None, :] * stride_kp2,
                mask=mask_kv,
                other=0.0,
            )
            v_raw = tl.load(
                VPool_ptr + slot_i64 * stride_vp0 + offs_n_local_i64[:, None] * stride_vp1 + offs_d_i64[None, :] * stride_vp2,
                mask=mask_kv,
                other=0.0,
            )

            if QUANT_MODE == 1:
                k_s = tl.load(
                    KScales_ptr + slot_i64 * stride_ks0 + offs_d_i64 * stride_ks1,
                    mask=mask_d,
                    other=1.0,
                ).to(tl.float32)
                v_s = tl.load(
                    VScales_ptr + slot_i64 * stride_vs0 + offs_n_local_i64 * stride_vs1
                ).to(tl.float32)
                k_tile_f32 = k_raw.to(tl.float32) * k_s[None, :]
                v_tile = (v_raw.to(tl.float32) * v_s[:, None]).to(Q_ptr.dtype.element_ty)
                qk = tl.dot(q_tile_f32, tl.trans(k_tile_f32), input_precision=DOT_PRECISION) * sm_scale_log2
            elif QUANT_MODE == 2:
                k_s = tl.load(
                    KScales_ptr + slot_i64 * stride_ks0 + offs_d_i64 * stride_ks1,
                    mask=mask_d,
                    other=1.0,
                ).to(tl.float32)
                k_z = tl.load(
                    KZeros_ptr + slot_i64 * stride_kz0 + offs_d_i64 * stride_kz1,
                    mask=mask_d,
                    other=0.0,
                ).to(tl.float32)
                v_s = tl.load(
                    VScales_ptr + slot_i64 * stride_vs0 + offs_n_local_i64 * stride_vs1
                ).to(tl.float32)
                v_z = tl.load(
                    VZeros_ptr + slot_i64 * stride_vz0 + offs_n_local_i64 * stride_vz1
                ).to(tl.float32)
                qk_bias = tl.sum(q_tile_f32 * k_z[None, :], axis=1)
                qk_res = tl.dot(
                    q_tile_f32 * k_s[None, :],
                    tl.trans(k_raw.to(tl.float32)),
                    input_precision=DOT_PRECISION,
                )
                qk = (qk_res + qk_bias[:, None]) * sm_scale_log2
                v_tile = (v_raw.to(tl.float32) * v_s[:, None] + v_z[:, None]).to(Q_ptr.dtype.element_ty)
            else:
                qk = tl.dot(q_tile, tl.trans(k_raw), input_precision=DOT_PRECISION) * sm_scale_log2
                v_tile = v_raw
            mask_qk = offs_n[None, :] < N_kv
            if CAUSAL:
                mask_qk = mask_qk & (offs_n[None, :] <= q_pos[:, None])

            qk_masked = tl.where(mask_qk, qk, float("-inf"))
            m_ij = tl.max(qk_masked, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            safe_m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - safe_m_new))
            p = tl.where(mask_qk, tl.math.exp2(qk_masked - safe_m_new[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(
                p.to(Q_ptr.dtype.element_ty), v_tile, input_precision=DOT_PRECISION
            )
            m_i = m_new

    valid_row = l_i > 0.0
    safe_l = tl.where(valid_row, l_i, 1.0)
    out_tile = tl.where(valid_row[:, None], acc / safe_l[:, None], 0.0)
    lse_tile = tl.where(
        valid_row, (m_i + tl.math.log2(safe_l)) * 0.6931471805599453, float("-inf")
    )

    tl.store(
        O_ptr + b_i64 * stride_ob + hq_i64 * stride_oh + offs_m_i64[:, None] * stride_on + offs_d_i64[None, :] * stride_od,
        out_tile.to(O_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_d[None, :],
    )
    tl.store(
        LSE_ptr + b_i64 * stride_lseb + hq_i64 * stride_lseh + offs_m_i64 * stride_lsen,
        lse_tile,
        mask=mask_m,
    )


@triton.jit
def _ssa_paged_decode_fwd_kernel(
    Q_ptr,
    KPool_ptr,
    VPool_ptr,
    KScales_ptr,
    VScales_ptr,
    KZeros_ptr,
    VZeros_ptr,
    SlotIdx_ptr,
    LogicalIdx_ptr,
    NSteps_ptr,
    OPartial_ptr,
    LSEPartial_ptr,
    N_kv,
    D,
    q_offset,
    sm_scale_log2,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kp0,
    stride_kp1,
    stride_kp2,
    stride_vp0,
    stride_vp1,
    stride_vp2,
    stride_ks0,
    stride_ks1,
    stride_vs0,
    stride_vs1,
    stride_kz0,
    stride_kz1,
    stride_vz0,
    stride_vz1,
    stride_sb,
    stride_sh,
    stride_sk,
    stride_lb,
    stride_lh,
    stride_lk,
    stride_nb,
    stride_nh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_od,
    stride_lseb,
    stride_lseh,
    stride_lses,
    H_kv,
    G,
    NUM_SPLITS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    QUANT_MODE: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """GQA-packed Split-KV paged decode kernel (N_q == 1) with optional FP8/INT8 dequant."""
    split_id = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_kv
    h_kv = pid_bh % H_kv

    split_i64 = split_id.to(tl.int64)
    b_i64 = b_idx.to(tl.int64)
    hkv_i64 = h_kv.to(tl.int64)

    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, BLOCK_D)
    offs_d_i64 = offs_d.to(tl.int64)
    mask_g = offs_g < G
    mask_d = offs_d < D
    h_q_offs = h_kv * G + offs_g
    h_q_offs_i64 = h_q_offs.to(tl.int64)

    q_tile = tl.load(
        Q_ptr + b_i64 * stride_qb + h_q_offs_i64[:, None] * stride_qh + offs_d_i64[None, :] * stride_qd,
        mask=mask_g[:, None] & mask_d[None, :],
        other=0.0,
    )

    n_steps = tl.load(NSteps_ptr + b_i64 * stride_nb + hkv_i64 * stride_nh)
    per_split = (n_steps + NUM_SPLITS - 1) // NUM_SPLITS
    step_start = split_id * per_split
    step_end = tl.minimum(n_steps, step_start + per_split)

    s_base = SlotIdx_ptr + b_i64 * stride_sb + hkv_i64 * stride_sh
    l_base = LogicalIdx_ptr + b_i64 * stride_lb + hkv_i64 * stride_lh

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    offs_n_local = tl.arange(0, BLOCK_N)
    offs_n_local_i64 = offs_n_local.to(tl.int64)
    if QUANT_MODE != 0:
        q_tile_f32 = q_tile.to(tl.float32)

    for step in range(step_start, step_end):
        step_i64 = step.to(tl.int64)
        slot_id = tl.load(s_base + step_i64 * stride_sk)
        if slot_id >= 0:
            slot_i64 = slot_id.to(tl.int64)
            logical_blk = tl.load(l_base + step_i64 * stride_lk)
            offs_n = logical_blk * BLOCK_N + offs_n_local
            mask_kv = (offs_n[:, None] < N_kv) & mask_d[None, :]

            k_raw = tl.load(
                KPool_ptr + slot_i64 * stride_kp0 + offs_n_local_i64[:, None] * stride_kp1 + offs_d_i64[None, :] * stride_kp2,
                mask=mask_kv,
                other=0.0,
            )
            v_raw = tl.load(
                VPool_ptr + slot_i64 * stride_vp0 + offs_n_local_i64[:, None] * stride_vp1 + offs_d_i64[None, :] * stride_vp2,
                mask=mask_kv,
                other=0.0,
            )

            if QUANT_MODE == 1:
                k_s = tl.load(
                    KScales_ptr + slot_i64 * stride_ks0 + offs_d_i64 * stride_ks1,
                    mask=mask_d,
                    other=1.0,
                ).to(tl.float32)
                v_s = tl.load(
                    VScales_ptr + slot_i64 * stride_vs0 + offs_n_local_i64 * stride_vs1
                ).to(tl.float32)
                k_tile_f32 = k_raw.to(tl.float32) * k_s[None, :]
                v_tile = (v_raw.to(tl.float32) * v_s[:, None]).to(Q_ptr.dtype.element_ty)
                qk = tl.dot(q_tile_f32, tl.trans(k_tile_f32), input_precision=DOT_PRECISION) * sm_scale_log2
            elif QUANT_MODE == 2:
                k_s = tl.load(
                    KScales_ptr + slot_i64 * stride_ks0 + offs_d_i64 * stride_ks1,
                    mask=mask_d,
                    other=1.0,
                ).to(tl.float32)
                k_z = tl.load(
                    KZeros_ptr + slot_i64 * stride_kz0 + offs_d_i64 * stride_kz1,
                    mask=mask_d,
                    other=0.0,
                ).to(tl.float32)
                v_s = tl.load(
                    VScales_ptr + slot_i64 * stride_vs0 + offs_n_local_i64 * stride_vs1
                ).to(tl.float32)
                v_z = tl.load(
                    VZeros_ptr + slot_i64 * stride_vz0 + offs_n_local_i64 * stride_vz1
                ).to(tl.float32)
                qk_bias = tl.sum(q_tile_f32 * k_z[None, :], axis=1)
                qk_res = tl.dot(
                    q_tile_f32 * k_s[None, :],
                    tl.trans(k_raw.to(tl.float32)),
                    input_precision=DOT_PRECISION,
                )
                qk = (qk_res + qk_bias[:, None]) * sm_scale_log2
                v_tile = (v_raw.to(tl.float32) * v_s[:, None] + v_z[:, None]).to(Q_ptr.dtype.element_ty)
            else:
                qk = tl.dot(q_tile, tl.trans(k_raw), input_precision=DOT_PRECISION) * sm_scale_log2
                v_tile = v_raw
            mask_qk = offs_n[None, :] < N_kv
            if CAUSAL:
                mask_qk = mask_qk & (offs_n[None, :] <= q_offset)

            qk_masked = tl.where(mask_qk, qk, float("-inf"))
            m_ij = tl.max(qk_masked, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            safe_m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - safe_m_new))
            p = tl.where(mask_qk, tl.math.exp2(qk_masked - safe_m_new[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(
                p.to(Q_ptr.dtype.element_ty), v_tile, input_precision=DOT_PRECISION
            )
            m_i = m_new

    valid_row = l_i > 0.0
    safe_l = tl.where(valid_row, l_i, 1.0)
    out_tile = tl.where(valid_row[:, None], acc / safe_l[:, None], 0.0)
    lse_tile = tl.where(
        valid_row, (m_i + tl.math.log2(safe_l)) * 0.6931471805599453, float("-inf")
    )

    tl.store(
        OPartial_ptr + b_i64 * stride_ob + h_q_offs_i64[:, None] * stride_oh + split_i64 * stride_os + offs_d_i64[None, :] * stride_od,
        out_tile,
        mask=mask_g[:, None] & mask_d[None, :],
    )
    tl.store(
        LSEPartial_ptr + b_i64 * stride_lseb + h_q_offs_i64 * stride_lseh + split_i64 * stride_lses,
        lse_tile,
        mask=mask_g,
    )


def ssa_paged_attention_fwd_triton(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_indices: torch.Tensor,
    logical_indices: torch.Tensor,
    seq_len: int,
    block_size: int,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    k_zeros: torch.Tensor | None = None,
    v_zeros: torch.Tensor | None = None,
    sm_scale: float | None = None,
    causal: bool = True,
    q_offset: int = 0,
    q_block_size: int | None = None,
    return_lse: bool = False,
    decode_num_splits: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Triton forward pass for paged FP8/INT8/BF16 block-sparse attention (prefill & decode)."""
    if not (q.is_cuda and k_pool.is_cuda and v_pool.is_cuda):
        raise ValueError("ssa_paged_attention_fwd_triton requires CUDA tensors.")

    bsz, n_q, h_q, d = q.shape
    h_kv = slot_indices.shape[1]
    g = h_q // h_kv
    qb = (1 if n_q == 1 else block_size) if q_block_size is None else q_block_size
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)
    scale_log2 = scale * 1.4426950408889634
    quant_mode = 1 if k_pool.dtype == torch.float8_e4m3fn else (2 if k_pool.dtype == torch.int8 else 0)

    if quant_mode in (1, 2):
        if k_scales is None or v_scales is None:
            raise ValueError("k_scales and v_scales are required for FP8/INT8 paged pools.")
        ks_arg, vs_arg = k_scales, v_scales
    else:
        if k_pool.dtype != q.dtype:
            k_pool = k_pool.to(q.dtype)
            v_pool = v_pool.to(q.dtype)
        ks_arg = torch.empty((1, d), device=q.device, dtype=torch.bfloat16)
        vs_arg = torch.empty((1, block_size), device=q.device, dtype=torch.bfloat16)

    if quant_mode == 2:
        if k_zeros is None or v_zeros is None:
            raise ValueError("k_zeros and v_zeros are required for INT8 paged pools.")
        kz_arg, vz_arg = k_zeros, v_zeros
    else:
        kz_arg = torch.empty((1, d), device=q.device, dtype=torch.float32)
        vz_arg = torch.empty((1, block_size), device=q.device, dtype=torch.float32)

    block_d = max(16, triton.next_power_of_2(d))
    dot_precision = "ieee" if q.dtype == torch.float32 else "tf32"

    if n_q == 1:
        s_1 = slot_indices[:, :, 0, :].contiguous()
        l_1 = logical_indices[:, :, 0, :].contiguous()
        n_steps = (l_1 >= 0).sum(dim=-1).to(torch.int32).contiguous()
        k_tot = s_1.shape[-1]
        num_splits = (
            select_decode_num_splits(q.device, bsz, h_kv, k_tot)
            if decode_num_splits is None
            else decode_num_splits
        )

        q_1 = q[:, 0, :, :].contiguous()
        o_part = torch.empty((bsz, h_q, num_splits, d), device=q.device, dtype=torch.float32)
        lse_part = torch.empty((bsz, h_q, num_splits), device=q.device, dtype=torch.float32)
        block_g = max(16, triton.next_power_of_2(g))

        _ssa_paged_decode_fwd_kernel[(num_splits, bsz * h_kv)](
            q_1,
            k_pool,
            v_pool,
            ks_arg,
            vs_arg,
            kz_arg,
            vz_arg,
            s_1,
            l_1,
            n_steps,
            o_part,
            lse_part,
            seq_len,
            d,
            q_offset,
            scale_log2,
            q_1.stride(0),
            q_1.stride(1),
            q_1.stride(2),
            k_pool.stride(0),
            k_pool.stride(1),
            k_pool.stride(2),
            v_pool.stride(0),
            v_pool.stride(1),
            v_pool.stride(2),
            ks_arg.stride(0),
            ks_arg.stride(1),
            vs_arg.stride(0),
            vs_arg.stride(1),
            kz_arg.stride(0),
            kz_arg.stride(1),
            vz_arg.stride(0),
            vz_arg.stride(1),
            s_1.stride(0),
            s_1.stride(1),
            s_1.stride(2),
            l_1.stride(0),
            l_1.stride(1),
            l_1.stride(2),
            n_steps.stride(0),
            n_steps.stride(1),
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            o_part.stride(3),
            lse_part.stride(0),
            lse_part.stride(1),
            lse_part.stride(2),
            h_kv,
            g,
            NUM_SPLITS=num_splits,
            BLOCK_G=block_g,
            BLOCK_N=block_size,
            BLOCK_D=block_d,
            CAUSAL=causal,
            QUANT_MODE=quant_mode,
            DOT_PRECISION=dot_precision,
            num_stages=1 if (q.dtype == torch.float32 or d > 128) else 2,
            num_warps=4,
        )
        if num_splits == 1:
            out = o_part[:, :, 0, :].unsqueeze(1).to(q.dtype)
            lse = lse_part[:, :, 0].unsqueeze(-1)
        else:
            valid_split = torch.isfinite(lse_part)
            any_valid = valid_split.any(dim=-1, keepdim=True)
            max_lse = torch.where(valid_split, lse_part, float("-inf")).amax(dim=-1, keepdim=True)
            safe_max = torch.where(any_valid, max_lse, 0.0)
            weights = torch.where(valid_split, torch.exp(lse_part - safe_max), 0.0)
            sum_w = weights.sum(dim=-1, keepdim=True)
            safe_sum_w = torch.where(any_valid, sum_w, 1.0)
            out = ((o_part * weights.unsqueeze(-1)).sum(dim=2) / safe_sum_w).unsqueeze(1).to(q.dtype)
            lse = torch.where(any_valid, safe_max + torch.log(safe_sum_w), float("-inf"))
    else:
        n_steps = (logical_indices >= 0).sum(dim=-1).to(torch.int32).contiguous()
        out = torch.empty_like(q)
        lse = torch.empty((bsz, h_q, n_q), device=q.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(n_q, meta["BLOCK_M"]), bsz * h_q)
        _ssa_paged_prefill_fwd_kernel[grid](
            q,
            k_pool,
            v_pool,
            ks_arg,
            vs_arg,
            kz_arg,
            vz_arg,
            slot_indices,
            logical_indices,
            n_steps,
            out,
            lse,
            n_q,
            seq_len,
            d,
            q_offset,
            scale_log2,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k_pool.stride(0),
            k_pool.stride(1),
            k_pool.stride(2),
            v_pool.stride(0),
            v_pool.stride(1),
            v_pool.stride(2),
            ks_arg.stride(0),
            ks_arg.stride(1),
            vs_arg.stride(0),
            vs_arg.stride(1),
            kz_arg.stride(0),
            kz_arg.stride(1),
            vz_arg.stride(0),
            vz_arg.stride(1),
            slot_indices.stride(0),
            slot_indices.stride(1),
            slot_indices.stride(2),
            slot_indices.stride(3),
            logical_indices.stride(0),
            logical_indices.stride(1),
            logical_indices.stride(2),
            logical_indices.stride(3),
            n_steps.stride(0),
            n_steps.stride(1),
            n_steps.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            h_q,
            g,
            Q_BLOCK_SIZE=qb,
            BLOCK_N=block_size,
            BLOCK_D=block_d,
            CAUSAL=causal,
            QUANT_MODE=quant_mode,
            DOT_PRECISION=dot_precision,
        )

    if return_lse:
        return out, lse
    return out
