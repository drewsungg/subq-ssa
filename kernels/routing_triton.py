"""Triton kernels for content-dependent block envelopes and upper-bound scoring."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _block_envelopes_kernel(
    K_ptr,
    K_min_ptr,
    K_max_ptr,
    N_kv,
    D,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_ob,
    stride_om,
    stride_oh,
    stride_od,
    H_kv,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Compute per-block min/max key envelopes without full-tensor padding."""
    m_idx = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_kv
    h_idx = pid_bh % H_kv

    m_i64 = m_idx.to(tl.int64)
    b_i64 = b_idx.to(tl.int64)
    h_i64 = h_idx.to(tl.int64)

    offs_n = m_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n_i64 = offs_n.to(tl.int64)
    offs_d_i64 = offs_d.to(tl.int64)
    mask_d = offs_d < D
    mask_n = offs_n < N_kv
    mask = mask_n[:, None] & mask_d[None, :]

    k_base = K_ptr + b_i64 * stride_kb + h_i64 * stride_kh
    k_ptrs = k_base + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd
    k_vals = tl.load(k_ptrs, mask=mask, other=0.0).to(tl.float32)

    k_for_min = tl.where(mask, k_vals, float("inf"))
    k_for_max = tl.where(mask, k_vals, float("-inf"))

    k_min = tl.min(k_for_min, axis=0)
    k_max = tl.max(k_for_max, axis=0)

    out_off = b_i64 * stride_ob + m_i64 * stride_om + h_i64 * stride_oh + offs_d_i64 * stride_od
    tl.store(K_min_ptr + out_off, k_min.to(K_min_ptr.dtype.element_ty), mask=mask_d)
    tl.store(K_max_ptr + out_off, k_max.to(K_max_ptr.dtype.element_ty), mask=mask_d)


def compute_block_envelopes_triton(
    k: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-block [B, M_kv, H_kv, D] min/max key envelopes via Triton."""
    if not k.is_cuda:
        raise ValueError("compute_block_envelopes_triton requires a CUDA tensor.")
    bsz, n_kv, h_kv, d = k.shape
    m_kv = math.ceil(n_kv / block_size)

    k_min = torch.empty((bsz, m_kv, h_kv, d), device=k.device, dtype=k.dtype)
    k_max = torch.empty((bsz, m_kv, h_kv, d), device=k.device, dtype=k.dtype)

    block_d = max(16, triton.next_power_of_2(d))
    grid = (m_kv, bsz * h_kv)
    _block_envelopes_kernel[grid](
        k,
        k_min,
        k_max,
        n_kv,
        d,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        k_min.stride(0),
        k_min.stride(1),
        k_min.stride(2),
        k_min.stride(3),
        h_kv,
        BLOCK_N=block_size,
        BLOCK_D=block_d,
    )
    return k_min, k_max


@triton.jit
def _envelope_scores_kernel(
    Q_ptr,
    K_min_ptr,
    K_max_ptr,
    Out_ptr,
    N_q,
    M_kv,
    D,
    sm_scale,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_km,
    stride_kh,
    stride_kd,
    stride_ob,
    stride_oh,
    stride_on,
    stride_om,
    H_q,
    G,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """Compute upper-bound block scores <q+, k_max> + <q-, k_min> via Triton."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_bh = tl.program_id(2)

    b_idx = pid_bh // H_q
    h_q = pid_bh % H_q
    h_kv = h_q // G

    b_i64 = b_idx.to(tl.int64)
    hq_i64 = h_q.to(tl.int64)
    hkv_i64 = h_kv.to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, BLOCK_D)
    offs_m_i64 = offs_m.to(tl.int64)
    offs_k_i64 = offs_k.to(tl.int64)
    offs_d_i64 = offs_d.to(tl.int64)

    mask_m = offs_m < N_q
    mask_k = offs_k < M_kv
    mask_d = offs_d < D

    q_ptrs = (
        Q_ptr
        + b_i64 * stride_qb
        + hq_i64 * stride_qh
        + offs_m_i64[:, None] * stride_qn
        + offs_d_i64[None, :] * stride_qd
    )
    q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
    q_pos = tl.maximum(q_tile, 0.0).to(q_tile.dtype)
    q_neg = tl.minimum(q_tile, 0.0).to(q_tile.dtype)

    k_base_off = b_i64 * stride_kb + hkv_i64 * stride_kh
    k_ptrs_off = offs_k_i64[:, None] * stride_km + offs_d_i64[None, :] * stride_kd
    mask_kd = mask_k[:, None] & mask_d[None, :]

    k_max_tile = tl.load(K_max_ptr + k_base_off + k_ptrs_off, mask=mask_kd, other=0.0)
    k_min_tile = tl.load(K_min_ptr + k_base_off + k_ptrs_off, mask=mask_kd, other=0.0)

    acc = (
        tl.dot(q_pos, tl.trans(k_max_tile), input_precision=DOT_PRECISION)
        + tl.dot(q_neg, tl.trans(k_min_tile), input_precision=DOT_PRECISION)
    ) * sm_scale

    out_ptrs = (
        Out_ptr
        + b_i64 * stride_ob
        + hq_i64 * stride_oh
        + offs_m_i64[:, None] * stride_on
        + offs_k_i64[None, :] * stride_om
    )
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_k[None, :])


def envelope_block_scores_triton(
    q: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Compute [B, H_q, N_q, M_kv] float32 upper-bound block scores via Triton."""
    if not (q.is_cuda and k_min.is_cuda and k_max.is_cuda):
        raise ValueError("envelope_block_scores_triton requires CUDA tensors.")
    if k_min.dtype != q.dtype or k_max.dtype != q.dtype:
        k_min = k_min.to(q.dtype)
        k_max = k_max.to(q.dtype)

    bsz, n_q, h_q, d = q.shape
    m_kv, h_kv = k_min.shape[1], k_min.shape[2]
    g = h_q // h_kv
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)

    out = torch.empty((bsz, h_q, n_q, m_kv), device=q.device, dtype=torch.float32)

    if q.dtype == torch.float32 and d > 64:
        block_m = 16 if n_q <= 16 else 32
        block_k = 16 if m_kv <= 16 else 32
        num_stages = 1
    else:
        block_m = 16 if n_q <= 16 else 64
        block_k = 16 if m_kv <= 16 else 64
        num_stages = 1 if q.dtype == torch.float32 else 2
    block_d = max(16, triton.next_power_of_2(d))
    dot_precision = "ieee" if q.dtype == torch.float32 else "tf32"

    grid = (triton.cdiv(n_q, block_m), triton.cdiv(m_kv, block_k), bsz * h_q)
    _envelope_scores_kernel[grid](
        q,
        k_min,
        k_max,
        out,
        n_q,
        m_kv,
        d,
        scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k_min.stride(0),
        k_min.stride(1),
        k_min.stride(2),
        k_min.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        h_q,
        g,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        DOT_PRECISION=dot_precision,
        num_stages=num_stages,
    )
    return out
