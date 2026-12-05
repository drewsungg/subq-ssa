"""Triton kernels for content-dependent block envelopes and upper-bound scoring."""

from __future__ import annotations

import math
import os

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


_BOX_GQA_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_K": 128}, num_stages=1, num_warps=8),
    triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_stages=1, num_warps=8),
    triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_stages=1, num_warps=4),
    triton.Config({"BLOCK_M": 32, "BLOCK_K": 64}, num_stages=2, num_warps=4),
    triton.Config({"BLOCK_M": 32, "BLOCK_K": 64}, num_stages=1, num_warps=4),
    triton.Config({"BLOCK_M": 32, "BLOCK_K": 32}, num_stages=1, num_warps=4),
    triton.Config({"BLOCK_M": 16, "BLOCK_K": 32}, num_stages=1, num_warps=4),
    triton.Config({"BLOCK_M": 16, "BLOCK_K": 16}, num_stages=1, num_warps=4),
]


def _should_autotune(props) -> bool:
    """Default to full Triton autotuning on Hopper (sm_90); opt-in via SUBQ_SSA_AUTOTUNE=1 elsewhere."""
    env = os.environ.get("SUBQ_SSA_AUTOTUNE")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "on")
    return int(props.major) == 9


def _prune_box_gqa_configs(configs, named_args, **kwargs):
    """Prune box-envelope GQA autotune configs by exact 4-quadrant SMEM footprint."""
    all_args = {**named_args, **kwargs}
    q_tensor = all_args["Q_min_ptr"]
    bd = int(all_args["BLOCK_D"])
    props = torch.cuda.get_device_properties(q_tensor.device)
    smem_limit = int(
        getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    )
    budget = int(smem_limit * 0.97)
    elem_bytes = q_tensor.element_size()

    pruned = []
    for cfg in configs:
        bm = int(cfg.kwargs["BLOCK_M"])
        bk = int(cfg.kwargs["BLOCK_K"])
        stages = int(cfg.num_stages)
        # 4 clamped quadrants across Q and K tiles
        sram_bytes = elem_bytes * bd * (bm + bk) * 4 * max(1, stages)
        if sram_bytes <= budget:
            pruned.append(cfg)
    if not pruned:
        return [triton.Config({"BLOCK_M": 16, "BLOCK_K": 16}, num_stages=1, num_warps=4)]
    if _should_autotune(props):
        return pruned
    return pruned[:1]


@triton.autotune(
    configs=_BOX_GQA_AUTOTUNE_CONFIGS,
    key=["D", "G", "DOT_PRECISION"],
    prune_configs_by={"early_config_prune": _prune_box_gqa_configs},
)
@triton.jit
def _box_envelope_gqa_scores_kernel(
    Q_min_ptr,
    Q_max_ptr,
    K_min_ptr,
    K_max_ptr,
    Out_ptr,
    M_q,
    M_kv,
    D,
    sm_scale,
    stride_qb,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_km,
    stride_kh,
    stride_kd,
    stride_ob,
    stride_oh,
    stride_om,
    stride_ok,
    H_kv,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """Fused GQA-max 4-quadrant box-envelope block scores [B, H_kv, M_q, M_kv]."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_bh = tl.program_id(2)

    b_idx = pid_bh // H_kv
    h_kv = pid_bh % H_kv
    b_i64 = b_idx.to(tl.int64)
    hkv_i64 = h_kv.to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, BLOCK_D)
    offs_m_i64 = offs_m.to(tl.int64)
    offs_k_i64 = offs_k.to(tl.int64)
    offs_d_i64 = offs_d.to(tl.int64)

    mask_m = offs_m < M_q
    mask_k = offs_k < M_kv
    mask_d = offs_d < D
    mask_kd = mask_k[:, None] & mask_d[None, :]
    mask_md = mask_m[:, None] & mask_d[None, :]

    dt = Q_min_ptr.dtype.element_ty
    k_base = b_i64 * stride_kb + hkv_i64 * stride_kh
    k_ptrs_off = offs_k_i64[:, None] * stride_km + offs_d_i64[None, :] * stride_kd
    k_min_tile = tl.load(K_min_ptr + k_base + k_ptrs_off, mask=mask_kd, other=0.0)
    k_max_tile = tl.load(K_max_ptr + k_base + k_ptrs_off, mask=mask_kd, other=0.0)

    kp_max = tl.maximum(k_max_tile, 0.0).to(dt)
    kn_min = tl.minimum(k_min_tile, 0.0).to(dt)
    kp_min = tl.maximum(k_min_tile, 0.0).to(dt)
    kn_max = tl.minimum(k_max_tile, 0.0).to(dt)

    best = tl.full([BLOCK_M, BLOCK_K], float("-inf"), dtype=tl.float32)
    q_m_off = b_i64 * stride_qb + offs_m_i64[:, None] * stride_qm + offs_d_i64[None, :] * stride_qd

    for g_i in range(0, G):
        hq_i64 = (h_kv * G + g_i).to(tl.int64)
        q_ptrs = q_m_off + hq_i64 * stride_qh
        q_min_tile = tl.load(Q_min_ptr + q_ptrs, mask=mask_md, other=0.0)
        q_max_tile = tl.load(Q_max_ptr + q_ptrs, mask=mask_md, other=0.0)

        qp_max = tl.maximum(q_max_tile, 0.0).to(dt)
        qn_min = tl.minimum(q_min_tile, 0.0).to(dt)
        qp_min = tl.maximum(q_min_tile, 0.0).to(dt)
        qn_max = tl.minimum(q_max_tile, 0.0).to(dt)

        acc = tl.dot(qp_max, tl.trans(kp_max), input_precision=DOT_PRECISION)
        acc += tl.dot(qn_min, tl.trans(kn_min), input_precision=DOT_PRECISION)
        acc += tl.dot(qp_min, tl.trans(kn_max), input_precision=DOT_PRECISION)
        acc += tl.dot(qn_max, tl.trans(kp_min), input_precision=DOT_PRECISION)
        best = tl.maximum(best, acc)

    out_ptrs = (
        Out_ptr
        + b_i64 * stride_ob
        + hkv_i64 * stride_oh
        + offs_m_i64[:, None] * stride_om
        + offs_k_i64[None, :] * stride_ok
    )
    tl.store(out_ptrs, best * sm_scale, mask=mask_m[:, None] & mask_k[None, :])


def box_envelope_block_scores_gqa_triton(
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Compute fused GQA-max [B, H_kv, M_q, M_kv] float32 box-envelope scores via Triton."""
    if not (q_min.is_cuda and q_max.is_cuda and k_min.is_cuda and k_max.is_cuda):
        raise ValueError("box_envelope_block_scores_gqa_triton requires CUDA tensors.")
    dt = q_min.dtype
    if q_max.dtype != dt:
        q_max = q_max.to(dt)
    if k_min.dtype != dt:
        k_min = k_min.to(dt)
    if k_max.dtype != dt:
        k_max = k_max.to(dt)

    bsz, m_q, h_q, d = q_min.shape
    m_kv, h_kv = k_min.shape[1], k_min.shape[2]
    g = h_q // h_kv
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)

    if dt == torch.float32 and d > 128:
        from models.router import box_envelope_block_scores

        return (
            box_envelope_block_scores(q_min, q_max, k_min, k_max, sm_scale=scale)
            .view(bsz, h_kv, g, m_q, m_kv)
            .amax(dim=2)
            .float()
        )

    out = torch.empty((bsz, h_kv, m_q, m_kv), device=q_min.device, dtype=torch.float32)
    if m_q == 0 or m_kv == 0:
        return out

    block_d = max(16, triton.next_power_of_2(d))
    dot_precision = "ieee" if dt == torch.float32 else "tf32"

    grid = lambda meta: (triton.cdiv(m_q, meta["BLOCK_M"]), triton.cdiv(m_kv, meta["BLOCK_K"]), bsz * h_kv)
    _box_envelope_gqa_scores_kernel[grid](
        q_min,
        q_max,
        k_min,
        k_max,
        out,
        m_q,
        m_kv,
        d,
        scale,
        q_min.stride(0),
        q_min.stride(1),
        q_min.stride(2),
        q_min.stride(3),
        k_min.stride(0),
        k_min.stride(1),
        k_min.stride(2),
        k_min.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        h_kv,
        G=g,
        BLOCK_D=block_d,
        DOT_PRECISION=dot_precision,
    )
    return out


_BOX_SB_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_K": 64}, num_stages=2, num_warps=8),
    triton.Config({"BLOCK_K": 64}, num_stages=2, num_warps=4),
    triton.Config({"BLOCK_K": 64}, num_stages=1, num_warps=4),
    triton.Config({"BLOCK_K": 32}, num_stages=2, num_warps=4),
    triton.Config({"BLOCK_K": 32}, num_stages=1, num_warps=4),
    triton.Config({"BLOCK_K": 16}, num_stages=1, num_warps=4),
]


def _prune_box_sb_configs(configs, named_args, **kwargs):
    """Prune superblock-sparse fine-block routing configs by SMEM and blocks_per_sb."""
    all_args = {**named_args, **kwargs}
    q_tensor = all_args["Q_min_ptr"]
    bg = int(all_args["BLOCK_G"])
    bd = int(all_args["BLOCK_D"])
    bpsb = int(all_args["BLOCKS_PER_SB"])
    props = torch.cuda.get_device_properties(q_tensor.device)
    smem_limit = int(
        getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    )
    budget = int(smem_limit * 0.90)
    elem_bytes = q_tensor.element_size()
    max_bk = max(16, triton.next_power_of_2(bpsb))

    pruned = []
    for cfg in configs:
        bk = int(cfg.kwargs["BLOCK_K"])
        stages = int(cfg.num_stages)
        if bk > max_bk:
            continue
        sram_bytes = elem_bytes * bd * (bg + bk * max(1, stages)) * 4
        if sram_bytes <= budget:
            pruned.append(cfg)
    if not pruned:
        return [triton.Config({"BLOCK_K": 16}, num_stages=1, num_warps=4)]
    if _should_autotune(props):
        return pruned
    return pruned[:1]


@triton.autotune(
    configs=_BOX_SB_AUTOTUNE_CONFIGS,
    key=["D", "G", "BLOCKS_PER_SB", "DOT_PRECISION"],
    prune_configs_by={"early_config_prune": _prune_box_sb_configs},
)
@triton.jit
def _box_envelope_sparse_sb_gqa_kernel(
    Q_min_ptr,
    Q_max_ptr,
    K_min_ptr,
    K_max_ptr,
    TopSB_ptr,
    Out_ptr,
    M_kv,
    D,
    sm_scale,
    stride_qb,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_km,
    stride_kh,
    stride_kd,
    stride_tb,
    stride_th,
    stride_tm,
    stride_ts,
    stride_ob,
    stride_oh,
    stride_om,
    stride_oc,
    H_kv,
    G: tl.constexpr,
    BLOCKS_PER_SB: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """Score only the fine blocks inside top-K0 superblocks for each query tile."""
    m_idx = tl.program_id(0)
    s_idx = tl.program_id(1)
    pid_bh = tl.program_id(2)

    b_idx = pid_bh // H_kv
    h_kv = pid_bh % H_kv

    b_i64 = b_idx.to(tl.int64)
    m_i64 = m_idx.to(tl.int64)
    s_i64 = s_idx.to(tl.int64)
    hkv_i64 = h_kv.to(tl.int64)

    sb_id = tl.load(
        TopSB_ptr + b_i64 * stride_tb + hkv_i64 * stride_th + m_i64 * stride_tm + s_i64 * stride_ts
    ).to(tl.int64)

    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, BLOCK_D)
    mask_g = offs_g < G
    mask_d = offs_d < D
    mask_gd = mask_g[:, None] & mask_d[None, :]
    hq_offs_i64 = (h_kv * G + offs_g).to(tl.int64)
    offs_d_i64 = offs_d.to(tl.int64)

    dt = Q_min_ptr.dtype.element_ty
    q_ptrs = b_i64 * stride_qb + m_i64 * stride_qm + hq_offs_i64[:, None] * stride_qh + offs_d_i64[None, :] * stride_qd
    q_min_g = tl.load(Q_min_ptr + q_ptrs, mask=mask_gd, other=0.0)
    q_max_g = tl.load(Q_max_ptr + q_ptrs, mask=mask_gd, other=0.0)

    qp_max = tl.maximum(q_max_g, 0.0).to(dt)
    qn_min = tl.minimum(q_min_g, 0.0).to(dt)
    qp_min = tl.maximum(q_min_g, 0.0).to(dt)
    qn_max = tl.minimum(q_max_g, 0.0).to(dt)

    k_base = b_i64 * stride_kb + hkv_i64 * stride_kh
    out_base = Out_ptr + b_i64 * stride_ob + hkv_i64 * stride_oh + m_i64 * stride_om

    offs_k_local = tl.arange(0, BLOCK_K)
    for k_off in range(0, BLOCK_K * ((BLOCKS_PER_SB + BLOCK_K - 1) // BLOCK_K), BLOCK_K):
        loc_k = k_off + offs_k_local
        fine_k = sb_id * BLOCKS_PER_SB + loc_k.to(tl.int64)
        mask_k = (sb_id >= 0) & (loc_k < BLOCKS_PER_SB) & (fine_k < M_kv)
        safe_k = tl.where(mask_k, fine_k, 0)
        mask_kd = mask_k[:, None] & mask_d[None, :]

        k_ptrs = k_base + safe_k[:, None] * stride_km + offs_d_i64[None, :] * stride_kd
        k_min_tile = tl.load(K_min_ptr + k_ptrs, mask=mask_kd, other=0.0)
        k_max_tile = tl.load(K_max_ptr + k_ptrs, mask=mask_kd, other=0.0)

        kp_max = tl.maximum(k_max_tile, 0.0).to(dt)
        kn_min = tl.minimum(k_min_tile, 0.0).to(dt)
        kp_min = tl.maximum(k_min_tile, 0.0).to(dt)
        kn_max = tl.minimum(k_max_tile, 0.0).to(dt)

        acc = tl.dot(qp_max, tl.trans(kp_max), input_precision=DOT_PRECISION)
        acc += tl.dot(qn_min, tl.trans(kn_min), input_precision=DOT_PRECISION)
        acc += tl.dot(qp_min, tl.trans(kn_max), input_precision=DOT_PRECISION)
        acc += tl.dot(qn_max, tl.trans(kp_min), input_precision=DOT_PRECISION)

        acc = tl.where(mask_g[:, None], acc, float("-inf"))
        scores_k = tl.max(acc, axis=0) * sm_scale
        scores_k = tl.where(mask_k, scores_k, float("-inf"))

        out_c = (s_i64 * BLOCKS_PER_SB + loc_k.to(tl.int64)) * stride_oc
        tl.store(out_base + out_c, scores_k, mask=loc_k < BLOCKS_PER_SB)


def box_envelope_superblock_fine_gqa_triton(
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    top_sb: torch.Tensor,
    blocks_per_sb: int,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Compute [B, H_kv, M_q, K0 * blocks_per_sb] float32 scores only for `top_sb` fine blocks."""
    if not (q_min.is_cuda and q_max.is_cuda and k_min.is_cuda and k_max.is_cuda and top_sb.is_cuda):
        raise ValueError("box_envelope_superblock_fine_gqa_triton requires CUDA tensors.")
    dt = q_min.dtype
    if q_max.dtype != dt:
        q_max = q_max.to(dt)
    if k_min.dtype != dt:
        k_min = k_min.to(dt)
    if k_max.dtype != dt:
        k_max = k_max.to(dt)

    bsz, m_q, h_q, d = q_min.shape
    m_kv, h_kv = k_min.shape[1], k_min.shape[2]
    k0 = top_sb.shape[-1]
    g = h_q // h_kv
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)

    if dt == torch.float32 and d > 128:
        from models.router import box_envelope_block_scores

        full = (
            box_envelope_block_scores(q_min, q_max, k_min, k_max, sm_scale=scale)
            .view(bsz, h_kv, g, m_q, m_kv)
            .amax(dim=2)
            .float()
        )
        sb_valid = top_sb >= 0
        cand_ids = (
            top_sb.clamp_min(0).long().unsqueeze(-1) * blocks_per_sb
            + torch.arange(blocks_per_sb, device=q_min.device).view(1, 1, 1, 1, blocks_per_sb)
        )
        in_bounds = sb_valid.unsqueeze(-1) & (cand_ids < m_kv)
        scores = full.gather(3, cand_ids.clamp_max(max(0, m_kv - 1)).reshape(bsz, h_kv, m_q, -1))
        return scores.masked_fill(~in_bounds.reshape(bsz, h_kv, m_q, -1), float("-inf"))

    out = torch.empty(
        (bsz, h_kv, m_q, k0 * blocks_per_sb), device=q_min.device, dtype=torch.float32
    )
    if m_q == 0 or m_kv == 0 or k0 == 0:
        return out

    block_g = max(16, triton.next_power_of_2(g))
    block_d = max(16, triton.next_power_of_2(d))
    dot_precision = "ieee" if dt == torch.float32 else "tf32"

    grid = (m_q, k0, bsz * h_kv)
    _box_envelope_sparse_sb_gqa_kernel[grid](
        q_min,
        q_max,
        k_min,
        k_max,
        top_sb,
        out,
        m_kv,
        d,
        scale,
        q_min.stride(0),
        q_min.stride(1),
        q_min.stride(2),
        q_min.stride(3),
        k_min.stride(0),
        k_min.stride(1),
        k_min.stride(2),
        k_min.stride(3),
        top_sb.stride(0),
        top_sb.stride(1),
        top_sb.stride(2),
        top_sb.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        h_kv,
        G=g,
        BLOCKS_PER_SB=blocks_per_sb,
        BLOCK_G=block_g,
        BLOCK_D=block_d,
        DOT_PRECISION=dot_precision,
    )
    return out
