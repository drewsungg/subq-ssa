"""Triton forward kernels for GQA-aligned block-sparse prefill and decode."""

from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def select_decode_num_splits(
    device: torch.device,
    bsz: int,
    h_kv: int,
    k_tot: int,
) -> int:
    """Scale Split-KV decode CTAs with GPU SM count (e.g. 16-32 on H100 vs 4-16 on Spark)."""
    if k_tot <= 8:
        return 1
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    max_useful = max(1, k_tot // 4)
    target = max(4, sm_count // max(1, bsz * h_kv))
    return max(1, min(32, max_useful, target))


def select_fwd_tile_config(
    device: torch.device,
    q_dtype: torch.dtype,
    block_size: int,
    q_block_size: int,
    head_dim: int,
) -> tuple[int, int, int]:
    """Select an SRAM-safe (BLOCK_M, num_stages, num_warps) for Ada/Hopper/Blackwell GPUs."""
    props = torch.cuda.get_device_properties(device)
    smem_limit = int(
        getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    )
    budget = int(smem_limit * 0.88)
    block_d = max(16, triton.next_power_of_2(head_dim))
    elem_bytes = q_dtype.itemsize

    candidates = [
        (128, 3, 8),
        (128, 2, 8),
        (64, 4, 8),
        (64, 4, 4),
        (64, 3, 8),
        (64, 3, 4),
        (64, 2, 4),
        (32, 2, 4),
        (32, 1, 4),
        (16, 2, 4),
        (16, 1, 4),
        (16, 1, 2),
    ]
    for bm, stages, warps in candidates:
        if q_block_size >= 16 and (bm > q_block_size or q_block_size % bm != 0):
            continue
        sram_bytes = elem_bytes * block_d * (bm + 2 * stages * block_size)
        if sram_bytes <= budget:
            return bm, stages, warps
    return 16, 1, 2


_PREFILL_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_M": 128}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 128}, num_stages=2, num_warps=8),
    triton.Config({"BLOCK_M": 64}, num_stages=4, num_warps=8),
    triton.Config({"BLOCK_M": 64}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 64}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 64}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 64}, num_stages=2, num_warps=4),
    triton.Config({"BLOCK_M": 64}, num_stages=1, num_warps=4),
    triton.Config({"BLOCK_M": 32}, num_stages=2, num_warps=4),
    triton.Config({"BLOCK_M": 32}, num_stages=1, num_warps=4),
    triton.Config({"BLOCK_M": 16}, num_stages=2, num_warps=4),
    triton.Config({"BLOCK_M": 16}, num_stages=1, num_warps=4),
]


def _should_autotune(props) -> bool:
    """Default to full Triton autotuning on Hopper (sm_90); opt-in via SUBQ_SSA_AUTOTUNE=1 elsewhere."""
    env = os.environ.get("SUBQ_SSA_AUTOTUNE")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "on")
    return int(props.major) == 9


def _prune_prefill_configs(configs, named_args, **kwargs):
    """Prune prefill autotune configs by Q_BLOCK_SIZE divisibility and GPU SMEM budget."""
    all_args = {**named_args, **kwargs}
    q_tensor = all_args["Q_ptr"]
    qb = int(all_args["Q_BLOCK_SIZE"])
    bn = int(all_args["BLOCK_N"])
    bd = int(all_args["BLOCK_D"])
    is_quant = bool(all_args.get("IS_FP8", False)) or int(all_args.get("QUANT_MODE", 0)) != 0

    props = torch.cuda.get_device_properties(q_tensor.device)
    smem_limit = int(
        getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    )
    budget = int(smem_limit * (0.80 if is_quant else 0.85))
    elem_bytes = q_tensor.element_size()

    pruned = []
    for cfg in configs:
        bm = int(cfg.kwargs["BLOCK_M"])
        stages = int(cfg.num_stages)
        if qb >= 16 and (bm > qb or qb % bm != 0):
            continue
        if is_quant and bd > 128 and stages > 1:
            continue
        if is_quant:
            # Account for fp32 q_tile_f32 / k_tile_f32 TF32 dot operands
            sram_bytes = max(elem_bytes, 4) * bd * (bm + stages * bn) + elem_bytes * bd * stages * bn
        else:
            sram_bytes = elem_bytes * bd * (bm + 2 * stages * bn)
        if sram_bytes <= budget:
            pruned.append(cfg)

    if not pruned:
        return [triton.Config({"BLOCK_M": 16}, num_stages=1, num_warps=2)]
    if _should_autotune(props):
        return pruned
    return pruned[:1]


@triton.autotune(
    configs=_PREFILL_AUTOTUNE_CONFIGS,
    key=["D", "BLOCK_N", "Q_BLOCK_SIZE", "DOT_PRECISION"],
    prune_configs_by={"early_config_prune": _prune_prefill_configs},
)
@triton.jit
def _ssa_prefill_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    BlockIdx_ptr,
    NValid_ptr,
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
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_ob,
    stride_on,
    stride_oh,
    stride_od,
    stride_lb,
    stride_lh,
    stride_ln,
    stride_ib,
    stride_ih,
    stride_im,
    stride_ik,
    stride_nb,
    stride_nh,
    stride_nm,
    H_q,
    G,
    Q_BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """Block-pointer sparse FlashAttention-2 prefill kernel."""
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

    q_ptrs = (
        Q_ptr
        + b_i64 * stride_qb
        + hq_i64 * stride_qh
        + offs_m_i64[:, None] * stride_qn
        + offs_d_i64[None, :] * stride_qd
    )
    q_tile = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    n_valid = tl.load(
        NValid_ptr + b_i64 * stride_nb + hkv_i64 * stride_nh + route_m_i64 * stride_nm
    )
    idx_base = BlockIdx_ptr + b_i64 * stride_ib + hkv_i64 * stride_ih + route_m_i64 * stride_im

    k_base = K_ptr + b_i64 * stride_kb + hkv_i64 * stride_kh
    v_base = V_ptr + b_i64 * stride_vb + hkv_i64 * stride_vh

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    offs_n_local = tl.arange(0, BLOCK_N)
    q_pos = q_offset + offs_m

    for step in range(0, n_valid):
        step_i64 = step.to(tl.int64)
        blk_id = tl.load(idx_base + step_i64 * stride_ik)
        offs_n = blk_id * BLOCK_N + offs_n_local
        offs_n_i64 = offs_n.to(tl.int64)
        mask_kv = (offs_n[:, None] < N_kv) & mask_d[None, :]

        k_tile = tl.load(
            k_base + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd,
            mask=mask_kv,
            other=0.0,
        )
        v_tile = tl.load(
            v_base + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd,
            mask=mask_kv,
            other=0.0,
        )

        qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=DOT_PRECISION) * sm_scale_log2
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
            p.to(V_ptr.dtype.element_ty), v_tile, input_precision=DOT_PRECISION
        )
        m_i = m_new

    valid_row = l_i > 0.0
    safe_l = tl.where(valid_row, l_i, 1.0)
    out_tile = tl.where(valid_row[:, None], acc / safe_l[:, None], 0.0)
    lse_tile = tl.where(
        valid_row, (m_i + tl.math.log2(safe_l)) * 0.6931471805599453, float("-inf")
    )

    o_ptrs = (
        O_ptr
        + b_i64 * stride_ob
        + hq_i64 * stride_oh
        + offs_m_i64[:, None] * stride_on
        + offs_d_i64[None, :] * stride_od
    )
    tl.store(
        o_ptrs,
        out_tile.to(O_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_d[None, :],
    )

    lse_ptrs = LSE_ptr + b_i64 * stride_lb + hq_i64 * stride_lh + offs_m_i64 * stride_ln
    tl.store(lse_ptrs, lse_tile, mask=mask_m)


@triton.jit
def _ssa_decode_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    BlockIdx_ptr,
    NValid_ptr,
    OPartial_ptr,
    LSEPartial_ptr,
    N_kv,
    D,
    q_offset,
    sm_scale_log2,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_os,
    stride_od,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_ib,
    stride_ih,
    stride_ik,
    stride_nb,
    stride_nh,
    H_kv,
    G,
    NUM_SPLITS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """GQA-packed Split-KV sparse decode kernel (N_q == 1)."""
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
    q_ptrs = (
        Q_ptr
        + b_i64 * stride_qb
        + h_q_offs_i64[:, None] * stride_qh
        + offs_d_i64[None, :] * stride_qd
    )
    q_tile = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0)

    n_valid = tl.load(NValid_ptr + b_i64 * stride_nb + hkv_i64 * stride_nh)
    per_split = (n_valid + NUM_SPLITS - 1) // NUM_SPLITS
    step_start = split_id * per_split
    step_end = tl.minimum(n_valid, step_start + per_split)

    idx_base = BlockIdx_ptr + b_i64 * stride_ib + hkv_i64 * stride_ih
    k_base = K_ptr + b_i64 * stride_kb + hkv_i64 * stride_kh
    v_base = V_ptr + b_i64 * stride_vb + hkv_i64 * stride_vh

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    offs_n_local = tl.arange(0, BLOCK_N)
    for step in range(step_start, step_end):
        step_i64 = step.to(tl.int64)
        blk_id = tl.load(idx_base + step_i64 * stride_ik)
        offs_n = blk_id * BLOCK_N + offs_n_local
        offs_n_i64 = offs_n.to(tl.int64)
        mask_kv = (offs_n[:, None] < N_kv) & mask_d[None, :]

        k_tile = tl.load(
            k_base + offs_n_i64[:, None] * stride_kn + offs_d_i64[None, :] * stride_kd,
            mask=mask_kv,
            other=0.0,
        )
        v_tile = tl.load(
            v_base + offs_n_i64[:, None] * stride_vn + offs_d_i64[None, :] * stride_vd,
            mask=mask_kv,
            other=0.0,
        )

        qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=DOT_PRECISION) * sm_scale_log2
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
            p.to(V_ptr.dtype.element_ty), v_tile, input_precision=DOT_PRECISION
        )
        m_i = m_new

    valid_row = l_i > 0.0
    safe_l = tl.where(valid_row, l_i, 1.0)
    out_tile = tl.where(valid_row[:, None], acc / safe_l[:, None], 0.0)
    lse_tile = tl.where(
        valid_row, (m_i + tl.math.log2(safe_l)) * 0.6931471805599453, float("-inf")
    )

    o_ptrs = (
        OPartial_ptr
        + b_i64 * stride_ob
        + h_q_offs_i64[:, None] * stride_oh
        + split_i64 * stride_os
        + offs_d_i64[None, :] * stride_od
    )
    tl.store(o_ptrs, out_tile, mask=mask_g[:, None] & mask_d[None, :])

    lse_ptrs = (
        LSEPartial_ptr
        + b_i64 * stride_lb
        + h_q_offs_i64 * stride_lh
        + split_i64 * stride_ls
    )
    tl.store(lse_ptrs, lse_tile, mask=mask_g)


def _ssa_prefill_fwd_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_size: int,
    sm_scale: float,
    causal: bool,
    q_offset: int,
    q_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, n_q, h_q, d = q.shape
    n_kv, h_kv = k.shape[1], k.shape[2]
    g = h_q // h_kv

    n_valid = (block_indices >= 0).sum(dim=-1).to(torch.int32).contiguous()
    out = torch.empty_like(q)
    lse = torch.empty((bsz, h_q, n_q), device=q.device, dtype=torch.float32)

    block_d = max(16, triton.next_power_of_2(d))
    dot_precision = "ieee" if q.dtype == torch.float32 else "tf32"

    grid = lambda meta: (triton.cdiv(n_q, meta["BLOCK_M"]), bsz * h_q)
    _ssa_prefill_fwd_kernel[grid](
        q,
        k,
        v,
        block_indices,
        n_valid,
        out,
        lse,
        n_q,
        n_kv,
        d,
        q_offset,
        sm_scale * _LOG2E,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        block_indices.stride(0),
        block_indices.stride(1),
        block_indices.stride(2),
        block_indices.stride(3),
        n_valid.stride(0),
        n_valid.stride(1),
        n_valid.stride(2),
        h_q,
        g,
        Q_BLOCK_SIZE=q_block_size,
        BLOCK_N=block_size,
        BLOCK_D=block_d,
        CAUSAL=causal,
        DOT_PRECISION=dot_precision,
    )
    return out, lse


def _ssa_decode_fwd_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_size: int,
    sm_scale: float,
    causal: bool,
    q_offset: int,
    decode_num_splits: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, _, h_q, d = q.shape
    n_kv, h_kv = k.shape[1], k.shape[2]
    g = h_q // h_kv
    k_tot = block_indices.shape[-1]

    num_splits = (
        select_decode_num_splits(q.device, bsz, h_kv, k_tot)
        if decode_num_splits is None
        else decode_num_splits
    )
    idx_1 = block_indices[:, :, 0, :].contiguous()          # [B, H_kv, K_tot]
    n_valid = (idx_1 >= 0).sum(dim=-1).to(torch.int32).contiguous()  # [B, H_kv]

    q_1 = q[:, 0, :, :].contiguous()                       # [B, H_q, D]
    o_part = torch.empty((bsz, h_q, num_splits, d), device=q.device, dtype=torch.float32)
    lse_part = torch.empty((bsz, h_q, num_splits), device=q.device, dtype=torch.float32)

    block_g = max(16, triton.next_power_of_2(g))
    block_d = max(16, triton.next_power_of_2(d))
    dot_precision = "ieee" if q.dtype == torch.float32 else "tf32"

    grid = (num_splits, bsz * h_kv)
    _ssa_decode_fwd_kernel[grid](
        q_1,
        k,
        v,
        idx_1,
        n_valid,
        o_part,
        lse_part,
        n_kv,
        d,
        q_offset,
        sm_scale * _LOG2E,
        q_1.stride(0),
        q_1.stride(1),
        q_1.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        o_part.stride(3),
        lse_part.stride(0),
        lse_part.stride(1),
        lse_part.stride(2),
        idx_1.stride(0),
        idx_1.stride(1),
        idx_1.stride(2),
        n_valid.stride(0),
        n_valid.stride(1),
        h_kv,
        g,
        NUM_SPLITS=num_splits,
        BLOCK_G=block_g,
        BLOCK_N=block_size,
        BLOCK_D=block_d,
        CAUSAL=causal,
        DOT_PRECISION=dot_precision,
        num_stages=1 if q.dtype == torch.float32 else 2,
        num_warps=4,
    )

    if num_splits == 1:
        return o_part[:, :, 0, :].unsqueeze(1).to(q.dtype), lse_part[:, :, 0].unsqueeze(-1)

    valid_split = torch.isfinite(lse_part)
    any_valid = valid_split.any(dim=-1, keepdim=True)
    max_lse = torch.where(valid_split, lse_part, float("-inf")).amax(dim=-1, keepdim=True)
    safe_max = torch.where(any_valid, max_lse, 0.0)
    weights = torch.where(valid_split, torch.exp(lse_part - safe_max), 0.0)
    sum_w = weights.sum(dim=-1, keepdim=True)
    safe_sum_w = torch.where(any_valid, sum_w, 1.0)

    out = (o_part * weights.unsqueeze(-1)).sum(dim=2) / safe_sum_w
    lse = torch.where(any_valid, safe_max + torch.log(safe_sum_w), float("-inf"))
    return out.unsqueeze(1).to(q.dtype), lse


def ssa_sparse_attention_fwd_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_size: int,
    sm_scale: float | None = None,
    causal: bool = True,
    q_offset: int = 0,
    q_block_size: int | None = None,
    return_lse: bool = False,
    decode_num_splits: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Triton forward pass for GQA-aligned block-sparse attention (prefill & decode).

    Contract: `block_indices` has shape [B, H_kv, M_q, K_tot] with unique,
    ascending valid logical KV block IDs followed by trailing `-1` sentinels.
    """
    if not (q.is_cuda and k.is_cuda and v.is_cuda and block_indices.is_cuda):
        raise ValueError("ssa_sparse_attention_fwd_triton requires CUDA tensors.")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        k = k.to(q.dtype)
        v = v.to(q.dtype)
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    n_q, d = q.shape[1], q.shape[3]
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)
    qb = (1 if n_q == 1 else block_size) if q_block_size is None else q_block_size

    if n_q == 1:
        out, lse = _ssa_decode_fwd_triton(
            q, k, v, block_indices, block_size, scale, causal, q_offset, decode_num_splits
        )
    else:
        out, lse = _ssa_prefill_fwd_triton(
            q, k, v, block_indices, block_size, scale, causal, q_offset, qb
        )

    if return_lse:
        return out, lse
    return out
