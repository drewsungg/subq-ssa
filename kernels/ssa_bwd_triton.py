"""Atomic-free 3-stage Triton backward kernels for GQA-aligned block-sparse attention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class InvertedCSRWorklist:
    """GPU inverted-CSR edge list and split-degree hub worklist."""

    qblk_list: torch.Tensor       # [E], int32
    work_flat_kv: torch.Tensor    # [W], int32 (bh_kv * m_kv + kv_blk)
    work_start: torch.Tensor      # [W], int32
    work_end: torch.Tensor        # [W], int32
    work_is_hub: torch.Tensor     # [W], bool
    work_hub_slot: torch.Tensor   # [W], int32 (-1 if direct, else slot in [0, num_hub_work))
    hub_flat_kv: torch.Tensor     # [H_hub], int32
    hub_part_start: torch.Tensor  # [H_hub], int32
    hub_part_end: torch.Tensor    # [H_hub], int32
    num_hub_work: int


def select_bwd_dq_tile_config(
    device: torch.device,
    dtype: torch.dtype,
    block_size: int,
    q_block_size: int,
    head_dim: int,
) -> tuple[int, int, int, int]:
    """Select SRAM-safe (BLOCK_M, SUB_N, num_stages, num_warps) for bwd_dq."""
    props = torch.cuda.get_device_properties(device)
    smem_limit = int(
        getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    )
    budget = int(smem_limit * 0.85)
    block_d = max(16, triton.next_power_of_2(head_dim))
    elem_bytes = dtype.itemsize

    bm_choices = [bm for bm in (64, 32, 16) if bm <= q_block_size and q_block_size % bm == 0]
    if not bm_choices:
        bm_choices = [16]
    sn_choices = [sn for sn in (64, 32, 16) if sn <= block_size and block_size % sn == 0]
    if not sn_choices:
        sn_choices = [16]

    for bm in bm_choices:
        for sn in sn_choices:
            for stages in (2, 1):
                sram_bytes = elem_bytes * block_d * (2 * bm + 2 * stages * sn)
                if sram_bytes <= budget:
                    return bm, sn, stages, 4
    return 16, 16, 1, 2


def select_bwd_dkv_tile_config(
    device: torch.device,
    dtype: torch.dtype,
    block_size: int,
    q_block_size: int,
    head_dim: int,
) -> tuple[int, int, int, int]:
    """Select SRAM-safe (SUB_N, BLOCK_M, num_stages, num_warps) for bwd_dkv."""
    props = torch.cuda.get_device_properties(device)
    smem_limit = int(
        getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    )
    budget = int(smem_limit * 0.85)
    block_d = max(16, triton.next_power_of_2(head_dim))
    elem_bytes = dtype.itemsize

    sn_choices = [sn for sn in (64, 32, 16) if sn <= block_size and block_size % sn == 0]
    if not sn_choices:
        sn_choices = [16]
    bm_choices = [bm for bm in (64, 32, 16) if bm <= q_block_size and q_block_size % bm == 0]
    if not bm_choices:
        bm_choices = [16]

    for sn in sn_choices:
        for bm in bm_choices:
            for stages in (2, 1):
                sram_bytes = elem_bytes * block_d * (2 * sn + 2 * stages * bm)
                if sram_bytes <= budget:
                    return sn, bm, stages, 4
    return 16, 16, 1, 2


def build_inverted_csr_worklist(
    block_indices: torch.Tensor,
    m_kv: int,
    split_degree: int = 64,
) -> InvertedCSRWorklist:
    """Build GPU inverted-CSR edge list with split-degree hub partitioning."""
    bsz, h_kv, m_q, k_tot = block_indices.shape
    device = block_indices.device
    bh_total = bsz * h_kv

    flat_idx = block_indices.view(bh_total, m_q, k_tot)
    nz = (flat_idx >= 0).nonzero(as_tuple=False)
    if nz.numel() == 0:
        empty_i32 = torch.empty((0,), device=device, dtype=torch.int32)
        empty_b = torch.empty((0,), device=device, dtype=torch.bool)
        return InvertedCSRWorklist(
            qblk_list=empty_i32,
            work_flat_kv=empty_i32,
            work_start=empty_i32,
            work_end=empty_i32,
            work_is_hub=empty_b,
            work_hub_slot=empty_i32,
            hub_flat_kv=empty_i32,
            hub_part_start=empty_i32,
            hub_part_end=empty_i32,
            num_hub_work=0,
        )

    e_bh = nz[:, 0]
    e_mq = nz[:, 1]
    e_k = nz[:, 2]
    e_kv = flat_idx[e_bh, e_mq, e_k].long()

    flat_kv_edge = e_bh * m_kv + e_kv
    sort_key = flat_kv_edge * m_q + e_mq
    perm = torch.argsort(sort_key)

    sorted_flat_kv = flat_kv_edge[perm]
    qblk_list = e_mq[perm].to(torch.int32).contiguous()

    counts = torch.bincount(sorted_flat_kv, minlength=bh_total * m_kv)
    indptr = torch.zeros((bh_total * m_kv + 1,), device=device, dtype=torch.int64)
    indptr[1:] = counts.cumsum(0)

    active_kv = (counts > 0).nonzero(as_tuple=False).squeeze(-1)
    act_counts = counts[active_kv]
    act_starts = indptr[active_kv]
    act_splits = (act_counts + split_degree - 1) // split_degree

    num_active = active_kv.numel()
    work_act_id = torch.repeat_interleave(
        torch.arange(num_active, device=device, dtype=torch.int64), act_splits
    )
    act_split_offsets = torch.zeros((num_active + 1,), device=device, dtype=torch.int64)
    act_split_offsets[1:] = act_splits.cumsum(0)
    local_split = (
        torch.arange(work_act_id.numel(), device=device, dtype=torch.int64)
        - act_split_offsets[work_act_id]
    )

    work_flat_kv = active_kv[work_act_id].to(torch.int32).contiguous()
    w_base = act_starts[work_act_id]
    w_cap = w_base + act_counts[work_act_id]
    work_start = (w_base + local_split * split_degree).to(torch.int32).contiguous()
    work_end = torch.minimum(w_cap, w_base + (local_split + 1) * split_degree).to(
        torch.int32
    ).contiguous()

    work_is_hub = (act_splits[work_act_id] > 1).contiguous()
    num_hub_work = int(work_is_hub.sum().item())
    work_hub_slot = torch.full(
        (work_act_id.numel(),), -1, device=device, dtype=torch.int32
    )
    if num_hub_work > 0:
        work_hub_slot[work_is_hub] = torch.arange(
            num_hub_work, device=device, dtype=torch.int32
        )
        hub_mask_act = act_splits > 1
        hub_flat_kv = active_kv[hub_mask_act].to(torch.int32).contiguous()
        hub_splits = act_splits[hub_mask_act]
        hub_part_end = hub_splits.cumsum(0).to(torch.int32).contiguous()
        hub_part_start = (hub_part_end - hub_splits).to(torch.int32).contiguous()
    else:
        hub_flat_kv = torch.empty((0,), device=device, dtype=torch.int32)
        hub_part_start = torch.empty((0,), device=device, dtype=torch.int32)
        hub_part_end = torch.empty((0,), device=device, dtype=torch.int32)

    return InvertedCSRWorklist(
        qblk_list=qblk_list,
        work_flat_kv=work_flat_kv,
        work_start=work_start,
        work_end=work_end,
        work_is_hub=work_is_hub,
        work_hub_slot=work_hub_slot,
        hub_flat_kv=hub_flat_kv,
        hub_part_start=hub_part_start,
        hub_part_end=hub_part_end,
        num_hub_work=num_hub_work,
    )


@triton.jit
def _ssa_bwd_preprocess_kernel(
    O_ptr,
    DO_ptr,
    Delta_ptr,
    N_q,
    D,
    stride_ob,
    stride_on,
    stride_oh,
    stride_od,
    stride_dob,
    stride_don,
    stride_doh,
    stride_dod,
    stride_db,
    stride_dh,
    stride_dn,
    H_q,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Compute Delta[b, h_q, i] = sum_d(dO * O) in fp32."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_q
    h_q = pid_bh % H_q

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask = (offs_m[:, None] < N_q) & (offs_d[None, :] < D)

    o = tl.load(
        O_ptr + b_idx * stride_ob + h_q * stride_oh + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO_ptr + b_idx * stride_dob + h_q * stride_doh + offs_m[:, None] * stride_don + offs_d[None, :] * stride_dod,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    delta = tl.sum(o * do, axis=1)
    tl.store(
        Delta_ptr + b_idx * stride_db + h_q * stride_dh + offs_m * stride_dn,
        delta,
        mask=offs_m < N_q,
    )


@triton.jit
def _ssa_bwd_dq_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    DO_ptr,
    LSE_ptr,
    Delta_ptr,
    BlockIdx_ptr,
    NValid_ptr,
    DQ_ptr,
    N_q,
    N_kv,
    D,
    q_offset,
    sm_scale,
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
    stride_dob,
    stride_don,
    stride_doh,
    stride_dod,
    stride_lb,
    stride_lh,
    stride_ln,
    stride_db,
    stride_dh,
    stride_dn,
    stride_ib,
    stride_ih,
    stride_im,
    stride_ik,
    stride_nb,
    stride_nh,
    stride_nm,
    stride_dqb,
    stride_dqn,
    stride_dqh,
    stride_dqd,
    H_q,
    G,
    Q_BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUB_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """Atomic-free query-centric backward kernel computing dQ."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_q
    h_q = pid_bh % H_q
    h_kv = h_q // G

    q_start = pid_m * BLOCK_M
    route_m = q_start // Q_BLOCK_SIZE

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < N_q
    mask_d = offs_d < D
    mask_md = mask_m[:, None] & mask_d[None, :]

    q_tile = tl.load(
        Q_ptr + b_idx * stride_qb + h_q * stride_qh + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd,
        mask=mask_md,
        other=0.0,
    )
    do_tile = tl.load(
        DO_ptr + b_idx * stride_dob + h_q * stride_doh + offs_m[:, None] * stride_don + offs_d[None, :] * stride_dod,
        mask=mask_md,
        other=0.0,
    )
    lse_tile = tl.load(
        LSE_ptr + b_idx * stride_lb + h_q * stride_lh + offs_m * stride_ln,
        mask=mask_m,
        other=float("-inf"),
    )
    delta_tile = tl.load(
        Delta_ptr + b_idx * stride_db + h_q * stride_dh + offs_m * stride_dn,
        mask=mask_m,
        other=0.0,
    )

    valid_lse = lse_tile > -1e30
    lse_log2 = tl.where(valid_lse, lse_tile * 1.4426950408889634, 0.0)

    n_valid = tl.load(
        NValid_ptr + b_idx * stride_nb + h_kv * stride_nh + route_m * stride_nm
    )
    idx_base = BlockIdx_ptr + b_idx * stride_ib + h_kv * stride_ih + route_m * stride_im
    k_base = K_ptr + b_idx * stride_kb + h_kv * stride_kh
    v_base = V_ptr + b_idx * stride_vb + h_kv * stride_vh

    dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    q_pos = q_offset + offs_m
    NUM_SUB_N: tl.constexpr = BLOCK_N // SUB_N

    for step in range(0, n_valid):
        blk_id = tl.load(idx_base + step * stride_ik)
        for sub in range(0, NUM_SUB_N):
            offs_n = blk_id * BLOCK_N + sub * SUB_N + tl.arange(0, SUB_N)
            mask_kv = (offs_n[:, None] < N_kv) & mask_d[None, :]

            k_tile = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=mask_kv,
                other=0.0,
            )
            v_tile = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=mask_kv,
                other=0.0,
            )

            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=DOT_PRECISION) * sm_scale_log2
            mask_qk = mask_m[:, None] & (offs_n[None, :] < N_kv) & valid_lse[:, None]
            if CAUSAL:
                mask_qk = mask_qk & (offs_n[None, :] <= q_pos[:, None])

            p = tl.where(mask_qk, tl.math.exp2(qk - lse_log2[:, None]), 0.0)
            dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=DOT_PRECISION)
            ds = p * (dp - delta_tile[:, None])
            dq_acc += tl.dot(
                ds.to(K_ptr.dtype.element_ty), k_tile, input_precision=DOT_PRECISION
            )

    dq_acc *= sm_scale
    tl.store(
        DQ_ptr + b_idx * stride_dqb + h_q * stride_dqh + offs_m[:, None] * stride_dqn + offs_d[None, :] * stride_dqd,
        dq_acc.to(DQ_ptr.dtype.element_ty),
        mask=mask_md,
    )


@triton.jit
def _ssa_bwd_dkv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    DO_ptr,
    LSE_ptr,
    Delta_ptr,
    QBlkList_ptr,
    WorkFlatKV_ptr,
    WorkStart_ptr,
    WorkEnd_ptr,
    WorkIsHub_ptr,
    WorkHubSlot_ptr,
    DK_ptr,
    DV_ptr,
    DKPart_ptr,
    DVPart_ptr,
    N_q,
    N_kv,
    M_kv,
    D,
    q_offset,
    sm_scale,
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
    stride_dob,
    stride_don,
    stride_doh,
    stride_dod,
    stride_lb,
    stride_lh,
    stride_ln,
    stride_db,
    stride_dh,
    stride_dn,
    stride_dkb,
    stride_dkn,
    stride_dkh,
    stride_dkd,
    stride_dvb,
    stride_dvn,
    stride_dvh,
    stride_dvd,
    stride_ps,
    stride_pn,
    stride_pd,
    H_kv,
    G,
    Q_BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUB_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """Atomic-free inverted-CSR KV-centric backward kernel computing dK and dV."""
    work_id = tl.program_id(0)
    kv_sub = tl.program_id(1)

    flat_kv = tl.load(WorkFlatKV_ptr + work_id)
    bh_kv = flat_kv // M_kv
    kv_blk = flat_kv % M_kv
    b_idx = bh_kv // H_kv
    h_kv = bh_kv % H_kv

    w_start = tl.load(WorkStart_ptr + work_id)
    w_end = tl.load(WorkEnd_ptr + work_id)
    is_hub = tl.load(WorkIsHub_ptr + work_id)
    hub_slot = tl.load(WorkHubSlot_ptr + work_id)

    sub_offs_n = kv_sub * SUB_N + tl.arange(0, SUB_N)
    offs_n = kv_blk * BLOCK_N + sub_offs_n
    offs_d = tl.arange(0, BLOCK_D)
    mask_n = offs_n < N_kv
    mask_d = offs_d < D
    mask_nd = mask_n[:, None] & mask_d[None, :]

    k_tile = tl.load(
        K_ptr + b_idx * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        mask=mask_nd,
        other=0.0,
    )
    v_tile = tl.load(
        V_ptr + b_idx * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        mask=mask_nd,
        other=0.0,
    )

    dk_acc = tl.zeros([SUB_N, BLOCK_D], dtype=tl.float32)
    dv_acc = tl.zeros([SUB_N, BLOCK_D], dtype=tl.float32)

    NUM_Q_SUB: tl.constexpr = Q_BLOCK_SIZE // BLOCK_M if Q_BLOCK_SIZE >= BLOCK_M else 1

    for e_idx in range(w_start, w_end):
        q_blk = tl.load(QBlkList_ptr + e_idx)
        q_tile_start = q_blk * Q_BLOCK_SIZE
        q_tile_end = tl.minimum(N_q, q_tile_start + Q_BLOCK_SIZE)

        for g in range(0, G):
            h_q = h_kv * G + g
            for q_sub in range(0, NUM_Q_SUB):
                offs_m = q_tile_start + q_sub * BLOCK_M + tl.arange(0, BLOCK_M)
                mask_m = offs_m < q_tile_end
                mask_md = mask_m[:, None] & mask_d[None, :]

                q_tile = tl.load(
                    Q_ptr + b_idx * stride_qb + h_q * stride_qh + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd,
                    mask=mask_md,
                    other=0.0,
                )
                do_tile = tl.load(
                    DO_ptr + b_idx * stride_dob + h_q * stride_doh + offs_m[:, None] * stride_don + offs_d[None, :] * stride_dod,
                    mask=mask_md,
                    other=0.0,
                )
                lse_tile = tl.load(
                    LSE_ptr + b_idx * stride_lb + h_q * stride_lh + offs_m * stride_ln,
                    mask=mask_m,
                    other=float("-inf"),
                )
                delta_tile = tl.load(
                    Delta_ptr + b_idx * stride_db + h_q * stride_dh + offs_m * stride_dn,
                    mask=mask_m,
                    other=0.0,
                )

                valid_lse = lse_tile > -1e30
                lse_log2 = tl.where(valid_lse, lse_tile * 1.4426950408889634, 0.0)
                q_pos = q_offset + offs_m

                qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=DOT_PRECISION) * sm_scale_log2
                mask_qk = mask_m[:, None] & mask_n[None, :] & valid_lse[:, None]
                if CAUSAL:
                    mask_qk = mask_qk & (offs_n[None, :] <= q_pos[:, None])

                p = tl.where(mask_qk, tl.math.exp2(qk - lse_log2[:, None]), 0.0)
                dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=DOT_PRECISION)
                ds = p * (dp - delta_tile[:, None])

                dv_acc += tl.dot(
                    tl.trans(p.to(DO_ptr.dtype.element_ty)), do_tile, input_precision=DOT_PRECISION
                )
                dk_acc += tl.dot(
                    tl.trans(ds.to(Q_ptr.dtype.element_ty)), q_tile, input_precision=DOT_PRECISION
                )

    dk_acc *= sm_scale

    if is_hub:
        mask_part = (sub_offs_n[:, None] < BLOCK_N) & mask_d[None, :]
        tl.store(
            DKPart_ptr + hub_slot * stride_ps + sub_offs_n[:, None] * stride_pn + offs_d[None, :] * stride_pd,
            dk_acc,
            mask=mask_part,
        )
        tl.store(
            DVPart_ptr + hub_slot * stride_ps + sub_offs_n[:, None] * stride_pn + offs_d[None, :] * stride_pd,
            dv_acc,
            mask=mask_part,
        )
    else:
        tl.store(
            DK_ptr + b_idx * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
            dk_acc.to(DK_ptr.dtype.element_ty),
            mask=mask_nd,
        )
        tl.store(
            DV_ptr + b_idx * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
            dv_acc.to(DV_ptr.dtype.element_ty),
            mask=mask_nd,
        )


@triton.jit
def _reduce_hub_dkv_kernel(
    DKPart_ptr,
    DVPart_ptr,
    HubFlatKV_ptr,
    HubPartStart_ptr,
    HubPartEnd_ptr,
    DK_ptr,
    DV_ptr,
    N_kv,
    M_kv,
    D,
    stride_ps,
    stride_pn,
    stride_pd,
    stride_dkb,
    stride_dkn,
    stride_dkh,
    stride_dkd,
    stride_dvb,
    stride_dvn,
    stride_dvh,
    stride_dvd,
    H_kv,
    BLOCK_N: tl.constexpr,
    SUB_RED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Deterministically reduce split-degree hub partials into dK and dV."""
    hub_id = tl.program_id(0)
    flat_kv = tl.load(HubFlatKV_ptr + hub_id)
    bh_kv = flat_kv // M_kv
    kv_blk = flat_kv % M_kv
    b_idx = bh_kv // H_kv
    h_kv = bh_kv % H_kv

    p_start = tl.load(HubPartStart_ptr + hub_id)
    p_end = tl.load(HubPartEnd_ptr + hub_id)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    NUM_RED_SUB: tl.constexpr = BLOCK_N // SUB_RED
    for sub in range(0, NUM_RED_SUB):
        sub_offs_n = sub * SUB_RED + tl.arange(0, SUB_RED)
        offs_n = kv_blk * BLOCK_N + sub_offs_n
        mask_nd = (offs_n[:, None] < N_kv) & mask_d[None, :]
        mask_part = (sub_offs_n[:, None] < BLOCK_N) & mask_d[None, :]

        dk_sum = tl.zeros([SUB_RED, BLOCK_D], dtype=tl.float32)
        dv_sum = tl.zeros([SUB_RED, BLOCK_D], dtype=tl.float32)
        for slot in range(p_start, p_end):
            dk_sum += tl.load(
                DKPart_ptr + slot * stride_ps + sub_offs_n[:, None] * stride_pn + offs_d[None, :] * stride_pd,
                mask=mask_part,
                other=0.0,
            )
            dv_sum += tl.load(
                DVPart_ptr + slot * stride_ps + sub_offs_n[:, None] * stride_pn + offs_d[None, :] * stride_pd,
                mask=mask_part,
                other=0.0,
            )

        tl.store(
            DK_ptr + b_idx * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
            dk_sum.to(DK_ptr.dtype.element_ty),
            mask=mask_nd,
        )
        tl.store(
            DV_ptr + b_idx * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
            dv_sum.to(DV_ptr.dtype.element_ty),
            mask=mask_nd,
        )


def ssa_sparse_attention_bwd_triton(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    block_indices: torch.Tensor,
    block_size: int,
    sm_scale: float | None = None,
    causal: bool = True,
    q_offset: int = 0,
    q_block_size: int | None = None,
    split_degree: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (dQ, dK, dV) for GQA-aligned block-sparse attention via Triton."""
    if not (q.is_cuda and k.is_cuda and v.is_cuda and grad_out.is_cuda):
        raise ValueError("ssa_sparse_attention_bwd_triton requires CUDA tensors.")

    grad_out = grad_out.contiguous()
    out = out.contiguous()
    if k.dtype != q.dtype or v.dtype != q.dtype:
        k = k.to(q.dtype)
        v = v.to(q.dtype)
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    bsz, n_q, h_q, d = q.shape
    n_kv, h_kv = k.shape[1], k.shape[2]
    g = h_q // h_kv
    m_kv = math.ceil(n_kv / block_size)
    qb = (1 if n_q == 1 else block_size) if q_block_size is None else q_block_size
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)
    scale_log2 = scale * 1.4426950408889634

    block_d = max(16, triton.next_power_of_2(d))
    dot_precision = "ieee" if q.dtype == torch.float32 else "tf32"

    # Stage 1: Delta = rowsum(dO * O)
    delta = torch.empty((bsz, h_q, n_q), device=q.device, dtype=torch.float32)
    pre_bm = 64
    _ssa_bwd_preprocess_kernel[(triton.cdiv(n_q, pre_bm), bsz * h_q)](
        out,
        grad_out,
        delta,
        n_q,
        d,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        grad_out.stride(3),
        delta.stride(0),
        delta.stride(1),
        delta.stride(2),
        h_q,
        BLOCK_M=pre_bm,
        BLOCK_D=block_d,
    )

    # Stage 2: Query-centric atomic-free dQ
    dq = torch.empty_like(q)
    n_valid = (block_indices >= 0).sum(dim=-1).to(torch.int32).contiguous()
    dq_bm, dq_sn, dq_stages, dq_warps = select_bwd_dq_tile_config(
        q.device, q.dtype, block_size, qb, d
    )
    _ssa_bwd_dq_kernel[(triton.cdiv(n_q, dq_bm), bsz * h_q)](
        q,
        k,
        v,
        grad_out,
        lse,
        delta,
        block_indices,
        n_valid,
        dq,
        n_q,
        n_kv,
        d,
        q_offset,
        scale,
        scale_log2,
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
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        grad_out.stride(3),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        delta.stride(0),
        delta.stride(1),
        delta.stride(2),
        block_indices.stride(0),
        block_indices.stride(1),
        block_indices.stride(2),
        block_indices.stride(3),
        n_valid.stride(0),
        n_valid.stride(1),
        n_valid.stride(2),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dq.stride(3),
        h_q,
        g,
        Q_BLOCK_SIZE=qb,
        BLOCK_M=dq_bm,
        BLOCK_N=block_size,
        SUB_N=dq_sn,
        BLOCK_D=block_d,
        CAUSAL=causal,
        DOT_PRECISION=dot_precision,
        num_stages=dq_stages,
        num_warps=dq_warps,
    )

    # Stage 3: Inverted-CSR atomic-free dK & dV
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    wl = build_inverted_csr_worklist(block_indices, m_kv=m_kv, split_degree=split_degree)
    if wl.work_flat_kv.numel() == 0:
        return dq, dk, dv

    if wl.num_hub_work > 0:
        dk_part = torch.empty((wl.num_hub_work, block_size, d), device=q.device, dtype=torch.float32)
        dv_part = torch.empty((wl.num_hub_work, block_size, d), device=q.device, dtype=torch.float32)
    else:
        dk_part = torch.empty((1, block_size, d), device=q.device, dtype=torch.float32)
        dv_part = torch.empty((1, block_size, d), device=q.device, dtype=torch.float32)

    dkv_sn, dkv_bm, dkv_stages, dkv_warps = select_bwd_dkv_tile_config(
        q.device, q.dtype, block_size, qb, d
    )
    num_kv_sub = block_size // dkv_sn
    _ssa_bwd_dkv_kernel[(wl.work_flat_kv.numel(), num_kv_sub)](
        q,
        k,
        v,
        grad_out,
        lse,
        delta,
        wl.qblk_list,
        wl.work_flat_kv,
        wl.work_start,
        wl.work_end,
        wl.work_is_hub,
        wl.work_hub_slot,
        dk,
        dv,
        dk_part,
        dv_part,
        n_q,
        n_kv,
        m_kv,
        d,
        q_offset,
        scale,
        scale_log2,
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
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        grad_out.stride(3),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        delta.stride(0),
        delta.stride(1),
        delta.stride(2),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dk.stride(3),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        dv.stride(3),
        dk_part.stride(0),
        dk_part.stride(1),
        dk_part.stride(2),
        h_kv,
        g,
        Q_BLOCK_SIZE=qb,
        BLOCK_M=dkv_bm,
        BLOCK_N=block_size,
        SUB_N=dkv_sn,
        BLOCK_D=block_d,
        CAUSAL=causal,
        DOT_PRECISION=dot_precision,
        num_stages=dkv_stages,
        num_warps=dkv_warps,
    )

    if wl.hub_flat_kv.numel() > 0:
        sub_red = min(32, block_size)
        _reduce_hub_dkv_kernel[(wl.hub_flat_kv.numel(),)](
            dk_part,
            dv_part,
            wl.hub_flat_kv,
            wl.hub_part_start,
            wl.hub_part_end,
            dk,
            dv,
            n_kv,
            m_kv,
            d,
            dk_part.stride(0),
            dk_part.stride(1),
            dk_part.stride(2),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dk.stride(3),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            dv.stride(3),
            h_kv,
            BLOCK_N=block_size,
            SUB_RED=sub_red,
            BLOCK_D=block_d,
        )

    return dq, dk, dv
