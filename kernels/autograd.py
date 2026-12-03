"""PyTorch autograd integration for Triton GQA-aligned block-sparse attention."""

from __future__ import annotations

import math

import torch

from .ssa_bwd_triton import ssa_sparse_attention_bwd_triton
from .ssa_fwd_triton import ssa_sparse_attention_fwd_triton


class SSASparseAttentionFn(torch.autograd.Function):
    """Differentiable Triton block-sparse attention with atomic-free backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        block_size: int,
        sm_scale: float | None,
        causal: bool,
        q_offset: int,
        q_block_size: int | None,
        split_degree: int,
        decode_num_splits: int | None,
    ) -> torch.Tensor:
        out, lse = ssa_sparse_attention_fwd_triton(
            q,
            k,
            v,
            block_indices,
            block_size,
            sm_scale=sm_scale,
            causal=causal,
            q_offset=q_offset,
            q_block_size=q_block_size,
            return_lse=True,
            decode_num_splits=decode_num_splits,
        )
        ctx.save_for_backward(q, k, v, out, lse, block_indices)
        ctx.mark_non_differentiable(block_indices)
        ctx.block_size = block_size
        ctx.sm_scale = (1.0 / math.sqrt(q.shape[-1])) if sm_scale is None else float(sm_scale)
        ctx.causal = causal
        ctx.q_offset = q_offset
        ctx.q_block_size = q_block_size
        ctx.split_degree = split_degree
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        q, k, v, out, lse, block_indices = ctx.saved_tensors
        dq, dk, dv = ssa_sparse_attention_bwd_triton(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            block_indices,
            ctx.block_size,
            sm_scale=ctx.sm_scale,
            causal=ctx.causal,
            q_offset=ctx.q_offset,
            q_block_size=ctx.q_block_size,
            split_degree=ctx.split_degree,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None


def ssa_sparse_attention_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_size: int,
    sm_scale: float | None = None,
    causal: bool = True,
    q_offset: int = 0,
    q_block_size: int | None = None,
    split_degree: int = 64,
    decode_num_splits: int | None = None,
) -> torch.Tensor:
    """Differentiable Triton block-sparse GQA attention (prefill & decode)."""
    out = SSASparseAttentionFn.apply(
        q,
        k,
        v,
        block_indices,
        block_size,
        sm_scale,
        causal,
        q_offset,
        q_block_size,
        split_degree,
        decode_num_splits,
    )
    assert isinstance(out, torch.Tensor)
    return out
