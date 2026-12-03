"""Pure PyTorch reference implementations for Subquadratic Sparse Attention (SSA).

Supports float64 (for torch.autograd.gradcheck), float32, and bfloat16/float16,
with safe all-masked-row handling and zero future token leakage.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from models.config import SSAConfig
from models.router import HierarchicalBlockRouter, RouterOutput


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _masked_gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tok_mask: torch.Tensor,
    sm_scale: float | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute exact GQA attention in acc_dtype with a boolean token mask.

    Args:
        q: [B, N_q, H_q, D]
        k: [B, N_kv, H_kv, D]
        v: [B, N_kv, H_kv, D]
        tok_mask: Broadcastable to [B, H_kv, G, N_q, N_kv], bool (True = attend).
        sm_scale: Softmax scale (defaults to 1 / sqrt(D)).
        return_lse: Whether to also return natural-log LSE [B, H_q, N_q].
    """
    bsz, n_q, h_q, d = q.shape
    h_kv = k.shape[2]
    g = h_q // h_kv
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else sm_scale
    acc = _acc_dtype(q.dtype)

    q_acc = q.to(acc).view(bsz, n_q, h_kv, g, d).permute(0, 2, 3, 1, 4)  # [B, H_kv, G, N_q, D]
    k_acc = k.to(acc).permute(0, 2, 1, 3).unsqueeze(2)                    # [B, H_kv, 1, N_kv, D]
    v_acc = v.to(acc).permute(0, 2, 1, 3).unsqueeze(2)                    # [B, H_kv, 1, N_kv, D]

    scores = torch.matmul(q_acc, k_acc.transpose(-1, -2)) * scale         # [B, H_kv, G, N_q, N_kv]
    all_masked = ~tok_mask.any(dim=-1, keepdim=True)
    safe_scores = scores.masked_fill(~tok_mask, float("-inf"))
    # Avoid NaN gradients on rows where every key is masked
    if bool(all_masked.any()):
        safe_scores = torch.where(all_masked, torch.zeros_like(safe_scores), safe_scores)

    if return_lse:
        lse = torch.logsumexp(safe_scores, dim=-1)                        # [B, H_kv, G, N_q]
        lse = lse.masked_fill(all_masked.squeeze(-1), float("-inf"))
    else:
        lse = None

    probs = torch.softmax(safe_scores, dim=-1)
    if bool(all_masked.any()):
        probs = probs.masked_fill(~tok_mask, 0.0)

    out = torch.matmul(probs, v_acc)                                      # [B, H_kv, G, N_q, D]
    out = out.permute(0, 3, 1, 2, 4).reshape(bsz, n_q, h_q, d).to(q.dtype)
    if return_lse:
        assert lse is not None
        return out, lse.reshape(bsz, h_q, n_q)
    return out


def ssa_sparse_attention_ref(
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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference block-sparse GQA attention.

    Args:
        q: [B, N_q, H_q, D]
        k: [B, N_kv, H_kv, D]
        v: [B, N_kv, H_kv, D]
        block_indices: [B, H_kv, M_q, K_tot] int32 logical KV block IDs (-1 = sentinel).
        block_size: Fine KV block size.
    """
    bsz, n_q, _, _ = q.shape
    n_kv, h_kv = k.shape[1], k.shape[2]
    qb = (1 if n_q == 1 else block_size) if q_block_size is None else q_block_size
    m_q = math.ceil(n_q / qb)
    m_kv = math.ceil(n_kv / block_size)

    valid_idx = block_indices >= 0
    safe_idx = torch.where(valid_idx, block_indices.long(), m_kv)
    blk_mask = torch.zeros((bsz, h_kv, m_q, m_kv + 1), device=q.device, dtype=torch.bool)
    blk_mask.scatter_(-1, safe_idx, valid_idx)
    blk_mask = blk_mask[..., :m_kv]

    q_blk_ids = torch.arange(n_q, device=q.device) // qb
    kv_blk_ids = torch.arange(n_kv, device=q.device) // block_size
    # [B, H_kv, N_q, N_kv]
    tok_mask = blk_mask[:, :, q_blk_ids][:, :, :, kv_blk_ids]

    if causal:
        q_pos = q_offset + torch.arange(n_q, device=q.device).view(1, 1, n_q, 1)
        kv_pos = torch.arange(n_kv, device=q.device).view(1, 1, 1, n_kv)
        tok_mask = tok_mask & (kv_pos <= q_pos)

    return _masked_gqa_attention(
        q, k, v, tok_mask.unsqueeze(2), sm_scale=sm_scale, return_lse=return_lse
    )


def ssa_sliding_window_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_tokens: int,
    sm_scale: float | None = None,
    causal: bool = True,
    q_offset: int = 0,
) -> torch.Tensor:
    """Pure PyTorch reference causal sliding-window GQA attention."""
    n_q = q.shape[1]
    n_kv = k.shape[1]
    q_pos = q_offset + torch.arange(n_q, device=q.device).view(1, 1, 1, n_q, 1)
    kv_pos = torch.arange(n_kv, device=q.device).view(1, 1, 1, 1, n_kv)

    tok_mask = kv_pos >= (q_pos - window_tokens + 1)
    if causal:
        tok_mask = tok_mask & (kv_pos <= q_pos)

    out = _masked_gqa_attention(q, k, v, tok_mask, sm_scale=sm_scale, return_lse=False)
    assert isinstance(out, torch.Tensor)
    return out


def ssa_compressed_attention_ref(
    q: torch.Tensor,
    k_cmp: torch.Tensor,
    v_cmp: torch.Tensor,
    block_size: int,
    sm_scale: float | None = None,
    causal: bool = True,
    q_offset: int = 0,
) -> torch.Tensor:
    """Pure PyTorch reference coarse attention over completed block landmarks.

    Strictly causal: token at global position q_pos only attends to landmarks j
    whose entire block [(j+1)*block_size - 1] < q_pos (i.e. j < q_pos // block_size).
    """
    n_q = q.shape[1]
    m_kv = k_cmp.shape[1]
    if causal:
        q_pos = q_offset + torch.arange(n_q, device=q.device).view(1, 1, 1, n_q, 1)
        j_idx = torch.arange(m_kv, device=q.device).view(1, 1, 1, 1, m_kv)
        tok_mask = j_idx < (q_pos // block_size)
    else:
        tok_mask = torch.ones((1, 1, 1, n_q, m_kv), device=q.device, dtype=torch.bool)

    out = _masked_gqa_attention(q, k_cmp, v_cmp, tok_mask, sm_scale=sm_scale, return_lse=False)
    assert isinstance(out, torch.Tensor)
    return out


class SSAReferenceAttention(nn.Module):
    """End-to-end pure PyTorch reference module for unified and gated_tripath SSA."""

    def __init__(self, config: SSAConfig, superblock_threshold: int = 4096) -> None:
        super().__init__()
        self.config = config
        self.router = HierarchicalBlockRouter(config, superblock_threshold=superblock_threshold)
        self.gate_proj: nn.Linear | None = (
            nn.Linear(config.num_attention_heads * config.head_dim, config.num_attention_heads * 3)
            if config.fusion_mode == "gated_tripath"
            else None
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_offset: int = 0,
        q_block_size: int | None = None,
        duo_head_mask: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, RouterOutput]:
        bsz, n_q, h_q, d = q.shape
        router_out = self.router(
            q, k, v, q_offset=q_offset, q_block_size=q_block_size, duo_head_mask=duo_head_mask
        )

        o_sel = ssa_sparse_attention_ref(
            q,
            k,
            v,
            router_out.block_indices,
            self.config.block_size,
            causal=True,
            q_offset=q_offset,
            q_block_size=q_block_size,
            return_lse=False,
        )
        assert isinstance(o_sel, torch.Tensor)

        if self.config.fusion_mode == "unified":
            return o_sel, router_out

        assert self.gate_proj is not None
        assert router_out.k_cmp is not None and router_out.v_cmp is not None

        o_cmp = ssa_compressed_attention_ref(
            q, router_out.k_cmp, router_out.v_cmp, self.config.block_size, causal=True, q_offset=q_offset
        )
        o_win = ssa_sliding_window_ref(
            q,
            k,
            v,
            window_tokens=self.config.n_window_blocks * self.config.block_size,
            causal=True,
            q_offset=q_offset,
        )

        gate_in = q.reshape(bsz, n_q, h_q * d) if hidden_states is None else hidden_states
        gates = torch.sigmoid(self.gate_proj(gate_in)).view(bsz, n_q, h_q, 3)
        g_cmp, g_sel, g_win = gates.unbind(dim=-1)
        out = (
            g_cmp.unsqueeze(-1) * o_cmp
            + g_sel.unsqueeze(-1) * o_sel
            + g_win.unsqueeze(-1) * o_win
        )
        return out, router_out
