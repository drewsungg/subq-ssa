"""Content-dependent hierarchical block router, compressor, and Lightning Indexer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SSAConfig


@dataclass
class RouterOutput:
    """Outputs of the hierarchical block router."""

    block_indices: torch.Tensor  # [B, H_kv, M_q, K_tot], int32, ascending + trailing -1
    block_scores: torch.Tensor | None  # [B, H_kv, M_q, M_kv], float (None on fast inference path)
    k_min: torch.Tensor          # [B, M_kv, H_kv, D]
    k_max: torch.Tensor          # [B, M_kv, H_kv, D]
    k_cmp: torch.Tensor | None   # [B, M_kv, H_kv, D]
    v_cmp: torch.Tensor | None   # [B, M_kv, H_kv, D]


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def compute_block_envelopes(
    k: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute bound-preserving per-block min/max key envelopes.

    Args:
        k: Key tensor of shape [B, N_kv, H_kv, D].
        block_size: Fine block size B.

    Returns:
        Tuple (k_min, k_max) each of shape [B, M_kv, H_kv, D].
    """
    bsz, n_kv, h_kv, d = k.shape
    m_kv = math.ceil(n_kv / block_size)
    padded_n = m_kv * block_size
    pad = padded_n - n_kv

    if pad > 0:
        pad_min = torch.full((bsz, pad, h_kv, d), float("inf"), device=k.device, dtype=k.dtype)
        pad_max = torch.full((bsz, pad, h_kv, d), float("-inf"), device=k.device, dtype=k.dtype)
        k_for_min = torch.cat([k, pad_min], dim=1)
        k_for_max = torch.cat([k, pad_max], dim=1)
    else:
        k_for_min = k
        k_for_max = k

    k_min = k_for_min.view(bsz, m_kv, block_size, h_kv, d).amin(dim=2)
    k_max = k_for_max.view(bsz, m_kv, block_size, h_kv, d).amax(dim=2)
    return k_min, k_max


def compute_superblock_envelopes(
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    blocks_per_superblock: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose fine-block envelopes into lossless Level-0 superblock envelopes."""
    bsz, m_kv, h_kv, d = k_min.shape
    m_0 = math.ceil(m_kv / blocks_per_superblock)
    pad = m_0 * blocks_per_superblock - m_kv

    if pad > 0:
        pad_min = torch.full(
            (bsz, pad, h_kv, d), float("inf"), device=k_min.device, dtype=k_min.dtype
        )
        pad_max = torch.full(
            (bsz, pad, h_kv, d), float("-inf"), device=k_max.device, dtype=k_max.dtype
        )
        k_min_pad = torch.cat([k_min, pad_min], dim=1)
        k_max_pad = torch.cat([k_max, pad_max], dim=1)
    else:
        k_min_pad = k_min
        k_max_pad = k_max

    k_min_0 = k_min_pad.reshape(bsz, m_0, blocks_per_superblock, h_kv, d).amin(dim=2)
    k_max_0 = k_max_pad.reshape(bsz, m_0, blocks_per_superblock, h_kv, d).amax(dim=2)
    return k_min_0, k_max_0


def envelope_block_scores(
    q: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Compute exact channel-wise upper bound on max_{t in B_j} <q, k_t>.

    Args:
        q: Query tensor of shape [B, N_q, H_q, D].
        k_min: Block min keys of shape [B, M_kv, H_kv, D].
        k_max: Block max keys of shape [B, M_kv, H_kv, D].
        sm_scale: Optional softmax scale (defaults to 1 / sqrt(D)).

    Returns:
        Upper-bound scores of shape [B, H_q, N_q, M_kv] in acc_dtype.
    """
    bsz, n_q, h_q, d = q.shape
    m_kv, h_kv = k_min.shape[1], k_min.shape[2]
    g = h_q // h_kv
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else sm_scale
    acc = _acc_dtype(q.dtype)

    q_acc = q.to(acc).view(bsz, n_q, h_kv, g, d)
    q_pos = q_acc.clamp_min(0.0)
    q_neg = q_acc.clamp_max(0.0)

    k_max_acc = k_max.to(acc)
    k_min_acc = k_min.to(acc)

    # [B, H_kv, G, N_q, M_kv]
    upper = (
        torch.einsum("bnhgd,bmhd->bhgnm", q_pos, k_max_acc)
        + torch.einsum("bnhgd,bmhd->bhgnm", q_neg, k_min_acc)
    ) * scale
    return upper.reshape(bsz, h_q, n_q, m_kv)


def box_envelope_block_scores(
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Compute exact 4-quadrant interval-product upper bound on <q_t, k_s> over blocks.

    Args:
        q_min, q_max: [B, M_q, H_q, D]
        k_min, k_max: [B, M_kv, H_kv, D]

    Returns:
        Upper-bound scores of shape [B, H_q, M_q, M_kv] in acc_dtype.
    """
    bsz, m_q, h_q, d = q_min.shape
    m_kv, h_kv = k_min.shape[1], k_min.shape[2]
    g = h_q // h_kv
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else sm_scale
    acc = _acc_dtype(q_min.dtype)

    q_min_a = q_min.to(acc).view(bsz, m_q, h_kv, g, d)
    q_max_a = q_max.to(acc).view(bsz, m_q, h_kv, g, d)
    k_min_a = k_min.to(acc)
    k_max_a = k_max.to(acc)

    qp_max = q_max_a.clamp_min(0.0)
    qn_min = q_min_a.clamp_max(0.0)
    qp_min = q_min_a.clamp_min(0.0)
    qn_max = q_max_a.clamp_max(0.0)

    kp_max = k_max_a.clamp_min(0.0)
    kn_min = k_min_a.clamp_max(0.0)
    kp_min = k_min_a.clamp_min(0.0)
    kn_max = k_max_a.clamp_max(0.0)

    upper = (
        torch.einsum("bmhgd,bnhd->bhgmn", qp_max, kp_max)
        + torch.einsum("bmhgd,bnhd->bhgmn", qn_min, kn_min)
        + torch.einsum("bmhgd,bnhd->bhgmn", qp_min, kn_max)
        + torch.einsum("bmhgd,bnhd->bhgmn", qn_max, kp_min)
    ) * scale
    return upper.reshape(bsz, h_q, m_q, m_kv)


class BlockLandmarkCompressor(nn.Module):
    """Differentiable per-block landmark compressor initialized to mean-pooling."""

    def __init__(self, num_key_value_heads: int, head_dim: int, block_size: int) -> None:
        super().__init__()
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.block_size = block_size

        self.pos_emb = nn.Parameter(torch.zeros(num_key_value_heads, block_size, head_dim))
        self.pool_w = nn.Parameter(torch.zeros(num_key_value_heads, head_dim))
        self.proj_k = nn.Parameter(torch.zeros(num_key_value_heads, head_dim, head_dim))
        self.proj_v = nn.Parameter(torch.zeros(num_key_value_heads, head_dim, head_dim))
        self.beta_k = nn.Parameter(torch.ones(num_key_value_heads, 1))
        self.beta_v = nn.Parameter(torch.ones(num_key_value_heads, 1))

    def forward(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress [B, N_kv, H_kv, D] keys/values into [B, M_kv, H_kv, D] landmarks."""
        bsz, n_kv, h_kv, d = k.shape
        m_kv = math.ceil(n_kv / self.block_size)
        padded_n = m_kv * self.block_size
        pad = padded_n - n_kv

        acc = _acc_dtype(k.dtype)
        k_acc = k.to(acc)
        v_acc = v.to(acc)

        if pad > 0:
            zeros = torch.zeros((bsz, pad, h_kv, d), device=k.device, dtype=acc)
            k_pad = torch.cat([k_acc, zeros], dim=1)
            v_pad = torch.cat([v_acc, zeros], dim=1)
        else:
            k_pad = k_acc
            v_pad = v_acc

        k_blk = k_pad.view(bsz, m_kv, self.block_size, h_kv, d)
        v_blk = v_pad.view(bsz, m_kv, self.block_size, h_kv, d)

        tok_idx = torch.arange(padded_n, device=k.device)
        valid_tok = (tok_idx < n_kv).view(1, m_kv, self.block_size, 1)  # [1, M_kv, B_blk, 1]

        # Intra-block positional bias + learned softmax pooling
        pos = self.pos_emb.to(acc).permute(1, 0, 2).view(1, 1, self.block_size, h_kv, d)
        logits = torch.einsum("bmthd,hd->bmth", k_blk + pos, self.pool_w.to(acc))
        logits = logits.masked_fill(~valid_tok, float("-inf"))
        alpha = torch.softmax(logits, dim=2).masked_fill(~valid_tok, 0.0)  # [B, M_kv, B_blk, H_kv]

        k_pool = torch.einsum("bmth,bmthd->bmhd", alpha, k_blk)
        v_pool = torch.einsum("bmth,bmthd->bmhd", alpha, v_blk)

        valid_f = valid_tok.to(acc).unsqueeze(-1)  # [1, M_kv, B_blk, 1, 1]
        valid_count = valid_f.sum(dim=2).clamp_min(1.0)  # [1, M_kv, 1, 1]
        k_mean = (k_blk * valid_f).sum(dim=2) / valid_count
        v_mean = (v_blk * valid_f).sum(dim=2) / valid_count

        k_cmp = (
            torch.einsum("bmhd,hde->bmhe", k_pool, self.proj_k.to(acc))
            + self.beta_k.to(acc).view(1, 1, h_kv, 1) * k_mean
        )
        v_cmp = (
            torch.einsum("bmhd,hde->bmhe", v_pool, self.proj_v.to(acc))
            + self.beta_v.to(acc).view(1, 1, h_kv, 1) * v_mean
        )
        return k_cmp.to(k.dtype), v_cmp.to(v.dtype)


class LightningIndexer(nn.Module):
    """DeepSeek-V3.2-style ReLU low-rank indexer for fast block scoring."""

    def __init__(
        self,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        index_heads: int = 4,
        index_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.index_heads = index_heads
        self.index_dim = min(64, head_dim) if index_dim is None else index_dim

        self.q_proj = nn.Linear(head_dim, index_heads * self.index_dim, bias=False)
        self.w_proj = nn.Linear(head_dim, index_heads, bias=False)
        self.k_proj = nn.Linear(head_dim, self.index_dim, bias=False)

    def forward(self, q_tile_kv: torch.Tensor, k_desc: torch.Tensor) -> torch.Tensor:
        """Score query tiles [B, M_q, H_kv, D] against block descriptors [B, M_kv, H_kv, D].

        Returns:
            Scores of shape [B, H_kv, M_q, M_kv].
        """
        bsz, m_q, h_kv, _ = q_tile_kv.shape
        acc = _acc_dtype(q_tile_kv.dtype)

        q_idx = self.q_proj(q_tile_kv).view(
            bsz, m_q, h_kv, self.index_heads, self.index_dim
        ).to(acc)
        w_idx = self.w_proj(q_tile_kv).to(acc)  # [B, M_q, H_kv, H_I]
        k_idx = self.k_proj(k_desc).to(acc)     # [B, M_kv, H_kv, d_I]

        # [B, H_kv, M_q, M_kv, H_I]
        prod = torch.einsum("bmhrd,bnhd->bhmrn", q_idx, k_idx) / math.sqrt(self.index_dim)
        act = F.relu(prod)
        # w_idx: [B, M_q, H_kv, H_I] -> [B, H_kv, M_q, H_I, 1]
        scores = (act * w_idx.permute(0, 2, 1, 3).unsqueeze(-1)).sum(dim=3)
        return scores


class HierarchicalBlockRouter(nn.Module):
    """2-level content-dependent GQA-aligned hierarchical block router."""

    def __init__(
        self,
        config: SSAConfig,
        superblock_threshold: int | None = None,
        top_k_superblocks: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.superblock_threshold = (
            config.superblock_threshold
            if superblock_threshold is None
            else superblock_threshold
        )
        self.top_k_superblocks = (
            config.top_k_superblocks if top_k_superblocks is None else top_k_superblocks
        )
        self.capture_superblock_indices: bool = False
        self.last_top_sb: torch.Tensor | None = None
        self.register_buffer("rope_inv_freq", None, persistent=False)

        need_cmp = config.router_type == "hybrid_cmp" or config.fusion_mode == "gated_tripath"
        self.compressor: BlockLandmarkCompressor | None = (
            BlockLandmarkCompressor(
                config.num_key_value_heads, config.head_dim, config.block_size
            )
            if need_cmp
            else None
        )
        self.lightning_indexer: LightningIndexer | None = (
            LightningIndexer(
                config.num_attention_heads, config.num_key_value_heads, config.head_dim
            )
            if config.router_type == "lightning_fp8"
            else None
        )

    def set_rope_inv_freq(self, inv_freq: torch.Tensor | None) -> None:
        """Attach active rotary inverse frequencies (native or YaRN-scaled) for RoPE mitigations."""
        if inv_freq is None:
            self.rope_inv_freq = None
        else:
            self.rope_inv_freq = inv_freq.detach().to(dtype=torch.float32)

    def _get_rope_inv_freq(self, d: int, device: torch.device) -> tuple[torch.Tensor, int]:
        if self.rope_inv_freq is not None:
            inv = self.rope_inv_freq.to(device=device, dtype=torch.float32)
            return inv, int(inv.numel() * 2)
        d_rot = max(2, (int(round(d * self.config.rope_partial_factor)) // 2) * 2)
        idx = torch.arange(0, d_rot, 2, device=device, dtype=torch.float32)
        inv = 1.0 / (float(self.config.rope_theta) ** (idx / float(d_rot)))
        return inv, d_rot

    def _apply_rope_mitigation_to_envelopes(
        self,
        q_min: torch.Tensor,
        q_max: torch.Tensor,
        k_min: torch.Tensor,
        k_max: torch.Tensor,
        span_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mitigate post-RoPE bounding-box inflation on high-frequency wrapped channels."""
        mode = self.config.rope_mitigation
        if mode in ("none", "hybrid_center"):
            return q_min, q_max, k_min, k_max

        d = q_min.shape[-1]
        inv_freq, d_rot = self._get_rope_inv_freq(d, q_min.device)
        half = d_rot // 2
        wrapped_pair = (float(span_tokens) * inv_freq) >= float(self.config.rope_wrap_rad)
        if not bool(wrapped_pair.any().item()):
            return q_min, q_max, k_min, k_max

        if mode == "freq_mask":
            if bool(wrapped_pair.all().item()) and d_rot == d:
                keep_slow = max(1, half // 4)
                wrapped_pair = wrapped_pair.clone()
                wrapped_pair[-keep_slow:] = False
            keep = torch.ones((d,), device=q_min.device, dtype=q_min.dtype)
            keep[:half] = torch.where(wrapped_pair, 0.0, 1.0).to(q_min.dtype)
            keep[half:d_rot] = keep[:half]
            view_keep = keep.view(1, 1, 1, d)
            return q_min * view_keep, q_max * view_keep, k_min, k_max

        # mode == "pair_norm": encode 2D rotary pair-norm bound into 4-quadrant kernel inputs
        idx = torch.nonzero(wrapped_pair, as_tuple=False).squeeze(-1)
        q_a = torch.maximum(q_min[..., idx].abs(), q_max[..., idx].abs()).float()
        q_b = torch.maximum(q_min[..., idx + half].abs(), q_max[..., idx + half].abs()).float()
        q_rad = torch.hypot(q_a, q_b).to(q_min.dtype)

        k_a = torch.maximum(k_min[..., idx].abs(), k_max[..., idx].abs()).float()
        k_b = torch.maximum(k_min[..., idx + half].abs(), k_max[..., idx + half].abs()).float()
        k_rad = torch.maximum(k_a, k_b).to(k_min.dtype)

        q_min_e = q_min.clone()
        q_max_e = q_max.clone()
        k_min_e = k_min.clone()
        k_max_e = k_max.clone()

        q_min_e[..., idx] = q_rad
        q_max_e[..., idx] = q_rad
        q_min_e[..., idx + half] = 0
        q_max_e[..., idx + half] = 0

        k_min_e[..., idx] = k_rad
        k_max_e[..., idx] = k_rad
        k_min_e[..., idx + half] = 0
        k_max_e[..., idx + half] = 0
        return q_min_e, q_max_e, k_min_e, k_max_e

    @staticmethod
    def _box_center_scores_gqa(
        q_min: torch.Tensor,
        q_max: torch.Tensor,
        k_min: torch.Tensor,
        k_max: torch.Tensor,
        sm_scale: float,
    ) -> torch.Tensor:
        """Compute [B, H_kv, M_q, M_kv] GQA-max dot score of envelope midpoints."""
        bsz, m_q, h_q, d = q_min.shape
        h_kv = k_min.shape[2]
        g = h_q // h_kv
        acc = _acc_dtype(q_min.dtype)
        q_mid = (0.5 * (q_min.to(acc) + q_max.to(acc))).view(bsz, m_q, h_kv, g, d)
        k_mid = 0.5 * (k_min.to(acc) + k_max.to(acc))
        return (torch.einsum("bmhgd,bnhd->bhgmn", q_mid, k_mid) * sm_scale).amax(dim=2)

    def _causal_tile_bounds(
        self,
        n_q: int,
        m_q: int,
        m_kv: int,
        q_offset: int,
        q_block_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        blk_sz = self.config.block_size
        m_idx = torch.arange(m_q, device=device)
        q_start = q_offset + m_idx * q_block_size
        q_end = torch.clamp(q_start + q_block_size - 1, max=q_offset + n_q - 1)
        max_causal_blk = torch.clamp(q_end // blk_sz, max=m_kv - 1)  # [M_q]
        min_q_blk = q_start // blk_sz  # [M_q]

        j_idx = torch.arange(m_kv, device=device).view(1, m_kv)
        causal_mask = j_idx <= max_causal_blk.view(m_q, 1)  # [M_q, M_kv]

        sink_mask = (j_idx < self.config.n_sink_blocks) & causal_mask
        win_start = torch.clamp(min_q_blk - self.config.n_window_blocks, min=0)
        win_mask = (j_idx >= win_start.view(m_q, 1)) & causal_mask
        anchor_mask = (sink_mask | win_mask).view(1, 1, m_q, m_kv)

        return causal_mask.view(1, 1, m_q, m_kv), anchor_mask, q_start, q_end

    def _superblock_topk(
        self,
        q_min: torch.Tensor,
        q_max: torch.Tensor,
        k_min: torch.Tensor,
        k_max: torch.Tensor,
        max_causal_blk: torch.Tensor,
        sm_scale: float,
        k_min_0: torch.Tensor | None = None,
        k_max_0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, m_q, _, _ = q_min.shape
        m_kv, h_kv = k_min.shape[1], k_min.shape[2]
        blocks_per_sb = self.config.superblock_size // self.config.block_size

        if k_min_0 is None or k_max_0 is None:
            k_min_0, k_max_0 = compute_superblock_envelopes(k_min, k_max, blocks_per_sb)
        m_0 = k_min_0.shape[1]

        qm_sb, qx_sb, km0_e, kx0_e = self._apply_rope_mitigation_to_envelopes(
            q_min, q_max, k_min_0, k_max_0, span_tokens=self.config.superblock_size
        )

        if qm_sb.is_cuda and not qm_sb.requires_grad and qm_sb.dtype != torch.float64:
            from kernels.routing_triton import box_envelope_block_scores_gqa_triton

            sb_tile = box_envelope_block_scores_gqa_triton(
                qm_sb, qx_sb, km0_e, kx0_e, sm_scale=sm_scale
            ).to(_acc_dtype(q_min.dtype))
        else:
            g = q_min.shape[2] // h_kv
            sb_tile = box_envelope_block_scores(qm_sb, qx_sb, km0_e, kx0_e, sm_scale=sm_scale)
            sb_tile = sb_tile.view(bsz, h_kv, g, m_q, m_0).amax(dim=2)

        if self.config.rope_mitigation == "hybrid_center":
            sb_mid = self._box_center_scores_gqa(q_min, q_max, k_min_0, k_max_0, sm_scale)
            lam = self.config.envelope_lambda
            sb_tile = lam * sb_tile + (1.0 - lam) * sb_mid

        max_causal_sb = max_causal_blk // blocks_per_sb
        sb_j = torch.arange(m_0, device=q_min.device).view(1, 1, 1, m_0)
        sb_causal = sb_j <= max_causal_sb.view(1, 1, m_q, 1)
        sb_tile = sb_tile.masked_fill(~sb_causal, float("-inf"))

        k0 = min(self.top_k_superblocks, m_0)
        top_vals, top_sb = sb_tile.topk(k0, dim=-1)  # [B, H_kv, M_q, k0]
        top_sb = torch.where(torch.isfinite(top_vals), top_sb, -1).to(torch.int32)
        if self.capture_superblock_indices:
            self.last_top_sb = top_sb.detach()
        return top_sb, sb_causal

    def _superblock_candidate_mask(
        self,
        q_min: torch.Tensor,
        q_max: torch.Tensor,
        k_min: torch.Tensor,
        k_max: torch.Tensor,
        max_causal_blk: torch.Tensor,
        sm_scale: float,
        k_min_0: torch.Tensor | None = None,
        k_max_0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, m_q, _, _ = q_min.shape
        m_kv, h_kv = k_min.shape[1], k_min.shape[2]
        blocks_per_sb = self.config.superblock_size // self.config.block_size
        top_sb, sb_causal = self._superblock_topk(
            q_min, q_max, k_min, k_max, max_causal_blk, sm_scale, k_min_0=k_min_0, k_max_0=k_max_0
        )
        m_0 = sb_causal.shape[-1]
        sb_mask = torch.zeros((bsz, h_kv, m_q, m_0), device=q_min.device, dtype=torch.bool)
        valid_sb = top_sb >= 0
        sb_mask.scatter_(-1, top_sb.clamp_min(0).long(), valid_sb)
        sb_mask = sb_mask & sb_causal

        fine_mask = sb_mask.unsqueeze(-1).expand(bsz, h_kv, m_q, m_0, blocks_per_sb)
        return fine_mask.reshape(bsz, h_kv, m_q, m_0 * blocks_per_sb)[..., :m_kv]

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor | None = None,
        q_offset: int = 0,
        q_block_size: int | None = None,
        duo_head_mask: torch.Tensor | None = None,
        return_scores: bool = True,
    ) -> RouterOutput:
        """Route query tiles to causal fine KV blocks from raw K/V tensors."""
        blk_sz = self.config.block_size
        if k.is_cuda and not k.requires_grad and k.dtype != torch.float64:
            from kernels.routing_triton import compute_block_envelopes_triton

            k_min, k_max = compute_block_envelopes_triton(k, blk_sz)
        else:
            k_min, k_max = compute_block_envelopes(k, blk_sz)

        k_cmp: torch.Tensor | None = None
        v_cmp: torch.Tensor | None = None
        if self.compressor is not None:
            v_in = k if v is None else v
            k_cmp, v_cmp = self.compressor(k, v_in)

        return self._route_core(
            q=q,
            k_min=k_min,
            k_max=k_max,
            k_cmp=k_cmp,
            v_cmp=v_cmp,
            n_kv=k.shape[1],
            q_offset=q_offset,
            q_block_size=q_block_size,
            duo_head_mask=duo_head_mask,
            return_scores=return_scores,
        )

    def route_from_envelopes(
        self,
        q: torch.Tensor,
        k_min: torch.Tensor,
        k_max: torch.Tensor,
        seq_len_kv: int,
        q_offset: int = 0,
        q_block_size: int | None = None,
        duo_head_mask: torch.Tensor | None = None,
        k_cmp: torch.Tensor | None = None,
        v_cmp: torch.Tensor | None = None,
        k_min_0: torch.Tensor | None = None,
        k_max_0: torch.Tensor | None = None,
        return_scores: bool = True,
    ) -> RouterOutput:
        """Route query tiles directly from cached [B, M_kv, H_kv, D] block envelopes."""
        return self._route_core(
            q=q,
            k_min=k_min,
            k_max=k_max,
            k_cmp=k_cmp,
            v_cmp=v_cmp,
            n_kv=seq_len_kv,
            q_offset=q_offset,
            q_block_size=q_block_size,
            duo_head_mask=duo_head_mask,
            k_min_0=k_min_0,
            k_max_0=k_max_0,
            return_scores=return_scores,
        )

    @staticmethod
    def _compute_q_tile_mean(q: torch.Tensor, qb: int, acc: torch.dtype) -> torch.Tensor:
        if qb == 1:
            return q
        bsz, n_q, h_q, d = q.shape
        m_q = math.ceil(n_q / qb)
        pad_q = m_q * qb - n_q
        tok_valid = (
            (torch.arange(m_q * qb, device=q.device) < n_q)
            .view(1, m_q, qb, 1, 1)
            .to(acc)
        )
        tile_denom = tok_valid.sum(dim=2).clamp_min(1.0)
        q_pad = (
            F.pad(q.to(acc), (0, 0, 0, 0, 0, pad_q), value=0.0)
            if pad_q > 0
            else q.to(acc)
        )
        return ((q_pad.view(bsz, m_q, qb, h_q, d) * tok_valid).sum(dim=2) / tile_denom).to(q.dtype)

    def _route_fast_envelope_topk(
        self,
        q: torch.Tensor,
        q_min: torch.Tensor,
        q_max: torch.Tensor,
        k_min: torch.Tensor,
        k_max: torch.Tensor,
        n_kv: int,
        q_offset: int,
        qb: int,
        duo_head_mask: torch.Tensor | None,
        k_min_0: torch.Tensor | None,
        k_max_0: torch.Tensor | None,
        k_cmp: torch.Tensor | None = None,
    ) -> RouterOutput:
        bsz, n_q, _, d = q.shape
        m_kv, h_kv = k_min.shape[1], k_min.shape[2]
        blk_sz = self.config.block_size
        m_q = math.ceil(n_q / qb)
        sm_scale = 1.0 / math.sqrt(d)
        q_span_blks = max(1, math.ceil(qb / blk_sz) + 1)
        k_tot = min(
            m_kv,
            self.config.n_sink_blocks
            + self.config.n_window_blocks
            + q_span_blks
            + self.config.k_max,
        )

        m_idx = torch.arange(m_q, device=q.device)
        q_start = q_offset + m_idx * qb
        q_end = torch.clamp(q_start + qb - 1, max=q_offset + n_q - 1)
        max_causal_blk = torch.clamp(q_end // blk_sz, max=m_kv - 1)  # [M_q]
        win_start = torch.clamp((q_start // blk_sz) - self.config.n_window_blocks, min=0)  # [M_q]

        # Disjoint sink + sliding-window anchors without allocating any O(M_kv) mask
        if self.config.n_sink_blocks > 0:
            s_idx = torch.arange(self.config.n_sink_blocks, device=q.device).view(1, -1)
            sink_ok = s_idx <= max_causal_blk.view(m_q, 1)
            sink_ids = torch.where(sink_ok, s_idx, -1).to(torch.int32)
        else:
            sink_ids = torch.empty((m_q, 0), device=q.device, dtype=torch.int32)

        win_width = self.config.n_window_blocks + q_span_blks
        if win_width > 0:
            w_ids = win_start.view(m_q, 1) + torch.arange(win_width, device=q.device).view(1, -1)
            win_ok = (w_ids >= self.config.n_sink_blocks) & (w_ids <= max_causal_blk.view(m_q, 1))
            win_ids = torch.where(win_ok, w_ids, -1).to(torch.int32)
        else:
            win_ids = torch.empty((m_q, 0), device=q.device, dtype=torch.int32)

        anchors = torch.cat([sink_ids, win_ids], dim=-1).view(1, 1, m_q, -1).expand(
            bsz, h_kv, m_q, -1
        )

        if self.config.k_max > 0 and m_kv > self.config.n_sink_blocks:
            if m_kv > self.superblock_threshold:
                blocks_per_sb = self.config.superblock_size // blk_sz
                top_sb, _ = self._superblock_topk(
                    q_min,
                    q_max,
                    k_min,
                    k_max,
                    max_causal_blk,
                    sm_scale,
                    k_min_0=k_min_0,
                    k_max_0=k_max_0,
                )
                qm_f, qx_f, km_f, kx_f = self._apply_rope_mitigation_to_envelopes(
                    q_min, q_max, k_min, k_max, span_tokens=blk_sz
                )
                if qm_f.is_cuda and not qm_f.requires_grad and qm_f.dtype != torch.float64:
                    from kernels.routing_triton import box_envelope_superblock_fine_gqa_triton

                    cand_scores = box_envelope_superblock_fine_gqa_triton(
                        qm_f, qx_f, km_f, kx_f, top_sb, blocks_per_sb, sm_scale=sm_scale
                    )
                else:
                    cand_blks_safe = (
                        top_sb.clamp_min(0).long().unsqueeze(-1) * blocks_per_sb
                        + torch.arange(blocks_per_sb, device=q.device).view(1, 1, 1, 1, blocks_per_sb)
                    ).clamp_max(max(0, m_kv - 1))
                    flat_blks = cand_blks_safe.reshape(bsz, h_kv, -1)  # [B, H_kv, M_q*K0*Bsb]
                    km_g = km_f.permute(0, 2, 1, 3).gather(
                        2, flat_blks.unsqueeze(-1).expand(-1, -1, -1, d)
                    )
                    kx_g = kx_f.permute(0, 2, 1, 3).gather(
                        2, flat_blks.unsqueeze(-1).expand(-1, -1, -1, d)
                    )
                    # [B, H_kv, M_q, C, D]
                    c_tot = top_sb.shape[-1] * blocks_per_sb
                    km_g = km_g.view(bsz, h_kv, m_q, c_tot, d)
                    kx_g = kx_g.view(bsz, h_kv, m_q, c_tot, d)
                    g = q.shape[2] // h_kv
                    qm_a = qm_f.float().view(bsz, m_q, h_kv, g, d).permute(0, 2, 1, 3, 4)
                    qx_a = qx_f.float().view(bsz, m_q, h_kv, g, d).permute(0, 2, 1, 3, 4)
                    raw = (
                        torch.einsum("bhmcd,bhmgd->bhmgc", kx_g.float().clamp_min(0.0), qx_a.clamp_min(0.0))
                        + torch.einsum("bhmcd,bhmgd->bhmgc", km_g.float().clamp_max(0.0), qm_a.clamp_max(0.0))
                        + torch.einsum("bhmcd,bhmgd->bhmgc", km_g.float().clamp_max(0.0), qx_a.clamp_min(0.0))
                        + torch.einsum("bhmcd,bhmgd->bhmgc", kx_g.float().clamp_min(0.0), qm_a.clamp_max(0.0))
                    ) * sm_scale
                    cand_scores = raw.amax(dim=3)

                cand_ids = (
                    top_sb.long().unsqueeze(-1) * blocks_per_sb
                    + torch.arange(blocks_per_sb, device=q.device).view(1, 1, 1, 1, blocks_per_sb)
                ).reshape(bsz, h_kv, m_q, -1)
                sb_valid = (top_sb >= 0).unsqueeze(-1).expand(-1, -1, -1, -1, blocks_per_sb).reshape(
                    bsz, h_kv, m_q, -1
                )
                is_far = (
                    sb_valid
                    & (cand_ids < m_kv)
                    & (cand_ids <= max_causal_blk.view(1, 1, m_q, 1))
                    & (cand_ids >= self.config.n_sink_blocks)
                    & (cand_ids < win_start.view(1, 1, m_q, 1))
                )
                if duo_head_mask is not None:
                    is_far = is_far & duo_head_mask.to(q.device).view(1, h_kv, 1, 1)

                if self.config.rope_mitigation == "hybrid_center":
                    cand_safe = cand_ids.clamp(0, max(0, m_kv - 1))
                    flat_c = cand_safe.reshape(bsz, h_kv, -1)
                    c_tot = cand_ids.shape[-1]
                    km_c = k_min.permute(0, 2, 1, 3).gather(
                        2, flat_c.unsqueeze(-1).expand(-1, -1, -1, d)
                    ).view(bsz, h_kv, m_q, c_tot, d)
                    kx_c = k_max.permute(0, 2, 1, 3).gather(
                        2, flat_c.unsqueeze(-1).expand(-1, -1, -1, d)
                    ).view(bsz, h_kv, m_q, c_tot, d)
                    k_mid_c = 0.5 * (km_c.float() + kx_c.float())
                    g = q.shape[2] // h_kv
                    q_mid_c = (0.5 * (q_min.float() + q_max.float())).view(bsz, m_q, h_kv, g, d).permute(0, 2, 1, 3, 4)
                    cand_mid = (torch.einsum("bhmcd,bhmgd->bhmgc", k_mid_c, q_mid_c) * sm_scale).amax(dim=3)
                    lam = self.config.envelope_lambda
                    cand_scores = lam * cand_scores.float() + (1.0 - lam) * cand_mid

                if self.config.router_type == "hybrid_cmp" and k_cmp is not None:
                    acc = _acc_dtype(q.dtype)
                    q_tile_mean = self._compute_q_tile_mean(q, qb, acc)
                    cand_safe = cand_ids.clamp(0, max(0, m_kv - 1))
                    flat_c = cand_safe.reshape(bsz, h_kv, -1)
                    c_tot = cand_ids.shape[-1]
                    kc_g = k_cmp.permute(0, 2, 1, 3).gather(
                        2, flat_c.unsqueeze(-1).expand(-1, -1, -1, d)
                    ).view(bsz, h_kv, m_q, c_tot, d).to(acc)
                    g = q.shape[2] // h_kv
                    qt_a = q_tile_mean.to(acc).view(bsz, m_q, h_kv, g, d).permute(0, 2, 1, 3, 4)
                    cand_cmp = (torch.einsum("bhmcd,bhmgd->bhmgc", kc_g, qt_a) * sm_scale).masked_fill(
                        ~is_far.unsqueeze(3), float("-inf")
                    )
                    env_p = torch.softmax(cand_scores.float().masked_fill(~is_far, float("-inf")), dim=-1)
                    cmp_p = torch.softmax(cand_cmp, dim=-1).mean(dim=3)
                    lam = self.config.envelope_lambda
                    far_scores = (lam * env_p + (1.0 - lam) * cmp_p).masked_fill(~is_far, float("-inf"))
                else:
                    far_scores = cand_scores.masked_fill(~is_far, float("-inf"))
                k_sel = min(self.config.k_max, cand_ids.shape[-1])
                top_vals, top_pos = far_scores.topk(k_sel, dim=-1)
                chosen = cand_ids.gather(-1, top_pos)
                far_blk_ids = torch.where(torch.isfinite(top_vals), chosen, -1).to(torch.int32)
            else:
                qm_f, qx_f, km_f, kx_f = self._apply_rope_mitigation_to_envelopes(
                    q_min, q_max, k_min, k_max, span_tokens=blk_sz
                )
                if qb == 1:
                    if qm_f.is_cuda and not qm_f.requires_grad and qm_f.dtype != torch.float64:
                        from kernels.routing_triton import envelope_block_scores_triton

                        z_env = envelope_block_scores_triton(qm_f, km_f, kx_f, sm_scale=sm_scale)
                    else:
                        z_env = envelope_block_scores(qm_f, km_f, kx_f, sm_scale=sm_scale)
                    z_env = z_env.view(bsz, h_kv, q.shape[2] // h_kv, m_q, m_kv).amax(dim=2)
                else:
                    if qm_f.is_cuda and not qm_f.requires_grad and qm_f.dtype != torch.float64:
                        from kernels.routing_triton import box_envelope_block_scores_gqa_triton

                        z_env = box_envelope_block_scores_gqa_triton(
                            qm_f, qx_f, km_f, kx_f, sm_scale=sm_scale
                        )
                    else:
                        z_env = box_envelope_block_scores(
                            qm_f, qx_f, km_f, kx_f, sm_scale=sm_scale
                        ).view(bsz, h_kv, q.shape[2] // h_kv, m_q, m_kv).amax(dim=2)

                if self.config.rope_mitigation == "hybrid_center":
                    z_mid = self._box_center_scores_gqa(q_min, q_max, k_min, k_max, sm_scale)
                    lam = self.config.envelope_lambda
                    z_env = lam * z_env.float() + (1.0 - lam) * z_mid.float()

                j_idx = torch.arange(m_kv, device=q.device).view(1, 1, 1, m_kv)
                is_far = (
                    (j_idx <= max_causal_blk.view(1, 1, m_q, 1))
                    & (j_idx >= self.config.n_sink_blocks)
                    & (j_idx < win_start.view(1, 1, m_q, 1))
                )
                if duo_head_mask is not None:
                    is_far = is_far & duo_head_mask.to(q.device).view(1, h_kv, 1, 1)
                if self.config.router_type == "hybrid_cmp" and k_cmp is not None:
                    acc = _acc_dtype(q.dtype)
                    g = q.shape[2] // h_kv
                    q_tile_mean = self._compute_q_tile_mean(q, qb, acc)
                    z_cmp = (
                        torch.einsum(
                            "bmhgd,bnhd->bhgmn",
                            q_tile_mean.to(acc).view(bsz, m_q, h_kv, g, d),
                            k_cmp.to(acc),
                        )
                        * sm_scale
                    )
                    env_p = torch.softmax(z_env.float().masked_fill(~is_far, float("-inf")), dim=-1)
                    cmp_p = torch.softmax(z_cmp.masked_fill(~is_far.unsqueeze(2), float("-inf")), dim=-1).mean(dim=2)
                    lam = self.config.envelope_lambda
                    far_scores = (lam * env_p + (1.0 - lam) * cmp_p).masked_fill(~is_far, float("-inf"))
                else:
                    far_scores = z_env.masked_fill(~is_far, float("-inf"))
                k_sel = min(self.config.k_max, m_kv)
                top_vals, top_idx = far_scores.topk(k_sel, dim=-1)
                far_blk_ids = torch.where(torch.isfinite(top_vals), top_idx, -1).to(torch.int32)

            combined = torch.cat([anchors, far_blk_ids], dim=-1)
        else:
            combined = anchors

        inf_blk = 1 << 30
        sort_in = torch.where(combined >= 0, combined, inf_blk)
        sorted_vals = sort_in.sort(dim=-1).values[..., :k_tot]
        block_indices = torch.where(sorted_vals < inf_blk, sorted_vals, -1).to(torch.int32)
        return RouterOutput(
            block_indices=block_indices,
            block_scores=None,
            k_min=k_min,
            k_max=k_max,
            k_cmp=None,
            v_cmp=None,
        )

    def _route_core(
        self,
        q: torch.Tensor,
        k_min: torch.Tensor,
        k_max: torch.Tensor,
        k_cmp: torch.Tensor | None,
        v_cmp: torch.Tensor | None,
        n_kv: int,
        q_offset: int = 0,
        q_block_size: int | None = None,
        duo_head_mask: torch.Tensor | None = None,
        k_min_0: torch.Tensor | None = None,
        k_max_0: torch.Tensor | None = None,
        return_scores: bool = True,
    ) -> RouterOutput:
        bsz, n_q, h_q, d = q.shape
        m_kv, h_kv = k_min.shape[1], k_min.shape[2]
        g = h_q // h_kv
        blk_sz = self.config.block_size
        qb = (1 if n_q == 1 else blk_sz) if q_block_size is None else q_block_size
        m_q = math.ceil(n_q / qb)
        sm_scale = 1.0 / math.sqrt(d)
        acc = _acc_dtype(q.dtype)

        if qb == 1:
            q_min, q_max = q, q
        elif q.is_cuda and not q.requires_grad and q.dtype != torch.float64:
            from kernels.routing_triton import compute_block_envelopes_triton

            q_min, q_max = compute_block_envelopes_triton(q, qb)
        else:
            q_min, q_max = compute_block_envelopes(q, qb)

        if (
            not return_scores
            and self.config.router_type in ("envelope", "hybrid_cmp")
            and self.config.selection_mode == "topk"
        ):
            return self._route_fast_envelope_topk(
                q=q,
                q_min=q_min,
                q_max=q_max,
                k_min=k_min,
                k_max=k_max,
                n_kv=n_kv,
                q_offset=q_offset,
                qb=qb,
                duo_head_mask=duo_head_mask,
                k_min_0=k_min_0,
                k_max_0=k_max_0,
                k_cmp=k_cmp,
            )

        causal_mask, anchor_mask, _, q_end = self._causal_tile_bounds(
            n_q, m_q, m_kv, q_offset, qb, q.device
        )
        max_causal_blk = torch.clamp(q_end // blk_sz, max=m_kv - 1)

        if m_kv > self.superblock_threshold:
            cand_fine_mask = self._superblock_candidate_mask(
                q_min,
                q_max,
                k_min,
                k_max,
                max_causal_blk,
                sm_scale,
                k_min_0=k_min_0,
                k_max_0=k_max_0,
            )
        else:
            cand_fine_mask = torch.ones((bsz, h_kv, m_q, m_kv), device=q.device, dtype=torch.bool)

        far_cand_mask = causal_mask & (~anchor_mask) & cand_fine_mask

        if self.config.router_type in ("envelope", "hybrid_cmp"):
            qm_f, qx_f, km_f, kx_f = self._apply_rope_mitigation_to_envelopes(
                q_min, q_max, k_min, k_max, span_tokens=blk_sz
            )
            if qb == 1:
                if qm_f.is_cuda and not qm_f.requires_grad and qm_f.dtype != torch.float64:
                    from kernels.routing_triton import envelope_block_scores_triton

                    z_env = envelope_block_scores_triton(qm_f, km_f, kx_f, sm_scale=sm_scale).to(acc)
                else:
                    z_env = envelope_block_scores(qm_f, km_f, kx_f, sm_scale=sm_scale)
                z_env = z_env.view(bsz, h_kv, g, m_q, m_kv).amax(dim=2)
            elif qm_f.is_cuda and not qm_f.requires_grad and qm_f.dtype != torch.float64:
                from kernels.routing_triton import box_envelope_block_scores_gqa_triton

                z_env = box_envelope_block_scores_gqa_triton(
                    qm_f, qx_f, km_f, kx_f, sm_scale=sm_scale
                ).to(acc)
            else:
                z_env = box_envelope_block_scores(qm_f, qx_f, km_f, kx_f, sm_scale=sm_scale)
                z_env = z_env.view(bsz, h_kv, g, m_q, m_kv).amax(dim=2)

            if self.config.rope_mitigation == "hybrid_center":
                z_mid = self._box_center_scores_gqa(q_min, q_max, k_min, k_max, sm_scale).to(acc)
                lam_c = self.config.envelope_lambda
                z_env = lam_c * z_env + (1.0 - lam_c) * z_mid

            z_env = z_env.masked_fill(~causal_mask, float("-inf"))
            env_mass = torch.softmax(z_env, dim=-1)

            if self.config.router_type == "envelope" or k_cmp is None:
                block_scores = env_mass
            else:
                q_tile_mean = self._compute_q_tile_mean(q, qb, acc)
                z_cmp = (
                    torch.einsum(
                        "bmhgd,bnhd->bhgmn",
                        q_tile_mean.to(acc).view(bsz, m_q, h_kv, g, d),
                        k_cmp.to(acc),
                    )
                    * sm_scale
                )  # [B, H_kv, G, M_q, M_kv]
                z_cmp = z_cmp.masked_fill(~causal_mask.unsqueeze(2), float("-inf"))
                cmp_mass = torch.softmax(z_cmp, dim=-1).mean(dim=2)  # [B, H_kv, M_q, M_kv]
                lam = self.config.envelope_lambda
                block_scores = (1.0 - lam) * cmp_mass + lam * env_mass
        else:
            # DeepSeek-V3.2 style Lightning Indexer
            assert self.lightning_indexer is not None
            if qb == 1:
                q_tile_mean = q
            else:
                pad_q = m_q * qb - n_q
                tok_valid = (
                    (torch.arange(m_q * qb, device=q.device) < n_q)
                    .view(1, m_q, qb, 1, 1)
                    .to(acc)
                )
                tile_denom = tok_valid.sum(dim=2).clamp_min(1.0)
                q_pad = (
                    F.pad(q.to(acc), (0, 0, 0, 0, 0, pad_q), value=0.0)
                    if pad_q > 0
                    else q.to(acc)
                )
                q_tile_mean = (
                    (q_pad.view(bsz, m_q, qb, h_q, d) * tok_valid).sum(dim=2) / tile_denom
                ).to(q.dtype)
            q_tile_kv = q_tile_mean.view(bsz, m_q, h_kv, g, d).mean(dim=3)  # [B, M_q, H_kv, D]
            k_desc = (0.5 * (k_min.to(acc) + k_max.to(acc))).to(q.dtype)
            raw_scores = self.lightning_indexer(q_tile_kv, k_desc)
            raw_scores = raw_scores.masked_fill(~causal_mask, float("-inf"))
            block_scores = torch.softmax(raw_scores, dim=-1)

        # Select far blocks from far_cand_mask
        if duo_head_mask is not None:
            far_cand_mask = far_cand_mask & duo_head_mask.to(q.device).view(1, h_kv, 1, 1)

        far_scores = block_scores.masked_fill(~far_cand_mask, float("-inf"))
        selected_mask = (anchor_mask & causal_mask).expand(bsz, h_kv, m_q, m_kv).clone()

        if self.config.k_max > 0:
            if self.config.selection_mode == "topk":
                k_sel = min(self.config.k_max, m_kv)
                top_vals, top_idx = far_scores.topk(k_sel, dim=-1)
                valid_sel = torch.isfinite(top_vals)
                safe_idx = torch.where(valid_sel, top_idx, m_kv)
                far_sel = torch.zeros(
                    (bsz, h_kv, m_q, m_kv + 1), device=q.device, dtype=torch.bool
                )
                far_sel.scatter_(-1, safe_idx, valid_sel)
                selected_mask = selected_mask | far_sel[..., :m_kv]
            else:
                # Dynamic tau-nucleus selection clamped to [k_min, k_max]
                has_far = far_cand_mask.any(dim=-1, keepdim=True)
                safe_scores = torch.where(has_far, far_scores, 0.0)
                p_far = torch.softmax(safe_scores, dim=-1)
                p_far = torch.where(far_cand_mask, p_far, 0.0)
                sorted_p, sorted_idx = p_far.sort(dim=-1, descending=True)
                cum_before = torch.cumsum(sorted_p, dim=-1) - sorted_p
                rank = torch.arange(m_kv, device=q.device).view(1, 1, 1, m_kv)
                avail_cnt = far_cand_mask.sum(dim=-1, keepdim=True)
                k_min_eff = torch.minimum(
                    torch.full_like(avail_cnt, self.config.k_min), avail_cnt
                )
                k_max_eff = torch.minimum(
                    torch.full_like(avail_cnt, self.config.k_max), avail_cnt
                )
                keep_sorted = (
                    ((cum_before < self.config.nucleus_tau) | (rank < k_min_eff))
                    & (rank < k_max_eff)
                    & (rank < avail_cnt)
                )
                far_sel = torch.zeros_like(selected_mask)
                far_sel.scatter_(-1, sorted_idx, keep_sorted)
                selected_mask = selected_mask | far_sel

        # Union + deduplicate + ascending sort + -1 sentinel pad
        q_span_blks = max(1, math.ceil(qb / blk_sz) + 1)
        k_tot = min(
            m_kv,
            self.config.n_sink_blocks
            + self.config.n_window_blocks
            + q_span_blks
            + self.config.k_max,
        )
        block_ids = torch.arange(m_kv, device=q.device).view(1, 1, 1, m_kv)
        sort_keys = torch.where(selected_mask, block_ids, m_kv)
        sorted_vals = sort_keys.topk(k_tot, dim=-1, largest=False).values
        block_indices = torch.where(sorted_vals < m_kv, sorted_vals, -1).to(torch.int32)

        return RouterOutput(
            block_indices=block_indices,
            block_scores=block_scores.to(q.dtype),
            k_min=k_min,
            k_max=k_max,
            k_cmp=k_cmp,
            v_cmp=v_cmp,
        )
