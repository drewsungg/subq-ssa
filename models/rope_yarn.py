"""YaRN Rotary Position Embeddings for 1M-4M ultra-long-context scaling."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    """Inverse-frequency dimension index matching `num_rotations` cycles."""
    return (
        dim * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))
    ) / (2.0 * math.log(base))


def find_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> tuple[int, int]:
    """Return clamped [low, high] dimension indices for YaRN frequency ramping."""
    low = math.floor(find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0 or mscale == 0.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def compute_yarn_inv_freq(
    head_dim: int,
    base: float = 1_000_000.0,
    original_max_position_embeddings: int = 32_768,
    max_position_embeddings: int = 4_194_304,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    mscale: float = 1.0,
    mscale_all_dim: float = 0.0,
    ssa_active_tokens: int | None = None,
) -> tuple[torch.Tensor, float]:
    """Compute YaRN NTK-by-parts inverse frequencies and attention temperature scaling."""
    pos_freqs = base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    inv_freq_extrapolation = 1.0 / pos_freqs

    factor = max_position_embeddings / float(original_max_position_embeddings)
    if factor <= 1.0:
        return inv_freq_extrapolation, 1.0

    inv_freq_interpolation = 1.0 / (factor * pos_freqs)
    low, high = find_correction_range(
        beta_fast, beta_slow, head_dim, base, original_max_position_embeddings
    )
    if low == high:
        high += 0.001

    dim_idx = torch.arange(head_dim // 2, dtype=torch.float32)
    linear_func = (dim_idx - low) / (high - low)
    ramp_func = torch.clamp(linear_func, 0.0, 1.0)
    inv_freq = (
        inv_freq_interpolation * ramp_func
        + inv_freq_extrapolation * (1.0 - ramp_func)
    )

    eff_scale = (
        max(1.0, ssa_active_tokens / float(original_max_position_embeddings))
        if ssa_active_tokens is not None
        else factor
    )
    attention_scaling = _yarn_get_mscale(eff_scale, mscale) / _yarn_get_mscale(
        eff_scale, mscale_all_dim
    )
    return inv_freq, float(attention_scaling)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply HF-compatible rotary position embeddings (full or partial) to [B, H, N, D] q and k."""
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos_u.shape[-1]
    if rotary_dim < q.shape[-1]:
        q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        q_embed = torch.cat(((q_rot * cos_u) + (rotate_half(q_rot) * sin_u), q_pass), dim=-1)
        k_embed = torch.cat(((k_rot * cos_u) + (rotate_half(k_rot) * sin_u), k_pass), dim=-1)
        return q_embed, k_embed
    q_embed = (q * cos_u) + (rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (rotate_half(k) * sin_u)
    return q_embed, k_embed


class YaRNRotaryEmbedding(nn.Module):
    """Drop-in replacement for Qwen3RotaryEmbedding supporting 1M-4M YaRN scaling."""

    def __init__(
        self,
        head_dim: int,
        base: float = 1_000_000.0,
        original_max_position_embeddings: int = 32_768,
        max_position_embeddings: int = 4_194_304,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        mscale: float = 1.0,
        mscale_all_dim: float = 0.0,
        ssa_active_tokens: int | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.original_max_seq_len = original_max_position_embeddings
        self.max_seq_len_cached = max_position_embeddings
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.mscale = mscale
        self.mscale_all_dim = mscale_all_dim
        self.ssa_active_tokens = ssa_active_tokens

        inv_freq, self.attention_scaling = compute_yarn_inv_freq(
            head_dim=head_dim,
            base=base,
            original_max_position_embeddings=original_max_position_embeddings,
            max_position_embeddings=max_position_embeddings,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            mscale=mscale,
            mscale_all_dim=mscale_all_dim,
            ssa_active_tokens=ssa_active_tokens,
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def update_max_position_embeddings(
        self,
        max_position_embeddings: int,
        ssa_active_tokens: int | None = None,
    ) -> None:
        """Recompute YaRN inverse frequencies and temperature scaling for a new context length."""
        if ssa_active_tokens is not None:
            self.ssa_active_tokens = ssa_active_tokens
        inv_freq, self.attention_scaling = compute_yarn_inv_freq(
            head_dim=self.head_dim,
            base=self.base,
            original_max_position_embeddings=self.original_max_seq_len,
            max_position_embeddings=max_position_embeddings,
            beta_fast=self.beta_fast,
            beta_slow=self.beta_slow,
            mscale=self.mscale,
            mscale_all_dim=self.mscale_all_dim,
            ssa_active_tokens=self.ssa_active_tokens,
        )
        inv_freq = inv_freq.to(device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        self.inv_freq.copy_(inv_freq)
        self.max_seq_len_cached = max_position_embeddings

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (cos, sin) of shape [B, N, D] in x.dtype."""
        freqs = position_ids[..., None].float() * self.inv_freq.to(
            device=x.device, dtype=torch.float32
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
