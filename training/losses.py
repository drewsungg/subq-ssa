"""Training losses, teacher block mass, and freezing utilities for Open-SSA."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ssa_attention import SSAAttention


@torch.no_grad()
def compute_teacher_block_mass(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int,
    q_block_size: int | None = None,
    q_offset: int = 0,
    sm_scale: float | None = None,
    causal: bool = True,
    q_chunk_tokens: int = 512,
) -> torch.Tensor:
    """Compute exact dense causal block-level attention probability mass [B, H_kv, M_q, M_kv]."""
    bsz, n_q, h_q, d = q.shape
    n_kv = k.shape[1]
    h_kv = k.shape[2]
    g = h_q // h_kv
    qb = (1 if n_q == 1 else block_size) if q_block_size is None else q_block_size
    m_q = math.ceil(n_q / qb)
    m_kv = math.ceil(n_kv / block_size)
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)

    k_f = k.float()  # [B, N_kv, H_kv, D]
    k_pos = torch.arange(n_kv, device=q.device)
    pad_kv = m_kv * block_size - n_kv

    tiles_per_chunk = max(1, q_chunk_tokens // qb)
    chunks: list[torch.Tensor] = []

    for m_start in range(0, m_q, tiles_per_chunk):
        m_end = min(m_q, m_start + tiles_per_chunk)
        m_chunk = m_end - m_start
        t_start = m_start * qb
        t_end = min(n_q, m_end * qb)
        t_len = t_end - t_start

        q_sub_f = q[:, t_start:t_end].float().view(bsz, t_len, h_kv, g, d)
        # [B, H_kv, G, t_len, N_kv]
        logits = torch.einsum("bthgd,bshd->bhgts", q_sub_f, k_f) * scale

        if causal:
            q_pos = q_offset + torch.arange(t_start, t_end, device=q.device)
            causal_tok = k_pos.view(1, n_kv) <= q_pos.view(t_len, 1)
            logits = logits.masked_fill(~causal_tok.view(1, 1, 1, t_len, n_kv), float("-inf"))

        probs = torch.softmax(logits, dim=-1)
        if causal:
            # Guard rows where all keys are masked (e.g., if q_offset < 0, though not expected)
            probs = torch.nan_to_num(probs, nan=0.0)

        if pad_kv > 0:
            probs = F.pad(probs, (0, pad_kv), value=0.0)

        # Sum over tokens in each KV block, mean over GQA heads -> [B, H_kv, t_len, M_kv]
        blk_probs = probs.view(bsz, h_kv, g, t_len, m_kv, block_size).sum(dim=-1).mean(dim=2)

        pad_q = m_chunk * qb - t_len
        if pad_q > 0:
            blk_probs = F.pad(blk_probs, (0, 0, 0, pad_q), value=0.0)

        tok_valid = (torch.arange(m_chunk * qb, device=q.device) < t_len).view(
            1, 1, m_chunk, qb, 1
        ).float()
        tile_denom = tok_valid.sum(dim=3).clamp_min(1.0)  # [1, 1, m_chunk, 1]
        tile_mass = (blk_probs.view(bsz, h_kv, m_chunk, qb, m_kv) * tok_valid).sum(
            dim=3
        ) / tile_denom
        chunks.append(tile_mass)

    return torch.cat(chunks, dim=2).detach()


def router_kl_distillation_loss(
    student_block_scores: torch.Tensor,
    teacher_block_mass: torch.Tensor,
    causal_mask: torch.Tensor | None = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute D_KL(p_teacher || p_student) over valid causal block positions."""
    p_t_in = teacher_block_mass.float()
    p_s_in = student_block_scores.float()

    if causal_mask is not None:
        valid_mask = causal_mask.to(device=p_t_in.device, dtype=torch.bool).expand_as(p_t_in)
    else:
        valid_mask = (p_t_in > 0.0) | (p_s_in.detach() > 0.0)

    p_t_masked = torch.where(valid_mask, p_t_in.clamp_min(0.0), 0.0)
    t_sum = p_t_masked.sum(dim=-1, keepdim=True)
    has_mass = t_sum > 0.0
    p_t = torch.where(has_mass, p_t_masked / t_sum.clamp_min(eps), 0.0)

    p_s_raw = torch.where(valid_mask, p_s_in.clamp_min(eps), 0.0)
    s_sum = p_s_raw.sum(dim=-1, keepdim=True).clamp_min(eps)
    p_s = p_s_raw / s_sum

    kl_elem = torch.where(
        valid_mask & (p_t > 0.0),
        p_t * (torch.log(p_t.clamp_min(eps)) - torch.log(p_s.clamp_min(eps))),
        0.0,
    )
    row_kl = kl_elem.sum(dim=-1)
    active_rows = has_mass.squeeze(-1)
    if active_rows.any():
        return row_kl[active_rows].mean()
    return row_kl.mean()


def compute_ssa_training_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    router_kl_losses: Sequence[torch.Tensor] | None = None,
    kl_weight: float = 0.1,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine shifted causal LM cross-entropy with optional router KL distillation."""
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = labels[:, 1:].contiguous()
    lm_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
    )

    if router_kl_losses and kl_weight > 0.0:
        kl_loss = torch.stack([k.float() for k in router_kl_losses]).mean()
        total_loss = lm_loss + kl_weight * kl_loss
        kl_val = float(kl_loss.detach().item())
    else:
        total_loss = lm_loss
        kl_val = 0.0

    metrics = {
        "total_loss": float(total_loss.detach().item()),
        "lm_loss": float(lm_loss.detach().item()),
        "kl_loss": kl_val,
    }
    return total_loss, metrics


def get_ssa_attention_modules(model: nn.Module) -> list[SSAAttention]:
    """Return all SSAAttention submodules in model order."""
    return [m for m in model.modules() if isinstance(m, SSAAttention)]


def freeze_backbone_for_router_distillation(
    model: nn.Module,
    train_gates: bool = False,
) -> list[nn.Parameter]:
    """Freeze all backbone weights, leaving only SSA router (and optional gate_proj) trainable."""
    for p in model.parameters():
        p.requires_grad = False

    trainable: list[nn.Parameter] = []
    for attn in get_ssa_attention_modules(model):
        for p in attn.router.parameters():
            p.requires_grad = True
            trainable.append(p)
        if train_gates and attn.gate_proj is not None:
            for p in attn.gate_proj.parameters():
                p.requires_grad = True
                trainable.append(p)

    if not trainable:
        raise ValueError(
            "No trainable router parameters found. Ensure model is patched with a trainable router "
            "(e.g., router_type='lightning_fp8' or 'hybrid_cmp')."
        )
    return trainable


def unfreeze_model_for_sparse_adapt(
    model: nn.Module,
    train_only_attn_and_router: bool = False,
) -> list[nn.Parameter]:
    """Enable gradients for Stage-2 sparse adaptation."""
    if not train_only_attn_and_router:
        for p in model.parameters():
            p.requires_grad = True
        return [p for p in model.parameters() if p.requires_grad]

    for p in model.parameters():
        p.requires_grad = False
    trainable: list[nn.Parameter] = []
    for attn in get_ssa_attention_modules(model):
        for p in attn.parameters():
            p.requires_grad = True
            trainable.append(p)
    return trainable
