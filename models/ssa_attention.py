"""Drop-in Subquadratic Sparse Attention (SSAAttention) module for Hugging Face LLMs."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from kernels.autograd import ssa_sparse_attention_triton
from models.config import SSAConfig
from models.rope_yarn import apply_rotary_pos_emb
from models.router import HierarchicalBlockRouter, RouterOutput


def _window_block_indices(
    bsz: int,
    h_kv: int,
    n_q: int,
    m_kv: int,
    q_offset: int,
    q_block_size: int,
    block_size: int,
    n_window_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    """Build [B, H_kv, M_q, K_win] ascending causal sliding-window block indices."""
    m_q = math.ceil(n_q / q_block_size)
    m_idx = torch.arange(m_q, device=device)
    q_start = q_offset + m_idx * q_block_size
    q_end = torch.clamp(q_start + q_block_size - 1, max=q_offset + n_q - 1)
    win_start = torch.clamp((q_start // block_size) - n_window_blocks, min=0)
    win_end = torch.clamp(q_end // block_size, max=m_kv - 1)

    j_idx = torch.arange(m_kv, device=device).view(1, m_kv)
    win_mask = (j_idx >= win_start.view(m_q, 1)) & (j_idx <= win_end.view(m_q, 1))
    k_win = min(m_kv, n_window_blocks + max(1, math.ceil(q_block_size / block_size)) + 1)
    sort_keys = torch.where(win_mask, j_idx, m_kv)
    vals = sort_keys.topk(k_win, dim=-1, largest=False).values
    idx = torch.where(vals < m_kv, vals, -1).to(torch.int32)
    return idx.view(1, 1, m_q, k_win).expand(bsz, h_kv, m_q, k_win).contiguous()


class SSAAttention(nn.Module):
    """Drop-in replacement for Qwen3Attention / LlamaAttention using Triton SSA."""

    def __init__(
        self,
        ssa_config: SSAConfig,
        layer_idx: int,
        hidden_size: int,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        o_proj: nn.Module,
        q_norm: nn.Module | None = None,
        k_norm: nn.Module | None = None,
        superblock_threshold: int | None = None,
        has_q_gate: bool = False,
        ssa_layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.ssa_config = ssa_config
        self.layer_idx = layer_idx
        self.ssa_layer_idx = layer_idx if ssa_layer_idx is None else ssa_layer_idx
        self.has_q_gate = has_q_gate
        self.hidden_size = hidden_size
        self.num_heads = ssa_config.num_attention_heads
        self.num_key_value_heads = ssa_config.num_key_value_heads
        self.head_dim = ssa_config.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.q_norm = q_norm
        self.k_norm = k_norm

        ref_param = next(q_proj.parameters(), None)
        dev = ref_param.device if ref_param is not None else torch.device("cpu")
        dt = (
            ref_param.dtype
            if (
                ref_param is not None
                and ref_param.dtype in (torch.float16, torch.bfloat16, torch.float32)
            )
            else torch.bfloat16
        )

        self.router = HierarchicalBlockRouter(
            ssa_config,
            superblock_threshold=superblock_threshold,
            top_k_superblocks=ssa_config.top_k_superblocks,
        ).to(device=dev, dtype=dt)

        if ssa_config.fusion_mode == "gated_tripath":
            self.gate_proj: nn.Linear | None = nn.Linear(
                hidden_size, self.num_heads * 3, bias=True, device=dev, dtype=dt
            )
            with torch.no_grad():
                nn.init.normal_(self.gate_proj.weight, std=0.02)
                bias_pattern = torch.tensor([-2.0, 2.0, -2.0], device=dev, dtype=dt)
                self.gate_proj.bias.copy_(bias_pattern.repeat(self.num_heads))
        else:
            self.gate_proj = None

        self.register_buffer("duo_head_mask", None, persistent=False)
        self.store_router_output = False
        self.last_router_output: RouterOutput | None = None
        self.store_teacher_qk = False
        self.last_teacher_qk: tuple[torch.Tensor, torch.Tensor] | None = None
        self.capture_last_q = False
        self.last_q: torch.Tensor | None = None

    def clear_cached_diagnostics(self) -> None:
        """Release cached router outputs and teacher Q/K tensors to avoid graph retention."""
        self.last_router_output = None
        self.last_teacher_qk = None
        self.last_q = None

    def _run_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        q_offset: int,
        q_block_size: int,
    ) -> torch.Tensor:
        blk_sz = self.ssa_config.block_size
        if q.is_cuda and blk_sz >= 16 and q.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return ssa_sparse_attention_triton(
                q,
                k,
                v,
                block_indices,
                blk_sz,
                sm_scale=self.scaling,
                causal=True,
                q_offset=q_offset,
                q_block_size=q_block_size,
            )
        from kernels.reference import ssa_sparse_attention_ref

        out = ssa_sparse_attention_ref(
            q,
            k,
            v,
            block_indices,
            blk_sz,
            sm_scale=self.scaling,
            causal=True,
            q_offset=q_offset,
            q_block_size=q_block_size,
            return_lse=False,
        )
        assert isinstance(out, torch.Tensor)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Any | None = None,
        past_key_values: Any | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, n_q, _ = hidden_states.shape
        q_shape = (bsz, n_q, self.num_heads, self.head_dim)
        kv_shape = (bsz, n_q, self.num_key_value_heads, self.head_dim)

        if self.has_q_gate:
            q_raw = self.q_proj(hidden_states).view(bsz, n_q, self.num_heads, self.head_dim * 2)
            q, q_gate = torch.chunk(q_raw, 2, dim=-1)
            q_gate = q_gate.reshape(bsz, n_q, self.num_heads * self.head_dim)
        else:
            q = self.q_proj(hidden_states).view(q_shape)
            q_gate = None
        k = self.k_proj(hidden_states).view(kv_shape)
        v = self.v_proj(hidden_states).view(kv_shape)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        # Apply HF RoPE in [B, H, N, D] layout then transpose to [B, N, H, D]
        cos, sin = position_embeddings
        q_hf, k_hf = apply_rotary_pos_emb(
            q.transpose(1, 2), k.transpose(1, 2), cos, sin, unsqueeze_dim=1
        )
        q = q_hf.transpose(1, 2).contiguous()
        k = k_hf.transpose(1, 2).contiguous()
        v = v.contiguous()
        if self.store_teacher_qk:
            self.last_teacher_qk = (q.detach(), k.detach())
        if self.capture_last_q:
            self.last_q = q[:, -1:, :, :].detach()

        active_cache = cache if cache is not None else past_key_values
        blk_sz = self.ssa_config.block_size
        qb = 1 if n_q == 1 else blk_sz

        if active_cache is not None and (
            hasattr(active_cache, "ssa_cache")
            or hasattr(active_cache, "_open_ssa_cache")
            or hasattr(active_cache, "append")
        ):
            # Paged Hierarchical SSA KV Cache path
            if hasattr(active_cache, "ssa_cache"):
                ssa_cache = active_cache.ssa_cache
            elif hasattr(active_cache, "_open_ssa_cache"):
                ssa_cache = active_cache._open_ssa_cache
            else:
                ssa_cache = active_cache
            cache_l_idx = self.ssa_layer_idx
            q_offset = ssa_cache.seq_len(cache_l_idx)
            ssa_cache.append(cache_l_idx, k, v)
            cur_len = ssa_cache.seq_len(cache_l_idx)
            k_min, k_max = ssa_cache.get_envelopes(cache_l_idx)
            k_min_0, k_max_0 = ssa_cache.get_superblock_envelopes(cache_l_idx)
            k_cmp = (
                ssa_cache.get_k_landmarks(cache_l_idx)
                if self.ssa_config.router_type == "hybrid_cmp"
                else None
            )
            need_scores = self.store_router_output or (not ssa_cache._is_direct_ret_map)

            rout = self.router.route_from_envelopes(
                q,
                k_min,
                k_max,
                seq_len_kv=cur_len,
                q_offset=q_offset,
                q_block_size=qb,
                duo_head_mask=self.duo_head_mask,
                k_cmp=k_cmp,
                k_min_0=k_min_0,
                k_max_0=k_max_0,
                return_scores=need_scores,
            )
            if not ssa_cache._is_direct_ret_map:
                ssa_cache.update_utility(cache_l_idx, rout.block_indices, rout.block_scores)
            o_sel = ssa_cache.attend(
                cache_l_idx,
                q,
                rout.block_indices,
                q_offset=q_offset,
                causal=True,
                q_block_size=qb,
            )
            assert isinstance(o_sel, torch.Tensor)
            out = o_sel
        else:
            # Uncached / training path (or standard HF DynamicCache fallback)
            if active_cache is not None and hasattr(active_cache, "update"):
                k_upd, v_upd = active_cache.update(
                    k.transpose(1, 2), v.transpose(1, 2), self.layer_idx, kwargs=kwargs
                )
                k = k_upd.transpose(1, 2).contiguous()
                v = v_upd.transpose(1, 2).contiguous()
                q_offset = k.shape[1] - n_q
            else:
                q_offset = 0

            rout = self.router(
                q,
                k,
                v,
                q_offset=q_offset,
                q_block_size=qb,
                duo_head_mask=self.duo_head_mask,
                return_scores=(self.store_router_output or self.training),
            )
            o_sel = self._run_sparse(q, k, v, rout.block_indices, q_offset, qb)

            if self.ssa_config.fusion_mode == "gated_tripath":
                from kernels.reference import (
                    ssa_compressed_attention_ref,
                    ssa_sliding_window_ref,
                )

                assert self.gate_proj is not None
                assert rout.k_cmp is not None and rout.v_cmp is not None
                o_cmp = ssa_compressed_attention_ref(
                    q,
                    rout.k_cmp,
                    rout.v_cmp,
                    blk_sz,
                    sm_scale=self.scaling,
                    causal=True,
                    q_offset=q_offset,
                )
                if q.is_cuda:
                    win_idx = _window_block_indices(
                        bsz,
                        self.num_key_value_heads,
                        n_q,
                        math.ceil(k.shape[1] / blk_sz),
                        q_offset,
                        qb,
                        blk_sz,
                        self.ssa_config.n_window_blocks,
                        q.device,
                    )
                    o_win = self._run_sparse(q, k, v, win_idx, q_offset, qb)
                else:
                    o_win = ssa_sliding_window_ref(
                        q,
                        k,
                        v,
                        window_tokens=self.ssa_config.n_window_blocks * blk_sz,
                        sm_scale=self.scaling,
                        causal=True,
                        q_offset=q_offset,
                    )
                gates = torch.sigmoid(self.gate_proj(hidden_states)).view(
                    bsz, n_q, self.num_heads, 3
                )
                g_cmp, g_sel, g_win = gates.unbind(dim=-1)
                out = (
                    g_cmp.unsqueeze(-1) * o_cmp
                    + g_sel.unsqueeze(-1) * o_sel
                    + g_win.unsqueeze(-1) * o_win
                )
            else:
                out = o_sel

        if self.store_router_output:
            self.last_router_output = rout

        flat_out = out.reshape(bsz, n_q, self.num_heads * self.head_dim).contiguous()
        if q_gate is not None:
            flat_out = flat_out * torch.sigmoid(q_gate)
        attn_out = self.o_proj(flat_out)
        return attn_out, None
