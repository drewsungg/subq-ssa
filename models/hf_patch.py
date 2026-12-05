"""Non-invasive Hugging Face Transformers attention & RoPE patching for Open-SSA."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from transformers.cache_utils import Cache, DynamicCache

from models.config import SSAConfig
from models.kv_cache import SSAKVCache
from models.rope_yarn import YaRNRotaryEmbedding
from models.ssa_attention import SSAAttention


class HFSSACache(Cache):
    """Hugging Face Cache adapter wrapping SSAKVCache for forward() and generate()."""

    def __init__(self, ssa_cache: SSAKVCache) -> None:
        super().__init__(layers=[])
        self.ssa_cache = ssa_cache

    @property
    def is_initialized(self) -> bool:
        return self.ssa_cache.seq_len(0) > 0

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * self.ssa_cache.num_layers

    def __len__(self) -> int:
        return self.ssa_cache.num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= self.ssa_cache.num_layers:
            return 0
        return self.ssa_cache.seq_len(layer_idx)

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.ssa_cache.max_seq_len

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        kv_length = self.get_seq_length(layer_idx) + query_length
        return kv_length, 0

    def crop(self, max_length: int) -> None:
        for l_idx in range(self.ssa_cache.num_layers):
            if self.ssa_cache._seq_lens[l_idx] > max_length:
                self.ssa_cache._seq_lens[l_idx] = max_length

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self.ssa_cache.batch_size == 1:
            return
        raise NotImplementedError("Beam search >1 reordering not yet supported for SSAKVCache.")


class HybridHFSSACache(DynamicCache):
    """Hybrid HF DynamicCache for models mixing linear_attention (DeltaNet) + Open-SSA."""

    def __init__(self, config: Any, ssa_cache: SSAKVCache) -> None:
        super().__init__(config=config)
        self._open_ssa_cache = ssa_cache

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._open_ssa_cache.seq_len(0)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.get_seq_length(layer_idx) + query_length, 0


def _resolve_text_backbone_and_config(model: nn.Module):
    """Resolve text backbone module and text config for both CausalLM and multimodal VL/MoE models."""
    inner = model.model if hasattr(model, "model") else model
    backbone = inner.language_model if hasattr(inner, "language_model") else inner
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    return backbone, text_cfg


def get_effective_orig_max_position_embeddings(text_cfg: Any) -> int:
    """Resolve true native RoPE horizon (respecting Qwen2.5-1M dual_chunk_attention_config)."""
    dca = getattr(text_cfg, "dual_chunk_attention_config", None)
    if isinstance(dca, dict) and "original_max_position_embeddings" in dca:
        return int(dca["original_max_position_embeddings"])
    return int(getattr(text_cfg, "max_position_embeddings", 32_768))


def apply_yarn_to_hf_model(
    model: nn.Module,
    max_context_length: int,
    *,
    orig_max_position_embeddings: int | None = None,
    ssa_active_tokens: int | None = None,
) -> bool:
    """Apply YaRN RoPE scaling to a HF model (usable on BOTH dense FA2 baselines and Open-SSA).

    Returns True if YaRN was applied, or False when skipped because the model uses M-RoPE
    (e.g., Qwen4 native 1M) or already natively supports `max_context_length`.
    """
    backbone, text_cfg = _resolve_text_backbone_and_config(model)
    if not hasattr(backbone, "rotary_emb") or text_cfg is None:
        return False
    if hasattr(backbone.rotary_emb, "mrope_section"):
        # Preserve native M-RoPE (e.g., Qwen4-35B-A3B already supports 1,048,576 natively)
        return False

    orig_max_pos = (
        get_effective_orig_max_position_embeddings(text_cfg)
        if orig_max_position_embeddings is None
        else int(orig_max_position_embeddings)
    )
    if max_context_length <= orig_max_pos:
        return False

    rope_params = getattr(text_cfg, "rope_parameters", None) or {}
    rope_theta = float(
        rope_params.get("rope_theta", getattr(text_cfg, "rope_theta", 1_000_000.0))
    )
    head_dim = int(
        getattr(text_cfg, "head_dim", None)
        or (int(text_cfg.hidden_size) // int(text_cfg.num_attention_heads))
    )
    yarn_emb = YaRNRotaryEmbedding(
        head_dim=head_dim,
        base=rope_theta,
        original_max_position_embeddings=orig_max_pos,
        max_position_embeddings=max_context_length,
        ssa_active_tokens=ssa_active_tokens,
    )
    ref_param = next(backbone.parameters(), None)
    if ref_param is not None:
        yarn_emb = yarn_emb.to(device=ref_param.device)
    backbone.rotary_emb = yarn_emb
    text_cfg.max_position_embeddings = max_context_length
    return True


def patch_hf_model_with_ssa(
    model: nn.Module,
    ssa_config: SSAConfig,
    apply_yarn: bool = False,
    orig_max_position_embeddings: int | None = None,
    ssa_active_tokens: int | None = None,
    layer_indices: Sequence[int] | None = None,
    superblock_threshold: int | None = None,
) -> nn.Module:
    """Replace attention layers (and optionally RoPE) on a HF CausalLM/VLM with Open-SSA."""
    backbone, text_cfg = _resolve_text_backbone_and_config(model)
    layers = backbone.layers
    layer_types = getattr(text_cfg, "layer_types", None)

    if layer_indices is not None:
        target_set = set(layer_indices)
    elif layer_types is not None:
        target_set = {
            i for i, lt in enumerate(layer_types) if lt in ("full_attention", "indexed_attention")
        }
    else:
        target_set = set(range(len(layers)))

    if text_cfg is not None:
        text_cfg._attn_implementation = "sdpa"
    if hasattr(model, "config"):
        model.config._attn_implementation = "sdpa"

    hidden_size = int(text_cfg.hidden_size)
    ssa_idx = 0
    for idx, layer in enumerate(layers):
        if idx not in target_set:
            continue
        orig_attn = layer.self_attn
        q_out_dim = getattr(orig_attn.q_proj, "out_features", None)
        if q_out_dim is None and hasattr(orig_attn.q_proj, "weight"):
            q_out_dim = int(orig_attn.q_proj.weight.shape[0])
        has_q_gate = q_out_dim == ssa_config.num_attention_heads * ssa_config.head_dim * 2
        layer.self_attn = SSAAttention(
            ssa_config=ssa_config,
            layer_idx=idx,
            hidden_size=hidden_size,
            q_proj=orig_attn.q_proj,
            k_proj=orig_attn.k_proj,
            v_proj=orig_attn.v_proj,
            o_proj=orig_attn.o_proj,
            q_norm=getattr(orig_attn, "q_norm", None),
            k_norm=getattr(orig_attn, "k_norm", None),
            superblock_threshold=superblock_threshold,
            has_q_gate=has_q_gate,
            ssa_layer_idx=ssa_idx,
        )
        ssa_idx += 1

    if apply_yarn:
        apply_yarn_to_hf_model(
            model,
            max_context_length=ssa_config.max_context_length,
            orig_max_position_embeddings=orig_max_position_embeddings,
            ssa_active_tokens=ssa_active_tokens,
        )

    inv_freq = getattr(getattr(backbone, "rotary_emb", None), "inv_freq", None)
    if isinstance(inv_freq, torch.Tensor):
        for idx, layer in enumerate(layers):
            if idx in target_set and isinstance(layer.self_attn, SSAAttention):
                layer.self_attn.router.set_rope_inv_freq(inv_freq)

    model._ssa_config = ssa_config  # type: ignore[attr-defined]
    model._ssa_num_layers = ssa_idx  # type: ignore[attr-defined]
    return model


def create_ssa_cache_for_model(
    model: nn.Module,
    ssa_config: SSAConfig,
    batch_size: int = 1,
    max_seq_len: int | None = None,
    gpu_hot_blocks_per_head: int | None = None,
    allocate_landmarks: bool | None = None,
    duo_head_mask: torch.Tensor | None = None,
) -> HFSSACache | HybridHFSSACache:
    """Create a matching HFSSACache (or HybridHFSSACache for DeltaNet+SSA) on the model's device."""
    ref_param = next(model.parameters())
    backbone, text_cfg = _resolve_text_backbone_and_config(model)
    num_layers = getattr(model, "_ssa_num_layers", len(backbone.layers))
    ssa_cache = SSAKVCache(
        config=ssa_config,
        batch_size=batch_size,
        device=ref_param.device,
        max_seq_len=max_seq_len,
        num_layers=num_layers,
        gpu_hot_blocks_per_head=gpu_hot_blocks_per_head,
        allocate_landmarks=allocate_landmarks,
        duo_head_mask=duo_head_mask,
    )
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is not None and "linear_attention" in layer_types:
        return HybridHFSSACache(config=text_cfg, ssa_cache=ssa_cache)
    return HFSSACache(ssa_cache)
