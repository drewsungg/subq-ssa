"""Configuration dataclass and YAML loader for Open-SSA."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class SSAConfig:
    """Configuration for Subquadratic Sparse Attention and hierarchical KV cache."""

    # Base model dimensions (defaults match Qwen/Qwen3-8B)
    base_model_id: str = "Qwen/Qwen3-8B"
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    qk_norm: bool = True

    # SSA block & routing parameters
    block_size: int = 64
    superblock_size: int = 4096
    n_sink_blocks: int = 1
    n_window_blocks: int = 8
    k_min: int = 16
    k_max: int = 128
    selection_mode: Literal["topk", "nucleus"] = "topk"
    nucleus_tau: float = 0.95
    router_type: Literal["envelope", "hybrid_cmp", "lightning_fp8"] = "hybrid_cmp"
    envelope_lambda: float = 0.5
    fusion_mode: Literal["unified", "gated_tripath"] = "unified"

    # KV cache & 2025-2026 efficiency upgrades
    enable_duo_attention: bool = True
    kv_dtype: Literal["bf16", "fp8", "int8", "int4"] = "fp8"
    kv_backend: Literal["auto", "unified_zero_copy", "offload_lossless", "evict_sublinear"] = "auto"
    gpu_hot_blocks_per_head: int = 512
    bf16_recent_blocks: int = 0
    max_context_length: int = 4_194_304

    # 2-level superblock & RoPE bounding-box mitigations (Phase 3)
    superblock_threshold: int = 4096
    top_k_superblocks: int = 16
    rope_mitigation: Literal["none", "freq_mask", "pair_norm", "hybrid_center"] = "none"
    rope_theta: float = 10_000_000.0
    rope_partial_factor: float = 1.0
    rope_wrap_rad: float = math.pi

    def __post_init__(self) -> None:
        if self.num_key_value_heads <= 0 or self.num_attention_heads <= 0:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.block_size <= 0 or (self.block_size & (self.block_size - 1)) != 0:
            raise ValueError(f"block_size ({self.block_size}) must be a positive power of 2.")
        if self.superblock_size <= 0 or self.superblock_size % self.block_size != 0:
            raise ValueError(
                f"superblock_size ({self.superblock_size}) must be a positive multiple of "
                f"block_size ({self.block_size})."
            )
        if not (0 <= self.k_min <= self.k_max):
            raise ValueError(f"Require 0 <= k_min ({self.k_min}) <= k_max ({self.k_max}).")
        if not (0.0 <= self.envelope_lambda <= 1.0):
            raise ValueError(f"envelope_lambda ({self.envelope_lambda}) must be in [0.0, 1.0].")
        if not (0.0 < self.nucleus_tau <= 1.0):
            raise ValueError(f"nucleus_tau ({self.nucleus_tau}) must be in (0.0, 1.0].")
        if self.bf16_recent_blocks < 0:
            raise ValueError(f"bf16_recent_blocks ({self.bf16_recent_blocks}) must be >= 0.")
        if self.superblock_threshold < 1:
            raise ValueError(f"superblock_threshold ({self.superblock_threshold}) must be >= 1.")
        if self.top_k_superblocks < 1:
            raise ValueError(f"top_k_superblocks ({self.top_k_superblocks}) must be >= 1.")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta ({self.rope_theta}) must be positive.")
        if not (0.0 < self.rope_partial_factor <= 1.0):
            raise ValueError(f"rope_partial_factor ({self.rope_partial_factor}) must be in (0.0, 1.0].")
        if self.rope_wrap_rad <= 0.0:
            raise ValueError(f"rope_wrap_rad ({self.rope_wrap_rad}) must be positive.")

    @property
    def gqa_group_size(self) -> int:
        """Number of query heads sharing each KV head."""
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SSAConfig":
        """Load and validate an SSAConfig from a YAML file."""
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping in YAML config {path}, got {type(raw).__name__}.")
        return cls(**raw)

    @classmethod
    def from_hf_model(cls, model_or_config: Any, **overrides: Any) -> "SSAConfig":
        """Build a v0.1 H100-verified SSAConfig directly from a HuggingFace model or config."""
        cfg = getattr(model_or_config, "config", model_or_config)
        text_cfg = getattr(cfg, "text_config", cfg)

        num_layers = int(getattr(text_cfg, "num_hidden_layers"))
        num_heads = int(getattr(text_cfg, "num_attention_heads"))
        num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", num_heads))
        head_dim = int(
            getattr(text_cfg, "head_dim", None)
            or (int(getattr(text_cfg, "hidden_size")) // num_heads)
        )
        rope_params = getattr(text_cfg, "rope_parameters", None) or {}
        rope_theta = float(
            rope_params.get("rope_theta", getattr(text_cfg, "rope_theta", 10_000_000.0))
        )

        # Detect QK-norm from layer 0 when a model instance is passed
        qk_norm = bool(getattr(text_cfg, "qk_norm", False))
        inner = getattr(model_or_config, "model", model_or_config)
        backbone = getattr(inner, "language_model", inner)
        layers = getattr(backbone, "layers", None)
        if layers is not None and len(layers) > 0:
            attn0 = getattr(layers[0], "self_attn", None)
            if attn0 is not None:
                qk_norm = getattr(attn0, "q_norm", None) is not None

        kwargs: dict[str, Any] = {
            "base_model_id": str(getattr(cfg, "_name_or_path", "custom") or "custom"),
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "qk_norm": qk_norm,
            "block_size": 64,
            "superblock_size": 1024,
            "top_k_superblocks": 64,
            "n_sink_blocks": 1,
            "n_window_blocks": 8,
            "k_min": 16,
            "k_max": 64,
            "router_type": "envelope",
            "envelope_lambda": 0.5,
            "rope_mitigation": "hybrid_center",
            "rope_theta": rope_theta,
            "fusion_mode": "unified",
            "kv_dtype": "int8",
            "kv_backend": "unified_zero_copy",
            "bf16_recent_blocks": 0,
            "enable_duo_attention": False,
            "max_context_length": 1_048_576,
        }
        kwargs.update(overrides)
        return cls(**kwargs)
