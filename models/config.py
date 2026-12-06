"""Configuration dataclass and YAML loader for Open-SSA."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal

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
