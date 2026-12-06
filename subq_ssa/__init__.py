"""Open-SSA: Drop-in 1M-context sparse attention and asymmetric INT8 KV archive."""

from __future__ import annotations

from models.config import SSAConfig
from models.hf_patch import (
    HFSSACache,
    HybridHFSSACache,
    apply_yarn_to_hf_model,
    create_ssa_cache_for_model,
    patch_hf_model_with_ssa,
)
from models.kv_cache import SSAKVCache
from models.ssa_attention import SSAAttention

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SSAConfig",
    "SSAKVCache",
    "SSAAttention",
    "HFSSACache",
    "HybridHFSSACache",
    "patch_hf_model_with_ssa",
    "create_ssa_cache_for_model",
    "apply_yarn_to_hf_model",
]
