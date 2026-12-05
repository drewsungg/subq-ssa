"""Model configuration, hierarchical router, KV cache, and HF patching for Open-SSA."""

from .config import SSAConfig
from .hf_patch import (
    HFSSACache,
    HybridHFSSACache,
    apply_yarn_to_hf_model,
    create_ssa_cache_for_model,
    get_effective_orig_max_position_embeddings,
    patch_hf_model_with_ssa,
)
from .kv_cache import SSAKVCache, resolve_kv_backend
from .rope_yarn import YaRNRotaryEmbedding, apply_rotary_pos_emb, compute_yarn_inv_freq
from .router import (
    BlockLandmarkCompressor,
    HierarchicalBlockRouter,
    LightningIndexer,
    RouterOutput,
    compute_block_envelopes,
    compute_superblock_envelopes,
    envelope_block_scores,
)
from .ssa_attention import SSAAttention

__all__ = [
    "BlockLandmarkCompressor",
    "HFSSACache",
    "HybridHFSSACache",
    "HierarchicalBlockRouter",
    "LightningIndexer",
    "RouterOutput",
    "SSAAttention",
    "SSAConfig",
    "SSAKVCache",
    "YaRNRotaryEmbedding",
    "apply_rotary_pos_emb",
    "apply_yarn_to_hf_model",
    "compute_block_envelopes",
    "compute_superblock_envelopes",
    "compute_yarn_inv_freq",
    "create_ssa_cache_for_model",
    "envelope_block_scores",
    "get_effective_orig_max_position_embeddings",
    "patch_hf_model_with_ssa",
    "resolve_kv_backend",
]
