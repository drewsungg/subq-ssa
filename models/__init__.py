"""Model configuration, hierarchical router, KV cache, and HF patching for Open-SSA."""

from .config import SSAConfig
from .kv_cache import SSAKVCache, resolve_kv_backend
from .router import (
    BlockLandmarkCompressor,
    HierarchicalBlockRouter,
    LightningIndexer,
    RouterOutput,
    compute_block_envelopes,
    compute_superblock_envelopes,
    envelope_block_scores,
)

__all__ = [
    "BlockLandmarkCompressor",
    "HierarchicalBlockRouter",
    "LightningIndexer",
    "RouterOutput",
    "SSAConfig",
    "SSAKVCache",
    "compute_block_envelopes",
    "compute_superblock_envelopes",
    "envelope_block_scores",
    "resolve_kv_backend",
]
