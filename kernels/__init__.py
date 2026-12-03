"""Custom PyTorch reference and Triton kernels for Subquadratic Sparse Attention."""

from .reference import (
    SSAReferenceAttention,
    ssa_compressed_attention_ref,
    ssa_sliding_window_ref,
    ssa_sparse_attention_ref,
)
from .routing_triton import compute_block_envelopes_triton, envelope_block_scores_triton
from .ssa_fwd_triton import select_fwd_tile_config, ssa_sparse_attention_fwd_triton

__all__ = [
    "SSAReferenceAttention",
    "compute_block_envelopes_triton",
    "envelope_block_scores_triton",
    "select_fwd_tile_config",
    "ssa_compressed_attention_ref",
    "ssa_sliding_window_ref",
    "ssa_sparse_attention_fwd_triton",
    "ssa_sparse_attention_ref",
]
