"""Custom PyTorch reference and Triton kernels for Subquadratic Sparse Attention."""

from .autograd import SSASparseAttentionFn, ssa_sparse_attention_triton
from .reference import (
    SSAReferenceAttention,
    ssa_compressed_attention_ref,
    ssa_sliding_window_ref,
    ssa_sparse_attention_ref,
)
from .routing_triton import compute_block_envelopes_triton, envelope_block_scores_triton
from .ssa_bwd_triton import (
    InvertedCSRWorklist,
    build_inverted_csr_worklist,
    ssa_sparse_attention_bwd_triton,
)
from .ssa_fwd_triton import select_fwd_tile_config, ssa_sparse_attention_fwd_triton

__all__ = [
    "InvertedCSRWorklist",
    "SSAReferenceAttention",
    "SSASparseAttentionFn",
    "build_inverted_csr_worklist",
    "compute_block_envelopes_triton",
    "envelope_block_scores_triton",
    "select_fwd_tile_config",
    "ssa_compressed_attention_ref",
    "ssa_sliding_window_ref",
    "ssa_sparse_attention_bwd_triton",
    "ssa_sparse_attention_fwd_triton",
    "ssa_sparse_attention_ref",
    "ssa_sparse_attention_triton",
]
