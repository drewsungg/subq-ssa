"""Custom PyTorch reference and Triton kernels for Subquadratic Sparse Attention."""

from .autograd import SSASparseAttentionFn, ssa_sparse_attention_triton
from .fp8_quant import (
    dequantize_k_block_ref,
    dequantize_tensor_per_block_fp8,
    dequantize_v_block_ref,
    quantize_k_block_ref,
    quantize_kv_blocks_triton,
    quantize_tensor_per_block_fp8,
    quantize_v_block_ref,
    ssa_paged_attention_fwd_triton,
    ssa_paged_attention_ref,
)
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
    "dequantize_k_block_ref",
    "dequantize_tensor_per_block_fp8",
    "dequantize_v_block_ref",
    "envelope_block_scores_triton",
    "quantize_k_block_ref",
    "quantize_kv_blocks_triton",
    "quantize_tensor_per_block_fp8",
    "quantize_v_block_ref",
    "select_fwd_tile_config",
    "ssa_compressed_attention_ref",
    "ssa_paged_attention_fwd_triton",
    "ssa_paged_attention_ref",
    "ssa_sliding_window_ref",
    "ssa_sparse_attention_bwd_triton",
    "ssa_sparse_attention_fwd_triton",
    "ssa_sparse_attention_ref",
    "ssa_sparse_attention_triton",
]
