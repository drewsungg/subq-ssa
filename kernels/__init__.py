"""Custom PyTorch reference and Triton kernels for Subquadratic Sparse Attention."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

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
from .routing_triton import (
    box_envelope_block_scores_gqa_triton,
    box_envelope_superblock_fine_gqa_triton,
    compute_block_envelopes_triton,
    envelope_block_scores_triton,
)
from .ssa_bwd_triton import (
    InvertedCSRWorklist,
    build_inverted_csr_worklist,
    ssa_sparse_attention_bwd_triton,
)
from .ssa_fwd_triton import (
    select_decode_num_splits,
    select_fwd_tile_config,
    ssa_sparse_attention_fwd_triton,
)

_HF_KERNELS_MOD: ModuleType | None = None


def _load_hf_kernels() -> ModuleType | None:
    """Delegate Hugging Face `kernels` package symbols if installed in site-packages."""
    global _HF_KERNELS_MOD
    if _HF_KERNELS_MOD is not None:
        return _HF_KERNELS_MOD

    local_dir = Path(__file__).resolve().parent
    for entry in sys.path:
        if not entry:
            continue
        cand_dir = Path(entry).resolve() / "kernels"
        cand_init = cand_dir / "__init__.py"
        if cand_dir != local_dir and cand_init.is_file():
            if str(cand_dir) not in __path__:
                __path__.append(str(cand_dir))
            spec = importlib.util.spec_from_file_location(
                "_hf_site_kernels",
                cand_init,
                submodule_search_locations=[str(cand_dir)],
            )
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["_hf_site_kernels"] = mod
                spec.loader.exec_module(mod)
                _HF_KERNELS_MOD = mod
                return mod
    return None


def __getattr__(name: str):
    mod = _load_hf_kernels()
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    raise AttributeError(f"module 'kernels' has no attribute {name!r}")


__all__ = [
    "InvertedCSRWorklist",
    "SSAReferenceAttention",
    "SSASparseAttentionFn",
    "box_envelope_block_scores_gqa_triton",
    "box_envelope_superblock_fine_gqa_triton",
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
    "select_decode_num_splits",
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
