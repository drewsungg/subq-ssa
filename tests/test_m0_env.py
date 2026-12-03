"""Milestone 0 smoke tests: CUDA/dtypes, Triton JIT, VRAM tracking, and SSAConfig."""

from pathlib import Path

import pytest
import torch

from models.config import SSAConfig
from tests.conftest import device_smem_limit_bytes, track_peak_vram

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cuda_and_dtypes(cuda_device: torch.device) -> None:
    """Verify CUDA device, bf16 support, fp8 support on sm_89+, and shared memory."""
    cap = torch.cuda.get_device_capability(cuda_device)
    assert torch.cuda.is_bf16_supported(), "Expected bf16 support on target GPU."

    smem_limit = device_smem_limit_bytes(cuda_device)
    assert smem_limit >= 48 * 1024, f"Unexpectedly small shared memory limit: {smem_limit}"

    if cap >= (8, 9):
        x = torch.randn((16, 64), device=cuda_device, dtype=torch.bfloat16)
        x_fp8 = x.to(torch.float8_e4m3fn)
        assert x_fp8.dtype == torch.float8_e4m3fn
        assert x_fp8.shape == (16, 64)
        assert torch.isfinite(x_fp8.to(torch.bfloat16)).all()


def test_triton_jit_vector_add_and_vram(cuda_device: torch.device) -> None:
    """Verify Triton JIT compilation, numerical parity, and VRAM telemetry."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def _vec_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)

    n = 65_536
    block_size = 1024
    grid = ((n + block_size - 1) // block_size,)

    for dtype, atol, rtol in [(torch.float32, 1e-5, 1e-5), (torch.bfloat16, 1e-2, 1e-2)]:
        with track_peak_vram(cuda_device) as vram:
            x = torch.randn(n, device=cuda_device, dtype=dtype)
            y = torch.randn(n, device=cuda_device, dtype=dtype)
            out = torch.empty_like(x)
            _vec_add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size)
            ref = x + y
            assert torch.allclose(out, ref, atol=atol, rtol=rtol)

        assert vram["delta_bytes"] < 64 * 1024 * 1024, (
            f"Unexpected VRAM spike: {vram['delta_bytes']} bytes"
        )


def test_load_yaml_configs() -> None:
    """Verify YAML loading, derived properties, and SSAConfig validation."""
    toy = SSAConfig.from_yaml(REPO_ROOT / "configs" / "ssa_toy_512.yaml")
    assert toy.gqa_group_size == 4
    assert toy.qk_norm is True
    assert toy.max_context_length == 4096

    qwen3 = SSAConfig.from_yaml(REPO_ROOT / "configs" / "ssa_qwen3_8b_4m.yaml")
    assert qwen3.base_model_id == "Qwen/Qwen3-8B"
    assert qwen3.gqa_group_size == 4
    assert qwen3.qk_norm is True
    assert qwen3.max_context_length == 4_194_304

    with pytest.raises(ValueError):
        SSAConfig(num_attention_heads=32, num_key_value_heads=6)
    with pytest.raises(ValueError):
        SSAConfig(block_size=48)
    with pytest.raises(ValueError):
        SSAConfig(k_min=32, k_max=16)
