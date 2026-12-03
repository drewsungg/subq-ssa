"""Shared pytest fixtures, deterministic seeding, and GPU VRAM telemetry."""

from contextlib import contextmanager
from typing import Iterator

import pytest
import torch


@pytest.fixture(autouse=True)
def _seed_everything() -> None:
    """Ensure deterministic RNG state for every test."""
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)


@pytest.fixture
def cuda_device() -> torch.device:
    """Return the primary CUDA device or skip if CUDA is unavailable."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")
    return torch.device("cuda:0")


def device_smem_limit_bytes(device: torch.device) -> int:
    """Return max dynamic shared memory per block (opt-in if exposed) in bytes."""
    props = torch.cuda.get_device_properties(device)
    return int(
        getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    )


@contextmanager
def track_peak_vram(device: torch.device) -> Iterator[dict[str, int]]:
    """Measure peak CUDA memory allocated inside a context block."""
    torch.cuda.synchronize(device)
    start_bytes = int(torch.cuda.memory_allocated(device))
    torch.cuda.reset_peak_memory_stats(device)
    stats: dict[str, int] = {"start_bytes": start_bytes, "peak_bytes": 0, "delta_bytes": 0}
    try:
        yield stats
    finally:
        torch.cuda.synchronize(device)
        peak_bytes = int(torch.cuda.max_memory_allocated(device))
        stats["peak_bytes"] = peak_bytes
        stats["delta_bytes"] = max(0, peak_bytes - start_bytes)
