"""Attention kernel benchmark: Triton SSA vs. PyTorch SDPA (Flash/MemEff) across sequence lengths."""

from __future__ import annotations

import argparse
import csv
import gc
import math
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from kernels.ssa_fwd_triton import ssa_sparse_attention_fwd_triton
from models.config import SSAConfig
from models.router import HierarchicalBlockRouter


def theoretical_attention_flops_ratio(
    seq_len: int,
    block_size: int,
    active_blocks: int,
) -> float:
    """Compute exact dense-to-SSA causal token-pair FLOPs ratio."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}.")
    if block_size <= 0 or active_blocks <= 0:
        raise ValueError("block_size and active_blocks must be positive.")

    dense_pairs = seq_len * (seq_len + 1) / 2.0
    m_tiles = math.ceil(seq_len / block_size)
    ssa_pairs = 0.0
    active_toks = active_blocks * block_size
    for m in range(m_tiles):
        q_start = m * block_size
        q_end = min(seq_len, (m + 1) * block_size)
        q_m = q_end - q_start
        causal_toks = min(seq_len, (m + 1) * block_size)
        ssa_pairs += q_m * min(active_toks, causal_toks)
    return dense_pairs / max(1.0, ssa_pairs)


def _measure_cuda_fn(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int,
    iters: int,
) -> tuple[float, float]:
    """Return (median_ms, peak_vram_delta_mib) for a CUDA callable."""
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize(device)

    start_bytes = int(torch.cuda.memory_allocated(device))
    torch.cuda.reset_peak_memory_stats(device)

    times_ms: list[float] = []
    for _ in range(iters):
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        _ = fn()
        ev_end.record()
        torch.cuda.synchronize(device)
        times_ms.append(float(ev_start.elapsed_time(ev_end)))

    peak_bytes = int(torch.cuda.max_memory_allocated(device))
    delta_mib = max(0, peak_bytes - start_bytes) / (1024**2)
    return float(statistics.median(times_ms)), float(delta_mib)


def benchmark_ssa_vs_sdpa(
    *,
    seq_lens: Sequence[int] = (2048, 8192, 32768),
    num_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    block_size: int = 64,
    n_sink_blocks: int = 1,
    n_window_blocks: int = 8,
    k_max: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    warmup: int = 3,
    iters: int = 5,
    include_routing: bool = True,
    device: str | torch.device = "cuda",
) -> list[dict[str, Any]]:
    """Benchmark Triton SSA (kernel & E2E w/ routing) vs. PyTorch SDPA."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError("benchmark_ssa_vs_sdpa requires a CUDA device.")

    sm_scale = 1.0 / math.sqrt(head_dim)
    rows: list[dict[str, Any]] = []

    for seq_len in seq_lens:
        cfg = SSAConfig(
            num_hidden_layers=1,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            superblock_size=max(block_size * 4, 4096),
            n_sink_blocks=n_sink_blocks,
            n_window_blocks=n_window_blocks,
            k_min=min(k_max, 16),
            k_max=k_max,
            router_type="envelope",
            envelope_lambda=1.0,
            fusion_mode="unified",
            enable_duo_attention=False,
            max_context_length=max(4_194_304, seq_len),
        )
        router = HierarchicalBlockRouter(cfg).to(device=dev, dtype=dtype)
        router.eval()

        q = torch.randn(1, seq_len, num_heads, head_dim, device=dev, dtype=dtype)
        k = torch.randn(1, seq_len, num_kv_heads, head_dim, device=dev, dtype=dtype)
        v = torch.randn(1, seq_len, num_kv_heads, head_dim, device=dev, dtype=dtype)

        with torch.no_grad():
            rout = router(q, k)
            block_indices = rout.block_indices

            ssa_kernel_ms, ssa_vram_mib = _measure_cuda_fn(
                lambda: ssa_sparse_attention_fwd_triton(
                    q, k, v, block_indices, block_size, sm_scale=sm_scale, causal=True
                ),
                dev,
                warmup,
                iters,
            )

            if include_routing:
                def _run_e2e() -> torch.Tensor:
                    r = router(q, k)
                    return ssa_sparse_attention_fwd_triton(
                        q, k, v, r.block_indices, block_size, sm_scale=sm_scale, causal=True
                    )

                ssa_e2e_ms, e2e_vram_mib = _measure_cuda_fn(_run_e2e, dev, warmup, iters)
                ssa_vram_mib = max(ssa_vram_mib, e2e_vram_mib)
            else:
                ssa_e2e_ms = ssa_kernel_ms

        q_sdpa = q.transpose(1, 2).contiguous()
        k_sdpa = k.transpose(1, 2).contiguous()
        v_sdpa = v.transpose(1, 2).contiguous()

        sdpa_ms: float | None
        sdpa_vram_mib: float | None
        try:
            with torch.no_grad():
                sdpa_ms, sdpa_vram_mib = _measure_cuda_fn(
                    lambda: F.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa, is_causal=True, enable_gqa=True, scale=sm_scale
                    ),
                    dev,
                    warmup,
                    iters,
                )
        except torch.cuda.OutOfMemoryError:
            sdpa_ms = None
            sdpa_vram_mib = None

        active_blocks = n_sink_blocks + n_window_blocks + k_max + 2
        flops_reduction = theoretical_attention_flops_ratio(seq_len, block_size, active_blocks)
        speedup_kernel = (sdpa_ms / ssa_kernel_ms) if sdpa_ms is not None else None
        speedup_e2e = (sdpa_ms / ssa_e2e_ms) if sdpa_ms is not None else None

        rows.append(
            {
                "seq_len": int(seq_len),
                "ssa_kernel_ms": ssa_kernel_ms,
                "ssa_e2e_ms": ssa_e2e_ms,
                "sdpa_ms": sdpa_ms,
                "speedup_kernel": speedup_kernel,
                "speedup_e2e": speedup_e2e,
                "flops_reduction": flops_reduction,
                "ssa_vram_mib": ssa_vram_mib,
                "sdpa_vram_mib": sdpa_vram_mib,
            }
        )

        del q, k, v, q_sdpa, k_sdpa, v_sdpa, block_indices, rout, router
        gc.collect()
        torch.cuda.empty_cache()

    return rows


def write_benchmark_reports(
    rows: list[dict[str, Any]],
    *,
    csv_path: str | Path | None = None,
    md_path: str | Path | None = None,
) -> str:
    """Format benchmark rows as a Markdown table and optionally write CSV and MD files."""
    if csv_path is not None:
        cp = Path(csv_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "seq_len",
            "ssa_kernel_ms",
            "ssa_e2e_ms",
            "sdpa_ms",
            "speedup_kernel",
            "speedup_e2e",
            "flops_reduction",
            "ssa_vram_mib",
            "sdpa_vram_mib",
        ]
        with cp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "| Seq Len | SSA Kernel (ms) | SSA E2E (ms) | SDPA (ms) | Speedup (Kernel) | Speedup (E2E) | FLOPs Reduction | SSA VRAM (MiB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        sdpa_s = f"{r['sdpa_ms']:.2f}" if r["sdpa_ms"] is not None else "OOM"
        sp_k_s = f"{r['speedup_kernel']:.2f}x" if r["speedup_kernel"] is not None else "N/A"
        sp_e_s = f"{r['speedup_e2e']:.2f}x" if r["speedup_e2e"] is not None else "N/A"
        lines.append(
            f"| {r['seq_len']} | {r['ssa_kernel_ms']:.2f} | {r['ssa_e2e_ms']:.2f} | "
            f"{sdpa_s} | {sp_k_s} | {sp_e_s} | {r['flops_reduction']:.2f}x | {r['ssa_vram_mib']:.1f} |"
        )
    md = "\n".join(lines)

    if md_path is not None:
        mp = Path(md_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md + "\n", encoding="utf-8")

    return md


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark Triton SSA vs. PyTorch SDPA.")
    parser.add_argument("--seq-lens", type=str, default="2048,8192,32768")
    parser.add_argument("--config", type=str, default=None, help="Optional SSAConfig YAML.")
    parser.add_argument("--k-max", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--output-csv", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_cli_parser().parse_args(argv)
    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]

    kwargs: dict[str, Any] = {
        "seq_lens": seq_lens,
        "k_max": args.k_max,
        "warmup": args.warmup,
        "iters": args.iters,
    }
    if args.config is not None:
        cfg = SSAConfig.from_yaml(args.config)
        kwargs.update(
            num_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            block_size=cfg.block_size,
            n_sink_blocks=cfg.n_sink_blocks,
            n_window_blocks=cfg.n_window_blocks,
            k_max=cfg.k_max,
        )

    rows = benchmark_ssa_vs_sdpa(**kwargs)
    md = write_benchmark_reports(rows, csv_path=args.output_csv, md_path=args.output_md)
    print(md)


if __name__ == "__main__":
    main()
