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


def _route_chunked(
    router: HierarchicalBlockRouter,
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int,
    route_chunk_tokens: int,
) -> torch.Tensor:
    """Route `q` against `k` in bounded chunks to keep 1M+ routing scratch small."""
    seq_len = q.shape[1]
    if seq_len <= route_chunk_tokens:
        return router(q, k, return_scores=False).block_indices
    from kernels.routing_triton import compute_block_envelopes_triton
    from models.router import compute_superblock_envelopes

    k_min, k_max = compute_block_envelopes_triton(k, block_size)
    m_kv = k_min.shape[1]
    if m_kv > router.superblock_threshold:
        blocks_per_sb = router.config.superblock_size // block_size
        k_min_0, k_max_0 = compute_superblock_envelopes(k_min, k_max, blocks_per_sb)
    else:
        k_min_0, k_max_0 = None, None

    parts: list[torch.Tensor] = []
    for start in range(0, seq_len, route_chunk_tokens):
        end = min(seq_len, start + route_chunk_tokens)
        rout = router.route_from_envelopes(
            q[:, start:end],
            k_min,
            k_max,
            seq_len_kv=seq_len,
            q_offset=start,
            q_block_size=block_size,
            k_min_0=k_min_0,
            k_max_0=k_max_0,
            return_scores=False,
        )
        parts.append(rout.block_indices)
    return torch.cat(parts, dim=2)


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
    k_max_values: Sequence[int] | None = None,
    route_chunk_tokens: int = 16384,
    dtype: torch.dtype = torch.bfloat16,
    warmup: int = 3,
    iters: int = 5,
    sdpa_warmup: int | None = None,
    sdpa_iters: int | None = None,
    include_routing: bool = True,
    verbose: bool = False,
    device: str | torch.device = "cuda",
) -> list[dict[str, Any]]:
    """Benchmark Triton SSA (kernel & E2E w/ routing) vs. PyTorch SDPA."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError("benchmark_ssa_vs_sdpa requires a CUDA device.")

    sm_scale = 1.0 / math.sqrt(head_dim)
    k_list = tuple(k_max_values) if k_max_values is not None else (k_max,)
    rows: list[dict[str, Any]] = []

    for seq_len in seq_lens:
        q = torch.randn(1, seq_len, num_heads, head_dim, device=dev, dtype=dtype)
        k = torch.randn(1, seq_len, num_kv_heads, head_dim, device=dev, dtype=dtype)
        v = torch.randn(1, seq_len, num_kv_heads, head_dim, device=dev, dtype=dtype)

        pending_rows: list[dict[str, Any]] = []
        for km in k_list:
            cfg = SSAConfig(
                num_hidden_layers=1,
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
                block_size=block_size,
                superblock_size=max(block_size * 4, 4096),
                n_sink_blocks=n_sink_blocks,
                n_window_blocks=n_window_blocks,
                k_min=min(km, 16),
                k_max=km,
                router_type="envelope",
                envelope_lambda=1.0,
                fusion_mode="unified",
                enable_duo_attention=False,
                max_context_length=max(4_194_304, seq_len),
            )
            router = HierarchicalBlockRouter(cfg).to(device=dev, dtype=dtype)
            router.eval()

            with torch.no_grad():
                block_indices = _route_chunked(router, q, k, block_size, route_chunk_tokens)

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
                        bi = _route_chunked(router, q, k, block_size, route_chunk_tokens)
                        return ssa_sparse_attention_fwd_triton(
                            q, k, v, bi, block_size, sm_scale=sm_scale, causal=True
                        )

                    ssa_e2e_ms, e2e_vram_mib = _measure_cuda_fn(_run_e2e, dev, warmup, iters)
                    ssa_vram_mib = max(ssa_vram_mib, e2e_vram_mib)
                else:
                    ssa_e2e_ms = ssa_kernel_ms

            active_blocks = n_sink_blocks + n_window_blocks + km + 2
            flops_reduction = theoretical_attention_flops_ratio(seq_len, block_size, active_blocks)
            row: dict[str, Any] = {
                "seq_len": int(seq_len),
                "ssa_kernel_ms": ssa_kernel_ms,
                "ssa_e2e_ms": ssa_e2e_ms,
                "sdpa_ms": None,
                "speedup_kernel": None,
                "speedup_e2e": None,
                "flops_reduction": flops_reduction,
                "ssa_vram_mib": ssa_vram_mib,
                "sdpa_vram_mib": None,
            }
            if k_max_values is not None:
                row["k_max"] = int(km)
            pending_rows.append(row)

            del block_indices, router
            gc.collect()
            torch.cuda.empty_cache()

        q_sdpa = q.transpose(1, 2).contiguous()
        k_sdpa = k.transpose(1, 2).contiguous()
        v_sdpa = v.transpose(1, 2).contiguous()
        del q, k, v
        gc.collect()
        torch.cuda.empty_cache()

        sw = sdpa_warmup if sdpa_warmup is not None else (1 if seq_len >= 524_288 else warmup)
        si = sdpa_iters if sdpa_iters is not None else (2 if seq_len >= 524_288 else iters)

        sdpa_ms: float | None
        sdpa_vram_mib: float | None
        try:
            with torch.no_grad():
                sdpa_ms, sdpa_vram_mib = _measure_cuda_fn(
                    lambda: F.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa, is_causal=True, enable_gqa=True, scale=sm_scale
                    ),
                    dev,
                    sw,
                    si,
                )
        except torch.cuda.OutOfMemoryError:
            sdpa_ms = None
            sdpa_vram_mib = None

        for row in pending_rows:
            row["sdpa_ms"] = sdpa_ms
            row["sdpa_vram_mib"] = sdpa_vram_mib
            row["speedup_kernel"] = (sdpa_ms / row["ssa_kernel_ms"]) if sdpa_ms is not None else None
            row["speedup_e2e"] = (sdpa_ms / row["ssa_e2e_ms"]) if sdpa_ms is not None else None
            rows.append(row)
            if verbose:
                km_s = f" | k_max={row['k_max']}" if "k_max" in row else ""
                sdpa_s = f"{sdpa_ms:.2f}" if sdpa_ms is not None else "OOM"
                sp_k = f"{row['speedup_kernel']:.2f}x" if row["speedup_kernel"] is not None else "N/A"
                sp_e = f"{row['speedup_e2e']:.2f}x" if row["speedup_e2e"] is not None else "N/A"
                print(
                    f"[N={seq_len}{km_s}] kernel={row['ssa_kernel_ms']:.2f}ms | "
                    f"e2e={row['ssa_e2e_ms']:.2f}ms | SDPA={sdpa_s}ms | "
                    f"speedup={sp_k} (e2e={sp_e}) | FLOPs={row['flops_reduction']:.2f}x",
                    flush=True,
                )

        del q_sdpa, k_sdpa, v_sdpa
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
    has_kmax = bool(rows) and ("k_max" in rows[0])
    if csv_path is not None:
        cp = Path(csv_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "seq_len",
            *(["k_max"] if has_kmax else []),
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

    k_hdr = " k_max |" if has_kmax else ""
    k_sep = " ---: |" if has_kmax else ""
    lines = [
        f"| Seq Len |{k_hdr} SSA Kernel (ms) | SSA E2E (ms) | SDPA (ms) | Speedup (Kernel) | Speedup (E2E) | FLOPs Reduction | SSA VRAM (MiB) |",
        f"| ---: |{k_sep} ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        sdpa_s = f"{r['sdpa_ms']:.2f}" if r["sdpa_ms"] is not None else "OOM"
        sp_k_s = f"{r['speedup_kernel']:.2f}x" if r["speedup_kernel"] is not None else "N/A"
        sp_e_s = f"{r['speedup_e2e']:.2f}x" if r["speedup_e2e"] is not None else "N/A"
        k_col = f" {r['k_max']} |" if has_kmax else ""
        lines.append(
            f"| {r['seq_len']} |{k_col} {r['ssa_kernel_ms']:.2f} | {r['ssa_e2e_ms']:.2f} | "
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
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--k-max", type=int, default=32)
    parser.add_argument("--k-max-list", type=str, default=None)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--sdpa-warmup", type=int, default=None)
    parser.add_argument("--sdpa-iters", type=int, default=None)
    parser.add_argument("--no-routing", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output-csv", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_cli_parser().parse_args(argv)
    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
    k_max_values = (
        [int(x.strip()) for x in args.k_max_list.split(",") if x.strip()]
        if args.k_max_list
        else None
    )

    kwargs: dict[str, Any] = {
        "seq_lens": seq_lens,
        "num_heads": args.num_heads,
        "num_kv_heads": args.num_kv_heads,
        "head_dim": args.head_dim,
        "k_max": args.k_max,
        "k_max_values": k_max_values,
        "warmup": args.warmup,
        "iters": args.iters,
        "sdpa_warmup": args.sdpa_warmup,
        "sdpa_iters": args.sdpa_iters,
        "include_routing": not args.no_routing,
        "verbose": args.verbose,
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
