"""Ultra-long-context (128K -> 1M -> 4M) live Qwen4/HF Open-SSA benchmark CLI."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from evals.ruler_niah import _build_hf_passkey_prompt
from models.config import SSAConfig
from models.hf_patch import create_ssa_cache_for_model, patch_hf_model_with_ssa


def _render_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Context Length | Needles | Depth | Accuracy | Prefill TTFT (s) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | Delta VRAM (GiB) | FP8 KV Pool (GiB) |",
        "| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['context_length']:,} | {r['num_needles']} | {r['depth']:.2f} | "
            f"{r['accuracy'] * 100:.1f}% | {r['prefill_s']:.2f} | {r['prefill_tok_per_s']:.1f} | "
            f"{r['decode_ms_per_tok']:.2f} | {r['decode_tok_per_s']:.2f} | "
            f"{r['peak_vram_mib'] / 1024:.2f} | {r['ssa_kv_mib'] / 1024:.2f} |"
        )
    return "\n".join(lines)


@torch.no_grad()
def run_ultra_long_probe(
    model: torch.nn.Module,
    tokenizer: Any,
    ssa_cfg: SSAConfig,
    *,
    ctx_len: int,
    depth: float,
    num_needles: int,
    chunk_size: int,
    max_new_tokens: int,
    seed: int,
    checkpoint_interval: int = 131_072,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run a single ultra-long chunked prefill + greedy decode passkey probe."""
    gen_rng = torch.Generator(device="cpu").manual_seed(seed)
    ids, target = _build_hf_passkey_prompt(
        tokenizer, ctx_len, depth=depth, num_needles=num_needles, gen=gen_rng
    )
    ids = ids.to(next(model.parameters()).device)

    text_cfg = getattr(model.config, "text_config", model.config)
    layer_types = getattr(text_cfg, "layer_types", None)
    attn_mask: Any = (
        {"indexed_attention": None, "linear_attention": None}
        if (layer_types is not None and "linear_attention" in layer_types)
        else None
    )

    cache = create_ssa_cache_for_model(model, ssa_cfg, batch_size=1, max_seq_len=ctx_len + max_new_tokens + 64)
    ssa_c = getattr(cache, "ssa_cache", None) or cache._open_ssa_cache
    kv_mib = ssa_c.memory_stats()["gpu_total_bytes"] / (1024**2)

    torch.cuda.synchronize()
    start_vram = int(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()

    use_logits_to_keep = True
    checkpoints: list[dict[str, float]] = []
    next_ckpt = checkpoint_interval

    t0 = time.perf_counter()
    last_logits: torch.Tensor | None = None
    total_toks = int(ids.shape[1])
    for start in range(0, total_toks, chunk_size):
        end = min(total_toks, start + chunk_size)
        chunk = ids[:, start:end]
        kwargs: dict[str, Any] = {"input_ids": chunk, "cache": cache, "use_cache": True}
        if attn_mask is not None:
            kwargs["attention_mask"] = attn_mask
        if use_logits_to_keep:
            kwargs["logits_to_keep"] = 1
        try:
            out = model(**kwargs)
        except TypeError:
            use_logits_to_keep = False
            kwargs.pop("logits_to_keep", None)
            out = model(**kwargs)
        last_logits = out.logits[:, -1, :]

        if end >= next_ckpt or end == total_toks:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            alloc_gib = torch.cuda.memory_allocated() / (1024**3)
            ckpt = {
                "tokens": float(end),
                "elapsed_s": float(elapsed),
                "tok_per_s": float(end / max(1e-6, elapsed)),
                "allocated_gib": float(alloc_gib),
            }
            checkpoints.append(ckpt)
            if verbose:
                print(
                    f"  [ctx={ctx_len:,}] {end:>9,}/{total_toks:,} toks | "
                    f"elapsed={elapsed:7.2f}s | rate={ckpt['tok_per_s']:7.1f} tok/s | "
                    f"alloc={alloc_gib:.2f} GiB",
                    flush=True,
                )
            while next_ckpt <= end:
                next_ckpt += checkpoint_interval

    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    assert last_logits is not None

    gen_toks = [last_logits.argmax(dim=-1, keepdim=True)]
    torch.cuda.synchronize()
    td0 = time.perf_counter()
    steps = max(1, max_new_tokens - 1)
    for _ in range(steps):
        kwargs = {"input_ids": gen_toks[-1], "cache": cache, "use_cache": True}
        if attn_mask is not None:
            kwargs["attention_mask"] = attn_mask
        if use_logits_to_keep:
            kwargs["logits_to_keep"] = 1
        out = model(**kwargs)
        gen_toks.append(out.logits[:, -1, :].argmax(dim=-1, keepdim=True))
    torch.cuda.synchronize()
    dec_s = time.perf_counter() - td0
    dec_ms = (dec_s / steps) * 1e3

    peak_vram_mib = max(0, int(torch.cuda.max_memory_allocated()) - start_vram) / (1024**2)
    total_alloc_gib = int(torch.cuda.max_memory_allocated()) / (1024**3)
    decoded = tokenizer.decode(torch.cat(gen_toks, dim=1)[0], skip_special_tokens=True)
    acc = 1.0 if target in decoded else 0.0

    del cache, ids, last_logits, gen_toks
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "context_length": int(ctx_len),
        "depth": float(depth),
        "num_needles": int(num_needles),
        "chunk_size": int(chunk_size),
        "logits_to_keep_used": bool(use_logits_to_keep),
        "accuracy": float(acc),
        "prefill_s": float(prefill_s),
        "prefill_tok_per_s": float(total_toks / max(1e-6, prefill_s)),
        "decode_ms_per_tok": float(dec_ms),
        "decode_tok_per_s": float(1000.0 / max(1e-6, dec_ms)),
        "peak_vram_mib": float(peak_vram_mib),
        "ssa_kv_mib": float(kv_mib),
        "total_peak_alloc_gib": float(total_alloc_gib),
        "target": target,
        "decoded": decoded[:120],
        "scaling_checkpoints": checkpoints,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live ultra-long (128K -> 4M) Open-SSA benchmark.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--tokenizer-path", type=str, required=True)
    parser.add_argument("--context-lens", type=str, default="131072,1048576")
    parser.add_argument("--depth", type=float, default=0.5)
    parser.add_argument("--num-needles", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--k-max", type=int, default=64)
    parser.add_argument("--bf16-recent-blocks", type=int, default=32)
    parser.add_argument("--kv-backend", type=str, default="unified_zero_copy")
    parser.add_argument("--gpu-hot-blocks", type=int, default=512)
    parser.add_argument("--apply-yarn", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default="runs/ruler_qwen4_35b_fp8_1m_ssa.json")
    parser.add_argument("--output-md", type=str, default="runs/ruler_qwen4_35b_fp8_1m_ssa.md")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

    ctx_lens = [int(x.strip()) for x in args.context_lens.split(",") if x.strip()]
    max_ctx = max(1_048_576, max(ctx_lens) + 256)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    t_load0 = time.perf_counter()
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model, dtype="auto", device_map="cuda", local_files_only=True
    )
    model.eval()
    load_s = time.perf_counter() - t_load0
    print(
        f"Loaded {args.model} in {load_s:.1f}s | weights={torch.cuda.memory_allocated() / (1024**3):.2f} GiB",
        flush=True,
    )

    ssa_cfg = SSAConfig(
        base_model_id=args.model,
        num_hidden_layers=10,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        block_size=64,
        superblock_size=4096,
        n_sink_blocks=1,
        n_window_blocks=8,
        k_min=16,
        k_max=args.k_max,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
        kv_dtype="fp8",
        kv_backend=args.kv_backend,  # type: ignore[arg-type]
        gpu_hot_blocks_per_head=args.gpu_hot_blocks,
        bf16_recent_blocks=args.bf16_recent_blocks,
        max_context_length=max_ctx,
    )
    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=args.apply_yarn)
    assert getattr(model, "_ssa_num_layers", 0) == 10

    # Warmup @ 4K to compile Triton / fla kernels
    warm = run_ultra_long_probe(
        model,
        tokenizer,
        ssa_cfg,
        ctx_len=4096,
        depth=0.5,
        num_needles=1,
        chunk_size=min(4096, args.chunk_size),
        max_new_tokens=8,
        seed=args.seed,
        checkpoint_interval=4096,
        verbose=False,
    )
    print(
        f"[4K warmup] acc={warm['accuracy']*100:.0f}% | prefill={warm['prefill_s']:.2f}s | "
        f"logits_to_keep={warm['logits_to_keep_used']}",
        flush=True,
    )

    out_j = Path(args.output_json)
    out_m = Path(args.output_md)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_m.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for ctx_len in ctx_lens:
        print(f"=== Running live probe @ {ctx_len:,} tokens ===", flush=True)
        row = run_ultra_long_probe(
            model,
            tokenizer,
            ssa_cfg,
            ctx_len=ctx_len,
            depth=args.depth,
            num_needles=args.num_needles,
            chunk_size=args.chunk_size,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        results.append(row)
        print(
            f"[DONE {ctx_len:,}] acc={row['accuracy']*100:.1f}% | target={row['target']} | "
            f"decoded={row['decoded']!r} | prefill={row['prefill_s']:.2f}s ({row['prefill_tok_per_s']:.1f} tok/s) | "
            f"dec={row['decode_ms_per_tok']:.2f}ms/tok ({row['decode_tok_per_s']:.2f} tok/s) | "
            f"delta={row['peak_vram_mib']/1024:.2f} GiB | kv={row['ssa_kv_mib']/1024:.2f} GiB",
            flush=True,
        )
        payload = {
            "model": args.model,
            "load_s": load_s,
            "k_max": args.k_max,
            "bf16_recent_blocks": args.bf16_recent_blocks,
            "kv_backend": args.kv_backend,
            "apply_yarn": args.apply_yarn,
            "warmup_4k": warm,
            "runs": results,
        }
        out_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        out_m.write_text(_render_markdown(results) + "\n", encoding="utf-8")

    print("\n" + _render_markdown(results), flush=True)


if __name__ == "__main__":
    main()
