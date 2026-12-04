"""Multi-key Needle-in-a-Haystack (NIAH) and RULER evaluation harness for Open-SSA."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from evals.perplexity import _forward_with_cache
from models.config import SSAConfig
from models.hf_patch import create_ssa_cache_for_model, patch_hf_model_with_ssa
from training.dataset import SyntheticNeedleDataset


@torch.no_grad()
def chunked_prefill_and_greedy_decode(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    chunk_size: int = 2048,
    cache: Any | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Chunked prefill followed by greedy token-by-token KV-cached decode."""
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}.")
    model.eval()
    ref_param = next(model.parameters(), None)
    device = ref_param.device if ref_param is not None else prompt_ids.device

    ids = prompt_ids.to(device=device, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_pre0 = time.perf_counter()

    last_logits: torch.Tensor | None = None
    for start in range(0, ids.shape[1], chunk_size):
        chunk = ids[:, start : start + chunk_size]
        out = _forward_with_cache(model, chunk, cache=cache, use_cache=True)
        last_logits = out.logits[:, -1, :]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t_pre0
    assert last_logits is not None

    generated: list[torch.Tensor] = []
    next_tok = last_logits.argmax(dim=-1, keepdim=True)
    generated.append(next_tok)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        out = _forward_with_cache(model, next_tok, cache=cache, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_tok)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    decode_elapsed_s = time.perf_counter() - t_dec0

    decode_steps = max(1, max_new_tokens - 1)
    decode_ms_per_tok = (decode_elapsed_s / decode_steps) * 1e3 if max_new_tokens > 1 else 0.0
    cache_len = float(cache.get_seq_length()) if cache is not None and hasattr(cache, "get_seq_length") else 0.0

    return torch.cat(generated, dim=1), {
        "prefill_s": float(prefill_s),
        "decode_ms_per_tok": float(decode_ms_per_tok),
        "cache_seq_len": cache_len,
    }


def _render_ruler_markdown(cells: list[dict[str, Any]]) -> str:
    lines = [
        "| Context Length | Depth | Accuracy | Prefill TTFT (s) | Decode (ms/tok) | Peak VRAM (MiB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in cells:
        lines.append(
            f"| {c['context_length']} | {c['depth']:.2f} | {c['accuracy'] * 100:.1f}% | "
            f"{c['prefill_s']:.3f} | {c['decode_ms_per_tok']:.2f} | {c['peak_vram_mib']:.1f} |"
        )
    return "\n".join(lines)


def evaluate_ruler_synthetic(
    model: nn.Module,
    ssa_config: SSAConfig,
    *,
    context_lengths: Sequence[int] = (256, 384),
    depths: Sequence[float] = (0.2, 0.8),
    num_samples_per_cell: int = 1,
    num_needles: int = 1,
    key_len: int = 4,
    value_len: int = 4,
    chunk_size: int = 128,
    kv_dtype: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate offline synthetic token-ID NIAH/RULER with fresh HFSSACache per sample."""
    model.eval()
    ref_param = next(model.parameters())
    device = ref_param.device
    vocab_size = int(getattr(model.config, "vocab_size", 1024))

    cfg_eval = ssa_config
    if kv_dtype is not None and kv_dtype != ssa_config.kv_dtype:
        from dataclasses import replace

        cfg_eval = replace(ssa_config, kv_dtype=kv_dtype)  # type: ignore[arg-type]

    cells: list[dict[str, Any]] = []
    total_correct = 0
    total_count = 0

    for ctx_len in context_lengths:
        for d_idx, depth in enumerate(depths):
            low = max(0.0, depth - 0.05)
            high = min(0.95, depth + 0.05)
            ds = SyntheticNeedleDataset(
                num_samples=num_samples_per_cell,
                seq_len=ctx_len,
                vocab_size=vocab_size,
                num_needles=num_needles,
                key_len=key_len,
                value_len=value_len,
                needle_depth_range=(low, high),
                seed=seed + ctx_len * 31 + d_idx * 997,
            )

            cell_correct = 0
            prefills: list[float] = []
            decodes: list[float] = []
            vrams: list[float] = []

            for s_idx in range(num_samples_per_cell):
                sample = ds[s_idx]
                prompt = sample["input_ids"][:-value_len].unsqueeze(0)
                target = sample["target_value"].to(device)

                cache = create_ssa_cache_for_model(
                    model, cfg_eval, batch_size=1, max_seq_len=ctx_len + value_len + 16
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    start_v = int(torch.cuda.memory_allocated(device))
                    torch.cuda.reset_peak_memory_stats(device)
                else:
                    start_v = 0

                pred, stats = chunked_prefill_and_greedy_decode(
                    model, prompt, max_new_tokens=value_len, chunk_size=chunk_size, cache=cache
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    peak_mib = max(0, int(torch.cuda.max_memory_allocated(device)) - start_v) / (1024**2)
                else:
                    peak_mib = 0.0

                is_match = bool(torch.equal(pred[0], target))
                cell_correct += int(is_match)
                total_correct += int(is_match)
                total_count += 1
                prefills.append(stats["prefill_s"])
                decodes.append(stats["decode_ms_per_tok"])
                vrams.append(peak_mib)
                del cache
                if device.type == "cuda":
                    gc.collect()

            cells.append(
                {
                    "context_length": int(ctx_len),
                    "depth": float(depth),
                    "accuracy": cell_correct / max(1, num_samples_per_cell),
                    "prefill_s": sum(prefills) / max(1, len(prefills)),
                    "decode_ms_per_tok": sum(decodes) / max(1, len(decodes)),
                    "peak_vram_mib": max(vrams) if vrams else 0.0,
                }
            )

    return {
        "overall_accuracy": total_correct / max(1, total_count),
        "num_samples": total_count,
        "cells": cells,
        "summary_markdown": _render_ruler_markdown(cells),
    }


def _build_hf_passkey_prompt(
    tokenizer: Any,
    target_len: int,
    depth: float,
    num_needles: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, str]:
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    filler_ids = tokenizer.encode(filler, add_special_tokens=False)

    needles: list[tuple[str, str]] = []
    for _ in range(num_needles):
        key_num = int(torch.randint(10000, 99999, (1,), generator=gen).item())
        val_num = int(torch.randint(100000, 999999, (1,), generator=gen).item())
        needles.append((str(key_num), str(val_num)))

    target_idx = int(torch.randint(0, num_needles, (1,), generator=gen).item())
    target_key, target_val = needles[target_idx]

    query_text = f"\nWhat is the passkey for key {target_key}? The passkey is"
    query_ids = tokenizer.encode(query_text, add_special_tokens=False)
    haystack_budget = max(64, target_len - len(query_ids))

    needle_chunks = [
        tokenizer.encode(f" Remember that key {k} has passkey {v}. ", add_special_tokens=False)
        for k, v in needles
    ]
    total_needle_len = sum(len(c) for c in needle_chunks)
    filler_budget = max(0, haystack_budget - total_needle_len)
    insert_pos = min(filler_budget, max(0, int(depth * filler_budget)))

    repeats = (filler_budget // max(1, len(filler_ids))) + 1
    haystack_filler = (filler_ids * repeats)[:filler_budget]

    tokens = haystack_filler[:insert_pos]
    for nc in needle_chunks:
        tokens.extend(nc)
    tokens.extend(haystack_filler[insert_pos:])
    tokens.extend(query_ids)

    return torch.tensor([tokens], dtype=torch.long), target_val


def evaluate_ruler_hf(
    model: nn.Module,
    tokenizer: Any,
    ssa_config: SSAConfig,
    *,
    context_lengths: Sequence[int] = (4096, 32768),
    depths: Sequence[float] = (0.1, 0.5, 0.9),
    num_needles: int = 1,
    chunk_size: int = 4096,
    max_new_tokens: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate text multi-key passkey RULER/NIAH on a Hugging Face CausalLM."""
    model.eval()
    ref_param = next(model.parameters())
    device = ref_param.device
    gen = torch.Generator(device="cpu").manual_seed(seed)

    cells: list[dict[str, Any]] = []
    total_correct = 0
    total_count = 0

    for ctx_len in context_lengths:
        for depth in depths:
            prompt_ids, target_val = _build_hf_passkey_prompt(
                tokenizer, ctx_len, depth, num_needles, gen
            )
            cache = create_ssa_cache_for_model(
                model, ssa_config, batch_size=1, max_seq_len=int(prompt_ids.shape[1]) + max_new_tokens + 16
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                start_v = int(torch.cuda.memory_allocated(device))
                torch.cuda.reset_peak_memory_stats(device)
            else:
                start_v = 0

            pred_ids, stats = chunked_prefill_and_greedy_decode(
                model, prompt_ids, max_new_tokens=max_new_tokens, chunk_size=chunk_size, cache=cache
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_mib = max(0, int(torch.cuda.max_memory_allocated(device)) - start_v) / (1024**2)
            else:
                peak_mib = 0.0

            decoded = tokenizer.decode(pred_ids[0], skip_special_tokens=True)
            is_match = target_val in decoded
            total_correct += int(is_match)
            total_count += 1
            cells.append(
                {
                    "context_length": int(ctx_len),
                    "depth": float(depth),
                    "accuracy": 1.0 if is_match else 0.0,
                    "prefill_s": stats["prefill_s"],
                    "decode_ms_per_tok": stats["decode_ms_per_tok"],
                    "peak_vram_mib": peak_mib,
                }
            )
            del cache
            if device.type == "cuda":
                gc.collect()

    return {
        "overall_accuracy": total_correct / max(1, total_count),
        "num_samples": total_count,
        "cells": cells,
        "summary_markdown": _render_ruler_markdown(cells),
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RULER / NIAH evaluation on Open-SSA.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--config", type=str, default="configs/ssa_qwen3_8b_4m.yaml")
    parser.add_argument("--context-lens", type=str, default="4096,32768")
    parser.add_argument("--depths", type=str, default="0.1,0.5,0.9")
    parser.add_argument("--num-needles", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--apply-yarn", action="store_true")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = _build_cli_parser().parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    ctx_lens = [int(x.strip()) for x in args.context_lens.split(",") if x.strip()]
    depths = [float(x.strip()) for x in args.depths.split(",") if x.strip()]

    ssa_cfg = SSAConfig.from_yaml(args.config)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=args.apply_yarn)

    results = evaluate_ruler_hf(
        model,
        tokenizer,
        ssa_cfg,
        context_lengths=ctx_lens,
        depths=depths,
        num_needles=args.num_needles,
        chunk_size=args.chunk_size,
    )
    print(results["summary_markdown"])
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.output_md:
        p = Path(args.output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(results["summary_markdown"] + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
