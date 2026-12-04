"""Chunked perplexity evaluation and dense-vs-SSA parity harness."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.config import SSAConfig
from models.hf_patch import create_ssa_cache_for_model, patch_hf_model_with_ssa


def _forward_with_cache(
    model: nn.Module,
    input_ids: torch.Tensor,
    cache: Any | None = None,
    use_cache: bool = False,
) -> Any:
    """Call model.forward using `cache=` (transformers >=5.25) or `past_key_values=` fallback."""
    sig = inspect.signature(model.forward)
    kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": use_cache}
    if cache is not None:
        if "cache" in sig.parameters:
            kwargs["cache"] = cache
        else:
            kwargs["past_key_values"] = cache
    return model(**kwargs)


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    token_ids: torch.Tensor,
    *,
    chunk_size: int = 2048,
    cache: Any | None = None,
    max_tokens: int | None = None,
) -> dict[str, float]:
    """Compute exact shifted causal LM NLL and perplexity, supporting chunked cache prefill."""
    model.eval()
    ref_param = next(model.parameters(), None)
    device = ref_param.device if ref_param is not None else token_ids.device

    ids = token_ids.to(device=device, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if max_tokens is not None and ids.shape[1] > max_tokens:
        ids = ids[:, :max_tokens]

    bsz, seq_len = ids.shape
    if seq_len < 2:
        raise ValueError(f"Need at least 2 tokens to evaluate perplexity, got {seq_len}.")

    total_nll = 0.0
    total_tokens = 0

    if cache is None:
        out = _forward_with_cache(model, ids, cache=None, use_cache=False)
        logits = out.logits[:, :-1, :].float().contiguous()
        targets = ids[:, 1:].contiguous()
        loss_sum = F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1), reduction="sum"
        )
        total_nll = float(loss_sum.item())
        total_tokens = int(targets.numel())
    else:
        prev_last_logit: torch.Tensor | None = None
        use_cache = cache is not None
        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            chunk = ids[:, start:end]
            out = _forward_with_cache(model, chunk, cache=cache, use_cache=use_cache)
            logits = out.logits.float()

            if prev_last_logit is not None:
                # Score chunk[:, 0] against the final logit of the previous chunk
                boundary_loss = F.cross_entropy(
                    prev_last_logit.view(bsz, -1), chunk[:, 0].view(-1), reduction="sum"
                )
                total_nll += float(boundary_loss.item())
                total_tokens += bsz

            if chunk.shape[1] > 1:
                inner_logits = logits[:, :-1, :].contiguous()
                inner_targets = chunk[:, 1:].contiguous()
                inner_loss = F.cross_entropy(
                    inner_logits.view(-1, inner_logits.size(-1)),
                    inner_targets.view(-1),
                    reduction="sum",
                )
                total_nll += float(inner_loss.item())
                total_tokens += int(inner_targets.numel())

            prev_last_logit = logits[:, -1, :].detach()

    mean_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(min(mean_nll, 80.0))
    return {"nll": mean_nll, "ppl": ppl, "num_tokens": float(total_tokens)}


def compare_dense_vs_ssa_perplexity(
    dense_model: nn.Module,
    ssa_model: nn.Module,
    token_ids: torch.Tensor,
    *,
    chunk_size: int = 2048,
    ssa_cache: Any | None = None,
) -> dict[str, float]:
    """Compare NLL and perplexity between a dense reference model and a patched SSA model."""
    dense_res = evaluate_perplexity(dense_model, token_ids, chunk_size=chunk_size, cache=None)
    ssa_res = evaluate_perplexity(ssa_model, token_ids, chunk_size=chunk_size, cache=ssa_cache)
    return {
        "dense_nll": dense_res["nll"],
        "dense_ppl": dense_res["ppl"],
        "ssa_nll": ssa_res["nll"],
        "ssa_ppl": ssa_res["ppl"],
        "nll_delta": ssa_res["nll"] - dense_res["nll"],
        "ppl_delta": ssa_res["ppl"] - dense_res["ppl"],
        "ppl_ratio": ssa_res["ppl"] / max(1e-8, dense_res["ppl"]),
        "num_tokens": ssa_res["num_tokens"],
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Open-SSA perplexity.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--config", type=str, default="configs/ssa_qwen3_8b_4m.yaml")
    parser.add_argument("--text-file", type=str, default=None)
    parser.add_argument("--synthetic-len", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--apply-yarn", action="store_true")
    parser.add_argument("--compare-dense", action="store_true")
    parser.add_argument("--output-json", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = _build_cli_parser().parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    ssa_cfg = SSAConfig.from_yaml(args.config)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)

    if args.text_file is not None:
        text = Path(args.text_file).read_text(encoding="utf-8")
        token_ids = tokenizer(text, return_tensors="pt").input_ids
    else:
        vocab_sz = int(model.config.vocab_size)
        token_ids = torch.randint(0, vocab_sz, (1, args.synthetic_len), dtype=torch.long)

    dense_model = copy.deepcopy(model) if args.compare_dense else None
    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=args.apply_yarn)
    ssa_cache = create_ssa_cache_for_model(
        model, ssa_cfg, batch_size=1, max_seq_len=int(token_ids.shape[1]) + 64
    )

    if dense_model is not None:
        results = compare_dense_vs_ssa_perplexity(
            dense_model, model, token_ids, chunk_size=args.chunk_size, ssa_cache=ssa_cache
        )
    else:
        results = evaluate_perplexity(
            model, token_ids, chunk_size=args.chunk_size, cache=ssa_cache
        )

    print(json.dumps(results, indent=2))
    if args.output_json is not None:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
