"""One-command 1M-context Multi-Needle NIAH quickstart for Open-SSA."""

from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from evals.eval_h100_suite import _build_task_prompt, select_storage_policy
from evals.router_recall import _SmokeTokenizer
from pathlib import Path
from subq_ssa import SSAConfig, create_ssa_cache_for_model, patch_hf_model_with_ssa


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Open-SSA 1M-context passkey retrieval on a single GPU.")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct-1M")
    p.add_argument("--context-len", type=int, default=1_048_576)
    p.add_argument("--kv-dtype", type=str, default="int8", choices=["int8", "bf16", "fp8"])
    p.add_argument(
        "--kv-backend",
        type=str,
        default="auto",
        choices=["auto", "unified_zero_copy", "offload_lossless"],
    )
    p.add_argument("--gpu-hot-blocks", type=int, default=None)
    p.add_argument("--chunk-size", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true", help="Run a tiny 2-layer synthetic check (zero download).")
    return p


@torch.no_grad()
def main() -> None:
    args = _build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if args.smoke_test:
        torch.manual_seed(0)
        qcfg = Qwen2Config(
            vocab_size=512,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0},
        )
        model = Qwen2ForCausalLM(qcfg).to(device=device, dtype=dtype).eval()
        tokenizer = _SmokeTokenizer()
        ctx_len = min(args.context_len, 1024)
        chunk_size = min(args.chunk_size, 256)
        ssa_cfg = SSAConfig.from_hf_model(
            model,
            block_size=32,
            superblock_size=128,
            top_k_superblocks=4,
            k_min=1,
            k_max=8,
            kv_dtype=args.kv_dtype if device.type == "cuda" else "bf16",
            kv_backend="unified_zero_copy",
            max_context_length=ctx_len + 64,
        )
        kv_backend_actual, storage_tier, hot_blks = "unified_zero_copy", "pure_gpu", None
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
        ctx_len = args.context_len
        chunk_size = args.chunk_size
        params_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        vram_bytes = int(torch.cuda.get_device_properties(device).total_memory) if device.type == "cuda" else 0
        ssa_cfg = SSAConfig.from_hf_model(
            model,
            kv_dtype=args.kv_dtype if device.type == "cuda" else "bf16",
            max_context_length=ctx_len + args.max_new_tokens + 64,
        )
        mode_tag = f"ssa_{ssa_cfg.kv_dtype}"
        kv_backend_actual, storage_tier, hot_blks = select_storage_policy(
            model_params_bytes=params_bytes,
            num_layers=ssa_cfg.num_hidden_layers,
            h_kv=ssa_cfg.num_key_value_heads,
            head_dim=ssa_cfg.head_dim,
            block_size=ssa_cfg.block_size,
            ctx_len=ctx_len,
            mode=mode_tag,
            kv_backend_arg=args.kv_backend,
            gpu_vram_bytes=vram_bytes,
            explicit_hot_blocks=args.gpu_hot_blocks,
        )
        ssa_cfg = SSAConfig.from_hf_model(
            model,
            kv_dtype=ssa_cfg.kv_dtype,
            kv_backend=kv_backend_actual,
            max_context_length=ctx_len + args.max_new_tokens + 64,
        )

    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=not args.smoke_test)
    cache = create_ssa_cache_for_model(
        model,
        ssa_cfg,
        batch_size=1,
        max_seq_len=ctx_len + args.max_new_tokens + 64,
        gpu_hot_blocks_per_head=hot_blks,
    )

    prompt_ids, target, _, _ = _build_task_prompt(
        "multi_niah", tokenizer, ctx_len, args.seed, Path(__file__).resolve().parents[1]
    )
    prompt_ids = prompt_ids.to(device=device, dtype=torch.long)
    total_toks = int(prompt_ids.shape[1])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    last_logits = None
    for start in range(0, total_toks, chunk_size):
        end = min(total_toks, start + chunk_size)
        out = model(input_ids=prompt_ids[:, start:end], past_key_values=cache, use_cache=True, logits_to_keep=1)
        last_logits = out.logits[:, -1, :]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t0

    gen_toks = [last_logits.argmax(dim=-1, keepdim=True)]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    td0 = time.perf_counter()
    for _ in range(max(1, args.max_new_tokens - 1)):
        if eos_id is not None and int(gen_toks[-1].item()) == int(eos_id):
            break
        out = model(input_ids=gen_toks[-1], past_key_values=cache, use_cache=True, logits_to_keep=1)
        gen_toks.append(out.logits[:, -1, :].argmax(dim=-1, keepdim=True))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dec_s = time.perf_counter() - td0
    dec_ms = (dec_s / max(1, len(gen_toks) - 1)) * 1e3

    decoded = tokenizer.decode(torch.cat(gen_toks, dim=1)[0], skip_special_tokens=True).strip()
    peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0

    print(f"Model         : {args.model if not args.smoke_test else 'smoke/qwen2-2L'}")
    print(f"Context       : {total_toks:,} tokens | Backend: {kv_backend_actual} ({storage_tier})")
    print(f"Target        : {target}")
    print(f"Decoded       : {decoded!r}")
    print(f"Exact Match   : {str(target) in decoded}")
    print(f"Prefill TTFT  : {prefill_s:.2f} s ({total_toks / max(1e-6, prefill_s):.1f} tok/s)")
    print(f"Decode        : {dec_ms:.2f} ms/tok | Peak VRAM: {peak_gib:.2f} GiB")


if __name__ == "__main__":
    main()
