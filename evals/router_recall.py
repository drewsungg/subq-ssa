"""Streamed exact dense attention & 2-level router recall profiler for Open-SSA."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from evals.perplexity import _forward_with_cache
from models.config import SSAConfig
from models.hf_patch import (
    _resolve_text_backbone_and_config,
    apply_yarn_to_hf_model,
    create_ssa_cache_for_model,
    get_effective_orig_max_position_embeddings,
    patch_hf_model_with_ssa,
)
from models.kv_cache import SSAKVCache
from models.ssa_attention import SSAAttention


@torch.no_grad()
def compute_exact_page_attention_streamed(
    q_last: torch.Tensor,
    ssa_cache: SSAKVCache,
    layer_idx: int,
    sm_scale: float | None = None,
    *,
    batch_idx: int = 0,
    chunk_blocks: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-block dense attention mass `[H_kv, M_kv]` in O(chunk) memory.

    Streams over `ssa_cache.iter_dequantized_k_blocks(...)` in a single pass, storing
    only 1 float32 logsumexp scalar per `(H_q, block)`.
    """
    if q_last.ndim != 4 or q_last.shape[1] != 1:
        raise ValueError(f"Expected q_last [B, 1, H_q, D], got {tuple(q_last.shape)}.")
    h_q = q_last.shape[2]
    d = q_last.shape[3]
    h_kv = ssa_cache.h_kv
    g = h_q // h_kv
    blk_sz = ssa_cache.block_size
    m_cur = ssa_cache.num_blocks(layer_idx)
    if m_cur == 0:
        z = torch.zeros((h_kv, 0), device=q_last.device, dtype=torch.float32)
        return z, z.clone()

    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)
    q_g = q_last[batch_idx, 0].float().view(h_kv, g, d)  # [H_kv, G, D]
    blk_lse = torch.full((h_kv, g, m_cur), float("-inf"), device=q_last.device, dtype=torch.float32)

    for blk_start, k_chunk, valid_tokens in ssa_cache.iter_dequantized_k_blocks(
        layer_idx, batch_idx=batch_idx, chunk_blocks=chunk_blocks
    ):
        n_blks = k_chunk.shape[0]
        blk_end = blk_start + n_blks
        # k_chunk: [N_blk, H_kv, B, D] -> [H_kv, N_blk, B, D]
        k_f = k_chunk.permute(1, 0, 2, 3).float()
        # logits: [H_kv, G, N_blk, B]
        logits = torch.einsum("hgd,hnbd->hgnb", q_g, k_f) * scale
        if valid_tokens < n_blks * blk_sz:
            tok_pos = torch.arange(n_blks * blk_sz, device=q_last.device).view(n_blks, blk_sz)
            tok_mask = (tok_pos < valid_tokens).view(1, 1, n_blks, blk_sz)
            logits = logits.masked_fill(~tok_mask, float("-inf"))
        blk_lse[:, :, blk_start:blk_end] = torch.logsumexp(logits, dim=-1)

    global_lse = torch.logsumexp(blk_lse, dim=-1, keepdim=True)  # [H_kv, G, 1]
    page_mass = torch.exp(blk_lse - global_lse)  # [H_kv, G, M_kv]
    return page_mass.amax(dim=1), page_mass.mean(dim=1)


def score_router_recall(
    page_mass_gqa_max: torch.Tensor,
    page_mass_gqa_mean: torch.Tensor,
    selected_blocks: torch.Tensor,
    top_sb: torch.Tensor | None,
    *,
    n_sink_blocks: int,
    n_window_blocks: int,
    k_eval: int,
    blocks_per_sb: int,
    needle_block_ids: list[int] | None = None,
) -> dict[str, float]:
    """Compute exact top-K page recall, captured mass, and 2-level chapter->page funnel."""
    h_kv, m_kv = page_mass_gqa_max.shape
    device = page_mass_gqa_max.device

    blk_idx = torch.arange(m_kv, device=device)
    win_start = max(0, (m_kv - 1) - n_window_blocks)
    is_anchor = (blk_idx < n_sink_blocks) | (blk_idx >= win_start)
    is_far = ~is_anchor
    num_far = int(is_far.sum().item())

    # Normalise selected_blocks -> [H_kv, K_tot]
    if selected_blocks.ndim == 4:
        sel_h = selected_blocks[0, :, -1, :]
    elif selected_blocks.ndim == 3:
        sel_h = selected_blocks[:, -1, :]
    else:
        sel_h = selected_blocks

    sel_mask = torch.zeros((h_kv, m_kv), device=device, dtype=torch.bool)
    for h in range(h_kv):
        ids = sel_h[h]
        valid = ids[(ids >= 0) & (ids < m_kv)].long()
        if valid.numel() > 0:
            sel_mask[h, valid] = True

    far_sel_mask = sel_mask & is_far.unsqueeze(0)
    mass_total = (page_mass_gqa_mean * sel_mask.float()).sum(dim=-1).mean().item()
    far_denom = (page_mass_gqa_mean * is_far.float().unsqueeze(0)).sum(dim=-1).clamp_min(1e-12)
    far_num = (page_mass_gqa_mean * far_sel_mask.float()).sum(dim=-1)
    mass_far = (far_num / far_denom).mean().item() if num_far > 0 else 1.0

    k_eff = min(max(1, k_eval), num_far) if num_far > 0 else 0
    if k_eff == 0:
        recall_max = 1.0
        recall_mean = 1.0
        l0_recall = 1.0
        l1_recall = 1.0
    else:
        far_max_scores = page_mass_gqa_max.masked_fill(~is_far.unsqueeze(0), -1.0)
        far_mean_scores = page_mass_gqa_mean.masked_fill(~is_far.unsqueeze(0), -1.0)
        gt_max_idx = far_max_scores.topk(k_eff, dim=-1).indices  # [H_kv, k_eff]
        gt_mean_idx = far_mean_scores.topk(k_eff, dim=-1).indices

        hits_max = far_sel_mask.gather(1, gt_max_idx).float().sum(dim=-1) / float(k_eff)
        hits_mean = far_sel_mask.gather(1, gt_mean_idx).float().sum(dim=-1) / float(k_eff)
        recall_max = float(hits_max.mean().item())
        recall_mean = float(hits_mean.mean().item())

        if top_sb is not None:
            sb_h = top_sb[0, :, -1, :] if top_sb.ndim == 4 else top_sb
            m_0 = math.ceil(m_kv / blocks_per_sb)
            sb_mask = torch.zeros((h_kv, m_0), device=device, dtype=torch.bool)
            for h in range(h_kv):
                s_ids = sb_h[h]
                s_valid = s_ids[(s_ids >= 0) & (s_ids < m_0)].long()
                if s_valid.numel() > 0:
                    sb_mask[h, s_valid] = True
            gt_chapters = gt_max_idx // blocks_per_sb
            l0_hits = sb_mask.gather(1, gt_chapters)  # [H_kv, k_eff]
            l0_recall = float(l0_hits.float().mean().item())
            survivors = int(l0_hits.sum().item())
            if survivors > 0:
                l1_hits = far_sel_mask.gather(1, gt_max_idx) & l0_hits
                l1_recall = float(l1_hits.sum().item() / survivors)
            else:
                l1_recall = 0.0
        else:
            l0_recall = 1.0
            l1_recall = recall_max

    out: dict[str, float] = {
        "recall_at_k_gqa_max": float(recall_max),
        "recall_at_k_gqa_mean": float(recall_mean),
        "mass_captured_total": float(mass_total),
        "mass_captured_far": float(mass_far),
        "level0_chapter_recall": float(l0_recall),
        "level1_conditional_recall": float(l1_recall),
    }

    if needle_block_ids:
        n_t = torch.tensor(
            [b for b in needle_block_ids if 0 <= b < m_kv], device=device, dtype=torch.long
        )
        if n_t.numel() > 0:
            n_hits = sel_mask[:, n_t].float().mean().item()
            out["needle_page_hit_rate"] = float(n_hits)
            if top_sb is not None:
                sb_h = top_sb[0, :, -1, :] if top_sb.ndim == 4 else top_sb
                m_0 = math.ceil(m_kv / blocks_per_sb)
                sb_mask = torch.zeros((h_kv, m_0), device=device, dtype=torch.bool)
                for h in range(h_kv):
                    s_ids = sb_h[h]
                    s_valid = s_ids[(s_ids >= 0) & (s_ids < m_0)].long()
                    if s_valid.numel() > 0:
                        sb_mask[h, s_valid] = True
                out["needle_chapter_hit_rate"] = float(
                    sb_mask[:, n_t // blocks_per_sb].float().mean().item()
                )
            else:
                out["needle_chapter_hit_rate"] = float(n_hits)

    return out


def _default_sampled_layers(num_ssa_layers: int) -> list[int]:
    if num_ssa_layers <= 4:
        return list(range(num_ssa_layers))
    pts = [0, num_ssa_layers // 4, num_ssa_layers // 2, (3 * num_ssa_layers) // 4, num_ssa_layers - 1]
    return sorted(set(pts))


@torch.no_grad()
def evaluate_router_recall_for_prompt(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    ssa_cfg: SSAConfig,
    *,
    layer_indices: list[int] | None = None,
    chunk_size: int = 4096,
    needle_token_positions: list[int] | None = None,
    storage_tier: str = "pure_gpu",
    kv_backend_override: str | None = None,
    gpu_hot_blocks_per_head: int | None = None,
) -> dict[str, Any]:
    """Prefill `prompt_ids[:, :-1]`, capture final-token query/routing, and score exact recall."""
    model.eval()
    device = next(model.parameters()).device
    ids = prompt_ids.to(device=device, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)

    cfg_use = (
        replace(ssa_cfg, kv_backend=kv_backend_override)  # type: ignore[arg-type]
        if kv_backend_override is not None
        else ssa_cfg
    )
    cache = create_ssa_cache_for_model(
        model,
        cfg_use,
        batch_size=1,
        max_seq_len=int(ids.shape[1]) + 32,
        gpu_hot_blocks_per_head=gpu_hot_blocks_per_head,
    )
    ssa_c = getattr(cache, "ssa_cache", None) or cache._open_ssa_cache

    ssa_modules: list[SSAAttention] = [
        m for m in model.modules() if isinstance(m, SSAAttention)
    ]
    ssa_modules.sort(key=lambda m: m.ssa_layer_idx)
    sampled = _default_sampled_layers(len(ssa_modules)) if layer_indices is None else layer_indices
    sampled_set = set(sampled)

    # Normal fast prefill up to N - 1
    prefill_len = int(ids.shape[1]) - 1
    for start in range(0, prefill_len, chunk_size):
        end = min(prefill_len, start + chunk_size)
        _forward_with_cache(model, ids[:, start:end], cache=cache, use_cache=True)

    # Enable capture only for the final query token
    for mod in ssa_modules:
        if mod.ssa_layer_idx in sampled_set:
            mod.capture_last_q = True
            mod.store_router_output = True
            mod.router.capture_superblock_indices = True

    try:
        _forward_with_cache(model, ids[:, -1:], cache=cache, use_cache=True)

        needle_blks = (
            sorted({int(p) // ssa_cfg.block_size for p in needle_token_positions})
            if needle_token_positions
            else None
        )
        blocks_per_sb = ssa_cfg.superblock_size // ssa_cfg.block_size

        per_layer: list[dict[str, Any]] = []
        for mod in ssa_modules:
            if mod.ssa_layer_idx not in sampled_set:
                continue
            assert mod.last_q is not None and mod.last_router_output is not None
            p_max, p_mean = compute_exact_page_attention_streamed(
                mod.last_q,
                ssa_c,
                mod.ssa_layer_idx,
                sm_scale=mod.scaling,
            )
            metrics = score_router_recall(
                p_max,
                p_mean,
                mod.last_router_output.block_indices,
                mod.router.last_top_sb,
                n_sink_blocks=ssa_cfg.n_sink_blocks,
                n_window_blocks=ssa_cfg.n_window_blocks,
                k_eval=ssa_cfg.k_max,
                blocks_per_sb=blocks_per_sb,
                needle_block_ids=needle_blks,
            )
            metrics["ssa_layer_idx"] = int(mod.ssa_layer_idx)
            per_layer.append(metrics)
    finally:
        for mod in ssa_modules:
            mod.capture_last_q = False
            mod.store_router_output = False
            mod.router.capture_superblock_indices = False
            mod.router.last_top_sb = None
            mod.clear_cached_diagnostics()

    metric_keys = [
        k for k in per_layer[0].keys() if k != "ssa_layer_idx"
    ] if per_layer else []
    summary = {
        k: float(sum(row[k] for row in per_layer) / max(1, len(per_layer)))
        for k in metric_keys
    }
    offload_stats = dict(ssa_c.stats)
    del cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "context_length": int(ids.shape[1]),
        "num_sampled_layers": len(per_layer),
        "storage_tier": storage_tier,
        "kv_backend_actual": ssa_c.backend,
        "offload_stats": offload_stats,
        "summary": summary,
        "per_layer": per_layer,
    }


def render_router_recall_markdown(rows: list[dict[str, Any]]) -> str:
    """Render router recall sweep rows into a concise Markdown comparison table."""
    lines = [
        "| Context | Variant | Mitigation | SB Size | K0 | Recall@K | Far Mass | Total Mass | L0 Chapter | L1 Cond | Needle Hit |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        s = r["summary"]
        nh = s.get("needle_page_hit_rate", float("nan"))
        nh_str = f"{nh * 100:.1f}%" if not math.isnan(nh) else "n/a"
        lines.append(
            f"| {r['context_length']:,} | {r['router_type']} | {r['rope_mitigation']} | "
            f"{r['superblock_size']} | {r['top_k_superblocks']} | "
            f"{s['recall_at_k_gqa_max'] * 100:.1f}% | {s['mass_captured_far'] * 100:.1f}% | "
            f"{s['mass_captured_total'] * 100:.1f}% | {s['level0_chapter_recall'] * 100:.1f}% | "
            f"{s['level1_conditional_recall'] * 100:.1f}% | {nh_str} |"
        )
    return "\n".join(lines)


class _SmokeTokenizer:
    """Deterministic zero-download word/ASCII tokenizer for `--smoke-test`."""

    vocab_size = 512

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [((ord(ch) * 131 + i) % 480) + 16 for i, ch in enumerate(text)]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return ""


def _build_smoke_qwen2(device: torch.device) -> tuple[nn.Module, Any]:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=512,
        hidden_size=1024,
        intermediate_size=2048,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0},
    )
    model = Qwen2ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).eval()
    return model, _SmokeTokenizer()


def _run_smoke_test() -> list[dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = _build_smoke_qwen2(device)
    from evals.eval_h100_suite import build_multi_needle_prompt

    prompt_ids, _, needle_pos = build_multi_needle_prompt(tok, target_len=1024, num_needles=4, seed=42)
    variants = [
        ("envelope", "none", 1.0),
        ("envelope", "freq_mask", 1.0),
        ("envelope", "pair_norm", 1.0),
        ("envelope", "hybrid_center", 0.5),
        ("hybrid_cmp", "none", 0.5),
    ]
    rows: list[dict[str, Any]] = []
    for rtype, mit, lam in variants:
        ssa_cfg = SSAConfig(
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=128,
            qk_norm=False,
            block_size=32,
            superblock_size=256,
            superblock_threshold=8,
            top_k_superblocks=4,
            n_sink_blocks=1,
            n_window_blocks=2,
            k_min=1,
            k_max=8,
            router_type=rtype,  # type: ignore[arg-type]
            rope_mitigation=mit,  # type: ignore[arg-type]
            envelope_lambda=lam,
            fusion_mode="unified",
            kv_dtype="fp8" if device.type == "cuda" else "bf16",
            kv_backend="unified_zero_copy",
            enable_duo_attention=False,
            max_context_length=4096,
        )
        patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=False)
        res = evaluate_router_recall_for_prompt(
            model,
            prompt_ids,
            ssa_cfg,
            layer_indices=[0, 1],
            chunk_size=512,
            needle_token_positions=needle_pos,
        )
        for k, v in res["summary"].items():
            assert 0.0 <= v <= 1.0 + 1e-5, f"Out-of-range metric {k}={v}"
        rows.append(
            {
                "router_type": rtype,
                "rope_mitigation": mit,
                "superblock_size": 256,
                "top_k_superblocks": 4,
                **res,
            }
        )
    print(render_router_recall_markdown(rows))
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Profile exact 2-level Open-SSA router recall.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast zero-download local smoke verification.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct-1M")
    parser.add_argument("--config", type=str, default="configs/ssa_qwen25_7b_1m.yaml")
    parser.add_argument("--context-lens", type=str, default="32768,131072,262144")
    parser.add_argument("--mitigations", type=str, default="none,freq_mask,pair_norm,hybrid_center")
    parser.add_argument("--superblock-sizes", type=str, default="4096")
    parser.add_argument("--top-k-superblocks", type=int, default=16)
    parser.add_argument("--k-max", type=int, default=None)
    parser.add_argument("--router-types", type=str, default=None, help="Comma-separated router types (e.g. envelope,lightning_fp8).")
    parser.add_argument("--router-ckpt", type=str, default=None, help="Optional Stage-1 distilled router checkpoint (.pt).")
    parser.add_argument("--task", type=str, default="multi_niah", choices=["multi_niah", "ruler_qa_squad", "repo_qa"])
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--output-jsonl", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args(argv)

    if args.smoke_test:
        rows = _run_smoke_test()
        if args.output_jsonl:
            p = Path(args.output_jsonl)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        if args.output_md:
            p = Path(args.output_md)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(render_router_recall_markdown(rows) + "\n", encoding="utf-8")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from evals.eval_h100_suite import _build_task_prompt_with_meta

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_cfg = SSAConfig.from_yaml(args.config)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    _, text_cfg = _resolve_text_backbone_and_config(model)
    orig_max_pos = get_effective_orig_max_position_embeddings(text_cfg)

    ctx_lens = [int(x.strip()) for x in args.context_lens.split(",") if x.strip()]
    mitigations = [x.strip() for x in args.mitigations.split(",") if x.strip()]
    sb_sizes = [int(x.strip()) for x in args.superblock_sizes.split(",") if x.strip()]
    router_types = (
        [x.strip() for x in args.router_types.split(",") if x.strip()]
        if args.router_types
        else [base_cfg.router_type]
    )
    repo_root = Path(__file__).resolve().parents[1]

    rows = []
    for ctx_len in ctx_lens:
        if ctx_len > orig_max_pos:
            apply_yarn_to_hf_model(model, max_context_length=ctx_len)
        for sample_idx in range(max(1, args.num_samples)):
            sample_seed = args.seed + sample_idx
            prompt_ids, _, needle_pos, _, _ = _build_task_prompt_with_meta(
                args.task,
                tokenizer,
                ctx_len,
                sample_seed,
                repo_root,
                sample_idx=sample_idx,
                base_seed=args.seed,
                allow_offline_fallback=False,
            )
            for rtype in router_types:
                for sb_sz in sb_sizes:
                    for mit in mitigations:
                        lam = 0.5 if mit == "hybrid_center" and base_cfg.envelope_lambda == 1.0 else base_cfg.envelope_lambda
                        cfg = replace(
                            base_cfg,
                            router_type=rtype,  # type: ignore[arg-type]
                            superblock_size=sb_sz,
                            top_k_superblocks=args.top_k_superblocks,
                            k_max=args.k_max if args.k_max is not None else base_cfg.k_max,
                            rope_mitigation=mit,  # type: ignore[arg-type]
                            envelope_lambda=lam,
                            max_context_length=max(base_cfg.max_context_length, ctx_len + 64),
                        )
                        patch_hf_model_with_ssa(model, cfg, apply_yarn=False)
                        if args.router_ckpt and rtype != "envelope":
                            from training.train_ssa import load_router_checkpoint

                            load_router_checkpoint(model, args.router_ckpt)
                        res = evaluate_router_recall_for_prompt(
                            model,
                            prompt_ids,
                            cfg,
                            chunk_size=args.chunk_size,
                            needle_token_positions=needle_pos,
                        )
                        row = {
                            "model_id": args.model,
                            "task": args.task,
                            "sample_idx": sample_idx,
                            "seed": sample_seed,
                            "router_type": cfg.router_type,
                            "router_ckpt": args.router_ckpt if rtype != "envelope" else None,
                            "rope_mitigation": mit,
                            "superblock_size": sb_sz,
                            "top_k_superblocks": args.top_k_superblocks,
                            "k_max": cfg.k_max,
                            **res,
                        }
                        rows.append(row)
                        if args.output_jsonl:
                            p = Path(args.output_jsonl)
                            p.parent.mkdir(parents=True, exist_ok=True)
                            with p.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(row) + "\n")

    md = render_router_recall_markdown(rows)
    print(md)
    if args.output_md:
        p = Path(args.output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
