"""Resumable, Spot-safe, tiered H100 evaluation suite for Open-SSA vs. dense baselines."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
import inspect
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from typing import Any

import torch
import torch.nn as nn

from evals.hard_benchmarks import (
    _FILLER_TEXT,
    _encode,
    build_codebase_qa_prompt,
    build_common_words_prompt,
    build_variable_tracking_prompt,
    score_codebase_qa,
    score_common_words,
    score_numeric_answer,
)
from evals.perplexity import _forward_with_cache
from evals.real_benchmarks import (
    build_longbench_v2_prompt,
    build_ruler_squad_closed_book_prompt,
    build_ruler_squad_qa_prompt,
    score_mc_answer,
    score_squad_answer,
)
from evals.router_recall import _SmokeTokenizer, evaluate_router_recall_for_prompt
from models.config import SSAConfig
from models.hf_patch import (
    _resolve_text_backbone_and_config,
    apply_yarn_to_hf_model,
    create_ssa_cache_for_model,
    get_effective_orig_max_position_embeddings,
    patch_hf_model_with_ssa,
)

_STOP_SIGNAL: int | None = None


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _STOP_SIGNAL
    _STOP_SIGNAL = signum


def _install_signal_handlers() -> None:
    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)


def build_multi_needle_prompt(
    tokenizer: Any,
    target_len: int,
    *,
    num_needles: int = 4,
    query_needle_idx: int | None = None,
    seed: int = 0,
) -> tuple[torch.Tensor, str, list[int]]:
    """Build a Multi-Needle NIAH prompt with needles scattered across `[0.12, 0.88]` depth.

    Returns `(prompt_ids [1, N], target_passkey, target_needle_token_positions)`.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    needles: list[tuple[str, str]] = []
    for _ in range(num_needles):
        k_num = int(torch.randint(10000, 99999, (1,), generator=gen).item())
        v_num = int(torch.randint(100000, 999999, (1,), generator=gen).item())
        needles.append((str(k_num), str(v_num)))

    q_idx = (
        int(torch.randint(0, num_needles, (1,), generator=gen).item())
        if query_needle_idx is None
        else int(query_needle_idx) % num_needles
    )
    target_key, target_val = needles[q_idx]

    query_text = f"\nWhat is the passkey for key {target_key}? Answer with only the 6-digit passkey:"
    query_ids = _encode(tokenizer, query_text)
    filler_ids = _encode(tokenizer, _FILLER_TEXT)

    needle_chunks = [
        _encode(tokenizer, f" Remember that key {k} has passkey {v}. ") for k, v in needles
    ]
    total_needle_len = sum(len(c) for c in needle_chunks)
    haystack_budget = max(64, target_len - len(query_ids))
    filler_budget = max(0, haystack_budget - total_needle_len)
    repeats = (filler_budget // max(1, len(filler_ids))) + 1
    haystack = (filler_ids * repeats)[:filler_budget]

    if num_needles > 1:
        raw_d = sorted(0.06 + 0.88 * float(x) for x in torch.rand(num_needles, generator=gen).tolist())
        depths: list[float] = []
        for d in raw_d:
            if depths and d < depths[-1] + 0.05:
                d = min(0.94, depths[-1] + 0.05)
            depths.append(d)
    else:
        depths = [0.06 + 0.88 * float(torch.rand(1, generator=gen).item())]

    tokens: list[int] = []
    target_positions: list[int] = []
    prev = 0
    for idx, (depth, chunk) in enumerate(zip(depths, needle_chunks)):
        pos = min(filler_budget, max(prev, int(depth * filler_budget)))
        tokens.extend(haystack[prev:pos])
        start_tok = len(tokens)
        tokens.extend(chunk)
        if idx == q_idx:
            target_positions = list(range(start_tok, start_tok + len(chunk)))
        prev = pos
    tokens.extend(haystack[prev:])
    tokens.extend(query_ids)

    return torch.tensor([tokens], dtype=torch.long), target_val, target_positions


def build_multihop_qa_prompt(
    tokenizer: Any,
    target_len: int,
    *,
    num_distractors: int = 3,
    seed: int = 0,
) -> tuple[torch.Tensor, str]:
    """Build a 3-hop bridge-entity QA prompt scattered across `[0.18, 0.50, 0.82]` depth."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _rand_token() -> str:
        return str(int(torch.randint(10000, 99999, (1,), generator=gen).item()))

    eng_names = ["Alice", "Clara", "David", "Elena", "Marcus", "Nadia"]
    proj_names = ["Orbit", "Helios", "Vega", "Pulse", "Atlas", "Orion"]
    fac_names = ["Sector", "Vault", "Beacon", "Delta", "Apex", "Core"]
    e0 = eng_names[int(torch.randint(0, len(eng_names), (1,), generator=gen).item())]
    p0 = proj_names[int(torch.randint(0, len(proj_names), (1,), generator=gen).item())]
    f0 = fac_names[int(torch.randint(0, len(fac_names), (1,), generator=gen).item())]
    tag0 = int(torch.randint(10, 99, (1,), generator=gen).item())
    t_eng, t_proj, t_fac = f"{e0}_{tag0}", f"{p0}_{tag0}", f"{f0}_{tag0}"

    target_code = _rand_token()
    facts_by_hop: list[list[str]] = [[], [], []]
    facts_by_hop[0].append(f"Engineer {t_eng} leads Project {t_proj}.")
    facts_by_hop[1].append(f"Project {t_proj} runs in Facility {t_fac}.")
    facts_by_hop[2].append(f"Facility {t_fac} uses access token {target_code}.")

    for d in range(1, num_distractors + 1):
        d_code = _rand_token()
        facts_by_hop[0].append(f"Engineer Bob_{d} leads Project Nova_{d}.")
        facts_by_hop[1].append(f"Project Nova_{d} runs in Facility Wing_{d}.")
        facts_by_hop[2].append(f"Facility Wing_{d} uses access token {d_code}.")

    hop_chunks = [_encode(tokenizer, " " + " ".join(hop) + " ") for hop in facts_by_hop]
    query_text = (
        "\nFollow the 3-hop facts above: Engineer -> Project -> Facility -> Access Token. "
        f"What is the exact 5-digit access token for the facility where Engineer {t_eng}'s project runs? "
        "Answer with only the number:"
    )
    query_ids = _encode(tokenizer, query_text)
    filler_ids = _encode(tokenizer, _FILLER_TEXT)

    total_fact_len = sum(len(c) for c in hop_chunks)
    haystack_budget = max(64, target_len - len(query_ids))
    filler_budget = max(0, haystack_budget - total_fact_len)
    repeats = (filler_budget // max(1, len(filler_ids))) + 1
    haystack = (filler_ids * repeats)[:filler_budget]

    raw_d = sorted(0.06 + 0.88 * float(x) for x in torch.rand(3, generator=gen).tolist())
    depths: list[float] = []
    for d_val in raw_d:
        if depths and d_val < depths[-1] + 0.05:
            d_val = min(0.94, depths[-1] + 0.05)
        depths.append(d_val)
    tokens: list[int] = []
    prev = 0
    for depth, chunk in zip(depths, hop_chunks):
        pos = min(filler_budget, max(prev, int(depth * filler_budget)))
        tokens.extend(haystack[prev:pos])
        tokens.extend(chunk)
        prev = pos
    tokens.extend(haystack[prev:])
    tokens.extend(query_ids)
    return torch.tensor([tokens], dtype=torch.long), target_code


def select_storage_policy(
    *,
    model_params_bytes: int,
    num_layers: int,
    h_kv: int,
    head_dim: int,
    block_size: int,
    ctx_len: int,
    mode: str,
    kv_backend_arg: str,
    gpu_vram_bytes: int,
    explicit_hot_blocks: int | None = None,
) -> tuple[str, str, int | None]:
    """Select `(kv_backend_actual, storage_tier, gpu_hot_blocks_per_head)` cleanly.

    Separates `pure_gpu` vs. `cpu_offload` (`offload_lossless`) so beyond-VRAM Tier-2
    runs are never mixed into pure-GPU throughput comparisons.
    """
    if mode == "dense_fa2":
        return "dense_dynamic", "pure_gpu", None

    if kv_backend_arg == "unified_zero_copy":
        return "unified_zero_copy", "pure_gpu", explicit_hot_blocks
    if kv_backend_arg == "offload_lossless":
        return "offload_lossless", "cpu_offload", explicit_hot_blocks or 2048
    if kv_backend_arg == "evict_sublinear":
        return "evict_sublinear", "pure_gpu_evict", explicit_hot_blocks or 512

    # kv_backend_arg == "auto": fit inside GPU VRAM if headroom exists, else offload_lossless
    bytes_per_kv_tok = 2 * h_kv * head_dim * (
        1.08 if mode == "ssa_fp8" else (1.15 if mode == "ssa_int8" else 2.0)
    )
    est_kv_bytes = int(num_layers * ctx_len * bytes_per_kv_tok)
    scratch_bytes = 4 * (1024**3)
    if gpu_vram_bytes <= 0 or (model_params_bytes + est_kv_bytes + scratch_bytes) <= int(0.90 * gpu_vram_bytes):
        return "unified_zero_copy", "pure_gpu", explicit_hot_blocks

    # Beyond pure-GPU ceiling: keep as many hot blocks on GPU as safely fit, offload rest to pinned CPU
    avail_for_kv = max(2 * (1024**3), int(0.82 * gpu_vram_bytes) - model_params_bytes - scratch_bytes)
    bytes_per_blk_all_layers = max(1, int(num_layers * block_size * bytes_per_kv_tok))
    max_hot_blks = max(128, min(4096, avail_for_kv // bytes_per_blk_all_layers))
    hot_blks = explicit_hot_blocks if explicit_hot_blocks is not None else int(max_hot_blks)
    return "offload_lossless", "cpu_offload", hot_blks


def load_completed_trials(jsonl_path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    """Load append-only JSONL checkpoints, safely skipping any truncated trailing line."""
    rows: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if not jsonl_path.exists():
        return rows, done_ids

    raw_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
            tid = str(rec.get("trial_id", ""))
            if tid and tid not in done_ids:
                rows.append(rec)
                done_ids.add(tid)
        except json.JSONDecodeError as exc:
            print(
                f"[WARN] Skipping corrupt/truncated JSONL line {idx + 1} in {jsonl_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
    return rows, done_ids


def append_trial_checkpoint(
    jsonl_path: Path,
    record: dict[str, Any],
    gcs_uri: str | None = None,
) -> None:
    """Atomically append + fsync a single trial JSONL line and optionally sync to GCS."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())

    if gcs_uri:
        dest = gcs_uri.rstrip("/") + "/" + jsonl_path.name
        for cmd in (["gcloud", "storage", "cp", str(jsonl_path), dest], ["gsutil", "cp", str(jsonl_path), dest]):
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
                break
            except (FileNotFoundError, subprocess.SubprocessError):
                continue


def wilson_ci(mean_acc: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score interval `(lo, hi)` in `[0, 1]` for `n` trials."""
    if n <= 0:
        return 0.0, 0.0
    p = max(0.0, min(1.0, float(mean_acc)))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def render_h100_markdown_report(rows: list[dict[str, Any]]) -> str:
    """Render Paired Summary (when n > 1), Pure-GPU, CPU-Offload, and Router-Recall tables."""
    pure_gpu = [r for r in rows if r.get("storage_tier") == "pure_gpu"]
    cpu_offload = [r for r in rows if r.get("storage_tier") == "cpu_offload"]
    recall_rows = [r for r in rows if isinstance(r.get("router_recall"), dict)]

    parts: list[str] = []

    # Group by (model, ctx, task, mode, k_max, mitigation, router_type, storage_tier) for Table 0 when n > 1
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    dense_by_prompt: dict[tuple[str, int, str, int], float] = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        gk = (
            r["model_id"],
            int(r["context_length"]),
            r["task"],
            r["mode"],
            int(r.get("k_max", 0)),
            r.get("rope_mitigation", "none"),
            r.get("router_type", "envelope"),
            r.get("storage_tier", "pure_gpu"),
        )
        groups.setdefault(gk, []).append(r)
        if r["mode"] == "dense_fa2":
            dense_by_prompt[(r["model_id"], int(r["context_length"]), r["task"], int(r.get("seed", 0)))] = float(
                r["accuracy"]
            )

    if any(len(g) > 1 for g in groups.values()):
        parts.append("## Table 0 — Paired Summary (Mean Acc, 95% Wilson CI, Paired Δ vs Dense)\n")
        parts.append(
            "| Model | Ctx | Task | Mode | k_max | Router | Storage | n | Acc (95% CI) | Paired Δ vs Dense | Mean TTFT (s) | Peak VRAM (GiB) |"
        )
        parts.append(
            "| :--- | ---: | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |"
        )
        for gk, grp in groups.items():
            model_id, ctx, task, mode, kmax, _, rtype, stier = gk
            n = len(grp)
            acc = sum(float(x["accuracy"]) for x in grp) / n
            lo, hi = wilson_ci(acc, n)
            paired_deltas = [
                float(x["accuracy"]) - dense_by_prompt[(model_id, ctx, task, int(x.get("seed", 0)))]
                for x in grp
                if mode != "dense_fa2" and (model_id, ctx, task, int(x.get("seed", 0))) in dense_by_prompt
            ]
            if mode == "dense_fa2":
                delta_str = "ref"
            elif paired_deltas:
                d_mean = sum(paired_deltas) / len(paired_deltas)
                delta_str = f"{d_mean * 100:+.1f} pts (n={len(paired_deltas)})"
            else:
                delta_str = "-"
            mean_ttft = sum(float(x["prefill_s"]) for x in grp) / n
            peak_vram = max(float(x["total_peak_alloc_gib"]) for x in grp)
            parts.append(
                f"| {model_id} | {ctx:,} | {task} | {mode} | {kmax} | {rtype} | {stier} | {n} | "
                f"{acc * 100:.1f}% ({lo * 100:.1f}–{hi * 100:.1f}%) | {delta_str} | {mean_ttft:.2f} | {peak_vram:.2f} |"
            )
        parts.append("")

    parts.append("## Table 1 — Pure-GPU Apples-to-Apples (`unified_zero_copy` vs. `dense_fa2`)\n")
    if pure_gpu:
        parts.append(
            "| Model | Ctx | Task | Mode | Mitigation | Status | Acc | Prefill TTFT (s) | Prefill (tok/s) | Decode (ms/tok) | Peak VRAM (GiB) |"
        )
        parts.append(
            "| :--- | ---: | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for r in pure_gpu:
            if r.get("status") != "ok":
                parts.append(
                    f"| {r['model_id']} | {r['context_length']:,} | {r['task']} | {r['mode']} | "
                    f"{r['rope_mitigation']} | {r['status'].upper()} | - | - | - | - | - |"
                )
            else:
                parts.append(
                    f"| {r['model_id']} | {r['context_length']:,} | {r['task']} | {r['mode']} | "
                    f"{r['rope_mitigation']} | OK | {r['accuracy'] * 100:.1f}% | {r['prefill_s']:.2f} | "
                    f"{r['prefill_tok_per_s']:.1f} | {r['decode_ms_per_tok']:.2f} | "
                    f"{r['total_peak_alloc_gib']:.2f} |"
                )
    else:
        parts.append("_No pure-GPU trials recorded._")

    parts.append("\n## Table 2 — Beyond-VRAM CPU-Offload (`offload_lossless`, Tagged Separately)\n")
    if cpu_offload:
        parts.append(
            "| Model | Ctx | Task | Mode | Hot Blks | Offloads | Reloads | Status | Acc | Prefill TTFT (s) | Decode (ms/tok) | Peak VRAM (GiB) |"
        )
        parts.append(
            "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |"
        )
        for r in cpu_offload:
            st = r.get("offload_stats") or {}
            hot = r.get("gpu_hot_blocks_per_head") or "-"
            if r.get("status") != "ok":
                parts.append(
                    f"| {r['model_id']} | {r['context_length']:,} | {r['task']} | {r['mode']} | "
                    f"{hot} | {st.get('offloads', 0)} | {st.get('reloads', 0)} | {r['status'].upper()} | - | - | - | - |"
                )
            else:
                parts.append(
                    f"| {r['model_id']} | {r['context_length']:,} | {r['task']} | {r['mode']} | "
                    f"{hot} | {st.get('offloads', 0)} | {st.get('reloads', 0)} | OK | "
                    f"{r['accuracy'] * 100:.1f}% | {r['prefill_s']:.2f} | {r['decode_ms_per_tok']:.2f} | "
                    f"{r['total_peak_alloc_gib']:.2f} |"
                )
    else:
        parts.append("_No CPU-offload trials recorded._")

    if recall_rows:
        parts.append("\n## Table 3 — Exact Router Recall & 2-Level Funnel\n")
        parts.append(
            "| Model | Ctx | Task | Storage | Mitigation | SB | K0 | Recall@K | Far Mass | Total Mass | L0 Chapter | L1 Cond | Needle Hit |"
        )
        parts.append(
            "| :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for r in recall_rows:
            s = r["router_recall"]["summary"]
            nh = s.get("needle_page_hit_rate", float("nan"))
            nh_str = f"{nh * 100:.1f}%" if not math.isnan(nh) else "n/a"
            parts.append(
                f"| {r['model_id']} | {r['context_length']:,} | {r['task']} | {r['storage_tier']} | "
                f"{r['rope_mitigation']} | {r['superblock_size']} | {r['top_k_superblocks']} | "
                f"{s['recall_at_k_gqa_max'] * 100:.1f}% | {s['mass_captured_far'] * 100:.1f}% | "
                f"{s['mass_captured_total'] * 100:.1f}% | {s['level0_chapter_recall'] * 100:.1f}% | "
                f"{s['level1_conditional_recall'] * 100:.1f}% | {nh_str} |"
            )

    return "\n".join(parts)


@torch.no_grad()
def _run_single_trial_inference(
    model: nn.Module,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    *,
    mode: str,
    ssa_cfg: SSAConfig | None,
    kv_backend_actual: str,
    gpu_hot_blocks: int | None,
    chunk_size: int,
    max_new_tokens: int,
) -> tuple[str, dict[str, Any]]:
    from transformers.cache_utils import DynamicCache

    device = next(model.parameters()).device
    ids = prompt_ids.to(device=device, dtype=torch.long)
    _, text_cfg = _resolve_text_backbone_and_config(model)

    if mode == "dense_fa2":
        cache: Any = DynamicCache(config=text_cfg)
        ssa_c = None
    else:
        assert ssa_cfg is not None
        cfg_run = replace(ssa_cfg, kv_backend=kv_backend_actual)  # type: ignore[arg-type]
        cache = create_ssa_cache_for_model(
            model,
            cfg_run,
            batch_size=1,
            max_seq_len=int(ids.shape[1]) + max_new_tokens + 64,
            gpu_hot_blocks_per_head=gpu_hot_blocks,
        )
        ssa_c = getattr(cache, "ssa_cache", None) or cache._open_ssa_cache

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start_vram = int(torch.cuda.memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
    else:
        start_vram = 0

    sig_params = inspect.signature(model.forward).parameters
    supports_logits_to_keep = "logits_to_keep" in sig_params
    cache_kw = "cache" if "cache" in sig_params else "past_key_values"

    t0 = time.perf_counter()
    last_logits: torch.Tensor | None = None
    total_toks = int(ids.shape[1])
    for start in range(0, total_toks, chunk_size):
        end = min(total_toks, start + chunk_size)
        kw: dict[str, Any] = {"input_ids": ids[:, start:end], cache_kw: cache, "use_cache": True}
        if supports_logits_to_keep:
            kw["logits_to_keep"] = 1
        out = model(**kw)
        last_logits = out.logits[:, -1, :]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t0
    assert last_logits is not None

    gen_toks = [last_logits.argmax(dim=-1, keepdim=True)]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    td0 = time.perf_counter()
    max_steps = max(1, max_new_tokens - 1)
    dec_steps = 0
    if eos_id is None or int(gen_toks[-1].item()) != int(eos_id):
        for _ in range(max_steps):
            kw = {"input_ids": gen_toks[-1], cache_kw: cache, "use_cache": True}
            if supports_logits_to_keep:
                kw["logits_to_keep"] = 1
            out = model(**kw)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_toks.append(nxt)
            dec_steps += 1
            if eos_id is not None and int(nxt.item()) == int(eos_id):
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dec_s = time.perf_counter() - td0
    dec_ms = (dec_s / max(1, dec_steps)) * 1e3

    if device.type == "cuda":
        peak_vram_mib = max(0, int(torch.cuda.max_memory_allocated(device)) - start_vram) / (1024**2)
        total_peak_gib = int(torch.cuda.max_memory_allocated(device)) / (1024**3)
    else:
        peak_vram_mib = 0.0
        total_peak_gib = 0.0

    offload_stats = dict(ssa_c.stats) if ssa_c is not None else {"allocs": 0, "evictions": 0, "offloads": 0, "reloads": 0}
    ssa_kv_mib = (
        ssa_c.memory_stats()["gpu_total_bytes"] / (1024**2)
        if ssa_c is not None
        else 0.0
    )
    decoded = tokenizer.decode(torch.cat(gen_toks, dim=1)[0], skip_special_tokens=True)

    del cache, ids, last_logits, gen_toks
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    getattr(torch._C, "_host_emptyCache", lambda: None)()

    return decoded, {
        "prefill_s": float(prefill_s),
        "prefill_tok_per_s": float(total_toks / max(1e-6, prefill_s)),
        "decode_ms_per_tok": float(dec_ms),
        "decode_tok_per_s": float(1000.0 / max(1e-6, dec_ms)),
        "peak_vram_mib": float(peak_vram_mib),
        "total_peak_alloc_gib": float(total_peak_gib),
        "ssa_kv_mib": float(ssa_kv_mib),
        "offload_stats": offload_stats,
    }


def _get_chat_template_affixes(tokenizer: Any) -> tuple[list[int], list[int], bool]:
    """Extract `(prefix_ids, suffix_ids, applied)` when tokenizer provides a chat_template."""
    if not getattr(tokenizer, "chat_template", None) or not hasattr(tokenizer, "apply_chat_template"):
        return [], [], False
    sentinel = "__OPEN_SSA_PROMPT_SENTINEL__"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(rendered, str) or sentinel not in rendered:
        return [], [], False
    prefix_str, suffix_str = rendered.split(sentinel, 1)
    prefix_ids = _encode(tokenizer, prefix_str) if prefix_str else []
    suffix_ids = _encode(tokenizer, suffix_str) if suffix_str else []
    return prefix_ids, suffix_ids, True


def _build_task_prompt_with_meta(
    task: str,
    tokenizer: Any,
    ctx_len: int,
    seed: int,
    repo_root: Path,
    *,
    sample_idx: int = 0,
    base_seed: int | None = None,
    allow_offline_fallback: bool = False,
) -> tuple[torch.Tensor, Any, list[int] | None, bool, dict[str, Any]]:
    prefix_ids, suffix_ids, chat_applied = _get_chat_template_affixes(tokenizer)
    inner_len = max(64, ctx_len - len(prefix_ids) - len(suffix_ids))
    perm_seed = seed if base_seed is None else base_seed
    task_meta: dict[str, Any] = {"dataset_name": f"synthetic/{task}", "full_context_preserved": True}

    if task == "multi_niah":
        ids, tgt, needle_pos = build_multi_needle_prompt(tokenizer, inner_len, num_needles=4, seed=seed)
    elif task == "ruler_vt":
        ids, tgt = build_variable_tracking_prompt(tokenizer, inner_len, num_hops=4, num_distractors=3, seed=seed)
        needle_pos = None
    elif task == "ruler_cwe":
        ids, tgt = build_common_words_prompt(
            tokenizer, inner_len, num_common=3, common_freq=25, max_distractor_freq=2, seed=seed
        )
        needle_pos = None
    elif task == "ruler_multihop_qa":
        ids, tgt = build_multihop_qa_prompt(tokenizer, inner_len, num_distractors=3, seed=seed)
        needle_pos = None
    elif task == "repo_qa":
        ids, tgt = build_codebase_qa_prompt(tokenizer, repo_root, inner_len, seed=seed)
        needle_pos = None
    elif task == "ruler_qa_squad":
        ids, tgt, needle_pos, task_meta = build_ruler_squad_qa_prompt(
            tokenizer,
            inner_len,
            seed=perm_seed,
            sample_idx=sample_idx,
            allow_offline_fallback=allow_offline_fallback,
        )
    elif task == "ruler_qa_squad_closed_book":
        ids, tgt, task_meta = build_ruler_squad_closed_book_prompt(
            tokenizer,
            seed=perm_seed,
            sample_idx=sample_idx,
            allow_offline_fallback=allow_offline_fallback,
        )
        needle_pos = None
    elif task == "longbench_v2":
        ids, tgt, task_meta = build_longbench_v2_prompt(
            tokenizer,
            inner_len,
            seed=perm_seed,
            sample_idx=sample_idx,
            allow_offline_fallback=allow_offline_fallback,
        )
        needle_pos = None
    else:
        raise ValueError(f"Unknown task: {task}")

    if chat_applied:
        parts: list[torch.Tensor] = []
        if prefix_ids:
            parts.append(torch.tensor([prefix_ids], dtype=torch.long))
        parts.append(ids)
        if suffix_ids:
            parts.append(torch.tensor([suffix_ids], dtype=torch.long))
        ids = torch.cat(parts, dim=1)
        if needle_pos is not None:
            shift = len(prefix_ids)
            needle_pos = [p + shift for p in needle_pos]

    return ids, tgt, needle_pos, chat_applied, task_meta


def _build_task_prompt(
    task: str,
    tokenizer: Any,
    ctx_len: int,
    seed: int,
    repo_root: Path,
) -> tuple[torch.Tensor, Any, list[int] | None, bool]:
    ids, tgt, needle_pos, chat_applied, _ = _build_task_prompt_with_meta(
        task, tokenizer, ctx_len, seed, repo_root
    )
    return ids, tgt, needle_pos, chat_applied


def _score_task_output(task: str, decoded: str, target: Any) -> float:
    if task in ("multi_niah", "ruler_vt", "ruler_multihop_qa"):
        return float(score_numeric_answer(decoded, str(target)))
    if task == "ruler_cwe":
        return float(score_common_words(decoded, target))
    if task == "repo_qa":
        return float(score_codebase_qa(decoded, target))
    if task in ("ruler_qa_squad", "ruler_qa_squad_closed_book"):
        return float(score_squad_answer(decoded, target))
    if task == "longbench_v2":
        return float(score_mc_answer(decoded, str(target)))
    raise ValueError(f"Unknown task: {task}")


def _build_smoke_model(device: torch.device) -> tuple[nn.Module, Any]:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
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
    cfg.dual_chunk_attention_config = {
        "chunk_size": 512,
        "local_size": 128,
        "original_max_position_embeddings": 512,
    }
    model = Qwen2ForCausalLM(cfg).to(
        device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    ).eval()
    return model, _SmokeTokenizer()


def _tier_trial_specs(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.smoke_test or args.tier == "smoke":
        return [
            {"mode": "dense_fa2", "ctx_len": 512, "task": "multi_niah", "mitigation": "none", "sb_size": 256, "k0": 4, "kv_backend": "auto", "hot_blks": None, "recall": False},
            {"mode": "ssa_bf16", "ctx_len": 512, "task": "multi_niah", "mitigation": "none", "sb_size": 256, "k0": 4, "kv_backend": "unified_zero_copy", "hot_blks": None, "recall": False},
            {"mode": "ssa_fp8", "ctx_len": 512, "task": "multi_niah", "mitigation": "none", "sb_size": 256, "k0": 4, "kv_backend": "unified_zero_copy", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 512, "task": "ruler_vt", "mitigation": "none", "sb_size": 256, "k0": 4, "kv_backend": "unified_zero_copy", "hot_blks": None, "recall": False},
            {"mode": "ssa_fp8", "ctx_len": 512, "task": "ruler_cwe", "mitigation": "none", "sb_size": 256, "k0": 4, "kv_backend": "unified_zero_copy", "hot_blks": None, "recall": False},
            {"mode": "ssa_fp8", "ctx_len": 512, "task": "ruler_multihop_qa", "mitigation": "none", "sb_size": 256, "k0": 4, "kv_backend": "unified_zero_copy", "hot_blks": None, "recall": False},
            {"mode": "ssa_fp8", "ctx_len": 512, "task": "repo_qa", "mitigation": "none", "sb_size": 256, "k0": 4, "kv_backend": "unified_zero_copy", "hot_blks": None, "recall": False},
            {"mode": "ssa_fp8", "ctx_len": 1024, "task": "multi_niah", "mitigation": "freq_mask", "sb_size": 256, "k0": 4, "kv_backend": "unified_zero_copy", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 1024, "task": "multi_niah", "mitigation": "pair_norm", "sb_size": 256, "k0": 4, "kv_backend": "unified_zero_copy", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 1024, "task": "multi_niah", "mitigation": "hybrid_center", "sb_size": 256, "k0": 4, "kv_backend": "unified_zero_copy", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 1536, "task": "multi_niah", "mitigation": "none", "sb_size": 256, "k0": 4, "kv_backend": "offload_lossless", "hot_blks": 36, "recall": True},
        ]

    if args.tier == "tier1_7b_sanity":
        return [
            {"mode": "dense_fa2", "ctx_len": 32_768, "task": "multi_niah", "mitigation": "none", "sb_size": 4096, "k0": 32, "kv_backend": "auto", "hot_blks": None, "recall": False},
            {"mode": "dense_fa2", "ctx_len": 32_768, "task": "ruler_vt", "mitigation": "none", "sb_size": 4096, "k0": 32, "kv_backend": "auto", "hot_blks": None, "recall": False},
            {"mode": "ssa_fp8", "ctx_len": 32_768, "task": "multi_niah", "mitigation": "hybrid_center", "sb_size": 4096, "k0": 32, "kv_backend": "auto", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 32_768, "task": "ruler_vt", "mitigation": "hybrid_center", "sb_size": 4096, "k0": 32, "kv_backend": "auto", "hot_blks": None, "recall": False},
            {"mode": "ssa_fp8", "ctx_len": 262_144, "task": "multi_niah", "mitigation": "hybrid_center", "sb_size": 4096, "k0": 32, "kv_backend": "auto", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 262_144, "task": "ruler_vt", "mitigation": "hybrid_center", "sb_size": 4096, "k0": 32, "kv_backend": "auto", "hot_blks": None, "recall": False},
            {"mode": "ssa_fp8", "ctx_len": 524_288, "task": "multi_niah", "mitigation": "hybrid_center", "sb_size": 4096, "k0": 32, "kv_backend": "auto", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 1_048_576, "task": "multi_niah", "mitigation": "hybrid_center", "sb_size": 4096, "k0": 32, "kv_backend": "auto", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 524_288, "task": "multi_niah", "mitigation": "hybrid_center", "sb_size": 1024, "k0": 64, "kv_backend": "auto", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 524_288, "task": "ruler_vt", "mitigation": "hybrid_center", "sb_size": 1024, "k0": 64, "kv_backend": "auto", "hot_blks": None, "recall": False},
            {"mode": "ssa_fp8", "ctx_len": 1_048_576, "task": "multi_niah", "mitigation": "hybrid_center", "sb_size": 1024, "k0": 64, "kv_backend": "auto", "hot_blks": None, "recall": True},
            {"mode": "ssa_fp8", "ctx_len": 1_048_576, "task": "ruler_vt", "mitigation": "hybrid_center", "sb_size": 1024, "k0": 64, "kv_backend": "auto", "hot_blks": None, "recall": False},
        ]

    ctx_lens = (
        [int(x.strip()) for x in args.context_lens.split(",") if x.strip()]
        if args.context_lens
        else [32768, 131072, 262144, 524288, 1048576]
    )
    if args.tier == "tier1_7b_recall":
        tasks = [x.strip() for x in args.tasks.split(",") if x.strip()] if args.tasks else ["multi_niah", "ruler_vt"]
        modes = [x.strip() for x in args.modes.split(",") if x.strip()] if args.modes else ["ssa_fp8"]
        mits = [x.strip() for x in args.mitigations.split(",") if x.strip()] if args.mitigations else ["none", "freq_mask", "pair_norm", "hybrid_center"]
        sbs = [int(x.strip()) for x in args.superblock_sizes.split(",") if x.strip()] if args.superblock_sizes else [4096, 1024]
        recall_flag = True
    else:
        tasks = [x.strip() for x in args.tasks.split(",") if x.strip()] if args.tasks else ["multi_niah", "ruler_vt", "ruler_cwe", "ruler_multihop_qa", "repo_qa"]
        modes = [x.strip() for x in args.modes.split(",") if x.strip()] if args.modes else ["dense_fa2", "ssa_bf16", "ssa_int8"]
        mits = [x.strip() for x in args.mitigations.split(",") if x.strip()] if args.mitigations else ["hybrid_center"]
        sbs = [int(x.strip()) for x in args.superblock_sizes.split(",") if x.strip()] if args.superblock_sizes else [1024]
        recall_flag = bool(args.log_router_recall)

    kmax_list = (
        [int(x.strip()) for x in args.k_max_list.split(",") if x.strip()]
        if getattr(args, "k_max_list", None)
        else [None]
    )
    num_samples = max(1, int(getattr(args, "num_samples", 1)))
    r_type = getattr(args, "router_type", None)
    r_ckpt = getattr(args, "router_ckpt", None)

    specs: list[dict[str, Any]] = []
    for ctx in ctx_lens:
        for mode in modes:
            m_list = ["none"] if mode == "dense_fa2" else mits
            sb_list = [sbs[0]] if mode == "dense_fa2" else sbs
            km_list = [None] if mode == "dense_fa2" else kmax_list
            for km in km_list:
                for sb in sb_list:
                    for mit in m_list:
                        for task in tasks:
                            for s_idx in range(num_samples):
                                specs.append(
                                    {
                                        "mode": mode,
                                        "ctx_len": ctx,
                                        "task": task,
                                        "mitigation": mit,
                                        "sb_size": sb,
                                        "k0": args.top_k_superblocks,
                                        "k_max": km,
                                        "router_type": r_type,
                                        "router_ckpt": r_ckpt,
                                        "kv_backend": args.kv_backend,
                                        "hot_blks": args.gpu_hot_blocks,
                                        "sample_idx": s_idx,
                                        "recall": recall_flag and (mode != "dense_fa2") and (task in ("multi_niah", "ruler_qa_squad")),
                                    }
                                )
    return specs


def _load_fresh_hf_model(
    model_id: str,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[nn.Module, str]:
    from transformers import AutoModelForCausalLM

    if mode == "dense_fa2":
        for impl in ("flash_attention_2", "sdpa"):
            try:
                m = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=dtype, attn_implementation=impl
                ).to(device).eval()
                return m, impl
            except Exception:
                continue
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    return m, "ssa_triton"


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run tiered, Spot-resumable Open-SSA H100 evaluation suite.")
    parser.add_argument("--smoke-test", action="store_true", help="Zero-download local smoke test covering all modes & SIGTERM resume.")
    parser.add_argument(
        "--tier",
        type=str,
        default="tier1_7b_recall",
        choices=["smoke", "tier1_7b_recall", "tier1_7b_sanity", "tier1_7b_full", "tier2_14b_flagship"],
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--context-lens", type=str, default=None)
    parser.add_argument("--tasks", type=str, default=None)
    parser.add_argument("--modes", type=str, default=None)
    parser.add_argument("--mitigations", type=str, default=None)
    parser.add_argument("--superblock-sizes", type=str, default=None)
    parser.add_argument("--top-k-superblocks", type=int, default=64)
    parser.add_argument("--k-max-list", type=str, default=None, help="Optional comma-separated k_max sweep values (e.g. 64,128,256,512).")
    parser.add_argument("--router-type", type=str, default=None, choices=["envelope", "hybrid_cmp", "lightning_fp8"])
    parser.add_argument("--router-ckpt", type=str, default=None, help="Optional Stage-1 distilled router checkpoint (.pt).")
    parser.add_argument("--num-samples", type=int, default=1, help="Number of paired seeds per cell (seed, seed+1, ...).")
    parser.add_argument("--kv-backend", type=str, default="auto", choices=["auto", "unified_zero_copy", "offload_lossless", "evict_sublinear"])
    parser.add_argument("--gpu-hot-blocks", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-router-recall", action="store_true")
    parser.add_argument("--output-jsonl", type=str, default="docs/results/h100_eval.jsonl")
    parser.add_argument("--output-md", type=str, default="docs/results/h100_eval.md")
    parser.add_argument("--gcs-bucket", type=str, default=None, help="Optional gs://bucket/prefix for immediate checkpoint backup.")
    return parser


def main(argv: list[str] | None = None) -> None:
    _install_signal_handlers()
    args = _build_cli_parser().parse_args(argv)
    is_smoke = bool(args.smoke_test or args.tier == "smoke")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gpu_vram_bytes = (
        int(torch.cuda.get_device_properties(device).total_memory)
        if device.type == "cuda"
        else 0
    )

    if is_smoke:
        model_id = "smoke/qwen2-2L-1024"
        base_cfg = SSAConfig(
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
            router_type="envelope",
            envelope_lambda=1.0,
            fusion_mode="unified",
            kv_dtype="fp8" if device.type == "cuda" else "bf16",
            kv_backend="unified_zero_copy",
            bf16_recent_blocks=2,
            enable_duo_attention=False,
            max_context_length=4096,
        )
        chunk_size = min(args.chunk_size, 256)
        max_new_tokens = min(args.max_new_tokens, 6)
    elif args.tier == "tier2_14b_flagship":
        model_id = args.model or "Qwen/Qwen2.5-14B-Instruct-1M"
        base_cfg = SSAConfig.from_yaml(args.config or "configs/ssa_qwen25_14b_1m.yaml")
        chunk_size = args.chunk_size
        max_new_tokens = args.max_new_tokens
    else:
        model_id = args.model or "Qwen/Qwen2.5-7B-Instruct-1M"
        base_cfg = SSAConfig.from_yaml(args.config or "configs/ssa_qwen25_7b_1m.yaml")
        chunk_size = args.chunk_size
        max_new_tokens = args.max_new_tokens

    jsonl_path = Path(args.output_jsonl)
    md_path = Path(args.output_md)
    repo_root = Path(__file__).resolve().parents[1]

    rows, completed_ids = load_completed_trials(jsonl_path)
    if jsonl_path.exists():
        # Ensure any truncated/corrupt trailing line from a hard preemption cannot glue onto the next append
        raw_nonempty = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(raw_nonempty) != len(rows):
            jsonl_path.write_text(
                "".join(json.dumps(r) + "\n" for r in rows),
                encoding="utf-8",
            )
    specs = _tier_trial_specs(args)

    tokenizer: Any = None
    cached_model: nn.Module | None = None
    cached_mode: str | None = None
    cached_attn_impl: str = ""
    orig_rotary_emb: Any = None
    orig_cfg_max_pos: int | None = None

    if not is_smoke:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)

    for spec in specs:
        if _STOP_SIGNAL is not None:
            print(f"[INFO] Received signal {_STOP_SIGNAL}; stopping cleanly after checkpoint.", flush=True)
            break

        trial_seed = int(args.seed) + int(spec.get("sample_idx", 0))
        trial_id = (
            f"{model_id}|{spec['mode']}|ctx={spec['ctx_len']}|{spec['task']}|"
            f"mit={spec['mitigation']}|sb={spec['sb_size']}|k0={spec['k0']}|"
            f"kvb={spec['kv_backend']}|hot={spec['hot_blks']}|seed={trial_seed}"
        )
        if spec.get("k_max") is not None:
            trial_id += f"|kmax={spec['k_max']}"
        if spec.get("router_type") is not None:
            trial_id += f"|rt={spec['router_type']}"
        if spec.get("router_ckpt"):
            trial_id += f"|rckpt={Path(str(spec['router_ckpt'])).stem}"
        if trial_id in completed_ids:
            continue

        if is_smoke:
            cached_model, tokenizer = _build_smoke_model(device)
            cached_attn_impl = "sdpa" if spec["mode"] == "dense_fa2" else "ssa_triton"
            cached_mode = spec["mode"]
            backbone0, text_cfg0 = _resolve_text_backbone_and_config(cached_model)
            orig_rotary_emb = getattr(backbone0, "rotary_emb", None)
            orig_cfg_max_pos = getattr(text_cfg0, "max_position_embeddings", None)
        elif cached_model is None or cached_mode != spec["mode"]:
            del cached_model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            cached_model, cached_attn_impl = _load_fresh_hf_model(model_id, spec["mode"], device, dtype)
            cached_mode = spec["mode"]
            backbone0, text_cfg0 = _resolve_text_backbone_and_config(cached_model)
            orig_rotary_emb = getattr(backbone0, "rotary_emb", None)
            orig_cfg_max_pos = getattr(text_cfg0, "max_position_embeddings", None)

        assert cached_model is not None and tokenizer is not None
        backbone, text_cfg = _resolve_text_backbone_and_config(cached_model)
        if orig_rotary_emb is not None and hasattr(backbone, "rotary_emb"):
            backbone.rotary_emb = orig_rotary_emb
        if orig_cfg_max_pos is not None and text_cfg is not None:
            text_cfg.max_position_embeddings = orig_cfg_max_pos
        orig_max_pos = get_effective_orig_max_position_embeddings(text_cfg)
        need_yarn = int(spec["ctx_len"]) > orig_max_pos
        yarn_applied = apply_yarn_to_hf_model(cached_model, max_context_length=int(spec["ctx_len"]) + 64) if need_yarn else False

        params_bytes = sum(p.numel() * p.element_size() for p in cached_model.parameters())
        kv_backend_actual, storage_tier, hot_blks = select_storage_policy(
            model_params_bytes=params_bytes,
            num_layers=base_cfg.num_hidden_layers,
            h_kv=base_cfg.num_key_value_heads,
            head_dim=base_cfg.head_dim,
            block_size=base_cfg.block_size,
            ctx_len=int(spec["ctx_len"]),
            mode=spec["mode"],
            kv_backend_arg=spec["kv_backend"],
            gpu_vram_bytes=gpu_vram_bytes,
            explicit_hot_blocks=spec["hot_blks"],
        )

        ssa_cfg_run: SSAConfig | None = None
        if spec["mode"] != "dense_fa2":
            lam = 0.5 if spec["mitigation"] == "hybrid_center" and base_cfg.envelope_lambda == 1.0 else base_cfg.envelope_lambda
            kv_dt = (
                "bf16"
                if (spec["mode"] == "ssa_bf16" or device.type != "cuda")
                else ("int8" if spec["mode"] == "ssa_int8" else "fp8")
            )
            ssa_cfg_run = replace(
                base_cfg,
                kv_dtype=kv_dt,  # type: ignore[arg-type]
                superblock_size=int(spec["sb_size"]),
                top_k_superblocks=int(spec["k0"]),
                k_max=int(spec["k_max"]) if spec.get("k_max") is not None else base_cfg.k_max,
                router_type=spec["router_type"] if spec.get("router_type") is not None else base_cfg.router_type,  # type: ignore[arg-type]
                rope_mitigation=spec["mitigation"],  # type: ignore[arg-type]
                envelope_lambda=lam,
                max_context_length=max(base_cfg.max_context_length, int(spec["ctx_len"]) + 64),
            )
            patch_hf_model_with_ssa(cached_model, ssa_cfg_run, apply_yarn=False)
            if spec.get("router_ckpt"):
                from training.train_ssa import load_router_checkpoint

                load_router_checkpoint(cached_model, str(spec["router_ckpt"]))

        prompt_ids, target, needle_pos, chat_applied, task_meta = _build_task_prompt_with_meta(
            spec["task"],
            tokenizer,
            int(spec["ctx_len"]),
            trial_seed,
            repo_root,
            sample_idx=int(spec.get("sample_idx", 0)),
            base_seed=int(args.seed),
            allow_offline_fallback=is_smoke,
        )

        record: dict[str, Any] = {
            "trial_id": trial_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "tier": "smoke" if is_smoke else args.tier,
            "model_id": model_id,
            "mode": spec["mode"],
            "attn_impl_actual": cached_attn_impl,
            "kv_backend_actual": kv_backend_actual,
            "storage_tier": storage_tier,
            "gpu_hot_blocks_per_head": hot_blks,
            "router_type": ssa_cfg_run.router_type if ssa_cfg_run else "dense",
            "router_ckpt": str(spec["router_ckpt"]) if spec.get("router_ckpt") else None,
            "rope_mitigation": spec["mitigation"],
            "superblock_size": int(spec["sb_size"]),
            "top_k_superblocks": int(spec["k0"]),
            "k_max": ssa_cfg_run.k_max if ssa_cfg_run else 0,
            "envelope_lambda": ssa_cfg_run.envelope_lambda if ssa_cfg_run else 0.0,
            "yarn_applied": bool(yarn_applied),
            "chat_template_applied": bool(chat_applied),
            "orig_max_pos": int(orig_max_pos),
            "task": spec["task"],
            "task_meta": task_meta,
            "context_length": int(spec["ctx_len"]),
            "actual_tokens": int(prompt_ids.shape[1]),
            "target": str(target)[:120],
            "seed": int(trial_seed),
        }

        trial_max_new = max(max_new_tokens, 128) if (spec["task"] == "repo_qa" and not is_smoke) else max_new_tokens
        try:
            decoded, stats = _run_single_trial_inference(
                cached_model,
                tokenizer,
                prompt_ids,
                mode=spec["mode"],
                ssa_cfg=ssa_cfg_run,
                kv_backend_actual=kv_backend_actual,
                gpu_hot_blocks=hot_blks,
                chunk_size=chunk_size,
                max_new_tokens=trial_max_new,
            )
            acc = _score_task_output(spec["task"], decoded, target)
            record.update(stats)
            record["accuracy"] = float(acc)
            record["decoded"] = decoded[:120]
            record["status"] = "ok"

            if spec["recall"] and ssa_cfg_run is not None:
                recall_res = evaluate_router_recall_for_prompt(
                    cached_model,
                    prompt_ids,
                    ssa_cfg_run,
                    chunk_size=chunk_size,
                    needle_token_positions=needle_pos,
                    storage_tier=storage_tier,
                    kv_backend_override=kv_backend_actual,
                    gpu_hot_blocks_per_head=hot_blks,
                )
                record["router_recall"] = recall_res
        except torch.cuda.OutOfMemoryError as exc:
            err_msg = str(exc)[:240]
            traceback.clear_frames(exc.__traceback__)
            del exc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            getattr(torch._C, "_host_emptyCache", lambda: None)()
            record["status"] = "oom"
            record["error"] = err_msg

        append_trial_checkpoint(jsonl_path, record, gcs_uri=args.gcs_bucket)
        rows.append(record)
        completed_ids.add(trial_id)

        done_n = len(rows)
        tot_n = len(specs)
        acc_s = f"{record['accuracy'] * 100:.0f}%" if record.get("status") == "ok" else str(record.get("status", "")).upper()
        pre_s = f"{record.get('prefill_s', 0.0):.2f}s" if record.get("status") == "ok" else "-"
        dec_s = f"{record.get('decode_ms_per_tok', 0.0):.1f}ms" if record.get("status") == "ok" else "-"
        pk_s = f"{record.get('total_peak_alloc_gib', 0.0):.2f}GiB" if record.get("status") == "ok" else "-"
        dec_txt = repr(str(record.get("decoded", ""))[:32]) if record.get("status") == "ok" else repr(str(record.get("error", ""))[:32])
        print(
            f"[{done_n}/{tot_n}] ctx={spec['ctx_len']:,} mode={spec['mode']} task={spec['task']} "
            f"status={record.get('status')} acc={acc_s} prefill={pre_s} dec={dec_s} peak={pk_s} decoded={dec_txt}",
            flush=True,
        )
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_h100_markdown_report(rows) + "\n", encoding="utf-8")

        if is_smoke:
            del cached_model
            cached_model = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if _STOP_SIGNAL is not None:
            print(f"[INFO] Flushed {trial_id}; exiting on signal {_STOP_SIGNAL}.", flush=True)
            break

    md = render_h100_markdown_report(rows)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md + "\n", encoding="utf-8")
    print(md)

    if _STOP_SIGNAL == signal.SIGTERM:
        sys.exit(143)
    if _STOP_SIGNAL == signal.SIGINT:
        sys.exit(130)


if __name__ == "__main__":
    main()
