"""Hard capability evaluation suite (VT, CWE, Codebase QA, GSM8K, ARC, Real-Code PPL)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.config import SSAConfig
from models.hf_patch import create_ssa_cache_for_model, patch_hf_model_with_ssa

_FILLER_TEXT = (
    "The mountain trail winds past pine forests and clear alpine lakes. "
    "Engineers calibrate sensors, verify checksums, and log telemetry every hour. "
    "Data pipelines stream records through balanced partitions without dropping packets. "
)


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def build_variable_tracking_prompt(
    tokenizer: Any,
    target_len: int,
    num_hops: int = 4,
    num_distractors: int = 3,
    seed: int = 0,
) -> tuple[torch.Tensor, str]:
    """Build a multi-hop variable tracking prompt scattered across `target_len` tokens."""
    if num_hops < 2:
        raise ValueError("num_hops must be >= 2")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Create target chain + distractor chains
    chains: list[list[tuple[str, str]]] = []
    target_val = str(int(torch.randint(10000, 99999, (1,), generator=gen).item()))
    target_vars = [f"VAR_T{i}" for i in range(num_hops)]
    t_chain = [(target_vars[0], target_val)]
    for i in range(1, num_hops):
        t_chain.append((target_vars[i], target_vars[i - 1]))
    chains.append(t_chain)

    for d in range(num_distractors):
        d_val = str(int(torch.randint(10000, 99999, (1,), generator=gen).item()))
        d_vars = [f"VAR_D{d}_{i}" for i in range(num_hops)]
        d_chain = [(d_vars[0], d_val)]
        for i in range(1, num_hops):
            d_chain.append((d_vars[i], d_vars[i - 1]))
        chains.append(d_chain)

    query_text = (
        f"\nFollow the variable assignments above carefully. "
        f"What is the exact numeric value of {target_vars[-1]}? Answer with only the number:"
    )
    query_ids = _encode(tokenizer, query_text)
    filler_ids = _encode(tokenizer, _FILLER_TEXT)

    # Interleave statements across randomized sorted depth fractions in [0.06, 0.94]
    raw_depths = sorted(0.06 + 0.88 * float(x) for x in torch.rand(num_hops, generator=gen).tolist())
    hop_depths: list[float] = []
    for d in raw_depths:
        if hop_depths and d < hop_depths[-1] + 0.05:
            d = min(0.94, hop_depths[-1] + 0.05)
        hop_depths.append(d)
    hop_chunks: list[list[int]] = []
    for h_idx in range(num_hops):
        stmt = " ".join(f"{chains[c][h_idx][0]} = {chains[c][h_idx][1]};" for c in range(len(chains)))
        hop_chunks.append(_encode(tokenizer, f" {stmt} "))

    total_stmt_len = sum(len(c) for c in hop_chunks)
    haystack_budget = max(64, target_len - len(query_ids))
    filler_budget = max(0, haystack_budget - total_stmt_len)
    repeats = (filler_budget // max(1, len(filler_ids))) + 1
    haystack = (filler_ids * repeats)[:filler_budget]

    tokens: list[int] = []
    prev_pos = 0
    for depth, chunk in zip(hop_depths, hop_chunks):
        pos = min(filler_budget, max(prev_pos, int(depth * filler_budget)))
        tokens.extend(haystack[prev_pos:pos])
        tokens.extend(chunk)
        prev_pos = pos
    tokens.extend(haystack[prev_pos:])
    tokens.extend(query_ids)

    return torch.tensor([tokens], dtype=torch.long), target_val


def score_numeric_answer(decoded: str, target: str) -> float:
    """Return 1.0 if `target` appears in extracted integers or decoded string."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", decoded.replace(",", ""))
    if target in nums:
        return 1.0
    return 1.0 if target in decoded else 0.0


def build_common_words_prompt(
    tokenizer: Any,
    target_len: int,
    num_common: int = 3,
    common_freq: int = 25,
    vocab_pool: int = 160,
    max_distractor_freq: int = 2,
    seed: int = 0,
) -> tuple[torch.Tensor, list[str]]:
    """Build a global frequency aggregation prompt (RULER CWE style)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    query_text = (
        f"\nWhich {num_common} codewords appeared the most frequently in the list above? "
        f"List the {num_common} most frequent codewords separated by commas:"
    )
    query_ids = _encode(tokenizer, query_text)
    header_ids = _encode(tokenizer, "Codeword stream: ")

    # Estimate word count to fill target_len and scale distractor vocab so each distractor appears <= max_distractor_freq times
    sample_len = max(1, len(_encode(tokenizer, "code_99999 ")))
    budget = max(32, target_len - len(query_ids) - len(header_ids))
    est_words = max(num_common * common_freq + 20, budget // sample_len)
    distractor_slots = max(10, est_words - num_common * common_freq)
    num_distractors = max(vocab_pool, math.ceil(distractor_slots / max(1, max_distractor_freq)))
    total_vocab = num_common + num_distractors

    codewords = [f"code_{i:05d}" for i in range(total_vocab)]
    perm = torch.randperm(total_vocab, generator=gen).tolist()
    targets = [codewords[perm[i]] for i in range(num_common)]
    distractors = [codewords[perm[i]] for i in range(num_common, total_vocab)]

    word_list: list[str] = []
    for t in targets:
        word_list.extend([t] * common_freq)

    d_idx = 0
    while len(word_list) < est_words:
        word_list.append(distractors[d_idx % len(distractors)])
        d_idx += 1

    shuf = torch.randperm(len(word_list), generator=gen).tolist()
    shuffled = [word_list[i] for i in shuf]

    body_ids = _encode(tokenizer, " ".join(shuffled))
    if len(body_ids) > budget:
        body_ids = body_ids[:budget]
    tokens = header_ids + body_ids + query_ids
    return torch.tensor([tokens], dtype=torch.long), targets


def score_common_words(decoded: str, targets: Sequence[str]) -> float:
    """Return fraction of target codewords recalled in `decoded`."""
    if not targets:
        return 0.0
    hits = sum(1 for t in targets if t in decoded)
    return hits / len(targets)


def build_codebase_qa_prompt(
    tokenizer: Any,
    repo_root: Path,
    target_len: int,
    seed: int = 0,
) -> tuple[torch.Tensor, list[tuple[str, str]]]:
    """Build a real-codebase multi-fact QA prompt from `subq-ssa` source files."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    target_files = [
        ("kernels/fp8_quant.py", "_FP8_E4M3_MAX", "448"),
        ("models/config.py", "superblock_size", "4096"),
        ("training/dataset.py", "QUERY_MARKER_ID", "3"),
        ("models/kv_cache.py", "utility_decay", "0.95"),
    ]
    padding_files = [
        "models/router.py",
        "models/ssa_attention.py",
        "models/hf_patch.py",
        "evals/bench_kernels.py",
        "README.md",
    ]
    perm = torch.randperm(len(padding_files), generator=gen).tolist()
    padding_files = [padding_files[i] for i in perm]

    pad_texts = []
    for rel in padding_files:
        p = repo_root / rel
        if p.exists():
            pad_texts.append(f"\n# === FILE: {rel} ===\n" + p.read_text(encoding="utf-8")[:6000])
    if not pad_texts:
        pad_texts = [_FILLER_TEXT]
    pad_ids = _encode(tokenizer, "\n".join(pad_texts))

    target_chunks: list[list[int]] = []
    qa_targets: list[tuple[str, str]] = []
    for rel, sym, ans in target_files:
        p = repo_root / rel
        txt = p.read_text(encoding="utf-8")[:3500] if p.exists() else f"{sym} = {ans}\n"
        target_chunks.append(_encode(tokenizer, f"\n# === TARGET FILE: {rel} ===\n{txt}\n"))
        qa_targets.append((sym, ans))

    query_text = (
        "\nBased on the Python codebase above, answer these 4 questions concisely on one line each:\n"
        "1. What numeric value is assigned to _FP8_E4M3_MAX in kernels/fp8_quant.py?\n"
        "2. What default integer is superblock_size in SSAConfig (models/config.py)?\n"
        "3. What integer value is QUERY_MARKER_ID in training/dataset.py?\n"
        "4. What default float is utility_decay in SSAKVCache.__init__ (models/kv_cache.py)?\n"
        "Answers:\n1."
    )
    query_ids = _encode(tokenizer, query_text)

    total_tgt = sum(len(c) for c in target_chunks)
    haystack_budget = max(64, target_len - len(query_ids))
    pad_budget = max(0, haystack_budget - total_tgt)
    repeats = (pad_budget // max(1, len(pad_ids))) + 1
    haystack = (pad_ids * repeats)[:pad_budget]

    raw_depths = sorted(0.06 + 0.88 * float(x) for x in torch.rand(len(target_chunks), generator=gen).tolist())
    depths: list[float] = []
    for d in raw_depths:
        if depths and d < depths[-1] + 0.05:
            d = min(0.94, depths[-1] + 0.05)
        depths.append(d)
    tokens: list[int] = []
    prev = 0
    for d, chunk in zip(depths, target_chunks):
        pos = min(pad_budget, max(prev, int(d * pad_budget)))
        tokens.extend(haystack[prev:pos])
        tokens.extend(chunk)
        prev = pos
    tokens.extend(haystack[prev:])
    tokens.extend(query_ids)
    return torch.tensor([tokens], dtype=torch.long), qa_targets


def score_codebase_qa(decoded: str, qa_targets: Sequence[tuple[str, str]]) -> float:
    """Return fraction of exact target values found in `decoded`."""
    if not qa_targets:
        return 0.0
    hits = sum(1 for _, ans in qa_targets if ans in decoded)
    return hits / len(qa_targets)


def load_local_arc_samples(parquet_path: Path, num_samples: int = 25) -> list[dict[str, Any]]:
    """Load ARC-Easy multiple-choice questions from a local parquet snapshot."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path).slice(0, num_samples)
    rows = table.to_pylist()
    samples: list[dict[str, Any]] = []
    for r in rows:
        choices = r["choices"]
        labels = choices["label"]
        texts = choices["text"]
        opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
        prompt = (
            f"Question: {r['question']}\n{opts}\n"
            "Answer with only the single choice letter:"
        )
        samples.append({"prompt": prompt, "answer": str(r["answerKey"]).strip().upper()})
    return samples


def load_local_gsm8k_samples(
    train_parquet: Path,
    test_parquet: Path,
    num_samples: int = 10,
) -> tuple[str, list[dict[str, Any]]]:
    """Load 2-shot GSM8K prefix + test problems from local parquet files."""
    import pyarrow.parquet as pq

    tr_rows = pq.read_table(train_parquet).slice(0, 2).to_pylist()
    prefix_parts = []
    for r in tr_rows:
        prefix_parts.append(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n")
    few_shot_prefix = "".join(prefix_parts)

    te_rows = pq.read_table(test_parquet).slice(0, num_samples).to_pylist()
    samples: list[dict[str, Any]] = []
    for r in te_rows:
        ans_raw = str(r["answer"])
        m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", ans_raw)
        gold = m.group(1).replace(",", "") if m else ""
        samples.append({"question": str(r["question"]), "gold": gold})
    return few_shot_prefix, samples


def _extract_gsm8k_number(text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""


@torch.no_grad()
def _generate_with_mode(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    *,
    mode: str,
    ssa_config: SSAConfig | None,
    max_new_tokens: int,
    chunk_size: int,
    max_cache_len: int,
    stop_token_ids: set[int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    from transformers.cache_utils import DynamicCache

    device = next(model.parameters()).device
    ids = prompt_ids.to(device=device, dtype=torch.long)

    if mode == "ssa":
        assert ssa_config is not None
        cache = create_ssa_cache_for_model(model, ssa_config, batch_size=1, max_seq_len=max_cache_len)
        text_cfg = getattr(model.config, "text_config", model.config)
        layer_types = getattr(text_cfg, "layer_types", None)
        if layer_types is not None and "linear_attention" in layer_types:
            attn_mask: Any = {"indexed_attention": None, "linear_attention": None}
        else:
            attn_mask = None
    else:
        text_cfg = getattr(model.config, "text_config", model.config)
        cache = DynamicCache(config=text_cfg)
        attn_mask = None

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start_vram = int(torch.cuda.memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
    else:
        start_vram = 0

    t_pre0 = time.perf_counter()
    last_logits: torch.Tensor | None = None
    for start in range(0, ids.shape[1], chunk_size):
        chunk = ids[:, start : start + chunk_size]
        kwargs: dict[str, Any] = {"input_ids": chunk, "cache": cache, "use_cache": True}
        if attn_mask is not None:
            kwargs["attention_mask"] = attn_mask
        out = model(**kwargs)
        last_logits = out.logits[:, -1, :]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t_pre0
    assert last_logits is not None

    gen: list[torch.Tensor] = []
    next_tok = last_logits.argmax(dim=-1, keepdim=True)
    gen.append(next_tok)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_dec0 = time.perf_counter()
    steps_done = 0
    for _ in range(max_new_tokens - 1):
        if stop_token_ids and int(next_tok.item()) in stop_token_ids:
            break
        kwargs = {"input_ids": next_tok, "cache": cache, "use_cache": True}
        if attn_mask is not None:
            kwargs["attention_mask"] = attn_mask
        out = model(**kwargs)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(next_tok)
        steps_done += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dec_s = time.perf_counter() - t_dec0

    peak_mib = (
        max(0, int(torch.cuda.max_memory_allocated(device)) - start_vram) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )
    del cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return torch.cat(gen, dim=1), {
        "prefill_s": prefill_s,
        "decode_ms_per_tok": (dec_s / max(1, steps_done)) * 1e3 if steps_done > 0 else 0.0,
        "peak_vram_mib": peak_mib,
    }


@torch.no_grad()
def _eval_chunked_ppl(
    model: nn.Module,
    token_ids: torch.Tensor,
    *,
    mode: str,
    ssa_config: SSAConfig | None,
    chunk_size: int = 2048,
) -> dict[str, float]:
    from transformers.cache_utils import DynamicCache

    device = next(model.parameters()).device
    ids = token_ids.to(device=device, dtype=torch.long)
    text_cfg = getattr(model.config, "text_config", model.config)

    if mode == "ssa":
        assert ssa_config is not None
        cache = create_ssa_cache_for_model(model, ssa_config, batch_size=1, max_seq_len=ids.shape[1] + 64)
        layer_types = getattr(text_cfg, "layer_types", None)
        attn_mask: Any = (
            {"indexed_attention": None, "linear_attention": None}
            if (layer_types is not None and "linear_attention" in layer_types)
            else None
        )
    else:
        cache = DynamicCache(config=text_cfg)
        attn_mask = None

    total_nll = 0.0
    total_toks = 0
    prev_last: torch.Tensor | None = None
    for start in range(0, ids.shape[1], chunk_size):
        chunk = ids[:, start : start + chunk_size]
        kwargs: dict[str, Any] = {"input_ids": chunk, "cache": cache, "use_cache": True}
        if attn_mask is not None:
            kwargs["attention_mask"] = attn_mask
        logits = model(**kwargs).logits.float()

        if prev_last is not None:
            total_nll += float(F.cross_entropy(prev_last, chunk[:, 0], reduction="sum").item())
            total_toks += 1
        if chunk.shape[1] > 1:
            in_l = logits[:, :-1, :].contiguous()
            in_t = chunk[:, 1:].contiguous()
            total_nll += float(
                F.cross_entropy(in_l.view(-1, in_l.size(-1)), in_t.view(-1), reduction="sum").item()
            )
            total_toks += int(in_t.numel())
        prev_last = logits[:, -1, :].detach()

    del cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mean_nll = total_nll / max(1, total_toks)
    return {"nll": mean_nll, "ppl": math.exp(min(mean_nll, 80.0)), "num_tokens": float(total_toks)}


def run_suite_for_model(
    model: nn.Module,
    tokenizer: Any,
    *,
    mode: str,
    ssa_config: SSAConfig | None,
    repo_root: Path,
    gsm8k_dir: Path | None = None,
    arc_path: Path | None = None,
    tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Run selected capability benchmarks under `mode` ('native' or 'ssa')."""
    active_tasks = {"ppl", "arc", "gsm8k", "vt", "cwe", "cqa"} if tasks is None else tasks
    eos_ids = {int(tokenizer.eos_token_id)} if getattr(tokenizer, "eos_token_id", None) is not None else set()
    res: dict[str, Any] = {"mode": mode}

    # 1. Real-Code Perplexity (16,384 tokens)
    if "ppl" in active_tasks:
        code_texts = []
        for rel in ("models/router.py", "models/kv_cache.py", "models/ssa_attention.py", "kernels/fp8_quant.py", "training/losses.py"):
            p = repo_root / rel
            if p.exists():
                code_texts.append(p.read_text(encoding="utf-8"))
        code_ids = _encode(tokenizer, "\n".join(code_texts))[:16384]
        ppl_res = _eval_chunked_ppl(
            model, torch.tensor([code_ids], dtype=torch.long), mode=mode, ssa_config=ssa_config, chunk_size=2048
        )
        res["code_ppl"] = ppl_res
        print(f"[{mode}] Real-Code PPL (16K): ppl={ppl_res['ppl']:.4f}, nll={ppl_res['nll']:.4f}", flush=True)

    # 2. ARC-Easy (25 questions)
    if "arc" in active_tasks and arc_path is not None and arc_path.exists():
        arc_samples = load_local_arc_samples(arc_path, num_samples=25)
        arc_hits = 0
        for s in arc_samples:
            p_ids = torch.tensor([_encode(tokenizer, s["prompt"])], dtype=torch.long)
            pred, _ = _generate_with_mode(
                model, p_ids, mode=mode, ssa_config=ssa_config, max_new_tokens=4, chunk_size=2048, max_cache_len=2048, stop_token_ids=eos_ids
            )
            txt = tokenizer.decode(pred[0], skip_special_tokens=True).strip().upper()
            m = re.search(r"[A-E1-4]", txt)
            if m and m.group(0) == s["answer"]:
                arc_hits += 1
        res["arc_easy_25"] = {"accuracy": arc_hits / len(arc_samples), "correct": arc_hits, "total": len(arc_samples)}
        print(f"[{mode}] ARC-Easy (25): {arc_hits}/{len(arc_samples)} = {arc_hits/len(arc_samples)*100:.1f}%", flush=True)

    # 3. GSM8K (10 problems, 2-shot)
    if "gsm8k" in active_tasks and gsm8k_dir is not None and (gsm8k_dir / "test-00000-of-00001.parquet").exists():
        prefix, gsm_samples = load_local_gsm8k_samples(
            gsm8k_dir / "train-00000-of-00001.parquet", gsm8k_dir / "test-00000-of-00001.parquet", num_samples=10
        )
        gsm_hits = 0
        misses: list[dict[str, Any]] = []
        for idx, s in enumerate(gsm_samples):
            p_ids = torch.tensor([_encode(tokenizer, prefix + f"Question: {s['question']}\nAnswer:")], dtype=torch.long)
            pred, _ = _generate_with_mode(
                model, p_ids, mode=mode, ssa_config=ssa_config, max_new_tokens=280, chunk_size=2048, max_cache_len=4096, stop_token_ids=eos_ids
            )
            txt = tokenizer.decode(pred[0], skip_special_tokens=True)
            txt_cut = txt.split("\nQuestion:")[0]
            ans = _extract_gsm8k_number(txt_cut)
            ok = False
            try:
                if ans and s["gold"] and abs(float(ans) - float(s["gold"])) < 1e-4:
                    ok = True
                    gsm_hits += 1
            except ValueError:
                pass
            if not ok:
                misses.append({"idx": idx, "gold": s["gold"], "pred": ans, "tail": txt_cut[-160:]})
        res["gsm8k_10"] = {"accuracy": gsm_hits / len(gsm_samples), "correct": gsm_hits, "total": len(gsm_samples), "misses": misses}
        print(f"[{mode}] GSM8K (10): {gsm_hits}/{len(gsm_samples)} = {gsm_hits/len(gsm_samples)*100:.1f}%", flush=True)

    # 4. RULER Variable Tracking (4-hop) @ 32K (2 trials) & 128K (1 trial)
    if "vt" in active_tasks:
        vt_rows = []
        for ctx_len, n_trials in ((32768, 2), (131072, 1)):
            scores, ttfts, decs, vrams = [], [], [], []
            last_dec = ""
            for t in range(n_trials):
                p_ids, target = build_variable_tracking_prompt(tokenizer, ctx_len, num_hops=4, num_distractors=3, seed=100 + t)
                pred, st = _generate_with_mode(
                    model, p_ids, mode=mode, ssa_config=ssa_config, max_new_tokens=16, chunk_size=4096, max_cache_len=ctx_len + 64, stop_token_ids=eos_ids
                )
                last_dec = tokenizer.decode(pred[0], skip_special_tokens=True)
                scores.append(score_numeric_answer(last_dec, target))
                ttfts.append(st["prefill_s"])
                decs.append(st["decode_ms_per_tok"])
                vrams.append(st["peak_vram_mib"])
            row = {
                "ctx_len": ctx_len,
                "accuracy": sum(scores) / len(scores),
                "prefill_s": sum(ttfts) / len(ttfts),
                "decode_ms_per_tok": sum(decs) / len(decs),
                "peak_vram_mib": max(vrams),
                "sample_output": last_dec[:160],
            }
            vt_rows.append(row)
            print(f"[{mode}] VT-4hop @ {ctx_len}: acc={row['accuracy']*100:.1f}% | TTFT={row['prefill_s']:.2f}s | dec={row['decode_ms_per_tok']:.1f}ms/tok", flush=True)
        res["variable_tracking"] = vt_rows

    # 5. RULER Common Words Aggregation @ 32K (2 trials) & 128K (1 trial)
    if "cwe" in active_tasks:
        cwe_rows = []
        for ctx_len, n_trials in ((32768, 2), (131072, 1)):
            scores, ttfts, decs, vrams = [], [], [], []
            last_dec = ""
            for t in range(n_trials):
                p_ids, targets = build_common_words_prompt(tokenizer, ctx_len, num_common=3, common_freq=25, seed=200 + t)
                pred, st = _generate_with_mode(
                    model, p_ids, mode=mode, ssa_config=ssa_config, max_new_tokens=48, chunk_size=4096, max_cache_len=ctx_len + 64, stop_token_ids=eos_ids
                )
                last_dec = tokenizer.decode(pred[0], skip_special_tokens=True)
                scores.append(score_common_words(last_dec, targets))
                ttfts.append(st["prefill_s"])
                decs.append(st["decode_ms_per_tok"])
                vrams.append(st["peak_vram_mib"])
            row = {
                "ctx_len": ctx_len,
                "recall": sum(scores) / len(scores),
                "prefill_s": sum(ttfts) / len(ttfts),
                "decode_ms_per_tok": sum(decs) / len(decs),
                "peak_vram_mib": max(vrams),
                "sample_output": last_dec[:160],
            }
            cwe_rows.append(row)
            print(f"[{mode}] Common-Words @ {ctx_len}: recall={row['recall']*100:.1f}% | TTFT={row['prefill_s']:.2f}s | dec={row['decode_ms_per_tok']:.1f}ms/tok", flush=True)
        res["common_words"] = cwe_rows

    # 6. Real-Codebase Multi-Fact QA @ 32K & 128K
    if "cqa" in active_tasks:
        cqa_rows = []
        for ctx_len in (32768, 131072):
            p_ids, qa_targets = build_codebase_qa_prompt(tokenizer, repo_root, ctx_len, seed=300)
            pred, st = _generate_with_mode(
                model, p_ids, mode=mode, ssa_config=ssa_config, max_new_tokens=48, chunk_size=4096, max_cache_len=ctx_len + 128, stop_token_ids=eos_ids
            )
            dec = tokenizer.decode(pred[0], skip_special_tokens=True)
            sc = score_codebase_qa(dec, qa_targets)
            row = {
                "ctx_len": ctx_len,
                "accuracy": sc,
                "prefill_s": st["prefill_s"],
                "decode_ms_per_tok": st["decode_ms_per_tok"],
                "peak_vram_mib": st["peak_vram_mib"],
                "sample_output": dec[:160],
            }
            cqa_rows.append(row)
            print(f"[{mode}] Codebase-QA @ {ctx_len}: acc={sc*100:.1f}% | TTFT={row['prefill_s']:.2f}s | dec={row['decode_ms_per_tok']:.1f}ms/tok", flush=True)
        res["codebase_qa"] = cqa_rows
    return res


def format_comparison_markdown(native_res: dict[str, Any], ssa_res: dict[str, Any]) -> str:
    lines = [
        "| Benchmark | Native Qwen4-35B-FP8 | Qwen4-35B-FP8 + Open-SSA | Speedup / Delta |",
        "| :--- | :--- | :--- | :--- |",
    ]
    if "code_ppl" in native_res and "code_ppl" in ssa_res:
        lines.append(
            f"| Real-Code PPL (16K) | {native_res['code_ppl']['ppl']:.4f} | {ssa_res['code_ppl']['ppl']:.4f} | ratio={ssa_res['code_ppl']['ppl']/native_res['code_ppl']['ppl']:.4f} |"
        )
    if "arc_easy_25" in native_res and "arc_easy_25" in ssa_res:
        na, sa = native_res["arc_easy_25"]["accuracy"] * 100, ssa_res["arc_easy_25"]["accuracy"] * 100
        lines.append(f"| ARC-Easy (25) | {na:.1f}% | {sa:.1f}% | {sa - na:+.1f}% |")
    if "gsm8k_10" in native_res and "gsm8k_10" in ssa_res:
        ng, sg = native_res["gsm8k_10"]["accuracy"] * 100, ssa_res["gsm8k_10"]["accuracy"] * 100
        lines.append(f"| GSM8K (10, 2-shot) | {ng:.1f}% | {sg:.1f}% | {sg - ng:+.1f}% |")
    for n_r, s_r in zip(native_res.get("variable_tracking", []), ssa_res.get("variable_tracking", [])):
        lines.append(
            f"| VT 4-hop @ {n_r['ctx_len']} | {n_r['accuracy']*100:.1f}% ({n_r['prefill_s']:.1f}s) | {s_r['accuracy']*100:.1f}% ({s_r['prefill_s']:.1f}s) | {n_r['prefill_s']/max(0.01, s_r['prefill_s']):.2f}x TTFT |"
        )
    for n_r, s_r in zip(native_res.get("common_words", []), ssa_res.get("common_words", [])):
        lines.append(
            f"| Common-Words @ {n_r['ctx_len']} | {n_r['recall']*100:.1f}% ({n_r['prefill_s']:.1f}s) | {s_r['recall']*100:.1f}% ({s_r['prefill_s']:.1f}s) | {n_r['prefill_s']/max(0.01, s_r['prefill_s']):.2f}x TTFT |"
        )
    for n_r, s_r in zip(native_res.get("codebase_qa", []), ssa_res.get("codebase_qa", [])):
        lines.append(
            f"| Codebase-QA @ {n_r['ctx_len']} | {n_r['accuracy']*100:.1f}% ({n_r['prefill_s']:.1f}s) | {s_r['accuracy']*100:.1f}% ({s_r['prefill_s']:.1f}s) | {n_r['prefill_s']/max(0.01, s_r['prefill_s']):.2f}x TTFT |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hard capability comparison: Native vs Open-SSA.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--tokenizer-path", type=str, required=True)
    parser.add_argument("--gsm8k-dir", type=str, default=None)
    parser.add_argument("--arc-path", type=str, default=None)
    parser.add_argument("--tasks", type=str, default="all", help="Comma-separated tasks or 'all'.")
    parser.add_argument("--bf16-recent-blocks", type=int, default=32)
    parser.add_argument("--output-json", type=str, default="runs/qwen4_hard_eval.json")
    parser.add_argument("--output-md", type=str, default="runs/qwen4_hard_eval.md")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

    tasks: set[str] | None = (
        None
        if args.tasks.strip().lower() == "all"
        else {t.strip().lower() for t in args.tasks.split(",") if t.strip()}
    )

    repo_root = Path(__file__).resolve().parents[1]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model, dtype="auto", device_map="cuda", local_files_only=True
    )
    model.eval()

    gsm_dir = Path(args.gsm8k_dir) if args.gsm8k_dir else None
    arc_p = Path(args.arc_path) if args.arc_path else None

    native_res = run_suite_for_model(
        model, tokenizer, mode="native", ssa_config=None, repo_root=repo_root, gsm8k_dir=gsm_dir, arc_path=arc_p, tasks=tasks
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
        k_max=64,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
        kv_dtype="fp8",
        kv_backend="unified_zero_copy",
        gpu_hot_blocks_per_head=512,
        bf16_recent_blocks=args.bf16_recent_blocks,
        max_context_length=262_144,
    )
    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=False)
    assert getattr(model, "_ssa_num_layers", 0) == 10

    ssa_res = run_suite_for_model(
        model, tokenizer, mode="ssa", ssa_config=ssa_cfg, repo_root=repo_root, gsm8k_dir=gsm_dir, arc_path=arc_p, tasks=tasks
    )

    md = format_comparison_markdown(native_res, ssa_res)
    print("\n" + md, flush=True)

    out_j = Path(args.output_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps({"native": native_res, "ssa": ssa_res}, indent=2), encoding="utf-8")
    out_m = Path(args.output_md)
    out_m.parent.mkdir(parents=True, exist_ok=True)
    out_m.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
