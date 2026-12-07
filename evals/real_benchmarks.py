"""Real-text long-context benchmarks (official RULER SQuAD QA-1 & LongBench v2)."""

from __future__ import annotations

import re
import string
from typing import Any

import torch

from evals.hard_benchmarks import _encode

_SQUAD_CACHE: list[dict[str, Any]] | None = None
_LONGBENCH_V2_CACHE: list[dict[str, Any]] | None = None
_LB2_FIT_CACHE: dict[tuple[int, int, int], list[dict[str, Any]]] = {}

_OFFLINE_SQUAD_FALLBACK: list[dict[str, Any]] = [
    {
        "id": "offline_sq_0",
        "context": (
            "Super Bowl 50 was an American football game to determine the champion of the National "
            "Football League for the 2015 season. The American Football Conference champion Denver "
            "Broncos defeated the National Football Conference champion Carolina Panthers 24-10 to "
            "earn their third Super Bowl title. The game was played on February 7, 2016, at "
            "Levi's Stadium in the San Francisco Bay Area at Santa Clara, California."
        ),
        "question": "Which NFL team represented the AFC at Super Bowl 50?",
        "answers": ["Denver Broncos"],
    },
    {
        "id": "offline_sq_1",
        "context": (
            "Nikola Tesla was a Serbian-American inventor, electrical engineer, mechanical engineer, "
            "and futurist best known for his contributions to the design of the modern alternating "
            "current electricity supply system. Tesla was born in Smiljan in the Austrian Empire "
            "in 1856 and later emigrated to the United States in 1884 to work for Thomas Edison."
        ),
        "question": "In what year did Nikola Tesla emigrate to the United States?",
        "answers": ["1884"],
    },
    {
        "id": "offline_sq_2",
        "context": (
            "The Amazon rainforest, also known in English as Amazonia, is a moist broadleaf tropical "
            "rainforest in the Amazon biome that covers most of the Amazon basin of South America. "
            "This basin encompasses 7,000,000 square kilometers, of which 5,500,000 square "
            "kilometers are covered by the rainforest. Sixty percent of the forest is in Brazil."
        ),
        "question": "What percentage of the Amazon rainforest is located in Brazil?",
        "answers": ["Sixty percent", "60%", "60"],
    },
    {
        "id": "offline_sq_3",
        "context": (
            "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
            "It is named after the engineer Gustave Eiffel, whose company designed and built the "
            "tower from 1887 to 1889 as the entrance arch for the 1889 World's Fair. The tower "
            "stands 330 meters tall and was the tallest man-made structure in the world until 1930."
        ),
        "question": "Who designed and built the Eiffel Tower?",
        "answers": ["Gustave Eiffel"],
    },
]

_OFFLINE_LB2_FALLBACK: list[dict[str, Any]] = [
    {
        "_id": "offline_lb_0",
        "context": (
            "In 1974, researchers at Bell Labs finalized early Unix Version 5 in C rather than "
            "assembly language, making the operating system portable across minicomputers."
        ),
        "question": "Which programming language made Unix Version 5 portable across minicomputers?",
        "choice_A": "Fortran",
        "choice_B": "C",
        "choice_C": "Pascal",
        "choice_D": "COBOL",
        "answer": "B",
    },
    {
        "_id": "offline_lb_1",
        "context": (
            "The James Webb Space Telescope operates at the Sun-Earth L2 Lagrange point roughly "
            "1.5 million kilometers from Earth, using a 6.5-meter gold-coated beryllium primary mirror."
        ),
        "question": "Where does the James Webb Space Telescope orbit?",
        "choice_A": "Low Earth Orbit",
        "choice_B": "Lunar Orbit",
        "choice_C": "Sun-Earth L2 Lagrange point",
        "choice_D": "Sun-Earth L1 Lagrange point",
        "answer": "C",
    },
]


def _normalize_text(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _load_squad_items(*, allow_offline_fallback: bool = False) -> tuple[list[dict[str, Any]], bool]:
    global _SQUAD_CACHE
    if _SQUAD_CACHE is not None:
        return _SQUAD_CACHE, False
    try:
        from datasets import load_dataset

        ds = load_dataset("rajpurkar/squad", split="validation")
        items: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            ans_list = row.get("answers", {}).get("text", [])
            if ans_list and row.get("context") and row.get("question"):
                items.append(
                    {
                        "id": str(row.get("id", f"squad_{idx}")),
                        "context": str(row["context"]),
                        "question": str(row["question"]),
                        "answers": [str(a) for a in ans_list],
                    }
                )
        if items:
            _SQUAD_CACHE = items
            return items, False
    except Exception as exc:
        if not allow_offline_fallback:
            raise RuntimeError(
                "Failed to load 'rajpurkar/squad' from HuggingFace datasets. "
                "Install `datasets` and verify network/HF cache access."
            ) from exc
    if not allow_offline_fallback:
        raise RuntimeError("Loaded empty 'rajpurkar/squad' dataset.")
    return list(_OFFLINE_SQUAD_FALLBACK), True


def _load_longbench_v2_items(*, allow_offline_fallback: bool = False) -> tuple[list[dict[str, Any]], bool]:
    global _LONGBENCH_V2_CACHE
    if _LONGBENCH_V2_CACHE is not None:
        return _LONGBENCH_V2_CACHE, False
    try:
        from datasets import load_dataset

        ds = load_dataset("THUDM/LongBench-v2", split="train")
        items: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            if row.get("context") and row.get("question") and row.get("answer"):
                rec = dict(row)
                rec.setdefault("_id", f"lb2_{idx}")
                items.append(rec)
        if items:
            _LONGBENCH_V2_CACHE = items
            return items, False
    except Exception as exc:
        if not allow_offline_fallback:
            raise RuntimeError(
                "Failed to load 'THUDM/LongBench-v2' from HuggingFace datasets. "
                "Install `datasets` and verify network/HF cache access."
            ) from exc
    if not allow_offline_fallback:
        raise RuntimeError("Loaded empty 'THUDM/LongBench-v2' dataset.")
    return list(_OFFLINE_LB2_FALLBACK), True


def _select_squad_item(
    items: list[dict[str, Any]],
    *,
    seed: int,
    sample_idx: int,
) -> tuple[dict[str, Any], list[int]]:
    if sample_idx < 0 or sample_idx >= len(items):
        raise ValueError(
            f"sample_idx={sample_idx} out of range for SQuAD dataset of size {len(items)} "
            "(sampling without replacement)."
        )
    perm_gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(items), generator=perm_gen).tolist()
    return items[perm[sample_idx]], perm


def build_ruler_squad_qa_prompt(
    tokenizer: Any,
    target_len: int,
    *,
    seed: int = 0,
    sample_idx: int = 0,
    allow_offline_fallback: bool = False,
    allow_paragraph_repeats: bool = False,
) -> tuple[torch.Tensor, list[str], list[int], dict[str, Any]]:
    """Build an official RULER-style SQuAD QA-1 prompt with real Wikipedia distractors.

    Samples questions without replacement (`sample_idx` into deterministic `seed` permutation)
    and forbids repeating distractor paragraphs unless `allow_paragraph_repeats=True`.
    """
    items, used_fallback = _load_squad_items(allow_offline_fallback=allow_offline_fallback)
    gold_item, perm = _select_squad_item(items, seed=seed, sample_idx=sample_idx)
    gold_ctx = gold_item["context"]

    query_text = (
        f"\nAnswer the question based on the documents above. Keep the answer short and exact.\n"
        f"Question: {gold_item['question']}\nAnswer:"
    )
    query_ids = _encode(tokenizer, query_text)
    gold_ids = _encode(tokenizer, f"\nDocument:\n{gold_ctx}\n")

    haystack_budget = max(64, target_len - len(query_ids))
    pad_budget = max(0, haystack_budget - len(gold_ids))

    # Build real-text distractor haystack from distinct SQuAD paragraphs
    sample_gen = torch.Generator(device="cpu").manual_seed(seed + sample_idx)
    d_perm = torch.randperm(len(items), generator=sample_gen).tolist()
    distractor_ids: list[int] = []
    seen_contexts = {gold_ctx}
    cursor = 0
    paragraph_repeats = 0
    while len(distractor_ids) < pad_budget:
        if cursor < len(d_perm):
            cand = items[d_perm[cursor]]["context"]
            cursor += 1
            if cand in seen_contexts:
                continue
            seen_contexts.add(cand)
            distractor_ids.extend(_encode(tokenizer, f"\nDocument:\n{cand}\n"))
        else:
            if not allow_paragraph_repeats:
                raise ValueError(
                    f"SQuAD unique validation paragraphs exhausted before reaching target_len={target_len} "
                    f"(got {len(distractor_ids)} < {pad_budget} tokens). Use a shorter context or a longer-document task."
                )
            if not distractor_ids:
                distractor_ids.extend(_encode(tokenizer, "\nDocument:\n" + gold_ctx + "\n"))
            paragraph_repeats += 1
            need = pad_budget - len(distractor_ids)
            distractor_ids.extend(distractor_ids[: max(1, need)])
    distractor_ids = distractor_ids[:pad_budget]

    depth = 0.06 + 0.88 * float(torch.rand(1, generator=sample_gen).item())
    insert_pos = min(pad_budget, int(depth * pad_budget))
    tokens = distractor_ids[:insert_pos] + gold_ids + distractor_ids[insert_pos:]
    gold_positions = list(range(insert_pos, insert_pos + len(gold_ids)))
    tokens.extend(query_ids)

    meta = {
        "dataset_name": "offline_squad_fallback" if used_fallback else "rajpurkar/squad:validation",
        "dataset_size": len(items),
        "item_id": gold_item["id"],
        "full_context_preserved": True,
        "paragraph_repeats": paragraph_repeats,
        "perm_hash": perm[sample_idx],
    }
    return torch.tensor([tokens], dtype=torch.long), list(gold_item["answers"]), gold_positions, meta


def build_ruler_squad_closed_book_prompt(
    tokenizer: Any,
    *,
    seed: int = 0,
    sample_idx: int = 0,
    allow_offline_fallback: bool = False,
) -> tuple[torch.Tensor, list[str], dict[str, Any]]:
    """Build a zero-context closed-book control prompt for the exact paired SQuAD question."""
    items, used_fallback = _load_squad_items(allow_offline_fallback=allow_offline_fallback)
    gold_item, _ = _select_squad_item(items, seed=seed, sample_idx=sample_idx)
    query_text = (
        f"Answer the question concisely with only the exact answer.\n"
        f"Question: {gold_item['question']}\nAnswer:"
    )
    tokens = _encode(tokenizer, query_text)
    meta = {
        "dataset_name": "offline_squad_fallback" if used_fallback else "rajpurkar/squad:validation",
        "dataset_size": len(items),
        "item_id": gold_item["id"],
        "full_context_preserved": True,
        "paragraph_repeats": 0,
    }
    return torch.tensor([tokens], dtype=torch.long), list(gold_item["answers"]), meta


def score_squad_answer(decoded: str, gold_answers: list[str] | str) -> float:
    """RULER / SQuAD normalized substring match (1.0 if any gold answer matches)."""
    golds = [gold_answers] if isinstance(gold_answers, str) else list(gold_answers)
    norm_pred = _normalize_text(decoded)
    if not norm_pred:
        return 0.0
    for g in golds:
        ng = _normalize_text(g)
        if ng and ng in norm_pred:
            return 1.0
    return 0.0


def build_longbench_v2_prompt(
    tokenizer: Any,
    target_len: int,
    *,
    seed: int = 0,
    sample_idx: int = 0,
    allow_offline_fallback: bool = False,
) -> tuple[torch.Tensor, str, dict[str, Any]]:
    """Build a LongBench-v2 prompt filtering strictly to items whose FULL context fits `target_len`."""
    items, used_fallback = _load_longbench_v2_items(allow_offline_fallback=allow_offline_fallback)
    cache_key = (id(tokenizer), int(target_len), len(items))
    fitting = _LB2_FIT_CACHE.get(cache_key)
    if fitting is None:
        fitting = []
        for item in items:
            q_txt = (
                f"\nQuestion: {item['question']}\n"
                f"A. {item['choice_A']}\n"
                f"B. {item['choice_B']}\n"
                f"C. {item['choice_C']}\n"
                f"D. {item['choice_D']}\n"
                f"Answer with only the single choice letter (A, B, C, or D):"
            )
            q_ids = _encode(tokenizer, q_txt)
            c_ids = _encode(tokenizer, str(item["context"]))
            if len(c_ids) + len(q_ids) <= target_len:
                fitting.append({"item": item, "tokens": c_ids + q_ids})
        _LB2_FIT_CACHE[cache_key] = fitting

    if not fitting:
        raise ValueError(
            f"No LongBench-v2 items fit completely within target_len={target_len} tokens "
            "(truncation is disabled to preserve gold-label validity)."
        )
    if sample_idx < 0 or sample_idx >= len(fitting):
        raise ValueError(
            f"sample_idx={sample_idx} exceeds {len(fitting)} LongBench-v2 items fitting within {target_len} tokens "
            "(sampling without replacement)."
        )

    perm_gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(fitting), generator=perm_gen).tolist()
    chosen = fitting[perm[sample_idx]]
    raw_item = chosen["item"]
    meta = {
        "dataset_name": "offline_lb2_fallback" if used_fallback else "THUDM/LongBench-v2:train",
        "dataset_size": len(fitting),
        "total_dataset_size": len(items),
        "item_id": str(raw_item.get("_id", perm[sample_idx])),
        "full_context_preserved": True,
        "paragraph_repeats": 0,
    }
    return (
        torch.tensor([chosen["tokens"]], dtype=torch.long),
        str(raw_item["answer"]).strip().upper(),
        meta,
    )


def score_mc_answer(decoded: str, gold_letter: str) -> float:
    """Extract first standalone choice letter A/B/C/D and compare to `gold_letter`."""
    m = re.search(r"\b([ABCD])\b", decoded.strip().upper())
    if not m:
        return 0.0
    return 1.0 if m.group(1) == gold_letter.strip().upper() else 0.0
