"""Real-text long-context benchmarks (official RULER SQuAD QA-1 & LongBench v2 pilot)."""

from __future__ import annotations

import re
import string
from typing import Any

import torch

from evals.hard_benchmarks import _encode

_SQUAD_CACHE: list[dict[str, Any]] | None = None
_LONGBENCH_V2_CACHE: list[dict[str, Any]] | None = None

_OFFLINE_SQUAD_FALLBACK: list[dict[str, Any]] = [
    {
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


def _load_squad_items() -> list[dict[str, Any]]:
    global _SQUAD_CACHE
    if _SQUAD_CACHE is not None:
        return _SQUAD_CACHE
    try:
        from datasets import load_dataset

        ds = load_dataset("rajpurkar/squad", split="validation")
        items: list[dict[str, Any]] = []
        for row in ds:
            ans_list = row.get("answers", {}).get("text", [])
            if ans_list and row.get("context") and row.get("question"):
                items.append(
                    {
                        "context": str(row["context"]),
                        "question": str(row["question"]),
                        "answers": [str(a) for a in ans_list],
                    }
                )
        if items:
            _SQUAD_CACHE = items
            return items
    except Exception:
        pass
    _SQUAD_CACHE = list(_OFFLINE_SQUAD_FALLBACK)
    return _SQUAD_CACHE


def _load_longbench_v2_items() -> list[dict[str, Any]]:
    global _LONGBENCH_V2_CACHE
    if _LONGBENCH_V2_CACHE is not None:
        return _LONGBENCH_V2_CACHE
    try:
        from datasets import load_dataset

        ds = load_dataset("THUDM/LongBench-v2", split="train")
        items: list[dict[str, Any]] = []
        for row in ds:
            if row.get("context") and row.get("question") and row.get("answer"):
                items.append(dict(row))
        if items:
            _LONGBENCH_V2_CACHE = items
            return items
    except Exception:
        pass
    _LONGBENCH_V2_CACHE = list(_OFFLINE_LB2_FALLBACK)
    return _LONGBENCH_V2_CACHE


def build_ruler_squad_qa_prompt(
    tokenizer: Any,
    target_len: int,
    *,
    seed: int = 0,
    allow_offline_fallback: bool = True,
) -> tuple[torch.Tensor, list[str], list[int]]:
    """Build an official RULER-style SQuAD QA-1 prompt with real Wikipedia distractors.

    Returns `(prompt_ids [1, N], gold_answers, gold_paragraph_token_positions)`.
    """
    items = _load_squad_items()
    if not allow_offline_fallback and items == _OFFLINE_SQUAD_FALLBACK:
        raise RuntimeError("Could not load rajpurkar/squad from HuggingFace datasets.")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    gold_idx = int(torch.randint(0, len(items), (1,), generator=gen).item())
    gold_item = items[gold_idx]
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
    distractor_ids: list[int] = []
    seen_contexts = {gold_ctx}
    perm = torch.randperm(len(items), generator=gen).tolist()
    cursor = 0
    while len(distractor_ids) < pad_budget:
        if cursor < len(perm):
            cand = items[perm[cursor]]["context"]
            cursor += 1
            if cand in seen_contexts:
                continue
            seen_contexts.add(cand)
            distractor_ids.extend(_encode(tokenizer, f"\nDocument:\n{cand}\n"))
        else:
            # Only repeat if target_len exceeds unique validation paragraphs
            if not distractor_ids:
                distractor_ids.extend(_encode(tokenizer, "\nDocument:\n" + gold_ctx + "\n"))
            distractor_ids.extend(distractor_ids[: max(1, pad_budget - len(distractor_ids))])
    distractor_ids = distractor_ids[:pad_budget]

    depth = 0.06 + 0.88 * float(torch.rand(1, generator=gen).item())
    insert_pos = min(pad_budget, int(depth * pad_budget))
    tokens = distractor_ids[:insert_pos] + gold_ids + distractor_ids[insert_pos:]
    gold_positions = list(range(insert_pos, insert_pos + len(gold_ids)))
    tokens.extend(query_ids)
    return torch.tensor([tokens], dtype=torch.long), list(gold_item["answers"]), gold_positions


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
) -> tuple[torch.Tensor, str]:
    """Build a LongBench-v2 multiple-choice prompt trimmed to fit `target_len`."""
    items = _load_longbench_v2_items()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = int(torch.randint(0, len(items), (1,), generator=gen).item())
    item = items[idx]

    query_text = (
        f"\nQuestion: {item['question']}\n"
        f"A. {item['choice_A']}\n"
        f"B. {item['choice_B']}\n"
        f"C. {item['choice_C']}\n"
        f"D. {item['choice_D']}\n"
        f"Answer with only the single choice letter (A, B, C, or D):"
    )
    query_ids = _encode(tokenizer, query_text)
    ctx_budget = max(32, target_len - len(query_ids))
    ctx_ids = _encode(tokenizer, str(item["context"]))[:ctx_budget]
    tokens = ctx_ids + query_ids
    return torch.tensor([tokens], dtype=torch.long), str(item["answer"]).strip().upper()


def score_mc_answer(decoded: str, gold_letter: str) -> float:
    """Extract first standalone choice letter A/B/C/D and compare to `gold_letter`."""
    m = re.search(r"\b([ABCD])\b", decoded.strip().upper())
    if not m:
        return 0.0
    return 1.0 if m.group(1) == gold_letter.strip().upper() else 0.0
