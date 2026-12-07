"""Synthetic needle-in-a-haystack and packed long-context datasets."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, IterableDataset

KEY_MARKER_ID = 1
SEP_TOKEN_ID = 2
QUERY_MARKER_ID = 3
FIRST_HAYSTACK_TOKEN_ID = 4


def _build_needle_sample(
    seq_len: int,
    vocab_size: int,
    num_needles: int,
    key_len: int,
    value_len: int,
    needle_depth_range: tuple[float, float],
    loss_on_answer_only: bool,
    gen: torch.Generator,
) -> dict[str, torch.Tensor]:
    if vocab_size < 16:
        raise ValueError(f"vocab_size must be >= 16, got {vocab_size}.")
    if num_needles < 1:
        raise ValueError(f"num_needles must be >= 1, got {num_needles}.")

    needle_span = 1 + key_len + 1 + value_len
    query_span = 1 + key_len + 1 + value_len
    min_len = num_needles * needle_span + query_span + 8
    if seq_len < min_len:
        raise ValueError(f"seq_len ({seq_len}) too small for {num_needles} needles (need >= {min_len}).")

    tokens = torch.randint(
        FIRST_HAYSTACK_TOKEN_ID, vocab_size, (seq_len,), generator=gen, dtype=torch.long
    )

    haystack_limit = seq_len - query_span
    low_frac, high_frac = needle_depth_range
    low_pos = max(0, int(low_frac * haystack_limit))
    high_pos = min(haystack_limit - needle_span, int(high_frac * haystack_limit))
    if high_pos < low_pos:
        high_pos = low_pos

    span_avail = max(1, high_pos - low_pos + 1)
    slot_width = max(needle_span, span_avail // num_needles)

    keys: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    positions: list[int] = []

    for i in range(num_needles):
        seg_start = min(haystack_limit - needle_span, low_pos + i * slot_width)
        seg_end = min(haystack_limit - needle_span, seg_start + max(0, slot_width - needle_span))
        if seg_end > seg_start:
            offset = int(torch.randint(0, seg_end - seg_start + 1, (1,), generator=gen).item())
            pos = seg_start + offset
        else:
            pos = seg_start

        key_toks = torch.randint(
            FIRST_HAYSTACK_TOKEN_ID, vocab_size, (key_len,), generator=gen, dtype=torch.long
        )
        val_toks = torch.randint(
            FIRST_HAYSTACK_TOKEN_ID, vocab_size, (value_len,), generator=gen, dtype=torch.long
        )
        segment = torch.cat(
            [
                torch.tensor([KEY_MARKER_ID], dtype=torch.long),
                key_toks,
                torch.tensor([SEP_TOKEN_ID], dtype=torch.long),
                val_toks,
            ]
        )
        tokens[pos : pos + needle_span] = segment
        keys.append(key_toks)
        values.append(val_toks)
        positions.append(pos)

    target_idx = int(torch.randint(0, num_needles, (1,), generator=gen).item())
    target_key = keys[target_idx]
    target_val = values[target_idx]

    query_segment = torch.cat(
        [
            torch.tensor([QUERY_MARKER_ID], dtype=torch.long),
            target_key,
            torch.tensor([SEP_TOKEN_ID], dtype=torch.long),
            target_val,
        ]
    )
    tokens[haystack_limit:] = query_segment

    if loss_on_answer_only:
        labels = torch.full((seq_len,), -100, dtype=torch.long)
        labels[-value_len:] = target_val
    else:
        labels = tokens.clone()

    return {
        "input_ids": tokens,
        "labels": labels,
        "needle_positions": torch.tensor(positions, dtype=torch.long),
        "target_value": target_val,
    }


class SyntheticNeedleDataset(Dataset[dict[str, torch.Tensor]]):
    """Reproducible synthetic multi-needle retrieval dataset for smoke training & RULER eval."""

    def __init__(
        self,
        num_samples: int,
        seq_len: int,
        vocab_size: int = 1024,
        num_needles: int = 1,
        key_len: int = 4,
        value_len: int = 4,
        needle_depth_range: tuple[float, float] = (0.05, 0.85),
        loss_on_answer_only: bool = False,
        seed: int = 0,
    ) -> None:
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_needles = num_needles
        self.key_len = key_len
        self.value_len = value_len
        self.needle_depth_range = needle_depth_range
        self.loss_on_answer_only = loss_on_answer_only
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"Index {idx} out of range for dataset of size {self.num_samples}.")
        gen = torch.Generator(device="cpu").manual_seed(self.seed + idx)
        return _build_needle_sample(
            seq_len=self.seq_len,
            vocab_size=self.vocab_size,
            num_needles=self.num_needles,
            key_len=self.key_len,
            value_len=self.value_len,
            needle_depth_range=self.needle_depth_range,
            loss_on_answer_only=self.loss_on_answer_only,
            gen=gen,
        )


class PackedLongContextDataset(IterableDataset[dict[str, torch.Tensor]]):
    """Packs token streams into fixed-length chunks with optional synthetic needle mixing."""

    def __init__(
        self,
        token_streams: Iterable[torch.Tensor],
        seq_len: int,
        needle_ratio: float = 0.0,
        vocab_size: int = 1024,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.token_streams = token_streams
        self.seq_len = seq_len
        self.needle_ratio = needle_ratio
        self.vocab_size = vocab_size
        self.seed = seed

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        buf: list[torch.Tensor] = []
        buf_len = 0

        for stream in self.token_streams:
            t = stream.to(dtype=torch.long).flatten()
            if t.numel() == 0:
                continue
            buf.append(t)
            buf_len += t.numel()

            while buf_len >= self.seq_len:
                joined = torch.cat(buf, dim=0)
                chunk = joined[: self.seq_len]
                rem = joined[self.seq_len :]
                buf = [rem] if rem.numel() > 0 else []
                buf_len = int(rem.numel())

                if self.needle_ratio > 0.0 and float(torch.rand(1, generator=gen).item()) < self.needle_ratio:
                    sample = _build_needle_sample(
                        seq_len=self.seq_len,
                        vocab_size=self.vocab_size,
                        num_needles=1,
                        key_len=4,
                        value_len=4,
                        needle_depth_range=(0.05, 0.85),
                        loss_on_answer_only=False,
                        gen=gen,
                    )
                    yield {"input_ids": sample["input_ids"], "labels": sample["labels"]}
                else:
                    yield {"input_ids": chunk.clone(), "labels": chunk.clone()}


class RealTextChunkDataset(Dataset[dict[str, torch.Tensor]]):
    """Fixed-length tokenized real-text chunks with deterministic document-level train/val split."""

    def __init__(
        self,
        tokenizer: Any,
        seq_len: int,
        *,
        source: str = "local_dir",
        data_path: str | Path | None = None,
        split: str = "train",
        val_fraction: float = 0.1,
        max_chunks: int = 256,
        min_doc_chars: int = 4000,
        seed: int = 0,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}.")
        self.seq_len = int(seq_len)
        docs = self._load_documents(source=source, data_path=data_path, min_doc_chars=min_doc_chars)
        if not docs:
            raise ValueError(
                f"No documents (>= {min_doc_chars} chars) found for RealTextChunkDataset(source={source}, data_path={data_path})."
            )

        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(len(docs), generator=gen).tolist()
        shuffled = [docs[i] for i in perm]
        n_val = max(1, int(round(len(shuffled) * val_fraction))) if len(shuffled) > 1 else 0
        chosen_docs = shuffled[n_val:] if (split == "train" or n_val == 0) else shuffled[:n_val]

        token_buf: list[int] = []
        target_tokens = max_chunks * self.seq_len
        for doc in chosen_docs:
            ids = list(tokenizer.encode(doc, add_special_tokens=False))
            if ids:
                token_buf.extend(ids)
                if len(token_buf) >= target_tokens:
                    break

        if len(token_buf) < self.seq_len:
            reps = (self.seq_len // max(1, len(token_buf))) + 1
            token_buf = (token_buf * reps)[: self.seq_len]

        n_chunks = min(max_chunks, len(token_buf) // self.seq_len)
        flat = torch.tensor(token_buf[: n_chunks * self.seq_len], dtype=torch.long)
        self.chunks = flat.view(n_chunks, self.seq_len)

    @staticmethod
    def _load_documents(
        *,
        source: str,
        data_path: str | Path | None,
        min_doc_chars: int = 4000,
    ) -> list[str]:
        if source == "local_dir":
            root = Path(data_path) if data_path is not None else Path.cwd()
            exts = {".py", ".md", ".txt", ".yaml", ".yml"}
            docs: list[str] = []
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in exts and ".git" not in p.parts:
                    txt = p.read_text(encoding="utf-8", errors="ignore").strip()
                    if len(txt) >= min_doc_chars:
                        docs.append(txt)
            return docs
        if source == "pg19":
            from datasets import load_dataset

            docs = []
            for ds_name, sp in (("emozilla/pg19-test", "test"), ("deepmind/pg19", "train")):
                try:
                    ds = load_dataset(ds_name, split=sp, streaming=True)
                    for row in ds:
                        txt = str(row.get("text", "")).strip()
                        if len(txt) >= min_doc_chars:
                            docs.append(txt[:250_000])
                            if len(docs) >= 200:
                                break
                    if docs:
                        return docs
                except Exception:
                    continue
            raise RuntimeError("Failed to load long-book corpus ('emozilla/pg19-test' or 'deepmind/pg19').")
        if source == "wikitext":
            from datasets import load_dataset

            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
            docs = []
            cur: list[str] = []
            for row in ds:
                line = str(row.get("text", "")).strip()
                if not line:
                    if cur and sum(len(x) for x in cur) >= min_doc_chars:
                        docs.append("\n".join(cur))
                        cur = []
                        if len(docs) >= 2000:
                            break
                else:
                    cur.append(line)
            if cur and sum(len(x) for x in cur) >= min_doc_chars:
                docs.append("\n".join(cur))
            return docs
        raise ValueError(f"Unknown RealTextChunkDataset source: {source!r}.")

    def __len__(self) -> int:
        return int(self.chunks.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        c = self.chunks[idx]
        return {"input_ids": c, "labels": c.clone()}
