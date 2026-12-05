"""Progressive context-length curriculum for Open-SSA Stage-2 adaptation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch.nn as nn

from models.hf_patch import apply_yarn_to_hf_model
from models.rope_yarn import YaRNRotaryEmbedding
from models.ssa_attention import SSAAttention


@dataclass(frozen=True)
class CurriculumStage:
    """Single progressive context-length training stage."""

    name: str
    seq_len: int
    num_steps: int
    lr_scale: float = 1.0
    needle_ratio: float = 0.2
    k_max: int | None = None

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}.")
        if self.num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self.num_steps}.")
        if self.lr_scale <= 0.0:
            raise ValueError(f"lr_scale must be positive, got {self.lr_scale}.")


class ProgressiveLengthCurriculum:
    """Step-indexed progressive context-length schedule (4K -> 32K -> 128K -> 256K -> 1M)."""

    def __init__(self, stages: Sequence[CurriculumStage]) -> None:
        if not stages:
            raise ValueError("stages must be non-empty.")
        self.stages: tuple[CurriculumStage, ...] = tuple(stages)
        self._cum_steps: list[int] = []
        running = 0
        for st in self.stages:
            running += st.num_steps
            self._cum_steps.append(running)

    @classmethod
    def default_qwen3_curriculum(cls) -> "ProgressiveLengthCurriculum":
        """Standard 5-stage Qwen3-8B progressive length extension curriculum."""
        return cls(
            stages=[
                CurriculumStage(name="4k", seq_len=4_096, num_steps=500, lr_scale=1.0, needle_ratio=0.1),
                CurriculumStage(name="32k", seq_len=32_768, num_steps=500, lr_scale=0.8, needle_ratio=0.2),
                CurriculumStage(name="128k", seq_len=131_072, num_steps=400, lr_scale=0.5, needle_ratio=0.3),
                CurriculumStage(name="256k", seq_len=262_144, num_steps=300, lr_scale=0.4, needle_ratio=0.4),
                CurriculumStage(name="1m", seq_len=1_048_576, num_steps=200, lr_scale=0.3, needle_ratio=0.5),
            ]
        )

    @property
    def total_steps(self) -> int:
        return self._cum_steps[-1]

    def stage_index_for_step(self, step: int) -> int:
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}.")
        for idx, end_step in enumerate(self._cum_steps):
            if step < end_step:
                return idx
        return len(self.stages) - 1

    def stage_for_step(self, step: int) -> CurriculumStage:
        return self.stages[self.stage_index_for_step(step)]

    def apply_stage_to_model(self, model: nn.Module, stage: CurriculumStage) -> None:
        """Update model YaRN RoPE, config max_position_embeddings, and optional k_max."""
        backbone = model.model if hasattr(model, "model") else model
        rotary = getattr(backbone, "rotary_emb", None)
        if isinstance(rotary, YaRNRotaryEmbedding):
            if rotary.max_seq_len_cached != stage.seq_len:
                rotary.update_max_position_embeddings(stage.seq_len)
        else:
            apply_yarn_to_hf_model(model, max_context_length=stage.seq_len)

        if hasattr(model, "config") and hasattr(model.config, "max_position_embeddings"):
            cur_max = int(model.config.max_position_embeddings)
            model.config.max_position_embeddings = max(cur_max, stage.seq_len)

        if stage.k_max is not None:
            for mod in model.modules():
                if isinstance(mod, SSAAttention):
                    mod.ssa_config.k_max = stage.k_max
