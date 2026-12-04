"""Training utilities for Open-SSA."""

from training.curriculum import CurriculumStage, ProgressiveLengthCurriculum
from training.dataset import PackedLongContextDataset, SyntheticNeedleDataset
from training.losses import (
    compute_ssa_training_loss,
    compute_teacher_block_mass,
    freeze_backbone_for_router_distillation,
    get_ssa_attention_modules,
    router_kl_distillation_loss,
    unfreeze_model_for_sparse_adapt,
)
from training.train_ssa import train_stage1_router_distillation, train_stage2_sparse_adapt

__all__ = [
    "CurriculumStage",
    "PackedLongContextDataset",
    "ProgressiveLengthCurriculum",
    "SyntheticNeedleDataset",
    "compute_ssa_training_loss",
    "compute_teacher_block_mass",
    "freeze_backbone_for_router_distillation",
    "get_ssa_attention_modules",
    "router_kl_distillation_loss",
    "train_stage1_router_distillation",
    "train_stage2_sparse_adapt",
    "unfreeze_model_for_sparse_adapt",
]
