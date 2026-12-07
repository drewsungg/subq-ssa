"""Two-stage SSA training pipeline: Stage-1 KL router distillation & Stage-2 sparse adaptation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import inspect
import json
from collections.abc import Iterable
from itertools import cycle
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.config import SSAConfig
from models.hf_patch import patch_hf_model_with_ssa
from training.curriculum import ProgressiveLengthCurriculum
from training.dataset import RealTextChunkDataset, SyntheticNeedleDataset
from training.losses import (
    compute_ssa_training_loss,
    compute_teacher_block_mass,
    freeze_backbone_for_router_distillation,
    get_ssa_attention_modules,
    router_kl_distillation_loss,
    unfreeze_model_for_sparse_adapt,
)


def _resolve_device(model: nn.Module, device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    ref = next(model.parameters(), None)
    return ref.device if ref is not None else torch.device("cpu")


def _extract_batch(
    batch: dict[str, torch.Tensor] | tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        input_ids = batch["input_ids"].to(device=device, dtype=torch.long)
        labels = batch.get("labels", input_ids).to(device=device, dtype=torch.long)
        return input_ids, labels
    if isinstance(batch, (tuple, list)):
        input_ids = batch[0].to(device=device, dtype=torch.long)
        labels = batch[1].to(device=device, dtype=torch.long)
        return input_ids, labels
    input_ids = batch.to(device=device, dtype=torch.long)
    return input_ids, input_ids


def _track_vram_start(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    torch.cuda.synchronize(device)
    start = int(torch.cuda.memory_allocated(device))
    torch.cuda.reset_peak_memory_stats(device)
    return start


def _track_vram_end(device: torch.device, start_bytes: int) -> int:
    if device.type != "cuda":
        return 0
    torch.cuda.synchronize(device)
    return max(0, int(torch.cuda.max_memory_allocated(device)) - start_bytes)


def _compute_layer_kl_losses(
    ssa_modules: list[Any],
    q_chunk_tokens: int,
) -> list[torch.Tensor]:
    losses: list[torch.Tensor] = []
    for attn in ssa_modules:
        rout = attn.last_router_output
        qk = attn.last_teacher_qk
        if rout is None or qk is None:
            continue
        q_t, k_t = qk
        qb = 1 if q_t.shape[1] == 1 else attn.ssa_config.block_size
        teacher_mass = compute_teacher_block_mass(
            q_t,
            k_t,
            block_size=attn.ssa_config.block_size,
            q_block_size=qb,
            sm_scale=attn.scaling,
            causal=True,
            q_chunk_tokens=q_chunk_tokens,
        )
        losses.append(router_kl_distillation_loss(rout.block_scores, teacher_mass))
        attn.last_teacher_qk = None
        attn.last_router_output = None
    return losses


def train_stage1_router_distillation(
    model: nn.Module,
    dataloader: Iterable[Any],
    *,
    num_steps: int,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    max_grad_norm: float = 1.0,
    train_gates: bool = False,
    q_chunk_tokens: int = 256,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Stage-1: Freeze backbone and distill block-level dense attention mass into SSA routers."""
    dev = _resolve_device(model, device)
    model.to(dev)
    model.train()

    trainable_params = freeze_backbone_for_router_distillation(model, train_gates=train_gates)
    ssa_modules = get_ssa_attention_modules(model)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    supports_logits_to_keep = "logits_to_keep" in inspect.signature(model.forward).parameters

    loss_history: list[float] = []
    start_vram = _track_vram_start(dev)
    batch_iter = cycle(dataloader)

    for attn in ssa_modules:
        attn.store_router_output = True
        attn.store_teacher_qk = True

    try:
        for _ in range(num_steps):
            batch = next(batch_iter)
            input_ids, _ = _extract_batch(batch, dev)

            optimizer.zero_grad(set_to_none=True)
            fwd_kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
            if supports_logits_to_keep:
                fwd_kw["logits_to_keep"] = 1
            _ = model(**fwd_kw)

            layer_kls = _compute_layer_kl_losses(ssa_modules, q_chunk_tokens=q_chunk_tokens)
            if not layer_kls:
                raise RuntimeError("No layer KL losses collected during Stage-1 forward pass.")

            loss = torch.stack(layer_kls).mean()
            loss.backward()
            if max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()

            loss_history.append(float(loss.detach().item()))
            for attn in ssa_modules:
                attn.clear_cached_diagnostics()
    finally:
        for attn in ssa_modules:
            attn.store_router_output = False
            attn.store_teacher_qk = False
            attn.clear_cached_diagnostics()

    peak_vram = _track_vram_end(dev, start_vram)
    return {
        "loss_history": loss_history,
        "initial_loss": loss_history[0] if loss_history else 0.0,
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "num_trainable_params": sum(p.numel() for p in trainable_params),
        "peak_vram_bytes": peak_vram,
    }


def train_stage2_sparse_adapt(
    model: nn.Module,
    dataloader: Iterable[Any],
    *,
    num_steps: int,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    kl_weight: float = 0.05,
    max_grad_norm: float = 1.0,
    train_only_attn_and_router: bool = False,
    gradient_checkpointing: bool = False,
    curriculum: ProgressiveLengthCurriculum | None = None,
    q_chunk_tokens: int = 512,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Stage-2: End-to-end sparse adaptation with causal LM + optional auxiliary router KL loss."""
    dev = _resolve_device(model, device)
    model.to(dev)
    model.train()

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    trainable_params = unfreeze_model_for_sparse_adapt(
        model, train_only_attn_and_router=train_only_attn_and_router
    )
    ssa_modules = get_ssa_attention_modules(model)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    loss_history: list[float] = []
    lm_loss_history: list[float] = []
    kl_loss_history: list[float] = []
    start_vram = _track_vram_start(dev)
    batch_iter = cycle(dataloader)

    use_kl = kl_weight > 0.0 and any(
        attn.router.compressor is not None or attn.router.lightning_indexer is not None
        for attn in ssa_modules
    )
    if use_kl:
        for attn in ssa_modules:
            attn.store_router_output = True
            attn.store_teacher_qk = True

    last_stage_idx = -1
    try:
        for step in range(num_steps):
            if curriculum is not None:
                stage_idx = curriculum.stage_index_for_step(step)
                if stage_idx != last_stage_idx:
                    stage = curriculum.stages[stage_idx]
                    curriculum.apply_stage_to_model(model, stage)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr * stage.lr_scale
                    last_stage_idx = stage_idx

            batch = next(batch_iter)
            input_ids, labels = _extract_batch(batch, dev)

            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, use_cache=False)

            layer_kls = (
                _compute_layer_kl_losses(ssa_modules, q_chunk_tokens=q_chunk_tokens)
                if use_kl
                else None
            )
            total_loss, metrics = compute_ssa_training_loss(
                out.logits, labels, router_kl_losses=layer_kls, kl_weight=kl_weight if use_kl else 0.0
            )
            total_loss.backward()
            if max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()

            loss_history.append(metrics["total_loss"])
            lm_loss_history.append(metrics["lm_loss"])
            kl_loss_history.append(metrics["kl_loss"])
            for attn in ssa_modules:
                attn.clear_cached_diagnostics()
    finally:
        for attn in ssa_modules:
            attn.store_router_output = False
            attn.store_teacher_qk = False
            attn.clear_cached_diagnostics()

    peak_vram = _track_vram_end(dev, start_vram)
    return {
        "loss_history": loss_history,
        "lm_loss_history": lm_loss_history,
        "kl_loss_history": kl_loss_history,
        "initial_loss": loss_history[0] if loss_history else 0.0,
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "num_trainable_params": sum(p.numel() for p in trainable_params),
        "peak_vram_bytes": peak_vram,
    }


def save_router_checkpoint(
    model: nn.Module,
    path: str | Path,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save only SSA router (and optional gate_proj) weights + metadata (~3-6 MB)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    router_state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if ".self_attn.router." in name or ".self_attn.gate_proj." in name
    }
    if not router_state:
        raise RuntimeError("No SSA router parameters found to save.")
    torch.save({"router_state": router_state, "meta": meta or {}}, out_path)
    return out_path


def load_router_checkpoint(model: nn.Module, path: str | Path) -> dict[str, Any]:
    """Load saved SSA router weights onto a patched HF model."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    router_state = ckpt.get("router_state", ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(router_state, strict=False)
    _ = missing
    if unexpected:
        raise RuntimeError(f"Unexpected router checkpoint keys: {unexpected[:5]}")
    return ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}


@torch.no_grad()
def evaluate_router_kl_loss(
    model: nn.Module,
    dataloader: Iterable[Any],
    *,
    max_batches: int = 8,
    q_chunk_tokens: int = 512,
    device: torch.device | str | None = None,
) -> float:
    """Measure mean Stage-1 router KL loss on a held-out validation dataloader."""
    dev = _resolve_device(model, device)
    model.eval()
    ssa_modules = get_ssa_attention_modules(model)
    for attn in ssa_modules:
        attn.store_router_output = True
        attn.store_teacher_qk = True

    vals: list[float] = []
    try:
        for b_idx, batch in enumerate(dataloader):
            if b_idx >= max_batches:
                break
            input_ids, _ = _extract_batch(batch, dev)
            _ = model(input_ids=input_ids, use_cache=False)
            layer_kls = _compute_layer_kl_losses(ssa_modules, q_chunk_tokens=q_chunk_tokens)
            if layer_kls:
                vals.append(float(torch.stack(layer_kls).mean().item()))
            for attn in ssa_modules:
                attn.clear_cached_diagnostics()
    finally:
        for attn in ssa_modules:
            attn.store_router_output = False
            attn.store_teacher_qk = False
            attn.clear_cached_diagnostics()
    return sum(vals) / max(1, len(vals))


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Open-SSA Stage-1 & Stage-2 training runner.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B", help="HF model ID or local path.")
    parser.add_argument("--toy", action="store_true", help="Use a small 2-layer toy Qwen3 model.")
    parser.add_argument("--config", type=str, default="configs/ssa_qwen3_8b_4m.yaml", help="SSAConfig YAML.")
    parser.add_argument("--stage", choices=["1_distill", "2_adapt"], default="1_distill")
    parser.add_argument("--dataset", choices=["synthetic", "pg19", "wikitext", "local_dir"], default="synthetic")
    parser.add_argument("--data-path", type=str, default=None, help="Directory for --dataset local_dir.")
    parser.add_argument("--min-doc-chars", type=int, default=4000, help="Minimum document length for real-text datasets.")
    parser.add_argument("--q-chunk-tokens", type=int, default=256, help="Query chunk size for teacher block-mass computation.")
    parser.add_argument("--router-type", type=str, default=None, choices=["envelope", "hybrid_cmp", "lightning_fp8"])
    parser.add_argument("--save-router-only", action="store_true", help="Save lightweight router_ckpt.pt only.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kl-weight", type=float, default=0.05)
    parser.add_argument("--apply-yarn", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--output-dir", type=str, default="runs/ssa_train")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_cli_parser().parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if args.toy:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        qcfg = Qwen3Config(
            vocab_size=1024,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=max(32_768, args.seq_len),
        )
        model = Qwen3ForCausalLM(qcfg).to(device=device, dtype=dtype)
        ssa_cfg = SSAConfig(
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            block_size=32,
            superblock_size=128,
            n_sink_blocks=1,
            n_window_blocks=2,
            k_min=1,
            k_max=4,
            router_type=args.router_type or ("lightning_fp8" if args.stage == "1_distill" else "hybrid_cmp"),  # type: ignore[arg-type]
            fusion_mode="unified" if args.stage == "1_distill" else "gated_tripath",
            enable_duo_attention=False,
            max_context_length=max(32_768, args.seq_len),
        )
        vocab_size = 1024
        tokenizer: Any = None
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        ssa_cfg = SSAConfig.from_yaml(args.config)
        if args.router_type is not None:
            ssa_cfg = replace(ssa_cfg, router_type=args.router_type)  # type: ignore[arg-type]
        elif args.stage == "1_distill" and ssa_cfg.router_type == "envelope":
            ssa_cfg = replace(ssa_cfg, router_type="lightning_fp8")
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
        tokenizer = AutoTokenizer.from_pretrained(args.model) if args.dataset != "synthetic" else None
        vocab_size = int(model.config.vocab_size)

    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=args.apply_yarn)
    val_loader: DataLoader[Any] | None = None
    if args.dataset == "synthetic":
        dataset: Any = SyntheticNeedleDataset(
            num_samples=max(4, args.batch_size * 4),
            seq_len=args.seq_len,
            vocab_size=vocab_size,
        )
    else:
        assert tokenizer is not None
        dataset = RealTextChunkDataset(
            tokenizer,
            args.seq_len,
            source=args.dataset,
            data_path=args.data_path,
            split="train",
            max_chunks=max(16, args.steps * args.batch_size),
            min_doc_chars=args.min_doc_chars,
        )
        val_ds = RealTextChunkDataset(
            tokenizer,
            args.seq_len,
            source=args.dataset,
            data_path=args.data_path,
            split="val",
            max_chunks=8,
            min_doc_chars=args.min_doc_chars,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    if args.stage == "1_distill":
        metrics = train_stage1_router_distillation(
            model,
            loader,
            num_steps=args.steps,
            lr=args.lr,
            q_chunk_tokens=args.q_chunk_tokens,
            device=device,
        )
        if val_loader is not None:
            metrics["val_kl_loss"] = evaluate_router_kl_loss(
                model, val_loader, q_chunk_tokens=args.q_chunk_tokens, device=device
            )
    else:
        metrics = train_stage2_sparse_adapt(
            model,
            loader,
            num_steps=args.steps,
            lr=args.lr,
            kl_weight=args.kl_weight,
            gradient_checkpointing=args.gradient_checkpointing,
            device=device,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_router_checkpoint(
        model,
        out_dir / "router_ckpt.pt",
        meta={
            "base_model_id": ssa_cfg.base_model_id,
            "router_type": ssa_cfg.router_type,
            "steps": args.steps,
            "seq_len": args.seq_len,
            "dataset": args.dataset,
        },
    )
    if not args.save_router_only:
        torch.save(model.state_dict(), out_dir / "ssa_router_or_model.pt")
    with (out_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved checkpoint & metrics to {out_dir} (final_loss={metrics['final_loss']:.4f})")


if __name__ == "__main__":
    main()
