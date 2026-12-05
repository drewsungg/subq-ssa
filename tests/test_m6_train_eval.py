"""Milestone 6 verification: Stage-1 KL distillation, Stage-2 adapt, RULER, PPL, and kernel bench."""

from __future__ import annotations

import copy
import csv
import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import Qwen3Config, Qwen3ForCausalLM

from evals.bench_kernels import benchmark_ssa_vs_sdpa, write_benchmark_reports
from evals.perplexity import compare_dense_vs_ssa_perplexity
from evals.ruler_niah import evaluate_ruler_synthetic
from models.config import SSAConfig
from models.hf_patch import create_ssa_cache_for_model, patch_hf_model_with_ssa
from training.curriculum import CurriculumStage, ProgressiveLengthCurriculum
from training.dataset import PackedLongContextDataset, SyntheticNeedleDataset
from training.losses import compute_teacher_block_mass, router_kl_distillation_loss
from training.train_ssa import train_stage1_router_distillation, train_stage2_sparse_adapt


def _make_toy_qwen3(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    num_layers: int = 2,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    vocab_size: int = 512,
) -> Qwen3ForCausalLM:
    qcfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=32_768,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    )
    return Qwen3ForCausalLM(qcfg).to(device=device, dtype=dtype)


@pytest.mark.parametrize("seq_len", [256, 200])
def test_teacher_block_mass_and_router_kl_properties(
    seq_len: int,
    cuda_device: torch.device,
) -> None:
    """Verify causal block mass properties, chunked equivalence, and KL gradient flow."""
    blk_sz = 32
    q = torch.randn(1, seq_len, 8, 64, device=cuda_device, dtype=torch.bfloat16)
    k = torch.randn(1, seq_len, 2, 64, device=cuda_device, dtype=torch.bfloat16)

    mass_chunked = compute_teacher_block_mass(
        q, k, block_size=blk_sz, q_block_size=blk_sz, causal=True, q_chunk_tokens=64
    )
    mass_full = compute_teacher_block_mass(
        q, k, block_size=blk_sz, q_block_size=blk_sz, causal=True, q_chunk_tokens=1024
    )

    m_q = math.ceil(seq_len / blk_sz)
    m_kv = math.ceil(seq_len / blk_sz)
    assert mass_chunked.shape == (1, 2, m_q, m_kv)
    assert torch.allclose(mass_chunked, mass_full, atol=1e-6, rtol=1e-6)
    assert (mass_chunked >= 0.0).all()
    assert torch.allclose(mass_chunked.sum(dim=-1), torch.ones(1, 2, m_q, device=cuda_device), atol=1e-5)

    # Strict zero on future blocks (j > m)
    j_idx = torch.arange(m_kv, device=cuda_device).view(1, 1, 1, m_kv)
    m_idx = torch.arange(m_q, device=cuda_device).view(1, 1, m_q, 1)
    future_mask = j_idx > m_idx
    assert torch.all(mass_chunked.masked_select(future_mask) == 0.0)

    # KL loss properties
    kl_zero = router_kl_distillation_loss(mass_chunked.clone(), mass_chunked)
    assert float(kl_zero.item()) < 1e-6

    logits_s = torch.randn(1, 2, m_q, m_kv, device=cuda_device, dtype=torch.float32, requires_grad=True)
    causal_mask = ~future_mask
    probs_s = torch.softmax(logits_s.masked_fill(future_mask, float("-inf")), dim=-1)
    kl_val = router_kl_distillation_loss(probs_s, mass_chunked, causal_mask=causal_mask)
    assert float(kl_val.item()) > 0.0
    kl_val.backward()
    assert logits_s.grad is not None and torch.isfinite(logits_s.grad).all()
    assert logits_s.grad.abs().sum().item() > 0.0


def test_stage1_frozen_backbone_kl_distillation(cuda_device: torch.device) -> None:
    """Stage-1 must freeze all backbone weights and strictly reduce router KL loss."""
    model = _make_toy_qwen3(cuda_device, dtype=torch.bfloat16)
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
        k_max=2,
        router_type="lightning_fp8",
        fusion_mode="unified",
        enable_duo_attention=False,
    )
    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=False)

    ds = SyntheticNeedleDataset(num_samples=2, seq_len=256, vocab_size=512, seed=42)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    stats = train_stage1_router_distillation(
        model, loader, num_steps=20, lr=1e-2, device=cuda_device
    )

    print(
        f"\n[M6 Stage-1 KL Distill] init={stats['initial_loss']:.4f} -> "
        f"final={stats['final_loss']:.4f} | trainable={stats['num_trainable_params']} | "
        f"VRAM={stats['peak_vram_bytes'] / (1024**2):.1f} MiB"
    )
    assert stats["final_loss"] < stats["initial_loss"] * 0.7
    assert stats["peak_vram_bytes"] < 1024**3

    # Verify router params got finite non-zero grads and backbone params stayed frozen with grad=None
    for layer in model.model.layers:
        attn = layer.self_attn
        assert not attn.store_router_output and not attn.store_teacher_qk
        assert attn.last_router_output is None and attn.last_teacher_qk is None

        idxer = attn.router.lightning_indexer
        assert idxer is not None
        for name, p in idxer.named_parameters():
            assert p.requires_grad, f"Expected requires_grad on {name}"
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"

        for frozen_mod in (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            attn.q_norm,
            attn.k_norm,
            layer.mlp,
        ):
            for p in frozen_mod.parameters():
                assert not p.requires_grad
                assert p.grad is None

    for p in model.model.embed_tokens.parameters():
        assert not p.requires_grad and p.grad is None
    for p in model.lm_head.parameters():
        assert not p.requires_grad and p.grad is None


def test_stage2_gated_tripath_overfit_smoke(cuda_device: torch.device) -> None:
    """Stage-2 must overfit a fixed synthetic needle batch with grads on tripath & compressor."""
    model = _make_toy_qwen3(cuda_device, dtype=torch.bfloat16)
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
        k_max=2,
        router_type="hybrid_cmp",
        envelope_lambda=0.5,
        fusion_mode="gated_tripath",
        enable_duo_attention=False,
        max_context_length=4_194_304,
    )
    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=True, ssa_active_tokens=4096)

    with torch.no_grad():
        for layer in model.model.layers:
            comp = layer.self_attn.router.compressor
            assert comp is not None
            comp.proj_k.normal_(std=1e-2)
            comp.proj_v.normal_(std=1e-2)
            comp.pool_w.normal_(std=1e-2)

    ds = SyntheticNeedleDataset(num_samples=1, seq_len=256, vocab_size=512, seed=7)
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    stats = train_stage2_sparse_adapt(
        model,
        loader,
        num_steps=15,
        lr=3e-3,
        kl_weight=0.1,
        device=cuda_device,
    )

    print(
        f"\n[M6 Stage-2 Sparse Adapt] total={stats['initial_loss']:.4f}->{stats['final_loss']:.4f} | "
        f"lm={stats['lm_loss_history'][0]:.4f}->{stats['lm_loss_history'][-1]:.4f} | "
        f"VRAM={stats['peak_vram_bytes'] / (1024**2):.1f} MiB"
    )
    assert stats["final_loss"] < stats["initial_loss"] * 0.7
    assert stats["lm_loss_history"][-1] < stats["lm_loss_history"][0] * 0.7
    assert stats["peak_vram_bytes"] < 1024**3

    attn0 = model.model.layers[0].self_attn
    for name, p in [
        ("q_proj", attn0.q_proj.weight),
        ("k_proj", attn0.k_proj.weight),
        ("v_proj", attn0.v_proj.weight),
        ("o_proj", attn0.o_proj.weight),
        ("gate_proj", attn0.gate_proj.weight),
        ("comp_proj_k", attn0.router.compressor.proj_k),
        ("comp_proj_v", attn0.router.compressor.proj_v),
        ("comp_pool_w", attn0.router.compressor.pool_w),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"


def test_curriculum_and_synthetic_needle_dataset(cuda_device: torch.device) -> None:
    """Verify progressive length curriculum updates and dataset needle invariants."""
    cur = ProgressiveLengthCurriculum.default_qwen3_curriculum()
    assert cur.stages[0].seq_len == 4_096
    assert cur.stages[-1].seq_len == 1_048_576
    assert cur.stage_for_step(0).name == "4k"
    assert cur.stage_for_step(cur.total_steps - 1).name == "1m"

    model = _make_toy_qwen3(cuda_device, dtype=torch.bfloat16)
    ssa_cfg = SSAConfig(
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        block_size=32,
        superblock_size=128,
        k_min=1,
        k_max=4,
        router_type="envelope",
        fusion_mode="unified",
        enable_duo_attention=False,
        max_context_length=32_768,
    )
    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=True, ssa_active_tokens=4096)

    new_stage = CurriculumStage(name="128k_test", seq_len=131_072, num_steps=10, k_max=8)
    cur.apply_stage_to_model(model, new_stage)
    assert model.model.rotary_emb.max_seq_len_cached == 131_072
    assert model.config.max_position_embeddings >= 131_072
    assert model.model.layers[0].self_attn.ssa_config.k_max == 8

    ds = SyntheticNeedleDataset(
        num_samples=4,
        seq_len=128,
        vocab_size=256,
        num_needles=2,
        key_len=4,
        value_len=4,
        loss_on_answer_only=True,
        seed=123,
    )
    sample = ds[0]
    assert sample["input_ids"].shape == (128,)
    assert sample["labels"].shape == (128,)
    assert sample["needle_positions"].shape == (2,)
    assert torch.all(sample["input_ids"] < 256)
    assert torch.equal(sample["input_ids"][-4:], sample["target_value"])
    assert torch.all(sample["labels"][:-4] == -100)
    assert torch.equal(sample["labels"][-4:], sample["target_value"])

    # PackedLongContextDataset
    streams = [torch.arange(10, 110), torch.arange(20, 90)]
    packed = list(PackedLongContextDataset(streams, seq_len=64, needle_ratio=0.5, vocab_size=256, seed=0))
    assert len(packed) == 2
    assert all(x["input_ids"].shape == (64,) and x["labels"].shape == (64,) for x in packed)


def test_ruler_niah_and_perplexity_harnesses(cuda_device: torch.device) -> None:
    """Verify dense-limit perplexity parity and synthetic RULER/NIAH harness."""
    model_dense = _make_toy_qwen3(cuda_device, dtype=torch.bfloat16)
    model_ssa = copy.deepcopy(model_dense)
    model_dense.eval()
    model_ssa.eval()

    seq_len = 300
    m_kv = math.ceil(seq_len / 32)
    ssa_cfg_dense = SSAConfig(
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        block_size=32,
        superblock_size=128,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=m_kv,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype="bf16",
        kv_backend="unified_zero_copy",
        enable_duo_attention=False,
    )
    patch_hf_model_with_ssa(model_ssa, ssa_cfg_dense, apply_yarn=False)
    cache = create_ssa_cache_for_model(model_ssa, ssa_cfg_dense, batch_size=1, max_seq_len=512)

    tokens = torch.randint(0, 512, (1, seq_len), device=cuda_device)
    ppl_cmp = compare_dense_vs_ssa_perplexity(
        model_dense, model_ssa, tokens, chunk_size=128, ssa_cache=cache
    )
    assert ppl_cmp["num_tokens"] == float(seq_len - 1)
    assert abs(ppl_cmp["nll_delta"]) < 1e-2
    assert abs(ppl_cmp["ppl_ratio"] - 1.0) < 1e-2

    ruler_res = evaluate_ruler_synthetic(
        model_ssa,
        ssa_cfg_dense,
        context_lengths=(256, 384),
        depths=(0.2, 0.8),
        num_samples_per_cell=1,
        chunk_size=128,
        seed=9,
    )
    assert ruler_res["num_samples"] == 4
    assert 0.0 <= ruler_res["overall_accuracy"] <= 1.0
    assert "| Context Length |" in ruler_res["summary_markdown"]


def test_bench_kernels_csv_and_markdown_output(
    cuda_device: torch.device,
    tmp_path: Path,
) -> None:
    """Verify Triton SSA vs SDPA benchmark CSV + Markdown report generation."""
    rows = benchmark_ssa_vs_sdpa(
        seq_lens=(1024, 4096, 16384),
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        block_size=64,
        n_sink_blocks=1,
        n_window_blocks=4,
        k_max=16,
        warmup=2,
        iters=3,
        include_routing=True,
        device=cuda_device,
    )
    csv_path = tmp_path / "bench.csv"
    md_path = tmp_path / "bench.md"
    md = write_benchmark_reports(rows, csv_path=csv_path, md_path=md_path)

    print(f"\n[M6 Kernel Benchmark]\n{md}")
    assert csv_path.exists() and md_path.exists()
    with csv_path.open("r", encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 3
    assert rows[0]["flops_reduction"] < rows[1]["flops_reduction"] < rows[2]["flops_reduction"]
    assert rows[2]["speedup_kernel"] is not None and rows[2]["speedup_kernel"] > 1.5


def test_hard_benchmark_prompts_and_scorers() -> None:
    """Verify VT, Common Words, and Codebase QA prompt builders & scorers."""
    from evals.hard_benchmarks import (
        build_codebase_qa_prompt,
        build_common_words_prompt,
        build_variable_tracking_prompt,
        score_codebase_qa,
        score_common_words,
        score_numeric_answer,
    )

    class _MockTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [abs(hash(w)) % 1000 + 1 for w in text.split()]

    tok = _MockTok()
    vt_ids, vt_tgt = build_variable_tracking_prompt(tok, target_len=512, num_hops=4, seed=1)
    assert vt_ids.ndim == 2 and vt_ids.shape[1] >= 400
    assert score_numeric_answer(f"The answer is {vt_tgt}.", vt_tgt) == 1.0
    assert score_numeric_answer("The answer is 00000.", vt_tgt) == 0.0

    cwe_ids, cwe_tgts = build_common_words_prompt(tok, target_len=512, num_common=3, common_freq=6, seed=2)
    assert cwe_ids.ndim == 2 and len(cwe_tgts) == 3
    assert score_common_words(", ".join(cwe_tgts), cwe_tgts) == 1.0
    assert score_common_words(cwe_tgts[0], cwe_tgts) == pytest.approx(1.0 / 3.0)

    # Verify 4096-token CWE prompt preserves strong target vs distractor frequency separation
    class _WordTok:
        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [self.vocab.setdefault(w, len(self.vocab) + 1) for w in text.split()]

    wtok = _WordTok()
    cwe_4k_ids, cwe_4k_tgts = build_common_words_prompt(
        wtok, target_len=4096, num_common=3, common_freq=25, seed=5
    )
    inv_vocab = {v: k for k, v in wtok.vocab.items()}
    counts: dict[str, int] = {}
    for tid in cwe_4k_ids[0].tolist():
        w = inv_vocab[tid]
        if w.startswith("code_"):
            counts[w] = counts.get(w, 0) + 1
    for t in cwe_4k_tgts:
        assert counts.get(t, 0) >= 15
    for w, c in counts.items():
        if w not in cwe_4k_tgts:
            assert c <= 2

    repo_root = Path(__file__).resolve().parents[1]
    cqa_ids, cqa_tgts = build_codebase_qa_prompt(tok, repo_root, target_len=1024, seed=3)
    assert cqa_ids.ndim == 2 and len(cqa_tgts) == 4
    assert score_codebase_qa("1. 448\n2. 4096\n3. 3\n4. 0.95", cqa_tgts) == 1.0
    assert score_codebase_qa("1. 448\n2. 9999\n3. 3\n4. 0.0", cqa_tgts) == 0.5
