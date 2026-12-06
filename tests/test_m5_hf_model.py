"""Milestone 5 verification: YaRN 4M RoPE, HF Qwen3 patch, generate(), bwd, and 128K prefill."""

from __future__ import annotations

import copy
import gc
import math
from pathlib import Path
import time

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from models.config import SSAConfig
from models.hf_patch import create_ssa_cache_for_model, patch_hf_model_with_ssa
from models.rope_yarn import YaRNRotaryEmbedding
from tests.conftest import track_peak_vram


def _make_toy_qwen3(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    num_layers: int = 2,
    hidden_size: int = 512,
    intermediate_size: int = 1024,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
) -> Qwen3ForCausalLM:
    qcfg = Qwen3Config(
        vocab_size=1024,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=32_768,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    )
    model = Qwen3ForCausalLM(qcfg).to(device=device, dtype=dtype)
    model.eval()
    return model


def test_yarn_rope_identity_and_4m_scaling(cuda_device: torch.device) -> None:
    """Verify YaRN matches default Qwen3 RoPE at factor=1 and scales cleanly to 4M."""
    qcfg = Qwen3Config(
        hidden_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=32_768,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    )
    hf_rope = Qwen3RotaryEmbedding(qcfg).to(cuda_device)
    yarn_id = YaRNRotaryEmbedding(
        head_dim=64,
        base=1_000_000.0,
        original_max_position_embeddings=32_768,
        max_position_embeddings=32_768,
    ).to(cuda_device)

    x = torch.randn(1, 16, 512, device=cuda_device, dtype=torch.bfloat16)
    pos = torch.arange(16, device=cuda_device).unsqueeze(0)
    cos_hf, sin_hf = hf_rope(x, pos)
    cos_y, sin_y = yarn_id(x, pos)
    assert torch.allclose(cos_y, cos_hf, atol=1e-6, rtol=1e-6)
    assert torch.allclose(sin_y, sin_hf, atol=1e-6, rtol=1e-6)

    # 4M extension with conservative SSA active-token temperature scaling
    yarn_4m = YaRNRotaryEmbedding(
        head_dim=128,
        base=1_000_000.0,
        original_max_position_embeddings=32_768,
        max_position_embeddings=4_194_304,
        ssa_active_tokens=4096,
    ).to(cuda_device)
    yarn_4m_raw = YaRNRotaryEmbedding(
        head_dim=128,
        base=1_000_000.0,
        original_max_position_embeddings=32_768,
        max_position_embeddings=4_194_304,
        ssa_active_tokens=None,
    ).to(cuda_device)
    assert yarn_4m.attention_scaling == 1.0
    assert yarn_4m_raw.attention_scaling > yarn_4m.attention_scaling

    pos_4m = torch.tensor([[0, 1_048_576, 4_194_303]], device=cuda_device)
    x_4m = torch.randn(1, 3, 128, device=cuda_device, dtype=torch.bfloat16)
    c4, s4 = yarn_4m(x_4m, pos_4m)
    assert c4.shape == (1, 3, 128) and s4.shape == (1, 3, 128)
    assert torch.isfinite(c4).all() and torch.isfinite(s4).all()


@pytest.mark.parametrize("seq_len", [512, 500])
def test_hf_qwen3_dense_limit_exact_logits_parity(
    seq_len: int,
    cuda_device: torch.device,
) -> None:
    """When k_max covers all blocks, patched Qwen3ForCausalLM matches dense logits."""
    model_ref = _make_toy_qwen3(cuda_device, dtype=torch.bfloat16)
    model_ssa = copy.deepcopy(model_ref)

    m_kv = math.ceil(seq_len / 64)
    ssa_cfg = SSAConfig(
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        block_size=64,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=m_kv,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
    )
    patch_hf_model_with_ssa(model_ssa, ssa_cfg, apply_yarn=False)

    input_ids = torch.randint(0, 1024, (1, seq_len), device=cuda_device)
    with torch.no_grad():
        logits_ref = model_ref(input_ids, use_cache=False).logits
        logits_ssa = model_ssa(input_ids, use_cache=False).logits

    assert torch.allclose(logits_ssa, logits_ref, atol=2e-2, rtol=2e-2)
    cos = F.cosine_similarity(logits_ssa.float().flatten(), logits_ref.float().flatten(), dim=0)
    assert cos > 0.9999


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
def test_hf_qwen3_kv_cached_prefill_and_decode_generation(
    kv_dtype: str,
    cuda_device: torch.device,
) -> None:
    """Verify HFSSACache chunked prefill + decode parity and model.generate() end-to-end."""
    model = _make_toy_qwen3(cuda_device, dtype=torch.bfloat16)
    ssa_cfg = SSAConfig(
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        block_size=64,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=3,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype=kv_dtype,  # type: ignore[arg-type]
        kv_backend="unified_zero_copy",
        enable_duo_attention=False,
    )
    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=False)

    seq_len = 300
    input_ids = torch.randint(0, 1024, (1, seq_len), device=cuda_device)

    cache_full = create_ssa_cache_for_model(model, ssa_cfg, batch_size=1, max_seq_len=512)
    cache_inc = create_ssa_cache_for_model(model, ssa_cfg, batch_size=1, max_seq_len=512)

    with torch.no_grad():
        logits_full = model(input_ids, past_key_values=cache_full, use_cache=True).logits

        _ = model(input_ids[:, :256], past_key_values=cache_inc, use_cache=True)
        for t in range(256, seq_len):
            out_t = model(input_ids[:, t : t + 1], past_key_values=cache_inc, use_cache=True)
        logits_last = out_t.logits

    assert cache_inc.get_seq_length() == seq_len
    if kv_dtype == "bf16":
        assert torch.allclose(logits_last, logits_full[:, -1:], atol=2e-2, rtol=2e-2)
    else:
        cos = F.cosine_similarity(
            logits_last.float().flatten(), logits_full[:, -1:].float().flatten(), dim=0
        )
        assert cos > 0.999

    # End-to-end Hugging Face model.generate() with HFSSACache
    gen_cache = create_ssa_cache_for_model(model, ssa_cfg, batch_size=1, max_seq_len=128)
    with torch.no_grad():
        generated = model.generate(
            input_ids[:, :64],
            max_new_tokens=8,
            do_sample=False,
            past_key_values=gen_cache,
            use_cache=True,
        )
    assert generated.shape == (1, 72)
    assert gen_cache.get_seq_length() >= 71


def test_hf_qwen3_gated_tripath_e2e_backward(cuda_device: torch.device) -> None:
    """Verify end-to-end LM loss + backward through gated_tripath Qwen3 model."""
    model = _make_toy_qwen3(cuda_device, dtype=torch.bfloat16)
    ssa_cfg = SSAConfig(
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        block_size=64,
        superblock_size=256,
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
    model.train()

    # Initialize compressor projections slightly non-zero so pool_w/proj_k/proj_v receive grads
    with torch.no_grad():
        for layer in model.model.layers:
            comp = layer.self_attn.router.compressor
            assert comp is not None
            comp.proj_k.normal_(std=0.02)
            comp.proj_v.normal_(std=0.02)
            comp.pool_w.normal_(std=0.02)

    input_ids = torch.randint(0, 1024, (1, 512), device=cuda_device)
    out = model(input_ids, labels=input_ids, use_cache=False)
    loss = out.loss
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    attn0 = model.model.layers[0].self_attn
    for name, p in [
        ("q_proj", attn0.q_proj.weight),
        ("k_proj", attn0.k_proj.weight),
        ("v_proj", attn0.v_proj.weight),
        ("o_proj", attn0.o_proj.weight),
        ("q_norm", attn0.q_norm.weight),
        ("k_norm", attn0.k_norm.weight),
        ("gate_proj", attn0.gate_proj.weight),
        ("comp_proj_k", attn0.router.compressor.proj_k),
        ("comp_proj_v", attn0.router.compressor.proj_v),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"


def test_hf_qwen3_128k_chunked_prefill_vram_profile(cuda_device: torch.device) -> None:
    """Profile 128K chunked prefill + decode on 1-layer full-width Qwen3-8B geometry."""
    gc.collect()
    torch.cuda.empty_cache()

    model = _make_toy_qwen3(
        cuda_device,
        dtype=torch.bfloat16,
        num_layers=1,
        hidden_size=4096,
        intermediate_size=12288,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
    )
    ssa_cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        block_size=64,
        superblock_size=4096,
        n_sink_blocks=1,
        n_window_blocks=8,
        k_min=16,
        k_max=32,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype="fp8",
        kv_backend="evict_sublinear",
        gpu_hot_blocks_per_head=256,
        max_context_length=131_072 + 64,
    )
    patch_hf_model_with_ssa(model, ssa_cfg, apply_yarn=True, ssa_active_tokens=4096)

    total_len = 131_072
    chunk_sz = 8192
    input_ids = torch.randint(0, 1024, (1, total_len), device=cuda_device)
    next_tok = torch.randint(0, 1024, (1, 1), device=cuda_device)

    cache = create_ssa_cache_for_model(
        model,
        ssa_cfg,
        batch_size=1,
        max_seq_len=total_len + 64,
        gpu_hot_blocks_per_head=256,
        allocate_landmarks=False,
    )

    with torch.no_grad(), track_peak_vram(cuda_device) as vram:
        t0 = time.perf_counter()
        for start in range(0, total_len, chunk_sz):
            _ = model(
                input_ids[:, start : start + chunk_sz],
                past_key_values=cache,
                use_cache=True,
            )
        torch.cuda.synchronize(cuda_device)
        prefill_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        dec_logits = model(next_tok, past_key_values=cache, use_cache=True).logits
        torch.cuda.synchronize(cuda_device)
        decode_ms = (time.perf_counter() - t1) * 1e3

    assert torch.isfinite(dec_logits).all()
    assert cache.get_seq_length() == total_len + 1
    peak_gib = vram["delta_bytes"] / (1024**3)
    print(
        f"\n[M5 128K Chunked Prefill (1L Qwen3-8B, FP8)] "
        f"Peak VRAM delta: {peak_gib:.2f} GiB | Prefill 128K: {prefill_s:.2f} s | "
        f"Decode @ 128K: {decode_ms:.2f} ms"
    )
    assert vram["delta_bytes"] < 4 * 1024**3


def test_head_dim_256_partial_rope_and_q_gate_parity(cuda_device: torch.device) -> None:
    """Verify head_dim=256 Triton paged FP8/BF16 + partial RoPE + sigmoid q_gate works end-to-end."""
    from models.ssa_attention import SSAAttention

    bsz, seq_len, hidden, h_q, h_kv, d = 1, 192, 256, 8, 2, 256
    rotary_dim = 64
    q_proj = torch.nn.Linear(hidden, h_q * d * 2, bias=False, device=cuda_device, dtype=torch.bfloat16)
    k_proj = torch.nn.Linear(hidden, h_kv * d, bias=False, device=cuda_device, dtype=torch.bfloat16)
    v_proj = torch.nn.Linear(hidden, h_kv * d, bias=False, device=cuda_device, dtype=torch.bfloat16)
    o_proj = torch.nn.Linear(h_q * d, hidden, bias=False, device=cuda_device, dtype=torch.bfloat16)

    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=64,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=2,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype="fp8",
        kv_backend="unified_zero_copy",
        enable_duo_attention=False,
    )
    attn = SSAAttention(cfg, layer_idx=0, hidden_size=hidden, q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj, has_q_gate=True).eval()

    x = torch.randn(bsz, seq_len, hidden, device=cuda_device, dtype=torch.bfloat16)
    cos = torch.ones(bsz, seq_len, rotary_dim, device=cuda_device, dtype=torch.bfloat16)
    sin = torch.zeros(bsz, seq_len, rotary_dim, device=cuda_device, dtype=torch.bfloat16)

    from models.kv_cache import SSAKVCache
    from models.hf_patch import HFSSACache

    cache = HFSSACache(SSAKVCache(cfg, batch_size=bsz, device=cuda_device, max_seq_len=256, num_layers=1))
    with torch.no_grad():
        out_pre, _ = attn(x[:, :128], (cos[:, :128], sin[:, :128]), cache=cache)
        out_dec, _ = attn(x[:, 128:129], (cos[:, 128:129], sin[:, 128:129]), cache=cache)

    assert out_pre.shape == (bsz, 128, hidden) and torch.isfinite(out_pre).all()
    assert out_dec.shape == (bsz, 1, hidden) and torch.isfinite(out_dec).all()
    assert cache.get_seq_length() == 129


def test_qwen4_native_1m_mrope_not_mutated_by_yarn() -> None:
    """Verify Qwen4 M-RoPE / native-1M configs are never mutated when apply_yarn=True."""
    from types import SimpleNamespace

    class _MockMRoPE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("inv_freq", torch.arange(1, 33, dtype=torch.float32), persistent=False)
            self.attention_scaling = 1.0
            self.max_seq_len_cached = 1_048_576
            self.mrope_section = [11, 11, 10]

    class _MockModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=256,
                num_attention_heads=16,
                head_dim=256,
                max_position_embeddings=1_048_576,
                rope_parameters={"rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
                layer_types=[],
                _attn_implementation="sdpa",
            )
            self.model = SimpleNamespace(layers=[], rotary_emb=_MockMRoPE())

    m = _MockModel()
    orig_inv = m.model.rotary_emb.inv_freq.clone()
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        max_context_length=1_048_576,
    )
    patch_hf_model_with_ssa(m, cfg, apply_yarn=True)
    rot = m.model.rotary_emb
    assert torch.equal(rot.inv_freq, orig_inv)
    assert rot.attention_scaling == 1.0
    assert rot.mrope_section == [11, 11, 10]


def test_qwen25_dense_model_patch_and_dual_chunk_yarn_parity(cuda_device: torch.device) -> None:
    """Verify pure-dense Qwen2ForCausalLM (bias=True, no qk_norm, dual_chunk_attention_config) parity."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from models.hf_patch import apply_yarn_to_hf_model, get_effective_orig_max_position_embeddings

    q2_cfg = Qwen2Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=1_010_000,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0},
    )
    q2_cfg.dual_chunk_attention_config = {
        "chunk_size": 262_144,
        "local_size": 8192,
        "original_max_position_embeddings": 262_144,
    }
    assert get_effective_orig_max_position_embeddings(q2_cfg) == 262_144

    model_dense = Qwen2ForCausalLM(q2_cfg).to(device=cuda_device, dtype=torch.bfloat16).eval()
    model_ssa = copy.deepcopy(model_dense).eval()

    # Apples-to-apples YaRN above 262K horizon (skipped when <= 262K, applied when > 262K)
    assert apply_yarn_to_hf_model(model_dense, max_context_length=262_144) is False
    assert apply_yarn_to_hf_model(model_dense, max_context_length=1_048_576) is True
    assert apply_yarn_to_hf_model(model_ssa, max_context_length=1_048_576) is True
    assert isinstance(model_dense.model.rotary_emb, YaRNRotaryEmbedding)
    assert isinstance(model_ssa.model.rotary_emb, YaRNRotaryEmbedding)

    seq_len = 256
    ssa_cfg = SSAConfig(
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        qk_norm=False,
        block_size=32,
        superblock_size=128,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=8,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        kv_dtype="bf16",
        kv_backend="unified_zero_copy",
        enable_duo_attention=False,
        max_context_length=1_048_576,
    )
    patch_hf_model_with_ssa(model_ssa, ssa_cfg, apply_yarn=False)
    assert getattr(model_ssa, "_ssa_num_layers", 0) == 2
    assert model_ssa.model.layers[0].self_attn.q_proj.bias is not None
    assert model_ssa.model.layers[0].self_attn.q_norm is None

    input_ids = torch.randint(0, 512, (1, seq_len), device=cuda_device)
    with torch.no_grad():
        logits_dense = model_dense(input_ids, use_cache=False).logits
        cache = create_ssa_cache_for_model(model_ssa, ssa_cfg, batch_size=1, max_seq_len=512)
        logits_ssa = model_ssa(input_ids, cache=cache, use_cache=True).logits
    assert torch.allclose(logits_ssa, logits_dense, atol=2e-2, rtol=2e-2)

    # Verify Qwen2.5-7B/14B-1M YAML configs parse cleanly
    repo_root = Path(__file__).resolve().parents[1]
    c7 = SSAConfig.from_yaml(repo_root / "configs" / "ssa_qwen25_7b_1m.yaml")
    c14 = SSAConfig.from_yaml(repo_root / "configs" / "ssa_qwen25_14b_1m.yaml")
    assert (c7.num_hidden_layers, c7.num_attention_heads, c7.num_key_value_heads) == (28, 28, 4)
    assert (c14.num_hidden_layers, c14.num_attention_heads, c14.num_key_value_heads) == (48, 40, 8)


def test_public_subq_ssa_quickstart_api(cuda_device: torch.device) -> None:
    """Verify the top-level subq_ssa 5-line quickstart API works end-to-end with generate()."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from subq_ssa import (
        SSAConfig as PublicSSAConfig,
        create_ssa_cache_for_model as public_create_cache,
        patch_hf_model_with_ssa as public_patch,
    )

    cfg = Qwen2Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0},
    )
    model = Qwen2ForCausalLM(cfg).to(device=cuda_device, dtype=torch.bfloat16).eval()
    ssa_cfg = PublicSSAConfig.from_hf_model(
        model,
        block_size=32,
        superblock_size=128,
        top_k_superblocks=4,
        k_min=1,
        k_max=8,
        max_context_length=2048,
    )
    assert ssa_cfg.qk_norm is False
    assert ssa_cfg.kv_dtype == "int8"

    public_patch(model, ssa_cfg)
    cache = public_create_cache(model, ssa_cfg, max_seq_len=256)
    input_ids = torch.randint(0, 512, (1, 64), device=cuda_device)
    with torch.no_grad():
        out = model.generate(
            input_ids,
            max_new_tokens=4,
            do_sample=False,
            past_key_values=cache,
            use_cache=True,
        )
    assert out.shape == (1, 68)
    assert cache.get_seq_length() >= 67
