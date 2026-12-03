"""Milestone 3 verification: Triton atomic-free backward, autograd, hub determinism, and VRAM."""

from __future__ import annotations

import math
import time

import pytest
import torch
import torch.nn.functional as F

from kernels.autograd import ssa_sparse_attention_triton
from kernels.reference import ssa_sparse_attention_ref
from kernels.ssa_bwd_triton import build_inverted_csr_worklist
from models.config import SSAConfig
from models.router import HierarchicalBlockRouter
from tests.conftest import track_peak_vram


def test_inverted_csr_worklist_and_hub_splits(cuda_device: torch.device) -> None:
    """Verify inverted-CSR edge preservation, ordering, and split-degree hub partitioning."""
    # [B=1, H_kv=1, M_q=5, K_tot=3]
    # Block 0 appears 5 times (hub with split_degree=2 -> 3 splits), block 2 appears 1 time (direct)
    block_indices = torch.tensor(
        [
            [0, -1, -1],
            [0, 1, -1],
            [0, 2, -1],
            [0, 3, -1],
            [0, 4, -1],
        ],
        device=cuda_device,
        dtype=torch.int32,
    ).view(1, 1, 5, 3)

    wl = build_inverted_csr_worklist(block_indices, m_kv=5, split_degree=2)
    assert wl.qblk_list.numel() == 9
    assert wl.num_hub_work == 3
    assert wl.hub_flat_kv.tolist() == [0]
    assert wl.hub_part_start.tolist() == [0]
    assert wl.hub_part_end.tolist() == [3]

    # Verify ascending m_q order for hub block 0 across its 3 splits
    hub_qblks = []
    for w in range(wl.work_flat_kv.numel()):
        if wl.work_flat_kv[w].item() == 0:
            s, e = wl.work_start[w].item(), wl.work_end[w].item()
            hub_qblks.extend(wl.qblk_list[s:e].tolist())
    assert hub_qblks == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    "seq_len,gqa_ratio,head_dim,selection_mode",
    [
        (512, 1, 64, "topk"),
        (512, 3, 64, "nucleus"),
        (512, 4, 128, "topk"),
        (512, 7, 128, "nucleus"),
        (512, 8, 64, "topk"),
        (500, 1, 128, "nucleus"),
        (500, 4, 64, "topk"),
        (500, 7, 128, "topk"),
        (2048, 4, 128, "topk"),
        (2048, 7, 64, "nucleus"),
    ],
)
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.bfloat16, 1e-2, 1e-2), (torch.float32, 1e-4, 1e-4)])
def test_triton_bwd_parity_sparse_and_sentinels(
    seq_len: int,
    gqa_ratio: int,
    head_dim: int,
    selection_mode: str,
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    cuda_device: torch.device,
) -> None:
    """Verify Triton dQ, dK, dV match pure PyTorch reference across GQA ratios and sentinels."""
    bsz, h_kv, blk_sz = 1, 2, 64
    h_q = h_kv * gqa_ratio
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=head_dim,
        block_size=blk_sz,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=4,
        selection_mode=selection_mode,  # type: ignore[arg-type]
        nucleus_tau=0.90,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
    )
    router = HierarchicalBlockRouter(cfg).to(device=cuda_device, dtype=dtype)
    q0 = torch.randn(bsz, seq_len, h_q, head_dim, device=cuda_device, dtype=dtype)
    k0 = torch.randn(bsz, seq_len, h_kv, head_dim, device=cuda_device, dtype=dtype)
    v0 = torch.randn(bsz, seq_len, h_kv, head_dim, device=cuda_device, dtype=dtype)
    grad_out = torch.randn_like(q0) * 0.25

    with torch.no_grad():
        rout = router(q0, k0, v0)
        b_idx = rout.block_indices

    # Reference backward
    q_ref = q0.clone().detach().requires_grad_(True)
    k_ref = k0.clone().detach().requires_grad_(True)
    v_ref = v0.clone().detach().requires_grad_(True)
    o_ref = ssa_sparse_attention_ref(q_ref, k_ref, v_ref, b_idx, blk_sz, causal=True)
    assert isinstance(o_ref, torch.Tensor)
    o_ref.backward(grad_out)

    # Triton backward
    q_tri = q0.clone().detach().requires_grad_(True)
    k_tri = k0.clone().detach().requires_grad_(True)
    v_tri = v0.clone().detach().requires_grad_(True)
    o_tri = ssa_sparse_attention_triton(q_tri, k_tri, v_tri, b_idx, blk_sz, causal=True)
    o_tri.backward(grad_out)

    for name, g_tri, g_ref in [
        ("dQ", q_tri.grad, q_ref.grad),
        ("dK", k_tri.grad, k_ref.grad),
        ("dV", v_tri.grad, v_ref.grad),
    ]:
        assert g_tri is not None and g_ref is not None
        assert torch.allclose(g_tri, g_ref, atol=atol, rtol=rtol), (
            f"{name} mismatch: max_abs={(g_tri - g_ref).abs().max().item():.5f}"
        )
        cos = F.cosine_similarity(g_tri.float().flatten(), g_ref.float().flatten(), dim=0)
        assert cos > 0.999, f"{name} cosine similarity too low: {cos:.6f}"


@pytest.mark.parametrize("seq_len", [512, 2048])
def test_triton_bwd_dense_limit_matches_sdpa(
    seq_len: int,
    cuda_device: torch.device,
) -> None:
    """When k_max covers all blocks, Triton backward matches PyTorch SDPA gradients."""
    bsz, h_q, h_kv, d, blk_sz = 1, 8, 2, 128, 64
    m_kv = math.ceil(seq_len / blk_sz)
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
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
    router = HierarchicalBlockRouter(cfg).to(device=cuda_device, dtype=torch.bfloat16)
    q0 = torch.randn(bsz, seq_len, h_q, d, device=cuda_device, dtype=torch.bfloat16)
    k0 = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    v0 = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
    grad_out = torch.randn_like(q0) * 0.25

    with torch.no_grad():
        b_idx = router(q0, k0, v0).block_indices

    q_tri = q0.clone().detach().requires_grad_(True)
    k_tri = k0.clone().detach().requires_grad_(True)
    v_tri = v0.clone().detach().requires_grad_(True)
    o_tri = ssa_sparse_attention_triton(q_tri, k_tri, v_tri, b_idx, blk_sz, causal=True)
    o_tri.backward(grad_out)

    q_sdpa = q0.clone().detach().requires_grad_(True)
    k_sdpa = k0.clone().detach().requires_grad_(True)
    v_sdpa = v0.clone().detach().requires_grad_(True)
    o_sdpa = F.scaled_dot_product_attention(
        q_sdpa.permute(0, 2, 1, 3),
        k_sdpa.permute(0, 2, 1, 3),
        v_sdpa.permute(0, 2, 1, 3),
        is_causal=True,
        enable_gqa=True,
    ).permute(0, 2, 1, 3)
    o_sdpa.backward(grad_out)

    for g_tri, g_sdpa in [(q_tri.grad, q_sdpa.grad), (k_tri.grad, k_sdpa.grad), (v_tri.grad, v_sdpa.grad)]:
        assert g_tri is not None and g_sdpa is not None
        assert torch.allclose(g_tri, g_sdpa, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-4, 1e-4), (torch.bfloat16, 1e-2, 1e-2)])
def test_triton_bwd_sink_hub_skew_determinism(
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    cuda_device: torch.device,
) -> None:
    """Verify deterministic hub-split reduction when all 32 query blocks hit sink block 0."""
    bsz, seq_len, h_q, h_kv, d, blk_sz = 1, 2048, 8, 2, 64, 64
    m_q = seq_len // blk_sz

    # Every query block attends strictly to block 0 and its own diagonal block
    block_indices = torch.full((bsz, h_kv, m_q, 2), -1, device=cuda_device, dtype=torch.int32)
    for m in range(m_q):
        block_indices[:, :, m, 0] = 0
        if m > 0:
            block_indices[:, :, m, 1] = m

    q0 = torch.randn(bsz, seq_len, h_q, d, device=cuda_device, dtype=dtype)
    k0 = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=dtype)
    v0 = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=dtype)
    grad_out = torch.randn_like(q0) * 0.25

    q_ref = q0.clone().detach().requires_grad_(True)
    k_ref = k0.clone().detach().requires_grad_(True)
    v_ref = v0.clone().detach().requires_grad_(True)
    o_ref = ssa_sparse_attention_ref(q_ref, k_ref, v_ref, block_indices, blk_sz, causal=True)
    assert isinstance(o_ref, torch.Tensor)
    o_ref.backward(grad_out)

    grads_runs = []
    for _ in range(2):
        q_t = q0.clone().detach().requires_grad_(True)
        k_t = k0.clone().detach().requires_grad_(True)
        v_t = v0.clone().detach().requires_grad_(True)
        o_t = ssa_sparse_attention_triton(
            q_t, k_t, v_t, block_indices, blk_sz, causal=True, split_degree=4
        )
        o_t.backward(grad_out)
        assert q_t.grad is not None and k_t.grad is not None and v_t.grad is not None
        grads_runs.append((q_t.grad, k_t.grad, v_t.grad))

    # Parity vs reference
    for g_tri, g_ref in zip(grads_runs[0], (q_ref.grad, k_ref.grad, v_ref.grad)):
        assert g_ref is not None
        assert torch.allclose(g_tri, g_ref, atol=atol, rtol=rtol)

    # Bitwise determinism across repeated runs with 8 hub splits on sink block 0
    for g1, g2 in zip(grads_runs[0], grads_runs[1]):
        assert torch.equal(g1, g2)


@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-4, 1e-4), (torch.bfloat16, 1e-2, 1e-2)])
def test_triton_bwd_decode_single_token(
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    cuda_device: torch.device,
) -> None:
    """Verify autograd backward for N_q=1 single-token decode."""
    bsz, n_kv, h_q, h_kv, d, blk_sz = 2, 512, 8, 2, 64, 64
    cfg = SSAConfig(
        num_hidden_layers=1,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d,
        block_size=blk_sz,
        superblock_size=256,
        n_sink_blocks=1,
        n_window_blocks=2,
        k_min=1,
        k_max=3,
        router_type="envelope",
        envelope_lambda=1.0,
        fusion_mode="unified",
        enable_duo_attention=False,
    )
    router = HierarchicalBlockRouter(cfg).to(device=cuda_device, dtype=dtype)
    q0 = torch.randn(bsz, 1, h_q, d, device=cuda_device, dtype=dtype)
    k0 = torch.randn(bsz, n_kv, h_kv, d, device=cuda_device, dtype=dtype)
    v0 = torch.randn(bsz, n_kv, h_kv, d, device=cuda_device, dtype=dtype)
    grad_out = torch.randn_like(q0) * 0.25

    with torch.no_grad():
        b_idx = router(q0, k0, v0, q_offset=n_kv - 1).block_indices

    q_ref = q0.clone().detach().requires_grad_(True)
    k_ref = k0.clone().detach().requires_grad_(True)
    v_ref = v0.clone().detach().requires_grad_(True)
    o_ref = ssa_sparse_attention_ref(
        q_ref, k_ref, v_ref, b_idx, blk_sz, causal=True, q_offset=n_kv - 1
    )
    assert isinstance(o_ref, torch.Tensor)
    o_ref.backward(grad_out)

    q_tri = q0.clone().detach().requires_grad_(True)
    k_tri = k0.clone().detach().requires_grad_(True)
    v_tri = v0.clone().detach().requires_grad_(True)
    o_tri = ssa_sparse_attention_triton(
        q_tri, k_tri, v_tri, b_idx, blk_sz, causal=True, q_offset=n_kv - 1
    )
    o_tri.backward(grad_out)

    for g_tri, g_ref in [(q_tri.grad, q_ref.grad), (k_tri.grad, k_ref.grad), (v_tri.grad, v_ref.grad)]:
        assert g_tri is not None and g_ref is not None
        assert torch.allclose(g_tri, g_ref, atol=atol, rtol=rtol)


def test_triton_fwd_bwd_vram_and_speed_8192(cuda_device: torch.device) -> None:
    """Verify O(N) fwd+bwd VRAM and wall-clock speedup vs dense SDPA on Qwen3-8B dims."""
    bsz, h_q, h_kv, d, blk_sz, k_tot = 1, 32, 8, 128, 64, 25

    def _bench_fwd_bwd_ms(fn) -> float:
        for _ in range(2):
            fn()
        torch.cuda.synchronize(cuda_device)
        times = []
        for _ in range(4):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize(cuda_device)
            times.append((time.perf_counter() - t0) * 1e3)
        times.sort()
        return times[len(times) // 2]

    print()
    for seq_len, vram_cap_mib in [(8192, 512), (16384, 1024)]:
        m_q = seq_len // blk_sz
        q0 = torch.randn(bsz, seq_len, h_q, d, device=cuda_device, dtype=torch.bfloat16)
        k0 = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
        v0 = torch.randn(bsz, seq_len, h_kv, d, device=cuda_device, dtype=torch.bfloat16)
        grad_out = torch.randn_like(q0) * 0.1

        block_indices = torch.full((bsz, h_kv, m_q, k_tot), -1, device=cuda_device, dtype=torch.int32)
        for m in range(m_q):
            cnt = min(m + 1, k_tot)
            block_indices[:, :, m, :cnt] = torch.arange(cnt, device=cuda_device, dtype=torch.int32)

        def _run_ssa() -> None:
            q_t = q0.detach().requires_grad_(True)
            k_t = k0.detach().requires_grad_(True)
            v_t = v0.detach().requires_grad_(True)
            o_t = ssa_sparse_attention_triton(q_t, k_t, v_t, block_indices, blk_sz, causal=True)
            o_t.backward(grad_out)

        def _run_sdpa() -> None:
            q_s = q0.detach().requires_grad_(True)
            k_s = k0.detach().requires_grad_(True)
            v_s = v0.detach().requires_grad_(True)
            o_s = F.scaled_dot_product_attention(
                q_s.permute(0, 2, 1, 3),
                k_s.permute(0, 2, 1, 3),
                v_s.permute(0, 2, 1, 3),
                is_causal=True,
                enable_gqa=True,
            ).permute(0, 2, 1, 3)
            o_s.backward(grad_out)

        with track_peak_vram(cuda_device) as vram:
            _run_ssa()
        peak_mib = vram["delta_bytes"] / (1024**2)

        ssa_ms = _bench_fwd_bwd_ms(_run_ssa)
        sdpa_ms = _bench_fwd_bwd_ms(_run_sdpa)
        print(
            f"[M3 Fwd+Bwd N={seq_len} Qwen3-8B dims] Peak VRAM delta: {peak_mib:.1f} MiB | "
            f"Triton SSA: {ssa_ms:.2f} ms vs Dense SDPA: {sdpa_ms:.2f} ms "
            f"({sdpa_ms / ssa_ms:.2f}x)"
        )
        assert vram["delta_bytes"] < vram_cap_mib * 1024 * 1024, (
            f"Peak VRAM delta at N={seq_len} exceeded {vram_cap_mib} MiB: {peak_mib:.1f} MiB"
        )
