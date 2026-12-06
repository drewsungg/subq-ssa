"""Generate publication-grade H100 benchmark plots from primary JSONL logs."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TIER1_JSONL = REPO_ROOT / "docs" / "results" / "h100_tier1_7b.jsonl"
TIER2_JSONL = REPO_ROOT / "docs" / "results" / "h100_tier2_14b.jsonl"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"

COLORS = {
    "dense_fa2": "#D95F59",
    "ssa_int8": "#0E7C7B",
    "ssa_bf16": "#E69F00",
    "oom": "#B91C1C",
    "grid": "#E5E7EB",
    "text": "#111827",
    "muted": "#4B5563",
}

CTX_LABELS = {
    32768: "32K",
    131072: "128K",
    262144: "256K",
    524288: "512K",
    1048576: "1M",
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D1D5DB",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "figure.titlesize": 15,
            "figure.titleweight": "bold",
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _group_rows(
    rows: list[dict[str, Any]],
    ctx: int,
    mode: str,
    *,
    tasks: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    return [
        r
        for r in rows
        if r["context_length"] == ctx
        and r["mode"] == mode
        and (tasks is None or r["task"] in tasks)
    ]


def plot_h100_scaling(tier1: list[dict[str, Any]], tier2: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), constrained_layout=True)
    fig.suptitle("Open-SSA on 1× NVIDIA H100 80GB: Latency & Memory Scaling", y=1.02)

    # ---- Panel A: 7B Prefill TTFT (32K -> 1M) ----
    ax = axes[0, 0]
    _clean_axes(ax)
    ctxs_7b = [32768, 131072, 262144, 524288, 1048576]
    x_7b = np.arange(len(ctxs_7b))

    for mode, label, marker, ls in [
        ("dense_fa2", "Dense FlashAttention-2", "o", "-"),
        ("ssa_bf16", "Open-SSA BF16 (Pure GPU)", "s", "--"),
        ("ssa_int8", "Open-SSA INT8 (Pure GPU)", "D", "-"),
    ]:
        xs, ys = [], []
        for i, ctx in enumerate(ctxs_7b):
            ok = [r["prefill_s"] for r in _group_rows(tier1, ctx, mode) if r["status"] == "ok"]
            if ok:
                xs.append(i)
                ys.append(median(ok))
        ax.plot(xs, ys, marker=marker, linestyle=ls, linewidth=2.4, markersize=7, color=COLORS[mode], label=label)

    # Mark ssa_bf16 OOM at 1M
    ax.scatter([4], [75.0], marker="X", s=110, color=COLORS["ssa_bf16"], zorder=5)
    ax.annotate("SSA-BF16: OOM\n(>80 GiB)", xy=(4, 75), xytext=(3.15, 210),
                fontsize=8.5, color="#92400E", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLORS["ssa_bf16"], lw=1.1))

    # Annotate speedups at 524K and 1M
    dense_524 = median(r["prefill_s"] for r in _group_rows(tier1, 524288, "dense_fa2") if r["status"] == "ok")
    int8_524 = median(r["prefill_s"] for r in _group_rows(tier1, 524288, "ssa_int8") if r["status"] == "ok")
    dense_1m = median(r["prefill_s"] for r in _group_rows(tier1, 1048576, "dense_fa2") if r["status"] == "ok")
    int8_1m = median(r["prefill_s"] for r in _group_rows(tier1, 1048576, "ssa_int8") if r["status"] == "ok")

    ax.annotate(f"{dense_524 / int8_524:.1f}× faster\n({int8_524:.1f}s vs {dense_524:.0f}s)",
                xy=(3, int8_524), xytext=(2.15, 320),
                fontsize=9, fontweight="bold", color=COLORS["ssa_int8"],
                bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=COLORS["ssa_int8"], lw=0.9),
                arrowprops=dict(arrowstyle="->", color=COLORS["ssa_int8"], lw=1.2))
    ax.annotate(f"{dense_1m / int8_1m:.1f}× faster\n({int8_1m:.1f}s vs {dense_1m:.0f}s)",
                xy=(4, int8_1m), xytext=(2.9, 495),
                fontsize=9.5, fontweight="bold", color=COLORS["ssa_int8"],
                bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec=COLORS["ssa_int8"], lw=1.1),
                arrowprops=dict(arrowstyle="->", color=COLORS["ssa_int8"], lw=1.3))

    ax.set_title("(A) Qwen2.5-7B-Instruct-1M: Prefill TTFT (Median)")
    ax.set_xticks(x_7b, [CTX_LABELS[c] for c in ctxs_7b])
    ax.set_ylabel("Prefill TTFT (seconds, lower is better)")
    ax.set_ylim(-20, 740)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    # ---- Panel B: 7B Peak VRAM (32K -> 1M) ----
    ax = axes[0, 1]
    _clean_axes(ax)
    w = 0.26
    for offset, mode, label in [
        (-w, "dense_fa2", "Dense FA2"),
        (0.0, "ssa_bf16", "Open-SSA BF16"),
        (w, "ssa_int8", "Open-SSA INT8"),
    ]:
        vals = []
        for i, ctx in enumerate(ctxs_7b):
            ok = [r["total_peak_alloc_gib"] for r in _group_rows(tier1, ctx, mode) if r["status"] == "ok"]
            vals.append(max(ok) if ok else 0.0)
        bars = ax.bar(x_7b + offset, vals, width=w, color=COLORS[mode], label=label, edgecolor="white", linewidth=0.6)
        if mode == "ssa_bf16":
            # Draw OOM indicator at 1M
            ax.bar([4 + offset], [80.0], width=w, facecolor="none", edgecolor=COLORS["oom"], hatch="///", linewidth=1.3)
            ax.text(4 + offset, 81.2, "OOM", ha="center", va="bottom", fontsize=8, fontweight="bold", color=COLORS["oom"])
        if mode in ("dense_fa2", "ssa_int8"):
            for i, v in enumerate(vals):
                if i in (3, 4):
                    ax.text(i + offset, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=COLORS[mode])

    ax.axhline(80.0, color=COLORS["oom"], linestyle="--", linewidth=1.3, label="80 GB H100 HBM3 Limit")
    ax.annotate("-16.4 GiB @ 1M\n(fits 80GB w/ 24 GiB spare)",
                xy=(4 + w, 55.1), xytext=(1.75, 62.0),
                fontsize=8.8, fontweight="bold", color=COLORS["ssa_int8"],
                bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=COLORS["ssa_int8"], lw=0.9),
                arrowprops=dict(arrowstyle="->", color=COLORS["ssa_int8"], lw=1.2, connectionstyle="arc3,rad=-0.15"))
    ax.set_title("(B) Qwen2.5-7B-Instruct-1M: Peak Allocated VRAM")
    ax.set_xticks(x_7b, [CTX_LABELS[c] for c in ctxs_7b])
    ax.set_ylabel("Peak VRAM (GiB)")
    ax.set_ylim(0, 92)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=2)

    # ---- Panel C: 14B Prefill TTFT (262K -> 1M) ----
    ax = axes[1, 0]
    _clean_axes(ax)
    ctxs_14b = [262144, 524288, 1048576]
    x_14b = np.arange(len(ctxs_14b))

    dense_14b_262 = median(r["prefill_s"] for r in _group_rows(tier2, 262144, "dense_fa2") if r["status"] == "ok")
    int8_14b_vals = [
        median(r["prefill_s"] for r in _group_rows(tier2, c, "ssa_int8") if r["status"] == "ok")
        for c in ctxs_14b
    ]

    ax.plot([0], [dense_14b_262], marker="o", markersize=9, color=COLORS["dense_fa2"], linewidth=2.4, label="Dense FA2 (Pure GPU)")
    ax.scatter([1, 2], [485, 485], marker="X", s=150, color=COLORS["oom"], zorder=6, label="Dense FA2: CUDA OOM")
    for idx_oom in (1, 2):
        ax.text(idx_oom, 458, "Dense FA2: OOM\n(>80 GiB H100)", ha="center", va="top", fontsize=8.8, fontweight="bold", color=COLORS["oom"],
                bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=COLORS["oom"], lw=0.9))

    ax.plot(x_14b, int8_14b_vals, marker="D", markersize=8, color=COLORS["ssa_int8"], linewidth=2.5, label="Open-SSA INT8 (Auto: GPU -> CPU Offload)")
    ax.scatter([0], [int8_14b_vals[0]], s=110, color=COLORS["ssa_int8"], zorder=7)
    ax.annotate(f"4.2× faster (Pure GPU)\n{int8_14b_vals[0]:.1f}s vs {dense_14b_262:.1f}s",
                xy=(0, int8_14b_vals[0]), xytext=(0.08, 225),
                fontsize=8.8, fontweight="bold", color=COLORS["ssa_int8"],
                bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=COLORS["ssa_int8"], lw=0.9),
                arrowprops=dict(arrowstyle="->", color=COLORS["ssa_int8"], lw=1.2))
    ax.text(1.05, int8_14b_vals[1] - 26, f"{int8_14b_vals[1]:.1f}s\n(CPU Offload)", ha="center", va="top", fontsize=8.6, fontweight="bold", color=COLORS["ssa_int8"])
    ax.text(1.98, int8_14b_vals[2] - 45, f"{int8_14b_vals[2]:.1f}s\n(CPU Offload, 1M)", ha="center", va="top", fontsize=8.6, fontweight="bold", color=COLORS["ssa_int8"])

    ax.set_title("(C) Qwen2.5-14B-Instruct-1M: Prefill TTFT & Dense OOM Wall")
    ax.set_xticks(x_14b, [CTX_LABELS[c] for c in ctxs_14b])
    ax.set_ylabel("Prefill TTFT (seconds)")
    ax.set_xlim(-0.3, 2.38)
    ax.set_ylim(-25, 620)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    # ---- Panel D: 14B Peak VRAM (262K -> 1M) ----
    ax = axes[1, 1]
    _clean_axes(ax)
    w14 = 0.34
    dense_vram_262 = max(r["total_peak_alloc_gib"] for r in _group_rows(tier2, 262144, "dense_fa2") if r["status"] == "ok")
    int8_vram = [
        max(r["total_peak_alloc_gib"] for r in _group_rows(tier2, c, "ssa_int8") if r["status"] == "ok")
        for c in ctxs_14b
    ]

    ax.bar([0 - w14 / 2], [dense_vram_262], width=w14, color=COLORS["dense_fa2"], edgecolor="white", label="Dense FA2")
    ax.text(0 - w14 / 2, dense_vram_262 - 4.5, f"{dense_vram_262:.1f}", ha="center", va="top", fontsize=9, fontweight="bold", color="white")

    for idx_oom in (1, 2):
        ax.bar([idx_oom - w14 / 2], [80.0], width=w14, facecolor="#FEE2E2", edgecolor=COLORS["oom"], hatch="///", linewidth=1.3,
               label="Dense FA2 OOM (>80 GiB)" if idx_oom == 1 else None)
        ax.text(idx_oom - w14 / 2, 81.5, "OOM", ha="center", va="bottom", fontsize=9, fontweight="bold", color=COLORS["oom"])

    ax.bar(x_14b + w14 / 2, int8_vram, width=w14, color=COLORS["ssa_int8"], edgecolor="white", label="Open-SSA INT8")
    tiers = ["Pure GPU", "CPU Offload", "CPU Offload"]
    for i, (v, t) in enumerate(zip(int8_vram, tiers)):
        ax.text(i + w14 / 2, v - 4.0, f"{v:.1f} GiB\n({t})", ha="center", va="top", fontsize=8.0, fontweight="bold", color="white")

    ax.axhline(80.0, color=COLORS["oom"], linestyle="--", linewidth=1.3, label="80 GB H100 HBM3 Limit")
    ax.set_title("(D) Qwen2.5-14B-Instruct-1M: Peak Allocated VRAM")
    ax.set_xticks(x_14b, [CTX_LABELS[c] for c in ctxs_14b])
    ax.set_ylabel("Peak VRAM (GiB)")
    ax.set_ylim(0, 96)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_summary(tier1: list[dict[str, Any]], tier2: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)
    fig.suptitle("Open-SSA Long-Context Retrieval & Reasoning Accuracy (Zero Fine-Tuning)", y=1.03)

    ret_tasks = ("multi_niah", "ruler_vt", "ruler_multihop_qa", "repo_qa")

    # ---- Panel A: 7B 4-task average accuracy (32K -> 1M) ----
    ax = axes[0]
    _clean_axes(ax)
    ctxs_7b = [32768, 131072, 262144, 524288, 1048576]
    x_7b = np.arange(len(ctxs_7b))
    w = 0.34

    dense_7b = [mean(r["accuracy"] * 100 for r in _group_rows(tier1, c, "dense_fa2", tasks=ret_tasks)) for c in ctxs_7b]
    int8_7b = [mean(r["accuracy"] * 100 for r in _group_rows(tier1, c, "ssa_int8", tasks=ret_tasks)) for c in ctxs_7b]

    ax.bar(x_7b - w / 2, dense_7b, width=w, color=COLORS["dense_fa2"], label="Dense FA2")
    ax.bar(x_7b + w / 2, int8_7b, width=w, color=COLORS["ssa_int8"], label="Open-SSA INT8 (k_max=64)")

    for i, (d, s) in enumerate(zip(dense_7b, int8_7b)):
        ax.text(i - w / 2 - 0.02, d + 1.5, f"{d:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COLORS["dense_fa2"])
        ax.text(i + w / 2 + 0.02, s + 1.5, f"{s:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COLORS["ssa_int8"])

    ax.annotate("+18.8 pts vs Dense FA2 @ 524K\n(Dense 0% on Multi-Hop QA vs SSA 100%)",
                xy=(3 + w / 2, int8_7b[3]), xytext=(1.45, 102.0),
                fontsize=8.6, fontweight="bold", color=COLORS["ssa_int8"],
                bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=COLORS["ssa_int8"], lw=0.9),
                arrowprops=dict(arrowstyle="->", color=COLORS["ssa_int8"], lw=1.2))

    ax.set_title("(A) Qwen2.5-7B-Instruct-1M (4-Task Avg)", fontsize=11.5)
    ax.set_xticks(x_7b, [CTX_LABELS[c] for c in ctxs_7b])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 122)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)

    # ---- Panel B: 14B 4-task average accuracy (262K -> 1M) ----
    ax = axes[1]
    _clean_axes(ax)
    ctxs_14b = [262144, 524288, 1048576]
    x_14b = np.arange(len(ctxs_14b))

    dense_14b_262 = mean(r["accuracy"] * 100 for r in _group_rows(tier2, 262144, "dense_fa2", tasks=ret_tasks))
    int8_14b = [mean(r["accuracy"] * 100 for r in _group_rows(tier2, c, "ssa_int8", tasks=ret_tasks)) for c in ctxs_14b]

    ax.bar([0 - w / 2], [dense_14b_262], width=w, color=COLORS["dense_fa2"], label="Dense FA2")
    ax.text(0 - w / 2, dense_14b_262 + 1.5, f"{dense_14b_262:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=COLORS["dense_fa2"])

    for idx_oom in (1, 2):
        ax.bar([idx_oom - w / 2], [82.0], width=w, facecolor="#FEE2E2", edgecolor=COLORS["oom"], hatch="///", linewidth=1.2,
               label="Dense FA2 OOM (>80 GiB)" if idx_oom == 1 else None)
        ax.text(idx_oom - w / 2, 41.0, "OOM", ha="center", va="center", fontsize=9.5, fontweight="bold", color=COLORS["oom"],
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS["oom"], lw=0.8))

    ax.bar(x_14b + w / 2, int8_14b, width=w, color=COLORS["ssa_int8"], label="Open-SSA INT8 (k_max=64)")
    for i, s in enumerate(int8_14b):
        ax.text(i + w / 2, s + 1.5, f"{s:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=COLORS["ssa_int8"])

    ax.annotate("14B @ 1,048,576 (CPU Offload):\n100% Multi-NIAH · 100% RULER-VT\n100% Multi-Hop QA · 25% RepoQA",
                xy=(2 + w / 2, int8_14b[2]), xytext=(0.65, 99.0),
                fontsize=8.6, fontweight="bold", color=COLORS["ssa_int8"],
                bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec=COLORS["ssa_int8"], lw=1.0),
                arrowprops=dict(arrowstyle="->", color=COLORS["ssa_int8"], lw=1.2))

    ax.set_title("(B) Qwen2.5-14B-Instruct-1M (4-Task Avg)", fontsize=11.5)
    ax.set_xticks(x_14b, [CTX_LABELS[c] for c in ctxs_14b])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 122)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _configure_style()
    tier1 = _load_jsonl(TIER1_JSONL)
    tier2 = _load_jsonl(TIER2_JSONL)
    plot_h100_scaling(tier1, tier2, ASSETS_DIR / "h100_scaling.png")
    plot_accuracy_summary(tier1, tier2, ASSETS_DIR / "accuracy_summary.png")
    print(f"Saved plots to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
