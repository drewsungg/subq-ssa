"""Generate minimal, publication-grade H100 benchmark charts from primary JSONL logs."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TIER1_JSONL = REPO_ROOT / "docs" / "results" / "h100_tier1_7b.jsonl"
TIER2_JSONL = REPO_ROOT / "docs" / "results" / "h100_tier2_14b.jsonl"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"

BG = "#F7F5F0"
DENSE = "#8C8C8C"
SSA = "#E85D2A"
GRID = "#D9D6CE"
SPINE = "#C4C0B8"
TEXT = "#1A1A1A"
MUTED = "#5C5C5C"
CONNECTOR = "#6E6B65"
OOM = "#B91C1C"

CTX_LABELS = {
    32768: "32K",
    131072: "128K",
    262144: "262K",
    524288: "524K",
    1048576: "1M",
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": TEXT,
            "axes.labelsize": 10.5,
            "axes.labelcolor": MUTED,
            "xtick.color": TEXT,
            "ytick.color": MUTED,
            "xtick.labelsize": 10,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
        }
    )


def _style_axes(ax: plt.Axes, xticks: np.ndarray, xlabels: list[str]) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(SPINE)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=3, color=SPINE)
    ax.set_xticks(xticks, xlabels, fontfamily="monospace")
    ax.set_axisbelow(True)


def _group(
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
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)

    # ---- Panel 1: 7B Prefill Latency ----
    ax = axes[0, 0]
    ctxs_7b = [32768, 131072, 262144, 524288, 1048576]
    x_7b = np.arange(len(ctxs_7b))
    _style_axes(ax, x_7b, [CTX_LABELS[c] for c in ctxs_7b])

    d_pre = [mean(r["prefill_s"] for r in _group(tier1, c, "dense_fa2") if r["status"] == "ok") for c in ctxs_7b]
    s_pre = [mean(r["prefill_s"] for r in _group(tier1, c, "ssa_int8") if r["status"] == "ok") for c in ctxs_7b]

    ax.plot(x_7b, d_pre, color=DENSE, marker="o", linewidth=2.2, markersize=6.5, label="Dense FlashAttention-2")
    ax.plot(x_7b, s_pre, color=SSA, marker="o", linewidth=2.5, markersize=7.0, label="subq-ssa (INT8)")

    for i in (1, 2, 3, 4):
        ratio = d_pre[i] / s_pre[i]
        ax.plot([i, i], [s_pre[i] + 12, d_pre[i] - 12], color=CONNECTOR, linestyle=":", linewidth=1.1, zorder=2)
        if i == 1:
            ax.text(i, d_pre[i] + 18, f"{ratio:.1f}x", ha="center", va="bottom", fontsize=9, fontweight="bold", color=SSA)
        elif i == 2:
            ax.text(i, d_pre[i] + 18, f"{ratio:.1f}x", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=SSA)
        elif i == 3:
            ax.text(i - 0.08, (d_pre[i] + s_pre[i]) * 0.55, f"{ratio:.1f}x", ha="right", va="center", fontsize=10, fontweight="bold", color=SSA)
        else:
            ax.text(i - 0.1, (d_pre[i] + s_pre[i]) * 0.52, f"{ratio:.1f}x", ha="right", va="center", fontsize=11, fontweight="bold", color=SSA)
            ax.text(i, d_pre[i] + 18, f"{d_pre[i]:.1f}s", ha="center", va="bottom", fontsize=8.8, color=MUTED, fontfamily="monospace")
            ax.text(i, s_pre[i] - 24, f"{s_pre[i]:.1f}s", ha="center", va="top", fontsize=9, fontweight="bold", color=SSA, fontfamily="monospace")

    ax.set_title("7B Prefill Latency", loc="left", pad=10)
    ax.set_ylabel("Seconds (lower is better)")
    ax.set_xlim(-0.25, 4.32)
    ax.set_ylim(-45, 720)
    ax.legend(loc="upper left", frameon=False)

    # ---- Panel 2: 7B Peak VRAM ----
    ax = axes[0, 1]
    _style_axes(ax, x_7b, [CTX_LABELS[c] for c in ctxs_7b])
    w = 0.34

    d_vram = [max(r["total_peak_alloc_gib"] for r in _group(tier1, c, "dense_fa2") if r["status"] == "ok") for c in ctxs_7b]
    s_vram = [max(r["total_peak_alloc_gib"] for r in _group(tier1, c, "ssa_int8") if r["status"] == "ok") for c in ctxs_7b]

    ax.bar(x_7b - w / 2, d_vram, width=w, color=DENSE, label="Dense FlashAttention-2")
    ax.bar(x_7b + w / 2, s_vram, width=w, color=SSA, label="subq-ssa (INT8)")
    ax.axhline(80.0, color=OOM, linestyle="--", linewidth=1.1, alpha=0.75)
    ax.text(2.15, 81.5, "80 GiB H100", ha="center", va="bottom", fontsize=8.5, color=OOM)

    ax.text(4 - w / 2, d_vram[4] + 1.5, f"{d_vram[4]:.1f}", ha="center", va="bottom", fontsize=8.8, color=MUTED, fontfamily="monospace")
    ax.text(4 + w / 2, s_vram[4] + 1.5, f"{s_vram[4]:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=SSA, fontfamily="monospace")
    ax.plot([4 + w / 2, 4 + w / 2], [s_vram[4] + 6.5, d_vram[4] + 2.0], color=CONNECTOR, linestyle=":", linewidth=1.1)
    ax.text(4 + w / 2, d_vram[4] + 3.5, f"-{d_vram[4] - s_vram[4]:.1f} GiB", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=SSA)

    ax.set_title("7B Peak VRAM", loc="left", pad=10)
    ax.set_ylabel("GiB")
    ax.set_ylim(0, 92)
    ax.legend(loc="upper left", frameon=False)

    # ---- Panel 3: 14B Prefill Latency ----
    ax = axes[1, 0]
    ctxs_14b = [262144, 524288, 1048576]
    x_14b = np.arange(len(ctxs_14b))
    _style_axes(ax, x_14b, [CTX_LABELS[c] for c in ctxs_14b])

    d14_262 = mean(r["prefill_s"] for r in _group(tier2, 262144, "dense_fa2") if r["status"] == "ok")
    s14_pre = [mean(r["prefill_s"] for r in _group(tier2, c, "ssa_int8") if r["status"] == "ok") for c in ctxs_14b]

    ax.plot([0], [d14_262], color=DENSE, marker="o", markersize=7.5, linewidth=0, label="Dense FlashAttention-2")
    ax.plot(x_14b, s14_pre, color=SSA, marker="o", linewidth=2.5, markersize=7.0, label="subq-ssa (INT8)")
    ax.scatter([1, 2], [450, 450], marker="x", s=85, linewidths=2.2, color=OOM, zorder=5)
    for i in (1, 2):
        ax.text(i, 466, "OOM", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=OOM)

    ax.plot([0, 0], [s14_pre[0] + 14, d14_262 - 14], color=CONNECTOR, linestyle=":", linewidth=1.1)
    ax.text(0.08, (d14_262 + s14_pre[0]) * 0.52, f"{d14_262 / s14_pre[0]:.1f}x", ha="left", va="center", fontsize=10, fontweight="bold", color=SSA)
    ax.text(0, d14_262 + 14, f"{d14_262:.1f}s", ha="center", va="bottom", fontsize=8.8, color=MUTED, fontfamily="monospace")
    ax.text(0, s14_pre[0] - 18, f"{s14_pre[0]:.1f}s", ha="center", va="top", fontsize=8.8, fontweight="bold", color=SSA, fontfamily="monospace")
    ax.text(1, s14_pre[1] - 22, f"{s14_pre[1]:.1f}s · offload", ha="center", va="top", fontsize=8.8, fontweight="bold", color=SSA, fontfamily="monospace")
    ax.text(1.91, s14_pre[2] + 4, f"{s14_pre[2]:.1f}s · offload", ha="right", va="center", fontsize=8.8, fontweight="bold", color=SSA, fontfamily="monospace")

    ax.set_title("14B Prefill Latency", loc="left", pad=10)
    ax.set_ylabel("Seconds (lower is better)")
    ax.set_xlim(-0.32, 2.38)
    ax.set_ylim(-40, 540)
    ax.legend(loc="upper left", frameon=False)

    # ---- Panel 4: 14B Peak VRAM ----
    ax = axes[1, 1]
    _style_axes(ax, x_14b, [CTX_LABELS[c] for c in ctxs_14b])

    d14_vram_262 = max(r["total_peak_alloc_gib"] for r in _group(tier2, 262144, "dense_fa2") if r["status"] == "ok")
    s14_vram = [max(r["total_peak_alloc_gib"] for r in _group(tier2, c, "ssa_int8") if r["status"] == "ok") for c in ctxs_14b]

    ax.bar([0 - w / 2], [d14_vram_262], width=w, color=DENSE, label="Dense FlashAttention-2")
    ax.text(0 - w / 2, d14_vram_262 - 3.0, f"{d14_vram_262:.1f}", ha="center", va="top", fontsize=8.8, fontweight="bold", color="white", fontfamily="monospace")

    for i in (1, 2):
        ax.bar([i - w / 2], [80.0], width=w, facecolor="none", edgecolor=OOM, linestyle="--", linewidth=1.3)
        ax.text(i - w / 2, 40.0, "OOM", ha="center", va="center", fontsize=9.5, fontweight="bold", color=OOM)

    ax.bar(x_14b + w / 2, s14_vram, width=w, color=SSA, label="subq-ssa (INT8)")
    for i, v in enumerate(s14_vram):
        ax.text(i + w / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=SSA, fontfamily="monospace")
    ax.plot([0 + w / 2, 0 + w / 2], [s14_vram[0] + 6.5, 82.0], color=CONNECTOR, linestyle=":", linewidth=1.1)
    ax.text(0 + w / 2, 83.0, f"-{d14_vram_262 - s14_vram[0]:.1f} GiB", ha="center", va="bottom", fontsize=9, fontweight="bold", color=SSA)

    ax.axhline(80.0, color=OOM, linestyle="--", linewidth=1.1, alpha=0.75)
    ax.text(2.38, 81.8, "80 GiB H100", ha="right", va="bottom", fontsize=8.5, color=OOM)

    ax.set_title("14B Peak VRAM", loc="left", pad=10)
    ax.set_ylabel("GiB")
    ax.set_ylim(0, 104)
    ax.legend(loc="upper left", frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_accuracy_summary(tier1: list[dict[str, Any]], tier2: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    ret_tasks = ("multi_niah", "ruler_vt", "ruler_multihop_qa", "repo_qa")
    w = 0.34

    # ---- Left: 7B Retrieval & Reasoning ----
    ax = axes[0]
    ctxs_7b = [32768, 131072, 262144, 524288, 1048576]
    x_7b = np.arange(len(ctxs_7b))
    _style_axes(ax, x_7b, [CTX_LABELS[c] for c in ctxs_7b])

    d7_acc = [mean(r["accuracy"] * 100 for r in _group(tier1, c, "dense_fa2", tasks=ret_tasks)) for c in ctxs_7b]
    s7_acc = [mean(r["accuracy"] * 100 for r in _group(tier1, c, "ssa_int8", tasks=ret_tasks)) for c in ctxs_7b]

    ax.bar(x_7b - w / 2, d7_acc, width=w, color=DENSE, label="Dense FlashAttention-2")
    ax.bar(x_7b + w / 2, s7_acc, width=w, color=SSA, label="subq-ssa (INT8)")

    for i, (d, s) in enumerate(zip(d7_acc, s7_acc)):
        ax.text(i - w / 2 - 0.02, d + 1.8, f"{d:.1f}", ha="center", va="bottom", fontsize=8.5, color=MUTED, fontfamily="monospace")
        ax.text(i + w / 2 + 0.02, s + 1.8, f"{s:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=SSA, fontfamily="monospace")

    ax.plot([3 - w / 2, 3 - w / 2], [d7_acc[3] + 7.0, s7_acc[3] + 10.5], color=CONNECTOR, linestyle=":", linewidth=1.1)
    ax.text(3.0, s7_acc[3] + 11.5, f"+{s7_acc[3] - d7_acc[3]:.1f} pts", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=SSA)

    ax.set_title("7B Retrieval & Reasoning", loc="left", pad=10)
    ax.set_ylabel("4-Task Mean Accuracy (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper left", frameon=False)

    # ---- Right: 14B Retrieval & Reasoning ----
    ax = axes[1]
    ctxs_14b = [262144, 524288, 1048576]
    x_14b = np.arange(len(ctxs_14b))
    _style_axes(ax, x_14b, [CTX_LABELS[c] for c in ctxs_14b])

    d14_262 = mean(r["accuracy"] * 100 for r in _group(tier2, 262144, "dense_fa2", tasks=ret_tasks))
    s14_acc = [mean(r["accuracy"] * 100 for r in _group(tier2, c, "ssa_int8", tasks=ret_tasks)) for c in ctxs_14b]

    ax.bar([0 - w / 2], [d14_262], width=w, color=DENSE, label="Dense FlashAttention-2")
    ax.text(0 - w / 2, d14_262 + 1.8, f"{d14_262:.1f}", ha="center", va="bottom", fontsize=8.8, color=MUTED, fontfamily="monospace")

    for i in (1, 2):
        ax.bar([i - w / 2], [82.0], width=w, facecolor="none", edgecolor=OOM, linestyle="--", linewidth=1.3)
        ax.text(i - w / 2, 41.0, "OOM", ha="center", va="center", fontsize=9.5, fontweight="bold", color=OOM)

    ax.bar(x_14b + w / 2, s14_acc, width=w, color=SSA, label="subq-ssa (INT8)")
    for i, s in enumerate(s14_acc):
        ax.text(i + w / 2, s + 1.8, f"{s:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=SSA, fontfamily="monospace")

    ax.text(2 + w / 2, s14_acc[2] + 9.5, "100% NIAH · VT · MHQA", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=SSA)

    ax.set_title("14B Retrieval & Reasoning", loc="left", pad=10)
    ax.set_ylabel("4-Task Mean Accuracy (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper left", frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main() -> None:
    _configure_style()
    tier1 = _load_jsonl(TIER1_JSONL)
    tier2 = _load_jsonl(TIER2_JSONL)
    plot_h100_scaling(tier1, tier2, ASSETS_DIR / "h100_scaling.png")
    plot_accuracy_summary(tier1, tier2, ASSETS_DIR / "accuracy_summary.png")
    print(f"Saved minimal plots to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
