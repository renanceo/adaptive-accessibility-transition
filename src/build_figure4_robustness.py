from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "main" / "Figure4_robustness"
OUT.mkdir(parents=True, exist_ok=True)

OP_CSV = ROOT / "data" / "outputs" / "operator_bootstrap_ci_s5_l5_v1" / "operator_bootstrap_summary.csv"
SIZE_CSV = ROOT / "data" / "outputs" / "finite_size_accessibility_s5_l5_v1" / "finite_size_summary.csv"


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

PURPLE = "#8E44AD"
BLUE = "#2F6FDB"
GREEN = "#2E8B57"
ORANGE = "#D95F02"
GRAY = "#4B5563"


def draw_box(ax, xy, wh, text, edge, face=None, fontsize=9.2):
    x, y = xy
    w, h = wh
    if face is None:
        face = edge
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, alpha=0.12, edgecolor=edge, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#111827", fontweight="bold")


def panel_a(ax):
    ax.set_title("A. Distinct coarse-graining geometries", loc="left", fontweight="bold")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    ax.text(5.0, 5.32, "same trajectories", ha="center", va="center", color="#111827", fontsize=10, fontweight="bold")
    ax.plot([1.2, 8.8], [4.72, 4.72], color="#D1D5DB", lw=1.2)
    ax.text(5.0, 4.43, "alternative operator families", ha="center", color="#374151", fontsize=9, fontweight="bold")

    families = [
        (2.10, 3.18, "hard\nthreshold", "#6B7280"),
        (5.55, 3.18, "metric\nkernel", BLUE),
        (2.10, 2.18, "transport\ngeometry", ORANGE),
        (5.55, 2.18, "manifold\nembedding", GREEN),
    ]
    for x, y, label, color in families:
        draw_box(ax, (x, y), (2.05, 0.74), label, color, fontsize=8.5)

    ax.plot([1.2, 8.8], [1.74, 1.74], color="#D1D5DB", lw=1.2)
    ax.text(5.0, 1.15, "shared transition band", ha="center", va="center", color=PURPLE, fontsize=10, fontweight="bold")


def panel_b(ax, op):
    op = op.sort_values("vstar_mean")
    y = np.arange(len(op))
    mean = op["vstar_mean"].to_numpy()
    low = op["ci_low"].to_numpy()
    high = op["ci_high"].to_numpy()
    pooled_mean = float(op["pooled_mean"].iloc[0])
    pooled_std = float(op["pooled_std"].iloc[0])

    ax.axvspan(pooled_mean - pooled_std, pooled_mean + pooled_std, color=PURPLE, alpha=0.06, lw=0, label="pooled band")
    ax.axvline(pooled_mean, color=PURPLE, lw=1.7, ls="--")
    ax.errorbar(mean, y, xerr=[mean - low, high - mean], fmt="o", color="#111827", ecolor="#6B7280", capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(op["operator"])
    ax.set_xlabel("Operator-selected V*")
    ax.set_title("B. Operator-selected V* concentrates in one band", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.22)


def panel_c(ax, size):
    x = size["pop_size"].to_numpy()
    mean = size["vstar_mean_operator"].to_numpy()
    low = size["ci_low"].to_numpy()
    high = size["ci_high"].to_numpy()
    ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="o-", color=PURPLE, capsize=4, lw=2.0)
    ax.text(0.98, 0.92, "95% CI", transform=ax.transAxes, ha="right", color="#6B7280", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Population size N")
    ax.set_ylabel("V*(N)")
    ax.set_title("C. Transition-band persistence under finite N", loc="left", fontweight="bold")
    ax.grid(alpha=0.22)
    ax.set_ylim(0.012, 0.019)


def panel_d(ax, size):
    x = size["pop_size"].to_numpy()
    phi = size["phi_max"].to_numpy()
    ax.plot(x, phi, "o-", color=BLUE, lw=2.0, label="max phi")
    ax.set_xscale("log")
    ax.set_xlabel("Population size N")
    ax.set_ylabel("Filling capacity max phi")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.22)
    ax.set_title("D. Onset stable, filling grows", loc="left", fontweight="bold")


def save_panel(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def main():
    op = pd.read_csv(OP_CSV)
    size = pd.read_csv(SIZE_CSV)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    panel_a(ax)
    save_panel(fig, "Fig4A_operator_family.png")

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    panel_b(ax, op)
    save_panel(fig, "Fig4B_operator_bootstrap_CI.png")

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    panel_c(ax, size)
    save_panel(fig, "Fig4C_finite_size_vstar.png")

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    panel_d(ax, size)
    save_panel(fig, "Fig4D_filling_capacity.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))
    panel_a(axes[0, 0])
    panel_b(axes[0, 1], op)
    panel_c(axes[1, 0], size)
    panel_d(axes[1, 1], size)
    fig.suptitle("Figure 4 | Robustness without scale invariance", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "Figure4_robustness_v2.png", bbox_inches="tight")
    fig.savefig(OUT / "Figure4_robustness_v2.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 4 outputs to {OUT}")


if __name__ == "__main__":
    main()
