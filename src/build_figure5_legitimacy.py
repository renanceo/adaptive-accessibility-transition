from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import ListedColormap


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "main" / "Figure5_legitimacy"
OUT.mkdir(parents=True, exist_ok=True)

CONSISTENCY_CSV = ROOT / "data" / "outputs" / "threshold_consistency_s5_l5_v4" / "threshold_consistency_summary.csv"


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

GREEN = "#2E8B57"
RED = "#C0392B"
PURPLE = "#8E44AD"
ORANGE = "#D95F02"
BLUE = "#2F6FDB"
GRAY = "#4B5563"

NAME_MAP = {
    "none": "baseline",
    "no_competition": "lambda=0",
    "no_selection": "no-selection",
    "shuffled_graph": "time-shuffle",
    "mutation_shuffle": "mutation-shuffle",
}


def draw_flow_box(ax, x, y, w, h, text, edge=PURPLE, face=None, fontsize=8.4):
    if face is None:
        face = edge
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, alpha=0.12, edgecolor=edge, lw=1.5, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#111827", fontweight="bold", clip_on=False)


def flow_arrow(ax, start, end, color=GRAY):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=13, lw=1.3, color=color, clip_on=False))


def panel_a(ax):
    ax.set_title("A. Diagnostic consistency analysis", loc="left", fontweight="bold")
    ax.set_xlim(-0.15, 7.75)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    draw_flow_box(ax, 0.40, 2.84, 1.12, 0.82, "fit\nV*", GRAY, "#E5E7EB")
    tests = [
        (2.15, 5.25, "activation", BLUE),
        (2.15, 4.45, "peak localization", ORANGE),
        (2.15, 3.65, "operator agreement", PURPLE),
        (2.15, 2.85, "coherent filling", GREEN),
        (2.15, 2.05, "temporal integrity", "#7F8C8D"),
        (2.15, 1.25, "mutation order", "#A23E48"),
    ]
    ax.text(3.10, 6.05, "six consistency checks", ha="center", color="#374151", fontsize=9, fontweight="bold")
    for x, y, label, color in tests:
        draw_flow_box(ax, x, y, 2.15, 0.54, label, color, fontsize=8.4)

    flow_arrow(ax, (1.55, 3.25), (2.05, 3.25), color="#9CA3AF")
    ax.plot([1.92, 1.92], [1.52, 5.52], color="#9CA3AF", lw=1.2, clip_on=False)
    ax.plot([4.42, 4.42], [1.52, 5.52], color="#9CA3AF", lw=1.2, clip_on=False)
    for _, y, *_ in tests:
        ax.plot([1.92, 2.10], [y + 0.27, y + 0.27], color="#9CA3AF", lw=1.2, clip_on=False)
        ax.plot([4.30, 4.42], [y + 0.27, y + 0.27], color="#9CA3AF", lw=1.2, clip_on=False)

    ax.text(5.12, 3.52, "all pass", ha="center", va="center", color=GREEN, fontsize=9, fontweight="bold")
    ax.text(5.12, 2.58, "any fail", ha="center", va="center", color=RED, fontsize=9, fontweight="bold")
    flow_arrow(ax, (4.46, 3.42), (5.70, 3.42), color="#9CA3AF")
    flow_arrow(ax, (4.46, 2.48), (5.70, 2.48), color="#9CA3AF")
    draw_flow_box(ax, 5.82, 3.00, 1.55, 0.84, "diagnostic\nconsistency", GREEN)
    draw_flow_box(ax, 5.82, 2.05, 1.55, 0.84, "diagnostic\ninconsistency", RED)

    ax.text(3.85, 0.52, "A fitted threshold is necessary but not sufficient.", ha="center", color=PURPLE, fontweight="bold", fontsize=9.5)


def panel_b(ax, rows):
    ax.set_title("B. Physical nulls remove transition structure", loc="left", fontweight="bold")
    subset = rows[rows["null_model"].isin(["none", "no_competition", "no_selection"])].copy()
    subset["label"] = subset["null_model"].map(NAME_MAP)
    x = np.arange(len(subset))
    base_colors = [GREEN if m == "none" else "#9CA3AF" for m in subset["null_model"]]
    light_colors = ["#8CC7A1" if m == "none" else "#D1D5DB" for m in subset["null_model"]]
    ax.bar(x - 0.18, subset["s_range"], width=0.36, color=base_colors, alpha=0.92, label="Psi range")
    ax.bar(x + 0.18, subset["phi_max"], width=0.36, color=light_colors, alpha=0.92, label="max phi")
    ax.set_xticks(x)
    ax.set_xticklabels(subset["label"], rotation=0)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Scaled diagnostic metrics")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.17), ncol=2)
    for i, row in enumerate(subset.itertuples()):
        verdict = "PASS" if row.accepted_transition else "FAIL"
        color = GREEN if row.accepted_transition else RED
        ax.text(i, 0.88, verdict, ha="center", color=color, fontweight="bold", fontsize=9)


def panel_c(ax, rows):
    ax.set_title("C. Consistency requires 6/6 diagnostics", loc="left", fontweight="bold")
    models = ["shuffled_graph", "mutation_shuffle"]
    labels = [NAME_MAP[m] for m in models]
    pass_cols = ["pass_range", "pass_peak", "pass_operator", "pass_fill", "pass_temporal", "pass_order"]
    subset = rows[rows["null_model"].isin(models)].set_index("null_model").loc[models]
    pass_count = subset[pass_cols].sum(axis=1).to_numpy()
    vstars = subset["vstar_mean"].to_numpy()
    x = np.arange(len(models))

    ax.bar(x, pass_count, width=0.48, color="#9CA3AF", edgecolor="#6B7280", alpha=0.85)
    ax.axhline(6, color=GREEN, lw=1.2, ls="--", alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 6.6)
    ax.set_ylabel("Criteria passed / 6")
    ax.grid(axis="y", alpha=0.22)
    for i, (count, vstar) in enumerate(zip(pass_count, vstars)):
        ax.text(i, count + 0.20, f"{int(count)}/6", ha="center", color=RED, fontweight="bold")
        ax.plot(i, 6.20, marker="D", color=PURPLE, ms=5)
        ax.text(i, 6.42, f"V*={vstar:.3f}", ha="center", color=PURPLE, fontsize=8.8)
    ax.text(0.5, 5.78, "fitted thresholds persist", ha="center", color=PURPLE, fontsize=9, fontweight="bold")


def panel_d(ax, rows):
    ax.set_title("D. Pass/fail matrix for diagnostic consistency", loc="left", fontweight="bold")
    models = ["none", "no_competition", "no_selection", "shuffled_graph", "mutation_shuffle"]
    labels = [NAME_MAP[m] for m in models]
    cols = [
        ("pass_range", "activation"),
        ("pass_peak", "peak"),
        ("pass_operator", "operator"),
        ("pass_fill", "filling"),
        ("pass_temporal", "temporal"),
        ("pass_order", "order"),
        ("accepted_transition", "verdict"),
    ]
    mat = []
    for model in models:
        row = rows[rows["null_model"] == model].iloc[0]
        mat.append([int(row[c]) for c, _ in cols])
    mat = np.asarray(mat)

    cmap = ListedColormap([RED, GREEN])
    ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([label for _, label in cols], rotation=35, ha="right")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if j == mat.shape[1] - 1:
                text = "✓\nconsistent" if mat[i, j] else "✗\ninconsistent"
                fs = 7.0
            else:
                text = "P" if mat[i, j] else "F"
                fs = 10.5
            ax.text(j, i, text, ha="center", va="center", color="white", fontsize=fs, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, mat.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, mat.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)


def save_panel(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def main():
    rows = pd.read_csv(CONSISTENCY_CSV)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    panel_a(ax)
    save_panel(fig, "Fig5A_protocol_schematic_v2.png")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    panel_b(ax, rows)
    save_panel(fig, "Fig5B_null_models.png")
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    panel_c(ax, rows)
    save_panel(fig, "Fig5C_shuffle_failures_v2.png")
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    panel_d(ax, rows)
    save_panel(fig, "Fig5D_pass_fail_matrix.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4))
    panel_a(axes[0, 0])
    panel_b(axes[0, 1], rows)
    panel_c(axes[1, 0], rows)
    panel_d(axes[1, 1], rows)
    fig.suptitle("Figure 5 | Diagnostic consistency analysis", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "Figure5_transition_legitimacy_v2.png", bbox_inches="tight")
    fig.savefig(OUT / "Figure5_transition_legitimacy_v2.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 5 outputs to {OUT}")


if __name__ == "__main__":
    main()
