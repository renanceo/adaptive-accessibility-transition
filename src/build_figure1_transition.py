from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "main" / "Figure1_transition"
OUT.mkdir(parents=True, exist_ok=True)

PHASE_DIR = ROOT / "data" / "outputs" / "phase_vs_formal_v2"
PHI_CSV = PHASE_DIR / "phi_grid.csv"
DPHI_CSV = PHASE_DIR / "dphi_dv_grid.csv"
BOUNDARY_CSV = PHASE_DIR / "phase_boundary.csv"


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


COLORS = {
    "pop": "#2F6FDB",
    "niche": "#D95F02",
    "competition": "#4C566A",
    "mutation": "#8E44AD",
    "selection": "#2E8B57",
    "band": "#8E44AD",
}


def read_grid(path):
    df = pd.read_csv(path)
    y = df.iloc[:, 0].to_numpy(dtype=float)
    x = np.array([float(col.split("=")[1]) for col in df.columns[1:]], dtype=float)
    z = df.iloc[:, 1:].to_numpy(dtype=float)
    return x, y, z


def edges(vals):
    vals = np.asarray(vals, dtype=float)
    mids = (vals[1:] + vals[:-1]) / 2
    first = vals[0] - (mids[0] - vals[0])
    last = vals[-1] + (vals[-1] - mids[-1])
    return np.r_[first, mids, last]


def draw_landscape(ax):
    rng = np.random.default_rng(7)
    niches = np.array(
        [
            [-1.2, -0.8],
            [-0.7, 0.9],
            [0.15, -0.15],
            [0.95, 0.75],
            [1.25, -0.65],
        ]
    )
    pop = np.vstack(
        [
            rng.normal(loc=[-0.7, 0.9], scale=0.13, size=(45, 2)),
            rng.normal(loc=[0.15, -0.15], scale=0.11, size=(35, 2)),
            rng.uniform(-1.5, 1.5, size=(16, 2)),
        ]
    )

    for xy in niches:
        ax.add_patch(Circle(xy, 0.36, color=COLORS["niche"], alpha=0.08, lw=0))
        ax.scatter(*xy, marker="x", s=95, linewidths=2.2, color=COLORS["niche"])
    ax.scatter(pop[:, 0], pop[:, 1], s=14, color=COLORS["pop"], alpha=0.55, edgecolor="none")

    arrow = FancyArrowPatch(
        (-0.02, -0.08),
        (-1.04, -0.68),
        arrowstyle="->",
        mutation_scale=15,
        lw=1.8,
        color=COLORS["mutation"],
        connectionstyle="arc3,rad=0.18",
    )
    ax.add_patch(arrow)
    ax.text(
        -1.56,
        -1.37,
        "mutation enables\nbasin exploration",
        color=COLORS["mutation"],
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.5),
    )

    for radius, alpha in [(0.38, 0.05), (0.28, 0.10), (0.18, 0.20), (0.09, 0.34)]:
        ax.add_patch(Circle((0.15, -0.15), radius, color=COLORS["competition"], alpha=alpha, lw=0))
    ax.text(
        0.15,
        -0.82,
        "local competition",
        color=COLORS["competition"],
        fontsize=9,
        ha="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.2),
    )
    ax.set_title("A. Minimal adaptive landscape", loc="left", fontweight="bold")
    ax.set_xlim(-1.65, 1.65)
    ax.set_ylim(-1.55, 1.55)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_alpha(0.25)


def draw_rule_flow(ax):
    ax.set_title("B. Agent update rule", loc="left", fontweight="bold")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    boxes = [
        (0.35, 3.20, 1.70, 0.95, "fitness", COLORS["selection"]),
        (2.75, 3.20, 1.70, 0.95, "competition", COLORS["competition"]),
        (5.15, 3.20, 1.70, 0.95, "reproduction", "#44546A"),
        (7.55, 3.20, 1.70, 0.95, "mutation V", COLORS["mutation"]),
    ]
    for x, y, w, h, label, color in boxes:
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=0.12, edgecolor=color, lw=1.5))
        label_size = 9.2 if len(label) >= 11 else 10
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", color="#1f2933", fontsize=label_size)

    for x0, y0, w0, _, _, _ in boxes[:-1]:
        ax.annotate(
            "",
            xy=(x0 + 2.38, y0 + 0.52),
            xytext=(x0 + w0 + 0.05, y0 + 0.52),
            arrowprops=dict(arrowstyle="->", lw=1.5, color="#374151"),
        )

    ax.annotate(
        "",
        xy=(8.40, 2.05),
        xytext=(8.40, 3.18),
        arrowprops=dict(arrowstyle="->", lw=1.2, color="#9CA3AF"),
    )
    ax.add_patch(Rectangle((7.10, 0.92), 2.60, 0.95, facecolor="#F9FAFB", edgecolor="#E5E7EB", lw=1.0))
    ax.text(8.40, 1.52, "observable", ha="center", color="#111827", fontweight="bold", fontsize=9.5)
    ax.text(8.40, 1.17, "diversity phi", ha="center", color="#4B5563", fontsize=9)


def draw_heatmap(ax, mutations, selections, phi, boundary):
    mesh = ax.pcolormesh(edges(mutations), edges(selections), phi, cmap="viridis", shading="auto")
    ax.plot(
        boundary["v_crit_response"],
        boundary["selection"],
        "o-",
        color="white",
        mec="#111827",
        mew=0.7,
        lw=1.8,
        ms=4.5,
        label="V*(S)",
    )
    ax.axvspan(boundary["v_crit_response"].min(), boundary["v_crit_response"].max(), color="white", alpha=0.10, lw=0)
    ax.set_title("C. Restricted mutation band separates regimes", loc="left", fontweight="bold")
    ax.set_xlabel("Mutation strength V")
    ax.set_ylabel("Selection strength S")
    ax.set_xscale("linear")
    ax.text(0.112, selections.min() + 0.45, "V*(S)", color="white", fontsize=9, fontweight="bold")
    cbar = plt.colorbar(mesh, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Diversity order parameter phi")


def draw_boundary(ax, boundary):
    s = boundary["selection"].to_numpy()
    v_resp = boundary["v_crit_response"].to_numpy()
    band_min = float(v_resp.min())
    band_max = float(v_resp.max())

    ax.axhspan(band_min, band_max, color=COLORS["band"], alpha=0.12, lw=0, label="response band")
    ax.plot(s, v_resp, "o-", lw=2.1, ms=5, color=COLORS["band"], label="response V*")
    ax.set_title("D. Response boundary V*(S)", loc="left", fontweight="bold")
    ax.set_xlabel("Selection strength S")
    ax.set_ylabel("Critical mutation V*")
    ax.set_ylim(0.006, 0.024)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="upper right")


def save_panel(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def main():
    mutations, selections, phi = read_grid(PHI_CSV)
    _, _, dphi = read_grid(DPHI_CSV)
    boundary = pd.read_csv(BOUNDARY_CSV)

    fig, ax = plt.subplots(figsize=(5.2, 4.1))
    draw_landscape(ax)
    save_panel(fig, "Fig1A_minimal_landscape.png")

    fig, ax = plt.subplots(figsize=(6.1, 3.6))
    draw_rule_flow(ax)
    save_panel(fig, "Fig1B_agent_update_rule.png")

    fig, ax = plt.subplots(figsize=(5.8, 4.1))
    draw_heatmap(ax, mutations, selections, phi, boundary)
    save_panel(fig, "Fig1C_phi_heatmap.png")

    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    draw_boundary(ax, boundary)
    save_panel(fig, "Fig1D_response_boundary.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4))
    draw_landscape(axes[0, 0])
    draw_rule_flow(axes[0, 1])
    draw_heatmap(axes[1, 0], mutations, selections, phi, boundary)
    draw_boundary(axes[1, 1], boundary)
    fig.suptitle("Figure 1 | Restricted mutation band for diversification", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "Figure1_restricted_mutation_band.png", bbox_inches="tight")
    fig.savefig(OUT / "Figure1_restricted_mutation_band.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = pd.DataFrame(
        [
            {
                "response_band_min": boundary["v_crit_response"].min(),
                "response_band_max": boundary["v_crit_response"].max(),
                "response_band_mean": boundary["v_crit_response"].mean(),
                "selection_min": boundary["selection"].min(),
                "selection_max": boundary["selection"].max(),
                "phi_min": float(np.nanmin(phi)),
                "phi_max": float(np.nanmax(phi)),
                "max_dphi_dv": float(np.nanmax(dphi)),
            }
        ]
    )
    summary.to_csv(OUT / "figure1_phase_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved Figure 1 outputs to {OUT}")


if __name__ == "__main__":
    main()
