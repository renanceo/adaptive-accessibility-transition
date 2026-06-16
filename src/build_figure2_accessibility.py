from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import Arc, FancyArrowPatch, PathPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "main" / "Figure2_accessibility"
OUT.mkdir(parents=True, exist_ok=True)

DETAIL_CSV = ROOT / "data" / "outputs" / "operator_universality_s5_l5_v1" / "operator_detail.csv"
SUMMARY_CSV = ROOT / "data" / "outputs" / "operator_universality_s5_l5_v1" / "operator_summary.csv"
CANONICAL_OPERATOR = "hard"
CANONICAL_SCALE = 0.02

VSTAR_BAND = (0.012, 0.020)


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
    "phi": "#2F6FDB",
    "flux": "#D95F02",
    "psi": "#8E44AD",
    "state": "#4C566A",
    "band": "#8E44AD",
    "muted": "#E5E7EB",
}


def get_canonical_data():
    detail = pd.read_csv(DETAIL_CSV)
    summary = pd.read_csv(SUMMARY_CSV)
    data = detail[
        (detail["operator"] == CANONICAL_OPERATOR)
        & np.isclose(detail["scale"].astype(float), CANONICAL_SCALE)
    ].copy()
    data = data.sort_values("mutation")
    row = summary[
        (summary["operator"] == CANONICAL_OPERATOR)
        & np.isclose(summary["scale"].astype(float), CANONICAL_SCALE)
    ].iloc[0]
    return data, float(row["v_star"])


def draw_state_box(ax, x, y, label, color, w=1.72, h=0.96):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, alpha=0.12, edgecolor=color, lw=1.6))
    ax.text(x, y, label, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#111827")


def draw_states(ax):
    ax.set_title("A. Coarse ecological basin states", loc="left", fontweight="bold")
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 5)
    ax.axis("off")

    states = [
        (1.05, 3.2, "frozen", "#6B7280", 1.72),
        (3.95, 3.2, "low", "#3B7EA1", 1.72),
        (6.85, 3.2, "transition", "#D95F02", 2.05),
        (9.75, 3.2, "diverse", "#2E8B57", 1.72),
        (12.65, 3.2, "saturated", "#8E44AD", 1.95),
    ]
    for item in states:
        draw_state_box(ax, *item)
    for (x0, _, _, _, w0), (x1, *rest) in zip(states[:-1], states[1:]):
        w1 = rest[-1]
        ax.annotate(
            "",
            xy=(x1 - w1 / 2 - 0.16, 3.2),
            xytext=(x0 + w0 / 2 + 0.16, 3.2),
            arrowprops=dict(arrowstyle="->", lw=1.9, color="#6B7280", mutation_scale=13),
        )


def arrow(ax, a, b, color="#4B5563", lw=1.4, rad=0.0, alpha=0.9):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="->",
            mutation_scale=12,
            lw=lw,
            color=color,
            alpha=alpha,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def small_state_box(ax, x, y, label, color, w=1.46, h=0.82, fontsize=8.0):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, alpha=0.12, edgecolor=color, lw=1.5, zorder=2))
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, color="#111827", fontweight="bold", zorder=3)


def trapped_state_box(ax, x, y, label, color):
    w, h = 1.12, 0.96
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, alpha=0.12, edgecolor=color, lw=1.5, zorder=2))
    ax.text(x, y + 0.29, label, ha="center", va="center", fontsize=9.6, color="#111827", fontweight="bold", zorder=3)
    self_loop(ax, (x, y - 0.13), color)


def standard_arrow(ax, start, end, color="#D95F02", lw=2.0):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="->",
        mutation_scale=13,
        lw=lw,
        color=color,
        zorder=1,
    )
    ax.add_patch(patch)


def self_loop(ax, center, color="#4B5563"):
    cx, cy = center
    # Compensate for the wide panel aspect ratio so the exported loop reads as
    # a circle with a top gap rather than a vertically stretched U-turn.
    rx, ry = 0.30, 0.17
    # Standard self-lock symbol: leave the top gap open, begin at the
    # upper-right side, and run clockwise. The visible arc stops at the
    # standard upper-left end; only the arrowhead advances along the tangent.
    theta = np.deg2rad(np.linspace(48, -228, 180))
    vertices = np.column_stack([cx + rx * np.cos(theta), cy + ry * np.sin(theta)])
    codes = np.full(len(vertices), MplPath.LINETO)
    codes[0] = MplPath.MOVETO
    loop_path = MplPath(vertices, codes)
    ax.add_patch(
        PathPatch(
            loop_path,
            facecolor="none",
            edgecolor=color,
            lw=1.75,
            joinstyle="round",
            capstyle="round",
            zorder=4,
        )
    )

    arrow_center_theta = np.deg2rad(-233)
    arrow_center = np.array([cx + rx * np.cos(arrow_center_theta), cy + ry * np.sin(arrow_center_theta)])
    tangent = np.array([rx * np.sin(arrow_center_theta), -ry * np.cos(arrow_center_theta)])
    center_px = ax.transData.transform(arrow_center)
    tangent_px = ax.transData.transform(arrow_center + tangent) - center_px
    tangent_px = tangent_px / np.linalg.norm(tangent_px)
    normal_px = np.array([-tangent_px[1], tangent_px[0]])
    head_length_px = 5.4
    tip_px = center_px + (2.0 / 3.0) * head_length_px * tangent_px
    base_center_px = center_px - (1.0 / 3.0) * head_length_px * tangent_px
    head_px = np.vstack(
        [
            tip_px,
            base_center_px + 2.3 * normal_px,
            base_center_px - 2.3 * normal_px,
        ]
    )
    arrow_head = Polygon(
        ax.transData.inverted().transform(head_px),
        closed=True,
        facecolor=color,
        edgecolor=color,
        zorder=4,
    )
    ax.add_patch(arrow_head)


def draw_networks(ax):
    ax.set_title("B. Inter-basin transport opens near V*", loc="left", fontweight="bold")
    ax.set_xlim(0, 20.2)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.text(10.10, 0.34, "schematic connectivity", ha="center", color="#6B7280", fontsize=8.5)

    ax.text(2.00, 4.55, "below V*", ha="center", fontweight="bold", color="#374151", fontsize=9.5)
    ax.text(2.00, 4.25, "trapped", ha="center", fontweight="bold", color="#374151", fontsize=9.5)
    trapped_state_box(ax, 2.00, 2.78, "low", COLORS["state"])
    ax.text(
        2.00,
        1.32,
        "self-transition\ndominates",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.5),
    )

    ax.text(7.85, 4.55, "near V*", ha="center", fontweight="bold", color="#374151", fontsize=9.5)
    ax.text(7.85, 4.25, "first corridor", ha="center", fontweight="bold", color="#374151", fontsize=9.5)
    small_state_box(ax, 6.25, 2.78, "low", "#3B7EA1", 1.46, 0.82)
    small_state_box(ax, 8.95, 2.78, "transition", "#D95F02", 2.12, 0.82, fontsize=7.5)
    standard_arrow(ax, (7.10, 2.78), (7.82, 2.78), COLORS["flux"], lw=2.0)
    ax.text(
        7.85,
        1.32,
        "persistent flux\nbegins",
        ha="center",
        fontsize=9.2,
        fontweight="bold",
        color=COLORS["flux"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.5),
    )

    ax.text(15.55, 4.55, "above V*", ha="center", fontweight="bold", color="#374151", fontsize=9.5)
    ax.text(15.55, 4.25, "connected", ha="center", fontweight="bold", color="#374151", fontsize=9.5)
    coords = {
        "low": (12.45, 3.18),
        "transition": (15.55, 3.18),
        "diverse": (18.55, 3.18),
        "saturated": (15.55, 1.72),
    }
    colors = {"low": "#3B7EA1", "transition": "#D95F02", "diverse": "#2E8B57", "saturated": "#8E44AD"}
    for label, xy in coords.items():
        width = 2.24 if label in {"transition", "saturated"} else 1.58
        font_size = 7.3 if label in {"transition", "saturated"} else 7.7
        small_state_box(ax, xy[0], xy[1], label, colors[label], width, 0.82, fontsize=font_size)
    standard_arrow(ax, (13.35, 3.18), (14.36, 3.18), COLORS["flux"], lw=2.0)
    standard_arrow(ax, (16.73, 3.18), (17.58, 3.18), COLORS["flux"], lw=2.0)
    standard_arrow(ax, (15.55, 2.72), (15.55, 2.21), COLORS["flux"], lw=2.0)
    ax.text(
        15.55,
        0.76,
        "multiple corridors\nactive",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color=COLORS["flux"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.5),
    )


def draw_flux(ax, data, vstar):
    x = data["mutation"].to_numpy()
    j = data["net_flux"].to_numpy()
    ax.axvspan(*VSTAR_BAND, color=COLORS["band"], alpha=0.12, lw=0, label="accessibility band")
    ax.plot(x, j, "-o", color=COLORS["flux"], lw=2.2, ms=4.5, label="basin flux J")
    ax.axvline(vstar, color=COLORS["band"], ls="--", lw=1.4, alpha=0.85)
    ax.set_title("C. Basin flux activates at the transition", loc="left", fontweight="bold")
    ax.set_xlabel("Mutation strength V")
    ax.set_ylabel("Basin flux J")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="lower right")


def draw_phi_psi(ax, data, vstar):
    x = data["mutation"].to_numpy()
    phi = data["mean_phi"].to_numpy()
    psi = data["psi"].to_numpy()
    ax.axvspan(*VSTAR_BAND, color=COLORS["band"], alpha=0.10, lw=0)
    l1 = ax.plot(x, phi, "-o", color=COLORS["phi"], lw=2.1, ms=4.5, label="phi: occupancy")
    ax.set_xlabel("Mutation strength V")
    ax.set_ylabel("Diversity phi", color=COLORS["phi"])
    ax.tick_params(axis="y", labelcolor=COLORS["phi"])
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.22)

    ax2 = ax.twinx()
    l2 = ax2.plot(x, psi, "-o", color=COLORS["psi"], lw=2.1, ms=4.5, label="Psi: possibility")
    ax2.set_ylabel("Accessibility order parameter Psi", color=COLORS["psi"])
    ax2.tick_params(axis="y", labelcolor=COLORS["psi"])
    ax2.set_ylim(0, max(0.42, psi.max() * 1.25))
    ax.axvline(vstar, color=COLORS["band"], ls="--", lw=1.2, alpha=0.85)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax.legend(lines, labels, frameon=False, loc="lower right")
    ax.set_title("D. Diversity and accessibility separate near V*", loc="left", fontweight="bold")
    ax.text(
        0.044,
        0.95,
        "diversity measures occupancy",
        color=COLORS["phi"],
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=1.5),
    )
    ax2.text(
        0.044,
        max(0.42, psi.max() * 1.25) * 0.58,
        "accessibility measures possibility",
        color=COLORS["psi"],
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=1.5),
    )


def save_panel(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def main():
    data, vstar = get_canonical_data()

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    draw_states(ax)
    save_panel(fig, "Fig2A_coarse_basin_states.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    draw_networks(ax)
    save_panel(fig, "Fig2B_flux_network_schematic.png")

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    draw_flux(ax, data, vstar)
    save_panel(fig, "Fig2C_flux_onset.png")

    fig, ax = plt.subplots(figsize=(5.7, 3.8))
    draw_phi_psi(ax, data, vstar)
    save_panel(fig, "Fig2D_phi_psi_comparison.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    draw_states(axes[0, 0])
    draw_networks(axes[0, 1])
    draw_flux(axes[1, 0], data, vstar)
    draw_phi_psi(axes[1, 1], data, vstar)
    fig.suptitle("Figure 2 | Accessibility as the hidden transition variable", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "Figure2_accessibility_hidden_variable.png", bbox_inches="tight")
    fig.savefig(OUT / "Figure2_accessibility_hidden_variable.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = pd.DataFrame(
        [
            {
                "v_star_psi": vstar,
                "operator": CANONICAL_OPERATOR,
                "scale": CANONICAL_SCALE,
                "phi_min": float(data["mean_phi"].min()),
                "phi_max": float(data["mean_phi"].max()),
                "j_min": float(data["net_flux"].min()),
                "j_max": float(data["net_flux"].max()),
                "psi_min": float(data["psi"].min()),
                "psi_max": float(data["psi"].max()),
                "psi_dynamic_range": float(data["psi"].max() - data["psi"].min()),
            }
        ]
    )
    summary.to_csv(OUT / "figure2_accessibility_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved Figure 2 outputs to {OUT}")


if __name__ == "__main__":
    main()
