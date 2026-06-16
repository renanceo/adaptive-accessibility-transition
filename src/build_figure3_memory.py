from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "main" / "Figure3_memory"
OUT.mkdir(parents=True, exist_ok=True)

ABM_CSV = ROOT / "data" / "outputs" / "abm_hysteresis_s5_l5_v1" / "abm_hysteresis.csv"
PDE_CSV = ROOT / "data" / "outputs" / "pde_hysteresis_steps250" / "pde_hysteresis.csv"
STABILITY_CSV = ROOT / "data" / "outputs" / "pde_stability_s5_l5_v1" / "stability_scan.csv"

VSTAR = 0.0160
VSTAR_BAND = (0.014, 0.020)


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
    "up": "#2F6FDB",
    "down": "#D95F02",
    "memory": "#F2B84B",
    "stability": "#4C566A",
    "band": "#8E44AD",
}


def summarize_hysteresis(df: pd.DataFrame):
    grouped = (
        df.groupby(["direction", "mutation"], as_index=False)
        .agg(phi_mean=("phi", "mean"), phi_std=("phi", "std"), n=("phi", "size"))
        .sort_values(["direction", "mutation"])
    )

    up = grouped[grouped["direction"] == "up"][["mutation", "phi_mean", "phi_std"]].rename(
        columns={"phi_mean": "up", "phi_std": "up_std"}
    )
    down = grouped[grouped["direction"] == "down"][["mutation", "phi_mean", "phi_std"]].rename(
        columns={"phi_mean": "down", "phi_std": "down_std"}
    )
    merged = pd.merge(up, down, on="mutation", how="inner").sort_values("mutation")
    merged["delta"] = merged["down"] - merged["up"]
    merged["abs_delta"] = np.abs(merged["delta"])
    area = float(np.trapezoid(merged["abs_delta"], merged["mutation"]))
    max_delta = float(merged["abs_delta"].max())
    return grouped, merged, area, max_delta


def plot_hysteresis(ax, merged, title, ylabel=True):
    x = merged["mutation"].to_numpy()
    up = merged["up"].to_numpy()
    down = merged["down"].to_numpy()

    ax.axvspan(*VSTAR_BAND, color=COLORS["band"], alpha=0.09, lw=0, label="accessibility band")
    ax.plot(x, up, "-o", ms=4, lw=2, color=COLORS["up"], label="up sweep")
    ax.plot(x, down, "-o", ms=4, lw=2, color=COLORS["down"], label="down sweep")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Mutation strength V")
    if ylabel:
        ax.set_ylabel("Diversity order parameter phi")
    ax.set_xlim(x.min() - 0.002, x.max() + 0.004)
    ax.set_ylim(0, min(1.02, max(up.max(), down.max()) + 0.12))
    ax.grid(alpha=0.22)


def plot_memory_amplitude(ax, abm_memory, pde_memory, abm_area, pde_area):
    x_abm = abm_memory["mutation"].to_numpy()
    x_pde = pde_memory["mutation"].to_numpy()
    abm_delta = abm_memory["delta"].to_numpy()
    pde_delta = pde_memory["delta"].to_numpy()
    abm_norm = abm_delta / max(1e-12, np.max(np.abs(abm_delta)))
    pde_norm = pde_delta / max(1e-12, np.max(np.abs(pde_delta)))

    ax.axhline(0, color="#222222", lw=0.8, alpha=0.55)
    ax.axvspan(*VSTAR_BAND, color=COLORS["band"], alpha=0.08, lw=0, label="accessibility band")
    ax.plot(
        x_abm,
        abm_norm,
        "-o",
        color="#3B7EA1",
        lw=2,
        ms=4,
        label="ABM",
    )
    ax.plot(
        x_pde,
        pde_norm,
        "-o",
        color="#A23E48",
        lw=2,
        ms=4,
        label="PDE",
    )
    ax.set_title("C. Normalized memory persists across scales", loc="left", fontweight="bold")
    ax.set_xlabel("Mutation strength V")
    ax.set_ylabel("Normalized memory")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="best")


def plot_stability(ax, stability):
    x = stability["mutation"].to_numpy()
    y = stability["leading_real"].to_numpy()
    ax.axhline(0, color="#222222", lw=1.0, alpha=0.65)
    ax.axvspan(*VSTAR_BAND, color=COLORS["band"], alpha=0.09, lw=0, label="observed V* band")
    ax.plot(x, y, "-o", color=COLORS["stability"], lw=2, ms=4, label="leading eigenvalue")
    ax.axvline(VSTAR, color=COLORS["band"], ls="--", lw=1.5, alpha=0.8)
    ax.annotate(
        "accessibility onset\nprecedes local instability",
        xy=(VSTAR, np.interp(VSTAR, x, y)),
        xytext=(0.024, max(y) * 0.72),
        arrowprops=dict(arrowstyle="->", color=COLORS["band"], lw=1.0),
        fontsize=9,
        color=COLORS["band"],
    )
    ax.set_title("D. Accessibility onset precedes local instability", loc="left", fontweight="bold")
    ax.set_xlabel("Mutation strength V")
    ax.set_ylabel("Leading eigenvalue")
    ax.set_xlim(x.min() - 0.002, x.max() + 0.004)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="upper right")


def save_panel(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def main():
    abm = pd.read_csv(ABM_CSV)
    pde = pd.read_csv(PDE_CSV)
    stability = pd.read_csv(STABILITY_CSV).sort_values("mutation")

    _, abm_memory, abm_area, abm_max_delta = summarize_hysteresis(abm)
    _, pde_memory, pde_area, pde_max_delta = summarize_hysteresis(pde)

    summary = pd.DataFrame(
        [
            {
                "model": "ABM",
                "hysteresis_area": abm_area,
                "max_abs_delta_memory": abm_max_delta,
            },
            {
                "model": "PDE",
                "hysteresis_area": pde_area,
                "max_abs_delta_memory": pde_max_delta,
            },
        ]
    )
    summary.to_csv(OUT / "figure3_memory_summary.csv", index=False)
    abm_memory.to_csv(OUT / "figure3_abm_memory_curve.csv", index=False)
    pde_memory.to_csv(OUT / "figure3_pde_memory_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    plot_hysteresis(ax, abm_memory, "A. Microscopic ABM hysteresis")
    ax.legend(frameon=False, loc="lower right")
    save_panel(fig, "Fig3A_abm_hysteresis.png")

    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    plot_hysteresis(ax, pde_memory, "B. Mesoscopic PDE hysteresis")
    ax.legend(frameon=False, loc="lower right")
    save_panel(fig, "Fig3B_pde_hysteresis.png")

    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    plot_memory_amplitude(ax, abm_memory, pde_memory, abm_area, pde_area)
    save_panel(fig, "Fig3C_memory_amplitude.png")

    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    plot_stability(ax, stability)
    save_panel(fig, "Fig3D_stability_mismatch.png")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    plot_hysteresis(axes[0, 0], abm_memory, "A. Microscopic ABM hysteresis")
    axes[0, 0].legend(frameon=False, loc="lower right")

    plot_hysteresis(axes[0, 1], pde_memory, "B. Mesoscopic PDE hysteresis", ylabel=False)
    axes[0, 1].legend(frameon=False, loc="lower right")

    plot_memory_amplitude(axes[1, 0], abm_memory, pde_memory, abm_area, pde_area)
    plot_stability(axes[1, 1], stability)

    fig.suptitle("Figure 3 | Basin memory and mesoscopic survival", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "Figure3_basin_memory.png", bbox_inches="tight")
    fig.savefig(OUT / "Figure3_basin_memory.pdf", bbox_inches="tight")
    plt.close(fig)

    print(summary.to_string(index=False))
    print(f"Saved Figure 3 outputs to {OUT}")


if __name__ == "__main__":
    main()
