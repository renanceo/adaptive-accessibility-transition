import argparse
import csv
import os
from pathlib import Path

import numpy as np

from phase_transition_sim import (
    Params,
    initial_population,
    make_landscape,
    reproduce,
    structure_metrics,
)

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")


def parse_float_grid(text):
    return [float(item) for item in text.split(",") if item.strip()]


def write_rows(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_hysteresis(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped ABM hysteresis plot.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for direction, style in [("up", "o-"), ("down", "s--")]:
        grouped = {}
        for row in rows:
            if row["direction"] == direction:
                grouped.setdefault(row["mutation"], []).append(row)
        mutations = sorted(grouped)
        phi = [np.mean([row["phi"] for row in grouped[v]]) for v in mutations]
        phi_sd = [np.std([row["phi"] for row in grouped[v]]) for v in mutations]
        structure = [np.mean([row["structure_index"] for row in grouped[v]]) for v in mutations]
        base_fit = [np.mean([row["mean_niche_base_fitness"] for row in grouped[v]]) for v in mutations]
        axes[0].errorbar(mutations, phi, yerr=phi_sd, fmt=style, capsize=3, label=direction)
        axes[1].plot(mutations, structure, style, label=direction)
        axes[2].plot(mutations, base_fit, style, label=direction)

    axes[0].set_title("phi")
    axes[1].set_title("structure index")
    axes[2].set_title("mean niche fitness")
    for ax in axes:
        ax.set_xlabel("mutation V")
        ax.legend()
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def run_sweep(direction, mutations, args, rep):
    base_params = Params(
        pop_size=args.pop_size,
        gens=args.gens_per_v,
        selection=args.selection,
        competition=args.competition,
        knn_k=args.knn_k,
        niches=args.niches,
        seed=args.seed + rep,
        measure_clusters=False,
        measure_diagnostics=False,
    )
    rng = np.random.default_rng(args.seed + rep)
    niches = make_landscape(rng, base_params)
    population = initial_population(rng, base_params)
    rows = []

    for mutation in mutations:
        params = Params(
            pop_size=args.pop_size,
            gens=args.gens_per_v,
            mutation=mutation,
            selection=args.selection,
            competition=args.competition,
            knn_k=args.knn_k,
            niches=args.niches,
            seed=args.seed + rep,
            measure_clusters=False,
            measure_diagnostics=False,
        )
        for _ in range(args.gens_per_v):
            population = reproduce(rng, population, niches, params)

        metrics = structure_metrics(
            population,
            niches,
            params,
            null_samples=args.null_samples,
            seed=args.seed + 10000 + rep,
        )
        row = {
            "direction": direction,
            "replicate": rep,
            "mutation": mutation,
            **metrics,
        }
        rows.append(row)
        print(
            f"{direction} rep={rep} V={mutation:.4f}: "
            f"phi={metrics['phi']:.3f}, "
            f"structure={metrics['structure_index']:.3f}, "
            f"base_fit={metrics['mean_niche_base_fitness']:.3f}"
        )

    return rows


def main():
    parser = argparse.ArgumentParser(description="ABM mutation hysteresis continuation test.")
    parser.add_argument("--mutations", default="0.005,0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08,0.12,0.16")
    parser.add_argument("--pop-size", type=int, default=500)
    parser.add_argument("--gens-per-v", type=int, default=80)
    parser.add_argument("--selection", type=float, default=5.0)
    parser.add_argument("--competition", type=float, default=5.0)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--niches", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--null-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="outputs/abm_hysteresis")
    args = parser.parse_args()

    mutations = parse_float_grid(args.mutations)
    rows = []
    for rep in range(args.repeats):
        rows.extend(run_sweep("up", mutations, args, rep))
        rows.extend(run_sweep("down", list(reversed(mutations)), args, rep))

    fieldnames = [
        "direction",
        "replicate",
        "mutation",
        "phi",
        "active_niches",
        "effective_niches",
        "mean_nearest_niche_distance",
        "rms_nearest_niche_distance",
        "occupied_niche_radius",
        "mean_niche_base_fitness",
        "within_3mutation_radius_fraction",
        "null_mean_nearest_niche_distance",
        "null_effective_niches",
        "structure_index",
    ]
    out_dir = Path(args.out)
    write_rows(out_dir / "abm_hysteresis.csv", rows, fieldnames)
    plot_hysteresis(out_dir / "abm_hysteresis.png", rows)
    print(f"wrote {out_dir / 'abm_hysteresis.csv'}")


if __name__ == "__main__":
    main()
