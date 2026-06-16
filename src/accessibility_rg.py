import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from abm_flux_network import graph_metrics
from phase_transition_sim import Params, initial_population, make_landscape, niche_occupancy, reproduce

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


def simulate_occupancy(mutation, args, rep):
    params = Params(
        pop_size=args.pop_size,
        gens=args.steps,
        mutation=mutation,
        selection=args.selection,
        competition=args.competition,
        knn_k=args.knn_k,
        niches=args.niches,
        seed=args.seed + rep,
        measure_clusters=False,
        measure_diagnostics=False,
    )
    rng = np.random.default_rng(args.seed + rep)
    niches = make_landscape(rng, params)
    population = initial_population(rng, params)
    samples = []
    phi_values = []

    for step in range(args.steps):
        population = reproduce(rng, population, niches, params)
        if step >= args.burn_in and (step - args.burn_in) % args.sample_every == 0:
            _, effective, probs = niche_occupancy(population, niches)
            samples.append(probs)
            phi_values.append(effective / args.niches)
    return samples, phi_values


def signature_from_probs(probs, epsilon):
    active = tuple(np.flatnonzero(probs >= epsilon).tolist())
    if not active:
        active = (int(np.argmax(probs)),)
    return active


def regime_signature(signature):
    size = len(signature)
    if size < 5:
        return ("frozen",)
    if size < 12:
        return ("low",)
    if size < 25:
        return ("transition",)
    if size < 40:
        return ("diverse",)
    return ("saturated",)


def transition_counts(signatures):
    counts = defaultdict(lambda: defaultdict(int))
    state_counts = defaultdict(int)
    for a, b in zip(signatures[:-1], signatures[1:]):
        counts[a][b] += 1
        state_counts[a] += 1
    return counts, state_counts


def merge_counts(count_list, state_count_list):
    counts = defaultdict(lambda: defaultdict(int))
    state_counts = defaultdict(int)
    for local in count_list:
        for src, dsts in local.items():
            for dst, count in dsts.items():
                counts[src][dst] += count
    for local in state_count_list:
        for state, count in local.items():
            state_counts[state] += count
    return counts, state_counts


def fit_vstar(rows):
    candidates = np.linspace(0.004, 0.02, 100)
    best = None
    for vstar in candidates:
        points = [
            (row["mutation"] - vstar, row["psi"])
            for row in rows
            if row["mutation"] > vstar and row["psi"] > 0
        ]
        if len(points) < 4:
            continue
        x = np.log([p[0] for p in points])
        y = np.log([p[1] for p in points])
        beta, intercept = np.polyfit(x, y, 1)
        pred = intercept + beta * x
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        fit = {"v_star": float(vstar), "beta": float(beta), "r2": r2}
        if best is None or fit["r2"] > best["r2"]:
            best = fit
    return best or {"v_star": np.nan, "beta": np.nan, "r2": np.nan}


def residual_band(rows, alpha=0.328):
    residuals = [
        row["mean_phi"] / (row["psi"] ** alpha)
        for row in rows
        if row["psi"] > 0 and row["mean_phi"] >= 0.6
    ]
    if not residuals:
        return np.nan, np.nan, 0
    return float(np.mean(residuals)), float(np.std(residuals)), len(residuals)


def plot_rg(path, summary_rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return

    eps = [row["epsilon"] for row in summary_rows]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    axes[0].plot(eps, [row["v_star"] for row in summary_rows], "o-")
    axes[0].set_title("V*(epsilon)")
    axes[0].set_xlabel("epsilon")
    axes[0].set_xscale("log")

    axes[1].plot(eps, [row["beta"] for row in summary_rows], "o-")
    axes[1].set_title("beta(epsilon)")
    axes[1].set_xlabel("epsilon")
    axes[1].set_xscale("log")

    axes[2].errorbar(
        eps,
        [row["residual_mean"] for row in summary_rows],
        yerr=[row["residual_std"] for row in summary_rows],
        fmt="o-",
        capsize=3,
    )
    axes[2].set_title("R(epsilon)")
    axes[2].set_xlabel("epsilon")
    axes[2].set_xscale("log")

    axes[3].plot(
        [row["mean_psi"] for row in summary_rows],
        [row["residual_mean"] for row in summary_rows],
        "o-",
    )
    axes[3].set_title("RG flow in (Psi, R)")
    axes[3].set_xlabel("mean Psi")
    axes[3].set_ylabel("R")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description="Accessibility graph RG under basin resolution epsilon.")
    parser.add_argument("--epsilons", default="0.01,0.015,0.02,0.03,0.05")
    parser.add_argument("--mutations", default="0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08")
    parser.add_argument("--pop-size", type=int, default=500)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--burn-in", type=int, default=80)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--selection", type=float, default=5.0)
    parser.add_argument("--competition", type=float, default=5.0)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--niches", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="outputs/accessibility_rg_v1")
    args = parser.parse_args()

    epsilons = parse_float_grid(args.epsilons)
    mutations = parse_float_grid(args.mutations)
    raw = {}
    for mutation in mutations:
        mutation_samples = []
        mutation_phi = []
        for rep in range(args.repeats):
            samples, phi_values = simulate_occupancy(mutation, args, rep)
            mutation_samples.append(samples)
            mutation_phi.extend(phi_values)
        raw[mutation] = {"samples": mutation_samples, "phi": mutation_phi}
        print(f"simulated V={mutation:.4f}, mean_phi={np.mean(mutation_phi):.3f}")

    detail_rows = []
    summary_rows = []
    for epsilon in epsilons:
        epsilon_rows = []
        for mutation in mutations:
            all_counts = []
            all_state_counts = []
            for samples in raw[mutation]["samples"]:
                signatures = [regime_signature(signature_from_probs(probs, epsilon)) for probs in samples]
                counts, state_counts = transition_counts(signatures)
                all_counts.append(counts)
                all_state_counts.append(state_counts)
            counts, state_counts = merge_counts(all_counts, all_state_counts)
            metrics = graph_metrics(counts, state_counts)
            psi = metrics["net_flux"] / (1.0 + metrics["net_flux"])
            row = {
                "epsilon": epsilon,
                "mutation": mutation,
                "mean_phi": float(np.mean(raw[mutation]["phi"])),
                "psi": psi,
                **metrics,
            }
            detail_rows.append(row)
            epsilon_rows.append(row)

        fit = fit_vstar(epsilon_rows)
        residual_mean, residual_std, n_res = residual_band(epsilon_rows)
        summary_rows.append(
            {
                "epsilon": epsilon,
                **fit,
                "residual_mean": residual_mean,
                "residual_std": residual_std,
                "n_residual_points": n_res,
                "mean_psi": float(np.mean([row["psi"] for row in epsilon_rows])),
            }
        )
        print(
            f"epsilon={epsilon:g}: V*={fit['v_star']:.4f}, beta={fit['beta']:.3f}, "
            f"R={residual_mean:.3f}"
        )

    out = Path(args.out)
    write_rows(
        out / "rg_detail.csv",
        detail_rows,
        [
            "epsilon",
            "mutation",
            "mean_phi",
            "psi",
            "n_states",
            "n_edges",
            "giant_component_fraction",
            "net_flux",
            "entropy_rate",
            "spectral_gap",
            "mean_state_size",
            "transition_count",
        ],
    )
    write_rows(
        out / "rg_summary.csv",
        summary_rows,
        ["epsilon", "v_star", "beta", "r2", "residual_mean", "residual_std", "n_residual_points", "mean_psi"],
    )
    plot_rg(out / "accessibility_rg_flow.png", summary_rows)
    print(f"wrote {out / 'rg_summary.csv'}")


if __name__ == "__main__":
    main()
