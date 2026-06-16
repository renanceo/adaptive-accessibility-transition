import argparse
import copy
import os
from pathlib import Path

import numpy as np

from operator_bootstrap_ci import (
    bootstrap_ci,
    operator_scales,
    replicate_vstar,
)
from operator_universality import parse_float_grid, run_operator, simulate, write_rows
from soft_accessibility_rg import make_landmarks

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")


def run_for_size(pop_size, base_args, mutations, operators, rng):
    args = copy.copy(base_args)
    args.pop_size = pop_size

    raw = {}
    all_samples = []
    first_niches = None
    for mutation in mutations:
        trajectories = []
        phi_by_rep = []
        phi_values = []
        for rep in range(args.repeats):
            samples, phi, niches = simulate(mutation, args, rep)
            if first_niches is None:
                first_niches = niches
            trajectories.append(samples)
            phi_by_rep.append(phi)
            phi_values.extend(phi.tolist())
            all_samples.extend(samples.tolist())
        raw[mutation] = {"trajectories": trajectories, "phi_by_rep": phi_by_rep, "phi": phi_values}
        print(f"N={pop_size} V={mutation:.4f}, mean_phi={np.mean(phi_values):.3f}")

    landmarks = make_landmarks(np.asarray(all_samples), args.landmarks, args.seed)
    dx = first_niches[:, None, :] - first_niches[None, :, :]
    niche_cost = np.sqrt(np.sum(dx * dx, axis=2))
    niche_cost = niche_cost / (np.max(niche_cost) + 1e-12)

    operator_rows = []
    replicate_rows = []
    for operator in operators:
        scales = operator_scales(args, operator)
        detail, full_summary = run_operator(operator, scales, raw, mutations, landmarks, niche_cost)
        best = max(full_summary, key=lambda row: row["coherence_q"])
        scale = best["scale"]

        vstars = []
        for rep in range(args.repeats):
            fit, _ = replicate_vstar(operator, scale, raw, mutations, rep, landmarks, niche_cost)
            vstars.append(fit["v_star"])
            replicate_rows.append(
                {
                    "pop_size": pop_size,
                    "operator": operator,
                    "scale": scale,
                    "replicate": rep,
                    "v_star": fit["v_star"],
                    "beta": fit["beta"],
                    "r2": fit["r2"],
                }
            )

        mean, std, ci_low, ci_high, n_valid = bootstrap_ci(vstars, args.bootstraps, rng)
        operator_rows.append(
            {
                "pop_size": pop_size,
                "operator": operator,
                "scale": scale,
                "full_v_star": best["v_star"],
                "full_q": best["coherence_q"],
                "vstar_mean": mean,
                "vstar_std": std,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n_valid": n_valid,
                "n_repeats": args.repeats,
                "residual_mean": best["residual_mean"],
                "residual_std": best["residual_std"],
                "mean_psi": best["mean_psi"],
                "psi_dynamic_range": best["psi_dynamic_range"],
                "mean_state_scale": best["mean_state_scale"],
            }
        )
        print(
            f"N={pop_size} {operator}: scale={scale:g}, full V*={best['v_star']:.4f}, "
            f"rep mean={mean:.4f}, CI=[{ci_low:.4f}, {ci_high:.4f}]"
        )

    operator_means = [row["vstar_mean"] for row in operator_rows if np.isfinite(row["vstar_mean"])]
    if operator_means:
        pooled_mean = float(np.mean(operator_means))
        pooled_std = float(np.std(operator_means))
        operator_sensitivity = pooled_std / pooled_mean if pooled_mean > 0 else np.nan
    else:
        pooled_mean = pooled_std = operator_sensitivity = np.nan

    all_rep_vstars = [row["v_star"] for row in replicate_rows if np.isfinite(row["v_star"])]
    agg_mean, agg_std, agg_low, agg_high, agg_n = bootstrap_ci(all_rep_vstars, args.bootstraps, rng)
    phi_by_mutation = [float(np.mean(raw[mutation]["phi"])) for mutation in mutations]
    phi_max = float(np.max(phi_by_mutation))
    phi_final = float(phi_by_mutation[-1])
    residuals = [row["residual_mean"] for row in operator_rows if np.isfinite(row["residual_mean"])]
    residual_mean = float(np.mean(residuals)) if residuals else np.nan
    residual_std = float(np.std(residuals)) if residuals else np.nan

    size_row = {
        "pop_size": pop_size,
        "vstar_mean_operator": pooled_mean,
        "vstar_operator_std": pooled_std,
        "operator_sensitivity": operator_sensitivity,
        "vstar_mean_all_reps": agg_mean,
        "vstar_std_all_reps": agg_std,
        "ci_low": agg_low,
        "ci_high": agg_high,
        "n_valid_rep_operator": agg_n,
        "phi_max": phi_max,
        "phi_final": phi_final,
        "filling_residual_mean": residual_mean,
        "filling_residual_std": residual_std,
    }
    print(
        f"N={pop_size} summary: V*={pooled_mean:.4f}, R_V={operator_sensitivity:.3f}, "
        f"phi_max={phi_max:.3f}, R_fill={residual_mean:.3f}"
    )
    return size_row, operator_rows, replicate_rows


def plot(path, size_rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return

    rows = sorted(size_rows, key=lambda row: row["pop_size"])
    n = np.asarray([row["pop_size"] for row in rows], dtype=float)
    mean = np.asarray([row["vstar_mean_all_reps"] for row in rows], dtype=float)
    low = np.asarray([row["ci_low"] for row in rows], dtype=float)
    high = np.asarray([row["ci_high"] for row in rows], dtype=float)
    yerr = np.vstack([mean - low, high - mean])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].errorbar(n, mean, yerr=yerr, fmt="o-", capsize=4, color="black")
    axes[0].axhspan(0.014, 0.020, color="tab:blue", alpha=0.12, label="reference band")
    axes[0].set_xscale("log")
    axes[0].set_title("transition-band persistence")
    axes[0].set_xlabel("population size N")
    axes[0].set_ylabel("operator-averaged V*")
    axes[0].legend(frameon=False)

    axes[1].plot(n, [row["operator_sensitivity"] for row in rows], "o-", color="tab:purple")
    axes[1].set_xscale("log")
    axes[1].set_title("operator sensitivity")
    axes[1].set_xlabel("population size N")
    axes[1].set_ylabel("R_V")

    axes[2].plot(n, [row["phi_max"] for row in rows], "o-", label="phi max", color="tab:green")
    axes[2].plot(n, [row["filling_residual_mean"] for row in rows], "o-", label="filling residual", color="tab:orange")
    axes[2].set_xscale("log")
    axes[2].set_title("finite-capacity filling")
    axes[2].set_xlabel("population size N")
    axes[2].legend(frameon=False)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description="Finite-size accessibility stability under population size.")
    parser.add_argument("--sizes", default="100,200,500,1000,2000")
    parser.add_argument("--mutations", default="0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08")
    parser.add_argument("--hard-scales", default="0.01,0.015,0.02,0.03,0.05")
    parser.add_argument("--soft-scales", default="0.03,0.05,0.08,0.12,0.2")
    parser.add_argument("--wasserstein-scales", default="0.02,0.04,0.06,0.08")
    parser.add_argument("--operators", default="hard,euclidean,cosine,hellinger,spectral,diffusion,wasserstein")
    parser.add_argument("--landmarks", type=int, default=8)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--burn-in", type=int, default=80)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--selection", type=float, default=5.0)
    parser.add_argument("--competition", type=float, default=5.0)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--niches", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="outputs/finite_size_accessibility_v1")
    args = parser.parse_args()

    sizes = [int(value) for value in parse_float_grid(args.sizes)]
    mutations = parse_float_grid(args.mutations)
    operators = [item.strip() for item in args.operators.split(",") if item.strip()]
    rng = np.random.default_rng(args.seed + 200_003)

    size_rows = []
    operator_rows = []
    replicate_rows = []
    for size in sizes:
        size_row, op_rows, rep_rows = run_for_size(size, args, mutations, operators, rng)
        size_rows.append(size_row)
        operator_rows.extend(op_rows)
        replicate_rows.extend(rep_rows)

    out = Path(args.out)
    write_rows(
        out / "finite_size_summary.csv",
        size_rows,
        [
            "pop_size",
            "vstar_mean_operator",
            "vstar_operator_std",
            "operator_sensitivity",
            "vstar_mean_all_reps",
            "vstar_std_all_reps",
            "ci_low",
            "ci_high",
            "n_valid_rep_operator",
            "phi_max",
            "phi_final",
            "filling_residual_mean",
            "filling_residual_std",
        ],
    )
    write_rows(
        out / "finite_size_operator_summary.csv",
        operator_rows,
        [
            "pop_size",
            "operator",
            "scale",
            "full_v_star",
            "full_q",
            "vstar_mean",
            "vstar_std",
            "ci_low",
            "ci_high",
            "n_valid",
            "n_repeats",
            "residual_mean",
            "residual_std",
            "mean_psi",
            "psi_dynamic_range",
            "mean_state_scale",
        ],
    )
    write_rows(
        out / "finite_size_replicate_vstars.csv",
        replicate_rows,
        ["pop_size", "operator", "scale", "replicate", "v_star", "beta", "r2"],
    )
    plot(out / "finite_size_accessibility.png", size_rows)
    print(f"wrote {out / 'finite_size_summary.csv'}")


if __name__ == "__main__":
    main()

