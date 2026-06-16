import argparse
import csv
import os
from pathlib import Path

import numpy as np

from operator_universality import (
    hard_metrics,
    parse_float_grid,
    run_operator,
    simulate,
    transition_from_memberships,
    cosine_memberships,
    hellinger_memberships,
    spectral_memberships,
    diffusion_map_memberships,
    wasserstein_memberships,
    write_rows,
)
from phase_transition_sim import niche_occupancy
from soft_accessibility_rg import fit_vstar, make_landmarks, soft_transition_metrics

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")


def operator_scales(args, operator):
    if operator == "hard":
        return parse_float_grid(args.hard_scales)
    if operator == "wasserstein":
        return parse_float_grid(args.wasserstein_scales)
    return parse_float_grid(args.soft_scales)


def metrics_for(operator, trajectory, landmarks, scale, niche_cost):
    trajectories = [trajectory]
    if operator == "hard":
        metrics = hard_metrics(trajectories, scale)
        states = metrics["n_states"]
    elif operator == "euclidean":
        metrics = soft_transition_metrics(trajectories, landmarks, scale)
        states = metrics["soft_states"]
    elif operator == "cosine":
        metrics = transition_from_memberships(
            trajectories, lambda samples: cosine_memberships(samples, landmarks, scale)
        )
        states = metrics["soft_states"]
    elif operator == "hellinger":
        metrics = transition_from_memberships(
            trajectories, lambda samples: hellinger_memberships(samples, landmarks, scale)
        )
        states = metrics["soft_states"]
    elif operator == "spectral":
        metrics = transition_from_memberships(
            trajectories, lambda samples: spectral_memberships(samples, landmarks, scale)
        )
        states = metrics["soft_states"]
    elif operator == "diffusion":
        metrics = transition_from_memberships(
            trajectories, lambda samples: diffusion_map_memberships(samples, landmarks, scale)
        )
        states = metrics["soft_states"]
    elif operator == "wasserstein":
        metrics = transition_from_memberships(
            trajectories, lambda samples: wasserstein_memberships(samples, landmarks, scale, niche_cost)
        )
        states = metrics["soft_states"]
    else:
        raise ValueError(operator)

    return metrics, states


def replicate_vstar(operator, scale, raw, mutations, rep, landmarks, niche_cost):
    rows = []
    for mutation in mutations:
        trajectory = raw[mutation]["trajectories"][rep]
        metrics, states = metrics_for(operator, trajectory, landmarks, scale, niche_cost)
        psi = metrics["net_flux"] / (1.0 + metrics["net_flux"])
        rows.append(
            {
                "operator": operator,
                "scale": scale,
                "mutation": mutation,
                "mean_phi": float(np.mean(raw[mutation]["phi_by_rep"][rep])),
                "psi": psi,
                "state_scale": states,
                **metrics,
            }
        )
    fit = fit_vstar(rows)
    return fit, rows


def bootstrap_ci(values, n_boot, rng):
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    boot = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot.append(float(np.mean(sample)))
    return (
        float(np.mean(arr)),
        float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        float(np.percentile(boot, 2.5)),
        float(np.percentile(boot, 97.5)),
        int(len(arr)),
    )


def plot(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return

    rows = [row for row in rows if np.isfinite(row["vstar_mean"])]
    if not rows:
        return
    labels = [row["operator"] for row in rows]
    means = np.asarray([row["vstar_mean"] for row in rows], dtype=float)
    low = np.asarray([row["ci_low"] for row in rows], dtype=float)
    high = np.asarray([row["ci_high"] for row in rows], dtype=float)
    yerr = np.vstack([means - low, high - means])

    pooled_mean = float(np.mean(means))
    pooled_std = float(np.std(means))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(rows))
    ax.errorbar(x, means, yerr=yerr, fmt="o", capsize=4, color="black")
    ax.axhspan(pooled_mean - pooled_std, pooled_mean + pooled_std, color="tab:blue", alpha=0.14, label="mean +/- operator SD")
    ax.axhline(pooled_mean, color="tab:blue", linestyle="--", linewidth=1.2, label=f"mean={pooled_mean:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("V* from Psi")
    ax.set_title("Operator robustness band")
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description="Bootstrap CI for operator-selected accessibility thresholds.")
    parser.add_argument("--mutations", default="0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08")
    parser.add_argument("--hard-scales", default="0.01,0.015,0.02,0.03,0.05")
    parser.add_argument("--soft-scales", default="0.03,0.05,0.08,0.12,0.2")
    parser.add_argument("--wasserstein-scales", default="0.02,0.04,0.06,0.08")
    parser.add_argument("--operators", default="hard,euclidean,cosine,hellinger,spectral,diffusion,wasserstein")
    parser.add_argument("--landmarks", type=int, default=8)
    parser.add_argument("--pop-size", type=int, default=500)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--burn-in", type=int, default=80)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--selection", type=float, default=5.0)
    parser.add_argument("--competition", type=float, default=5.0)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--niches", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="outputs/operator_bootstrap_ci_v1")
    args = parser.parse_args()

    mutations = parse_float_grid(args.mutations)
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
        print(f"simulated V={mutation:.4f}, mean_phi={np.mean(phi_values):.3f}")

    landmarks = make_landmarks(np.asarray(all_samples), args.landmarks, args.seed)
    dx = first_niches[:, None, :] - first_niches[None, :, :]
    niche_cost = np.sqrt(np.sum(dx * dx, axis=2))
    niche_cost = niche_cost / (np.max(niche_cost) + 1e-12)

    operators = [item.strip() for item in args.operators.split(",") if item.strip()]
    rng = np.random.default_rng(args.seed + 100_003)
    summary_rows = []
    replicate_rows = []

    for operator in operators:
        scales = operator_scales(args, operator)
        _, full_summary = run_operator(operator, scales, raw, mutations, landmarks, niche_cost)
        best = max(full_summary, key=lambda row: row["coherence_q"])
        scale = best["scale"]

        vstars = []
        for rep in range(args.repeats):
            fit, _ = replicate_vstar(operator, scale, raw, mutations, rep, landmarks, niche_cost)
            vstars.append(fit["v_star"])
            replicate_rows.append(
                {
                    "operator": operator,
                    "scale": scale,
                    "replicate": rep,
                    "v_star": fit["v_star"],
                    "beta": fit["beta"],
                    "r2": fit["r2"],
                }
            )

        mean, std, ci_low, ci_high, n_valid = bootstrap_ci(vstars, args.bootstraps, rng)
        summary = {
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
        }
        summary_rows.append(summary)
        print(
            f"{operator}: scale={scale:g}, full V*={best['v_star']:.4f}, "
            f"rep mean={mean:.4f}, CI=[{ci_low:.4f}, {ci_high:.4f}], valid={n_valid}/{args.repeats}"
        )

    finite = [row["vstar_mean"] for row in summary_rows if np.isfinite(row["vstar_mean"])]
    if finite:
        pooled_mean = float(np.mean(finite))
        pooled_std = float(np.std(finite))
        robustness = pooled_std / pooled_mean if pooled_mean > 0 else np.nan
    else:
        pooled_mean = pooled_std = robustness = np.nan
    for row in summary_rows:
        row["pooled_mean"] = pooled_mean
        row["pooled_std"] = pooled_std
        row["operator_sensitivity"] = robustness

    out = Path(args.out)
    write_rows(
        out / "operator_bootstrap_summary.csv",
        summary_rows,
        [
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
            "pooled_mean",
            "pooled_std",
            "operator_sensitivity",
        ],
    )
    write_rows(
        out / "operator_replicate_vstars.csv",
        replicate_rows,
        ["operator", "scale", "replicate", "v_star", "beta", "r2"],
    )
    plot(out / "operator_robustness_band.png", summary_rows)
    print(f"operator sensitivity std/mean = {robustness:.3f}")
    print(f"wrote {out / 'operator_bootstrap_summary.csv'}")


if __name__ == "__main__":
    main()

