import argparse
import copy
import os
from pathlib import Path

import numpy as np

from finite_size_accessibility import plot as plot_finite_size
from operator_bootstrap_ci import bootstrap_ci, operator_scales, replicate_vstar
from operator_universality import parse_float_grid, run_operator, simulate, write_rows
from soft_accessibility_rg import make_landmarks

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")


def transformed_args(base_args, null_model):
    args = copy.copy(base_args)
    if null_model == "none":
        pass
    elif null_model == "no_competition":
        args.competition = 0.0
    elif null_model == "no_selection":
        args.selection = 0.0
    elif null_model == "shuffled_graph":
        pass
    elif null_model == "mutation_shuffle":
        pass
    else:
        raise ValueError(null_model)
    return args


def simulate_raw(args, mutations):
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
        print(f"{args.null_model} V={mutation:.4f}, mean_phi={np.mean(phi_values):.3f}")
    return raw, np.asarray(all_samples), first_niches


def shuffle_raw(raw, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for mutation, payload in raw.items():
        trajectories = []
        for samples in payload["trajectories"]:
            if len(samples) <= 1:
                trajectories.append(samples.copy())
                continue
            order = rng.permutation(len(samples))
            trajectories.append(samples[order].copy())
        out[mutation] = {
            "trajectories": trajectories,
            "phi_by_rep": payload["phi_by_rep"],
            "phi": payload["phi"],
        }
    return out


def shuffle_mutation_labels(raw, mutations, seed):
    rng = np.random.default_rng(seed)
    sources = list(mutations)
    shuffled = rng.permutation(sources)
    out = {}
    for target, source in zip(mutations, shuffled):
        payload = raw[source]
        out[target] = {
            "trajectories": [samples.copy() for samples in payload["trajectories"]],
            "phi_by_rep": payload["phi_by_rep"],
            "phi": payload["phi"],
        }
    return out


def mean_step_distance(raw):
    distances = []
    for payload in raw.values():
        for samples in payload["trajectories"]:
            if len(samples) < 2:
                continue
            delta = np.abs(samples[1:] - samples[:-1])
            distances.extend(np.sum(delta, axis=1).tolist())
    return float(np.mean(distances)) if distances else np.nan


def run_null(null_model, base_args, mutations, operators, rng):
    args = transformed_args(base_args, null_model)
    args.null_model = null_model
    raw, all_samples, first_niches = simulate_raw(args, mutations)
    if null_model == "shuffled_graph":
        raw = shuffle_raw(raw, args.seed + 900_001)
    elif null_model == "mutation_shuffle":
        raw = shuffle_mutation_labels(raw, mutations, args.seed + 900_003)
    step_distance = mean_step_distance(raw)

    landmarks = make_landmarks(all_samples, args.landmarks, args.seed)
    dx = first_niches[:, None, :] - first_niches[None, :, :]
    niche_cost = np.sqrt(np.sum(dx * dx, axis=2))
    niche_cost = niche_cost / (np.max(niche_cost) + 1e-12)

    operator_rows = []
    replicate_rows = []
    detail_rows = []
    for operator in operators:
        scales = operator_scales(args, operator)
        detail, full_summary = run_operator(operator, scales, raw, mutations, landmarks, niche_cost)
        best = max(full_summary, key=lambda row: row["coherence_q"])
        scale = best["scale"]
        for row in detail:
            if row["operator"] == operator and row["scale"] == scale:
                row = dict(row)
                row["null_model"] = null_model
                detail_rows.append(row)

        vstars = []
        for rep in range(args.repeats):
            fit, _ = replicate_vstar(operator, scale, raw, mutations, rep, landmarks, niche_cost)
            vstars.append(fit["v_star"])
            replicate_rows.append(
                {
                    "null_model": null_model,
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
                "null_model": null_model,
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
                "entropy_dynamic_range": best["entropy_dynamic_range"],
                "mean_state_scale": best["mean_state_scale"],
            }
        )
        print(
            f"{null_model} {operator}: scale={scale:g}, full V*={best['v_star']:.4f}, "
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
    psi_ranges = [row["psi_dynamic_range"] for row in operator_rows if np.isfinite(row["psi_dynamic_range"])]
    entropy_ranges = [row["entropy_dynamic_range"] for row in operator_rows if np.isfinite(row["entropy_dynamic_range"])]
    residuals = [row["residual_mean"] for row in operator_rows if np.isfinite(row["residual_mean"])]

    summary = {
        "null_model": null_model,
        "vstar_mean_operator": pooled_mean,
        "vstar_operator_std": pooled_std,
        "operator_sensitivity": operator_sensitivity,
        "vstar_mean_all_reps": agg_mean,
        "vstar_std_all_reps": agg_std,
        "ci_low": agg_low,
        "ci_high": agg_high,
        "n_valid_rep_operator": agg_n,
        "phi_max": float(np.max(phi_by_mutation)),
        "phi_final": float(phi_by_mutation[-1]),
        "psi_dynamic_range_mean": float(np.mean(psi_ranges)) if psi_ranges else np.nan,
        "entropy_dynamic_range_mean": float(np.mean(entropy_ranges)) if entropy_ranges else np.nan,
        "mean_step_distance": step_distance,
        "filling_residual_mean": float(np.mean(residuals)) if residuals else np.nan,
        "filling_residual_std": float(np.std(residuals)) if residuals else np.nan,
    }
    print(
        f"{null_model} summary: V*={pooled_mean:.4f}, R_V={operator_sensitivity:.3f}, "
        f"phi_max={summary['phi_max']:.3f}, psi_range={summary['psi_dynamic_range_mean']:.3f}"
    )
    return summary, operator_rows, replicate_rows, detail_rows


def plot(path, summary_rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return

    rows = [row for row in summary_rows if np.isfinite(row["vstar_mean_all_reps"])]
    labels = [row["null_model"] for row in rows]
    x = np.arange(len(rows))

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    means = np.asarray([row["vstar_mean_all_reps"] for row in rows], dtype=float)
    lows = np.asarray([row["ci_low"] for row in rows], dtype=float)
    highs = np.asarray([row["ci_high"] for row in rows], dtype=float)
    axes[0].errorbar(x, means, yerr=np.vstack([means - lows, highs - means]), fmt="o", capsize=4, color="black")
    axes[0].axhspan(0.014, 0.020, color="tab:blue", alpha=0.12, label="reference band")
    axes[0].set_title("V* by null")
    axes[0].set_ylabel("V*")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].bar(x, [row["operator_sensitivity"] for row in rows], color="tab:purple")
    axes[1].set_title("operator sensitivity")
    axes[1].set_ylabel("R_V")

    axes[2].bar(x, [row["psi_dynamic_range_mean"] for row in rows], color="tab:orange")
    axes[2].set_title("Psi dynamic range")

    axes[3].bar(x, [row["phi_max"] for row in rows], color="tab:green")
    axes[3].set_title("phi max")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description="Null-model accessibility robustness tests.")
    parser.add_argument("--nulls", default="none,no_competition,shuffled_graph,mutation_shuffle")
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
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="outputs/null_model_accessibility_v1")
    args = parser.parse_args()

    mutations = parse_float_grid(args.mutations)
    operators = [item.strip() for item in args.operators.split(",") if item.strip()]
    nulls = [item.strip() for item in args.nulls.split(",") if item.strip()]
    rng = np.random.default_rng(args.seed + 300_003)

    summary_rows = []
    operator_rows = []
    replicate_rows = []
    detail_rows = []
    for null_model in nulls:
        summary, op_rows, rep_rows, det_rows = run_null(null_model, args, mutations, operators, rng)
        summary_rows.append(summary)
        operator_rows.extend(op_rows)
        replicate_rows.extend(rep_rows)
        detail_rows.extend(det_rows)

    out = Path(args.out)
    write_rows(
        out / "null_model_summary.csv",
        summary_rows,
        [
            "null_model",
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
            "psi_dynamic_range_mean",
            "entropy_dynamic_range_mean",
            "mean_step_distance",
            "filling_residual_mean",
            "filling_residual_std",
        ],
    )
    write_rows(
        out / "null_model_operator_summary.csv",
        operator_rows,
        [
            "null_model",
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
            "entropy_dynamic_range",
            "mean_self_transition",
            "mean_state_scale",
        ],
    )
    write_rows(
        out / "null_model_replicate_vstars.csv",
        replicate_rows,
        ["null_model", "operator", "scale", "replicate", "v_star", "beta", "r2"],
    )
    write_rows(
        out / "null_model_selected_detail.csv",
        detail_rows,
        [
            "null_model",
            "operator",
            "scale",
            "mutation",
            "mean_phi",
            "psi",
            "state_scale",
            "net_flux",
            "entropy_rate",
            "spectral_gap",
            "transition_count",
        ],
    )
    plot(out / "null_model_accessibility.png", summary_rows)
    print(f"wrote {out / 'null_model_summary.csv'}")


if __name__ == "__main__":
    main()
