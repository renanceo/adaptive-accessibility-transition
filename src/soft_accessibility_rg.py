import argparse
import csv
import os
from pathlib import Path

import numpy as np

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
    return np.asarray(samples), np.asarray(phi_values)


def make_landmarks(samples, n_landmarks, seed):
    if len(samples) <= n_landmarks:
        return samples.copy()
    try:
        from sklearn.cluster import KMeans

        model = KMeans(n_clusters=n_landmarks, random_state=seed, n_init=10)
        model.fit(samples)
        return model.cluster_centers_
    except ModuleNotFoundError:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(samples), size=n_landmarks, replace=False)
        return samples[idx].copy()


def memberships(samples, landmarks, epsilon):
    diff = samples[:, None, :] - landmarks[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    weights = np.exp(-dist2 / (2.0 * epsilon * epsilon + 1e-12))
    weights = weights + 1e-12
    return weights / np.sum(weights, axis=1, keepdims=True)


def soft_transition_metrics(trajectories, landmarks, epsilon):
    n = len(landmarks)
    counts = np.zeros((n, n), dtype=float)
    state_mass = np.zeros(n, dtype=float)

    for samples in trajectories:
        if len(samples) < 2:
            continue
        w = memberships(samples, landmarks, epsilon)
        state_mass += np.sum(w[:-1], axis=0)
        counts += w[:-1].T @ w[1:]

    total = np.sum(counts)
    if total <= 0:
        return {
            "soft_states": 0.0,
            "net_flux": 0.0,
            "entropy_rate": 0.0,
            "spectral_gap": 0.0,
            "mean_self_transition": 0.0,
            "transition_count": 0.0,
        }

    row_sums = np.sum(counts, axis=1, keepdims=True)
    transition = np.divide(counts, row_sums, out=np.eye(n), where=row_sums > 0)
    pi = np.sum(counts, axis=1) / total
    self_transition = float(np.sum(pi * np.diag(transition)))
    net_flux = 1.0 - self_transition
    entropy_rate = float(-np.sum(pi[:, None] * transition * np.log(transition + 1e-12)))
    eigvals = np.linalg.eigvals(transition.T)
    eigabs = sorted(np.abs(eigvals), reverse=True)
    spectral_gap = float(1.0 - eigabs[1]) if len(eigabs) > 1 else 0.0

    mass_probs = state_mass / (np.sum(state_mass) + 1e-12)
    soft_states = float(np.exp(-np.sum(mass_probs[mass_probs > 0] * np.log(mass_probs[mass_probs > 0]))))

    return {
        "soft_states": soft_states,
        "net_flux": net_flux,
        "entropy_rate": entropy_rate,
        "spectral_gap": spectral_gap,
        "mean_self_transition": self_transition,
        "transition_count": total,
    }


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


def coherence(summary_rows):
    valid_v = [row["v_star"] for row in summary_rows if np.isfinite(row["v_star"])]
    median_v = float(np.median(valid_v)) if valid_v else np.nan
    for row in summary_rows:
        row["vstar_abs_drift"] = abs(row["v_star"] - median_v) if np.isfinite(row["v_star"]) else np.nan

    def z(values, sign=1.0):
        arr = np.asarray(values, dtype=float)
        finite = np.isfinite(arr)
        out = np.zeros_like(arr)
        if np.any(finite):
            sd = np.std(arr[finite])
            out[finite] = 0.0 if sd <= 1e-12 else sign * (arr[finite] - np.mean(arr[finite])) / sd
        out[~finite] = -2.0
        return out

    q = (
        z([row["r2"] for row in summary_rows], 1.0)
        + z([row["vstar_abs_drift"] for row in summary_rows], -1.0)
        + z([row["residual_std"] for row in summary_rows], -1.0)
        + 0.5 * z([row["psi_dynamic_range"] for row in summary_rows], 1.0)
        + 0.5 * z([row["entropy_dynamic_range"] for row in summary_rows], 1.0)
    )
    for row, value in zip(summary_rows, q):
        row["coherence_q"] = float(value)
    return summary_rows


def plot(path, detail_rows, summary_rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    eps = [row["epsilon"] for row in summary_rows]
    axes[0].plot(eps, [row["coherence_q"] for row in summary_rows], "o-")
    best = max(summary_rows, key=lambda row: row["coherence_q"])
    axes[0].axvline(best["epsilon"], color="tab:red", linestyle="--", label=f"eps*={best['epsilon']:g}")
    axes[0].set_xscale("log")
    axes[0].set_title("soft coherence Q")
    axes[0].legend()

    axes[1].plot(eps, [row["v_star"] for row in summary_rows], "o-")
    axes[1].set_xscale("log")
    axes[1].set_title("V*(epsilon)")

    axes[2].errorbar(
        eps,
        [row["residual_mean"] for row in summary_rows],
        yerr=[row["residual_std"] for row in summary_rows],
        fmt="o-",
        capsize=3,
    )
    axes[2].set_xscale("log")
    axes[2].set_title("R(epsilon)")

    for epsilon in sorted({row["epsilon"] for row in detail_rows}):
        subset = [row for row in detail_rows if row["epsilon"] == epsilon]
        subset = sorted(subset, key=lambda row: row["mutation"])
        axes[3].plot([row["mutation"] for row in subset], [row["psi"] for row in subset], "o-", label=f"{epsilon:g}")
    axes[3].set_title("soft Psi(V)")
    axes[3].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel("epsilon" if ax is not axes[3] else "V")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description="Soft coarse-grained accessibility RG using occupancy-vector kernels.")
    parser.add_argument("--epsilons", default="0.03,0.05,0.08,0.12,0.2")
    parser.add_argument("--mutations", default="0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08")
    parser.add_argument("--landmarks", type=int, default=8)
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
    parser.add_argument("--out", default="outputs/soft_accessibility_rg_v1")
    args = parser.parse_args()

    epsilons = parse_float_grid(args.epsilons)
    mutations = parse_float_grid(args.mutations)
    raw = {}
    all_samples = []
    for mutation in mutations:
        trajectories = []
        phi_values = []
        for rep in range(args.repeats):
            samples, phi = simulate_occupancy(mutation, args, rep)
            trajectories.append(samples)
            phi_values.extend(phi.tolist())
            all_samples.extend(samples.tolist())
        raw[mutation] = {"trajectories": trajectories, "phi": phi_values}
        print(f"simulated V={mutation:.4f}, mean_phi={np.mean(phi_values):.3f}")

    landmarks = make_landmarks(np.asarray(all_samples), args.landmarks, args.seed)
    detail_rows = []
    summary_rows = []
    for epsilon in epsilons:
        epsilon_rows = []
        for mutation in mutations:
            metrics = soft_transition_metrics(raw[mutation]["trajectories"], landmarks, epsilon)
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
                "psi_dynamic_range": float(max(row["psi"] for row in epsilon_rows) - min(row["psi"] for row in epsilon_rows)),
                "entropy_dynamic_range": float(
                    max(row["entropy_rate"] for row in epsilon_rows) - min(row["entropy_rate"] for row in epsilon_rows)
                ),
            }
        )
        print(
            f"epsilon={epsilon:g}: V*={fit['v_star']:.4f}, beta={fit['beta']:.3f}, "
            f"R={residual_mean:.3f}"
        )

    summary_rows = coherence(summary_rows)
    out = Path(args.out)
    write_rows(
        out / "soft_rg_detail.csv",
        detail_rows,
        [
            "epsilon",
            "mutation",
            "mean_phi",
            "psi",
            "soft_states",
            "net_flux",
            "entropy_rate",
            "spectral_gap",
            "mean_self_transition",
            "transition_count",
        ],
    )
    write_rows(
        out / "soft_rg_summary.csv",
        summary_rows,
        [
            "epsilon",
            "coherence_q",
            "v_star",
            "beta",
            "r2",
            "residual_mean",
            "residual_std",
            "n_residual_points",
            "mean_psi",
            "psi_dynamic_range",
            "entropy_dynamic_range",
            "vstar_abs_drift",
        ],
    )
    plot(out / "soft_accessibility_rg.png", detail_rows, summary_rows)
    best = max(summary_rows, key=lambda row: row["coherence_q"])
    print(f"epsilon*={best['epsilon']:.4g}, Q={best['coherence_q']:.3f}")
    print(f"wrote {out / 'soft_rg_summary.csv'}")


if __name__ == "__main__":
    main()
