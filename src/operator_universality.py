import argparse
import csv
import os
from pathlib import Path

import numpy as np

from accessibility_rg import regime_signature, signature_from_probs, transition_counts
from abm_flux_network import graph_metrics
from phase_transition_sim import Params, initial_population, make_landscape, niche_occupancy, reproduce
from soft_accessibility_rg import (
    coherence,
    fit_vstar,
    make_landmarks,
    residual_band,
    soft_transition_metrics,
)

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")


def parse_float_grid(text):
    return [float(item) for item in text.split(",") if item.strip()]


def write_rows(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def simulate(mutation, args, rep):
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
    return np.asarray(samples), np.asarray(phi_values), niches


def cosine_memberships(samples, landmarks, epsilon):
    s = samples / (np.linalg.norm(samples, axis=1, keepdims=True) + 1e-12)
    l = landmarks / (np.linalg.norm(landmarks, axis=1, keepdims=True) + 1e-12)
    dist = 1.0 - np.clip(s @ l.T, 0.0, 1.0)
    weights = np.exp(-(dist * dist) / (2.0 * epsilon * epsilon + 1e-12)) + 1e-12
    return weights / np.sum(weights, axis=1, keepdims=True)


def hellinger_memberships(samples, landmarks, epsilon):
    s = np.sqrt(np.maximum(samples, 0.0))
    l = np.sqrt(np.maximum(landmarks, 0.0))
    diff = s[:, None, :] - l[None, :, :]
    dist2 = np.sum(diff * diff, axis=2) / 2.0
    weights = np.exp(-dist2 / (2.0 * epsilon * epsilon + 1e-12)) + 1e-12
    return weights / np.sum(weights, axis=1, keepdims=True)


def pairwise_sqdist(points):
    diff = points[:, None, :] - points[None, :, :]
    return np.sum(diff * diff, axis=2)


def spectral_memberships(samples, landmarks, epsilon):
    points = np.vstack([landmarks, samples])
    n_landmarks = len(landmarks)
    dist2 = pairwise_sqdist(points)
    affinity = np.exp(-dist2 / (2.0 * epsilon * epsilon + 1e-12))
    np.fill_diagonal(affinity, 0.0)
    degree = np.sum(affinity, axis=1)
    norm = 1.0 / np.sqrt(degree + 1e-12)
    laplacian = np.eye(len(points)) - (norm[:, None] * affinity) * norm[None, :]
    eigvals, eigvecs = np.linalg.eigh(laplacian)
    dim = max(1, min(4, len(points) - 1, n_landmarks - 1))
    coords = eigvecs[:, 1 : dim + 1]
    landmark_coords = coords[:n_landmarks]
    sample_coords = coords[n_landmarks:]
    diff = sample_coords[:, None, :] - landmark_coords[None, :, :]
    embed_dist2 = np.sum(diff * diff, axis=2)
    bandwidth = np.median(embed_dist2[embed_dist2 > 0]) if np.any(embed_dist2 > 0) else 1.0
    weights = np.exp(-embed_dist2 / (2.0 * bandwidth + 1e-12)) + 1e-12
    return weights / np.sum(weights, axis=1, keepdims=True)


def diffusion_map_memberships(samples, landmarks, epsilon, diffusion_time=2):
    points = np.vstack([landmarks, samples])
    n_landmarks = len(landmarks)
    dist2 = pairwise_sqdist(points)
    affinity = np.exp(-dist2 / (2.0 * epsilon * epsilon + 1e-12))
    np.fill_diagonal(affinity, 0.0)
    degree = np.sum(affinity, axis=1)
    norm = 1.0 / np.sqrt(degree + 1e-12)
    symmetric = (norm[:, None] * affinity) * norm[None, :]
    eigvals, eigvecs = np.linalg.eigh(symmetric)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    dim = max(1, min(4, len(points) - 1, n_landmarks - 1))
    coords = eigvecs[:, 1 : dim + 1] * (eigvals[1 : dim + 1] ** diffusion_time)
    landmark_coords = coords[:n_landmarks]
    sample_coords = coords[n_landmarks:]
    diff = sample_coords[:, None, :] - landmark_coords[None, :, :]
    diffusion_dist2 = np.sum(diff * diff, axis=2)
    bandwidth = np.median(diffusion_dist2[diffusion_dist2 > 0]) if np.any(diffusion_dist2 > 0) else 1.0
    weights = np.exp(-diffusion_dist2 / (2.0 * bandwidth + 1e-12)) + 1e-12
    return weights / np.sum(weights, axis=1, keepdims=True)


def sinkhorn_distance(p, q, cost, reg=0.05, iters=40):
    p = p + 1e-12
    q = q + 1e-12
    p = p / np.sum(p)
    q = q / np.sum(q)
    kernel = np.exp(-cost / reg)
    u = np.ones_like(p)
    v = np.ones_like(q)
    for _ in range(iters):
        u = p / (kernel @ v + 1e-12)
        v = q / (kernel.T @ u + 1e-12)
    plan = (u[:, None] * kernel) * v[None, :]
    return float(np.sum(plan * cost))


def wasserstein_memberships(samples, landmarks, epsilon, niche_cost):
    dist = np.zeros((len(samples), len(landmarks)))
    for i, sample in enumerate(samples):
        for j, landmark in enumerate(landmarks):
            dist[i, j] = sinkhorn_distance(sample, landmark, niche_cost)
    weights = np.exp(-(dist * dist) / (2.0 * epsilon * epsilon + 1e-12)) + 1e-12
    return weights / np.sum(weights, axis=1, keepdims=True)


def transition_from_memberships(trajectories, membership_fn):
    n = None
    counts = None
    state_mass = None
    for samples in trajectories:
        if len(samples) < 2:
            continue
        w = membership_fn(samples)
        if n is None:
            n = w.shape[1]
            counts = np.zeros((n, n), dtype=float)
            state_mass = np.zeros(n, dtype=float)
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


def hard_metrics(trajectories, epsilon):
    merged_counts = {}
    merged_state_counts = {}
    for samples in trajectories:
        signatures = [regime_signature(signature_from_probs(probs, epsilon)) for probs in samples]
        counts, state_counts = transition_counts(signatures)
        for src, dsts in counts.items():
            merged_counts.setdefault(src, {})
            for dst, value in dsts.items():
                merged_counts[src][dst] = merged_counts[src].get(dst, 0) + value
        for state, value in state_counts.items():
            merged_state_counts[state] = merged_state_counts.get(state, 0) + value
    return graph_metrics(merged_counts, merged_state_counts)


def run_operator(operator, scales, raw, mutations, landmarks, niche_cost=None):
    detail_rows = []
    summary_rows = []
    for scale in scales:
        scale_rows = []
        for mutation in mutations:
            trajectories = raw[mutation]["trajectories"]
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
                    trajectories,
                    lambda samples: wasserstein_memberships(samples, landmarks, scale, niche_cost),
                )
                states = metrics["soft_states"]
            else:
                raise ValueError(operator)

            psi = metrics["net_flux"] / (1.0 + metrics["net_flux"])
            row = {
                "operator": operator,
                "scale": scale,
                "mutation": mutation,
                "mean_phi": float(np.mean(raw[mutation]["phi"])),
                "psi": psi,
                "state_scale": states,
                **metrics,
            }
            detail_rows.append(row)
            scale_rows.append(row)

        fit = fit_vstar(scale_rows)
        residual_mean, residual_std, n_res = residual_band(scale_rows)
        summary_rows.append(
            {
                "operator": operator,
                "scale": scale,
                **fit,
                "residual_mean": residual_mean,
                "residual_std": residual_std,
                "n_residual_points": n_res,
                "mean_psi": float(np.mean([row["psi"] for row in scale_rows])),
                "psi_dynamic_range": float(max(row["psi"] for row in scale_rows) - min(row["psi"] for row in scale_rows)),
                "entropy_dynamic_range": float(
                    max(row["entropy_rate"] for row in scale_rows) - min(row["entropy_rate"] for row in scale_rows)
                ),
                "mean_state_scale": float(np.mean([row["state_scale"] for row in scale_rows])),
            }
        )
    summary_rows = coherence(summary_rows)
    return detail_rows, summary_rows


def plot_summary(path, summary_rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return

    operators = sorted({row["operator"] for row in summary_rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for op in operators:
        rows = sorted([row for row in summary_rows if row["operator"] == op], key=lambda r: r["scale"])
        axes[0].plot([r["scale"] for r in rows], [r["coherence_q"] for r in rows], "o-", label=op)
        axes[1].plot([r["scale"] for r in rows], [r["mean_state_scale"] for r in rows], "o-", label=op)
        axes[2].scatter(
            [r["mean_state_scale"] for r in rows],
            [r["coherence_q"] for r in rows],
            label=op,
        )
    axes[0].set_xscale("log")
    axes[0].set_title("operator coherence")
    axes[0].set_xlabel("operator scale")
    axes[1].set_xscale("log")
    axes[1].set_title("effective state scale")
    axes[1].set_xlabel("operator scale")
    axes[2].set_title("Q vs effective mesoscale")
    axes[2].set_xlabel("mean state scale")
    axes[2].set_ylabel("Q")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description="Operator universality check for soft/hard accessibility coarse-graining.")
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
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="outputs/operator_universality_v1")
    args = parser.parse_args()

    mutations = parse_float_grid(args.mutations)
    raw = {}
    all_samples = []
    first_niches = None
    for mutation in mutations:
        trajectories = []
        phi_values = []
        for rep in range(args.repeats):
            samples, phi, niches = simulate(mutation, args, rep)
            if first_niches is None:
                first_niches = niches
            trajectories.append(samples)
            phi_values.extend(phi.tolist())
            all_samples.extend(samples.tolist())
        raw[mutation] = {"trajectories": trajectories, "phi": phi_values}
        print(f"simulated V={mutation:.4f}, mean_phi={np.mean(phi_values):.3f}")

    landmarks = make_landmarks(np.asarray(all_samples), args.landmarks, args.seed)
    dx = first_niches[:, None, :] - first_niches[None, :, :]
    niche_cost = np.sqrt(np.sum(dx * dx, axis=2))
    niche_cost = niche_cost / (np.max(niche_cost) + 1e-12)

    detail_rows = []
    summary_rows = []
    operators = [item.strip() for item in args.operators.split(",") if item.strip()]
    for operator in operators:
        if operator == "hard":
            scales = parse_float_grid(args.hard_scales)
        elif operator == "wasserstein":
            scales = parse_float_grid(args.wasserstein_scales)
        else:
            scales = parse_float_grid(args.soft_scales)
        detail, summary = run_operator(operator, scales, raw, mutations, landmarks, niche_cost)
        detail_rows.extend(detail)
        summary_rows.extend(summary)
        best = max(summary, key=lambda row: row["coherence_q"])
        print(
            f"{operator}: best scale={best['scale']:.4g}, Q={best['coherence_q']:.3f}, "
            f"state_scale={best['mean_state_scale']:.3f}, V*={best['v_star']:.4f}"
        )

    out = Path(args.out)
    write_rows(
        out / "operator_detail.csv",
        detail_rows,
        [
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
    write_rows(
        out / "operator_summary.csv",
        summary_rows,
        [
            "operator",
            "scale",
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
            "mean_state_scale",
            "vstar_abs_drift",
        ],
    )
    plot_summary(out / "operator_universality.png", summary_rows)
    print(f"wrote {out / 'operator_summary.csv'}")


if __name__ == "__main__":
    main()
