import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")

try:
    from sklearn.neighbors import NearestNeighbors
except ModuleNotFoundError:
    NearestNeighbors = None


@dataclass(frozen=True)
class Params:
    dim: int = 2
    pop_size: int = 500
    gens: int = 200
    mutation: float = 0.05
    selection: float = 5.0
    competition: float = 0.0
    knn_k: int = 10
    niches: int = 5
    niche_span: float = 2.0
    init_span: float = 1.0
    dbscan_eps: float = 0.2
    dbscan_min_samples: int = 10
    seed: int = 1
    measure_clusters: bool = True
    measure_diagnostics: bool = True


def make_landscape(rng, params):
    return rng.uniform(-params.niche_span, params.niche_span, (params.niches, params.dim))


def initial_population(rng, params):
    return rng.uniform(-params.init_span, params.init_span, (params.pop_size, params.dim))


def base_fitness(population, niches, selection):
    dists = np.linalg.norm(population[None, :, :] - niches[:, None, :], axis=2)
    return np.max(np.exp(-selection * dists**2), axis=0)


def local_density(population, k, dim):
    if len(population) <= 1:
        return np.ones(len(population))

    k = min(max(1, k), len(population) - 1)
    if NearestNeighbors is not None:
        nbrs = NearestNeighbors(n_neighbors=k + 1).fit(population)
        dists, _ = nbrs.kneighbors(population)
        mean_dist = np.mean(dists[:, 1:], axis=1)
        return 1.0 / (mean_dist**dim + 1e-12)

    delta = population[:, None, :] - population[None, :, :]
    dists = np.sqrt(np.sum(delta * delta, axis=2))
    dists.sort(axis=1)

    # dists[:, 0] is self-distance. Use the next k neighbors.
    mean_dist = np.mean(dists[:, 1 : k + 1], axis=1)
    return 1.0 / (mean_dist**dim + 1e-12)


def fitness(population, niches, params):
    fit = base_fitness(population, niches, params.selection)
    if params.competition <= 0:
        return fit

    rho = local_density(population, params.knn_k, params.dim)
    scaled_rho = rho / (np.mean(rho) + 1e-12)
    return fit / (1.0 + params.competition * scaled_rho) + 1e-12


def reproduce(rng, population, niches, params):
    fit = fitness(population, niches, params)
    total = np.sum(fit)
    if total <= 0:
        probs = np.full(len(population), 1.0 / len(population))
    else:
        probs = fit / total

    idx = rng.choice(len(population), size=params.pop_size, p=probs)
    new_pop = population[idx].copy()
    new_pop += rng.normal(0, params.mutation, new_pop.shape)
    return new_pop


def dbscan_numpy(points, eps, min_samples):
    n = len(points)
    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    # This O(n^2) distance matrix is fine for the default population size and
    # keeps the experiment runnable without sklearn.
    delta = points[:, None, :] - points[None, :, :]
    neighbors = np.sqrt(np.sum(delta * delta, axis=2)) <= eps

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        seeds = np.flatnonzero(neighbors[i])
        if len(seeds) < min_samples:
            continue

        labels[i] = cluster_id
        queue = list(seeds[seeds != i])
        while queue:
            j = queue.pop()
            if not visited[j]:
                visited[j] = True
                j_neighbors = np.flatnonzero(neighbors[j])
                if len(j_neighbors) >= min_samples:
                    queue.extend(int(k) for k in j_neighbors if labels[k] == -1)
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1

    return labels


def cluster_labels(points, eps, min_samples):
    try:
        from sklearn.cluster import DBSCAN

        return DBSCAN(eps=eps, min_samples=min_samples).fit(points).labels_
    except ModuleNotFoundError:
        return dbscan_numpy(points, eps, min_samples)


def cluster_count(population, params):
    labels = cluster_labels(population, params.dbscan_eps, params.dbscan_min_samples)
    unique = set(labels.tolist())
    return len(unique) - (1 if -1 in unique else 0)


def niche_occupancy(population, niches):
    dists = np.linalg.norm(population[None, :, :] - niches[:, None, :], axis=2)
    nearest = np.argmin(dists, axis=0)
    counts = np.bincount(nearest, minlength=len(niches)).astype(float)
    probs = counts / np.sum(counts)
    active_threshold = min(0.05, 1.0 / len(niches))
    active = int(np.sum(probs > active_threshold))
    entropy = -np.sum(probs[probs > 0] * np.log(probs[probs > 0]))
    effective = float(np.exp(entropy))
    return active, effective, probs


def structure_metrics(population, niches, params, null_samples=20, seed=0):
    dists = np.linalg.norm(population[None, :, :] - niches[:, None, :], axis=2)
    nearest = np.argmin(dists, axis=0)
    nearest_dist = dists[nearest, np.arange(len(population))]
    counts = np.bincount(nearest, minlength=len(niches)).astype(float)
    probs = counts / np.sum(counts)
    entropy = -np.sum(probs[probs > 0] * np.log(probs[probs > 0]))
    effective = float(np.exp(entropy))
    active_threshold = min(0.05, 1.0 / len(niches))

    occupied = np.flatnonzero(probs > active_threshold)
    niche_radii = []
    niche_base_fitness = []
    for niche_id in occupied:
        mask = nearest == niche_id
        if np.any(mask):
            distances = np.linalg.norm(population[mask] - niches[niche_id], axis=1)
            niche_radii.append(float(np.sqrt(np.mean(distances**2))))
            niche_base_fitness.append(float(np.mean(np.exp(-params.selection * distances**2))))

    mean_dist = float(np.mean(nearest_dist))
    rms_dist = float(np.sqrt(np.mean(nearest_dist**2)))
    mean_radius = float(np.mean(niche_radii)) if niche_radii else np.nan
    mean_niche_base_fitness = float(np.mean(niche_base_fitness)) if niche_base_fitness else np.nan
    within_radius_fraction = float(np.mean(nearest_dist <= params.mutation * 3.0))

    mins = np.min(niches, axis=0) - params.mutation * params.gens * 0.1
    maxs = np.max(niches, axis=0) + params.mutation * params.gens * 0.1
    rng = np.random.default_rng(seed)
    null_mean_dists = []
    null_effective = []
    for _ in range(null_samples):
        null_pop = rng.uniform(mins, maxs, size=population.shape)
        null_dists = np.linalg.norm(null_pop[None, :, :] - niches[:, None, :], axis=2)
        null_nearest = np.argmin(null_dists, axis=0)
        null_nearest_dist = null_dists[null_nearest, np.arange(len(null_pop))]
        null_counts = np.bincount(null_nearest, minlength=len(niches)).astype(float)
        null_probs = null_counts / np.sum(null_counts)
        null_entropy = -np.sum(null_probs[null_probs > 0] * np.log(null_probs[null_probs > 0]))
        null_mean_dists.append(float(np.mean(null_nearest_dist)))
        null_effective.append(float(np.exp(null_entropy)))

    null_mean_dist = float(np.mean(null_mean_dists))
    null_effective_mean = float(np.mean(null_effective))
    structure_index = mean_dist / (null_mean_dist + 1e-12)

    return {
        "phi": effective / len(niches),
        "active_niches": int(len(occupied)),
        "effective_niches": effective,
        "mean_nearest_niche_distance": mean_dist,
        "rms_nearest_niche_distance": rms_dist,
        "occupied_niche_radius": mean_radius,
        "mean_niche_base_fitness": mean_niche_base_fitness,
        "within_3mutation_radius_fraction": within_radius_fraction,
        "null_mean_nearest_niche_distance": null_mean_dist,
        "null_effective_niches": null_effective_mean,
        "structure_index": structure_index,
    }


def run_once(params):
    rng = np.random.default_rng(params.seed)
    niches = make_landscape(rng, params)
    population = initial_population(rng, params)
    history = []

    for gen in range(params.gens):
        population = reproduce(rng, population, niches, params)
        active, effective, occupancy = niche_occupancy(population, niches)
        row = {
            "generation": gen + 1,
            "clusters": cluster_count(population, params) if params.measure_clusters else -1,
            "active_niches": active,
            "effective_niches": effective,
            "occupancy": occupancy,
        }
        if params.measure_diagnostics:
            fit = fitness(population, niches, params)
            base_fit = base_fitness(population, niches, params.selection)
            density = local_density(population, params.knn_k, params.dim)
            row.update(
                {
                    "mean_fitness": float(np.mean(fit)),
                    "max_fitness": float(np.max(fit)),
                    "mean_base_fitness": float(np.mean(base_fit)),
                    "mean_density": float(np.mean(density)),
                }
            )
        else:
            row.update(
                {
                    "mean_fitness": np.nan,
                    "max_fitness": np.nan,
                    "mean_base_fitness": np.nan,
                    "mean_density": np.nan,
                }
            )
        history.append(
            row
        )

    return niches, population, history


def summarize_history(history, tail=50):
    window = history[-min(tail, len(history)) :]
    return {
        "clusters_mean": float(np.mean([row["clusters"] for row in window])),
        "clusters_std": float(np.std([row["clusters"] for row in window])),
        "active_niches_mean": float(np.mean([row["active_niches"] for row in window])),
        "effective_niches_mean": float(np.mean([row["effective_niches"] for row in window])),
        "mean_fitness": float(np.mean([row["mean_fitness"] for row in window])),
        "mean_base_fitness": float(np.mean([row["mean_base_fitness"] for row in window])),
        "mean_density": float(np.mean([row["mean_density"] for row in window])),
    }


def write_history(path, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        fieldnames = [
            "generation",
            "clusters",
            "active_niches",
            "effective_niches",
            "mean_fitness",
            "max_fitness",
            "mean_base_fitness",
            "mean_density",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({name: row[name] for name in fieldnames})


def write_scan(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        fieldnames = [
            "mutation",
            "selection",
            "competition",
            "replicate",
            "clusters_mean",
            "clusters_std",
            "active_niches_mean",
            "effective_niches_mean",
            "mean_fitness",
            "mean_base_fitness",
            "mean_density",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_scan_heatmaps(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped scan heatmap output.")
        return

    mutations = sorted({row["mutation"] for row in rows})
    selections = sorted({row["selection"] for row in rows})
    metrics = ["clusters_mean", "effective_niches_mean", "mean_fitness"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        grid = np.zeros((len(selections), len(mutations)))
        for i, selection in enumerate(selections):
            for j, mutation in enumerate(mutations):
                values = [
                    row[metric]
                    for row in rows
                    if row["selection"] == selection and row["mutation"] == mutation
                ]
                grid[i, j] = np.mean(values)

        image = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(metric)
        ax.set_xlabel("mutation V")
        ax.set_ylabel("selection S")
        ax.set_xticks(range(len(mutations)), [f"{v:g}" for v in mutations], rotation=45)
        ax.set_yticks(range(len(selections)), [f"{v:g}" for v in selections])
        fig.colorbar(image, ax=ax, shrink=0.85)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


def plot_history(path, history):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped plot output.")
        return

    gens = [row["generation"] for row in history]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
    axes[0].plot(gens, [row["clusters"] for row in history], label="DBSCAN clusters")
    axes[0].plot(gens, [row["active_niches"] for row in history], label="active niches")
    axes[0].set_ylabel("diversity")
    axes[0].legend()
    axes[1].plot(gens, [row["effective_niches"] for row in history], color="tab:green")
    axes[1].set_ylabel("effective niches")
    axes[2].plot(gens, [row["mean_fitness"] for row in history], color="tab:red")
    axes[2].set_ylabel("mean fitness")
    axes[2].set_xlabel("generation")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


def plot_state(path, population, niches, params):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped state plot output.")
        return

    density = local_density(population, params.knn_k, params.dim)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    scatter = axes[0].scatter(
        population[:, 0],
        population[:, 1],
        c=density,
        s=8,
        alpha=0.65,
        cmap="magma",
    )
    axes[0].scatter(niches[:, 0], niches[:, 1], c="cyan", marker="x", s=45, linewidths=1.5)
    axes[0].set_title("Population and niches")
    axes[0].set_xlabel("trait 1")
    axes[0].set_ylabel("trait 2")
    fig.colorbar(scatter, ax=axes[0], shrink=0.85, label="local density")

    axes[1].hist(density, bins=30, color="tab:gray", edgecolor="white")
    axes[1].set_title("Local density distribution")
    axes[1].set_xlabel("density")
    axes[1].set_ylabel("count")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


def compute_phase_grids(mutations, selections, args):
    phi = np.zeros((len(selections), len(mutations)))
    phi_var = np.zeros_like(phi)
    rows = []

    for i, selection in enumerate(selections):
        for j, mutation in enumerate(mutations):
            values = []
            for rep in range(args.repeats):
                params = Params(
                    pop_size=args.pop_size,
                    gens=args.gens,
                    mutation=mutation,
                    selection=selection,
                    competition=args.competition,
                    knn_k=args.knn_k,
                    niches=args.niches,
                    seed=args.seed + rep,
                    measure_clusters=False,
                    measure_diagnostics=False,
                )
                _, _, history = run_once(params)
                summary = summarize_history(history, tail=args.tail)
                order_parameter = summary["effective_niches_mean"] / params.niches
                values.append(order_parameter)
                rows.append(
                    {
                        "mutation": mutation,
                        "selection": selection,
                        "competition": args.competition,
                        "replicate": rep,
                        "phi": order_parameter,
                        "effective_niches_mean": summary["effective_niches_mean"],
                        "active_niches_mean": summary["active_niches_mean"],
                        "mean_base_fitness": summary["mean_base_fitness"],
                    }
                )

            phi[i, j] = np.mean(values)
            phi_var[i, j] = np.var(values, ddof=1) if len(values) > 1 else 0.0
            print(
                f"S={selection:.4f} V={mutation:.4f} L={args.competition:.4f}: "
                f"phi={phi[i, j]:.3f}, var={phi_var[i, j]:.5f}"
            )

    return phi, phi_var, rows


def compute_derivative(phi, mutations):
    dphi = np.zeros_like(phi)
    if len(mutations) < 2:
        return dphi
    for i in range(phi.shape[0]):
        dphi[i] = np.gradient(phi[i], mutations)
    return dphi


def extract_phase_boundary(dphi, phi_var, mutations, selections):
    rows = []
    for i, selection in enumerate(selections):
        response_idx = int(np.argmax(dphi[i]))
        fluctuation_idx = int(np.argmax(phi_var[i]))
        rows.append(
            {
                "selection": selection,
                "v_crit_response": mutations[response_idx],
                "max_dphi_dv": float(dphi[i, response_idx]),
                "v_crit_fluctuation": mutations[fluctuation_idx],
                "max_phi_var": float(phi_var[i, fluctuation_idx]),
            }
        )
    return rows


def write_matrix_csv(path, row_values, col_values, matrix, row_name, col_name, value_name):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([row_name, *[f"{col_name}={value:g}" for value in col_values]])
        for row_value, row in zip(row_values, matrix):
            writer.writerow([row_value, *row.tolist()])


def write_rows_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_phase_results(path, mutations, selections, phi, dphi, phi_var, boundary_rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped phase plot output.")
        return

    boundary_s = [row["selection"] for row in boundary_rows]
    boundary_v = [row["v_crit_response"] for row in boundary_rows]
    var_boundary_v = [row["v_crit_fluctuation"] for row in boundary_rows]
    extent = [mutations[0], mutations[-1], selections[0], selections[-1]]

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))

    im0 = axes[0].imshow(phi, aspect="auto", origin="lower", extent=extent, cmap="viridis")
    axes[0].set_title("Order parameter phi")
    axes[0].set_xlabel("mutation V")
    axes[0].set_ylabel("selection S")
    fig.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].imshow(dphi, aspect="auto", origin="lower", extent=extent, cmap="magma")
    axes[1].plot(boundary_v, boundary_s, "o-", color="cyan", linewidth=1.5, markersize=4)
    axes[1].set_title("Response dphi/dV")
    axes[1].set_xlabel("mutation V")
    axes[1].set_ylabel("selection S")
    fig.colorbar(im1, ax=axes[1], shrink=0.85)

    im2 = axes[2].imshow(phi_var, aspect="auto", origin="lower", extent=extent, cmap="plasma")
    axes[2].plot(var_boundary_v, boundary_s, "o-", color="white", linewidth=1.5, markersize=4)
    axes[2].set_title("Fluctuation Var(phi)")
    axes[2].set_xlabel("mutation V")
    axes[2].set_ylabel("selection S")
    fig.colorbar(im2, ax=axes[2], shrink=0.85)

    axes[3].plot(boundary_s, boundary_v, "o-", label="max dphi/dV")
    axes[3].plot(boundary_s, var_boundary_v, "s--", label="max Var(phi)")
    axes[3].set_title("Phase boundary")
    axes[3].set_xlabel("selection S")
    axes[3].set_ylabel("critical mutation V*")
    axes[3].legend()

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def fit_lambda_scaling(boundary_rows):
    fits = []
    selections = sorted({row["selection"] for row in boundary_rows})
    for selection in selections:
        points = [
            row
            for row in boundary_rows
            if row["selection"] == selection and row["lambda"] > 0 and row["v_crit_response"] > 0
        ]
        if len(points) < 2:
            continue

        x = np.log([row["lambda"] for row in points])
        y = np.log([row["v_crit_response"] for row in points])
        beta, log_a = np.polyfit(x, y, deg=1)
        predicted = log_a + beta * x
        ss_res = float(np.sum((y - predicted) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        fits.append(
            {
                "selection": selection,
                "a": float(np.exp(log_a)),
                "beta": float(beta),
                "r2": r2,
                "n_points": len(points),
            }
        )
    return fits


def plot_lambda_scaling(path, boundary_rows, fit_rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped lambda scaling plot output.")
        return

    selections = sorted({row["selection"] for row in boundary_rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for selection in selections:
        rows = sorted(
            [row for row in boundary_rows if row["selection"] == selection],
            key=lambda row: row["lambda"],
        )
        lambdas = [row["lambda"] for row in rows]
        v_response = [row["v_crit_response"] for row in rows]
        v_fluctuation = [row["v_crit_fluctuation"] for row in rows]
        axes[0].plot(lambdas, v_response, "o-", label=f"S={selection:g} response")
        axes[0].plot(lambdas, v_fluctuation, "s--", alpha=0.55, label=f"S={selection:g} fluct.")

        positive = [row for row in rows if row["lambda"] > 0 and row["v_crit_response"] > 0]
        if positive:
            xs = np.array([row["lambda"] for row in positive])
            ys = np.array([row["v_crit_response"] for row in positive])
            axes[1].plot(xs, ys, "o-", label=f"S={selection:g}")

            fit = next((row for row in fit_rows if row["selection"] == selection), None)
            if fit is not None:
                xfit = np.geomspace(np.min(xs), np.max(xs), 100)
                yfit = fit["a"] * xfit ** fit["beta"]
                axes[1].plot(xfit, yfit, "--", alpha=0.7)

    axes[0].set_title("Critical mutation vs lambda")
    axes[0].set_xlabel("lambda")
    axes[0].set_ylabel("V*")
    axes[0].legend(fontsize=7)

    axes[1].set_title("Scaling fit, response boundary")
    axes[1].set_xlabel("lambda")
    axes[1].set_ylabel("V*")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def plot_size_scaling(path, mutations, pop_sizes, phi, dphi, phi_var, boundary_rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped size scaling plot output.")
        return

    boundary_n = [row["pop_size"] for row in boundary_rows]
    boundary_v = [row["v_crit_response"] for row in boundary_rows]
    var_boundary_v = [row["v_crit_fluctuation"] for row in boundary_rows]
    extent = [mutations[0], mutations[-1], pop_sizes[0], pop_sizes[-1]]

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))

    im0 = axes[0].imshow(phi, aspect="auto", origin="lower", extent=extent, cmap="viridis")
    axes[0].set_title("Order parameter phi")
    axes[0].set_xlabel("mutation V")
    axes[0].set_ylabel("population size N")
    fig.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].imshow(dphi, aspect="auto", origin="lower", extent=extent, cmap="magma")
    axes[1].plot(boundary_v, boundary_n, "o-", color="cyan", linewidth=1.5, markersize=4)
    axes[1].set_title("Response dphi/dV")
    axes[1].set_xlabel("mutation V")
    axes[1].set_ylabel("population size N")
    fig.colorbar(im1, ax=axes[1], shrink=0.85)

    im2 = axes[2].imshow(phi_var, aspect="auto", origin="lower", extent=extent, cmap="plasma")
    axes[2].plot(var_boundary_v, boundary_n, "o-", color="white", linewidth=1.5, markersize=4)
    axes[2].set_title("Fluctuation Var(phi)")
    axes[2].set_xlabel("mutation V")
    axes[2].set_ylabel("population size N")
    fig.colorbar(im2, ax=axes[2], shrink=0.85)

    axes[3].plot(boundary_n, boundary_v, "o-", label="max dphi/dV")
    axes[3].plot(boundary_n, var_boundary_v, "s--", label="max Var(phi)")
    axes[3].set_title("Finite-size check")
    axes[3].set_xlabel("population size N")
    axes[3].set_ylabel("critical mutation V*")
    axes[3].legend()

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def plot_niche_scaling(path, mutations, niche_counts, phi, dphi, phi_var, boundary_rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped niche scaling plot output.")
        return

    boundary_e = [row["niches"] for row in boundary_rows]
    boundary_v = [row["v_crit_response"] for row in boundary_rows]
    var_boundary_v = [row["v_crit_fluctuation"] for row in boundary_rows]
    extent = [mutations[0], mutations[-1], niche_counts[0], niche_counts[-1]]

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))

    im0 = axes[0].imshow(phi, aspect="auto", origin="lower", extent=extent, cmap="viridis")
    axes[0].set_title("Order parameter phi")
    axes[0].set_xlabel("mutation V")
    axes[0].set_ylabel("niche count E")
    fig.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].imshow(dphi, aspect="auto", origin="lower", extent=extent, cmap="magma")
    axes[1].plot(boundary_v, boundary_e, "o-", color="cyan", linewidth=1.5, markersize=4)
    axes[1].set_title("Response dphi/dV")
    axes[1].set_xlabel("mutation V")
    axes[1].set_ylabel("niche count E")
    fig.colorbar(im1, ax=axes[1], shrink=0.85)

    im2 = axes[2].imshow(phi_var, aspect="auto", origin="lower", extent=extent, cmap="plasma")
    axes[2].plot(var_boundary_v, boundary_e, "o-", color="white", linewidth=1.5, markersize=4)
    axes[2].set_title("Fluctuation Var(phi)")
    axes[2].set_xlabel("mutation V")
    axes[2].set_ylabel("niche count E")
    fig.colorbar(im2, ax=axes[2], shrink=0.85)

    axes[3].plot(boundary_e, boundary_v, "o-", label="max dphi/dV")
    axes[3].plot(boundary_e, var_boundary_v, "s--", label="max Var(phi)")
    axes[3].set_title("Niche resolution check")
    axes[3].set_xlabel("niche count E")
    axes[3].set_ylabel("critical mutation V*")
    axes[3].legend()

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def plot_structure_results(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped structure plot output.")
        return

    keys = [
        "phi",
        "structure_index",
        "mean_nearest_niche_distance",
        "occupied_niche_radius",
        "mean_niche_base_fitness",
    ]
    grouped = {}
    for row in rows:
        label = f"L={row['competition']:g}"
        grouped.setdefault(label, []).append(row)

    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4))
    for ax, key in zip(axes, keys):
        for label, label_rows in grouped.items():
            label_rows = sorted(label_rows, key=lambda item: item["mutation"])
            mutations = sorted({row["mutation"] for row in label_rows})
            means = []
            errors = []
            for mutation in mutations:
                values = [row[key] for row in label_rows if row["mutation"] == mutation]
                means.append(float(np.mean(values)))
                errors.append(float(np.std(values)))
            ax.errorbar(mutations, means, yerr=errors, marker="o", capsize=3, label=label)
        ax.set_title(key)
        ax.set_xlabel("mutation V")
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("mean +/- sd")
    axes[0].legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def plot_structure_validity_map(path, rows, phi_threshold=0.6, structure_threshold=0.6):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped structure validity map output.")
        return

    mutations = sorted({row["mutation"] for row in rows})
    competitions = sorted({row["competition"] for row in rows})
    metrics = [
        ("phi", "Order parameter phi"),
        ("structure_index", "Structure index"),
        ("mean_niche_base_fitness", "Mean niche fitness"),
        ("validity", "Valid structured diversity"),
    ]

    grids = {}
    for metric, _ in metrics:
        grids[metric] = np.zeros((len(competitions), len(mutations)))

    for i, competition in enumerate(competitions):
        for j, mutation in enumerate(mutations):
            subset = [
                row
                for row in rows
                if row["competition"] == competition and row["mutation"] == mutation
            ]
            if not subset:
                grids["phi"][i, j] = np.nan
                grids["structure_index"][i, j] = np.nan
                grids["mean_niche_base_fitness"][i, j] = np.nan
                grids["validity"][i, j] = np.nan
                continue

            phi = float(np.mean([row["phi"] for row in subset]))
            structure_index = float(np.mean([row["structure_index"] for row in subset]))
            base_fitness = float(np.mean([row["mean_niche_base_fitness"] for row in subset]))
            grids["phi"][i, j] = phi
            grids["structure_index"][i, j] = structure_index
            grids["mean_niche_base_fitness"][i, j] = base_fitness
            grids["validity"][i, j] = float(
                phi >= phi_threshold and structure_index <= structure_threshold
            )

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.6))
    for ax, (metric, title) in zip(axes, metrics):
        cmap = "Greens" if metric == "validity" else "viridis"
        image = ax.imshow(grids[metric], origin="lower", aspect="auto", cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("mutation V")
        ax.set_ylabel("lambda")
        ax.set_xticks(range(len(mutations)), [f"{v:g}" for v in mutations], rotation=45)
        ax.set_yticks(range(len(competitions)), [f"{v:g}" for v in competitions])
        fig.colorbar(image, ax=ax, shrink=0.85)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def aggregate_structure_rows(rows):
    grouped = {}
    for row in rows:
        key = (row["competition"], row["mutation"], row["selection"])
        grouped.setdefault(key, []).append(row)

    agg = []
    metric_names = [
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
    for (competition, mutation, selection), subset in sorted(grouped.items()):
        row = {
            "competition": competition,
            "mutation": mutation,
            "selection": selection,
            "repeats": len(subset),
        }
        for metric in metric_names:
            values = [item[metric] for item in subset]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
        agg.append(row)
    return agg


def parse_float_grid(text):
    return [float(item) for item in text.split(",") if item.strip()]


def command_run(args):
    params = Params(
        pop_size=args.pop_size,
        gens=args.gens,
        mutation=args.mutation,
        selection=args.selection,
        competition=args.competition,
        knn_k=args.knn_k,
        niches=args.niches,
        seed=args.seed,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
    )
    niches, population, history = run_once(params)
    out_dir = Path(args.out)
    write_history(out_dir / "history.csv", history)
    plot_history(out_dir / "history.png", history)
    plot_state(out_dir / "state.png", population, niches, params)
    summary = summarize_history(history)
    print("single run summary:")
    for key, value in summary.items():
        print(f"  {key}: {value:.4f}")
    print(f"wrote {out_dir / 'history.csv'}")


def command_scan(args):
    mutations = parse_float_grid(args.mutations)
    selections = parse_float_grid(args.selections)
    competitions = parse_float_grid(args.competitions)
    rows = []

    for mutation in mutations:
        for selection in selections:
            for competition in competitions:
                for rep in range(args.repeats):
                    params = Params(
                        pop_size=args.pop_size,
                        gens=args.gens,
                        mutation=mutation,
                        selection=selection,
                        competition=competition,
                        knn_k=args.knn_k,
                        niches=args.niches,
                        seed=args.seed + rep,
                        dbscan_eps=args.dbscan_eps,
                        dbscan_min_samples=args.dbscan_min_samples,
                    )
                    _, _, history = run_once(params)
                    summary = summarize_history(history, tail=args.tail)
                    rows.append(
                        {
                            "mutation": mutation,
                            "selection": selection,
                            "competition": competition,
                            "replicate": rep,
                            **summary,
                        }
                    )
                    print(
                        f"V={mutation:.4f} S={selection:.4f} L={competition:.4f} rep={rep}: "
                        f"D={summary['clusters_mean']:.2f}, "
                        f"N_eff={summary['effective_niches_mean']:.2f}, "
                        f"fit={summary['mean_fitness']:.3f}"
                    )

    out_path = Path(args.out) / "scan.csv"
    write_scan(out_path, rows)
    plot_scan_heatmaps(Path(args.out) / "scan_heatmaps.png", rows)
    print(f"wrote {out_path}")


def command_sanity(args):
    cases = [
        ("neutral", Params(pop_size=args.pop_size, gens=args.gens, mutation=0.05, selection=0.0, niches=5, seed=args.seed)),
        ("no_mutation", Params(pop_size=args.pop_size, gens=args.gens, mutation=0.0, selection=5.0, niches=5, seed=args.seed)),
        ("many_niches_no_competition", Params(pop_size=args.pop_size, gens=args.gens, mutation=0.05, selection=5.0, niches=50, seed=args.seed)),
        (
            "many_niches_local_competition",
            Params(
                pop_size=args.pop_size,
                gens=args.gens,
                mutation=0.05,
                selection=5.0,
                competition=args.competition,
                knn_k=args.knn_k,
                niches=50,
                seed=args.seed,
            ),
        ),
    ]

    for name, params in cases:
        _, _, history = run_once(params)
        summary = summarize_history(history, tail=min(50, args.gens))
        print(f"\n{name}")
        print(
            f"  V={params.mutation:g} S={params.selection:g} "
            f"E={params.niches} L={params.competition:g} K={params.knn_k}"
        )
        print(f"  clusters: {summary['clusters_mean']:.2f} +/- {summary['clusters_std']:.2f}")
        print(f"  active niches: {summary['active_niches_mean']:.2f}")
        print(f"  effective niches: {summary['effective_niches_mean']:.2f}")
        print(f"  base fitness: {summary['mean_base_fitness']:.3f}")


def command_phase(args):
    mutations = parse_float_grid(args.mutations)
    selections = parse_float_grid(args.selections)
    out_dir = Path(args.out)

    phi, phi_var, replicate_rows = compute_phase_grids(mutations, selections, args)
    dphi = compute_derivative(phi, mutations)
    boundary_rows = extract_phase_boundary(dphi, phi_var, mutations, selections)

    write_matrix_csv(out_dir / "phi_grid.csv", selections, mutations, phi, "selection", "mutation", "phi")
    write_matrix_csv(out_dir / "dphi_dv_grid.csv", selections, mutations, dphi, "selection", "mutation", "dphi_dv")
    write_matrix_csv(out_dir / "phi_var_grid.csv", selections, mutations, phi_var, "selection", "mutation", "phi_var")
    write_rows_csv(
        out_dir / "phase_replicates.csv",
        replicate_rows,
        [
            "mutation",
            "selection",
            "competition",
            "replicate",
            "phi",
            "effective_niches_mean",
            "active_niches_mean",
            "mean_base_fitness",
        ],
    )
    write_rows_csv(
        out_dir / "phase_boundary.csv",
        boundary_rows,
        [
            "selection",
            "v_crit_response",
            "max_dphi_dv",
            "v_crit_fluctuation",
            "max_phi_var",
        ],
    )
    plot_phase_results(out_dir / "phase_results.png", mutations, selections, phi, dphi, phi_var, boundary_rows)

    print("\nphase boundary:")
    for row in boundary_rows:
        print(
            f"  S={row['selection']:.4f}: "
            f"V*_response={row['v_crit_response']:.4f}, "
            f"V*_fluctuation={row['v_crit_fluctuation']:.4f}"
        )
    print(f"wrote {out_dir / 'phase_boundary.csv'}")


def command_lambda_scan(args):
    mutations = parse_float_grid(args.mutations)
    selections = parse_float_grid(args.selections)
    lambdas = parse_float_grid(args.lambdas)
    out_dir = Path(args.out)
    all_boundary_rows = []

    for competition in lambdas:
        print(f"\n=== lambda={competition:g} ===")
        lambda_args = argparse.Namespace(**vars(args))
        lambda_args.competition = competition
        lambda_dir = out_dir / f"lambda_{competition:g}".replace(".", "p")

        phi, phi_var, replicate_rows = compute_phase_grids(mutations, selections, lambda_args)
        dphi = compute_derivative(phi, mutations)
        boundary_rows = extract_phase_boundary(dphi, phi_var, mutations, selections)

        write_matrix_csv(lambda_dir / "phi_grid.csv", selections, mutations, phi, "selection", "mutation", "phi")
        write_matrix_csv(
            lambda_dir / "dphi_dv_grid.csv",
            selections,
            mutations,
            dphi,
            "selection",
            "mutation",
            "dphi_dv",
        )
        write_matrix_csv(
            lambda_dir / "phi_var_grid.csv",
            selections,
            mutations,
            phi_var,
            "selection",
            "mutation",
            "phi_var",
        )
        write_rows_csv(
            lambda_dir / "phase_replicates.csv",
            replicate_rows,
            [
                "mutation",
                "selection",
                "competition",
                "replicate",
                "phi",
                "effective_niches_mean",
                "active_niches_mean",
                "mean_base_fitness",
            ],
        )

        for row in boundary_rows:
            row = {"lambda": competition, **row}
            all_boundary_rows.append(row)
        write_rows_csv(
            lambda_dir / "phase_boundary.csv",
            [{"lambda": competition, **row} for row in boundary_rows],
            [
                "lambda",
                "selection",
                "v_crit_response",
                "max_dphi_dv",
                "v_crit_fluctuation",
                "max_phi_var",
            ],
        )
        plot_phase_results(lambda_dir / "phase_results.png", mutations, selections, phi, dphi, phi_var, boundary_rows)

    fit_rows = fit_lambda_scaling(all_boundary_rows)
    write_rows_csv(
        out_dir / "lambda_phase_boundary.csv",
        all_boundary_rows,
        [
            "lambda",
            "selection",
            "v_crit_response",
            "max_dphi_dv",
            "v_crit_fluctuation",
            "max_phi_var",
        ],
    )
    write_rows_csv(
        out_dir / "lambda_scaling_fit.csv",
        fit_rows,
        ["selection", "a", "beta", "r2", "n_points"],
    )
    plot_lambda_scaling(out_dir / "lambda_scaling.png", all_boundary_rows, fit_rows)

    print("\nlambda scaling fit: V* = a * lambda^beta")
    for row in fit_rows:
        print(
            f"  S={row['selection']:.4f}: "
            f"a={row['a']:.5f}, beta={row['beta']:.3f}, R2={row['r2']:.3f}"
        )
    print(f"wrote {out_dir / 'lambda_phase_boundary.csv'}")


def command_structure_check(args):
    mutations = parse_float_grid(args.mutations)
    competitions = parse_float_grid(args.competitions)
    out_dir = Path(args.out)
    rows = []

    for competition in competitions:
        for mutation in mutations:
            values = []
            for rep in range(args.repeats):
                params = Params(
                    pop_size=args.pop_size,
                    gens=args.gens,
                    mutation=mutation,
                    selection=args.selection,
                    competition=competition,
                    knn_k=args.knn_k,
                    niches=args.niches,
                    seed=args.seed + rep,
                    measure_clusters=False,
                    measure_diagnostics=False,
                )
                niches, population, _ = run_once(params)
                metrics = structure_metrics(
                    population,
                    niches,
                    params,
                    null_samples=args.null_samples,
                    seed=args.seed + 10000 + rep,
                )
                row = {
                    "mutation": mutation,
                    "selection": args.selection,
                    "competition": competition,
                    "replicate": rep,
                    **metrics,
                }
                rows.append(row)
                values.append(metrics)

            print(
                f"L={competition:.4f} V={mutation:.4f}: "
                f"phi={np.mean([v['phi'] for v in values]):.3f}, "
                f"structure_index={np.mean([v['structure_index'] for v in values]):.3f}, "
                f"dist={np.mean([v['mean_nearest_niche_distance'] for v in values]):.3f}, "
                f"base_fit={np.mean([v['mean_niche_base_fitness'] for v in values]):.3f}"
            )

    fieldnames = [
        "mutation",
        "selection",
        "competition",
        "replicate",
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
    write_rows_csv(out_dir / "structure_metrics.csv", rows, fieldnames)
    aggregate_rows = aggregate_structure_rows(rows)
    aggregate_fieldnames = list(aggregate_rows[0].keys()) if aggregate_rows else []
    if aggregate_fieldnames:
        write_rows_csv(out_dir / "structure_summary.csv", aggregate_rows, aggregate_fieldnames)
    plot_structure_results(out_dir / "structure_results.png", rows)
    plot_structure_validity_map(
        out_dir / "structure_validity_map.png",
        rows,
        phi_threshold=args.phi_threshold,
        structure_threshold=args.structure_threshold,
    )
    print(f"wrote {out_dir / 'structure_metrics.csv'}")


def command_size_scan(args):
    mutations = parse_float_grid(args.mutations)
    pop_sizes = [int(value) for value in parse_float_grid(args.pop_sizes)]
    out_dir = Path(args.out)
    phi = np.zeros((len(pop_sizes), len(mutations)))
    phi_var = np.zeros_like(phi)
    replicate_rows = []

    for i, pop_size in enumerate(pop_sizes):
        for j, mutation in enumerate(mutations):
            values = []
            for rep in range(args.repeats):
                params = Params(
                    pop_size=pop_size,
                    gens=args.gens,
                    mutation=mutation,
                    selection=args.selection,
                    competition=args.competition,
                    knn_k=args.knn_k,
                    niches=args.niches,
                    seed=args.seed + rep,
                    measure_clusters=False,
                    measure_diagnostics=False,
                )
                _, _, history = run_once(params)
                summary = summarize_history(history, tail=args.tail)
                order_parameter = summary["effective_niches_mean"] / params.niches
                values.append(order_parameter)
                replicate_rows.append(
                    {
                        "pop_size": pop_size,
                        "mutation": mutation,
                        "selection": args.selection,
                        "competition": args.competition,
                        "replicate": rep,
                        "phi": order_parameter,
                        "effective_niches_mean": summary["effective_niches_mean"],
                        "active_niches_mean": summary["active_niches_mean"],
                    }
                )

            phi[i, j] = np.mean(values)
            phi_var[i, j] = np.var(values, ddof=1) if len(values) > 1 else 0.0
            print(
                f"N={pop_size} V={mutation:.4f}: "
                f"phi={phi[i, j]:.3f}, var={phi_var[i, j]:.5f}"
            )

    dphi = compute_derivative(phi, mutations)
    boundary_rows = []
    for i, pop_size in enumerate(pop_sizes):
        response_idx = int(np.argmax(dphi[i]))
        fluctuation_idx = int(np.argmax(phi_var[i]))
        boundary_rows.append(
            {
                "pop_size": pop_size,
                "v_crit_response": mutations[response_idx],
                "max_dphi_dv": float(dphi[i, response_idx]),
                "v_crit_fluctuation": mutations[fluctuation_idx],
                "max_phi_var": float(phi_var[i, fluctuation_idx]),
            }
        )

    write_matrix_csv(out_dir / "size_phi_grid.csv", pop_sizes, mutations, phi, "pop_size", "mutation", "phi")
    write_matrix_csv(out_dir / "size_dphi_dv_grid.csv", pop_sizes, mutations, dphi, "pop_size", "mutation", "dphi_dv")
    write_matrix_csv(out_dir / "size_phi_var_grid.csv", pop_sizes, mutations, phi_var, "pop_size", "mutation", "phi_var")
    write_rows_csv(
        out_dir / "size_phase_replicates.csv",
        replicate_rows,
        [
            "pop_size",
            "mutation",
            "selection",
            "competition",
            "replicate",
            "phi",
            "effective_niches_mean",
            "active_niches_mean",
        ],
    )
    write_rows_csv(
        out_dir / "size_phase_boundary.csv",
        boundary_rows,
        [
            "pop_size",
            "v_crit_response",
            "max_dphi_dv",
            "v_crit_fluctuation",
            "max_phi_var",
        ],
    )
    plot_size_scaling(out_dir / "size_scaling.png", mutations, pop_sizes, phi, dphi, phi_var, boundary_rows)

    print("\nsize scaling boundary:")
    for row in boundary_rows:
        print(
            f"  N={row['pop_size']}: "
            f"V*_response={row['v_crit_response']:.4f}, "
            f"V*_fluctuation={row['v_crit_fluctuation']:.4f}"
        )
    print(f"wrote {out_dir / 'size_phase_boundary.csv'}")


def command_niche_scan(args):
    mutations = parse_float_grid(args.mutations)
    niche_counts = [int(value) for value in parse_float_grid(args.niche_counts)]
    out_dir = Path(args.out)
    phi = np.zeros((len(niche_counts), len(mutations)))
    phi_var = np.zeros_like(phi)
    replicate_rows = []

    for i, niches in enumerate(niche_counts):
        for j, mutation in enumerate(mutations):
            values = []
            for rep in range(args.repeats):
                params = Params(
                    pop_size=args.pop_size,
                    gens=args.gens,
                    mutation=mutation,
                    selection=args.selection,
                    competition=args.competition,
                    knn_k=args.knn_k,
                    niches=niches,
                    seed=args.seed + rep,
                    measure_clusters=False,
                    measure_diagnostics=False,
                )
                _, _, history = run_once(params)
                summary = summarize_history(history, tail=args.tail)
                order_parameter = summary["effective_niches_mean"] / params.niches
                values.append(order_parameter)
                replicate_rows.append(
                    {
                        "niches": niches,
                        "mutation": mutation,
                        "selection": args.selection,
                        "competition": args.competition,
                        "replicate": rep,
                        "phi": order_parameter,
                        "effective_niches_mean": summary["effective_niches_mean"],
                        "active_niches_mean": summary["active_niches_mean"],
                    }
                )

            phi[i, j] = np.mean(values)
            phi_var[i, j] = np.var(values, ddof=1) if len(values) > 1 else 0.0
            print(
                f"E={niches} V={mutation:.4f}: "
                f"phi={phi[i, j]:.3f}, var={phi_var[i, j]:.5f}"
            )

    dphi = compute_derivative(phi, mutations)
    boundary_rows = []
    for i, niches in enumerate(niche_counts):
        response_idx = int(np.argmax(dphi[i]))
        fluctuation_idx = int(np.argmax(phi_var[i]))
        boundary_rows.append(
            {
                "niches": niches,
                "v_crit_response": mutations[response_idx],
                "max_dphi_dv": float(dphi[i, response_idx]),
                "v_crit_fluctuation": mutations[fluctuation_idx],
                "max_phi_var": float(phi_var[i, fluctuation_idx]),
            }
        )

    write_matrix_csv(out_dir / "niche_phi_grid.csv", niche_counts, mutations, phi, "niches", "mutation", "phi")
    write_matrix_csv(out_dir / "niche_dphi_dv_grid.csv", niche_counts, mutations, dphi, "niches", "mutation", "dphi_dv")
    write_matrix_csv(out_dir / "niche_phi_var_grid.csv", niche_counts, mutations, phi_var, "niches", "mutation", "phi_var")
    write_rows_csv(
        out_dir / "niche_phase_replicates.csv",
        replicate_rows,
        [
            "niches",
            "mutation",
            "selection",
            "competition",
            "replicate",
            "phi",
            "effective_niches_mean",
            "active_niches_mean",
        ],
    )
    write_rows_csv(
        out_dir / "niche_phase_boundary.csv",
        boundary_rows,
        [
            "niches",
            "v_crit_response",
            "max_dphi_dv",
            "v_crit_fluctuation",
            "max_phi_var",
        ],
    )
    plot_niche_scaling(out_dir / "niche_scaling.png", mutations, niche_counts, phi, dphi, phi_var, boundary_rows)

    print("\nniche resolution boundary:")
    for row in boundary_rows:
        print(
            f"  E={row['niches']}: "
            f"V*_response={row['v_crit_response']:.4f}, "
            f"V*_fluctuation={row['v_crit_fluctuation']:.4f}"
        )
    print(f"wrote {out_dir / 'niche_phase_boundary.csv'}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Eco-evolutionary niche diversity and phase-transition simulator."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run one trajectory")
    run.add_argument("--pop-size", type=int, default=500)
    run.add_argument("--gens", type=int, default=200)
    run.add_argument("--mutation", type=float, default=0.05)
    run.add_argument("--selection", type=float, default=5.0)
    run.add_argument("--competition", type=float, default=0.0)
    run.add_argument("--knn-k", type=int, default=10)
    run.add_argument("--niches", type=int, default=5)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--dbscan-eps", type=float, default=0.2)
    run.add_argument("--dbscan-min-samples", type=int, default=10)
    run.add_argument("--out", default="outputs/run")
    run.set_defaults(func=command_run)

    scan = subparsers.add_parser("scan", help="scan mutation and selection grids")
    scan.add_argument("--pop-size", type=int, default=500)
    scan.add_argument("--gens", type=int, default=200)
    scan.add_argument("--mutations", default="0.01,0.02,0.05,0.08,0.12,0.2")
    scan.add_argument("--selections", default="1,2,3,5,8,12,20")
    scan.add_argument("--competitions", default="0")
    scan.add_argument("--knn-k", type=int, default=10)
    scan.add_argument("--niches", type=int, default=5)
    scan.add_argument("--repeats", type=int, default=5)
    scan.add_argument("--seed", type=int, default=1)
    scan.add_argument("--tail", type=int, default=50)
    scan.add_argument("--dbscan-eps", type=float, default=0.2)
    scan.add_argument("--dbscan-min-samples", type=int, default=10)
    scan.add_argument("--out", default="outputs/scan")
    scan.set_defaults(func=command_scan)

    sanity = subparsers.add_parser("sanity", help="run sanity checks for model behavior")
    sanity.add_argument("--pop-size", type=int, default=500)
    sanity.add_argument("--gens", type=int, default=200)
    sanity.add_argument("--competition", type=float, default=5.0)
    sanity.add_argument("--knn-k", type=int, default=10)
    sanity.add_argument("--seed", type=int, default=1)
    sanity.set_defaults(func=command_sanity)

    phase = subparsers.add_parser("phase", help="detect phase boundary from order-parameter response")
    phase.add_argument("--mutations", default="0.01,0.02,0.05,0.08,0.12,0.2")
    phase.add_argument("--selections", default="1,2,3,5,8,12,20")
    phase.add_argument("--competition", type=float, default=5.0)
    phase.add_argument("--repeats", type=int, default=5)
    phase.add_argument("--pop-size", type=int, default=500)
    phase.add_argument("--gens", type=int, default=200)
    phase.add_argument("--tail", type=int, default=50)
    phase.add_argument("--knn-k", type=int, default=10)
    phase.add_argument("--niches", type=int, default=20)
    phase.add_argument("--seed", type=int, default=1)
    phase.add_argument("--out", default="outputs/phase")
    phase.set_defaults(func=command_phase)

    lam = subparsers.add_parser("lambda-scan", help="scan lambda scaling of phase boundary")
    lam.add_argument("--lambdas", default="0,0.5,1,2,5,10,20")
    lam.add_argument("--mutations", default="0.005,0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08,0.12,0.16")
    lam.add_argument("--selections", default="2,5,8")
    lam.add_argument("--repeats", type=int, default=5)
    lam.add_argument("--pop-size", type=int, default=500)
    lam.add_argument("--gens", type=int, default=200)
    lam.add_argument("--tail", type=int, default=50)
    lam.add_argument("--knn-k", type=int, default=10)
    lam.add_argument("--niches", type=int, default=50)
    lam.add_argument("--seed", type=int, default=1)
    lam.add_argument("--out", default="outputs/lambda_scan")
    lam.set_defaults(func=command_lambda_scan)

    structure = subparsers.add_parser("structure-check", help="test whether high diversity is structured or random filling")
    structure.add_argument("--mutations", default="0.008,0.015,0.04,0.12")
    structure.add_argument("--competitions", default="0,5")
    structure.add_argument("--selection", type=float, default=5.0)
    structure.add_argument("--repeats", type=int, default=5)
    structure.add_argument("--pop-size", type=int, default=500)
    structure.add_argument("--gens", type=int, default=200)
    structure.add_argument("--knn-k", type=int, default=10)
    structure.add_argument("--niches", type=int, default=50)
    structure.add_argument("--null-samples", type=int, default=20)
    structure.add_argument("--phi-threshold", type=float, default=0.6)
    structure.add_argument("--structure-threshold", type=float, default=0.6)
    structure.add_argument("--seed", type=int, default=1)
    structure.add_argument("--out", default="outputs/structure_check")
    structure.set_defaults(func=command_structure_check)

    size = subparsers.add_parser("size-scan", help="finite-size scaling check for phase boundary")
    size.add_argument("--pop-sizes", default="100,200,500,1000")
    size.add_argument("--mutations", default="0.005,0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08,0.12")
    size.add_argument("--selection", type=float, default=5.0)
    size.add_argument("--competition", type=float, default=5.0)
    size.add_argument("--repeats", type=int, default=5)
    size.add_argument("--gens", type=int, default=200)
    size.add_argument("--tail", type=int, default=50)
    size.add_argument("--knn-k", type=int, default=10)
    size.add_argument("--niches", type=int, default=50)
    size.add_argument("--seed", type=int, default=1)
    size.add_argument("--out", default="outputs/size_scaling")
    size.set_defaults(func=command_size_scan)

    niche = subparsers.add_parser("niche-scan", help="niche resolution check for phase boundary")
    niche.add_argument("--niche-counts", default="20,50,100")
    niche.add_argument("--mutations", default="0.005,0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08,0.12")
    niche.add_argument("--pop-size", type=int, default=500)
    niche.add_argument("--selection", type=float, default=5.0)
    niche.add_argument("--competition", type=float, default=5.0)
    niche.add_argument("--repeats", type=int, default=5)
    niche.add_argument("--gens", type=int, default=200)
    niche.add_argument("--tail", type=int, default=50)
    niche.add_argument("--knn-k", type=int, default=10)
    niche.add_argument("--seed", type=int, default=1)
    niche.add_argument("--out", default="outputs/niche_scaling")
    niche.set_defaults(func=command_niche_scan)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
