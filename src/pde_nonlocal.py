import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")


@dataclass(frozen=True)
class PdeParams:
    grid: int = 80
    domain: float = 2.8
    steps: int = 1200
    dt: float = 0.02
    mutation: float = 0.02
    selection: float = 5.0
    competition: float = 5.0
    kernel_radius: float = 0.18
    niches: int = 50
    niche_span: float = 2.0
    init_sigma: float = 0.45
    seed: int = 1
    competition_mode: str = "rational"
    detection_mass: float = 0.002


def make_grid(params):
    xs = np.linspace(-params.domain, params.domain, params.grid, endpoint=False)
    dx = xs[1] - xs[0]
    xx, yy = np.meshgrid(xs, xs, indexing="xy")
    return xs, xx, yy, dx


def make_niches(params):
    rng = np.random.default_rng(params.seed)
    return rng.uniform(-params.niche_span, params.niche_span, (params.niches, 2))


def niche_potential(xx, yy, niches):
    dx = xx[None, :, :] - niches[:, 0, None, None]
    dy = yy[None, :, :] - niches[:, 1, None, None]
    dist2 = dx * dx + dy * dy
    return np.min(dist2, axis=0)


def initial_density(xx, yy, params):
    rho = np.exp(-(xx * xx + yy * yy) / (2.0 * params.init_sigma**2))
    return normalize_density(rho)


def normalize_density(rho):
    rho = np.maximum(rho, 0.0)
    total = np.sum(rho)
    if total <= 0:
        rho = np.ones_like(rho)
        total = np.sum(rho)
    return rho / total


def gaussian_kernel_fft(xx, yy, radius):
    # Periodic kernel centered at the origin. Roll so FFT convolution is aligned.
    x_period = xx.copy()
    y_period = yy.copy()
    domain = np.max(xx) - np.min(xx) + (xx[0, 1] - xx[0, 0])
    x_period = (x_period + domain / 2.0) % domain - domain / 2.0
    y_period = (y_period + domain / 2.0) % domain - domain / 2.0
    kernel = np.exp(-(x_period * x_period + y_period * y_period) / (2.0 * radius**2))
    kernel = np.fft.ifftshift(kernel)
    kernel = kernel / np.sum(kernel)
    return np.fft.fft2(kernel)


def wave_numbers(grid, dx):
    freqs = 2.0 * np.pi * np.fft.fftfreq(grid, d=dx)
    kx, ky = np.meshgrid(freqs, freqs, indexing="xy")
    return kx * kx + ky * ky


def fitness_field(rho, base_fitness, kernel_fft, params):
    comp = np.real(np.fft.ifft2(np.fft.fft2(rho) * kernel_fft))
    comp = comp / (np.mean(comp) + 1e-12)
    if params.competition_mode == "exp":
        return base_fitness * np.exp(-params.competition * comp)
    return base_fitness / (1.0 + params.competition * comp)


def pde_step(rho, base_fitness, kernel_fft, diffusion_factor, params):
    rho = np.real(np.fft.ifft2(np.fft.fft2(rho) * diffusion_factor))
    rho = normalize_density(rho)

    fit = fitness_field(rho, base_fitness, kernel_fft, params)
    mean_fit = float(np.sum(rho * fit))
    rho = rho * np.exp((fit - mean_fit) * params.dt)
    return normalize_density(rho)


def run_pde(params, initial_rho=None, niches=None):
    _, xx, yy, dx = make_grid(params)
    if niches is None:
        niches = make_niches(params)
    potential = niche_potential(xx, yy, niches)
    base_fitness = np.exp(-params.selection * potential)
    kernel_fft = gaussian_kernel_fft(xx, yy, params.kernel_radius)
    k2 = wave_numbers(params.grid, dx)
    diffusion_factor = np.exp(-params.mutation * k2 * params.dt)
    rho = initial_density(xx, yy, params) if initial_rho is None else normalize_density(initial_rho)

    for _ in range(params.steps):
        rho = pde_step(rho, base_fitness, kernel_fft, diffusion_factor, params)

    return rho, niches


def thresholded_effective_niches(probs, detection_mass):
    filtered = probs.copy()
    filtered[filtered < detection_mass] = 0.0
    total = np.sum(filtered)
    if total <= 0:
        return 0.0, 0, filtered
    filtered = filtered / total
    entropy = -np.sum(filtered[filtered > 0] * np.log(filtered[filtered > 0]))
    return float(np.exp(entropy)), int(np.sum(filtered > 0)), filtered


def pde_metrics(rho, niches, params):
    _, xx, yy, _ = make_grid(params)
    dx = xx[None, :, :] - niches[:, 0, None, None]
    dy = yy[None, :, :] - niches[:, 1, None, None]
    dist2 = dx * dx + dy * dy
    nearest = np.argmin(dist2, axis=0)
    nearest_dist = np.sqrt(np.min(dist2, axis=0))

    probs = np.array([float(np.sum(rho[nearest == i])) for i in range(len(niches))])
    entropy = -np.sum(probs[probs > 0] * np.log(probs[probs > 0]))
    raw_effective = float(np.exp(entropy))
    effective, detected, _ = thresholded_effective_niches(probs, params.detection_mass)
    phi = effective / len(niches)

    active_threshold = min(0.05, 1.0 / len(niches))
    active = int(np.sum(probs > active_threshold))
    mean_dist = float(np.sum(rho * nearest_dist))
    rms_dist = float(np.sqrt(np.sum(rho * nearest_dist * nearest_dist)))
    mean_base_fitness = float(np.sum(rho * np.exp(-params.selection * nearest_dist * nearest_dist)))

    uniform = np.ones_like(rho) / rho.size
    null_mean_dist = float(np.sum(uniform * nearest_dist))
    structure_index = mean_dist / (null_mean_dist + 1e-12)

    return {
        "phi": phi,
        "effective_niches": effective,
        "raw_phi": raw_effective / len(niches),
        "raw_effective_niches": raw_effective,
        "detected_niches": detected,
        "active_niches": active,
        "mean_nearest_niche_distance": mean_dist,
        "rms_nearest_niche_distance": rms_dist,
        "mean_base_fitness": mean_base_fitness,
        "null_mean_nearest_niche_distance": null_mean_dist,
        "structure_index": structure_index,
    }


def write_rows(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_float_grid(text):
    return [float(item) for item in text.split(",") if item.strip()]


def compute_derivative(values, mutations):
    if len(mutations) < 2:
        return np.zeros_like(values)
    return np.gradient(values, mutations)


def plot_pde_phase(path, rows, title):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped PDE phase plot.")
        return

    mutations = [row["mutation"] for row in rows]
    phi = [row["phi"] for row in rows]
    dphi = [row["dphi_dv"] for row in rows]
    structure = [row["structure_index"] for row in rows]
    base_fit = [row["mean_base_fitness"] for row in rows]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].plot(mutations, phi, "o-")
    axes[0].set_title("phi")
    axes[1].plot(mutations, dphi, "o-", color="tab:red")
    axes[1].set_title("dphi/dV")
    axes[2].plot(mutations, structure, "o-", color="tab:green")
    axes[2].set_title("structure index")
    axes[3].plot(mutations, base_fit, "o-", color="tab:purple")
    axes[3].set_title("mean niche fitness")
    for ax in axes:
        ax.set_xlabel("mutation V")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def command_phase(args):
    mutations = parse_float_grid(args.mutations)
    niches = make_niches(
        PdeParams(niches=args.niches, niche_span=args.niche_span, seed=args.seed)
    )
    rows = []

    for mutation in mutations:
        params = PdeParams(
            grid=args.grid,
            domain=args.domain,
            steps=args.steps,
            dt=args.dt,
            mutation=mutation,
            selection=args.selection,
            competition=args.competition,
            kernel_radius=args.kernel_radius,
            niches=args.niches,
            niche_span=args.niche_span,
            seed=args.seed,
            competition_mode=args.competition_mode,
            detection_mass=args.detection_mass,
        )
        rho, _ = run_pde(params, niches=niches)
        metrics = pde_metrics(rho, niches, params)
        rows.append({"mutation": mutation, **metrics})
        print(
            f"V={mutation:.4f}: phi={metrics['phi']:.3f}, "
            f"structure={metrics['structure_index']:.3f}, "
            f"base_fit={metrics['mean_base_fitness']:.3f}"
        )

    dphi = compute_derivative(np.array([row["phi"] for row in rows]), mutations)
    for row, value in zip(rows, dphi):
        row["dphi_dv"] = float(value)
    crit = rows[int(np.argmax(dphi))]["mutation"]

    out_dir = Path(args.out)
    write_rows(
        out_dir / "pde_phase.csv",
        rows,
        [
            "mutation",
            "phi",
            "effective_niches",
            "raw_phi",
            "raw_effective_niches",
            "detected_niches",
            "active_niches",
            "mean_nearest_niche_distance",
            "rms_nearest_niche_distance",
            "mean_base_fitness",
            "null_mean_nearest_niche_distance",
            "structure_index",
            "dphi_dv",
        ],
    )
    plot_pde_phase(out_dir / "pde_phase.png", rows, f"PDE phase, V*={crit:g}")
    print(f"PDE V*_response={crit:.4f}")
    print(f"wrote {out_dir / 'pde_phase.csv'}")


def plot_hysteresis(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped hysteresis plot.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for direction, style in [("up", "o-"), ("down", "s--")]:
        subset = [row for row in rows if row["direction"] == direction]
        subset = sorted(subset, key=lambda row: row["mutation"])
        axes[0].plot([r["mutation"] for r in subset], [r["phi"] for r in subset], style, label=direction)
        axes[1].plot([r["mutation"] for r in subset], [r["structure_index"] for r in subset], style, label=direction)
        axes[2].plot([r["mutation"] for r in subset], [r["mean_base_fitness"] for r in subset], style, label=direction)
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


def command_hysteresis(args):
    mutations = parse_float_grid(args.mutations)
    niches = make_niches(
        PdeParams(niches=args.niches, niche_span=args.niche_span, seed=args.seed)
    )
    rows = []

    for direction, sweep in [("up", mutations), ("down", list(reversed(mutations)))]:
        rho = None
        for mutation in sweep:
            params = PdeParams(
                grid=args.grid,
                domain=args.domain,
                steps=args.steps_per_v,
                dt=args.dt,
                mutation=mutation,
                selection=args.selection,
                competition=args.competition,
                kernel_radius=args.kernel_radius,
                niches=args.niches,
                niche_span=args.niche_span,
                seed=args.seed,
                competition_mode=args.competition_mode,
                detection_mass=args.detection_mass,
            )
            rho, _ = run_pde(params, initial_rho=rho, niches=niches)
            metrics = pde_metrics(rho, niches, params)
            rows.append({"direction": direction, "mutation": mutation, **metrics})
            print(
                f"{direction} V={mutation:.4f}: phi={metrics['phi']:.3f}, "
                f"structure={metrics['structure_index']:.3f}, "
                f"base_fit={metrics['mean_base_fitness']:.3f}"
            )

    out_dir = Path(args.out)
    write_rows(
        out_dir / "pde_hysteresis.csv",
        rows,
        [
            "direction",
            "mutation",
            "phi",
            "effective_niches",
            "raw_phi",
            "raw_effective_niches",
            "detected_niches",
            "active_niches",
            "mean_nearest_niche_distance",
            "rms_nearest_niche_distance",
            "mean_base_fitness",
            "null_mean_nearest_niche_distance",
            "structure_index",
        ],
    )
    plot_hysteresis(out_dir / "pde_hysteresis.png", rows)
    print(f"wrote {out_dir / 'pde_hysteresis.csv'}")


def build_parser():
    parser = argparse.ArgumentParser(description="Deterministic nonlocal PDE coarse-graining for the ABM.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    phase = subparsers.add_parser("phase", help="sweep mutation in the deterministic PDE")
    phase.add_argument("--mutations", default="0.005,0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08,0.12,0.16")
    phase.add_argument("--grid", type=int, default=80)
    phase.add_argument("--domain", type=float, default=2.8)
    phase.add_argument("--steps", type=int, default=1200)
    phase.add_argument("--dt", type=float, default=0.02)
    phase.add_argument("--selection", type=float, default=5.0)
    phase.add_argument("--competition", type=float, default=5.0)
    phase.add_argument("--kernel-radius", type=float, default=0.18)
    phase.add_argument("--niches", type=int, default=50)
    phase.add_argument("--niche-span", type=float, default=2.0)
    phase.add_argument("--seed", type=int, default=1)
    phase.add_argument("--competition-mode", choices=["rational", "exp"], default="rational")
    phase.add_argument("--detection-mass", type=float, default=0.002)
    phase.add_argument("--out", default="outputs/pde_phase")
    phase.set_defaults(func=command_phase)

    hysteresis = subparsers.add_parser("hysteresis", help="up/down mutation continuation in the PDE")
    hysteresis.add_argument("--mutations", default="0.005,0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08,0.12,0.16")
    hysteresis.add_argument("--grid", type=int, default=80)
    hysteresis.add_argument("--domain", type=float, default=2.8)
    hysteresis.add_argument("--steps-per-v", type=int, default=500)
    hysteresis.add_argument("--dt", type=float, default=0.02)
    hysteresis.add_argument("--selection", type=float, default=5.0)
    hysteresis.add_argument("--competition", type=float, default=5.0)
    hysteresis.add_argument("--kernel-radius", type=float, default=0.18)
    hysteresis.add_argument("--niches", type=int, default=50)
    hysteresis.add_argument("--niche-span", type=float, default=2.0)
    hysteresis.add_argument("--seed", type=int, default=1)
    hysteresis.add_argument("--competition-mode", choices=["rational", "exp"], default="rational")
    hysteresis.add_argument("--detection-mass", type=float, default=0.002)
    hysteresis.add_argument("--out", default="outputs/pde_hysteresis")
    hysteresis.set_defaults(func=command_hysteresis)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
