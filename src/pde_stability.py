import argparse
import csv
import os
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs

from pde_nonlocal import (
    PdeParams,
    fitness_field,
    gaussian_kernel_fft,
    initial_density,
    make_grid,
    make_niches,
    niche_potential,
    normalize_density,
    pde_metrics,
    run_pde,
    wave_numbers,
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


def make_linear_operator(rho0, niches, params):
    _, xx, yy, dx = make_grid(params)
    potential = niche_potential(xx, yy, niches)
    base_fitness = np.exp(-params.selection * potential)
    kernel_fft = gaussian_kernel_fft(xx, yy, params.kernel_radius)
    k2 = wave_numbers(params.grid, dx)
    comp0 = np.real(np.fft.ifft2(np.fft.fft2(rho0) * kernel_fft))
    mean_comp0 = np.mean(comp0) + 1e-12
    scaled_comp0 = comp0 / mean_comp0
    denom = 1.0 + params.competition * scaled_comp0

    if params.competition_mode != "rational":
        raise ValueError("stability operator currently supports rational competition mode only")

    fit0 = base_fitness / denom
    mean_fit0 = float(np.sum(rho0 * fit0))
    g0 = fit0 - mean_fit0
    dfit_dcomp = -base_fitness * params.competition / (denom * denom)

    shape = rho0.shape
    n = rho0.size

    def matvec(vec):
        psi = np.asarray(vec).reshape(shape)
        psi = psi - np.mean(psi)

        lap = np.real(np.fft.ifft2(-k2 * np.fft.fft2(psi)))
        kpsi = np.real(np.fft.ifft2(np.fft.fft2(psi) * kernel_fft)) / mean_comp0
        delta_fit = dfit_dcomp * kpsi
        delta_mean_fit = float(np.sum(psi * fit0) + np.sum(rho0 * delta_fit))

        out = params.mutation * lap + g0 * psi + rho0 * (delta_fit - delta_mean_fit)
        out = out - np.mean(out)
        return out.reshape(n)

    return LinearOperator((n, n), matvec=matvec, dtype=np.float64), fit0, mean_fit0


def leading_spectrum(rho0, niches, params, which="LR"):
    operator, _, _ = make_linear_operator(rho0, niches, params)
    vals, vecs = eigs(operator, k=1, which=which, tol=1e-6, maxiter=2000)
    value = vals[0]
    mode = np.real(vecs[:, 0]).reshape(rho0.shape)
    norm = np.max(np.abs(mode)) + 1e-12
    mode = mode / norm
    return value, mode


def plot_mode(path, rho0, mode, niches, params, title):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped eigenmode plot.")
        return

    _, xx, yy, _ = make_grid(params)
    extent = [xx.min(), xx.max(), yy.min(), yy.max()]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4))

    im0 = axes[0].imshow(rho0, origin="lower", extent=extent, cmap="viridis")
    axes[0].scatter(niches[:, 0], niches[:, 1], c="cyan", marker="x", s=20)
    axes[0].set_title("steady rho0")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    vmax = np.max(np.abs(mode))
    im1 = axes[1].imshow(mode, origin="lower", extent=extent, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    axes[1].scatter(niches[:, 0], niches[:, 1], c="black", marker="x", s=18)
    axes[1].set_title("leading eigenmode")
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    im2 = axes[2].imshow(rho0 + 0.15 * mode * np.max(rho0), origin="lower", extent=extent, cmap="magma")
    axes[2].scatter(niches[:, 0], niches[:, 1], c="cyan", marker="x", s=20)
    axes[2].set_title("rho0 + scaled mode")
    fig.colorbar(im2, ax=axes[2], shrink=0.8)

    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def plot_scan(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped stability scan plot.")
        return

    mutations = [row["mutation"] for row in rows]
    eig_real = [row["leading_real"] for row in rows]
    phi = [row["phi"] for row in rows]
    structure = [row["structure_index"] for row in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(mutations, eig_real, "o-")
    axes[0].axhline(0, color="black", linewidth=1, linestyle="--")
    axes[0].set_title("leading Re(eigenvalue)")
    axes[1].plot(mutations, phi, "o-", color="tab:green")
    axes[1].set_title("phi at rho0")
    axes[2].plot(mutations, structure, "o-", color="tab:purple")
    axes[2].set_title("structure index")
    for ax in axes:
        ax.set_xlabel("mutation V")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def command_scan(args):
    mutations = parse_float_grid(args.mutations)
    out_dir = Path(args.out)
    base = PdeParams(
        grid=args.grid,
        domain=args.domain,
        steps=args.steady_steps,
        dt=args.dt,
        selection=args.selection,
        competition=args.competition,
        kernel_radius=args.kernel_radius,
        niches=args.niches,
        niche_span=args.niche_span,
        seed=args.seed,
        detection_mass=args.detection_mass,
    )
    niches = make_niches(base)
    rows = []

    for mutation in mutations:
        params = PdeParams(
            grid=args.grid,
            domain=args.domain,
            steps=args.steady_steps,
            dt=args.dt,
            mutation=mutation,
            selection=args.selection,
            competition=args.competition,
            kernel_radius=args.kernel_radius,
            niches=args.niches,
            niche_span=args.niche_span,
            seed=args.seed,
            detection_mass=args.detection_mass,
        )
        rho0, _ = run_pde(params, niches=niches)
        metrics = pde_metrics(rho0, niches, params)
        value, mode = leading_spectrum(rho0, niches, params)
        row = {
            "mutation": mutation,
            "leading_real": float(np.real(value)),
            "leading_imag": float(np.imag(value)),
            **metrics,
        }
        rows.append(row)
        print(
            f"V={mutation:.4f}: leading={row['leading_real']:.6f}, "
            f"phi={metrics['phi']:.3f}, structure={metrics['structure_index']:.3f}"
        )

        if mutation in args.mode_mutations:
            plot_mode(
                out_dir / f"mode_V_{mutation:g}.png".replace(".", "p"),
                rho0,
                mode,
                niches,
                params,
                f"V={mutation:g}, leading={row['leading_real']:.4g}",
            )

    write_rows(
        out_dir / "stability_scan.csv",
        rows,
        [
            "mutation",
            "leading_real",
            "leading_imag",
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
    plot_scan(out_dir / "stability_scan.png", rows)
    print(f"wrote {out_dir / 'stability_scan.csv'}")


def build_parser():
    parser = argparse.ArgumentParser(description="Matrix-free linear stability analysis for the nonlocal PDE.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="scan leading eigenvalue across mutation values")
    scan.add_argument("--mutations", default="0.005,0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06")
    scan.add_argument("--grid", type=int, default=50)
    scan.add_argument("--domain", type=float, default=2.8)
    scan.add_argument("--steady-steps", type=int, default=250)
    scan.add_argument("--dt", type=float, default=0.02)
    scan.add_argument("--selection", type=float, default=5.0)
    scan.add_argument("--competition", type=float, default=5.0)
    scan.add_argument("--kernel-radius", type=float, default=0.18)
    scan.add_argument("--niches", type=int, default=50)
    scan.add_argument("--niche-span", type=float, default=2.0)
    scan.add_argument("--seed", type=int, default=1)
    scan.add_argument("--detection-mass", type=float, default=0.002)
    scan.add_argument("--mode-mutations", type=parse_float_grid, default=parse_float_grid("0.005,0.02,0.04"))
    scan.add_argument("--out", default="outputs/pde_stability")
    scan.set_defaults(func=command_scan)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
