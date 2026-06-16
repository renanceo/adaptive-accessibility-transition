import argparse
import csv
import os
from collections import defaultdict, deque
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


def occupancy_signature(population, niches, min_mass):
    _, _, probs = niche_occupancy(population, niches)
    active = tuple(np.flatnonzero(probs >= min_mass).tolist())
    if not active:
        active = (int(np.argmax(probs)),)
    return active, probs


def coarse_signature(signature, mode):
    if mode == "exact":
        return signature
    size = len(signature)
    if mode == "count":
        return (size,)
    if mode == "regime":
        if size < 5:
            return ("frozen",)
        if size < 12:
            return ("low",)
        if size < 25:
            return ("transition",)
        if size < 40:
            return ("diverse",)
        return ("saturated",)
    raise ValueError(f"unknown state mode: {mode}")


def simulate_signatures(mutation, args, rep):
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
    signatures = []
    phi_values = []

    for step in range(args.steps):
        population = reproduce(rng, population, niches, params)
        if step >= args.burn_in and (step - args.burn_in) % args.sample_every == 0:
            signature, _ = occupancy_signature(population, niches, args.min_mass)
            signature = coarse_signature(signature, args.state_mode)
            active, effective, _ = niche_occupancy(population, niches)
            signatures.append(signature)
            phi_values.append(effective / args.niches)

    return signatures, phi_values


def build_transition_counts(signatures):
    counts = defaultdict(lambda: defaultdict(int))
    state_counts = defaultdict(int)
    for a, b in zip(signatures[:-1], signatures[1:]):
        counts[a][b] += 1
        state_counts[a] += 1
    if signatures:
        state_counts[signatures[-1]] += 0
    return counts, state_counts


def merge_counts(all_counts, all_state_counts):
    counts = defaultdict(lambda: defaultdict(int))
    state_counts = defaultdict(int)
    for local in all_counts:
        for src, dsts in local.items():
            for dst, value in dsts.items():
                counts[src][dst] += value
    for local in all_state_counts:
        for state, value in local.items():
            state_counts[state] += value
    return counts, state_counts


def graph_metrics(counts, state_counts):
    states = set(state_counts)
    for src, dsts in counts.items():
        states.add(src)
        states.update(dsts)
    states = sorted(states, key=lambda state: (len(state), state))
    n_states = len(states)
    index = {state: i for i, state in enumerate(states)}
    total_transitions = sum(sum(dsts.values()) for dsts in counts.values())
    if n_states == 0 or total_transitions == 0:
        return {
            "n_states": n_states,
            "n_edges": 0,
            "giant_component_fraction": 0.0,
            "net_flux": 0.0,
            "entropy_rate": 0.0,
            "spectral_gap": 0.0,
            "mean_state_size": 0.0,
            "transition_count": total_transitions,
        }

    matrix = np.zeros((n_states, n_states))
    n_edges = 0
    for src, dsts in counts.items():
        row_total = sum(dsts.values())
        if row_total <= 0:
            continue
        for dst, value in dsts.items():
            matrix[index[src], index[dst]] = value / row_total
            if value > 0 and src != dst:
                n_edges += 1

    for i in range(n_states):
        if np.sum(matrix[i]) == 0:
            matrix[i, i] = 1.0

    transition_mass = 0.0
    entropy_rate = 0.0
    for src, dsts in counts.items():
        row_total = sum(dsts.values())
        if row_total <= 0:
            continue
        pi = row_total / total_transitions
        switch_prob = 1.0 - dsts.get(src, 0) / row_total
        transition_mass += pi * switch_prob
        probs = np.array(list(dsts.values()), dtype=float) / row_total
        entropy_rate += pi * float(-np.sum(probs * np.log(probs + 1e-12)))

    adjacency = {state: set() for state in states}
    for src, dsts in counts.items():
        for dst, value in dsts.items():
            if value > 0 and src != dst:
                adjacency[src].add(dst)
                adjacency[dst].add(src)

    seen = set()
    largest = 0
    for state in states:
        if state in seen:
            continue
        queue = deque([state])
        seen.add(state)
        size = 0
        while queue:
            current = queue.popleft()
            size += 1
            for nxt in adjacency[current]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        largest = max(largest, size)

    eigvals = np.linalg.eigvals(matrix.T)
    eigabs = sorted(np.abs(eigvals), reverse=True)
    spectral_gap = float(1.0 - eigabs[1]) if len(eigabs) > 1 else 0.0
    weights = np.array([state_counts.get(state, 0) for state in states], dtype=float)
    if np.sum(weights) > 0:
        mean_state_size = float(np.sum(weights * np.array([len(state) for state in states])) / np.sum(weights))
    else:
        mean_state_size = float(np.mean([len(state) for state in states]))

    return {
        "n_states": n_states,
        "n_edges": n_edges,
        "giant_component_fraction": largest / n_states if n_states else 0.0,
        "net_flux": transition_mass,
        "entropy_rate": entropy_rate,
        "spectral_gap": spectral_gap,
        "mean_state_size": mean_state_size,
        "transition_count": total_transitions,
    }


def plot_flux(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipped flux plot.")
        return

    mutations = [row["mutation"] for row in rows]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, key in zip(
        axes,
        ["mean_phi", "net_flux", "entropy_rate", "giant_component_fraction", "n_states"],
    ):
        ax.plot(mutations, [row[key] for row in rows], "o-")
        ax.set_title(key)
        ax.set_xlabel("mutation V")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)


def main():
    parser = argparse.ArgumentParser(description="ABM basin accessibility and transition flux network.")
    parser.add_argument("--mutations", default="0.005,0.008,0.01,0.012,0.015,0.02,0.03,0.04,0.06,0.08,0.12")
    parser.add_argument("--pop-size", type=int, default=500)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--burn-in", type=int, default=100)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--selection", type=float, default=5.0)
    parser.add_argument("--competition", type=float, default=5.0)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--niches", type=int, default=50)
    parser.add_argument("--min-mass", type=float, default=0.02)
    parser.add_argument("--state-mode", choices=["exact", "count", "regime"], default="regime")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="outputs/abm_flux_network")
    args = parser.parse_args()

    rows = []
    state_rows = []
    for mutation in parse_float_grid(args.mutations):
        all_counts = []
        all_state_counts = []
        phi_values = []
        for rep in range(args.repeats):
            signatures, rep_phi = simulate_signatures(mutation, args, rep)
            counts, state_counts = build_transition_counts(signatures)
            all_counts.append(counts)
            all_state_counts.append(state_counts)
            phi_values.extend(rep_phi)
            for state, count in state_counts.items():
                state_rows.append(
                    {
                        "mutation": mutation,
                        "replicate": rep,
                        "state": " ".join(map(str, state)),
                        "state_size": len(state),
                        "count": count,
                    }
                )

        counts, state_counts = merge_counts(all_counts, all_state_counts)
        metrics = graph_metrics(counts, state_counts)
        row = {
            "mutation": mutation,
            "mean_phi": float(np.mean(phi_values)) if phi_values else 0.0,
            "std_phi": float(np.std(phi_values)) if phi_values else 0.0,
            **metrics,
        }
        rows.append(row)
        print(
            f"V={mutation:.4f}: phi={row['mean_phi']:.3f}, "
            f"flux={row['net_flux']:.3f}, H={row['entropy_rate']:.3f}, "
            f"G={row['giant_component_fraction']:.3f}, states={row['n_states']}"
        )

    out_dir = Path(args.out)
    write_rows(
        out_dir / "flux_summary.csv",
        rows,
        [
            "mutation",
            "mean_phi",
            "std_phi",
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
    write_rows(out_dir / "state_counts.csv", state_rows, ["mutation", "replicate", "state", "state_size", "count"])
    plot_flux(out_dir / "flux_summary.png", rows)
    print(f"wrote {out_dir / 'flux_summary.csv'}")


if __name__ == "__main__":
    main()
