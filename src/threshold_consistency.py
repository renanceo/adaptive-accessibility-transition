import argparse
import csv
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")


def read_rows(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in list(row.items()):
            if key in {"null_model", "operator", "verdict"}:
                continue
            try:
                row[key] = float(value)
            except ValueError:
                row[key] = np.nan
    return rows


def write_rows(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def zscores(values):
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    out = np.zeros_like(arr)
    if np.any(finite):
        sd = np.std(arr[finite])
        out[finite] = 0.0 if sd <= 1e-12 else (arr[finite] - np.mean(arr[finite])) / sd
    out[~finite] = -2.0
    return out


def peak_sharpness(rows):
    by_op = {}
    for row in rows:
        by_op.setdefault(row["operator"], []).append(row)
    scores = []
    for op_rows in by_op.values():
        op_rows = sorted(op_rows, key=lambda row: row["mutation"])
        mutations = np.asarray([row["mutation"] for row in op_rows], dtype=float)
        psi = np.asarray([row["psi"] for row in op_rows], dtype=float)
        if len(mutations) < 3 or np.nanmax(psi) - np.nanmin(psi) <= 1e-12:
            continue
        grad = np.gradient(psi, mutations)
        sd = float(np.std(grad))
        if sd <= 1e-12:
            continue
        scores.append(float(np.max(grad) / sd))
    return float(np.mean(scores)) if scores else np.nan


def order_consistency(rows):
    by_mutation = {}
    for row in rows:
        by_mutation.setdefault(row["mutation"], []).append(row["mean_phi"])
    if len(by_mutation) < 3:
        return np.nan
    mutations = np.asarray(sorted(by_mutation), dtype=float)
    phi = np.asarray([np.mean(by_mutation[mutation]) for mutation in mutations], dtype=float)
    if np.std(phi) <= 1e-12:
        return np.nan
    corr = np.corrcoef(mutations, phi)[0, 1]
    return float(corr)


def summarize(summary_rows, detail_rows):
    detail_by_null = {}
    for row in detail_rows:
        detail_by_null.setdefault(row["null_model"], []).append(row)

    output = []
    for row in summary_rows:
        null_model = row["null_model"]
        psi_range = row["psi_dynamic_range_mean"]
        null_detail = detail_by_null.get(null_model, [])
        peak = peak_sharpness(null_detail)
        order = order_consistency(null_detail)
        operator_concentration = 1.0 / (row["operator_sensitivity"] + 1e-12)
        fill = row["phi_max"]
        temporal_integrity = 1.0 / (row.get("mean_step_distance", np.nan) + 1e-12)
        output.append(
            {
                "null_model": null_model,
                "vstar_mean": row["vstar_mean_all_reps"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "s_range": psi_range,
                "s_peak": peak,
                "s_op": operator_concentration,
                "s_fill": fill,
                "s_temporal": temporal_integrity,
                "s_order": order,
                "operator_sensitivity": row["operator_sensitivity"],
                "phi_max": row["phi_max"],
                "mean_step_distance": row.get("mean_step_distance", np.nan),
            }
        )

    for key in ["s_range", "s_peak", "s_op", "s_fill", "s_temporal", "s_order"]:
        z = zscores([row[key] for row in output])
        for row, value in zip(output, z):
            row[f"z_{key}"] = float(value)
    for row in output:
        row["t_score"] = float(
            row["z_s_range"]
            + row["z_s_peak"]
            + row["z_s_op"]
            + row["z_s_fill"]
            + row["z_s_temporal"]
            + row["z_s_order"]
        )
    baseline = next((row for row in output if row["null_model"] == "none"), None)
    if baseline is not None:
        min_range = 0.75 * baseline["s_range"]
        min_fill = 0.80
        max_operator_sensitivity = 0.18
        min_peak = 0.75 * baseline["s_peak"]
        max_step = 1.25 * baseline["mean_step_distance"]
        min_order = 0.75
        for row in output:
            row["pass_range"] = int(row["s_range"] >= min_range)
            row["pass_peak"] = int(row["s_peak"] >= min_peak)
            row["pass_operator"] = int(row["operator_sensitivity"] <= max_operator_sensitivity)
            row["pass_fill"] = int(row["s_fill"] >= min_fill)
            row["pass_temporal"] = int(row["mean_step_distance"] <= max_step)
            row["pass_order"] = int(row["s_order"] >= min_order)
            row["pass_count"] = int(
                row["pass_range"]
                + row["pass_peak"]
                + row["pass_operator"]
                + row["pass_fill"]
                + row["pass_temporal"]
                + row["pass_order"]
            )
            row["physical_transition_pass"] = int(
                row["pass_range"]
                and row["pass_peak"]
                and row["pass_operator"]
                and row["pass_fill"]
            )
            row["temporal_integrity_pass"] = int(row["pass_temporal"])
            row["order_consistency_pass"] = int(row["pass_order"])
            row["accepted_transition"] = int(
                row["physical_transition_pass"] and row["temporal_integrity_pass"] and row["order_consistency_pass"]
            )
    else:
        for row in output:
            for key in [
                "pass_range",
                "pass_peak",
                "pass_operator",
                "pass_fill",
                "pass_temporal",
                "pass_order",
                "pass_count",
                "physical_transition_pass",
                "temporal_integrity_pass",
                "order_consistency_pass",
                "accepted_transition",
            ]:
                row[key] = 0
    return output


def plot(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return

    labels = [row["null_model"] for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 6, figsize=(20, 4))
    panels = [
        ("s_range", "range(Psi)", "tab:orange"),
        ("s_peak", "peak sharpness", "tab:red"),
        ("operator_sensitivity", "operator sensitivity R_V", "tab:purple"),
        ("mean_step_distance", "path jump distance", "tab:cyan"),
        ("s_order", "V-order consistency", "tab:blue"),
        ("t_score", "combined T score", "black"),
    ]
    for ax, (key, title, color) in zip(axes, panels):
        ax.bar(x, [row[key] for row in rows], color=color)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
    axes[2].invert_yaxis()
    for idx, row in enumerate(rows):
        if row.get("accepted_transition", 0):
            axes[4].text(idx, row["t_score"], "pass", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description="Transition consistency diagnostics for accessibility thresholds.")
    parser.add_argument("--summary", default="outputs/null_model_accessibility_s5_l5_v1/null_model_summary.csv")
    parser.add_argument("--detail", default="outputs/null_model_accessibility_s5_l5_v1/null_model_selected_detail.csv")
    parser.add_argument("--extra-summary", default="")
    parser.add_argument("--extra-detail", default="")
    parser.add_argument("--out", default="outputs/threshold_consistency_v1")
    args = parser.parse_args()

    summary_rows = read_rows(args.summary)
    detail_rows = read_rows(args.detail)
    if args.extra_summary:
        for path in args.extra_summary.split(","):
            if path.strip():
                summary_rows.extend(read_rows(path.strip()))
    if args.extra_detail:
        for path in args.extra_detail.split(","):
            if path.strip():
                detail_rows.extend(read_rows(path.strip()))

    # Keep the first occurrence of each null if duplicate summaries are provided.
    seen = set()
    deduped = []
    for row in summary_rows:
        if row["null_model"] in seen:
            continue
        seen.add(row["null_model"])
        deduped.append(row)

    rows = summarize(deduped, detail_rows)
    out = Path(args.out)
    write_rows(
        out / "threshold_consistency_summary.csv",
        rows,
        [
            "null_model",
            "vstar_mean",
            "ci_low",
            "ci_high",
            "s_range",
            "s_peak",
            "s_op",
        "s_fill",
        "s_temporal",
        "s_order",
        "operator_sensitivity",
        "phi_max",
        "mean_step_distance",
        "z_s_range",
        "z_s_peak",
        "z_s_op",
        "z_s_fill",
        "z_s_temporal",
        "z_s_order",
        "t_score",
            "pass_range",
            "pass_peak",
            "pass_operator",
        "pass_fill",
        "pass_temporal",
        "pass_order",
        "pass_count",
        "physical_transition_pass",
        "temporal_integrity_pass",
        "order_consistency_pass",
        "accepted_transition",
        ],
    )
    plot(out / "transition_legitimacy_diagnostics.png", rows)
    print(f"wrote {out / 'threshold_consistency_summary.csv'}")


if __name__ == "__main__":
    main()
