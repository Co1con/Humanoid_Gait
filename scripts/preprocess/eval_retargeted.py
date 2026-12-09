"""Batch evaluation, integrity audit, and visualization for M1/M2/M3 retargeting."""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.preprocess.run_retargeting import (
    DiscoveredTrial,
    discover_locomotion_trials,
)
from src.preprocess.common import G1KinematicsHelper
from src.preprocess.loader import FloatArray
from src.preprocess.metrics import (
    CYCLE_RESAMPLE_POINTS,
    SUMMARY_METRIC_LABELS,
    compute_cross_subject_std,
    evaluate_trial_full,
)

DEFAULT_RAW_ROOT = ROOT / "dataset" / "raw"
DEFAULT_PROCESSED_ROOT = ROOT / "dataset" / "processed"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "preprocess"
ALL_METHODS = ("m1", "m2", "m3")
# Raw dataset trials with verified upstream MoCap corruption (LASI/LPSI swapped -> LHJC shifted 20 cm).
CORRUPTED_TRIALS = frozenset({"S03_V04_D10.csv"})
CONDITION_GROUPS = ("Walk Flat (0%)", "Walk Incline (5-10%)", "Run (6-8 km/h)")
METHOD_COLORS = {"m1": "#4C72B0", "m2": "#DD8452", "m3": "#55A868"}
METHOD_LABELS = {"m1": "M1 (Geometric IK)", "m2": "M2 (CoM+Contact QP)", "m3": "M3 (Morphing TrajOpt)"}
TOP_OUTLIER_METRICS = ("skating_mps", "penetration_peak_mm", "acceleration_rms", "mpjpe_mm")
FIG1_METRICS = (
    ("mpjpe_mm", "Keypoint MPJPE (mm)"),
    ("foot_rot_err_deg", "Foot Orientation Err (deg)"),
    ("skating_mps", "Stance Skating (m/s)"),
    ("penetration_peak_mm", "Peak Penetration (mm)"),
    ("contact_f1", "Contact Consistency F1"),
    ("limit_hit_pct", "Joint Pos Limit Hits (%)"),
    ("acceleration_rms", "Joint Acc RMS (rad/s²)"),
    ("jerk_rms", "Joint Jerk RMS (rad/s³)"),
)

_WORKER_G1: G1KinematicsHelper | None = None


def _init_worker() -> None:
    """Create one MuJoCo kinematics helper per worker process."""
    global _WORKER_G1
    _WORKER_G1 = G1KinematicsHelper()


def _eval_one(
    method: str,
    trial: DiscoveredTrial,
    processed_root: Path,
) -> tuple[str, DiscoveredTrial, dict[str, Any], FloatArray, FloatArray]:
    """Evaluate a single (method, trial) pair inside a worker process."""
    assert _WORKER_G1 is not None
    csv_path = processed_root / trial.subject / method / trial.csv_name
    metrics, mean_q, mean_dq = evaluate_trial_full(csv_path, trial.mat_path, _WORKER_G1)
    metrics["method"] = method
    metrics["csv_name"] = trial.csv_name
    return method, trial, metrics, mean_q, mean_dq


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a list of dictionaries to CSV with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_by_condition(
    records: list[dict[str, Any]],
    methods: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Aggregate mean, std, and 95th percentile per condition group and overall."""
    groups = [*CONDITION_GROUPS, "Overall"]
    summary_rows: list[dict[str, Any]] = []
    for group in groups:
        for method in methods:
            subset = [
                r
                for r in records
                if r["method"] == method and (group == "Overall" or r["condition_group"] == group)
            ]
            if not subset:
                continue
            row: dict[str, Any] = {
                "condition_group": group,
                "method": method,
                "n_trials": len(subset),
            }
            for key in SUMMARY_METRIC_LABELS:
                vals = np.array([float(r[key]) for r in subset], dtype=float)
                vals = vals[np.isfinite(vals)]
                row[f"{key}_mean"] = float(vals.mean()) if vals.size else float("nan")
                row[f"{key}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
                row[f"{key}_p95"] = float(np.percentile(vals, 95)) if vals.size else float("nan")
            summary_rows.append(row)
    return summary_rows


def _compute_consistency_rows(
    curves_q: dict[tuple[str, str, int, int], FloatArray],
    methods: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Compute cross-subject standard deviation (deg) per (speed, grade) and method."""
    conditions = sorted({(vel, grade) for _, _, vel, grade in curves_q})
    rows: list[dict[str, Any]] = []
    for vel, grade in conditions:
        group = (
            "Run (6-8 km/h)"
            if vel >= 6
            else ("Walk Flat (0%)" if grade == 0 else "Walk Incline (5-10%)")
        )
        for method in methods:
            subj_curves = [
                arr
                for (m, _, v, g), arr in curves_q.items()
                if m == method and v == vel and g == grade and np.isfinite(arr).all()
            ]
            std_deg = compute_cross_subject_std(np.stack(subj_curves, axis=0)) if len(subj_curves) >= 2 else float("nan")
            rows.append(
                {
                    "condition_group": group,
                    "speed_kph": vel,
                    "grade": grade,
                    "method": method,
                    "n_subjects": len(subj_curves),
                    "cross_subject_std_deg": std_deg,
                }
            )
    return rows


def _write_markdown_report(
    path: Path,
    records: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    consistency_rows: list[dict[str, Any]],
    methods: tuple[str, ...],
    missing: list[str],
    excluded: list[str],
) -> None:
    """Write a concise Markdown report covering integrity, metrics, and consistency."""
    lines = ["# P1 Retargeting Evaluation Report (M1 vs M2 vs M3)", ""]

    # Module A: Integrity audit
    lines.append("## 1. Data Integrity Audit")
    lines.append(
        f"- Evaluated CSV files: `{len(records)}` (missing: `{len(missing)}`, "
        f"excluded corrupted: `{len(excluded)}`)"
    )
    if excluded:
        lines.append(
            f"- Excluded corrupted source trials: {', '.join(f'`{name}`' for name in sorted(set(excluded)))}"
        )
    for flag in ("finite_ok", "monotonic_time_ok", "unit_quat_ok", "frame_match_ok"):
        bad = sum(not r[flag] for r in records)
        lines.append(f"- `{flag}` failures: `{bad}`")
    if missing:
        lines.append(f"- Missing files (first 10): {', '.join(missing[:10])}")
    lines.append("")

    # Top-5 worst trials per metric per method
    lines.append("### Worst Top-5 Trials by Key Metric")
    for metric in TOP_OUTLIER_METRICS:
        lines.append(f"\n**{SUMMARY_METRIC_LABELS[metric]}**")
        lines.append("| Method | Top-5 Worst Trials |")
        lines.append("| :--- | :--- |")
        for method in methods:
            subset = [r for r in records if r["method"] == method and np.isfinite(r[metric])]
            worst = sorted(subset, key=lambda r: r[metric], reverse=True)[:5]
            items = ", ".join(f"`{r['csv_name']}` ({r[metric]:.3f})" for r in worst)
            lines.append(f"| {method.upper()} | {items} |")
    lines.append("")

    # Module B: Condition-grouped comparison tables
    lines.append("## 2. Quantitative Comparison by Condition Group (`mean ± std`)")
    for group in [*CONDITION_GROUPS, "Overall"]:
        lines.append(f"\n### {group}")
        header = "| Metric | " + " | ".join(m.upper() for m in methods) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in methods) + " |"
        lines.extend([header, sep])
        by_method = {
            r["method"]: r for r in summary_rows if r["condition_group"] == group
        }
        for key, label in SUMMARY_METRIC_LABELS.items():
            cells = []
            for method in methods:
                if method not in by_method:
                    cells.append("—")
                    continue
                mean_v = by_method[method][f"{key}_mean"]
                std_v = by_method[method][f"{key}_std"]
                cells.append(f"{mean_v:.3f} ± {std_v:.3f}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")

    # Module C: Cross-subject consistency
    lines.append("## 3. Cross-Subject Consistency (Lower = Better Morphology Normalization)")
    lines.append("| Condition Group | " + " | ".join(m.upper() for m in methods) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in methods) + " |")
    for group in [*CONDITION_GROUPS, "Overall"]:
        cells = []
        for method in methods:
            vals = [
                r["cross_subject_std_deg"]
                for r in consistency_rows
                if r["method"] == method
                and (group == "Overall" or r["condition_group"] == group)
                and np.isfinite(r["cross_subject_std_deg"])
            ]
            cells.append(f"{np.mean(vals):.2f}°" if vals else "—")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_metrics_by_condition(
    summary_rows: list[dict[str, Any]],
    methods: tuple[str, ...],
    out_path: Path,
) -> None:
    """Plot 2x4 grouped bar chart comparing M1/M2/M3 across the three condition groups."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), constrained_layout=True)
    x = np.arange(len(CONDITION_GROUPS))
    width = 0.25
    offsets = np.linspace(-width, width, len(methods)) if len(methods) > 1 else [0.0]

    lookup = {(r["condition_group"], r["method"]): r for r in summary_rows}
    for ax, (key, title) in zip(axes.flat, FIG1_METRICS):
        for offset, method in zip(offsets, methods):
            means = [lookup[(g, method)][f"{key}_mean"] for g in CONDITION_GROUPS]
            stds = [lookup[(g, method)][f"{key}_std"] for g in CONDITION_GROUPS]
            ax.bar(
                x + offset,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                color=METHOD_COLORS[method],
                label=METHOD_LABELS[method],
                alpha=0.9,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Walk\nFlat", "Walk\nIncline", "Run\n6-8 kph"], fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=len(methods),
        frameon=False,
        fontsize=11,
    )
    fig.suptitle(
        "Retargeting Quality Comparison Across Gait Regimes (mean ± std)",
        fontsize=14,
        y=1.08,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_waveforms_and_phase_portraits(
    curves_q: dict[tuple[str, str, int, int], FloatArray],
    curves_dq: dict[tuple[str, str, int, int], FloatArray],
    methods: tuple[str, ...],
    rep_subject: str,
    out_path: Path,
) -> None:
    """Plot sagittal cycle waveforms and (q, dq) phase portraits for Walk 4 and Run 7."""
    rep_conditions = [(4, 0, "Walk 4 km/h 0%"), (7, 0, "Run 7 km/h 0%")]
    joints = [(6, "Right Hip Pitch"), (9, "Right Knee"), (10, "Right Ankle Pitch")]
    phase = np.linspace(0.0, 100.0, CYCLE_RESAMPLE_POINTS)

    fig, axes = plt.subplots(len(joints), 4, figsize=(18, 10.5), constrained_layout=True)
    for row_idx, (j_idx, j_label) in enumerate(joints):
        for c_idx, (vel, grade, c_label) in enumerate(rep_conditions):
            ax_wave = axes[row_idx, 2 * c_idx]
            ax_phase = axes[row_idx, 2 * c_idx + 1]
            for method in methods:
                key = (method, rep_subject, vel, grade)
                if key not in curves_q:
                    continue
                q_deg = np.degrees(curves_q[key][:, j_idx])
                dq_deg = np.degrees(curves_dq[key][:, j_idx])
                rom = float(np.ptp(q_deg))
                ax_wave.plot(
                    phase,
                    q_deg,
                    color=METHOD_COLORS[method],
                    lw=1.8,
                    label=f"{method.upper()} (ROM {rom:.1f}°)",
                )
                ax_phase.plot(
                    q_deg,
                    dq_deg,
                    color=METHOD_COLORS[method],
                    lw=1.6,
                    label=method.upper(),
                )
            ax_wave.set_title(f"{c_label} — {j_label} Waveform", fontsize=10, fontweight="bold")
            ax_wave.set_xlabel("Gait Cycle (%)" if row_idx == len(joints) - 1 else "")
            ax_wave.set_ylabel("Angle (deg)")
            ax_wave.grid(True, linestyle="--", alpha=0.35)
            ax_wave.legend(fontsize=8, frameon=False)

            ax_phase.set_title(f"{c_label} — {j_label} Phase Portrait", fontsize=10, fontweight="bold")
            ax_phase.set_xlabel("Angle (deg)" if row_idx == len(joints) - 1 else "")
            ax_phase.set_ylabel("Ang. Vel (deg/s)")
            ax_phase.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Representative Cycle Waveforms & Phase Portraits ({rep_subject})",
        fontsize=14,
        y=1.02,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_outlier_heatmaps(
    records: list[dict[str, Any]],
    methods: tuple[str, ...],
    out_path: Path,
) -> None:
    """Plot Subject x Condition heatmaps for skating and peak penetration per method."""
    subjects = sorted({r["subject"] for r in records})
    conditions = sorted({(r["speed_kph"], r["grade"]) for r in records})
    cond_labels = [f"V{v}_D{g:02d}" for v, g in conditions]
    heatmap_specs = [
        ("skating_mps", "Stance Skating (m/s)", "YlOrRd"),
        ("penetration_peak_mm", "Peak Penetration (mm)", "YlOrRd"),
    ]

    fig, axes = plt.subplots(
        len(heatmap_specs),
        len(methods),
        figsize=(5.8 * len(methods), 4.8 * len(heatmap_specs)),
        constrained_layout=True,
    )
    if len(methods) == 1:
        axes = axes[:, None]

    lookup = {(r["method"], r["subject"], r["speed_kph"], r["grade"]): r for r in records}
    for row_idx, (metric, label, cmap) in enumerate(heatmap_specs):
        all_vals = [float(r[metric]) for r in records if np.isfinite(r[metric])]
        vmax = float(np.percentile(all_vals, 98)) if all_vals else 1.0
        for col_idx, method in enumerate(methods):
            grid = np.full((len(subjects), len(conditions)), np.nan)
            for i, subj in enumerate(subjects):
                for j, (vel, grade) in enumerate(conditions):
                    rec = lookup.get((method, subj, vel, grade))
                    if rec is not None:
                        grid[i, j] = float(rec[metric])
            ax = axes[row_idx, col_idx]
            im = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0.0, vmax=max(vmax, 1e-6))
            ax.set_title(f"{METHOD_LABELS[method]} — {label}", fontsize=10, fontweight="bold")
            ax.set_xticks(range(len(conditions)))
            ax.set_xticklabels(cond_labels, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(subjects)))
            ax.set_yticklabels(subjects, fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle("Subject × Condition Diagnostic Heatmaps", fontsize=14, y=1.02)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for batch retargeting evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=ALL_METHODS,
        default=list(ALL_METHODS),
        help="Retargeting methods to evaluate (default: m1 m2 m3).",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Optional subject filter, e.g. --subjects S01 S02.",
    )
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--rep-subject", default="S01", help="Subject for waveform/phase plots.")
    parser.add_argument(
        "--include-corrupted",
        action="store_true",
        help="Include known corrupted raw trials (e.g. S03_V04_D10.csv).",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures.")
    return parser.parse_args()


def main() -> None:
    """Run batch evaluation across all discovered trials and export tables + plots."""
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(env_var, "1")

    args = parse_args()
    methods = tuple(dict.fromkeys(args.methods))
    trials = discover_locomotion_trials(args.raw_dir)
    if args.subjects:
        wanted = {s.upper() for s in args.subjects}
        trials = [t for t in trials if t.subject in wanted]

    tasks: list[tuple[str, DiscoveredTrial]] = []
    missing: list[str] = []
    excluded: list[str] = []
    for method in methods:
        for trial in trials:
            if not args.include_corrupted and trial.csv_name in CORRUPTED_TRIALS:
                excluded.append(trial.csv_name)
                continue
            csv_path = args.processed_dir / trial.subject / method / trial.csv_name
            if csv_path.exists():
                tasks.append((method, trial))
            else:
                missing.append(f"{method}/{trial.csv_name}")

    print(
        f"Evaluating {len(tasks)} CSV files ({len(trials)} trials × {len(methods)} methods, "
        f"excluded={len(excluded)}, missing={len(missing)}) with workers={args.workers}"
    )
    if not tasks:
        print("No matching CSV files found.")
        return

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    curves_q: dict[tuple[str, str, int, int], FloatArray] = {}
    curves_dq: dict[tuple[str, str, int, int], FloatArray] = {}

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futures = [
            pool.submit(_eval_one, method, trial, args.processed_dir)
            for method, trial in tasks
        ]
        for idx, future in enumerate(as_completed(futures), start=1):
            method, trial, metrics, mean_q, mean_dq = future.result()
            records.append(metrics)
            curves_q[(method, trial.subject, trial.speed_kph, trial.grade)] = mean_q
            curves_dq[(method, trial.subject, trial.speed_kph, trial.grade)] = mean_dq
            if idx % 36 == 0 or idx == len(tasks):
                print(
                    f"[{idx:>3}/{len(tasks)}] elapsed={time.perf_counter() - t0:.1f}s "
                    f"last={method}/{trial.csv_name}"
                )

    records.sort(key=lambda r: (r["method"], r["subject"], r["speed_kph"], r["grade"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Export tables
    _write_csv(args.output_dir / "metrics_per_trial.csv", list(records[0].keys()), records)
    summary_rows = _summarize_by_condition(records, methods)
    _write_csv(
        args.output_dir / "summary_by_condition.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )
    consistency_rows = _compute_consistency_rows(curves_q, methods)
    _write_csv(
        args.output_dir / "cross_subject_consistency.csv",
        list(consistency_rows[0].keys()),
        consistency_rows,
    )
    _write_markdown_report(
        args.output_dir / "report.md",
        records,
        summary_rows,
        consistency_rows,
        methods,
        missing,
        excluded,
    )

    if not args.no_plots:
        _plot_metrics_by_condition(
            summary_rows,
            methods,
            args.output_dir / "fig1_metrics_by_condition.png",
        )
        _plot_waveforms_and_phase_portraits(
            curves_q,
            curves_dq,
            methods,
            args.rep_subject.upper(),
            args.output_dir / "fig2_waveform_and_phase_portrait.png",
        )
        _plot_outlier_heatmaps(
            records,
            methods,
            args.output_dir / "fig3_outlier_heatmaps.png",
        )

    print(f"Done in {time.perf_counter() - t0:.1f}s. Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
