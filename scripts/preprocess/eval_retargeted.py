"""Batch evaluation, integrity audit, and visualization for M1/M2/M3 retargeting."""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import (
    CONDITION_GROUPS,
    CORRUPTED_TRIALS,
    INTERIM_DATA_DIR,
    OUTPUTS_DIR,
    RAW_DATA_DIR,
    DiscoveredTrial,
    discover_locomotion_trials,
    write_dict_csv,
)
from src.preprocess.common import G1KinematicsHelper
from src.preprocess.loader import FloatArray
from src.preprocess.metrics import (
    SUMMARY_METRIC_LABELS,
    compute_cross_subject_std,
    evaluate_trial_full,
)
from src.preprocess.plotting import (
    plot_retarget_heatmaps,
    plot_retarget_metrics,
    plot_retarget_phase_portraits,
    plot_retarget_waveforms,
)

DEFAULT_OUTPUT_DIR = OUTPUTS_DIR / "preprocess"
ALL_METHODS = ("m1", "m2", "m3")
METHOD_LABELS = {"m1": "M1 (Geometric IK)", "m2": "M2 (CoM+Contact QP)", "m3": "M3 (Morphing TrajOpt)"}
TOP_OUTLIER_METRICS = ("skating_mps", "penetration_peak_mm", "acceleration_rms", "mpjpe_mm")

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
    write_dict_csv(path, rows, fieldnames=fieldnames)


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


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for batch retargeting evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=INTERIM_DATA_DIR)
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
        plot_retarget_metrics(
            summary_rows,
            methods,
            args.output_dir / "fig1_retarget_metrics",
        )
        plot_retarget_waveforms(
            curves_q,
            methods,
            args.rep_subject.upper(),
            args.output_dir / "fig2_retarget_waveforms",
        )
        plot_retarget_phase_portraits(
            curves_q,
            curves_dq,
            methods,
            args.rep_subject.upper(),
            args.output_dir / "fig3_retarget_phase_portraits",
        )
        plot_retarget_heatmaps(
            records,
            methods,
            args.output_dir / "fig4_retarget_heatmaps",
        )

    print(f"Done in {time.perf_counter() - t0:.1f}s. Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
