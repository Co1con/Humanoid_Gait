"""Flat-ground 6-speed (Walk 3-5, Run 6-8 km/h) per-subject & cross-subject P2 diagnostic suite."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.coordination import (
    CRP_JOINT_PAIRS,
    compute_between_subject_dp_stats,
    compute_bilateral_symmetry,
    compute_cmc,
    compute_crp_deviation_phase,
    compute_leave_one_out_cmc,
    compute_mean_crp_curve,
)
from src.analysis.data import extract_trial_cycles, load_raw_hip_knee_cycle_mean
from src.analysis.embedding import compute_phase_space_embedding_health
from src.analysis.pca_analysis import (
    evaluate_hip_knee_geometry_flat_6speed,
    evaluate_pca_flat_6speed,
)
from src.analysis.periodicity import (
    compute_her_phase_domain,
    compute_her_welch,
    compute_orbital_coherence,
)
from src.analysis.plots_coordination import (
    plot_cmc_diagnostics,
    plot_dp_diagnostics,
    plot_symmetry_diagnostics,
)
from src.analysis.plots_embedding import plot_embedding_and_transfer_diagnostics
from src.analysis.plots_pca import plot_pca_diagnostics
from src.analysis.plots_periodicity import (
    plot_her_diagnostics,
    plot_orbital_coherence_diagnostics,
    plot_overview_scorecard,
)
from src.analysis.plotting_core import FLAT_SPEEDS, ORDERED_JOINTS
from src.config import (
    ANALYSIS_OUTPUT_DIR,
    LEG_JOINTS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    discover_locomotion_trials,
    ensure_dir,
    write_dict_csv,
)
from src.preprocess.loader import FloatArray

TOPIC_NAMES = (
    "01_overview",
    "02_her",
    "03_orbital_coherence",
    "04_symmetry_bas",
    "05_cmc",
    "06_dp",
    "07_pca",
    "08_embedding_and_transfer",
)


def _avg_lr(values_12: FloatArray) -> FloatArray:
    """Average left (0..5) and right (6..11) channels."""
    return 0.5 * (values_12[:6] + values_12[6:])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run flat-ground 6-speed P2 diagnostic analysis & plotting."
    )
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--raw-root", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=ANALYSIS_OUTPUT_DIR / "flat_6speed")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate all 8 topic folders even if they already exist.",
    )
    return parser.parse_args()


def _detect_missing_topics(out_root: Path, force: bool) -> set[str]:
    """Return topic folder names that are missing (or empty of PNGs), or all if force=True."""
    if force:
        return set(TOPIC_NAMES)
    missing: set[str] = set()
    for name in TOPIC_NAMES:
        folder = out_root / name
        if not folder.exists() or not any(folder.glob("*.png")):
            missing.add(name)
    return missing


def main() -> None:
    """Generate the requested flat-ground diagnostic topics."""
    args = _parse_args()
    out_root = ensure_dir(args.output_root)
    topic_dirs = {name: out_root / name for name in TOPIC_NAMES}

    targets = _detect_missing_topics(out_root, force=args.force)
    if not targets:
        print(f"[P2 Flat 6-Speed] All 8 topic folders already exist under {out_root}.")
        print("  Delete any subfolder (e.g. 07_pca) to regenerate only that part, or pass --force.")
        return

    skipped = [name for name in TOPIC_NAMES if name not in targets]
    print(f"[P2 Flat 6-Speed] Generating: {', '.join(sorted(targets))}")
    if skipped:
        print(f"[P2 Flat 6-Speed] Skipping existing: {', '.join(skipped)}")

    all_trials = discover_locomotion_trials(args.raw_root, exclude_corrupted=True)
    flat_trials = [t for t in all_trials if t.grade == 0 and t.speed_kph in FLAT_SPEEDS]
    if not flat_trials:
        raise RuntimeError(
            f"No flat-ground (speeds={FLAT_SPEEDS}) trials found under {args.processed_root}"
        )

    subjects = sorted({t.subject for t in flat_trials})
    print(f"[P2 Flat 6-Speed] Loading {len(flat_trials)} trials across {len(subjects)} subjects...")

    need_per_trial = bool(
        targets
        & {"01_overview", "02_her", "03_orbital_coherence", "04_symmetry_bas", "05_cmc", "06_dp"}
    )
    need_between_cmc = bool(targets & {"01_overview", "05_cmc"})
    need_dp = "06_dp" in targets
    need_pca = "07_pca" in targets
    need_embedding = "08_embedding_and_transfer" in targets

    per_trial_rows: list[dict[str, Any]] = []
    mean_q_by_key: dict[tuple[str, int, int], FloatArray] = {}
    mean_dq_by_key: dict[tuple[str, int, int], FloatArray] = {}
    freq_by_key: dict[tuple[str, int, int], float] = {}
    mean_crp_by_speed: dict[int, list[dict[str, FloatArray]]] = defaultdict(list)
    raw_hip_knee_by_speed: dict[int, dict[str, FloatArray]] = defaultdict(dict)

    for trial in flat_trials:
        csv_path = args.processed_root / trial.subject / trial.csv_name
        if not csv_path.exists():
            continue
        tc = extract_trial_cycles(csv_path, trial.mat_path, grade=trial.grade)
        mean_q = np.mean(tc.cycles_q, axis=0)
        mean_dq = np.mean(tc.cycles_dq, axis=0)
        key = (trial.subject, trial.speed_kph, trial.grade)
        mean_q_by_key[key] = mean_q
        mean_dq_by_key[key] = mean_dq
        freq_by_key[key] = float(tc.stride_freq_hz)

        if need_embedding and trial.mat_path.exists():
            raw_hip_knee_by_speed[trial.speed_kph][trial.subject] = load_raw_hip_knee_cycle_mean(
                trial.mat_path
            )

        if not need_per_trial:
            continue

        her_w = _avg_lr(compute_her_welch(tc.time, tc.joints, tc.stride_freq_hz))
        her_p_raw, k95_raw = compute_her_phase_domain(tc.cycles_q)
        her_p = _avg_lr(her_p_raw)
        k95 = _avg_lr(k95_raw)
        _, oc_raw, mono_raw = compute_orbital_coherence(tc.cycles_q, tc.cycles_dq)
        oc = _avg_lr(oc_raw)
        mono = _avg_lr(mono_raw)
        bas, rom_ratio = compute_bilateral_symmetry(mean_q)
        cmc_w_std = _avg_lr(compute_cmc(tc.cycles_q, remove_offset=False))
        cmc_w_rm = _avg_lr(compute_cmc(tc.cycles_q, remove_offset=True))

        row: dict[str, Any] = {
            "subject": trial.subject,
            "speed_kph": trial.speed_kph,
            "grade": trial.grade,
            "n_cycles": int(tc.cycles_q.shape[0]),
            "stride_freq_hz": float(tc.stride_freq_hz),
            "duty_factor": float(tc.duty_factor),
        }
        for j_idx, jname in enumerate(LEG_JOINTS):
            row[f"{jname}_her_welch"] = float(her_w[j_idx])
            row[f"{jname}_her_phase"] = float(her_p[j_idx])
            row[f"{jname}_k95"] = float(k95[j_idx])
            row[f"{jname}_oc"] = float(oc[j_idx])
            row[f"{jname}_phase_mono"] = float(mono[j_idx])
            row[f"{jname}_bas"] = float(bas[j_idx])
            row[f"{jname}_rom_ratio"] = float(rom_ratio[j_idx])
            row[f"{jname}_cmc_within_std"] = float(cmc_w_std[j_idx])
            row[f"{jname}_cmc_within_rm"] = float(cmc_w_rm[j_idx])
        if need_dp or "01_overview" in targets:
            crp_dp = compute_crp_deviation_phase(tc.cycles_hilbert_phase)
            for pair_name, dp_val in crp_dp.items():
                row[f"crp_dp_{pair_name}"] = float(dp_val)
        if need_dp:
            mean_crp_by_speed[trial.speed_kph].append(
                compute_mean_crp_curve(tc.cycles_hilbert_phase)
            )
        per_trial_rows.append(row)

    between_cmc_by_speed: dict[int, dict[str, tuple[float, float]]] = {}
    between_cmc_rows: list[dict[str, Any]] = []
    loo_cmc_rows: list[dict[str, Any]] = []
    between_dp_by_speed: dict[int, dict[str, tuple[float, float, float]]] = {}
    between_dp_rows: list[dict[str, Any]] = []

    if need_between_cmc or need_dp:
        for sp in FLAT_SPEEDS:
            sp_subjs = sorted(
                s for (s, speed, grade) in mean_q_by_key if speed == sp and grade == 0
            )
            if need_between_cmc and len(sp_subjs) >= 2:
                stacked = np.stack([mean_q_by_key[(s, sp, 0)] for s in sp_subjs], axis=0)
                b_std = _avg_lr(compute_cmc(stacked, remove_offset=False))
                b_rm = _avg_lr(compute_cmc(stacked, remove_offset=True))
                loo_rm = compute_leave_one_out_cmc(stacked, remove_offset=True)

                between_cmc_by_speed[sp] = {}
                b_row: dict[str, Any] = {"speed_kph": sp, "n_subjects": len(sp_subjs)}
                for j_idx, jname in enumerate(LEG_JOINTS):
                    between_cmc_by_speed[sp][jname] = (float(b_std[j_idx]), float(b_rm[j_idx]))
                    b_row[f"{jname}_cmc_between_std"] = float(b_std[j_idx])
                    b_row[f"{jname}_cmc_between_rm"] = float(b_rm[j_idx])
                between_cmc_rows.append(b_row)

                for s_idx, subj in enumerate(sp_subjs):
                    l_row: dict[str, Any] = {"subject": subj, "speed_kph": sp, "grade": 0}
                    avg_loo = _avg_lr(loo_rm[s_idx])
                    for j_idx, jname in enumerate(LEG_JOINTS):
                        l_row[f"{jname}_loo_cmc_rm"] = float(avg_loo[j_idx])
                    loo_cmc_rows.append(l_row)

            if need_dp and len(mean_crp_by_speed[sp]) >= 2:
                b_dp = compute_between_subject_dp_stats(mean_crp_by_speed[sp])
                between_dp_by_speed[sp] = b_dp
                row_dp: dict[str, Any] = {"speed_kph": sp, "n_subjects": len(mean_crp_by_speed[sp])}
                for p, _, _ in CRP_JOINT_PAIRS:
                    if p in b_dp:
                        row_dp[f"between_dp_{p}_mean"] = float(b_dp[p][0])
                        row_dp[f"between_dp_{p}_ci_lo"] = float(b_dp[p][1])
                        row_dp[f"between_dp_{p}_ci_hi"] = float(b_dp[p][2])
                between_dp_rows.append(row_dp)

    if "01_overview" in targets:
        write_dict_csv(
            topic_dirs["01_overview"] / "tables" / "per_trial_flat_6speed.csv", per_trial_rows
        )
        plot_overview_scorecard(
            per_trial_rows, between_cmc_by_speed, loo_cmc_rows, subjects, topic_dirs["01_overview"]
        )

    if "02_her" in targets:
        plot_her_diagnostics(per_trial_rows, mean_q_by_key, subjects, topic_dirs["02_her"])

    if "03_orbital_coherence" in targets:
        plot_orbital_coherence_diagnostics(
            per_trial_rows,
            mean_q_by_key,
            mean_dq_by_key,
            subjects,
            topic_dirs["03_orbital_coherence"],
        )

    if "04_symmetry_bas" in targets:
        plot_symmetry_diagnostics(per_trial_rows, subjects, topic_dirs["04_symmetry_bas"])

    if "05_cmc" in targets:
        write_dict_csv(
            topic_dirs["05_cmc"] / "tables" / "between_cmc_by_speed.csv", between_cmc_rows
        )
        write_dict_csv(topic_dirs["05_cmc"] / "tables" / "loo_cmc_per_subject.csv", loo_cmc_rows)
        plot_cmc_diagnostics(
            per_trial_rows,
            between_cmc_by_speed,
            loo_cmc_rows,
            mean_q_by_key,
            subjects,
            topic_dirs["05_cmc"],
        )

    if need_dp:
        write_dict_csv(topic_dirs["06_dp"] / "tables" / "between_dp_by_speed.csv", between_dp_rows)
        plot_dp_diagnostics(per_trial_rows, between_dp_by_speed, subjects, topic_dirs["06_dp"])

    if need_pca:
        pca_results = evaluate_pca_flat_6speed(mean_q_by_key, speeds=FLAT_SPEEDS)
        hip_knee_geom = evaluate_hip_knee_geometry_flat_6speed(
            mean_q_by_key, freq_by_key, speeds=FLAT_SPEEDS
        )
        write_dict_csv(
            topic_dirs["07_pca"] / "tables" / "pca_per_subject_and_loo.csv",
            pca_results["per_subject_rows"],
        )
        write_dict_csv(
            topic_dirs["07_pca"] / "tables" / "hip_knee_pca_per_subject.csv",
            hip_knee_geom["per_subject_rows"],
        )
        write_dict_csv(
            topic_dirs["07_pca"] / "tables" / "hip_knee_pca_summary.csv",
            hip_knee_geom["summary_rows"],
        )
        plot_pca_diagnostics(
            pca_results, subjects, topic_dirs["07_pca"], hip_knee_geom=hip_knee_geom
        )

    if need_embedding:
        embedding_rows = compute_phase_space_embedding_health(mean_q_by_key, mean_dq_by_key)
        write_dict_csv(
            topic_dirs["08_embedding_and_transfer"] / "tables" / "embedding_health_6speed.csv",
            embedding_rows,
        )
        plot_embedding_and_transfer_diagnostics(
            embedding_rows,
            raw_hip_knee_by_speed,
            mean_q_by_key,
            topic_dirs["08_embedding_and_transfer"],
        )

    print(f"[P2 Flat 6-Speed] Done! Joint order: {', '.join(ORDERED_JOINTS)}")


if __name__ == "__main__":
    main()
