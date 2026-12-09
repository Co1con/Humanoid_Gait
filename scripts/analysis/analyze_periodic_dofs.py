"""P2 quantitative periodic DoF discovery and decoupling analysis on curated G1 gait data."""

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.preprocess.run_retargeting import (
    DiscoveredTrial,
    discover_locomotion_trials,
)
from src.analysis.periodicity import (
    AUX_CHANNELS,
    CRP_JOINT_PAIRS,
    SAGITTAL_INDICES,
    SAGITTAL_PLUS_HIP_ROLL_INDICES,
    TrialCycles,
    compute_bilateral_symmetry,
    compute_cmc,
    compute_crp_deviation_phase,
    compute_her_phase_domain,
    compute_her_welch,
    compute_inter_protocol_cmc,
    compute_orbital_coherence,
    compute_pca_vaf,
    extract_trial_cycles,
)
from src.analysis.plotting import (
    plot_coordination_and_manifold,
    plot_cross_method_and_aux,
    plot_cross_subject_and_condition,
    plot_periodicity_scorecard,
    plot_phase_portraits_and_spectra,
)
from src.preprocess.common import LEG_JOINTS
from src.preprocess.loader import FloatArray

DEFAULT_RAW_ROOT = ROOT / "dataset" / "raw"
DEFAULT_PROCESSED_ROOT = ROOT / "dataset" / "processed"
DEFAULT_INTERIM_ROOT = ROOT / "dataset" / "interim"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "analysis"
CORRUPTED_TRIALS = frozenset({"S03_V04_D10.csv"})
CONDITION_GROUPS = ("Walk Flat (0%)", "Walk Incline (5-10%)", "Run (6-8 km/h)")
COMPOSITE_THRESHOLD = 0.88


def _condition_group(speed_kph: int, grade: int) -> str:
    if speed_kph >= 6:
        return "Run (6-8 km/h)"
    return "Walk Flat (0%)" if grade == 0 else "Walk Incline (5-10%)"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_dataset(
    trials: list[DiscoveredTrial],
    csv_resolver: Any,
    piecewise_rto: bool = False,
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, int, int], FloatArray],
    dict[tuple[str, int, int], FloatArray],
    dict[str, float],
    dict[str, FloatArray],
    TrialCycles | None,
]:
    """Run full periodicity metrics across all valid trials for one dataset source."""
    per_trial_rows: list[dict[str, Any]] = []
    mean_q_by_key: dict[tuple[str, int, int], FloatArray] = {}
    mean_aux_by_key: dict[tuple[str, int, int], FloatArray] = {}
    crp_accum: dict[str, list[float]] = defaultdict(list)
    rep_cycles: TrialCycles | None = None

    for trial in trials:
        csv_path = csv_resolver(trial)
        if not csv_path.exists():
            continue

        tc = extract_trial_cycles(csv_path, trial.mat_path, trial.grade, piecewise_rto=piecewise_rto)
        if trial.subject == "S01" and trial.speed_kph == 4 and trial.grade == 0:
            rep_cycles = tc

        her_welch = compute_her_welch(tc.time, tc.joints, tc.stride_freq_hz, max_harmonic=3)
        her_phase, k95 = compute_her_phase_domain(tc.cycles_q, max_harmonic=3)
        tube_width, oc, mono = compute_orbital_coherence(tc.cycles_q, tc.cycles_dq)
        mean_q = np.mean(tc.cycles_q, axis=0)
        bas, rom_ratio = compute_bilateral_symmetry(mean_q)
        cmc_within = compute_cmc(tc.cycles_q, remove_offset=False)
        cmc_within_rm = compute_cmc(tc.cycles_q, remove_offset=True)
        rom_deg = np.degrees(np.ptp(mean_q, axis=0))

        # Auxiliary pelvis channels.
        aux_her_phase, _ = compute_her_phase_domain(tc.cycles_aux, max_harmonic=3)
        aux_her_welch = compute_her_welch(tc.time, tc.aux, tc.stride_freq_hz, max_harmonic=3)
        dt_phase = (1.0 / tc.stride_freq_hz) / tc.cycles_aux.shape[1]
        cycles_daux = np.gradient(tc.cycles_aux, dt_phase, axis=1, edge_order=2)
        _, aux_oc, _ = compute_orbital_coherence(tc.cycles_aux, cycles_daux)
        aux_cmc_within = compute_cmc(tc.cycles_aux, remove_offset=True)

        crp_dp = compute_crp_deviation_phase(tc.cycles_hilbert_phase)
        for pair_name, dp_val in crp_dp.items():
            crp_accum[pair_name].append(dp_val)

        key = (trial.subject, trial.speed_kph, trial.grade)
        mean_q_by_key[key] = mean_q
        mean_aux_by_key[key] = np.mean(tc.cycles_aux, axis=0)

        group = _condition_group(trial.speed_kph, trial.grade)
        row: dict[str, Any] = {
            "subject": trial.subject,
            "speed_kph": trial.speed_kph,
            "grade": trial.grade,
            "condition_group": group,
            "n_cycles": tc.cycles_q.shape[0],
            "stride_freq_hz": tc.stride_freq_hz,
            "duty_factor": tc.duty_factor,
        }
        # Store symmetric 6-joint aggregates (left/right average) per trial.
        for j, jname in enumerate(LEG_JOINTS):
            row[f"{jname}_her_welch"] = 0.5 * (her_welch[j] + her_welch[j + 6])
            row[f"{jname}_her_phase"] = 0.5 * (her_phase[j] + her_phase[j + 6])
            row[f"{jname}_k95"] = 0.5 * (k95[j] + k95[j + 6])
            row[f"{jname}_tube_width"] = 0.5 * (tube_width[j] + tube_width[j + 6])
            row[f"{jname}_oc"] = 0.5 * (oc[j] + oc[j + 6])
            row[f"{jname}_monotonicity"] = 0.5 * (mono[j] + mono[j + 6])
            row[f"{jname}_bas"] = bas[j]
            row[f"{jname}_rom_ratio"] = rom_ratio[j]
            row[f"{jname}_cmc_within"] = 0.5 * (cmc_within[j] + cmc_within[j + 6])
            row[f"{jname}_cmc_within_rm"] = 0.5 * (cmc_within_rm[j] + cmc_within_rm[j + 6])
            row[f"{jname}_rom_deg"] = 0.5 * (rom_deg[j] + rom_deg[j + 6])

        for a_idx, aname in enumerate(AUX_CHANNELS):
            row[f"{aname}_her_welch"] = aux_her_welch[a_idx]
            row[f"{aname}_her_phase"] = aux_her_phase[a_idx]
            row[f"{aname}_oc"] = aux_oc[a_idx]
            row[f"{aname}_cmc_within"] = aux_cmc_within[a_idx]

        for pair_name, dp_val in crp_dp.items():
            row[f"crp_dp_{pair_name}"] = dp_val

        per_trial_rows.append(row)

    crp_summary = {k: float(np.mean(v)) for k, v in crp_accum.items()}
    if not mean_q_by_key:
        raise FileNotFoundError("No matching CSV files found; verify --processed-root / --interim-root paths.")

    # PCA low-dimensional manifold verification across all mean cycles.
    all_mean_q = np.stack(list(mean_q_by_key.values()), axis=0)
    pca_vaf = {
        "Sagittal 6-DoF": compute_pca_vaf(all_mean_q[:, :, SAGITTAL_INDICES]),
        "Sagittal + HipRoll 8-DoF": compute_pca_vaf(all_mean_q[:, :, SAGITTAL_PLUS_HIP_ROLL_INDICES]),
        "All Lower 12-DoF": compute_pca_vaf(all_mean_q),
    }
    return per_trial_rows, mean_q_by_key, mean_aux_by_key, crp_summary, pca_vaf, rep_cycles


def _aggregate_joints(
    per_trial_rows: list[dict[str, Any]],
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    group_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate per-joint periodicity metrics and compute between-subject CMC per condition."""
    subset = [
        r for r in per_trial_rows if group_filter is None or r["condition_group"] == group_filter
    ]

    # Compute between-subject CMC per (speed, grade), then average across conditions in this group.
    cond_curves: dict[tuple[int, int], list[FloatArray]] = defaultdict(list)
    for (subj, speed, grade), curve in mean_q_by_key.items():
        _ = subj
        if group_filter is None or _condition_group(speed, grade) == group_filter:
            cond_curves[(speed, grade)].append(curve)

    cmc_between_std_list: list[FloatArray] = []
    cmc_between_rm_list: list[FloatArray] = []
    for curves_list in cond_curves.values():
        if len(curves_list) < 2:
            continue
        stacked = np.stack(curves_list, axis=0)
        cmc_between_std_list.append(compute_cmc(stacked, remove_offset=False))
        cmc_between_rm_list.append(compute_cmc(stacked, remove_offset=True))

    cmc_between_std = np.mean(cmc_between_std_list, axis=0)
    cmc_between_rm = np.mean(cmc_between_rm_list, axis=0)

    summary_rows: list[dict[str, Any]] = []
    for j, jname in enumerate(LEG_JOINTS):
        her_welch = float(np.mean([r[f"{jname}_her_welch"] for r in subset]))
        her_phase = float(np.mean([r[f"{jname}_her_phase"] for r in subset]))
        k95 = float(np.mean([r[f"{jname}_k95"] for r in subset]))
        tube_width = float(np.mean([r[f"{jname}_tube_width"] for r in subset]))
        oc = float(np.mean([r[f"{jname}_oc"] for r in subset]))
        mono = float(np.mean([r[f"{jname}_monotonicity"] for r in subset]))
        bas = float(np.mean([r[f"{jname}_bas"] for r in subset]))
        rom_ratio = float(np.mean([r[f"{jname}_rom_ratio"] for r in subset]))
        cmc_within = float(np.mean([r[f"{jname}_cmc_within"] for r in subset]))
        cmc_within_rm = float(np.mean([r[f"{jname}_cmc_within_rm"] for r in subset]))
        rom_deg = float(np.mean([r[f"{jname}_rom_deg"] for r in subset]))
        cb_std = 0.5 * float(cmc_between_std[j] + cmc_between_std[j + 6])
        cb_rm = 0.5 * float(cmc_between_rm[j] + cmc_between_rm[j + 6])

        # Equal-weight composite score of the 4 core dimensionless periodicity pillars.
        composite = 0.25 * (her_phase + oc + max(bas, 0.0) + cb_rm)
        assigned = (
            "D_per"
            if (
                composite >= COMPOSITE_THRESHOLD
                and her_phase >= 0.85
                and oc >= 0.88
                and bas >= 0.85
                and cb_rm >= 0.85
            )
            else "D_bal"
        )
        summary_rows.append(
            {
                "group": group_filter or "Overall",
                "joint": jname,
                "rom_deg": rom_deg,
                "her_phase": her_phase,
                "her_welch": her_welch,
                "k95": k95,
                "tube_width": tube_width,
                "orbital_coherence": oc,
                "phase_monotonicity": mono,
                "bas": bas,
                "rom_sym_ratio": rom_ratio,
                "cmc_within": cmc_within,
                "cmc_within_rm": cmc_within_rm,
                "cmc_between_std": cb_std,
                "cmc_between_rm": cb_rm,
                "composite_score": composite,
                "assigned_set": assigned,
            }
        )
    return summary_rows


def _aggregate_aux(
    per_trial_rows: list[dict[str, Any]],
    mean_aux_by_key: dict[tuple[str, int, int], FloatArray],
) -> list[dict[str, Any]]:
    """Aggregate periodicity summary for auxiliary floating-base pelvis channels."""
    cond_curves: dict[tuple[int, int], list[FloatArray]] = defaultdict(list)
    for (_, speed, grade), curve in mean_aux_by_key.items():
        cond_curves[(speed, grade)].append(curve)
    cb_rm = np.mean([compute_cmc(np.stack(v, axis=0), remove_offset=True) for v in cond_curves.values()], axis=0)
    cb_std = np.mean([compute_cmc(np.stack(v, axis=0), remove_offset=False) for v in cond_curves.values()], axis=0)

    rows: list[dict[str, Any]] = []
    for idx, aname in enumerate(AUX_CHANNELS):
        rows.append(
            {
                "channel": aname,
                "her_phase": float(np.mean([r[f"{aname}_her_phase"] for r in per_trial_rows])),
                "her_welch": float(np.mean([r[f"{aname}_her_welch"] for r in per_trial_rows])),
                "orbital_coherence": float(np.mean([r[f"{aname}_oc"] for r in per_trial_rows])),
                "cmc_within": float(np.mean([r[f"{aname}_cmc_within"] for r in per_trial_rows])),
                "cmc_between_std": float(cb_std[idx]),
                "cmc_between_rm": float(cb_rm[idx]),
            }
        )
    return rows


def _write_markdown_report(
    output_path: Path,
    n_trials: int,
    joint_overall: list[dict[str, Any]],
    joint_by_group: dict[str, list[dict[str, Any]]],
    aux_summary: list[dict[str, Any]],
    crp_summary: dict[str, float],
    pca_vaf: dict[str, FloatArray],
    cross_method_scores: dict[str, dict[str, float]] | None,
    inter_proto_cmc: dict[str, FloatArray] | None,
    rto_cmc_gain: dict[str, float] | None,
) -> None:
    """Write a structured Markdown report summarizing P2 decoupling conclusions."""
    ordered = sorted(joint_overall, key=lambda r: r["composite_score"], reverse=True)
    d_per = [r["joint"] for r in ordered if r["assigned_set"] == "D_per"]
    d_bal = [r["joint"] for r in ordered if r["assigned_set"] == "D_bal"]

    lines = [
        "# P2 Quantitative Periodic DoF Discovery Report",
        "",
        f"- **Dataset**: `dataset/processed/` ({n_trials} valid trials across 12 subjects × 12 conditions; `S03_V04_D10` excluded)",
        f"- **Identified Core Periodic Set ($\\mathcal{{D}}_{{\\text{{per}}}}$)**: `{', '.join(d_per)}` ({len(d_per) * 2} DoF bilateral)",
        f"- **Identified Balance Regulation Set ($\\mathcal{{D}}_{{\\text{{bal}}}}$)**: `{', '.join(d_bal)}` ({len(d_bal) * 2} DoF bilateral)",
        "",
        "## 1. Overall Lower-Limb Periodicity Scorecard",
        "",
        "| Joint | ROM (°) | HER (Phase, K=3) | HER (Welch) | K95 | Tube Width | Orbital Coherence | Phase Mono. | BAS (π) | Within CMC (rm) | Between CMC (std / rm) | Composite | Set |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ordered:
        lines.append(
            f"| `{r['joint']}` | {r['rom_deg']:.1f} | {r['her_phase']:.3f} | {r['her_welch']:.3f} | "
            f"{r['k95']:.1f} | {r['tube_width']:.3f} | {r['orbital_coherence']:.3f} | "
            f"{r['phase_monotonicity']:.3f} | {r['bas']:.3f} | {r['cmc_within_rm']:.3f} | "
            f"{r['cmc_between_std']:.3f} / {r['cmc_between_rm']:.3f} | **{r['composite_score']:.3f}** | **{r['assigned_set']}** |"
        )

    lines.extend(["", "## 2. Composite Score Across Locomotion Regimes", ""])
    lines.append("| Joint | Walk Flat (0%) | Walk Incline (5–10%) | Run (6–8 km/h) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for r in ordered:
        j = r["joint"]
        vals = [
            next(row["composite_score"] for row in joint_by_group[g] if row["joint"] == j)
            for g in CONDITION_GROUPS
        ]
        lines.append(f"| `{j}` | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} |")

    lines.extend(["", "## 3. Inter-Joint Phase Locking (Hilbert CRP Deviation Phase)", ""])
    lines.append("| Joint Pair | Mean Deviation Phase (deg, lower = tighter lock) |")
    lines.append("| :--- | :---: |")
    for pair_name, _, _ in CRP_JOINT_PAIRS:
        lines.append(f"| `{pair_name}` | {crp_summary[pair_name]:.2f}° |")

    lines.extend(["", "## 4. Low-Dimensional Manifold Verification (PCA Cumulative VAF)", ""])
    lines.append("| Joint Subset | r=1 | r=2 | r=3 | r=4 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for label, vaf in pca_vaf.items():
        r_vals = [f"{vaf[k] * 100:.2f}%" if k < len(vaf) else "—" for k in range(4)]
        lines.append(f"| {label} | {r_vals[0]} | {r_vals[1]} | {r_vals[2]} | {r_vals[3]} |")

    lines.extend(["", "## 5. Auxiliary Floating-Base Pelvis Channels (Reference Only)", ""])
    lines.append("| Channel | HER (Phase) | HER (Welch) | Orbital Coherence | Within CMC | Between CMC (std / rm) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in aux_summary:
        lines.append(
            f"| `{r['channel']}` | {r['her_phase']:.3f} | {r['her_welch']:.3f} | "
            f"{r['orbital_coherence']:.3f} | {r['cmc_within']:.3f} | "
            f"{r['cmc_between_std']:.3f} / {r['cmc_between_rm']:.3f} |"
        )

    if cross_method_scores and inter_proto_cmc:
        lines.extend(["", "## 6. Sensitivity Across Retargeting Methods (Ferrari Inter-Protocol CMC)", ""])
        lines.append("| Joint | Processed Score | M1 Score | M2 Score | Inter-Protocol CMC (Processed vs M1 / M2) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for j_idx, jname in enumerate(LEG_JOINTS):
            c_m1 = 0.5 * float(inter_proto_cmc["m1"][j_idx] + inter_proto_cmc["m1"][j_idx + 6])
            c_m2 = 0.5 * float(inter_proto_cmc["m2"][j_idx] + inter_proto_cmc["m2"][j_idx + 6])
            lines.append(
                f"| `{jname}` | {cross_method_scores['processed'][jname]:.3f} | "
                f"{cross_method_scores['m1'][jname]:.3f} | {cross_method_scores['m2'][jname]:.3f} | "
                f"{c_m1:.3f} / {c_m2:.3f} |"
            )

    if rto_cmc_gain:
        lines.extend(["", "## 7. Event-Alignment Sensitivity (Piecewise RTO vs Linear Normalization)", ""])
        lines.append("| Joint | Δ Within-Subject CMC (Piecewise RTO − Linear) |")
        lines.append("| :--- | :---: |")
        for jname in LEG_JOINTS:
            lines.append(f"| `{jname}` | {rto_cmc_gain[jname]:+.4f} |")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--interim-root", type=Path, default=DEFAULT_INTERIM_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--cross-check-methods",
        action="store_true",
        help="Also run M1/M2 sensitivity check and Ferrari inter-protocol CMC.",
    )
    parser.add_argument(
        "--check-rto-alignment",
        action="store_true",
        help="Also run Helwig (2011) piecewise RTO event-alignment sensitivity check.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    all_trials = discover_locomotion_trials(args.raw_root)
    trials = [t for t in all_trials if t.csv_name not in CORRUPTED_TRIALS]
    print(f"[P2] Analyzing {len(trials)} valid trials from {args.processed_root}...")

    per_trial, mean_q_map, mean_aux_map, crp_summary, pca_vaf, rep_cycles = _evaluate_dataset(
        trials,
        lambda t: args.processed_root / t.subject / t.csv_name,
        piecewise_rto=False,
    )

    joint_overall = _aggregate_joints(per_trial, mean_q_map, group_filter=None)
    joint_by_group = {g: _aggregate_joints(per_trial, mean_q_map, group_filter=g) for g in CONDITION_GROUPS}
    aux_summary = _aggregate_aux(per_trial, mean_aux_map)

    cross_method_scores: dict[str, dict[str, float]] | None = None
    inter_proto_cmc: dict[str, FloatArray] | None = None
    if args.cross_check_methods:
        print("[P2] Running cross-method sensitivity check (M1 / M2)...")
        cross_method_scores = {
            "processed": {r["joint"]: r["composite_score"] for r in joint_overall}
        }
        inter_proto_cmc = {}
        shared_keys = sorted(mean_q_map.keys())
        curated_stack = np.stack([mean_q_map[k] for k in shared_keys], axis=0)
        for method in ("m1", "m2"):
            m_rows, m_q_map, _, _, _, _ = _evaluate_dataset(
                trials,
                lambda t, m=method: args.interim_root / t.subject / m / t.csv_name,
                piecewise_rto=False,
            )
            m_summary = _aggregate_joints(m_rows, m_q_map, group_filter=None)
            cross_method_scores[method] = {r["joint"]: r["composite_score"] for r in m_summary}
            m_stack = np.stack([m_q_map[k] for k in shared_keys], axis=0)
            inter_proto_cmc[method] = compute_inter_protocol_cmc(curated_stack, m_stack, remove_offset=True)

    rto_cmc_gain: dict[str, float] | None = None
    if args.check_rto_alignment:
        print("[P2] Running piecewise RTO event-alignment sensitivity check...")
        rto_rows, rto_q_map, _, _, _, _ = _evaluate_dataset(
            trials,
            lambda t: args.processed_root / t.subject / t.csv_name,
            piecewise_rto=True,
        )
        rto_summary = _aggregate_joints(rto_rows, rto_q_map, group_filter=None)
        lin_lookup = {r["joint"]: r["cmc_within_rm"] for r in joint_overall}
        rto_cmc_gain = {r["joint"]: r["cmc_within_rm"] - lin_lookup[r["joint"]] for r in rto_summary}

    # Export CSV tables.
    _write_csv(args.output_dir / "periodicity_per_trial.csv", per_trial)
    _write_csv(
        args.output_dir / "periodicity_summary.csv",
        joint_overall + [row for g in CONDITION_GROUPS for row in joint_by_group[g]],
    )
    _write_csv(args.output_dir / "aux_pelvis_summary.csv", aux_summary)

    # Export Markdown report.
    _write_markdown_report(
        args.output_dir / "report.md",
        len(per_trial),
        joint_overall,
        joint_by_group,
        aux_summary,
        crp_summary,
        pca_vaf,
        cross_method_scores,
        inter_proto_cmc,
        rto_cmc_gain,
    )

    # Generate publication figures.
    plot_periodicity_scorecard(
        joint_overall,
        joint_by_group,
        args.output_dir / "fig1_periodicity_scorecard.png",
    )
    if rep_cycles is not None:
        plot_phase_portraits_and_spectra(
            rep_cycles,
            "S01 Walk 4 km/h 0%",
            args.output_dir / "fig2_phase_portraits_and_spectra.png",
        )
    speed_curves: dict[int, FloatArray] = {}
    for speed in (3, 4, 5, 6, 7, 8):
        curves = [v for (_, sp, gr), v in mean_q_map.items() if sp == speed and gr == 0]
        if curves:
            speed_curves[speed] = np.mean(curves, axis=0)
    plot_coordination_and_manifold(
        speed_curves,
        crp_summary,
        pca_vaf,
        args.output_dir / "fig3_coordination_and_manifold.png",
    )
    plot_cross_method_and_aux(
        cross_method_scores,
        aux_summary,
        args.output_dir / "fig4_cross_method_and_aux.png",
    )
    plot_cross_subject_and_condition(
        per_trial,
        mean_q_map,
        args.output_dir / "fig5_cross_subject_and_condition.png",
    )

    elapsed = time.perf_counter() - t0
    print(f"[P2] Completed in {elapsed:.1f}s. Report & figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
