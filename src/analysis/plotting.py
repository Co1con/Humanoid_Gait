"""Publication-quality figures for P2 lower-limb periodic DoF discovery."""

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.analysis.periodicity import (
    AUX_CHANNELS,
    CRP_JOINT_PAIRS,
    TrialCycles,
    compute_cmc,
)
from src.preprocess.common import LEG_JOINTS
from src.preprocess.loader import FloatArray

JOINT_LABELS = {
    "hip_pitch": "Hip Pitch",
    "hip_roll": "Hip Roll",
    "hip_yaw": "Hip Yaw",
    "knee": "Knee",
    "ankle_pitch": "Ankle Pitch",
    "ankle_roll": "Ankle Roll",
}
GROUP_COLORS = {
    "Walk Flat (0%)": "#4C72B0",
    "Walk Incline (5-10%)": "#55A868",
    "Run (6-8 km/h)": "#C44E52",
}
METHOD_COLORS = {"processed": "#2E8B57", "m1": "#4C72B0", "m2": "#DD8452"}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 180,
        }
    )


def plot_periodicity_scorecard(
    joint_overall: list[dict[str, Any]],
    joint_by_group: dict[str, list[dict[str, Any]]],
    output_path: Path,
) -> None:
    """Plot Fig 1: 4-metric heatmap scorecard (left) and condition-group composite comparison (right)."""
    _apply_style()
    fig, (ax_heat, ax_bar) = plt.subplots(
        1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    ordered = sorted(joint_overall, key=lambda r: r["composite_score"], reverse=True)
    joints = [r["joint"] for r in ordered]
    y_labels = [JOINT_LABELS[j] for j in joints]

    metric_cols = [
        ("her_phase", "HER\n(Phase, K=3)"),
        ("orbital_coherence", "Orbital\nCoherence"),
        ("bas", "Bilateral\nAnti-Phase"),
        ("cmc_between_rm", "Between-Subj\nCMC (rm)"),
        ("composite_score", "Composite\nScore"),
    ]
    mat = np.array([[r[col] for col, _ in metric_cols] for r in ordered], dtype=float)

    im = ax_heat.imshow(mat, cmap="YlGnBu", vmin=0.2, vmax=1.0, aspect="auto")
    ax_heat.set_xticks(np.arange(len(metric_cols)))
    ax_heat.set_xticklabels([lbl for _, lbl in metric_cols])
    ax_heat.set_yticks(np.arange(len(joints)))
    ax_heat.set_yticklabels(y_labels)
    ax_heat.set_title("Lower-Limb Periodicity Scorecard (Overall, 143 Trials)")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            color = "white" if val > 0.72 else "#1a1a1a"
            weight = "bold" if j == mat.shape[1] - 1 else "normal"
            ax_heat.text(j, i, f"{val:.3f}", ha="center", va="center", color=color, fontweight=weight)

    # Mark boundary between periodic and balance sets if both exist.
    n_per = sum(1 for r in ordered if r["assigned_set"] == "D_per")
    if 0 < n_per < len(ordered):
        ax_heat.axhline(n_per - 0.5, color="#D62728", linestyle="--", linewidth=1.8)
        ax_heat.text(
            len(metric_cols) - 0.52,
            n_per - 0.62,
            "D_per / D_bal boundary",
            color="#D62728",
            fontsize=8,
            ha="right",
            va="bottom",
            fontweight="bold",
        )

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.045, pad=0.03)
    cbar.set_label("Score (higher = more periodic)")

    # Right panel: composite score by condition group.
    groups = list(GROUP_COLORS.keys())
    x = np.arange(len(joints))
    width = 0.25
    for g_idx, group in enumerate(groups):
        lookup = {r["joint"]: r["composite_score"] for r in joint_by_group[group]}
        vals = [lookup[j] for j in joints]
        ax_bar.bar(
            x + (g_idx - 1) * width,
            vals,
            width=width,
            label=group,
            color=GROUP_COLORS[group],
            alpha=0.9,
        )
    ax_bar.axhline(0.88, color="#D62728", linestyle=":", linewidth=1.2, label="Threshold (0.88)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(y_labels, rotation=20, ha="right")
    ax_bar.set_ylim(0.0, 1.08)
    ax_bar.set_ylabel("Composite Periodicity Score")
    ax_bar.set_title("Periodicity Stability Across Locomotion Regimes")
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_phase_portraits_and_spectra(
    rep_cycles: TrialCycles,
    rep_label: str,
    output_path: Path,
) -> None:
    """Plot Fig 2: normalized (q, dq) phase portraits (top) and phase-domain harmonic spectra (bottom)."""
    _apply_style()
    fig, axes = plt.subplots(2, 6, figsize=(16.0, 5.8))

    cycles_q = rep_cycles.cycles_q[:, :, :6]
    cycles_dq = rep_cycles.cycles_dq[:, :, :6]

    for j_idx, joint in enumerate(LEG_JOINTS):
        ax_pp = axes[0, j_idx]
        q = cycles_q[:, :, j_idx]
        dq = cycles_dq[:, :, j_idx]
        qn = (q - np.mean(q)) / max(float(np.std(q)), 1e-12)
        dqn = (dq - np.mean(dq)) / max(float(np.std(dq)), 1e-12)
        mean_qn = np.mean(qn, axis=0)
        mean_dqn = np.mean(dqn, axis=0)

        is_sagittal = joint in ("hip_pitch", "knee", "ankle_pitch")
        line_color = "#1F77B4" if is_sagittal else "#D95F02"
        for c_idx in range(min(len(qn), 30)):
            ax_pp.plot(
                np.append(qn[c_idx], qn[c_idx, 0]),
                np.append(dqn[c_idx], dqn[c_idx, 0]),
                color=line_color,
                alpha=0.18,
                linewidth=0.7,
            )
        ax_pp.plot(
            np.append(mean_qn, mean_qn[0]),
            np.append(mean_dqn, mean_dqn[0]),
            color="#111111",
            linewidth=1.8,
        )
        dist_sq = (qn - mean_qn[None, :]) ** 2 + (dqn - mean_dqn[None, :]) ** 2
        oc = float(np.clip(1.0 - np.mean(dist_sq) / 2.0, 0.0, 1.0))
        ax_pp.set_title(f"{JOINT_LABELS[joint]}\nOC={oc:.3f}")
        ax_pp.set_xlim(-2.8, 2.8)
        ax_pp.set_ylim(-2.8, 2.8)
        ax_pp.set_aspect("equal", adjustable="box")
        ax_pp.grid(alpha=0.25)
        if j_idx == 0:
            ax_pp.set_ylabel("Norm. angular vel.")
        ax_pp.set_xlabel("Norm. angle")

        # Bottom row: harmonic power fraction for k = 1..8.
        ax_sp = axes[1, j_idx]
        centered = q - np.mean(q, axis=1, keepdims=True)
        spec = np.fft.rfft(centered, axis=1)
        power = np.abs(spec[:, 1:]) ** 2
        power[:, :-1] *= 2.0
        power_frac = np.mean(power / np.maximum(np.sum(power, axis=1, keepdims=True), 1e-12), axis=0)
        ks = np.arange(1, 9)
        colors = [line_color if k <= 3 else "#BBBBBB" for k in ks]
        ax_sp.bar(ks, power_frac[:8] * 100.0, color=colors, width=0.68)
        her3 = float(np.sum(power_frac[:3]))
        ax_sp.set_title(f"HER(K=3)={her3:.3f}")
        ax_sp.set_xticks(ks)
        ax_sp.set_ylim(0, 100)
        ax_sp.grid(axis="y", alpha=0.25)
        if j_idx == 0:
            ax_sp.set_ylabel("Harmonic energy (%)")
        ax_sp.set_xlabel("Harmonic order k")

    fig.suptitle(f"Phase-Plane Orbital Coherence & Harmonic Spectra ({rep_label}, Left Leg)", y=1.01, fontsize=11.5)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_coordination_and_manifold(
    speed_mean_curves: dict[int, FloatArray],
    crp_summary: dict[str, float],
    pca_vaf: dict[str, FloatArray],
    output_path: Path,
) -> None:
    """Plot Fig 3: Hip-Knee cyclogram across speeds (left), Hilbert CRP DP (mid), PCA VAF (right)."""
    _apply_style()
    fig, (ax_cyc, ax_crp, ax_pca) = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Left: Hip-Knee cyclogram across Walk 3-5 and Run 6-8 (flat 0%).
    cmap = plt.get_cmap("viridis")
    speeds = sorted(speed_mean_curves.keys())
    for idx, speed in enumerate(speeds):
        curve = np.degrees(speed_mean_curves[speed])
        hip = np.append(curve[:, 0], curve[0, 0])
        knee = np.append(curve[:, 3], curve[0, 3])
        style = "-" if speed <= 5 else "--"
        label = f"{'Walk' if speed <= 5 else 'Run'} {speed} km/h"
        ax_cyc.plot(hip, knee, linestyle=style, linewidth=1.8, color=cmap(idx / max(len(speeds) - 1, 1)), label=label)
        ax_cyc.scatter(hip[0], knee[0], color=cmap(idx / max(len(speeds) - 1, 1)), s=24, zorder=5)
    ax_cyc.set_xlabel("Left Hip Pitch (deg)")
    ax_cyc.set_ylabel("Left Knee Angle (deg)")
    ax_cyc.set_title("Hip-Knee Cyclogram Across Speeds (0% Grade)")
    ax_cyc.grid(alpha=0.25)
    ax_cyc.legend(frameon=False, ncol=2, loc="upper left", fontsize=7.8)

    # Middle: Hilbert CRP Deviation Phase (deg).
    pairs = [p[0] for p in CRP_JOINT_PAIRS]
    dp_vals = [crp_summary[p] for p in pairs]
    bar_colors = ["#1F77B4" if idx < 3 else "#D95F02" for idx in range(len(pairs))]
    y_pos = np.arange(len(pairs))
    ax_crp.barh(y_pos, dp_vals, color=bar_colors, alpha=0.9)
    ax_crp.set_yticks(y_pos)
    ax_crp.set_yticklabels(pairs)
    ax_crp.invert_yaxis()
    ax_crp.set_xlabel("Deviation Phase (deg, lower = tighter lock)")
    ax_crp.set_title("Hilbert CRP Phase-Locking Variability")
    ax_crp.grid(axis="x", alpha=0.25)
    for idx, val in enumerate(dp_vals):
        ax_crp.text(val + 0.6, idx, f"{val:.1f}°", va="center", fontsize=8.5)

    # Right: PCA cumulative VAF curves.
    palette = {
        "Sagittal 6-DoF": "#1F77B4",
        "Sagittal + HipRoll 8-DoF": "#2CA02C",
        "All Lower 12-DoF": "#D95F02",
    }
    for label, vaf in pca_vaf.items():
        ks = np.arange(1, len(vaf) + 1)
        ax_pca.plot(ks, vaf * 100.0, marker="o", linewidth=1.8, markersize=4.5, label=label, color=palette.get(label))
    ax_pca.axhline(90.0, color="#666666", linestyle=":", linewidth=1.1)
    ax_pca.axhline(95.0, color="#D62728", linestyle="--", linewidth=1.1)
    ax_pca.set_xticks(np.arange(1, 13))
    ax_pca.set_ylim(30, 102)
    ax_pca.set_xlabel("Number of Principal Components r")
    ax_pca.set_ylabel("Cumulative VAF (%)")
    ax_pca.set_title("Low-Dimensional Manifold Verification (PCA)")
    ax_pca.grid(alpha=0.25)
    ax_pca.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_cross_method_and_aux(
    cross_method_scores: dict[str, dict[str, float]] | None,
    aux_summary: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot Fig 4: Cross-method periodicity robustness (left) and pelvis aux channel metrics (right)."""
    _apply_style()
    n_panels = 2 if cross_method_scores else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6.6 * n_panels, 4.4))
    if n_panels == 1:
        axes = [axes]

    panel_idx = 0
    if cross_method_scores:
        ax = axes[panel_idx]
        panel_idx += 1
        methods = list(cross_method_scores.keys())
        joints = list(LEG_JOINTS)
        x = np.arange(len(joints))
        width = 0.25
        for m_idx, method in enumerate(methods):
            vals = [cross_method_scores[method][j] for j in joints]
            ax.bar(
                x + (m_idx - (len(methods) - 1) / 2.0) * width,
                vals,
                width=width,
                label=method.upper(),
                color=METHOD_COLORS.get(method, "#888888"),
                alpha=0.9,
            )
        ax.axhline(0.88, color="#D62728", linestyle=":", linewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([JOINT_LABELS[j] for j in joints], rotation=20, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Composite Periodicity Score")
        ax.set_title("Sensitivity Across Retargeting Methods")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, loc="lower left")

    ax_aux = axes[panel_idx]
    aux_metrics = [
        ("her_phase", "HER (Phase)"),
        ("orbital_coherence", "Orbital Coherence"),
        ("cmc_within", "Within CMC"),
        ("cmc_between_rm", "Between CMC (rm)"),
    ]
    x = np.arange(len(AUX_CHANNELS))
    width = 0.19
    aux_colors = ("#4C72B0", "#55A868", "#C44E52", "#8172B2")
    for m_idx, (col, label) in enumerate(aux_metrics):
        vals = [row[col] for row in aux_summary]
        ax_aux.bar(
            x + (m_idx - 1.5) * width,
            vals,
            width=width,
            label=label,
            color=aux_colors[m_idx],
            alpha=0.9,
        )
    ax_aux.set_xticks(x)
    ax_aux.set_xticklabels(["Pelvis Z (detrended)", "Pelvis Roll", "Pelvis Pitch"])
    ax_aux.set_ylim(0.0, 1.08)
    ax_aux.set_ylabel("Score")
    ax_aux.set_title("Auxiliary Floating-Base Periodicity (Reference Only)")
    ax_aux.grid(axis="y", alpha=0.25)
    ax_aux.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_cross_subject_and_condition(
    per_trial_rows: list[dict[str, Any]],
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    output_path: Path,
) -> None:
    """Plot Fig 5: 12-subject waveform overlay (top), per-subject heatmap (bottom-left), and 12-condition heatmap (bottom-right)."""
    _apply_style()
    fig = plt.figure(figsize=(16.2, 9.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.34)
    top_gs = outer[0].subgridspec(1, 6, wspace=0.28)
    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.1], wspace=0.36)

    # Panel A: 12-subject overlay at Walk 4 km/h 0% (left leg 6 joints, offset-removed for shape clarity).
    walk4_curves = np.stack(
        [v for (_, sp, gr), v in sorted(mean_q_by_key.items()) if sp == 4 and gr == 0],
        axis=0,
    )
    cmc_rm = compute_cmc(walk4_curves, remove_offset=True)
    phase_pct = np.linspace(0.0, 100.0, walk4_curves.shape[1], endpoint=False)

    for j_idx, joint in enumerate(LEG_JOINTS):
        ax = fig.add_subplot(top_gs[0, j_idx])
        curves_deg = np.degrees(walk4_curves[:, :, j_idx])
        curves_deg = curves_deg - np.mean(curves_deg, axis=1, keepdims=True)
        mean_deg = np.mean(curves_deg, axis=0)
        std_deg = np.std(curves_deg, axis=0)

        is_per = joint in ("hip_pitch", "knee", "hip_roll", "ankle_pitch")
        color = "#1F77B4" if is_per else "#D95F02"
        for s_idx in range(len(curves_deg)):
            ax.plot(phase_pct, curves_deg[s_idx], color=color, alpha=0.28, linewidth=0.9)
        ax.fill_between(phase_pct, mean_deg - std_deg, mean_deg + std_deg, color=color, alpha=0.16)
        ax.plot(phase_pct, mean_deg, color="#111111", linewidth=1.8)
        ax.set_title(f"{JOINT_LABELS[joint]}\nCMC(rm)={cmc_rm[j_idx]:.3f}")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Gait Cycle (%)")
        ax.grid(alpha=0.25)
        if j_idx == 0:
            ax.set_ylabel("Centered Angle (deg)")

    # Panel B: Per-subject periodicity heatmap (S01-S12 x 6 joints).
    ax_subj = fig.add_subplot(bot_gs[0, 0])
    subjects = sorted({r["subject"] for r in per_trial_rows})
    ordered_joints = ["hip_pitch", "knee", "hip_roll", "ankle_pitch", "ankle_roll", "hip_yaw"]
    subj_mat = np.zeros((len(subjects), len(ordered_joints)), dtype=float)
    for s_idx, subj in enumerate(subjects):
        s_rows = [r for r in per_trial_rows if r["subject"] == subj]
        for j_idx, jname in enumerate(ordered_joints):
            score = np.mean(
                [
                    0.25
                    * (
                        r[f"{jname}_her_phase"]
                        + r[f"{jname}_oc"]
                        + max(r[f"{jname}_bas"], 0.0)
                        + r[f"{jname}_cmc_within_rm"]
                    )
                    for r in s_rows
                ]
            )
            subj_mat[s_idx, j_idx] = float(score)

    im_s = ax_subj.imshow(subj_mat, cmap="YlGnBu", vmin=0.55, vmax=1.0, aspect="auto")
    ax_subj.set_xticks(np.arange(len(ordered_joints)))
    ax_subj.set_xticklabels([JOINT_LABELS[j] for j in ordered_joints], rotation=22, ha="right")
    ax_subj.set_yticks(np.arange(len(subjects)))
    ax_subj.set_yticklabels(subjects)
    ax_subj.axvline(3.5, color="#D62728", linestyle="--", linewidth=1.8)
    ax_subj.set_title("Per-Subject Periodicity Consistency (S01–S12, Within-Subject Composite)")
    for i in range(subj_mat.shape[0]):
        for j in range(subj_mat.shape[1]):
            v = subj_mat[i, j]
            ax_subj.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.80 else "#1a1a1a")
    fig.colorbar(im_s, ax=ax_subj, fraction=0.042, pad=0.02)

    # Panel C: Per-condition heatmap (12 speed x grade conditions x 6 joints, full 4-pillar Composite).
    ax_cond = fig.add_subplot(bot_gs[0, 1])
    conditions = sorted({(r["speed_kph"], r["grade"]) for r in per_trial_rows})
    cond_labels = [
        f"Run {sp} km/h" if sp >= 6 else f"Walk {sp} km/h ({gr}%)" for sp, gr in conditions
    ]
    cond_mat = np.zeros((len(conditions), len(ordered_joints)), dtype=float)
    for c_idx, (sp, gr) in enumerate(conditions):
        c_rows = [r for r in per_trial_rows if r["speed_kph"] == sp and r["grade"] == gr]
        c_curves = np.stack([v for (_, s, g), v in mean_q_by_key.items() if s == sp and g == gr], axis=0)
        cb_rm = compute_cmc(c_curves, remove_offset=True)
        for j_idx, jname in enumerate(ordered_joints):
            raw_j = LEG_JOINTS.index(jname)
            her = float(np.mean([r[f"{jname}_her_phase"] for r in c_rows]))
            oc = float(np.mean([r[f"{jname}_oc"] for r in c_rows]))
            bas = float(np.mean([max(r[f"{jname}_bas"], 0.0) for r in c_rows]))
            cmc_b = 0.5 * float(cb_rm[raw_j] + cb_rm[raw_j + 6])
            cond_mat[c_idx, j_idx] = 0.25 * (her + oc + bas + cmc_b)

    im_c = ax_cond.imshow(cond_mat, cmap="YlGnBu", vmin=0.55, vmax=1.0, aspect="auto")
    ax_cond.set_xticks(np.arange(len(ordered_joints)))
    ax_cond.set_xticklabels([JOINT_LABELS[j] for j in ordered_joints], rotation=22, ha="right")
    ax_cond.set_yticks(np.arange(len(conditions)))
    ax_cond.set_yticklabels(cond_labels)
    ax_cond.axvline(3.5, color="#D62728", linestyle="--", linewidth=1.8)
    ax_cond.axhline(8.5, color="#FFFFFF", linestyle=":", linewidth=1.4)
    ax_cond.set_title("Per-Condition Periodicity Consistency (12 Speed × Grade Regimes, Full Composite)")
    for i in range(cond_mat.shape[0]):
        for j in range(cond_mat.shape[1]):
            v = cond_mat[i, j]
            ax_cond.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.80 else "#1a1a1a")
    fig.colorbar(im_c, ax=ax_cond, fraction=0.042, pad=0.02)

    fig.suptitle(
        "Cross-Subject (S01–S12) & Cross-Condition (12 Regimes) Validation of 8-DoF D_per vs 4-DoF D_bal",
        y=0.985,
        fontsize=12.0,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
