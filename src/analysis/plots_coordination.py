"""Symmetry (BAS/ROM), waveform consistency (CMC), and phase-locking (DP) plots (flat 6-speed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.coordination import compute_cmc
from src.analysis.plotting_core import (
    BLUE,
    FLAT_SPEEDS,
    GREEN,
    ORANGE,
    ORDERED_JOINTS,
    PUB_STYLE,
    PURPLE,
    SKY,
    TIER_COLORS,
    YELLOW,
    build_subject_speed_matrix,
    joint_label,
    left_channel,
    pair_label,
    plot_speed_trajectories_panel,
    plot_walk_run_segmented,
    save_figure,
    speed_tag,
)
from src.preprocess.loader import FloatArray

CORE_DP_PAIRS = (
    ("hip_pitch-knee", BLUE, "o", "-"),
    ("hip_pitch-ankle_pitch", SKY, "s", "-"),
    ("knee-ankle_pitch", GREEN, "D", "-"),
    ("hip_pitch-hip_roll", YELLOW, "^", "--"),
    ("knee-hip_roll", ORANGE, "v", "--"),
    ("ankle_pitch-hip_roll", PURPLE, "P", "--"),
)


@mpl.rc_context(PUB_STYLE)
def plot_symmetry_diagnostics(
    per_trial_rows: list[dict[str, Any]],
    subjects: list[str],
    out_dir: Path,
) -> None:
    """Plot bilateral anti-phase symmetry (BAS) and L/R ROM ratio across 6 flat speeds."""
    flat_rows = [
        r for r in per_trial_rows if int(r["grade"]) == 0 and int(r["speed_kph"]) in FLAT_SPEEDS
    ]

    for suffix, ylabel, ylim, fname in (
        ("bas", "BAS (bilateral waveform symmetry)", (-0.10, 1.05), "bas_by_speed"),
        ("rom_ratio", "L/R ROM ratio (amplitude symmetry)", (0.45, 1.04), "rom_ratio_by_speed"),
    ):
        fig, axes = plt.subplots(
            2, 3, figsize=(10.2, 5.8), sharex=True, sharey=True, constrained_layout=True
        )
        for idx, (ax, jname) in enumerate(zip(axes.flat, ORDERED_JOINTS)):
            mat = build_subject_speed_matrix(flat_rows, subjects, f"{jname}_{suffix}")
            plot_speed_trajectories_panel(
                ax,
                mat,
                TIER_COLORS[jname],
                title=joint_label(jname),
                ylim=ylim,
                show_walk_run_labels=(idx < 3),
            )
            ax.axhline(0.90, color="0.55", ls=":", lw=1.0, zorder=0)
        fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
        fig.supylabel(ylabel, fontsize=10.8)
        save_figure(fig, out_dir / fname)


@mpl.rc_context(PUB_STYLE)
def plot_cmc_diagnostics(
    per_trial_rows: list[dict[str, Any]],
    between_cmc_by_speed: dict[int, dict[str, tuple[float, float]]],
    loo_cmc_rows: list[dict[str, Any]],
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    subjects: list[str],
    out_dir: Path,
) -> None:
    """Plot Within vs Between CMC, Leave-One-Out CMC, and all 6 speeds 12-subject waveforms."""
    flat_rows = [
        r for r in per_trial_rows if int(r["grade"]) == 0 and int(r["speed_kph"]) in FLAT_SPEEDS
    ]
    x = np.arange(len(FLAT_SPEEDS), dtype=float)
    xw, xr = x[:3], x[3:]

    # 1. Within-CMC (12 subject lines + mean) vs Between-CMC (rm & std).
    fig, axes = plt.subplots(
        2, 3, figsize=(10.4, 6.0), sharex=True, sharey=True, constrained_layout=True
    )
    for idx, (ax, jname) in enumerate(zip(axes.flat, ORDERED_JOINTS)):
        mat_w = build_subject_speed_matrix(flat_rows, subjects, f"{jname}_cmc_within_rm")
        plot_speed_trajectories_panel(
            ax,
            mat_w,
            TIER_COLORS[jname],
            title=joint_label(jname),
            ylim=(0.15, 1.04),
            show_walk_run_labels=(idx < 3),
        )
        b_rm = np.array(
            [between_cmc_by_speed.get(sp, {}).get(jname, (np.nan, np.nan))[1] for sp in FLAT_SPEEDS]
        )
        b_std = np.array(
            [between_cmc_by_speed.get(sp, {}).get(jname, (np.nan, np.nan))[0] for sp in FLAT_SPEEDS]
        )
        plot_walk_run_segmented(
            ax,
            xw,
            b_rm[:3],
            xr,
            b_rm[3:],
            color=BLUE,
            lw=2.1,
            ls="--",
            marker="s",
            ms=4.5,
            label="Between-CMC (rm)" if idx == 0 else None,
            zorder=5,
        )
        plot_walk_run_segmented(
            ax,
            xw,
            b_std[:3],
            xr,
            b_std[3:],
            color=ORANGE,
            lw=1.9,
            ls=":",
            marker="^",
            ms=4.5,
            label="Between-CMC (std)" if idx == 0 else None,
            zorder=5,
        )
        if idx == 0:
            ax.plot(
                [], [], color="#111111", lw=2.3, marker="o", ms=5.0, label="Within-CMC (rm, mean)"
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
    fig.supylabel("CMC", fontsize=10.8)
    save_figure(fig, out_dir / "cmc_within_vs_between")

    # 2. Leave-One-Out CMC(rm) per subject across 6 speeds.
    fig, axes = plt.subplots(
        2, 3, figsize=(10.2, 5.8), sharex=True, sharey=True, constrained_layout=True
    )
    for idx, (ax, jname) in enumerate(zip(axes.flat, ORDERED_JOINTS)):
        mat_loo = build_subject_speed_matrix(loo_cmc_rows, subjects, f"{jname}_loo_cmc_rm")
        plot_speed_trajectories_panel(
            ax,
            mat_loo,
            TIER_COLORS[jname],
            title=joint_label(jname),
            ylim=(0.30, 1.04),
            show_walk_run_labels=(idx < 3),
        )
        ax.axhline(0.90, color="0.55", ls=":", lw=1.0, zorder=0)
    fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
    fig.supylabel("Leave-One-Out CMC (rm)", fontsize=10.8)
    save_figure(fig, out_dir / "cmc_loo_by_speed")

    # 3. All 6 speeds: 12-subject centered angle waveforms.
    for sp in FLAT_SPEEDS:
        curves = [
            q
            for (_, speed, grade), q in sorted(mean_q_by_key.items())
            if speed == sp and grade == 0
        ]
        if not curves:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.8), sharex=True, constrained_layout=True)
        for ax, jname in zip(axes.flat, ORDERED_JOINTS):
            q_rad = np.stack([left_channel(a, jname) for a in curves], axis=0)
            q_deg_raw = np.rad2deg(q_rad)
            q_deg = q_deg_raw - q_deg_raw.mean(axis=1, keepdims=True)
            mean = q_deg.mean(axis=0)
            sd = q_deg.std(axis=0, ddof=int(len(q_deg) > 1))
            cmc_rm = float(compute_cmc(q_rad[:, :, None], remove_offset=True)[0])
            cmc_std = float(compute_cmc(q_rad[:, :, None], remove_offset=False)[0])
            phase = np.linspace(0.0, 100.0, len(mean))
            ax.fill_between(phase, mean - sd, mean + sd, color=TIER_COLORS[jname], alpha=0.16, lw=0)
            ax.plot(phase, q_deg.T, color=TIER_COLORS[jname], alpha=0.30, lw=1.0)
            ax.plot(phase, mean, color="#111111", lw=2.3)
            ax.set_title(
                f"{joint_label(jname)}\nCMC(rm)={cmc_rm:.3f}, std={cmc_std:.3f}", fontsize=10.0
            )
            ax.set(xlim=(0.0, 100.0), xticks=[0, 25, 50, 75, 100])
            ax.grid(True)
        gait_name = "Walk" if sp <= 5 else "Run"
        fig.suptitle(f"Cross-subject centered waveforms — {gait_name} {sp} km/h", fontsize=11.5)
        fig.supxlabel("Gait cycle (%)", fontsize=10.8)
        fig.supylabel("Centered angle (°)", fontsize=10.8)
        save_figure(fig, out_dir / f"waveforms_{speed_tag(sp)}")


@mpl.rc_context(PUB_STYLE)
def plot_dp_diagnostics(
    per_trial_rows: list[dict[str, Any]],
    between_dp_by_speed: dict[int, dict[str, tuple[float, float, float]]],
    subjects: list[str],
    out_dir: Path,
) -> None:
    """Plot within- and between-subject DP in degrees with bootstrap intervals."""
    flat_rows = [
        r for r in per_trial_rows if int(r["grade"]) == 0 and int(r["speed_kph"]) in FLAT_SPEEDS
    ]

    # 1. 2x3 Small Multiples: per-subject trajectories + group mean ± SD (Walk/Run disconnected).
    fig, axes = plt.subplots(
        2, 3, figsize=(10.6, 6.0), sharex=True, sharey=True, constrained_layout=True
    )
    y_max = 0.0
    mats: list[FloatArray] = []
    for p_name, _, _, _ in CORE_DP_PAIRS:
        mat = build_subject_speed_matrix(flat_rows, subjects, f"crp_dp_{p_name}")
        mats.append(mat)
        if np.isfinite(mat).any():
            y_max = max(y_max, float(np.nanpercentile(mat, 98)))

    upper = max(25.0, y_max * 1.15)
    for idx, (ax, (p_name, _, _, _), mat) in enumerate(zip(axes.flat, CORE_DP_PAIRS, mats)):
        plot_speed_trajectories_panel(
            ax,
            mat,
            BLUE,
            title=pair_label(p_name),
            ylim=(0.0, upper),
            show_walk_run_labels=(idx < 3),
        )
    fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
    fig.supylabel("DP (°)", fontsize=10.8)
    save_figure(fig, out_dir / "dp_within_6pairs_by_speed")

    # 2. Between-Subject DP (°) across 6 speeds with subject-bootstrap CI (Walk/Run disconnected).
    fig, ax = plt.subplots(figsize=(8.6, 4.9), constrained_layout=True)
    x = np.arange(len(FLAT_SPEEDS), dtype=float)
    dodges = np.linspace(-0.15, 0.15, len(CORE_DP_PAIRS))
    max_b = 0.0
    for dodge, (p_name, color, marker, ls) in zip(dodges, CORE_DP_PAIRS):
        stats = [
            between_dp_by_speed.get(sp, {}).get(p_name, (np.nan, np.nan, np.nan))
            for sp in FLAT_SPEEDS
        ]
        means = np.array([s[0] for s in stats], dtype=float)
        ci_lo = np.array([s[1] for s in stats], dtype=float)
        ci_hi = np.array([s[2] for s in stats], dtype=float)
        if not np.isfinite(means).any():
            continue
        err_lo = np.maximum(means - ci_lo, 0.0)
        err_hi = np.maximum(ci_hi - means, 0.0)
        max_b = max(max_b, float(np.nanmax(ci_hi)))
        x_pos = x + dodge
        ax.errorbar(
            x_pos[:3],
            means[:3],
            yerr=np.vstack((err_lo[:3], err_hi[:3])),
            fmt=f"{marker}{ls}",
            color=color,
            lw=2.1,
            ms=6.2,
            capsize=3.2,
            elinewidth=1.4,
            label=pair_label(p_name),
        )
        ax.errorbar(
            x_pos[3:],
            means[3:],
            yerr=np.vstack((err_lo[3:], err_hi[3:])),
            fmt=f"{marker}{ls}",
            color=color,
            lw=2.1,
            ms=6.2,
            capsize=3.2,
            elinewidth=1.4,
        )
    ax.axvline(2.5, color="0.65", ls="--", lw=1.1, zorder=0)
    ax.text(
        1.0, 0.96, "Walk", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10.0
    )
    ax.text(
        4.0, 0.96, "Run", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10.0
    )
    ax.set_xticks(x, [str(s) for s in FLAT_SPEEDS])
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(0.0, max(20.0, max_b * 1.18))
    ax.set_xlabel("Treadmill speed (km/h)", fontsize=10.8)
    ax.set_ylabel("Between-subject DP (°)", fontsize=10.8)
    ax.grid(axis="y")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save_figure(fig, out_dir / "dp_between_subject_by_speed")
