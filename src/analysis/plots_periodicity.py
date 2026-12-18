"""Periodicity, harmonic structure, and orbital coherence diagnostic plots (flat 6-speed)."""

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
    SKY,
    TIER_COLORS,
    build_subject_speed_matrix,
    joint_label,
    left_channel,
    plot_speed_trajectories_panel,
    save_figure,
    smooth_closed_2d,
    speed_tag,
)
from src.config import LEG_JOINTS
from src.preprocess.loader import FloatArray


def _draw_annotated_heatmap(
    ax: mpl.axes.Axes,
    data: FloatArray,
    row_labels: list[str],
    col_labels: list[str],
    *,
    vmin: float,
    vmax: float,
    fmt: str = ".2f",
    cmap: str = "YlGnBu",
) -> mpl.image.AxesImage:
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    mid = 0.5 * (vmin + vmax)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isfinite(val):
                ax.text(
                    j,
                    i,
                    format(val, fmt),
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    color="white" if val > mid else "#111111",
                )
    return im


@mpl.rc_context(PUB_STYLE)
def plot_overview_scorecard(
    per_trial_rows: list[dict[str, Any]],
    between_cmc_by_speed: dict[int, dict[str, tuple[float, float]]],
    loo_cmc_rows: list[dict[str, Any]],
    subjects: list[str],
    out_dir: Path,
) -> None:
    """Plot 6-speed cross-subject and per-subject (S01-S12) 6-joint x 5-metric heatmaps."""
    flat_rows = [
        r for r in per_trial_rows if int(r["grade"]) == 0 and int(r["speed_kph"]) in FLAT_SPEEDS
    ]
    row_labels = [joint_label(j) for j in ORDERED_JOINTS]

    # Index lookup for fast per-(subject, speed) retrieval.
    trial_map = {(str(r["subject"]), int(r["speed_kph"])): r for r in flat_rows}
    loo_map = {(str(r["subject"]), int(r["speed_kph"])): r for r in loo_cmc_rows}

    # 1. Cross-subject per-condition overview: 2x3 panels (Walk 3-5, Run 6-8), 6 joints x 5 metrics.
    group_cols = (
        ("HER\n(phase)", "her_phase"),
        ("OC", "oc"),
        ("BAS", "bas"),
        ("Within\nCMC", "cmc_within_rm"),
        ("Between\nCMC", None),
    )
    col_labels = [label for label, _ in group_cols]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6), constrained_layout=True)
    im = None
    for idx, (ax, sp) in enumerate(zip(axes.flat, FLAT_SPEEDS)):
        s_rows = [r for r in flat_rows if int(r["speed_kph"]) == sp]
        mat = np.full((len(ORDERED_JOINTS), len(group_cols)), np.nan)
        for i, jname in enumerate(ORDERED_JOINTS):
            for j, (_, key) in enumerate(group_cols):
                if key is not None:
                    vals = [r[f"{jname}_{key}"] for r in s_rows if f"{jname}_{key}" in r]
                    mat[i, j] = float(np.mean(vals)) if vals else np.nan
                else:
                    mat[i, j] = between_cmc_by_speed.get(sp, {}).get(jname, (np.nan, np.nan))[1]
        im = _draw_annotated_heatmap(ax, mat, row_labels, col_labels, vmin=0.40, vmax=1.00)
        ax.set_title(f"{'Walk' if sp <= 5 else 'Run'} {sp} km/h (n={len(s_rows)})", pad=6)
        if idx % 3 != 0:
            ax.set_yticks(range(len(row_labels)), [""] * len(row_labels))
        if idx < 3:
            ax.set_xticks(range(len(col_labels)), [""] * len(col_labels))
    if im is not None:
        fig.colorbar(im, ax=axes, fraction=0.022, pad=0.02, label="Metric value (CMC uses rm)")
    fig.suptitle("Cross-subject metric overview by speed (6 joints × 5 metrics)", fontsize=12.0)
    save_figure(fig, out_dir / "overview_by_speed_6panels")

    # 2. Per-subject per-condition overview: one 2x3 figure per subject (S01..S12).
    subj_cols = (
        ("HER\n(phase)", "her_phase"),
        ("OC", "oc"),
        ("BAS", "bas"),
        ("Within\nCMC", "cmc_within_rm"),
        ("LOO\nCMC", "loo_cmc_rm"),
    )
    s_col_labels = [label for label, _ in subj_cols]
    per_subj_dir = out_dir / "per_subject"
    for subj in subjects:
        fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6), constrained_layout=True)
        im_s = None
        for idx, (ax, sp) in enumerate(zip(axes.flat, FLAT_SPEEDS)):
            t_row = trial_map.get((subj, sp))
            l_row = loo_map.get((subj, sp))
            mat = np.full((len(ORDERED_JOINTS), len(subj_cols)), np.nan)
            for i, jname in enumerate(ORDERED_JOINTS):
                for j, (_, key) in enumerate(subj_cols):
                    if key == "loo_cmc_rm":
                        if l_row is not None and f"{jname}_loo_cmc_rm" in l_row:
                            mat[i, j] = float(l_row[f"{jname}_loo_cmc_rm"])
                    elif t_row is not None and f"{jname}_{key}" in t_row:
                        mat[i, j] = float(t_row[f"{jname}_{key}"])
            im_s = _draw_annotated_heatmap(ax, mat, row_labels, s_col_labels, vmin=0.40, vmax=1.00)
            n_c = int(t_row["n_cycles"]) if t_row is not None else 0
            ax.set_title(f"{'Walk' if sp <= 5 else 'Run'} {sp} km/h ({n_c} cycles)", pad=6)
            if idx % 3 != 0:
                ax.set_yticks(range(len(row_labels)), [""] * len(row_labels))
            if idx < 3:
                ax.set_xticks(range(len(s_col_labels)), [""] * len(s_col_labels))
        if im_s is not None:
            fig.colorbar(
                im_s, ax=axes, fraction=0.022, pad=0.02, label="Metric value (CMC uses rm)"
            )
        fig.suptitle(
            f"Subject {subj} — per-speed metric overview (6 joints × 5 metrics)", fontsize=12.0
        )
        save_figure(fig, per_subj_dir / f"overview_{subj}")

    # 3. Data completeness: valid stride count per (subject, speed).
    n_cyc = build_subject_speed_matrix(flat_rows, subjects, "n_cycles")
    fig, ax = plt.subplots(figsize=(6.8, 4.8), constrained_layout=True)
    im2 = _draw_annotated_heatmap(
        ax,
        n_cyc,
        subjects,
        [f"{'W' if s <= 5 else 'R'}{s}" for s in FLAT_SPEEDS],
        vmin=float(np.nanmin(n_cyc)) if np.isfinite(n_cyc).any() else 0.0,
        vmax=float(np.nanmax(n_cyc)) if np.isfinite(n_cyc).any() else 50.0,
        fmt=".0f",
        cmap="Blues",
    )
    ax.axvline(2.5, color="0.45", ls="--", lw=1.6)
    ax.set_xlabel("Flat-ground speed (km/h)")
    ax.set_title("Valid gait cycle count per subject and speed")
    fig.colorbar(im2, ax=ax, label="Valid cycles")
    save_figure(fig, out_dir / "data_completeness_12x6")


def _harmonic_breakdown(mean_q_list: list[FloatArray]) -> tuple[FloatArray, FloatArray]:
    """Compute mean (H1, H2, H3, H4+) energy shares (6, 4) and mean K95 (6,) across subjects."""
    n_joints = len(ORDERED_JOINTS)
    shares = np.zeros((len(mean_q_list), n_joints, 4), dtype=float)
    k95 = np.zeros((len(mean_q_list), n_joints), dtype=float)

    for s_idx, q in enumerate(mean_q_list):
        for j_idx, jname in enumerate(ORDERED_JOINTS):
            raw_j = LEG_JOINTS.index(jname)
            spec_l = np.abs(np.fft.rfft(q[:, raw_j] - q[:, raw_j].mean())) ** 2
            spec_r = np.abs(np.fft.rfft(q[:, raw_j + 6] - q[:, raw_j + 6].mean())) ** 2
            pwr = 0.5 * (spec_l[1:] + spec_r[1:])
            total = max(float(np.sum(pwr)), 1e-12)
            frac = pwr / total
            shares[s_idx, j_idx, 0] = frac[0] if len(frac) > 0 else 0.0
            shares[s_idx, j_idx, 1] = frac[1] if len(frac) > 1 else 0.0
            shares[s_idx, j_idx, 2] = frac[2] if len(frac) > 2 else 0.0
            shares[s_idx, j_idx, 3] = float(np.sum(frac[3:])) if len(frac) > 3 else 0.0
            cum = np.cumsum(frac)
            k95[s_idx, j_idx] = float(np.searchsorted(cum, 0.95) + 1)
    return shares.mean(axis=0), k95.mean(axis=0)


@mpl.rc_context(PUB_STYLE)
def plot_her_diagnostics(
    per_trial_rows: list[dict[str, Any]],
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    subjects: list[str],
    out_dir: Path,
) -> None:
    """Plot phase and Welch HER, HER drift, and harmonic energy at six speeds."""
    flat_rows = [
        r for r in per_trial_rows if int(r["grade"]) == 0 and int(r["speed_kph"]) in FLAT_SPEEDS
    ]

    def _adaptive_ylim(
        mat: FloatArray,
        *,
        hard_lo: float | None = None,
        hard_hi: float | None = None,
        min_span: float = 0.08,
    ) -> tuple[float, float]:
        finite = mat[np.isfinite(mat)]
        if finite.size == 0:
            return (0.0, 1.0)
        lo, hi = float(np.min(finite)), float(np.max(finite))
        span = max(hi - lo, min_span)
        pad = 0.14 * span
        y_lo = lo - pad
        y_hi = hi + pad
        if hard_lo is not None:
            y_lo = max(hard_lo, y_lo)
        if hard_hi is not None:
            y_hi = min(hard_hi, y_hi)
        return (y_lo, y_hi)

    # Share the y-axis across six joints within each phase or Welch HER figure.
    for metric_suffix, ylabel, fname in (
        ("her_phase", "HER (phase-domain)", "her_phase_by_speed"),
        ("her_welch", "HER (Welch time-domain)", "her_welch_by_speed"),
    ):
        mats = [
            build_subject_speed_matrix(flat_rows, subjects, f"{jname}_{metric_suffix}")
            for jname in ORDERED_JOINTS
        ]
        ylim = _adaptive_ylim(np.stack(mats, axis=0), hard_lo=0.0, hard_hi=1.02, min_span=0.08)
        fig, axes = plt.subplots(
            2, 3, figsize=(10.6, 5.9), sharex=True, sharey=True, constrained_layout=True
        )
        for idx, (ax, jname, mat) in enumerate(zip(axes.flat, ORDERED_JOINTS, mats)):
            plot_speed_trajectories_panel(
                ax,
                mat,
                TIER_COLORS[jname],
                title=joint_label(jname),
                ylim=ylim,
                show_walk_run_labels=(idx < 3),
            )
            if ylim[0] <= 0.90 <= ylim[1]:
                ax.axhline(0.90, color="0.55", ls=":", lw=1.0, zorder=0)
        fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
        fig.supylabel(ylabel, fontsize=10.8)
        save_figure(fig, out_dir / fname)

    # 2. HER drift = HER(phase) - HER(welch) 2x3 panels: shared y-axis auto-fitted to its 6 joints.
    diffs = [
        build_subject_speed_matrix(flat_rows, subjects, f"{jname}_her_phase")
        - build_subject_speed_matrix(flat_rows, subjects, f"{jname}_her_welch")
        for jname in ORDERED_JOINTS
    ]
    ylim_drift = _adaptive_ylim(np.stack(diffs, axis=0), min_span=0.08)
    fig, axes = plt.subplots(
        2, 3, figsize=(10.6, 5.9), sharex=True, sharey=True, constrained_layout=True
    )
    for idx, (ax, jname, diff) in enumerate(zip(axes.flat, ORDERED_JOINTS, diffs)):
        plot_speed_trajectories_panel(
            ax,
            diff,
            TIER_COLORS[jname],
            title=joint_label(jname),
            ylim=ylim_drift,
            show_walk_run_labels=(idx < 3),
        )
        if ylim_drift[0] <= 0.0 <= ylim_drift[1]:
            ax.axhline(0.0, color="0.45", ls="--", lw=1.0, zorder=0)
    fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
    fig.supylabel("HER(phase) − HER(Welch)", fontsize=10.8)
    save_figure(fig, out_dir / "her_drift_by_speed")

    # 3. 6-speed harmonic energy breakdown (H1, H2, H3, H4+) + K95 annotations.
    fig, axes = plt.subplots(
        2, 3, figsize=(12.4, 6.8), sharex=True, sharey=True, constrained_layout=True
    )
    band_colors = (BLUE, SKY, GREEN, ORANGE)
    band_labels = ("H1 (1st)", "H2 (2nd)", "H3 (3rd)", "H4+ (higher)")
    x = np.arange(len(ORDERED_JOINTS))
    x_labels = [joint_label(j).replace(" ", "\n") for j in ORDERED_JOINTS]

    for idx, (ax, sp) in enumerate(zip(axes.flat, FLAT_SPEEDS)):
        curves = [
            q
            for (_, speed, grade), q in sorted(mean_q_by_key.items())
            if speed == sp and grade == 0
        ]
        if not curves:
            continue
        shares, _ = _harmonic_breakdown(curves)
        bottom = np.zeros(len(ORDERED_JOINTS))
        for b_idx in range(4):
            ax.bar(
                x,
                shares[:, b_idx] * 100.0,
                bottom=bottom,
                color=band_colors[b_idx],
                width=0.62,
                label=band_labels[b_idx] if idx == 0 else None,
            )
            bottom += shares[:, b_idx] * 100.0
        ax.axhline(95.0, color="0.45", ls=":", lw=1.0, zorder=3)
        ax.set_xticks(x, x_labels)
        ax.set_ylim(0.0, 104.0)
        ax.set_title(f"{'Walk' if sp <= 5 else 'Run'} {sp} km/h")
        ax.grid(axis="y")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    fig.supylabel("Harmonic energy share (%)", fontsize=10.8)
    save_figure(fig, out_dir / "harmonic_energy_profile_6speed")


@mpl.rc_context(PUB_STYLE)
def plot_orbital_coherence_diagnostics(
    per_trial_rows: list[dict[str, Any]],
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    mean_dq_by_key: dict[tuple[str, int, int], FloatArray],
    subjects: list[str],
    out_dir: Path,
) -> None:
    """Plot OC across 6 speeds and 12-subject physical DC phase portraits for all 6 flat speeds."""
    flat_rows = [
        r for r in per_trial_rows if int(r["grade"]) == 0 and int(r["speed_kph"]) in FLAT_SPEEDS
    ]

    # 1. OC across 6 speeds (2x3).
    fig, axes = plt.subplots(
        2, 3, figsize=(10.2, 5.8), sharex=True, sharey=True, constrained_layout=True
    )
    for idx, (ax, jname) in enumerate(zip(axes.flat, ORDERED_JOINTS)):
        mat = build_subject_speed_matrix(flat_rows, subjects, f"{jname}_oc")
        plot_speed_trajectories_panel(
            ax,
            mat,
            TIER_COLORS[jname],
            title=joint_label(jname),
            ylim=(0.35, 1.03),
            show_walk_run_labels=(idx < 3),
        )
        ax.axhline(0.90, color="0.55", ls=":", lw=1.0, zorder=0)
    fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
    fig.supylabel("Orbital coherence (OC)", fontsize=10.8)
    save_figure(fig, out_dir / "oc_by_speed")

    # 2. All 6 speeds: 12-subject DC physical phase portraits (q, dq).
    for sp in FLAT_SPEEDS:
        keys = sorted(k for k in mean_q_by_key if k[1] == sp and k[2] == 0 and k in mean_dq_by_key)
        if not keys:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(10.0, 6.0), constrained_layout=True)
        for ax, jname in zip(axes.flat, ORDERED_JOINTS):
            q_deg = np.stack(
                [np.rad2deg(left_channel(mean_q_by_key[k], jname)) for k in keys], axis=0
            )
            dq_deg = np.stack(
                [np.rad2deg(left_channel(mean_dq_by_key[k], jname)) for k in keys], axis=0
            )
            cmc_std = float(compute_cmc(q_deg[:, :, None], remove_offset=False)[0])
            dc_sd = float(np.std(q_deg.mean(axis=1), ddof=int(len(keys) > 1)))

            for s_idx in range(len(keys)):
                ax.plot(
                    np.append(q_deg[s_idx], q_deg[s_idx, 0]),
                    np.append(dq_deg[s_idx], dq_deg[s_idx, 0]),
                    color=TIER_COLORS[jname],
                    alpha=0.35,
                    lw=1.0,
                )
            mean_q = q_deg.mean(axis=0)
            mean_dq = dq_deg.mean(axis=0)
            smooth = smooth_closed_2d(np.vstack((mean_q, mean_dq)))
            ax.plot(smooth[0], smooth[1], color="#111111", lw=2.0, solid_joinstyle="round")
            ax.scatter(
                mean_q[0],
                mean_dq[0],
                marker="o",
                s=60,
                color="#111111",
                edgecolors="white",
                lw=0.9,
                zorder=5,
            )
            ax.set_title(
                f"{joint_label(jname)}\nCMC(std)={cmc_std:.3f}, DC SD={dc_sd:.1f}°", fontsize=10.0
            )
            ax.margins(x=0.10, y=0.12)
            ax.grid(True)

        gait_name = "Walk" if sp <= 5 else "Run"
        fig.suptitle(
            f"Physical phase portraits with DC — {gait_name} {sp} km/h (● RHS)", fontsize=11.5
        )
        fig.supxlabel("Angle with DC (°)", fontsize=10.8)
        fig.supylabel("Angular velocity (°/s)", fontsize=10.8)
        save_figure(fig, out_dir / f"dc_phase_portraits_{speed_tag(sp)}")
