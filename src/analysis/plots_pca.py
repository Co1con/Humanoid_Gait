"""Per-subject, cross-subject (LOSO/LOO), and cross-speed PCA diagnostic plots (flat 6-speed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from src.analysis.pca_analysis import EllipseFit, sample_ellipse_curve
from src.analysis.plotting_core import (
    BLUE,
    FLAT_SPEEDS,
    GREEN,
    ORANGE,
    PUB_STYLE,
    PURPLE,
    RED,
    SKY,
    YELLOW,
    add_panel_label,
    plot_speed_trajectories_panel,
    plot_walk_run_segmented,
    save_figure,
)
from src.preprocess.loader import FloatArray

SPEED_COLORS = {3: SKY, 4: BLUE, 5: GREEN, 6: YELLOW, 7: ORANGE, 8: PURPLE}

SUBSET_SPECS = (
    ("Hip-Knee Sag 4-DoF", SKY, "^"),
    ("All Sag 6-DoF", BLUE, "o"),
    ("HipRoll + All Sag 8-DoF", GREEN, "s"),
    ("All Lower 12-DoF", ORANGE, "D"),
)


def _subset_matrix(
    rows: list[dict[str, Any]],
    subset_name: str,
    subjects: list[str],
    key: str,
    scale: float = 1.0,
) -> FloatArray:
    s_idx = {s: i for i, s in enumerate(subjects)}
    v_idx = {v: j for j, v in enumerate(FLAT_SPEEDS)}
    mat = np.full((len(subjects), len(FLAT_SPEEDS)), np.nan, dtype=float)
    for row in rows:
        if row["subset_name"] != subset_name:
            continue
        subj = str(row["subject"])
        sp = int(row["speed_kph"])
        val = row.get(key)
        if subj in s_idx and sp in v_idx and val is not None:
            mat[s_idx[subj], v_idx[sp]] = float(val) * scale
    return mat


@mpl.rc_context(PUB_STYLE)
def plot_pca_diagnostics(
    pca_results: dict[str, Any],
    subjects: list[str],
    out_dir: Path,
    *,
    hip_knee_geom: dict[str, Any] | None = None,
) -> None:
    """Generate the full PCA diagnostic figure suite under 07_pca/."""
    rows: list[dict[str, Any]] = pca_results["per_subject_rows"]
    pooled: dict[str, dict[int, FloatArray]] = pca_results["pooled_vaf_by_speed"]
    transfer_r2: dict[str, FloatArray] = pca_results["cross_speed_transfer_r2"]
    transfer_r3: dict[str, FloatArray] = pca_results["cross_speed_transfer_r3"]

    # 1. Pooled PCA cumulative VAF across all 6 speeds (2x3 panels).
    fig, axes = plt.subplots(
        2, 3, figsize=(10.6, 5.8), sharex=True, sharey=True, constrained_layout=True
    )
    for idx, (ax, sp) in enumerate(zip(axes.flat, FLAT_SPEEDS)):
        for level, style in ((90.0, ":"), (95.0, "--")):
            ax.axhline(level, color="0.55", ls=style, lw=1.2, zorder=0)
        for name, color, marker in SUBSET_SPECS:
            vaf = np.asarray(pooled[name][sp], dtype=float) * 100.0
            if np.isfinite(vaf).any():
                ax.plot(
                    np.arange(1, len(vaf) + 1),
                    vaf,
                    marker=marker,
                    ms=4.8,
                    lw=2.2,
                    color=color,
                    label=name if idx == 0 else None,
                )
        ax.set_title(f"{'Walk' if sp <= 5 else 'Run'} {sp} km/h")
        ax.set_ylim(25.0, 103.0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    fig.supxlabel("Number of principal components", fontsize=10.8)
    fig.supylabel("VAF (%)", fontsize=10.8)
    save_figure(fig, out_dir / "pca_vaf_6speed")

    # 2. Per-subject PCA VAF (r=2 top row, r=3 bottom row) across 6 speeds.
    n_sub = len(SUBSET_SPECS)
    fig, axes = plt.subplots(
        2, n_sub, figsize=(13.2, 6.0), sharex=True, sharey=True, constrained_layout=True
    )
    for r_idx, (rank_key, rank_label) in enumerate((("vaf_r2", "r = 2"), ("vaf_r3", "r = 3"))):
        for c_idx, (name, color, _) in enumerate(SUBSET_SPECS):
            ax = axes[r_idx, c_idx]
            mat = _subset_matrix(rows, name, subjects, rank_key, scale=100.0)
            plot_speed_trajectories_panel(
                ax,
                mat,
                color,
                title=f"{name} ({rank_label})",
                ylim=(55.0, 102.0),
                show_walk_run_labels=(r_idx == 0),
            )
            ax.axhline(90.0, color="0.55", ls=":", lw=1.1, zorder=0)
            ax.axhline(95.0, color="0.55", ls="--", lw=1.1, zorder=0)
    fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
    fig.supylabel("VAF (%)", fontsize=10.8)
    save_figure(fig, out_dir / "pca_per_subject_vaf_by_speed")

    # 3. Per-subject intrinsic dimensionality R90 and R95 across 6 speeds.
    fig, axes = plt.subplots(
        1, n_sub, figsize=(13.2, 3.7), sharex=True, sharey=True, constrained_layout=True
    )
    x = np.arange(len(FLAT_SPEEDS), dtype=float)
    xw, xr = x[:3], x[3:]
    for idx, (ax, (name, color, _)) in enumerate(zip(axes.flat, SUBSET_SPECS)):
        m90 = _subset_matrix(rows, name, subjects, "r90")
        m95 = _subset_matrix(rows, name, subjects, "r95")
        plot_speed_trajectories_panel(
            ax,
            m95,
            color,
            title=name,
            ylim=(1.5, 6.8),
            show_walk_run_labels=True,
        )
        mean90 = np.nanmean(m90, axis=0)
        plot_walk_run_segmented(
            ax,
            xw,
            mean90[:3],
            xr,
            mean90[3:],
            color=color,
            lw=2.1,
            ls="--",
            marker="s",
            ms=4.8,
            label="R90 (mean)" if idx == 0 else None,
            zorder=5,
        )
        if idx == 0:
            ax.plot(
                [],
                [],
                color="#111111",
                lw=2.3,
                marker="o",
                ms=5.0,
                label="R95 (mean ± SD + subjects)",
            )
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
    fig.supylabel("Minimum PCs (R90 / R95)", fontsize=10.8)
    save_figure(fig, out_dir / "pca_r90_r95_by_speed")

    # 4. Leave-One-Out 2D subspace alignment (mean cos^2 theta & max principal angle).
    fig, axes = plt.subplots(2, n_sub, figsize=(13.2, 6.0), sharex=True, constrained_layout=True)
    for c_idx, (name, color, _) in enumerate(SUBSET_SPECS):
        m_cos2 = _subset_matrix(rows, name, subjects, "loo_subspace_cos2")
        m_ang = _subset_matrix(rows, name, subjects, "loo_max_angle_deg")
        plot_speed_trajectories_panel(
            axes[0, c_idx],
            m_cos2,
            color,
            title=name,
            ylim=(0.55, 1.03),
            show_walk_run_labels=True,
        )
        axes[0, c_idx].axhline(0.90, color="0.55", ls=":", lw=1.1, zorder=0)
        plot_speed_trajectories_panel(
            axes[1, c_idx],
            m_ang,
            color,
            ylim=(0.0, 65.0),
            show_walk_run_labels=False,
        )
        axes[1, c_idx].axhline(20.0, color="0.55", ls=":", lw=1.1, zorder=0)
    axes[0, 0].set_ylabel("LOO 2D subspace\nmean cos²θ", fontsize=10.5)
    axes[1, 0].set_ylabel("LOO 2D max\nprincipal angle (°)", fontsize=10.5)
    fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
    save_figure(fig, out_dir / "pca_loo_subspace_alignment")

    # 5. LOSO shared-basis vs personal-basis VAF across 6 speeds.
    fig, axes = plt.subplots(
        1, n_sub, figsize=(13.2, 3.8), sharex=True, sharey=True, constrained_layout=True
    )
    for idx, (ax, (name, color, _)) in enumerate(zip(axes.flat, SUBSET_SPECS)):
        m_sh2 = _subset_matrix(rows, name, subjects, "shared_loo_vaf_r2", scale=100.0)
        m_sh3 = _subset_matrix(rows, name, subjects, "shared_loo_vaf_r3", scale=100.0)
        m_per2 = _subset_matrix(rows, name, subjects, "personal_vaf_r2", scale=100.0)
        plot_speed_trajectories_panel(
            ax,
            m_sh2,
            color,
            title=name,
            ylim=(55.0, 102.0),
            show_walk_run_labels=True,
        )
        mean_p2 = np.nanmean(m_per2, axis=0)
        mean_s3 = np.nanmean(m_sh3, axis=0)
        plot_walk_run_segmented(
            ax,
            xw,
            mean_p2[:3],
            xr,
            mean_p2[3:],
            color=color,
            lw=2.0,
            ls="--",
            marker="s",
            ms=4.5,
            label="Personal basis (r=2)" if idx == 0 else None,
            zorder=5,
        )
        plot_walk_run_segmented(
            ax,
            xw,
            mean_s3[:3],
            xr,
            mean_s3[3:],
            color="#555555",
            lw=2.0,
            ls=":",
            marker="^",
            ms=4.5,
            label="LOSO shared basis (r=3)" if idx == 0 else None,
            zorder=5,
        )
        if idx == 0:
            ax.plot(
                [],
                [],
                color="#111111",
                lw=2.3,
                marker="o",
                ms=5.0,
                label="LOSO shared basis (r=2, + subjects)",
            )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    fig.supxlabel("Treadmill speed (km/h)", fontsize=10.8)
    fig.supylabel("VAF (%)", fontsize=10.8)
    save_figure(fig, out_dir / "pca_loso_shared_vs_personal")

    # 6. 6x6 Cross-speed transfer heatmaps (Train speed -> Test speed) for r=2 and r=3.
    speed_ticks = [f"{'W' if s <= 5 else 'R'}{s}" for s in FLAT_SPEEDS]
    for rank_label, mat_dict, fname in (
        ("r = 2", transfer_r2, "pca_cross_speed_transfer_r2"),
        ("r = 3", transfer_r3, "pca_cross_speed_transfer_r3"),
    ):
        fig, axes = plt.subplots(
            1,
            n_sub + 1,
            figsize=(14.2, 3.6),
            constrained_layout=True,
            gridspec_kw={"width_ratios": [*([1.0] * n_sub), 0.055]},
        )
        im = None
        for ax, (name, _, _) in zip(axes[:n_sub], SUBSET_SPECS):
            mat = np.asarray(mat_dict[name], dtype=float) * 100.0
            im = ax.imshow(mat, cmap="YlGnBu", vmin=55.0, vmax=100.0, origin="lower")
            ax.set_xticks(range(6), speed_ticks)
            ax.set_yticks(range(6), speed_ticks)
            ax.axvline(2.5, color=RED, ls="--", lw=1.4)
            ax.axhline(2.5, color=RED, ls="--", lw=1.4)
            ax.set_title(f"{name}\n({rank_label})", fontsize=10.2)
            for i in range(6):
                for j in range(6):
                    val = mat[i, j]
                    if np.isfinite(val):
                        ax.text(
                            j,
                            i,
                            f"{val:.0f}",
                            ha="center",
                            va="center",
                            fontsize=8.2,
                            color="white" if val > 78.0 else "#111111",
                        )
        axes[0].set_ylabel("Train speed", fontsize=10.5)
        fig.supxlabel("Test speed (VAF %)", fontsize=10.8)
        if im is not None:
            fig.colorbar(im, cax=axes[n_sub], label="Transfer VAF (%)")
        save_figure(fig, out_dir / fname)

    if hip_knee_geom is not None:
        plot_hip_knee_pca_geometry(hip_knee_geom, out_dir / "hip_knee_pca_geometry")


def _pivot_geom_matrix(
    rows: list[dict[str, Any]],
    subjects: list[str],
    col: str,
    speeds: tuple[int, ...] = FLAT_SPEEDS,
) -> FloatArray:
    s_idx = {s: i for i, s in enumerate(subjects)}
    v_idx = {v: j for j, v in enumerate(speeds)}
    mat = np.full((len(subjects), len(speeds)), np.nan, dtype=float)
    for r in rows:
        subj, sp = str(r["subject"]), int(r["speed_kph"])
        if subj in s_idx and sp in v_idx:
            mat[s_idx[subj], v_idx[sp]] = float(r[col])
    return mat


@mpl.rc_context(PUB_STYLE)
def plot_hip_knee_pca_geometry(geom: dict[str, Any], output_stem: Path) -> None:
    """Plot 4-panel (a-d) 2D Hip-Knee PCA ellipse geometry figure inside 07_pca/."""
    speeds: tuple[int, ...] = geom["speeds"]
    subjects: list[str] = geom["subjects"]
    per_subj: list[dict[str, Any]] = geom["per_subject_rows"]
    summary: list[dict[str, Any]] = geom["summary_rows"]
    mean_loops: dict[int, FloatArray] = geom["mean_loops_by_speed"]
    cent_loops: dict[int, FloatArray] = geom["centered_loops_by_speed"]
    pooled_fits: dict[int, EllipseFit] = geom["pooled_fits_by_speed"]
    global_fit: EllipseFit = geom["global_centered_fit"]
    walk_trends: dict[str, tuple[float, float, float]] = geom["walk_trends"]

    fig = plt.figure(figsize=(14.2, 10.6), constrained_layout=True)
    outer = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.18], width_ratios=[1.0, 1.0])

    # Panel (a): Original coordinates 6-speed trajectories + fitted ellipses.
    ax_a = fig.add_subplot(outer[0, 0])
    add_panel_label(ax_a, "a")
    ax_a.set_title("Original Hip–Knee phase portraits & PCA ellipses", pad=8)
    centers: dict[int, tuple[float, float]] = {}
    for sp in speeds:
        if sp not in mean_loops:
            continue
        color = SPEED_COLORS[sp]
        ls = "-" if sp <= 5 else "--"
        loop = np.vstack((mean_loops[sp], mean_loops[sp][:1]))
        ax_a.plot(
            loop[:, 0],
            loop[:, 1],
            color=color,
            lw=2.2,
            ls=ls,
            label=f"{'W' if sp <= 5 else 'R'}{sp}",
        )
        ell = sample_ellipse_curve(pooled_fits[sp], centered=False)
        ax_a.plot(ell[:, 0], ell[:, 1], color=color, lw=1.1, ls=":", alpha=0.85)
        cx, cy = pooled_fits[sp].mean_hip_deg, pooled_fits[sp].mean_knee_deg
        centers[sp] = (cx, cy)
        ax_a.scatter(cx, cy, color=color, s=48, edgecolors="white", lw=0.8, zorder=5)

    if 5 in centers and 6 in centers:
        ax_a.annotate(
            "",
            xy=centers[6],
            xytext=centers[5],
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#111111",
                "lw": 1.8,
                "shrinkA": 4,
                "shrinkB": 4,
            },
            zorder=6,
        )
        dk = centers[6][1] - centers[5][1]
        ax_a.text(
            0.5 * (centers[5][0] + centers[6][0]) + 2.5,
            0.5 * (centers[5][1] + centers[6][1]),
            f"W5→R6\nΔKnee={dk:+.1f}°",
            fontsize=9.0,
            color="#111111",
            va="center",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5},
        )
    ax_a.set_xlabel("Left hip pitch (°)")
    ax_a.set_ylabel("Left knee pitch (°)")
    ax_a.grid(True)
    ax_a.legend(ncol=3, loc="upper left", title="Speed (km/h)   · · · PCA ellipse")

    # Panel (b): Centered coordinates 6-speed overlay + global shared ellipse.
    ax_b = fig.add_subplot(outer[0, 1])
    add_panel_label(ax_b, "b")
    ax_b.set_title("Centered Hip–Knee overlay & global shared PCA ellipse", pad=8)
    for sp in speeds:
        if sp not in cent_loops:
            continue
        color = SPEED_COLORS[sp]
        ls = "-" if sp <= 5 else "--"
        loop = np.vstack((cent_loops[sp], cent_loops[sp][:1]))
        ax_b.plot(
            loop[:, 0],
            loop[:, 1],
            color=color,
            lw=2.1,
            ls=ls,
            alpha=0.88,
            label=f"{'W' if sp <= 5 else 'R'}{sp}",
        )
    ell_g = sample_ellipse_curve(global_fit, centered=True)
    ax_b.plot(
        ell_g[:, 0],
        ell_g[:, 1],
        color="#111111",
        lw=2.5,
        ls="--",
        label="Global shared ellipse",
        zorder=6,
    )
    ax_b.axhline(0.0, color="0.75", lw=0.8, zorder=0)
    ax_b.axvline(0.0, color="0.75", lw=0.8, zorder=0)
    ax_b.text(
        0.03,
        0.96,
        f"Global centered ellipse:\n"
        f"A = {global_fit.semi_major_a_deg:.1f}°, B = {global_fit.semi_minor_b_deg:.1f}°\n"
        f"A/B = {global_fit.aspect_ratio_ab:.2f}, θ = {global_fit.theta_deg:.1f}°",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "0.82", "pad": 3.0},
    )
    ax_b.set_xlabel("Centered left hip pitch q − q_c (°)")
    ax_b.set_ylabel("Centered left knee pitch q − q_c (°)")
    ax_b.grid(True)
    ax_b.legend(ncol=2, loc="lower right")

    # Panel (c): Geometric invariants (A, B, theta) across 6 speeds.
    sub_c = outer[1, 0].subgridspec(3, 1, hspace=0.14)
    x = np.arange(len(speeds), dtype=float)
    xw, xr = x[:3], x[3:]
    for row_i, (col, pooled_col, ylabel, color) in enumerate(
        (
            ("semi_major_a_deg", "pooled_a_deg", "A (°)", BLUE),
            ("semi_minor_b_deg", "pooled_b_deg", "B (°)", GREEN),
            ("theta_deg", "pooled_theta_deg", "θ (°)", ORANGE),
        )
    ):
        ax = fig.add_subplot(sub_c[row_i, 0])
        if row_i == 0:
            add_panel_label(ax, "c")
            ax.set_title("Geometric invariants across speeds (spaghetti + Mean±SD + Pooled)", pad=6)
        mat = _pivot_geom_matrix(per_subj, subjects, col, speeds)
        for s_row in mat:
            if np.isfinite(s_row).any():
                plot_walk_run_segmented(
                    ax, xw, s_row[:3], xr, s_row[3:], color=color, lw=0.85, alpha=0.25, zorder=2
                )
        mean = np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0, ddof=1)
        for sx, sm, ss in ((xw, mean[:3], sd[:3]), (xr, mean[3:], sd[3:])):
            ax.fill_between(sx, sm - ss, sm + ss, color=color, alpha=0.16, lw=0, zorder=1)
        plot_walk_run_segmented(
            ax,
            xw,
            mean[:3],
            xr,
            mean[3:],
            color="#111111",
            lw=2.2,
            marker="o",
            ms=4.8,
            label="Per-subject mean ± SD" if row_i == 0 else None,
            zorder=4,
        )
        pooled_vals = np.array([r[pooled_col] for r in summary], dtype=float)
        ax.scatter(
            x,
            pooled_vals,
            color=RED,
            marker="D",
            s=42,
            zorder=5,
            label="Cross-subject pooled" if row_i == 0 else None,
        )
        cross_cv = 100.0 * float(np.std(mean, ddof=1)) / max(abs(float(np.mean(mean))), 1e-12)
        ax.text(
            0.985,
            0.90,
            f"6-speed mean range: {np.min(mean):.1f}–{np.max(mean):.1f}° (CV={cross_cv:.1f}%)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.6,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5},
        )
        ax.axvline(2.5, color="0.65", ls="--", lw=1.0, zorder=0)
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.4, 5.4)
        ax.set_xticks(x, [str(s) for s in speeds] if row_i == 2 else [""] * len(speeds))
        ax.grid(axis="y")
        if row_i == 0:
            ax.legend(loc="lower left", ncol=2, fontsize=8.6)
        if row_i == 2:
            ax.set_xlabel("Treadmill speed (km/h)")

    # Panel (d): Phase-transition sensitive quantities (MeanHip, MeanKnee, Freq).
    sub_d = outer[1, 1].subgridspec(3, 1, hspace=0.14)
    for row_i, (col, trend_key, ylabel, color) in enumerate(
        (
            ("mean_hip_deg", "mean_hip", "MeanHip (°)", BLUE),
            ("mean_knee_deg", "mean_knee", "MeanKnee (°)", GREEN),
            ("stride_freq_hz", "freq", "Freq (Hz)", ORANGE),
        )
    ):
        ax = fig.add_subplot(sub_d[row_i, 0])
        if row_i == 0:
            add_panel_label(ax, "d")
            ax.set_title(
                "Phase-transition sensitive quantities (Walk→Run zone & Walk linear fit)", pad=6
            )
        mat = _pivot_geom_matrix(per_subj, subjects, col, speeds)
        for s_row in mat:
            if np.isfinite(s_row).any():
                plot_walk_run_segmented(
                    ax, xw, s_row[:3], xr, s_row[3:], color=color, lw=0.85, alpha=0.25, zorder=2
                )
        mean = np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0, ddof=1)
        for sx, sm, ss in ((xw, mean[:3], sd[:3]), (xr, mean[3:], sd[3:])):
            ax.fill_between(sx, sm - ss, sm + ss, color=color, alpha=0.16, lw=0, zorder=1)
        plot_walk_run_segmented(
            ax, xw, mean[:3], xr, mean[3:], color="#111111", lw=2.2, marker="o", ms=4.8, zorder=4
        )
        ax.axvspan(2.0, 3.0, color=YELLOW, alpha=0.14, zorder=0)
        if row_i == 0:
            ax.text(
                2.5,
                0.94,
                "W→R",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8.4,
                color="#9A5B00",
            )

        slope, intercept, r2 = walk_trends[trend_key]
        ax.plot(
            np.linspace(0.0, 2.0, 30),
            slope * np.linspace(3.0, 5.0, 30) + intercept,
            color=RED,
            ls="--",
            lw=1.6,
            zorder=5,
        )
        jump = mean[3] - mean[2]
        unit = "Hz" if trend_key == "freq" else "°"
        ax.text(
            0.02,
            0.90,
            f"Walk slope={slope:+.2f} {unit}/(km/h) (R²={r2:.3f}) | W5→R6: {jump:+.2f} {unit}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            bbox={"facecolor": "white", "alpha": 0.86, "edgecolor": "none", "pad": 1.5},
        )
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.4, 5.4)
        ax.set_xticks(x, [str(s) for s in speeds] if row_i == 2 else [""] * len(speeds))
        ax.grid(axis="y")
        if row_i == 2:
            ax.set_xlabel("Treadmill speed (km/h)")

    save_figure(fig, output_stem)
