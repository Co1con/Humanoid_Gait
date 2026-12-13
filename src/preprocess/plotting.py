"""Headless figures for gait retargeting evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

from src.config import CONDITION_GROUPS
from src.preprocess.loader import FloatArray

__all__ = [
    "plot_retarget_heatmaps",
    "plot_retarget_metrics",
    "plot_retarget_phase_portraits",
    "plot_retarget_waveforms",
]

_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10.5,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.2,
    "axes.axisbelow": True,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "legend.frameon": False,
    "figure.labelsize": 10.5,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "lines.linewidth": 2.2,
    "svg.fonttype": "none",
}
_METHODS = {
    "m1": ("M1 (IK)", "#0072B2", "o"),
    "m2": ("M2 (QP)", "#D55E00", "s"),
    "m3": ("M3 (TrajOpt)", "#009E73", "D"),
}
_METRICS = (
    ("mpjpe_mm", "MPJPE (mm)"),
    ("foot_rot_err_deg", "Foot rot. err (°)"),
    ("skating_mps", "Stance skating (m/s)"),
    ("penetration_peak_mm", "Peak penetration (mm)"),
    ("contact_f1", "Contact F1"),
    ("limit_hit_pct", "Pos. limit hits (%)"),
    ("acceleration_rms", "Acc. RMS (rad/s²)"),
    ("jerk_rms", "Jerk RMS (rad/s³)"),
)
_TRIALS = ((4, 0, "Walk 4 km/h"), (7, 0, "Run 7 km/h"))
_JOINTS = (
    (6, "Right hip pitch"),
    (9, "Right knee pitch"),
    (10, "Right ankle pitch"),
)


def _save_figure(fig: mpl.figure.Figure, output_stem: Path) -> None:
    """Write both formats and release the figure even if saving fails."""
    try:
        output_stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_stem.with_suffix(".png"), dpi=300)
        fig.savefig(output_stem.with_suffix(".svg"))
    finally:
        plt.close(fig)


def _panel_grid(methods, columns, size, *, points=False, phase=False):
    """Reserve a layout row for the legend, including on older Matplotlib."""
    fig = plt.figure(figsize=size, constrained_layout=True)
    grid = fig.add_gridspec(3, columns, height_ratios=[0.14, 1, 1])
    header = fig.add_subplot(grid[0, :])
    header.set_axis_off()
    for method in methods:
        label, color, marker = _METHODS[method]
        header.plot(
            [], [], label=label, color=color, linestyle="none" if points else "-",
            marker=marker if points else None, ms=6.5,
        )
    if phase:
        header.plot([], [], "o", color="0.2", ms=5, label="0% RHS")
    header.legend(loc="center", ncol=len(methods) + int(phase), borderaxespad=0)
    axes = grid[1:, :].subgridspec(2, columns).subplots(
        sharex=not (points or phase)
    )
    return fig, axes


def plot_retarget_metrics(
    summary_rows: list[dict[str, Any]],
    methods: tuple[str, ...],
    output_stem: Path,
) -> None:
    """Compare condition means and one standard deviation across methods."""
    rows = {(r["condition_group"], r["method"]): r for r in summary_rows}
    groups = tuple(CONDITION_GROUPS)
    x = np.arange(len(groups))
    with mpl.rc_context(_STYLE):
        fig, axes = _panel_grid(methods, 4, (11.8, 5.4), points=True)
        for ax, (key, title) in zip(axes.flat, _METRICS):
            for i, method in enumerate(methods):
                _, color, marker = _METHODS[method]
                offset = (i - (len(methods) - 1) / 2) * 0.22
                data = [rows.get((group, method), {}) for group in groups]
                means = [r.get(f"{key}_mean", np.nan) for r in data]
                stds = [r.get(f"{key}_std", np.nan) for r in data]
                ax.errorbar(
                    x + offset, means, yerr=stds, color=color, fmt=marker,
                    ms=6.5, lw=1.8, capsize=3.5, elinewidth=1.6,
                )
            ax.set_title(title)
            ax.set_xticks(x, ["Walk\nFlat", "Walk\nIncline", "Run"])
            ax.set_xlim(-0.5, len(groups) - 0.5)
            ax.grid(axis="y")
        _save_figure(fig, output_stem)


def _joint_panels(axes):
    for row, (speed, grade, trial) in enumerate(_TRIALS):
        for col, (joint, name) in enumerate(_JOINTS):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(trial, labelpad=8)
            ax.grid(True)
            yield ax, speed, grade, joint


def plot_retarget_waveforms(
    curves_q: dict[tuple[str, str, int, int], FloatArray],
    methods: tuple[str, ...],
    rep_subject: str,
    output_stem: Path,
) -> None:
    """Plot sagittal angles and per-method ranges of motion in degrees."""
    with mpl.rc_context(_STYLE):
        fig, axes = _panel_grid(methods, 3, (9.6, 5.4))
        for ax, speed, grade, joint in _joint_panels(axes):
            ranges = []
            for method in methods:
                q = curves_q.get((method, rep_subject, speed, grade))
                if q is None:
                    continue
                angle = np.rad2deg(q[:, joint])
                _, color, _ = _METHODS[method]
                ax.plot(np.linspace(0, 100, len(angle)), angle, color=color, lw=2.2)
                if np.isfinite(angle).all():
                    ranges.append((color, np.ptp(angle)))
            if ranges:
                low, high = ax.get_ylim()
                ax.set_ylim(low, high + 0.22 * (high - low))
                ax.text(0.03, 0.96, "ROM", transform=ax.transAxes,
                        va="top", fontsize=9.5, color="0.3")
                for i, (color, span) in enumerate(ranges):
                    ax.text(0.22 + 0.25 * i, 0.96, f"{span:.1f}°",
                            transform=ax.transAxes, va="top", fontsize=9.5,
                            color=color)
            ax.set_xticks(np.arange(0, 101, 20))
            ax.set_xlim(0, 100)
        fig.supxlabel("Gait cycle (%)")
        fig.supylabel("Joint angle (°)")
        _save_figure(fig, output_stem)


def plot_retarget_phase_portraits(
    curves_q: dict[tuple[str, str, int, int], FloatArray],
    curves_dq: dict[tuple[str, str, int, int], FloatArray],
    methods: tuple[str, ...],
    rep_subject: str,
    output_stem: Path,
) -> None:
    """Draw periodic angle–velocity loops starting at right heel strike."""
    with mpl.rc_context(_STYLE):
        fig, axes = _panel_grid(methods, 3, (9.6, 5.6), phase=True)
        for ax, speed, grade, joint in _joint_panels(axes):
            for method in methods:
                key = (method, rep_subject, speed, grade)
                if key not in curves_q or key not in curves_dq:
                    continue
                q, dq = curves_q[key], curves_dq[key]
                points = np.rad2deg(np.column_stack((q[:, joint], dq[:, joint])))
                if not np.isfinite(points).all():
                    continue
                # The 100% sample represents the same event as 0% RHS.
                points[-1] = points[0]
                spline = CubicSpline(
                    np.linspace(0, 1, len(points)), points, bc_type="periodic"
                )
                loop = spline(np.linspace(0, 1, 300))
                _, color, _ = _METHODS[method]
                ax.plot(*loop.T, color=color, lw=2.0, solid_joinstyle="round")
                ax.plot(*points[0], "o", color=color, ms=5.5, zorder=4,
                        markeredgewidth=0.8, markeredgecolor="white")
        fig.supxlabel("Joint angle (°)")
        fig.supylabel("Angular velocity (°/s)")
        _save_figure(fig, output_stem)


def plot_retarget_heatmaps(
    records: list[dict[str, Any]],
    methods: tuple[str, ...],
    output_stem: Path,
) -> None:
    """Compare subjects on common condition axes and a shared scale per metric."""
    data = [r for r in records if r["method"] in methods]
    subjects = sorted({r["subject"] for r in data})
    conditions = sorted({(float(r["speed_kph"]), float(r["grade"])) for r in data})
    if not methods or not conditions:
        raise ValueError("Heatmaps require records for at least one selected method")
    labels = [
        f"W{speed:g}-{grade:g}%" if speed < 6 else f"R{speed:g}"
        for speed, grade in conditions
    ]
    subject_index = {name: i for i, name in enumerate(subjects)}
    condition_index = {pair: i for i, pair in enumerate(conditions)}
    n = len(methods)
    with mpl.rc_context(_STYLE):
        fig, axes = plt.subplots(
            2, n + 1, figsize=(1.6 + n * max(3.1, 0.32 * len(labels)),
                               max(5.4, 1.6 + 0.38 * len(subjects))),
            constrained_layout=True,
            gridspec_kw={"width_ratios": [1] * n + [0.05]},
        )
        for row, (key, title) in enumerate(_METRICS[2:4]):
            shape = (n, len(subjects), len(conditions))
            totals = np.zeros(shape)
            counts = np.zeros(shape, dtype=int)
            for record in data:
                value = float(record[key])
                if not np.isfinite(value):
                    continue
                pair = (float(record["speed_kph"]), float(record["grade"]))
                index = (methods.index(record["method"]),
                         subject_index[record["subject"]], condition_index[pair])
                totals[index] += value
                counts[index] += 1
            values = np.divide(totals, counts, out=np.full(shape, np.nan),
                               where=counts > 0)
            vmax = max(0.0, np.nanmax(values, initial=0.0)) or 1.0
            for col, method in enumerate(methods):
                ax = axes[row, col]
                ax.set_facecolor("#EEEEEE")
                image = ax.pcolormesh(
                    np.arange(len(labels) + 1) - 0.5,
                    np.arange(len(subjects) + 1) - 0.5,
                    values[col], shading="flat", cmap="viridis", vmin=0, vmax=vmax,
                )
                ax.invert_yaxis()
                if row == 0:
                    label, color, _ = _METHODS[method]
                    ax.set_title(label, color=color)
                ax.set_yticks(np.arange(len(subjects)), subjects)
                ax.set_xticks(np.arange(len(labels)), labels, rotation=45,
                              ha="right", rotation_mode="anchor")
                ax.tick_params(length=0, labelleft=col == 0, labelbottom=row == 1)
                if col == 0:
                    ax.set_ylabel(title)
                for spine in ax.spines.values():
                    spine.set_visible(False)
            bar = fig.colorbar(image, cax=axes[row, -1])
            bar.outline.set_visible(False)
            bar.solids.set_rasterized(False)
        _save_figure(fig, output_stem)
