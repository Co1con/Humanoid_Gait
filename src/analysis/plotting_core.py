"""Shared publication-grade plotting theme, layout helpers, and Walk/Run segmented curves."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.interpolate import CubicSpline

from src.config import LEG_JOINTS
from src.preprocess.loader import FloatArray

ORDERED_JOINTS = ("hip_roll", "hip_pitch", "hip_yaw", "knee", "ankle_roll", "ankle_pitch")
FLAT_SPEEDS = (3, 4, 5, 6, 7, 8)
BLUE, SKY, GREEN, YELLOW, ORANGE, PURPLE = (
    "#0072B2",
    "#56B4E9",
    "#009E73",
    "#E69F00",
    "#D55E00",
    "#CC79A7",
)
RED = "#B62535"
UNIFIED_COLOR = BLUE
# Keep all 6 joints in one neutral color to avoid imposing a-priori tier grouping.
TIER_COLORS = dict.fromkeys(ORDERED_JOINTS, UNIFIED_COLOR)
PUB_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.2,
    "axes.axisbelow": True,
    "lines.linewidth": 2.2,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "svg.fonttype": "path",
    "figure.facecolor": "white",
}


def save_figure(fig: Figure, output_stem: Path) -> None:
    """Save figure to 300-DPI PNG and vector SVG, then close it."""
    try:
        output_stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
        fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.08)
    finally:
        plt.close(fig)


def joint_label(name: str) -> str:
    """Format canonical joint name with 'knee' unified as 'Knee pitch'."""
    clean = str(name).lower().removeprefix("left_").removeprefix("right_").removesuffix("_joint")
    if clean == "knee":
        return "Knee pitch"
    return clean.replace("_", " ").capitalize()


def pair_label(pair_name: str) -> str:
    """Format 'a-b' joint pair name with unified 'Knee pitch'."""
    return " – ".join(joint_label(part) for part in pair_name.split("-"))


def left_channel(values: FloatArray, joint: str) -> FloatArray:
    """Extract left-leg channel for a joint from (..., 6) or (..., 12) arrays."""
    idx = LEG_JOINTS.index(joint)
    return values[..., idx]


def smooth_closed_2d(xy: FloatArray, n_out: int = 360) -> FloatArray:
    """Periodic cubic-spline upsampling of a (2, M) closed loop."""
    closed = np.concatenate((xy, xy[:, :1]), axis=1)
    t_coarse = np.linspace(0.0, 1.0, closed.shape[1])
    t_fine = np.linspace(0.0, 1.0, n_out)
    return CubicSpline(t_coarse, closed, axis=1, bc_type="periodic")(t_fine)


def plot_walk_run_segmented(
    ax: Axes,
    x_walk: FloatArray,
    y_walk: FloatArray,
    x_run: FloatArray,
    y_run: FloatArray,
    *,
    color: str,
    lw: float = 2.2,
    alpha: float = 1.0,
    ls: str = "-",
    marker: str | None = None,
    ms: float = 5.5,
    label: str | None = None,
    zorder: int = 3,
) -> None:
    """Plot Walk (3-5 km/h) and Run (6-8 km/h) as disconnected segments (no line across 5->6)."""
    ax.plot(
        x_walk, y_walk, color=color, lw=lw, alpha=alpha, ls=ls,
        marker=marker, ms=ms, label=label, zorder=zorder,
    )
    ax.plot(
        x_run, y_run, color=color, lw=lw, alpha=alpha, ls=ls,
        marker=marker, ms=ms, zorder=zorder,
    )


def plot_speed_trajectories_panel(
    ax: Axes,
    subject_matrix: FloatArray,
    color: str,
    *,
    title: str = "",
    ylim: tuple[float, float] | None = None,
    ref_line: FloatArray | None = None,
    ref_label: str | None = None,
    show_walk_run_labels: bool = False,
) -> None:
    """Draw 12-subject thin lines + bold mean ± SD band across 6 flat speeds (Walk/Run disconnected).

    Args:
        ax: Target Matplotlib axes.
        subject_matrix: Array shaped (n_subjects, 6) corresponding to speeds (3, 4, 5, 6, 7, 8).
        color: Primary color for subject lines and mean curve.
    """
    x = np.arange(6, dtype=float)
    xw, xr = x[:3], x[3:]
    for row in subject_matrix:
        if np.isfinite(row).any():
            plot_walk_run_segmented(ax, xw, row[:3], xr, row[3:], color=color, lw=0.9, alpha=0.28, zorder=2)

    mean = np.nanmean(subject_matrix, axis=0)
    sd = np.nanstd(subject_matrix, axis=0, ddof=1)
    for seg_x, seg_m, seg_s in ((xw, mean[:3], sd[:3]), (xr, mean[3:], sd[3:])):
        ax.fill_between(seg_x, seg_m - seg_s, seg_m + seg_s, color=color, alpha=0.16, lw=0, zorder=1)
    plot_walk_run_segmented(
        ax, xw, mean[:3], xr, mean[3:], color="#111111", lw=2.3, marker="o", ms=5.0, zorder=4
    )

    if ref_line is not None:
        plot_walk_run_segmented(
            ax, xw, ref_line[:3], xr, ref_line[3:], color="0.45", lw=1.4, ls="--",
            label=ref_label, zorder=3,
        )

    ax.axvline(2.5, color="0.65", ls="--", lw=1.1, zorder=0)
    if show_walk_run_labels:
        ax.text(1.0, 0.96, "Walk", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.0, color="0.35")
        ax.text(4.0, 0.96, "Run", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.0, color="0.35")

    ax.set_xticks(x, [str(s) for s in FLAT_SPEEDS])
    ax.set_xlim(-0.4, 5.4)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if title:
        ax.set_title(title)
    ax.grid(axis="y")


def add_panel_label(ax: Axes, letter: str) -> None:
    """Add bold top-left (a)/(b) panel label."""
    ax.set_title(f"({letter})", loc="left", fontweight="bold", pad=8)


def speed_tag(speed_kph: int) -> str:
    """Return compact filename tag like V03..V08."""
    return f"V{speed_kph:02d}"


def build_subject_speed_matrix(
    rows: list[dict[str, Any]],
    subjects: list[str],
    value_key: str,
    *,
    speeds: tuple[int, ...] = FLAT_SPEEDS,
) -> FloatArray:
    """Pivot flat-ground per-trial rows into a (n_subjects, len(speeds)) float matrix."""
    s_idx = {s: i for i, s in enumerate(subjects)}
    v_idx = {v: j for j, v in enumerate(speeds)}
    mat = np.full((len(subjects), len(speeds)), np.nan, dtype=float)
    for row in rows:
        if int(row.get("grade", 0)) != 0:
            continue
        sp = int(row["speed_kph"])
        subj = str(row["subject"])
        if subj in s_idx and sp in v_idx and value_key in row:
            mat[s_idx[subj], v_idx[sp]] = float(row[value_key])
    return mat
