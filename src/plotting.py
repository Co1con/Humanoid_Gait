"""Shared publication styles, labels, and figure export."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.config import ensure_dir

BLUE, SKY, GREEN, YELLOW, ORANGE, PURPLE = (
    "#0072B2",
    "#56B4E9",
    "#009E73",
    "#E69F00",
    "#D55E00",
    "#CC79A7",
)
RED = "#B62535"
INK = "#162d40"
TEAL = GREEN
SPEED_COLORS = {3: SKY, 4: BLUE, 5: GREEN, 6: YELLOW, 7: ORANGE, 8: PURPLE}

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


def save_figure(
    fig: Figure,
    output_stem: Path,
    *,
    dpi: int = 300,
    pad_inches: float = 0.08,
) -> None:
    """Save a PNG and a vector SVG, then close the figure even on failure."""
    try:
        ensure_dir(output_stem.parent)
        fig.savefig(
            output_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=pad_inches
        )
        fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=pad_inches)
    finally:
        plt.close(fig)


def add_panel_label(ax: Axes, letter: str) -> None:
    """Add bold top-left (a)/(b) panel label."""
    ax.set_title(f"({letter})", loc="left", fontweight="bold", pad=8)


def joint_label(name: str) -> str:
    """Format canonical joint name with 'knee' unified as 'Knee pitch'."""
    clean = str(name).lower().removeprefix("left_").removeprefix("right_").removesuffix("_joint")
    if clean == "knee":
        return "Knee pitch"
    return clean.replace("_", " ").capitalize()


def pair_label(pair_name: str) -> str:
    """Format 'a-b' joint pair name with unified 'Knee pitch'."""
    return " – ".join(joint_label(part) for part in pair_name.split("-"))
