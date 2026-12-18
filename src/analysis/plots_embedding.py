"""16D phase-space embedding health and Raw-vs-G1 Hip-Knee transfer plots (flat 6-speed)."""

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
    PUB_STYLE,
    RED,
    add_panel_label,
    left_channel,
    plot_walk_run_segmented,
    save_figure,
    smooth_closed_2d,
    speed_tag,
)
from src.preprocess.loader import FloatArray


@mpl.rc_context(PUB_STYLE)
def plot_embedding_and_transfer_diagnostics(
    embedding_rows: list[dict[str, Any]],
    raw_hip_knee_by_speed: dict[int, dict[str, FloatArray]],
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    out_dir: Path,
) -> None:
    """Plot embedding health and raw versus retargeted hip-knee loops at six speeds."""
    # 1. 6-speed 16D embedding health (Walk/Run disconnected).
    by_sp = {int(r["speed_kph"]): r for r in embedding_rows if int(r["grade"]) == 0}
    x = np.arange(len(FLAT_SPEEDS), dtype=float)
    xw, xr = x[:3], x[3:]

    d_16d = np.array([by_sp[s]["d_nonlocal_16d"] if s in by_sp else np.nan for s in FLAT_SPEEDS])
    r_16d = np.array([by_sp[s]["r_transverse_16d"] if s in by_sp else np.nan for s in FLAT_SPEEDS])
    d_ank = np.array(
        [by_sp[s]["d_nonlocal_ankle2d"] if s in by_sp else np.nan for s in FLAT_SPEEDS]
    )
    ratio = np.array([by_sp[s]["sep_ratio_16d"] if s in by_sp else np.nan for s in FLAT_SPEEDS])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    add_panel_label(ax_a, "a")
    ax_a.set_title("16D non-local separation vs transverse radius", pad=8)
    plot_walk_run_segmented(
        ax_a,
        xw,
        d_16d[:3],
        xr,
        d_16d[3:],
        color=BLUE,
        lw=2.3,
        marker="o",
        ms=6.0,
        label="d_nonlocal (16D)",
    )
    plot_walk_run_segmented(
        ax_a,
        xw,
        r_16d[:3],
        xr,
        r_16d[3:],
        color=GREEN,
        lw=2.3,
        ls="--",
        marker="s",
        ms=5.8,
        label="r_transverse (15D normal)",
    )
    plot_walk_run_segmented(
        ax_a,
        xw,
        d_ank[:3],
        xr,
        d_ank[3:],
        color=ORANGE,
        lw=2.1,
        ls=":",
        marker="^",
        ms=6.0,
        label="d_nonlocal (Ankle 2D)",
    )
    ax_a.axvline(2.5, color="0.65", ls="--", lw=1.1, zorder=0)
    ax_a.set_xticks(x, [str(s) for s in FLAT_SPEEDS])
    ax_a.set_xlim(-0.4, 5.4)
    ax_a.set_ylim(
        0.0, max(4.8, float(np.nanmax(d_16d)) * 1.18) if np.isfinite(d_16d).any() else 5.0
    )
    ax_a.set_xlabel("Treadmill speed (km/h)")
    ax_a.set_ylabel("Standardized Euclidean distance")
    ax_a.grid(axis="y")
    ax_a.legend(loc="center right")

    add_panel_label(ax_b, "b")
    ax_b.set_title("Tube separation margin (d_nonlocal / r_transverse)", pad=8)
    plot_walk_run_segmented(
        ax_b,
        xw,
        ratio[:3],
        xr,
        ratio[3:],
        color=BLUE,
        lw=2.4,
        marker="o",
        ms=6.2,
        label="16D separation ratio",
    )
    ax_b.axhline(1.0, color=RED, ls="--", lw=1.6, label="1.0× self-overlap threshold")
    ax_b.axvline(2.5, color="0.65", ls="--", lw=1.1, zorder=0)
    ax_b.text(
        1.0,
        0.96,
        "Walk",
        transform=ax_b.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=9.5,
        color="0.35",
    )
    ax_b.text(
        4.0,
        0.96,
        "Run",
        transform=ax_b.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=9.5,
        color="0.35",
    )
    ax_b.set_xticks(x, [str(s) for s in FLAT_SPEEDS])
    ax_b.set_xlim(-0.4, 5.4)
    ax_b.set_ylim(0.0, max(3.4, float(np.nanmax(ratio)) * 1.2) if np.isfinite(ratio).any() else 3.5)
    ax_b.set_xlabel("Treadmill speed (km/h)")
    ax_b.set_ylabel("Separation ratio (×)")
    ax_b.grid(axis="y")
    ax_b.legend(loc="lower right")
    save_figure(fig, out_dir / "embedding_health_6speed")

    # 2. All 6 speeds: Raw Human vs Retargeted G1 DC Hip-Knee cyclograms.
    for sp in FLAT_SPEEDS:
        raw_map = raw_hip_knee_by_speed.get(sp, {})
        subjects = sorted(s for s in raw_map if (s, sp, 0) in mean_q_by_key)
        if not subjects:
            continue
        raw_loops = np.stack([raw_map[s] for s in subjects], axis=0)  # (S, M, 2) deg
        g1_loops = np.stack(
            [
                np.rad2deg(
                    np.column_stack(
                        (
                            left_channel(mean_q_by_key[(s, sp, 0)], "hip_pitch"),
                            left_channel(mean_q_by_key[(s, sp, 0)], "knee"),
                        )
                    )
                )
                for s in subjects
            ],
            axis=0,
        )

        fig, (ax_raw, ax_g1) = plt.subplots(
            1, 2, figsize=(9.4, 4.5), sharex=True, sharey=True, constrained_layout=True
        )
        for ax, letter, title, loops, color in (
            (ax_raw, "a", "Raw human (12 subjects, with DC)", raw_loops, BLUE),
            (ax_g1, "b", "Retargeted G1 (12 subjects, with DC)", g1_loops, GREEN),
        ):
            add_panel_label(ax, letter)
            ax.set_title(title, pad=8)
            mean_loop = loops.mean(axis=0)
            sd_2d = float(
                np.mean(np.sqrt(np.mean(np.sum((loops - mean_loop[None]) ** 2, axis=2), axis=0)))
            )
            cmc_std = compute_cmc(loops, remove_offset=False)
            dc_sd = np.std(loops.mean(axis=1), axis=0, ddof=int(len(loops) > 1))
            for loop in loops:
                closed = np.vstack((loop, loop[:1]))
                ax.plot(closed[:, 0], closed[:, 1], color=color, alpha=0.35, lw=1.1)
            smooth = smooth_closed_2d(mean_loop.T)
            ax.plot(smooth[0], smooth[1], color="#111111", lw=2.0, solid_joinstyle="round")
            ax.scatter(
                mean_loop[0, 0],
                mean_loop[0, 1],
                marker="o",
                s=80,
                color="#111111",
                edgecolors="white",
                lw=1.0,
                zorder=5,
            )
            ax.text(
                0.04,
                0.97,
                f"Mean 2D SD = {sd_2d:.1f}°  (DC SD: Hip {dc_sd[0]:.1f}°, Knee {dc_sd[1]:.1f}°)\n"
                f"CMC(std): Hip {cmc_std[0]:.3f}, Knee {cmc_std[1]:.3f}",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.8,
                bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 2.5},
            )
            ax.set_xlabel("Left hip pitch (°)")
            ax.grid(True)

        y_lo, y_hi = ax_raw.get_ylim()
        ax_raw.set_ylim(y_lo, y_hi + 0.16 * (y_hi - y_lo))
        ax_raw.set_ylabel("Left knee pitch (°)")
        gait_name = "Walk" if sp <= 5 else "Run"
        fig.suptitle(
            f"Raw human vs Retargeted G1 Hip–Knee cyclogram — {gait_name} {sp} km/h (● RHS)",
            fontsize=11.5,
        )
        save_figure(fig, out_dir / f"raw_vs_g1_hip_knee_{speed_tag(sp)}")
