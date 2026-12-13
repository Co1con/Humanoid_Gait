"""Publication figures for lower-limb gait periodicity."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import CubicSpline

from src.analysis.periodicity import (
    AUX_CHANNELS,
    CRP_JOINT_PAIRS,
    TrialCycles,
    compute_cmc,
)
from src.config import D_PER_JOINTS, LEG_JOINTS
from src.preprocess.loader import FloatArray

__all__ = [
    "plot_cross_subject_waveforms",
    "plot_crp_and_pca",
    "plot_cyclogram_speeds",
    "plot_dc_hip_knee_cyclogram",
    "plot_dc_multi_subject_phase_portraits",
    "plot_harmonic_spectrum",
    "plot_method_and_aux",
    "plot_phase_portraits",
    "plot_robustness_heatmaps",
    "plot_scorecard_heatmap",
]

_JOINTS = ("hip_pitch", "knee", "hip_roll", "ankle_pitch", "ankle_roll", "hip_yaw")
_BLUE, _GREEN, _ORANGE = "#0072B2", "#009E73", "#D55E00"
_COLORS = (_BLUE, _GREEN, _ORANGE)
_TIER = dict(zip(_JOINTS, np.repeat(_COLORS, 2)))
_RED = "#B62535"
_PILLARS = ("her_phase", "orbital_coherence", "bas", "cmc_between_rm")
_STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
    "axes.axisbelow": True, "lines.linewidth": 2.4, "grid.alpha": 0.25,
    "grid.linewidth": 0.6, "legend.frameon": False, "svg.fonttype": "path",
    "figure.facecolor": "white", "savefig.bbox": None,
}


def _save_figure(fig: Figure, output_stem: Path) -> None:
    try:
        output_stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_stem.with_suffix(".png"), dpi=300)
        fig.savefig(output_stem.with_suffix(".svg"))
    finally:
        plt.close(fig)


def _panel(ax: Axes, letter: str) -> None:
    ax.set_title(f"({letter})", loc="left", fontweight="bold", pad=8)


def _label(name: str) -> str:
    if name == "knee":
        return "Knee pitch"
    return name.replace("_", " ").capitalize()


def _joint(name: str) -> str:
    return str(name).lower().removeprefix("left_").removeprefix("right_").removesuffix("_joint")


def _ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: float(row["composite_score"]), reverse=True)


def _channel(values: FloatArray, joint: str) -> FloatArray:
    """Select the left channel from time-by-joint or cycle-by-time-by-joint data."""
    a = np.asarray(values, dtype=float)
    names = [_joint(name) for name in LEG_JOINTS]
    if a.shape[-1] not in (6, 12) and a.shape[-2] in (6, 12):
        a = a.swapaxes(-1, -2)
    if a.shape[-1] == 12 and len(names) == 12:
        for i, name in enumerate(LEG_JOINTS):
            if str(name).startswith("left_") and names[i] == joint:
                return a[..., i]
    return a[..., names.index(joint)]


def _cycles(trial: TrialCycles, joint: str, field: str = "q") -> FloatArray:
    for key in (field, f"{field}_cycles", f"cycles_{field}", f"{field}_norm"):
        values = getattr(trial, key, None)
        if values is not None:
            return _channel(values, joint)
    if field == "dq":
        return np.gradient(_cycles(trial, joint), axis=1)
    raise AttributeError("TrialCycles must provide normalized joint angle cycles")


def _center(curves: FloatArray) -> FloatArray:
    return curves - curves.mean(axis=-1, keepdims=True)


def _cmc_1d(curves: FloatArray) -> float:
    if len(curves) < 2:
        return float("nan")
    return float(compute_cmc(curves[:, :, None], remove_offset=True)[0])


def _heatmap(
    ax: Axes,
    data: FloatArray,
    rows: list[str],
    cols: list[str],
    *,
    annotate: bool = False,
    fmt: str = ".3f",
    bold_last_col: bool = False,
    vmin: float = 0.5,
) -> Any:
    im = ax.imshow(data, cmap="YlGnBu", vmin=vmin, vmax=1.0, aspect="auto", interpolation="none")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    if annotate:
        for (i, j), value in np.ndenumerate(data):
            ax.text(
                j,
                i,
                f"{value:{fmt}}",
                ha="center",
                va="center",
                fontsize=9.0 if fmt == ".2f" else 9.5,
                color="white" if value >= 0.80 else "#111111",
                fontweight="bold" if (bold_last_col and j == len(cols) - 1) else "normal",
            )
    return im


@mpl.rc_context(_STYLE)
def plot_scorecard_heatmap(joint_overall: list[dict[str, Any]], output_stem: Path) -> None:
    """Rank joints by their four-pillar composite score.

    Args:
        joint_overall: One score record per joint.
        output_stem: Destination path without the format suffix.
    """
    rows = _ranked(joint_overall)
    joints = [_joint(r["joint"]) for r in rows]
    data = np.array([[r[k] for k in (*_PILLARS, "composite_score")] for r in rows], float)
    fig, ax = plt.subplots(figsize=(7.4, 3.2), constrained_layout=True)
    im = _heatmap(
        ax,
        data,
        list(map(_label, joints)),
        ["HER phase", "Orbital\ncoherence", "BAS", "CMC\nbetween (rm)", "Composite"],
        annotate=True,
        bold_last_col=True,
    )
    ax.get_xticklabels()[-1].set_fontweight("bold")
    periodic = {_joint(j) for j in D_PER_JOINTS}
    split = sum(j in periodic for j in joints)
    if 0 < split < len(joints):
        ax.axhline(split - 0.5, color=_RED, ls="--", lw=1.9)
        for y, group in ((split / 2 - 0.5, "per"), ((split + len(rows)) / 2 - 0.5, "bal")):
            ax.text(1.015, y, rf"$D_{{\mathrm{{{group}}}}}$", transform=ax.get_yaxis_transform(),
                    color=_RED, va="center", fontsize=9.5)
    fig.colorbar(im, ax=ax, pad=0.09, ticks=np.arange(0.5, 1.01, 0.1))
    _save_figure(fig, output_stem)


@mpl.rc_context(_STYLE)
def plot_phase_portraits(rep_cycles: TrialCycles, output_stem: Path) -> None:
    """Show standardized left-leg orbits and their explained variance.

    Args:
        rep_cycles: Representative trial with phase-aligned cycles.
        output_stem: Destination path without the format suffix.
    """
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.2), constrained_layout=True)
    for ax, joint in zip(axes.flat, _JOINTS):
        orbit = np.stack([_cycles(rep_cycles, joint, f) for f in ("q", "dq")])
        orbit -= orbit.mean(axis=(1, 2), keepdims=True)
        orbit /= np.maximum(orbit.std(axis=(1, 2), keepdims=True), 1e-12)
        mean = orbit.mean(axis=1)
        oc = 1 - np.sum((orbit - mean[:, None]) ** 2) / max(np.sum(orbit**2), 1e-12)
        closed_orbit = np.concatenate((orbit[:, :30], orbit[:, :30, :1]), axis=2)
        closed_mean = np.concatenate((mean, mean[:, :1]), axis=1)
        t_coarse = np.linspace(0.0, 1.0, closed_mean.shape[1])
        t_smooth = np.linspace(0.0, 1.0, 400)
        smooth_mean = CubicSpline(t_coarse, closed_mean, axis=1, bc_type="periodic")(t_smooth)
        ax.plot(*closed_orbit.transpose(0, 2, 1), color=_TIER[joint], alpha=0.20, lw=0.8)
        ax.plot(*smooth_mean, color="#111111", lw=1.8, solid_joinstyle="round")
        ax.set(aspect="equal", xlim=(-3.8, 3.8), ylim=(-3.8, 3.8),
               xticks=[-3, 0, 3], yticks=[-3, 0, 3])
        ax.set_title(f"{_label(joint)}  OC={oc:.3f}")
        ax.grid(True)
    fig.supxlabel(r"Normalized $q$", fontsize=10.5)
    fig.supylabel(r"Normalized $\dot{q}$", fontsize=10.5)
    _save_figure(fig, output_stem)


@mpl.rc_context(_STYLE)
def plot_harmonic_spectrum(rep_cycles: TrialCycles, joint_overall: list[dict[str, Any]],
                           output_stem: Path) -> None:
    """Partition non-DC angle energy by harmonic order.

    Args:
        rep_cycles: Phase-aligned cycles used for the spectrum.
        joint_overall: Overall scores defining the joint order.
        output_stem: Destination path without the format suffix.
    """
    joints = [_joint(r["joint"]) for r in _ranked(joint_overall)]
    shares, k95 = [], []
    for joint in joints:
        q = _center(_cycles(rep_cycles, joint))
        power = np.abs(np.fft.rfft(q, axis=1)[:, 1:]) ** 2
        if q.shape[1] % 2 == 0:
            power[:, -1] *= 0.5
        total = power.sum(axis=1, keepdims=True)
        valid = total[:, 0] > 0
        frac = power[valid] / total[valid]
        if not len(frac):
            raise ValueError(f"No harmonic energy for {joint}")
        p = frac.mean(axis=0) * 100
        shares.append([*p[:3], p[3:].sum()])
        k95.append((1 + np.argmax(frac.cumsum(axis=1) >= 0.95, axis=1)).mean())
    fig, ax = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
    y = np.arange(len(joints))
    left = np.zeros(len(y))
    for width, color, label in zip(np.array(shares).T, (_BLUE, "#56B4E9", _GREEN, "#CCCCCC"),
                                   ("k=1", "k=2", "k=3", "k≥4")):
        ax.barh(y, width, left=left, height=0.65, color=color, label=label)
        left += width
    ax.text(1.03, -0.58, r"$K_{95}$", transform=ax.get_yaxis_transform(), va="center",
            ha="left", fontsize=10.0, fontweight="bold")
    for i, k in enumerate(k95):
        ax.text(1.03, i, f"{k:.1f}", transform=ax.get_yaxis_transform(), va="center",
                ha="left", fontsize=9.5)
    ax.set_yticks(y, list(map(_label, joints)))
    ax.set(xlim=(0, 100), xlabel="Harmonic energy (%)")
    ax.invert_yaxis()
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1), handlelength=1, columnspacing=0.8)
    _save_figure(fig, output_stem)


@mpl.rc_context(_STYLE)
def plot_cyclogram_speeds(speed_mean_curves: dict[int, FloatArray], output_stem: Path) -> None:
    """Trace left hip–knee coordination from right heel strike.

    Args:
        speed_mean_curves: Level-ground mean angles in radians keyed by km/h.
        output_stem: Destination path without the format suffix.
    """
    fig, ax = plt.subplots(figsize=(4.8, 4.4), constrained_layout=True)
    colors = ("#264B88", _BLUE, _GREEN, "#E69F00", _ORANGE, "#A52B32")
    for i, speed in enumerate(range(3, 9)):
        if speed not in speed_mean_curves:
            continue
        xy = np.rad2deg([_channel(speed_mean_curves[speed], j) for j in _JOINTS[:2]])
        xy = np.column_stack((xy, xy[:, 0]))
        ax.plot(*xy, color=colors[i], ls="-" if speed <= 5 else "--", lw=2.4,
                label=f"{'Walk' if speed <= 5 else 'Run'} {speed}")
        ax.scatter(*xy[:, 0], marker="o", s=95, color=colors[i], edgecolors="white", lw=1.0, zorder=5)
        n = xy.shape[1] - 1
        t = int(n * (0.12 + 0.14 * i))
        ax.annotate("", xy=xy[:, t + 1], xytext=xy[:, t],
                    arrowprops={"arrowstyle": "-|>", "color": colors[i], "lw": 1.8,
                                "mutation_scale": 13, "shrinkA": 0, "shrinkB": 0})
    ax.set(xlabel="Left hip pitch (°)", ylabel="Left knee pitch (°)")
    ax.grid(True)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), title="Speed (km/h)   ● RHS")
    _save_figure(fig, output_stem)


def _pairs(summary: dict[str, float]) -> list[tuple[str, float]]:
    result: list[tuple[str, float]] = []
    for pair_name, _, _ in CRP_JOINT_PAIRS:
        if pair_name in summary:
            pretty = " – ".join(_label(part) for part in pair_name.split("-"))
            result.append((pretty, float(summary[pair_name])))
    return result


@mpl.rc_context(_STYLE)
def plot_crp_and_pca(crp_summary: dict[str, float], pca_vaf: dict[str, FloatArray],
                     output_stem: Path) -> None:
    """Compare deviation phase and cumulative variance accounted for.

    Args:
        crp_summary: Pairwise deviation phase in degrees.
        pca_vaf: Cumulative variance fractions or percentages by joint set.
        output_stem: Destination path without the format suffix.
    """
    pairs = _pairs(crp_summary)
    fig, (ax, pc) = plt.subplots(1, 2, figsize=(8.2, 3.4), constrained_layout=True)
    _panel(ax, "a")
    _panel(pc, "b")
    for i, (name, value) in enumerate(pairs):
        color = _ORANGE if "hip yaw" in name.lower() else _BLUE
        ax.hlines(i, 0, value, color=color, lw=2.6)
        ax.scatter(value, i, s=70, color=color, zorder=3)
        ax.annotate(f"{value:.1f}°", (value, i), (8, 0), textcoords="offset points",
                    va="center", fontsize=9.5)
    ax.set_yticks(range(len(pairs)), [name for name, _ in pairs])
    ax.set(xlim=(0, max(1, max(v for _, v in pairs)) * 1.48), xlabel="Deviation phase (°)")
    ax.margins(y=0.14)
    ax.invert_yaxis()
    ax.grid(axis="x")
    for level, style in ((90, ":"), (95, "--")):
        pc.axhline(level, color="#777777", ls=style, lw=1.8, zorder=0)
        pc.text(1.01, level, f"{level}%", transform=pc.get_yaxis_transform(),
                va="center", ha="left", fontsize=9.0, color="#555555")
    labels = ("Sagittal 6-DoF", "Sagittal + HipRoll 8-DoF", "All Lower 12-DoF")
    def dimension(item: tuple[str, FloatArray]) -> int:
        name, values = item
        return next((n for n in (6, 8, 12) if str(n) in name), len(values))

    for (_, vaf), label, color in zip(sorted(pca_vaf.items(), key=dimension), labels, _COLORS):
        y = np.asarray(vaf, float)
        if np.any(np.diff(y) < -1e-10):
            y = y.cumsum()
        if y.max() <= 1.00001:
            y = y * 100
        pc.plot(np.arange(1, len(y) + 1), y, "o-", ms=5.5, lw=2.4, color=color, label=label)
    pc.set(xlabel="Principal components", ylabel="Cumulative VAF (%)", ylim=(0, 103))
    pc.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    pc.legend(loc="lower right")
    _save_figure(fig, output_stem)


@mpl.rc_context(_STYLE)
def plot_cross_subject_waveforms(mean_q_by_key: dict[tuple[str, int, int], FloatArray],
                                 output_stem: Path) -> None:
    """Compare centered subject means during level walking at 4 km/h.

    Args:
        mean_q_by_key: Mean radians by subject, speed and grade.
        output_stem: Destination path without the format suffix.
    """
    walk = [q for (_, speed, grade), q in mean_q_by_key.items() if (speed, grade) == (4, 0)]
    if not walk:
        raise ValueError("Missing level walking at 4 km/h")
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5), sharex=True, constrained_layout=True)
    for ax, joint in zip(axes.flat, _JOINTS):
        q = np.stack([_channel(a, joint) for a in walk])
        degrees = np.rad2deg(_center(q))
        mean, sd = degrees.mean(axis=0), degrees.std(axis=0, ddof=int(len(q) > 1))
        x = np.linspace(0, 100, len(mean))
        ax.fill_between(x, mean - sd, mean + sd, color=_TIER[joint], alpha=0.16, lw=0)
        ax.plot(x, degrees.T, color=_TIER[joint], alpha=0.30, lw=1.1)
        ax.plot(x, mean, color="#111111", lw=2.4)
        ax.set_title(f"{_label(joint)}  CMC(rm)={_cmc_1d(q):.3f}")
        ax.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100])
        ax.grid(True)
    fig.supxlabel("Gait cycle (%)", fontsize=10.5)
    fig.supylabel("Centered angle (°)", fontsize=10.5)
    _save_figure(fig, output_stem)


def _robustness(rows: list[dict[str, Any]], means: dict[tuple[str, int, int], FloatArray]):
    subjects = sorted({str(r["subject"]) for r in rows})
    conditions = sorted({(int(r["speed_kph"]), int(r["grade"])) for r in rows})
    curves: dict[tuple[int, int], list[FloatArray]] = defaultdict(list)
    for (_, speed, grade), q in means.items():
        curves[(speed, grade)].append(q)

    sub = np.full((len(subjects), len(_JOINTS)), np.nan)
    for i, subj in enumerate(subjects):
        s_rows = [r for r in rows if r["subject"] == subj]
        for j, jname in enumerate(_JOINTS):
            sub[i, j] = float(
                np.mean(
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
            )

    cond = np.full((len(conditions), len(_JOINTS)), np.nan)
    for i, (sp, gr) in enumerate(conditions):
        c_rows = [r for r in rows if int(r["speed_kph"]) == sp and int(r["grade"]) == gr]
        c_stack = np.stack(curves[(sp, gr)], axis=0)
        cb_rm = compute_cmc(c_stack, remove_offset=True)
        for j, jname in enumerate(_JOINTS):
            raw_j = LEG_JOINTS.index(jname)
            her = float(np.mean([r[f"{jname}_her_phase"] for r in c_rows]))
            oc = float(np.mean([r[f"{jname}_oc"] for r in c_rows]))
            bas = float(np.mean([max(r[f"{jname}_bas"], 0.0) for r in c_rows]))
            cmc_b = 0.5 * float(cb_rm[raw_j] + cb_rm[raw_j + 6])
            cond[i, j] = 0.25 * (her + oc + bas + cmc_b)
    return subjects, conditions, sub, cond


@mpl.rc_context(_STYLE)
def plot_robustness_heatmaps(
    per_trial_rows: list[dict[str, Any]],
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    output_stem: Path,
) -> None:
    """Show per-subject (S01-S12) and per-condition (12 regimes) composite score heatmaps."""
    subjects, conditions, sub, cond = _robustness(per_trial_rows, mean_q_by_key)
    fig, (a, b, cax) = plt.subplots(
        1,
        3,
        figsize=(11.2, 5.2),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1, 1.05, 0.045]},
    )
    cols = [_label(j).replace(" ", "\n") for j in _JOINTS]
    labels = [f"{'Walk' if s < 6 else 'Run'} {s} · {g}%" for s, g in conditions]
    _heatmap(a, sub, subjects, cols, annotate=False, vmin=0.5)
    im = _heatmap(b, cond, labels, cols, annotate=False, vmin=0.5)
    for ax, letter, title in ((a, "a", "Per subject (within-subject)"), (b, "b", "Per condition (km/h · grade)")):
        _panel(ax, letter)
        ax.set_title(title, pad=8)
        ax.axvline(3.5, color=_RED, ls="--", lw=2.0)
    walk = sum(s < 6 for s, _ in conditions)
    if 0 < walk < len(conditions):
        b.axhline(walk - 0.5, color="white", lw=1.6, alpha=0.9)
    fig.colorbar(im, cax=cax, label="Composite score")
    _save_figure(fig, output_stem)


@mpl.rc_context(_STYLE)
def plot_method_and_aux(cross_method_scores: dict[str, dict[str, float]] | None,
                        aux_summary: list[dict[str, Any]], output_stem: Path) -> None:
    """Compare processing methods and summarize pelvis periodicity.

    Args:
        cross_method_scores: Method-by-joint scores, or None for pelvis only.
        aux_summary: One metric record per auxiliary channel.
        output_stem: Destination path without the format suffix.
    """
    both = cross_method_scores is not None
    fig, axes = plt.subplots(1, 2 if both else 1, figsize=(8.8 if both else 4.8, 3.6),
                             squeeze=False, constrained_layout=True)
    aux = axes[0, -1]
    if cross_method_scores is not None:
        ax = axes[0, 0]
        _panel(ax, "a")
        _panel(aux, "b")
        ax.axhline(0.88, ls="--", color="#666666", lw=1.8, zorder=0)
        ax.text(5.48, 0.885, "0.88", ha="right", va="bottom", fontsize=9.0, color="#555555")
        x = np.arange(6)
        method_labels = {"processed": "Selected (M3)", "m1": "M1 (IK)", "m2": "M2 (QP)"}
        for i, method in enumerate(("processed", "m1", "m2")):
            scores = [cross_method_scores[method][j] if method in cross_method_scores
                      else cross_method_scores[j][method] for j in _JOINTS]
            ax.scatter(x + (i - 1) * 0.21, scores, color=_COLORS[i], marker="osD"[i],
                       s=44, label=method_labels[method])
        ax.set_xticks(x, [_label(j).replace(" ", "\n") for j in _JOINTS])
        ax.set(ylabel="Composite score", xlim=(-0.55, 5.55))
        ax.margins(y=0.14)
        ax.legend(loc="lower center", bbox_to_anchor=(0.54, 1.12), ncol=3,
                  handletextpad=0.2, columnspacing=0.6)
        ax.grid(axis="y")
    records = {r.get("channel", r.get("joint", r.get("name"))): r for r in aux_summary}
    channels = [c for c in ("pelvis_z", "pelvis_roll", "pelvis_pitch") if c in AUX_CHANNELS]
    x = np.arange(len(channels))
    keys = ("her_phase", "orbital_coherence", "cmc_within", "cmc_between_rm")
    labels = ("HER phase", "Orbital coherence", "CMC within", "CMC between (rm)")
    for i, (key, label, color) in enumerate(zip(keys, labels, (*_COLORS, "#785490"))):
        aux.scatter(x + (i - 1.5) * 0.16, [records[c][key] for c in channels],
                    color=color, marker="osD^"[i], s=46, label=label)
    aux.set_xticks(x, list(map(_label, channels)))
    aux.set(ylabel="Score", xlim=(-0.5, len(channels) - 0.5))
    aux.margins(y=0.14)
    aux.grid(axis="y")
    aux.legend(loc="lower center", bbox_to_anchor=(0.5, 1.12 if both else 1), ncol=2,
               handletextpad=0.15, columnspacing=0.5)
    _save_figure(fig, output_stem)


def _smooth_closed_2d(xy: FloatArray, n_out: int = 400) -> FloatArray:
    """Periodic cubic-spline upsampling of a (2, M) closed 2D loop for crisp plotting."""
    closed = np.concatenate((xy, xy[:, :1]), axis=1)
    t_coarse = np.linspace(0.0, 1.0, closed.shape[1])
    t_fine = np.linspace(0.0, 1.0, n_out)
    return CubicSpline(t_coarse, closed, axis=1, bc_type="periodic")(t_fine)


@mpl.rc_context(_STYLE)
def plot_dc_hip_knee_cyclogram(
    raw_hip_knee_by_subj: dict[str, FloatArray],
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    output_stem: Path,
) -> None:
    """Compare raw human vs retargeted G1 multi-subject Hip-Knee cyclograms with DC preserved."""
    subjects = sorted(raw_hip_knee_by_subj)
    raw_loops = np.stack([raw_hip_knee_by_subj[s] for s in subjects], axis=0)  # (S, M, 2) deg
    g1_loops = np.stack(
        [
            np.rad2deg(
                np.column_stack(
                    (
                        _channel(mean_q_by_key[(s, 4, 0)], "hip_pitch"),
                        _channel(mean_q_by_key[(s, 4, 0)], "knee"),
                    )
                )
            )
            for s in subjects
            if (s, 4, 0) in mean_q_by_key
        ],
        axis=0,
    )

    fig, (ax_raw, ax_g1) = plt.subplots(
        1, 2, figsize=(9.2, 4.4), sharex=True, sharey=True, constrained_layout=True
    )
    panels = (
        (ax_raw, "a", "Raw human (12 subjects, with DC)", raw_loops, _BLUE),
        (ax_g1, "b", "Retargeted G1 (12 subjects, with DC)", g1_loops, _GREEN),
    )
    for ax, letter, title, loops, color in panels:
        _panel(ax, letter)
        ax.set_title(title, pad=8)
        mean_loop = loops.mean(axis=0)
        sd_2d = float(np.mean(np.sqrt(np.mean(np.sum((loops - mean_loop[None]) ** 2, axis=2), axis=0))))
        cmc_std = compute_cmc(loops, remove_offset=False)
        dc_sd = np.std(loops.mean(axis=1), axis=0, ddof=1)
        for loop in loops:
            closed = np.vstack((loop, loop[:1]))
            ax.plot(closed[:, 0], closed[:, 1], color=color, alpha=0.35, lw=1.1)
        smooth_mean = _smooth_closed_2d(mean_loop.T)
        ax.plot(smooth_mean[0], smooth_mean[1], color="#111111", lw=2.0, solid_joinstyle="round")
        ax.scatter(
            mean_loop[0, 0],
            mean_loop[0, 1],
            marker="o",
            s=85,
            color="#111111",
            edgecolors="white",
            lw=1.0,
            zorder=5,
            label="Mean ● RHS",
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
    _save_figure(fig, output_stem)


@mpl.rc_context(_STYLE)
def plot_dc_multi_subject_phase_portraits(
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    mean_dq_by_key: dict[tuple[str, int, int], FloatArray],
    output_stem: Path,
) -> None:
    """Plot retargeted G1 multi-subject (q, dq) phase portraits with DC preserved, 1 subplot per joint."""
    keys = sorted(k for k in mean_q_by_key if k[1] == 4 and k[2] == 0 and k in mean_dq_by_key)
    if not keys:
        raise ValueError("Missing level walking at 4 km/h for DC phase portraits")

    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.8), constrained_layout=True)
    for ax, joint in zip(axes.flat, _JOINTS):
        q_deg = np.stack([np.rad2deg(_channel(mean_q_by_key[k], joint)) for k in keys], axis=0)
        dq_deg = np.stack([np.rad2deg(_channel(mean_dq_by_key[k], joint)) for k in keys], axis=0)
        cmc_std = float(compute_cmc(q_deg[:, :, None], remove_offset=False)[0])
        dc_sd = float(np.std(q_deg.mean(axis=1), ddof=1))

        for s_idx in range(len(keys)):
            closed_q = np.append(q_deg[s_idx], q_deg[s_idx, 0])
            closed_dq = np.append(dq_deg[s_idx], dq_deg[s_idx, 0])
            ax.plot(closed_q, closed_dq, color=_TIER[joint], alpha=0.38, lw=1.0)

        mean_q = q_deg.mean(axis=0)
        mean_dq = dq_deg.mean(axis=0)
        smooth_mean = _smooth_closed_2d(np.vstack((mean_q, mean_dq)))
        ax.plot(smooth_mean[0], smooth_mean[1], color="#111111", lw=1.8, solid_joinstyle="round")
        ax.scatter(
            mean_q[0],
            mean_dq[0],
            marker="o",
            s=55,
            color="#111111",
            edgecolors="white",
            lw=0.8,
            zorder=5,
        )
        ax.set_title(f"{_label(joint)}\nCMC(std)={cmc_std:.3f}, DC SD={dc_sd:.1f}°", fontsize=10.0)
        ax.margins(x=0.10, y=0.12)
        ax.grid(True)

    fig.supxlabel("Angle with DC (°)", fontsize=10.5)
    fig.supylabel("Angular velocity (°/s)", fontsize=10.5)
    _save_figure(fig, output_stem)
