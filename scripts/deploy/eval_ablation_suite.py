"""Compare saved G1 evaluation cycles, metrics and TensorBoard histories offline."""

import argparse
import json
import struct
import sys
from collections import defaultdict
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
from tensorboard.compat.proto.event_pb2 import Event

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import (
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    discover_locomotion_trials,
    write_json,
)
from src.plotting import BLUE, ORANGE, PUB_STYLE, YELLOW, save_figure

TRAINING_DIR = OUTPUTS_DIR / "training"
DEFAULT_RUNS = ["g1_heuristic", "g1_dwl", "g1_sdephs"]
SPEEDS_KPH = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0)
HUMAN_SPEEDS = (3, 4, 5, 6, 7, 8)
REPRESENTATIVE_SPEEDS = (3, 5, 8)
HUMAN = "#222222"
STYLES = {
    "AirTime-RL": (BLUE, "o", 1.7),
    "Clock-RL": (YELLOW, "s", 1.7),
    "SD-EPHS-RL": (ORANGE, "D", 2.2),
}
VELOCITY = "Curriculum/forward_velocity"
REWARD = "Train/mean_reward"
COORDINATION = (
    ("06_hip_knee_chamfer", "hip_knee_chamfer_deg", "Hip–knee Chamfer RMSE (°)"),
    ("07_crp_rmse", "crp_rmse_deg", "Hip–knee CRP RMSE (°)"),
    ("08_pcl_plane_angle", "pcl_plane_angle_deg", r"Plane angle $\Delta\theta_{\mathrm{PCL}}$ (°)"),
    ("09_ankle_rmse", "ankle_rmse_deg", "Unsupervised ankle RMSE (°)"),
)
MECHANICS = (
    ("10_peak_grf", "peak_grf_bw", "Peak vertical GRF (BW)"),
    ("11_energy_recovery", "energy_recovery_pct", "Pendular energy recovery R (%)"),
    ("12_positive_cot", "cot_pos", r"Positive mechanical $\mathrm{CoT}^{+}$"),
    ("13_positive_power", "power_pos_w", "Mean positive power (W)"),
    ("14_mos_ml", "mos_ml_mean_norm", r"Mediolateral $\mathrm{MoS}_{\mathrm{ML}}/l$"),
)
SECONDARY = {
    "peak_grf_bw": ("peak_grf_n", "Peak vertical GRF (N)"),
    "power_pos_w": ("power_pos_w_per_kg", "Mean positive power (W/kg)"),
}
History = dict[str, tuple[np.ndarray, np.ndarray]]
Metrics = dict[str, float]


class Run(NamedTuple):
    """One saved evaluation with bilateral mean cycles and training curves."""

    name: str
    label: str
    training: dict[str, float | None]
    history: History
    scores: dict[str, Metrics]
    means: Metrics
    sagittal: dict[int, np.ndarray]
    elevation: dict[int, np.ndarray]

    @property
    def style(self) -> dict:
        """Return the same line style for every panel."""
        color, _, width = STYLES[self.label]
        return {"label": self.label, "color": color, "lw": width}


def training_history(directory: Path) -> History:
    """Decode only the two requested TFRecord summaries, keeping the latest write."""
    series = {VELOCITY: {}, REWARD: {}}
    velocity, reward = VELOCITY.encode(), REWARD.encode()
    for path in sorted(directory.glob("events.out.tfevents.*")):
        data = path.read_bytes()
        offset = 0
        while offset < len(data):
            (size,) = struct.unpack_from("<Q", data, offset)
            start = offset + 12  # Length and length CRC.
            offset = start + size + 4  # Payload and data CRC.
            record = data[start : start + size]
            if velocity not in record and reward not in record:
                continue
            event = Event.FromString(record)
            for value in event.summary.value:
                if value.tag in series and value.HasField("simple_value"):
                    points = series[value.tag]
                    if event.step not in points or event.wall_time >= points[event.step][0]:
                        points[event.step] = (event.wall_time, value.simple_value)

    history = {}
    for tag, points in series.items():
        if not points:
            raise ValueError(f"Missing {tag} in {directory}")
        steps = np.array(sorted(points))
        history[tag] = steps, np.array([points[i][1] for i in steps])
    return history


def load_run(directory: Path) -> Run:
    """Load saved scores and average the two touchdown-aligned legs per phase."""
    root = directory / "sim2sim_eval"
    evaluation = json.loads((root / "eval_metrics.json").read_text(encoding="utf-8"))
    scores = evaluation["by_speed_kph"]
    if set(scores) != {f"{s:.1f}" for s in SPEEDS_KPH}:
        raise ValueError(f"{root} requires a {len(SPEEDS_KPH)}-speed evaluation")
    with np.load(root / "eval_cycles.npz") as cycles:
        speeds = cycles["speeds_kph"]
        if not np.array_equal(speeds, HUMAN_SPEEDS):
            raise ValueError(f"{root} requires cycles at {HUMAN_SPEEDS} km/h")
        sagittal = dict(zip(speeds, cycles["sagittal_deg"].mean(axis=1), strict=True))
        elevation = dict(zip(speeds, cycles["elevation_deg"].mean(axis=1), strict=True))

    train = json.loads((directory / "plots/train_metrics.json").read_text(encoding="utf-8"))
    training = {
        "iterations": train["iterations"],
        "duration_h": train["duration_h"],
        "mean_fps": train["mean_fps"],
        "first_2p5mps_iter": train["milestones"].get("2.5"),
        "sustained_90pct_reward_iter": train["sustained_90pct_reward_iter"],
        "tail_mean_reward": train["tail_stats"][REWARD]["mean"],
    }
    return Run(
        evaluation["run_name"],
        evaluation["label"],
        training,
        training_history(directory),
        scores,
        evaluation["mean_all_speeds"],
        sagittal,
        elevation,
    )


def load_human() -> dict[int, np.ndarray]:
    """Return subject means in degrees using the processed CSV's first-strike origin."""
    grouped = {s: defaultdict(list) for s in HUMAN_SPEEDS}
    for trial in discover_locomotion_trials(exclude_corrupted=True):
        if trial.grade or trial.speed_kph not in grouped:
            continue
        csv = PROCESSED_DATA_DIR / trial.subject / trial.csv_name
        data = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=(0, 7, 10, 11, 17, 18, 19, 16))
        pitch = Rotation.from_quat(data[:, 4:]).as_euler("xyz")[:, 1]
        angles = np.rad2deg(np.column_stack((data[:, 1:4], pitch)))
        events = loadmat(trial.mat_path, variable_names=["GaitEvent"], simplify_cells=True)
        rhs = events["GaitEvent"]["RHS"][:, 1]
        frames = np.unique(np.rint(rhs[np.isfinite(rhs)]).astype(int))
        frames -= frames[0]
        for start, stop in pairwise(frames[frames < len(data)]):
            if stop - start < 10:
                continue
            t = data[start : stop + 1, 0]
            spline = CubicSpline(t, angles[start : stop + 1])
            cycle = spline(np.linspace(t[0], t[-1], 100, endpoint=False))
            grouped[trial.speed_kph][trial.subject].append(cycle)

    human = {}
    for speed, subjects in grouped.items():
        if len(subjects) != 12:
            raise ValueError(f"{speed} km/h requires 12 subjects, found {len(subjects)}")
        human[speed] = np.stack([np.mean(cycles, axis=0) for cycles in subjects.values()])
    return human


def write_reports(out: Path, runs: list[Run]) -> None:
    """Compare training and speed means side by side and retain every speed in JSON."""
    payload = {
        run.name: {
            "label": run.label,
            "training": run.training,
            "mean_all_speeds": run.means,
            "by_speed_kph": run.scores,
        }
        for run in runs
    }
    write_json(out / "comparison_metrics.json", {"runs": payload})
    lines = [
        "# G1 model comparison",
        "",
        (
            "Mechanics average 13 speeds from 3 to 9 km/h in 0.5 km/h steps. "
            "Coordination averages the 6 integer speeds from 3 to 8 km/h "
            "with Human data."
        ),
        "",
        "| Metric | " + " | ".join(run.label for run in runs) + " |",
        "|:---|" + "---:|" * len(runs),
        "| Run | " + " | ".join(run.name for run in runs) + " |",
    ]
    rows = [run.training | run.means for run in runs]
    for key in rows[0]:
        cells = ["—" if row[key] is None else f"{row[key]:.6g}" for row in rows]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    (out / "comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def closed(curve: np.ndarray) -> np.ndarray:
    """Repeat touchdown at 100% and return one row per plotted angle."""
    return np.vstack((curve, curve[0])).T


def cyclogram(ax: Axes, subjects: np.ndarray, runs: list[Run], speed: int) -> None:
    """Project subject deviations onto the normal of the mean hip–knee loop."""
    curves = subjects[..., :2]
    mean = curves.mean(axis=0)
    tangent = np.roll(mean, -1, axis=0) - np.roll(mean, 1, axis=0)
    normal = tangent[:, ::-1] * [-1, 1]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    offset = normal * (curves * normal).sum(axis=-1).std(axis=0)[:, None]
    outer, inner = mean + offset, mean - offset
    strips = np.stack((outer, np.roll(outer, -1, 0), np.roll(inner, -1, 0), inner), axis=1)
    ax.add_collection(PolyCollection(strips, facecolor="0.86", edgecolor="none", antialiased=False))
    ax.plot(*closed(mean), color=HUMAN, label="Human", lw=1.9)
    for run in runs:
        ax.plot(*closed(run.sagittal[speed][:, :2]), **run.style)
    ax.set(xlabel="Hip pitch (°)", aspect="equal")
    ax.grid()


def ankle(ax: Axes, subjects: np.ndarray, runs: list[Run], speed: int) -> None:
    """Compare unsupervised ankle pitch over a full stride."""
    x = np.arange(101)
    curves = np.column_stack((subjects[..., 2], subjects[:, 0, 2]))
    mean, sd = curves.mean(axis=0), curves.std(axis=0)
    ax.fill_between(x, mean - sd, mean + sd, color="0.86", lw=0)
    ax.plot(x, mean, color=HUMAN, label="Human", lw=1.9)
    for run in runs:
        ax.plot(x, closed(run.sagittal[speed])[2], **run.style)
    ax.set(xlabel="Gait cycle (%)", xlim=(0, 100), xticks=[0, 25, 50, 75, 100])
    ax.grid()


def plane(ax: Axes, subjects: np.ndarray, runs: list[Run], speed: int) -> None:
    """Show elevation loops and the plane spanned by the first two Human PCs."""
    mean = subjects.mean(axis=0)
    loop = mean[:, 3:] + np.cumsum(mean[:, :3], axis=1)
    center = loop.mean(axis=0)
    basis = np.linalg.svd(loop - center, full_matrices=False)[-1][:2]
    xy = (loop - center) @ basis.T
    corners = np.meshgrid(*zip(xy.min(axis=0), xy.max(axis=0)))
    patch = center + np.stack(corners, axis=-1) @ basis
    ax.plot_surface(*patch.transpose(2, 0, 1), color=HUMAN, alpha=0.13, shade=False, zorder=1)
    ax.plot(*closed(loop), color=HUMAN, label="Human", lw=1.9, zorder=2)
    for run in runs:
        ax.plot(*closed(run.elevation[speed]), zorder=3, **run.style)
    ax.set(xlabel="Thigh (°)", ylabel="Shank (°)", zlabel="Foot (°)")
    limits = [ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]
    ax.set_box_aspect(np.ptp(limits, axis=1), zoom=0.86)
    ax.locator_params(axis="x", nbins=4)
    ax.view_init(elev=23, azim=-55)


def plot_cycles(
    runs: list[Run],
    human: dict[int, np.ndarray],
    panel: Callable[[Axes, np.ndarray, list[Run], int], None],
    ylabel: str,
) -> Figure:
    """Use one legend and three representative speeds for each cycle comparison."""
    spatial = panel is plane
    options = {"projection": "3d", "computed_zorder": False} if spatial else {}
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4.6 if spatial else 3.9),
        layout="constrained",
        sharex=not spatial,
        sharey=not spatial,
        subplot_kw=options,
    )
    for ax, speed in zip(axes, REPRESENTATIVE_SPEEDS, strict=True):
        panel(ax, human[speed], runs, speed)
        ax.set_title(f"{speed} km/h")
    handles, _ = axes[0].get_legend_handles_labels()
    if spatial:
        handles.append(Patch(color=HUMAN, alpha=0.13, label="Human plane"))
    else:
        axes[0].set_ylabel(ylabel)
        handles.append(Patch(color="0.86", label="±1 SD"))
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))
    return fig


def single_plot(xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    """Create a standalone panel with space for a shared method key."""
    fig, ax = plt.subplots(figsize=(6.2, 4), layout="constrained")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid()
    return fig, ax


def plot_training(runs: list[Run], tag: str) -> Figure:
    """Mark the saved milestones on raw curriculum and trailing reward curves."""
    reward = tag == REWARD
    ylabel = (
        "Normalized reward (50-iteration mean)" if reward else "Curriculum forward velocity (m/s)"
    )
    milestone = "sustained_90pct_reward_iter" if reward else "first_2p5mps_iter"
    fig, ax = single_plot("Iteration", ylabel)
    for run in runs:
        x, y = run.history[tag]
        if reward:
            y = np.convolve(y, np.ones(50) / 50, mode="valid") / run.training["tail_mean_reward"]
            x = x[49:]
        step = run.training[milestone]
        color, marker, _ = STYLES[run.label]
        (line,) = ax.plot(x, y, **run.style)
        if step is not None:
            line.set_label(f"{run.label} ({step})")
            ax.plot(
                step,
                y[np.searchsorted(x, step)],
                marker,
                color=color,
                ms=10 if marker == "s" else 6,
                mec="white",
                zorder=5,
            )
    ax.axhline(0.9 if reward else 2.5, ls="--", color="0.35", lw=1.2)
    ax.set_title(
        "Sustained 90% of tail reward"
        if reward else "First attainment of 2.5 m/s (9 km/h)"
    )
    fig.legend(loc="outside upper center", ncols=len(runs))
    return fig


def plot_metric(runs: list[Run], speeds: tuple[float, ...], key: str, ylabel: str) -> Figure:
    """Plot measured speeds with linked secondary units for force and power."""
    fig, ax = single_plot("Speed (km/h)", ylabel)
    ax.set_xticks(range(int(speeds[0]), int(speeds[-1]) + 1))
    for run in runs:
        rows = [run.scores[f"{s:.1f}"] for s in speeds]
        color, marker, _ = STYLES[run.label]
        ax.plot(speeds, [row[key] for row in rows], marker=marker, ms=5, **run.style)
        if key == "mos_ml_mean_norm":
            ax.plot(
                speeds,
                [row["mos_ml_p05_norm"] for row in rows],
                "--",
                color=color,
                lw=1.4,
                alpha=0.55,
            )
    if key == "mos_ml_mean_norm":
        ax.set_title("Mean (solid) and 5th percentile (dashed)")
    if key in SECONDARY:
        other, unit = SECONDARY[key]
        scale = runs[0].means[other] / runs[0].means[key]
        right = ax.secondary_yaxis("right", functions=(lambda y: y * scale, lambda y: y / scale))
        right.set_ylabel(unit)
        right.spines["right"].set_visible(True)
    fig.legend(loc="outside upper center", ncols=len(runs))
    return fig


def main() -> None:
    """Read all inputs before replacing standalone comparison figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--output-dir", type=Path, default=TRAINING_DIR / "ablation_eval")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    runs = [load_run(TRAINING_DIR / name) for name in args.runs]
    human = load_human()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for path in out.iterdir():
        if path.is_file() and path.suffix.lower() in {".png", ".svg"}:
            path.unlink()
    write_reports(out, runs)

    def save(stem: str, fig: Figure) -> None:
        save_figure(fig, out / stem, dpi=args.dpi)

    with plt.rc_context(PUB_STYLE):
        save("01_cyclograms_compare", plot_cycles(runs, human, cyclogram, "Knee pitch (°)"))
        save(
            "02_ankle_waveforms_compare",
            plot_cycles(runs, human, ankle, "Unsupervised ankle pitch (°)"),
        )
        save("03_planar_covariation_compare", plot_cycles(runs, human, plane, ""))
        save("04_curriculum_vs_iter", plot_training(runs, VELOCITY))
        save("05_reward_norm_vs_iter", plot_training(runs, REWARD))
        for stem, key, ylabel in COORDINATION:
            save(stem, plot_metric(runs, HUMAN_SPEEDS, key, ylabel))
        for stem, key, ylabel in MECHANICS:
            save(stem, plot_metric(runs, SPEEDS_KPH, key, ylabel))
    print(out)


if __name__ == "__main__":
    main()
