"""Compare steady-state G1 rollouts with 12-subject flat-ground MoCap cycles."""

import argparse
import struct
import sys
from collections import defaultdict
from itertools import pairwise
from math import ceil
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
from tensorboard.compat.proto.event_pb2 import Event

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis.data import RESAMPLE_POINTS, extract_trial_cycles
from src.config import PROCESSED_DATA_DIR, discover_locomotion_trials, write_json
from src.deploy.mujoco_sim import (
    CONTACT_THRESHOLD_N,
    TRAINING_DIR,
    G1MujocoDeployer,
    resolve_run_dir,
)
from src.plotting import (
    BLUE,
    GREEN,
    ORANGE,
    PUB_STYLE,
    PURPLE,
    SKY,
    YELLOW,
    save_figure,
)

SPEEDS = (3, 4, 5, 6, 7)
STARTS = np.arange(4, 77, 18)
HOLD_S = 16
WINDOW_S = 12
PHASE = np.arange(RESAMPLE_POINTS) / RESAMPLE_POINTS
HUMAN = "#222222"
METHODS = {
    "heuristic": ("Heuristic", BLUE),
    "dwl": ("DWL", YELLOW),
    "sdephs": ("SD-EPHS", ORANGE),
}
Metrics = dict[str, float]
CURRICULUM = "Curriculum/forward_velocity"
MEAN_REWARD = "Train/mean_reward"
TRACKING = "Episode_Reward/track_lin_vel_xy"
SMOOTH_WINDOW = 50
SUSTAIN_STEPS = 50


class Reference(NamedTuple):
    """Subject-weighted sagittal waveforms and leave-one-subject-out errors."""

    human_mean: np.ndarray
    human_std: np.ndarray
    loso: Metrics


class Run(NamedTuple):
    """A policy's display settings, steady metrics and mean sagittal cycles."""

    path: str
    label: str
    color: str
    metrics: dict[int, Metrics]
    portraits: dict[int, np.ndarray]


def rms(values: np.ndarray) -> float:
    """Return the root mean square across all samples and channels."""
    return float(np.sqrt(np.mean(np.square(values))))


def resemblance(cycles: np.ndarray, target: np.ndarray) -> Metrics:
    """Average waveform RMSEs and pool bidirectional nearest-point errors."""
    error = cycles - target
    hip_knee = np.sqrt(np.mean(error[:, :, :2] ** 2, axis=(1, 2)))
    ankle = np.sqrt(np.mean(error[:, :, 2] ** 2, axis=1))
    nearest_sq = []
    for cycle in cycles:
        distances = cdist(cycle[:, :2], target[:, :2], "sqeuclidean")
        nearest_sq.extend((distances.min(axis=0), distances.min(axis=1)))
    return {
        "hip_knee_rmse_deg": float(hip_knee.mean()),
        "phase_chamfer_deg": float(np.sqrt(np.mean(nearest_sq))),
        "ankle_rmse_deg": float(ankle.mean()),
    }


def mean_metrics(rows: list[Metrics]) -> Metrics:
    """Average equally weighted observations of each metric."""
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def load_human_reference() -> dict[int, Reference]:
    """Average RHS-aligned right-leg cycles within subjects before pooling."""
    grouped = {speed: defaultdict(list) for speed in SPEEDS}
    for trial in discover_locomotion_trials(exclude_corrupted=True):
        if trial.grade != 0 or trial.speed_kph not in SPEEDS:
            continue
        data = extract_trial_cycles(
            mat_path=trial.mat_path,
            csv_path=PROCESSED_DATA_DIR / trial.subject / trial.csv_name,
            grade=trial.grade,
        )
        right = np.rad2deg(data.cycles_q[:, :, [6, 9, 10]])
        grouped[trial.speed_kph][trial.subject].append(right)

    references = {}
    for speed, subjects in grouped.items():
        if len(subjects) != 12:
            raise ValueError(f"{speed} km/h: expected 12 subjects, got {len(subjects)}")
        curves = np.stack([np.concatenate(parts).mean(axis=0) for parts in subjects.values()])
        total = curves.sum(axis=0)
        loso = [resemblance(curve[None], (total - curve) / (len(curves) - 1)) for curve in curves]
        references[speed] = Reference(curves.mean(axis=0), curves.std(axis=0), mean_metrics(loso))
    return references


def rollout(sim: G1MujocoDeployer) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run one seamless schedule and retain the initial pose for interpolation."""
    knots = np.column_stack((STARTS, STARTS + HOLD_S)).ravel()
    speeds = np.repeat(np.asarray(SPEEDS) / 3.6, 2)
    ticks = np.arange(round(knots[-1] / sim.control_dt))
    commands = np.interp(ticks * sim.control_dt, np.r_[0, knots], np.r_[0, speeds])
    angles = [sim.sagittal_leg_angles()]
    chunks = defaultdict(list)
    for vx in commands:
        sim.command = sim.command_handler.clip_command(vx, 0.0, 0.0)
        samples = sim.step(record_substeps=True)
        if sim.fallen:
            raise RuntimeError(f"{sim.run_dir}: fell at {sim.data.time:.3f} s")
        angles.append(sim.sagittal_leg_angles())
        for key, values in samples.items():
            chunks[key].append(values)
    return np.rad2deg(angles), {key: np.concatenate(parts) for key, parts in chunks.items()}


def debounced_contact(force: np.ndarray, dt: float) -> np.ndarray:
    """Backdate each confirmed stance or swing to its first threshold crossing."""
    raw = force > CONTACT_THRESHOLD_N
    edges = np.flatnonzero(np.diff(raw)) + 1
    contact = np.empty_like(raw)
    state = False
    for start, end in pairwise(np.r_[0, edges, len(raw)]):
        if (end - start) * dt >= 0.040:
            state = raw[start]
        contact[start:end] = state
    return contact


def gait_metrics(
    forces: np.ndarray,
    contact: np.ndarray,
    angles: CubicSpline,
    window: slice,
    reference: Reference,
) -> tuple[Metrics, np.ndarray]:
    """Interpolate at 400 Hz event indices and exclude truncated strides and stances."""
    flight = ~contact.any(axis=1)
    cycles, duties, flights, peaks = [], [], [], []
    for leg in range(2):
        stance = contact[:, leg]
        changes = np.diff(stance.astype(int), prepend=0)
        touchdowns = np.flatnonzero(changes == 1)
        touchdowns = touchdowns[(touchdowns >= window.start) & (touchdowns < window.stop)]
        if len(touchdowns) < 2:
            raise ValueError(f"Leg {leg}: no complete stride in {window}")
        complete = slice(touchdowns[0], touchdowns[-1])
        duties.append(stance[complete].mean())
        flights.append(flight[complete].mean())
        for start, end in pairwise(touchdowns):
            # Physics sample i is timestamped at the end of substep i + 1.
            query = start + 1 + PHASE * (end - start)
            cycles.append(angles(query)[:, 3 * leg : 3 * leg + 3])
        toe_offs = np.flatnonzero(changes == -1)
        for start in touchdowns:
            index = np.searchsorted(toe_offs, start)
            if index < len(toe_offs) and toe_offs[index] < window.stop:
                peaks.append(forces[start : toe_offs[index], leg].max())

    pooled = np.stack(cycles)
    metrics = resemblance(pooled, reference.human_mean)
    metrics.update(
        duty_pct=float(100 * np.mean(duties)),
        flight_pct=float(100 * np.mean(flights)),
        peak_grf_n=float(np.mean(peaks)),
    )
    return metrics, pooled.mean(axis=0)


def evaluate(path: str, label: str, color: str, human: dict[int, Reference]) -> Run:
    """Compute cycle metrics and full-window energetics at five matched speeds."""
    sim = G1MujocoDeployer(path)
    dt = sim.model.opt.timestep
    mass = sim.total_mass
    weight = mass * -sim.model.opt.gravity[2]
    poses, samples = rollout(sim)
    angles = CubicSpline(np.arange(len(poses)) * sim.control_decimation, poses)
    forces = np.column_stack((samples["fz_left"], samples["fz_right"]))
    contact = np.column_stack([debounced_contact(force, dt) for force in forces.T])
    metrics, portraits = {}, {}
    for speed, end in zip(SPEEDS, STARTS + HOLD_S, strict=True):
        window = slice(round((end - WINDOW_S) / dt), round(end / dt))
        row, portraits[speed] = gait_metrics(forces, contact, angles, window, human[speed])
        vx = samples["vx_raw"][window]
        displacement = vx.sum() * dt
        if displacement <= 0:
            raise ValueError(f"{label} at {speed} km/h: nonpositive forward displacement")
        work = samples["pos_power"][window].sum() * dt
        power = work / WINDOW_S
        row.update(
            peak_grf_bw=float(row["peak_grf_n"] / weight),
            cot_pos=float(work / (weight * displacement)),
            power_pos_w=float(power),
            power_pos_w_per_kg=float(power / mass),
            torque_rms_nm=float(np.sqrt(samples["tau_sq_mean"][window].mean())),
            vx_rmse_mps=rms(vx - speed / 3.6),
        )
        metrics[speed] = row
    return Run(path, label, color, metrics, portraits)


def write_reports(output: Path, runs: list[Run], human: dict[int, Reference]) -> None:
    """Write per-speed scores and equally weighted five-speed means."""
    loso = {speed: ref.loso for speed, ref in human.items()}
    scores = {run.label: run.metrics for run in runs}
    scores["Human LOSO"] = loso
    means = {label: mean_metrics(list(rows.values())) for label, rows in scores.items()}
    write_json(
        output / "ablation_metrics.json",
        {
            "human_loso": {"by_speed_kph": loso, "mean": means["Human LOSO"]},
            "runs": {
                run.label: {
                    "path": run.path,
                    "by_speed_kph": run.metrics,
                    "mean": means[run.label],
                }
                for run in runs
            },
        },
    )
    lines = [
        "# Steady-state MuJoCo ablation",
        "",
        "Each row covers the final 12 s of a 16 s plateau. Means weight all five speeds equally.",
        "Human LOSO compares each subject's mean cycle with the mean of the other 11 subjects.",
        "",
        "## Human resemblance",
        "",
        "| km/h | Method | Hip–knee RMSE (°) | Chamfer RMSE (°) | Ankle RMSE (°) |",
        "|---:|:---|---:|---:|---:|",
    ]
    for speed in (*SPEEDS, "Mean"):
        for label, rows in scores.items():
            row = means[label] if speed == "Mean" else rows[speed]
            lines.append(
                f"| {speed} | {label} | {row['hip_knee_rmse_deg']:.2f} | "
                f"{row['phase_chamfer_deg']:.2f} | {row['ankle_rmse_deg']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Biomechanics and energy",
            "",
            (
                "| km/h | Method | Duty (%) | Flight (%) | Peak (BW) | Peak (N) | CoT+ | "
                "P+ (W) | P+ (W/kg) | Torque RMS (Nm) | Speed RMSE (m/s) |"
            ),
            "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for speed in (*SPEEDS, "Mean"):
        for run in runs:
            row = means[run.label] if speed == "Mean" else run.metrics[speed]
            lines.append(
                f"| {speed} | {run.label} | {row['duty_pct']:.2f} | {row['flight_pct']:.2f} | "
                f"{row['peak_grf_bw']:.2f} | {row['peak_grf_n']:.1f} | {row['cot_pos']:.3f} | "
                f"{row['power_pos_w']:.1f} | {row['power_pos_w_per_kg']:.2f} | "
                f"{row['torque_rms_nm']:.2f} | {row['vx_rmse_mps']:.3f} |"
            )
    (output / "ablation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def training_history(path: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Merge TensorBoard files by iteration, retaining the latest overlapping write."""
    directory = resolve_run_dir(path)
    events = {tag: {} for tag in (CURRICULUM, MEAN_REWARD, TRACKING)}
    tags = tuple(tag.encode() for tag in events)
    for file in sorted(directory.glob("events.out.tfevents.*")):
        # Scan TFRecord frames in memory so unrelated summaries need no protobuf decoding.
        data = file.read_bytes()
        offset = 0
        while offset + 16 <= len(data):
            (size,) = struct.unpack_from("<Q", data, offset)
            start = offset + 12  # uint64 length and uint32 length CRC
            offset = start + size + 4  # payload and uint32 data CRC
            if offset > len(data):
                break  # The writer may still be appending the last record.
            record = data[start : start + size]
            if not any(tag in record for tag in tags):
                continue
            event = Event.FromString(record)
            for value in event.summary.value:
                if value.tag not in events or not value.HasField("simple_value"):
                    continue
                latest = events[value.tag]
                if event.step not in latest or event.wall_time >= latest[event.step][0]:
                    latest[event.step] = (event.wall_time, value.simple_value)

    history = {}
    for tag, latest in events.items():
        if not latest:
            raise ValueError(f"No {tag} events in {directory}")
        steps = np.array(sorted(latest))
        times, values = np.array([latest[step] for step in steps]).T
        history[tag] = steps, (times - times[0]) / 3600, values
    return history


def single_plot(xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    """Create a standalone plot with room above the axes for its legend."""
    fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(True)
    return fig, ax


def plot_reward(
    ax: Axes, steps: np.ndarray, values: np.ndarray, label: str, color: str
) -> np.ndarray:
    """Overlay a trailing mean, using the available samples during warm-up."""
    end = np.arange(1, len(values) + 1)
    start = np.maximum(0, end - SMOOTH_WINDOW)
    total = np.r_[0.0, values.cumsum()]
    smooth = (total[end] - total[start]) / (end - start)
    ax.plot(steps, values, color=color, alpha=0.22, lw=1.0, zorder=1)
    ax.plot(steps, smooth, color=color, label=label, lw=2.0)
    return smooth


def plot_training(settings: list[tuple[str, str, str]]) -> dict[str, Figure]:
    """Plot both curriculum time bases and rewards from one read per run."""
    iterations, by_step = single_plot(
        "Training iteration", "Curriculum forward velocity (m/s)"
    )
    elapsed, by_time = single_plot(
        "Elapsed wall-clock time (h)", "Curriculum forward velocity (m/s)"
    )
    for ax in (by_step, by_time):
        ax.axhline(2.0, ls="--", color="0.45", lw=1.4)
    normalized, by_reward = single_plot("Training iteration", "Normalized mean reward")
    tracking, by_tracking = single_plot("Training iteration", "Planar velocity tracking reward")
    by_reward.set_ylim(0, 1.1)
    by_reward.axhline(0.90, ls="--", color="0.45", lw=1.2)
    for path, label, color in settings:
        history = training_history(path)
        steps, hours, speed = history[CURRICULUM]
        reached = np.flatnonzero(speed >= 2.0)
        for ax, x in ((by_step, steps), (by_time, hours)):
            ax.plot(x, speed, color=color, label=label)
            if reached.size:
                i = reached[0]
                ax.scatter(
                    x[i], speed[i], s=55, color=color, edgecolor="white", zorder=4
                )

        steps, _, reward = history[MEAN_REWARD]
        steady = reward[-ceil(0.05 * len(reward)) :].mean()
        if not np.isfinite(steady) or steady <= 0:
            raise ValueError(f"{path}: expected positive steady reward, got {steady}")
        smooth = plot_reward(by_reward, steps, reward / steady, label, color)
        if len(steps) >= SUSTAIN_STEPS:
            windows = np.lib.stride_tricks.sliding_window_view(smooth >= 0.90, SUSTAIN_STEPS)
            consecutive = steps[SUSTAIN_STEPS - 1 :] - steps[: len(windows)] == SUSTAIN_STEPS - 1
            sustained = np.flatnonzero(windows.all(axis=1) & consecutive)
            if sustained.size:
                i = sustained[0]
                by_reward.scatter(steps[i], smooth[i], s=48, color=color, edgecolor="white", zorder=4)

        steps, _, velocity_reward = history[TRACKING]
        plot_reward(by_tracking, steps, velocity_reward, label, color)
    target = Line2D([], [], color="0.45", ls="--", marker="o", label="First 2.0 m/s")
    for fig, ax in ((iterations, by_step), (elapsed, by_time)):
        handles, _ = ax.get_legend_handles_labels()
        fig.legend(handles=[*handles, target], loc="outside upper center", ncols=3)
    threshold = Line2D([], [], color="0.45", ls="--", marker="o", label="Sustained 90%")
    handles, _ = by_reward.get_legend_handles_labels()
    normalized.legend(handles=[*handles, threshold], loc="outside upper center", ncols=3)
    tracking.legend(loc="outside upper center", ncols=3)
    return {
        "01_training_vs_iterations": iterations,
        "02_training_vs_time": elapsed,
        "12_reward_convergence_normalized": normalized,
        "13_velocity_tracking_reward": tracking,
    }


def plot_portrait(ax: Axes, speed: int, ref: Reference, runs: list[Run]) -> None:
    """Draw closed hip–knee paths with the human SD band along the curve normal."""
    mean = ref.human_mean[:, :2]
    tangent = np.roll(mean, -1, axis=0) - np.roll(mean, 1, axis=0)
    normal = tangent[:, ::-1] * [-1, 1]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    offset = normal * np.linalg.norm(
        normal * ref.human_std[:, :2], axis=1, keepdims=True
    )
    outer, inner = mean + offset, mean - offset
    strips = np.stack(
        (outer, np.roll(outer, -1, 0), np.roll(inner, -1, 0), inner), axis=1
    )
    ax.add_collection(
        PolyCollection(strips, facecolors="0.85", edgecolors="none", antialiased=False)
    )
    ax.plot(*np.vstack((mean, mean[0])).T, color=HUMAN, label="Human mean ± 1 SD")
    for run in runs:
        curve = run.portraits[speed][:, :2]
        ax.plot(*np.vstack((curve, curve[0])).T, color=run.color, label=run.label)
    ax.set(title=f"{speed} km/h", xlabel="Hip pitch (°)", aspect="equal")


def plot_portraits(runs: list[Run], human: dict[int, Reference]) -> Figure:
    """Use common angle scales across the three representative speeds."""
    fig, axes = plt.subplots(
        1, 3, figsize=(11.4, 3.9), sharex=True, sharey=True, layout="constrained"
    )
    for ax, speed in zip(axes, (3, 5, 7), strict=True):
        plot_portrait(ax, speed, human[speed], runs)
        ax.grid(True)
    axes[0].set_ylabel("Knee pitch (°)")
    handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles=handles, loc="outside upper center", ncols=5)
    return fig


def plot_metric(
    runs: list[Run], human: dict[int, Reference], key: str, ylabel: str
) -> Figure:
    """Plot one matched-speed metric with its reference or force scale if applicable."""
    fig, ax = single_plot("Speed (km/h)", ylabel)
    ax.set_xticks(SPEEDS)
    for run in runs:
        values = [run.metrics[s][key] for s in SPEEDS]
        ax.plot(SPEEDS, values, "o-", ms=5, color=run.color, label=run.label)
    if key in human[SPEEDS[0]].loso:
        loso = [human[s].loso[key] for s in SPEEDS]
        ax.plot(SPEEDS, loso, "--", color="0.45", label="Human LOSO")
    if key == "peak_grf_bw":
        first = runs[0].metrics[SPEEDS[0]]
        weight = first["peak_grf_n"] / first["peak_grf_bw"]
        right = ax.secondary_yaxis(
            "right", functions=(lambda x: x * weight, lambda y: y / weight)
        )
        right.set_ylabel("Peak vertical GRF (N)")
        right.spines["right"].set_visible(True)
    fig.legend(loc="outside upper center", ncols=3)
    return fig


def main() -> None:
    """Evaluate exported policies and save summary tables and publication figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", nargs="+", default=["g1_heuristic", "g1_sdephs_w05_sgm005"]
    )
    parser.add_argument("--labels", nargs="+")
    parser.add_argument(
        "--output-dir", type=Path, default=TRAINING_DIR / "ablation_eval"
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--training-plots-only",
        action="store_true",
        help="Regenerate figures 01, 02, 12 and 13 from TensorBoard without MuJoCo rollouts.",
    )
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        parser.error("--labels must match --runs in length")
    if args.dpi <= 0:
        parser.error("--dpi must be positive")

    settings = []
    used = set()
    palette = (GREEN, PURPLE, SKY, BLUE, YELLOW, ORANGE)
    for i, path in enumerate(args.runs):
        task = (
            resolve_run_dir(path).relative_to(TRAINING_DIR).parts[0].removeprefix("g1_")
        )
        name, color = METHODS.get(
            task.split("_")[0], (task.replace("_", " ").title(), GREEN)
        )
        label = args.labels[i] if args.labels else name
        if not args.labels and label in used:
            label = f"{name} ({i + 1})"
        if label in used or label == "Human LOSO":
            parser.error("Use unique method labels distinct from Human LOSO")
        if any(item[2] == color for item in settings):
            color = next(
                (c for c in palette if all(item[2] != c for item in settings)), color
            )
        settings.append((path, label, color))
        used.add(label)

    output = args.output_dir
    with mpl.rc_context(PUB_STYLE):
        for stem, fig in plot_training(settings).items():
            save_figure(fig, output / stem, dpi=args.dpi)
        if args.training_plots_only:
            return

        human = load_human_reference()
        runs = [evaluate(*setting, human) for setting in settings]
        write_reports(output, runs, human)
        save_figure(
            plot_portraits(runs, human),
            output / "03_hip_knee_phase_portraits",
            dpi=args.dpi,
        )
        metrics = [
            ("04_hip_knee_rmse", "hip_knee_rmse_deg", "Hip–knee waveform RMSE (°)"),
            ("05_phase_chamfer_rmse", "phase_chamfer_deg", "2D Chamfer RMSE (°)"),
            ("06_ankle_rmse", "ankle_rmse_deg", "Unsupervised ankle-pitch RMSE (°)"),
            ("07_positive_cot", "cot_pos", "Positive mechanical CoT"),
            ("08_positive_power", "power_pos_w", "Mean positive mechanical power (W)"),
            ("09_torque_rms", "torque_rms_nm", "Joint torque RMS (Nm)"),
            ("10_peak_vertical_grf", "peak_grf_bw", "Peak vertical GRF (BW)"),
            ("11_velocity_rmse", "vx_rmse_mps", "Forward velocity tracking RMSE (m/s)"),
        ]
        for stem, key, ylabel in metrics:
            save_figure(
                plot_metric(runs, human, key, ylabel), output / stem, dpi=args.dpi
            )


if __name__ == "__main__":
    main()
