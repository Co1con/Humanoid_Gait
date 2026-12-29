"""Plot TensorBoard scalars and write Markdown and JSON summaries for one run.

Example:
    python scripts/training/analyze_tfevents.py g1_sdephs/v1
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import SymLogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, ScalarEvent

BASE_DIR = Path(__file__).resolve().parents[2] / "outputs" / "training"
REWARD = "Episode_Reward/"
TERMINATION = "Episode_Termination/"
VELOCITY = "Curriculum/forward_velocity"
ERROR = "Metrics/base_velocity/error_vel_"
TIME = "Train/mean_reward/time"
BLUE = "#2266A5"
INK = "#21364C"
THRESHOLDS = {1.2: "#008275", 1.45: "#B06A08", 2.0: "#7955A3"}
TITLES = {
    "Train/mean_episode_length": "Mean episode length (steps)",
    VELOCITY: "Forward velocity (m/s)",
    REWARD + "track_lin_vel_xy": "Planar velocity tracking reward",
    REWARD + "track_ang_vel_z": "Yaw rate tracking reward",
    ERROR + "xy": "Planar velocity error (m/s)",
    ERROR + "yaw": "Yaw rate error (rad/s)",
    REWARD + "joint_vel": "Joint velocity",
    REWARD + "joint_acc": "Joint acceleration",
    REWARD + "dof_pos_limits": "Joint position limits",
    REWARD + "flat_orientation_l2": "Orientation deviation (L2)",
    TERMINATION + "time_out": "Time limit reached",
    "Loss/value": "Value loss",
    "Loss/surrogate": "Surrogate loss",
    "Loss/symmetry": "Symmetry loss",
    "Policy/mean_std": "Mean policy standard deviation",
    "Perf/total_fps": "Throughput (FPS)",
    "Perf/collection_time": "Collection time (s)",
    "Perf/learning_time": "Learning time (s)",
}

KINEMATIC = ("action_rate", "joint_vel", "joint_acc", "energy", "dof_pos_limits")
POSTURE = (
    "flat_orientation_l2",
    "base_height",
    "base_linear_velocity",
    "base_angular_velocity",
    "joint_deviation_arms",
    "joint_deviation_waists",
    "joint_deviation_legs",
    "undesired_contacts",
)


class Series(NamedTuple):
    """Scalar samples in iteration order."""

    steps: np.ndarray
    values: np.ndarray


class Stats(NamedTuple):
    """Unsmoothed statistics for a common iteration window."""

    mean: float
    std: float
    final: float


def parse_args() -> argparse.Namespace:
    """Parse and validate the run selection and plotting options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path", help="Training run relative to the base directory")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR, help="Training output root")
    parser.add_argument("--ema", type=float, default=0.95, help="EMA decay (default 0.95)")
    parser.add_argument("--dpi", type=int, default=200, help="PNG resolution (default 200)")
    args = parser.parse_args()
    if not 0 <= args.ema < 1:
        parser.error("--ema must be in [0, 1)")
    if args.dpi <= 0:
        parser.error("--dpi must be positive")

    relative = args.run_path.replace("\\", "/").lstrip("/").removeprefix("outputs/training/")
    base = args.base_dir.expanduser().resolve()
    args.run_dir = (base / relative).resolve()
    if not args.run_dir.is_relative_to(base):
        parser.error("run_path must be under the base directory")
    if not args.run_dir.is_dir():
        parser.error(f"Run directory does not exist: {args.run_dir}")
    args.files = sorted(p for p in args.run_dir.glob("events.out.tfevents.*") if p.is_file())
    if not args.files:
        parser.error(f"No events.out.tfevents.* files in {args.run_dir}")
    return args


def load_scalars(files: list[Path]) -> dict[str, Series]:
    """Merge files by step, using the latest write for overlapping iterations."""
    events: dict[str, list[ScalarEvent]] = defaultdict(list)
    for path in files:
        accumulator = EventAccumulator(
            str(path), size_guidance={"scalars": 0}, purge_orphaned_data=False
        ).Reload()
        for tag in accumulator.Tags()["scalars"]:
            events[tag].extend(accumulator.Scalars(tag))

    data = {}
    for tag, samples in events.items():
        samples.sort(key=lambda event: (event.step, event.wall_time))
        points = {event.step: event.value for event in samples}
        data[tag] = Series(np.fromiter(points, dtype=int), np.fromiter(points.values(), float))
    return data


def milestones(data: dict[str, Series]) -> dict[float, int]:
    """Find the first raw curriculum crossing of each target velocity."""
    reached = {}
    if VELOCITY in data:
        steps, values = data[VELOCITY]
        for threshold in THRESHOLDS:
            hits = np.flatnonzero(values >= threshold)
            if hits.size:
                reached[threshold] = int(steps[hits[0]])
    return reached


def ema(values: np.ndarray, decay: float) -> np.ndarray:
    """Compute a causal exponential moving average seeded with the first sample."""
    result = np.empty_like(values, dtype=float)
    result[0] = values[0]
    for i in range(1, len(values)):
        result[i] = decay * result[i - 1] + (1 - decay) * values[i]
    return result


def plot_metric(
    ax: Axes, tag: str, series: Series, reached: dict[float, int], decay: float
) -> None:
    """Overlay a raw scalar, its EMA and the curriculum milestones."""
    steps, values = series
    ax.plot(steps, values, color=BLUE, alpha=0.18, lw=0.75)
    ax.plot(steps, ema(values, decay), color=BLUE, lw=1.55, marker="o" if len(steps) == 1 else None)
    for target, step in reached.items():
        ax.axvline(step, color=THRESHOLDS[target], ls="--", lw=0.9, alpha=0.6)
    title = TITLES.get(tag, tag.split("/")[-1].replace("_", " ").capitalize())
    ax.set_title(title, loc="left")
    ax.set_xlabel("Iteration")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.ticklabel_format(axis="y", useOffset=False, scilimits=(-3, 5))
    ax.margins(x=0.015, y=0.08)


def save(fig: Figure, path: Path, dpi: int) -> None:
    """Save a single plot and release its canvas."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {path}")


def plot_series(
    path: Path,
    title: str,
    groups: dict[str, list[str]],
    data: dict[str, Series],
    reached: dict[float, int],
    decay: float,
    dpi: int,
) -> None:
    """Draw small multiples with independent y scales and a common iteration axis."""
    groups = {name: [tag for tag in tags if tag in data] for name, tags in groups.items()}
    groups = {name: tags for name, tags in groups.items() if tags}
    columns = 3 if any(groups.keys()) else 2
    heights = []
    for name, tags in groups.items():
        if name:
            heights.append(0.09)
        heights.extend([1] * math.ceil(len(tags) / columns))

    height = 1.1 + 2.65 * max(1, sum(heights)) + 0.35 * sum(bool(name) for name in groups)
    fig = plt.figure(figsize=(11.6, height))
    fig.text(0.02, 1 - 0.12 / height, title, fontsize=16, weight="bold", va="top")
    if not groups:
        fig.text(0.5, 0.5, "No matching scalars logged", ha="center")
        save(fig, path, dpi)
        return

    keys = [
        Line2D([], [], color=BLUE, alpha=0.28, lw=2, label="Raw"),
        Line2D([], [], color=BLUE, lw=1.7, label=f"EMA ({decay:g})"),
    ]
    for target, step in reached.items():
        keys.append(
            Line2D(
                [], [], color=THRESHOLDS[target], ls="--", lw=1.2, label=f"{target} m/s at {step:,}"
            )
        )
    fig.legend(
        handles=keys,
        loc="upper left",
        bbox_to_anchor=(0.01, 1 - 0.43 / height),
        frameon=False,
        ncol=len(keys),
        fontsize=9,
    )

    grid = fig.add_gridspec(len(heights), 6, height_ratios=heights)
    row = 0
    first = None
    for name, tags in groups.items():
        if name:
            heading = fig.add_subplot(grid[row, :])
            heading.set_axis_off()
            heading.text(0, 0.5, name, weight="bold", fontsize=12, va="center", color=BLUE)
            row += 1
        while tags:
            # Put a lone overview panel above the paired detail panels.
            count = 1 if columns == 2 and len(tags) % 2 else min(columns, len(tags))
            width = 6 // count
            for col, tag in enumerate(tags[:count]):
                ax = fig.add_subplot(grid[row, col * width : (col + 1) * width], sharex=first)
                if first is None:
                    first = ax
                plot_metric(ax, tag, data[tag], reached, decay)
            tags = tags[count:]
            row += 1
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.79 / height), h_pad=1.15, w_pad=1.8)
    save(fig, path, dpi)


def plot_breakdown(path: Path, data: dict[str, Series], stats: dict[str, Stats], dpi: int) -> None:
    """Show signed contributions by iteration with tail means beside each term."""
    rewards = sorted((s.mean, tag) for tag, s in stats.items() if tag.startswith(REWARD))
    fig, ax = plt.subplots(figsize=(11.6, max(3, 1.5 + 0.37 * len(rewards))))
    ax.set_title("Reward contributions (mean over final 5% in parentheses)", loc="left")
    if rewards:
        first = min(data[tag].steps[0] for _, tag in rewards)
        last = max(data[tag].steps[-1] for _, tag in rewards)
        values = np.full((len(rewards), last - first + 1), np.nan)
        for i, (_, tag) in enumerate(rewards):
            steps, samples = data[tag]
            values[i, steps - first] = samples
        limit = np.nanmax(np.abs(values))
        ax.grid(False)
        image = ax.imshow(
            values,
            aspect="auto",
            origin="lower",
            cmap="RdBu",
            interpolation="nearest",
            norm=SymLogNorm(0.01, vmin=-limit, vmax=limit),
            extent=(first - 0.5, last + 0.5, -0.5, len(rewards) - 0.5),
        )
        labels = [f"{tag.removeprefix(REWARD)} ({mean:.3g})" for mean, tag in rewards]
        ax.set_yticks(range(len(rewards)), labels)
        ax.set_xlabel("Iteration")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.colorbar(image, ax=ax, label="Reward")
    else:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No reward terms logged in this window", ha="center")
    fig.tight_layout()
    save(fig, path, dpi)


def diagnostics(data: dict[str, Series], stats: dict[str, Stats], start: int) -> list[str]:
    """Describe late training using only available measurements."""
    notes = []
    for tag in (TERMINATION + "time_out", TERMINATION + "timeout"):
        if tag in stats:
            notes.append(
                f"Episodes reached the time limit at a mean rate of {stats[tag].mean:.2%}."
            )
            break
    if ERROR + "xy" in stats and ERROR + "yaw" in stats:
        xy = stats[ERROR + "xy"].mean
        yaw = stats[ERROR + "yaw"].mean
        notes.append(
            f"Mean planar velocity error was {xy:.4g} m/s and yaw error was {yaw:.4g} rad/s."
        )
    linear, angular = REWARD + "track_lin_vel_xy", REWARD + "track_ang_vel_z"
    if linear in stats and angular in stats:
        gap = stats[linear].mean - stats[angular].mean
        notes.append(f"The mean weighted tracking reward gap (planar minus yaw) was {gap:+.4g}.")
    penalties = sorted(
        (s.mean, tag.removeprefix(REWARD))
        for tag, s in stats.items()
        if tag.startswith(REWARD) and s.mean < 0
    )
    if penalties:
        terms = ", ".join(f"`{term}` ({value:.4g})" for value, term in penalties[:3])
        notes.append(f"The largest mean penalties were {terms}.")
    policy = "Policy/mean_std"
    if policy in stats:
        steps, values = data[policy]
        tail = values[steps >= start]
        notes.append(
            f"Policy standard deviation changed from {tail[0]:.4g} to {tail[-1]:.4g} "
            f"within the window (spread {stats[policy].std:.3g})."
        )
    return notes


def write_summary(
    path: Path,
    data: dict[str, Series],
    stats: dict[str, Stats],
    reached: dict[float, int],
    iterations: int,
    start: int,
    duration: str,
) -> None:
    """Write run metadata, curriculum progress and unsmoothed scalar statistics."""
    lines = [
        "# Training summary",
        "",
        f"- Run directory `{path.parent.parent}`",
        f"- Total iterations {iterations:,}",
    ]
    if duration:
        lines.append(f"- Training duration {duration}")
    if "Perf/total_fps" in data:
        lines.append(f"- Mean FPS {data['Perf/total_fps'].values.mean():,.1f}")
    lines.extend(["", "## Curriculum milestones", ""])
    if VELOCITY in data:
        lines.extend(["| Forward velocity (m/s) | First iteration |", "| ---: | ---: |"])
        for target in THRESHOLDS:
            step = reached.get(target, "Not reached")
            lines.append(f"| {target} | {step} |")
    else:
        lines.append("Forward velocity was not logged.")

    notes = diagnostics(data, stats, start)
    if notes:
        lines.extend(["", "## Diagnostics over the last 5% of iterations", ""])
        lines.extend(f"- {note}" for note in notes)
    lines.extend(
        [
            "",
            "## Statistics over the last 5% of iterations",
            "",
            f"Raw samples from iteration {start:,} onward, using population standard deviations.",
            "",
            "| Scalar | Mean ± std | Final |",
            "| :--- | ---: | ---: |",
        ]
    )
    for tag in sorted(data, key=lambda name: (name.startswith(REWARD), name)):
        if tag in stats:
            s = stats[tag]
            lines.append(f"| `{tag}` | {s.mean:.5g} ± {s.std:.4g} | {s.final:.5g} |")
        else:
            lines.append(f"| `{tag}` | — | — |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {path}")


def sustained_reward_iter(reward: Series, tail_mean: float) -> int | None:
    """Find the first of 50 consecutive qualifying trailing 50-iteration means."""
    steps, values = reward
    if len(steps) < 99:
        return None
    window = np.ones(50, dtype=int)
    means = np.convolve(values, window, mode="valid") / 50
    counts = np.convolve(means >= 0.9 * tail_mean, window, mode="valid")
    # The 50 overlapping windows must span exactly 99 logged iterations.
    hits = np.flatnonzero((counts == 50) & (steps[98:] - steps[:-98] == 98))
    return int(steps[hits[0] + 49]) if hits.size else None


def write_metrics_json(
    path: Path,
    run_name: str,
    data: dict[str, Series],
    stats: dict[str, Stats],
    reached: dict[float, int],
    iterations: int,
    duration_h: float | None,
) -> None:
    """Export unsmoothed tail statistics and training progress for one run."""
    task = run_name.split("/")[0]
    labels = {"g1_heuristic": "AirTime-RL", "g1_dwl": "Clock-RL"}
    reward = "Train/mean_reward"
    fps = "Perf/total_fps"
    metrics = {
        "run_name": run_name,
        "label": "SD-EPHS-RL" if task.startswith("g1_sdephs") else labels.get(task, task),
        "iterations": iterations,
        "duration_h": duration_h,
        "mean_fps": data[fps].values.mean() if fps in data else None,
        "milestones": reached,
        "sustained_90pct_reward_iter": (
            sustained_reward_iter(data[reward], stats[reward].mean) if reward in stats else None
        ),
        "tail_stats": {tag: s._asdict() for tag, s in stats.items()},
    }
    path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    """Analyze one local run without importing the training environment."""
    args = parse_args()
    scalars = load_scalars(args.files)
    data = {tag: series for tag, series in scalars.items() if not tag.endswith("/time")}
    if not data:
        raise SystemExit(f"No iteration scalars found in {args.run_dir}")
    first = min(series.steps[0] for series in data.values())
    last = max(series.steps[-1] for series in data.values())
    iterations = int(last - first + 1)
    start = int(last) + 1 - math.ceil(iterations * 0.05)
    stats = {}
    for tag, (steps, values) in data.items():
        tail = values[steps >= start]
        if tail.size:
            stats[tag] = Stats(tail.mean(), tail.std(), tail[-1])
    reached = milestones(data)
    # The training logger writes reward against elapsed seconds in this companion tag.
    duration_h = scalars[TIME].steps[-1] / 3600 if TIME in scalars else None
    duration = f"{duration_h:.2f} h" if duration_h is not None else ""

    out = args.run_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.labelsize": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#B9C7D2",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": "#E3EAF0",
            "grid.linewidth": 0.7,
            "xtick.color": "#465B70",
            "ytick.color": "#465B70",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    def plot(filename: str, title: str, tags: list[str]) -> None:
        plot_series(out / filename, title, {"": tags}, data, reached, args.ema, args.dpi)

    plot(
        "01_reward_and_episode_length.png",
        "Reward and episode length" + (f"   ·   {duration} elapsed" if duration else ""),
        ["Train/mean_reward", "Train/mean_episode_length"],
    )
    plot(
        "02_curriculum_and_velocity.png",
        "Curriculum and velocity tracking",
        [
            VELOCITY,
            REWARD + "track_lin_vel_xy",
            REWARD + "track_ang_vel_z",
            ERROR + "xy",
            ERROR + "yaw",
        ],
    )
    plot(
        "03_gait_and_planner.png",
        "Gait and planner tracking",
        [
            REWARD + term
            for term in (
                "planner_tracking",
                "feet_air_time",
                "periodic_foot_contact",
                "periodic_swing_height",
                "feet_clearance",
                "feet_slide",
                "shoulder_hip_coordination",
            )
            if REWARD + term in data
        ],
    )
    plot(
        "04_terminations.png",
        "Episode terminations",
        sorted(
            (tag for tag in data if tag.startswith(TERMINATION)),
            key=lambda tag: (tag != TERMINATION + "time_out", tag),
        ),
    )
    plot(
        "05_ppo_diagnostics.png",
        "PPO diagnostics",
        [
            "Loss/value",
            "Loss/surrogate",
            "Loss/entropy",
            "Policy/mean_std",
            "Loss/learning_rate",
            "Loss/symmetry",
        ],
    )
    plot_series(
        out / "06_penalties_and_regularization.png",
        "Penalties and regularization",
        {
            "Kinematics and actions": [REWARD + term for term in KINEMATIC],
            "Posture and deviations": [REWARD + term for term in POSTURE],
        },
        data,
        reached,
        args.ema,
        args.dpi,
    )
    plot_breakdown(out / "07_reward_breakdown.png", data, stats, args.dpi)
    plot(
        "08_system_performance.png",
        "System performance",
        ["Perf/total_fps", "Perf/collection_time", "Perf/learning_time"],
    )
    write_summary(out / "training_summary.md", data, stats, reached, iterations, start, duration)
    run_name = args.run_dir.relative_to(args.base_dir.expanduser().resolve()).as_posix()
    write_metrics_json(
        out / "train_metrics.json", run_name, data, stats, reached, iterations, duration_h
    )


if __name__ == "__main__":
    main()
