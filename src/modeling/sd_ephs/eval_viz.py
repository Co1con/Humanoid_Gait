"""Per-condition SD-EPHS diagnostics, publication figures and headless H.264 video."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.path import Path as Polygon
from scipy.spatial import cKDTree
from torch import Tensor

from src.config import ensure_dir, write_json
from src.plotting import BLUE, INK, ORANGE, PUB_STYLE, TEAL, save_figure

from .data import GaitData, ReferenceOrbit
from .model import (
    ConditionPrior,
    DiffusionScoreTeacher,
    EnergyShapedPHSStudent,
    PCAEllipseSkeleton,
)


def _closed(points: np.ndarray) -> np.ndarray:
    return np.vstack((points, points[0]))


def _panels(count: int) -> tuple[Figure, list]:
    columns = min(count, 3)
    rows = math.ceil(count / columns)
    figure = Figure(figsize=(5.1 * columns, 4.65 * rows), layout="constrained")
    axes = [figure.add_subplot(rows, columns, index + 1) for index in range(count)]
    return figure, axes


def _label_plane(axis, speed: int) -> None:
    gait = "Run" if speed >= 6 else "Walk"
    axis.set(title=f"{gait} · {speed} km/h", xlabel="Left hip pitch (°)", ylabel="Left knee (°)")
    axis.set_aspect("equal", adjustable="box")


def _save_figure(figure: Figure, output_dir: Path, name: str) -> None:
    save_figure(figure, output_dir / name)


def _report(metrics: dict, labels: dict, output_dir: Path, stage: str) -> None:
    path = output_dir / f"{stage}_metrics.json"
    write_json(path, metrics)
    figure = Figure(figsize=(4.1 * len(labels), 3.5), layout="constrained")
    speeds = list(metrics)
    for index, (key, label) in enumerate(labels.items(), start=1):
        axis = figure.add_subplot(1, len(labels), index)
        values = [metrics[speed][key] for speed in speeds]
        if len(speeds) == 1 and values[0] is not None:
            bars = axis.bar(speeds, values, color=BLUE, width=0.45)
            axis.bar_label(bars, fmt="%.3g", padding=3)
            axis.set_xlim(speeds[0] - 0.8, speeds[0] + 0.8)
            axis.margins(y=0.18)
        else:
            axis.plot(speeds, values, "o-", color=BLUE, linewidth=2)
        axis.set(xticks=speeds, xlabel="Speed (km/h)", title=label)
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    _save_figure(figure, output_dir, f"{stage}_metrics_vs_speed")


def _plane_grid(skeleton: PCAEllipseSkeleton, orbit: ReferenceOrbit, resolution: int) -> tuple:
    """Cover the rotated ellipse out to r_far, including the entire learned residual support."""
    transform = skeleton.axes[:, None] * skeleton.R
    extent = skeleton.r_far * transform.norm(dim=0)
    linear = torch.linspace(-1, 1, resolution, device=extent.device)
    vertical, horizontal = torch.meshgrid(linear, linear, indexing="ij")
    grid = torch.stack((horizontal, vertical), dim=-1) * extent
    degrees = grid.cpu().numpy() * skeleton.scale_deg + orbit.center_deg
    return grid.reshape(-1, 2), degrees[..., 0], degrees[..., 1]


def _quiver(axis, hip: np.ndarray, knee: np.ndarray, vectors: np.ndarray, color: str) -> None:
    """Use unit arrows for direction; the adjacent contours give scalar magnitude/energy."""
    stride = max(1, len(hip) // 21)
    selected = np.s_[::stride, ::stride]
    field = vectors.reshape(*hip.shape, 2)[selected]
    norm = np.linalg.norm(field, axis=-1, keepdims=True)
    field = field / np.maximum(norm, 1e-8)
    axis.quiver(
        hip[selected],
        knee[selected],
        field[..., 0],
        field[..., 1],
        color=color,
        alpha=0.72,
        angles="xy",
        scale=39,
        width=0.003,
    )


def _score_alignment(grid: np.ndarray, scores: np.ndarray, orbit: np.ndarray, sigma: float) -> dict:
    """Test attraction toward the closest orbit point on either side of the actual curve.

    Polygon membership handles concavities; distance from the center would
    mislabel parts of the Run notch. Avoid the ambiguous one-sigma tube.
    """
    dense = _resample_by_length(orbit, 2000)
    distances, closest = cKDTree(dense).query(grid)
    towards = dense[closest] - grid
    aligned = np.sum(scores * towards, axis=-1) > 0
    inside = Polygon(_closed(orbit)).contains_points(grid)
    outside_band = (~inside) & (distances > sigma) & (distances <= 0.65)
    hole = inside & (distances > sigma)
    return {
        "inward_alignment_rate": float(aligned[outside_band].mean())
        if outside_band.any()
        else None,
        "outward_alignment_rate": float(aligned[hole].mean()) if hole.any() else None,
        "outside_samples": int(outside_band.sum()),
        "hole_samples": int(hole.sum()),
    }


@torch.no_grad()
def evaluate_and_plot_teacher(
    teacher: DiffusionScoreTeacher, data: GaitData, output_dir: Path
) -> dict:
    """Evaluate pooled DSM and fixed-noise score geometry, separately for each speed."""
    ensure_dir(output_dir)
    teacher.eval()
    device = next(teacher.parameters()).device
    prior = ConditionPrior(data.prior_params).to(device)
    skeleton = PCAEllipseSkeleton(data.ellipse_params).to(device)
    sigma = min(max(0.12, teacher.sigma_min), teacher.sigma_max)
    noise = torch.tensor(sigma, device=device)
    with mpl.rc_context(PUB_STYLE):
        figure, axes = _panels(len(data.speeds))
        metrics = {}
        for speed, axis in zip(data.speeds, axes):
            orbit = data.ref_orbits[speed]
            frames = torch.as_tensor(data.x[data.speed_kph == speed], device=device)
            cond = prior.cond_vector(frames.new_tensor(speed), frames.new_tensor(speed >= 6))
            total = frames.new_zeros(())
            for batch in frames.split(8192):
                total += len(batch) * teacher.dsm_loss(batch, cond.expand_as(batch))
            reference = frames.new_tensor(orbit.x)
            orbit_score = teacher.score(reference, noise, cond.expand_as(reference))
            grid, hip, knee = _plane_grid(skeleton, orbit, 145)
            scores = teacher.score(grid, noise, cond.expand_as(grid)).cpu().numpy()
            metrics[speed] = {
                "dsm_loss": float(total / len(frames)),
                "sigma": sigma,
                "mean_orbit_score_norm": float(orbit_score.norm(dim=-1).mean()),
                **_score_alignment(grid.cpu().numpy(), scores, orbit.x, sigma),
            }
            magnitude = np.linalg.norm(scores, axis=-1).reshape(hip.shape)
            heat = axis.contourf(hip, knee, magnitude, levels=22, cmap="viridis")
            figure.colorbar(heat, ax=axis, shrink=0.8, label="Score norm")
            cloud = frames.cpu().numpy() * skeleton.scale_deg + orbit.center_deg
            axis.scatter(*cloud.T, s=1, alpha=0.075, color="white", rasterized=True)
            _quiver(axis, hip, knee, scores, "white")
            axis.plot(*_closed(orbit.q_deg).T, color="#ff9f42", lw=2.3, label="RHS mean")
            axis.legend(loc="upper right", fontsize=8)
            _label_plane(axis, speed)
        figure.suptitle(f"Conditional score fields · σ = {sigma:.3g}")
        _save_figure(figure, output_dir, "teacher_score_fields")
        _report(
            metrics,
            {
                "dsm_loss": "DSM loss",
                "mean_orbit_score_norm": "Mean score norm on orbit",
                "inward_alignment_rate": "Outside: inward fraction",
                "outward_alignment_rate": "Hole: outward fraction",
            },
            output_dir,
            "teacher",
        )
    return metrics


def _resample_by_length(points: np.ndarray, count: int = 1000) -> np.ndarray:
    """Uniform arc-length samples decouple geometric error from within-stride timing."""
    closed = _closed(points)
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=-1)
    arc = np.concatenate(([0.0], np.cumsum(lengths)))
    query = np.linspace(0.0, arc[-1], count, endpoint=False)
    return np.column_stack([np.interp(query, arc, coordinate) for coordinate in closed.T])


def _chamfer_rmse(first: np.ndarray, second: np.ndarray) -> float:
    first = _resample_by_length(first)
    second = _resample_by_length(second)
    forward = cKDTree(first).query(second)[0]
    backward = cKDTree(second).query(first)[0]
    return float(np.sqrt(0.5 * (np.mean(forward**2) + np.mean(backward**2))))


def _stride_crossings(states: np.ndarray, sign: float) -> np.ndarray:
    """Fractional sample indices of successive full windings, not angle extrema.

    Use first passages of increasing 2*pi thresholds so local polar reversals
    in a non-star-shaped orbit cannot double-count a stride.
    """
    phase = sign * np.unwrap(np.arctan2(states[:, 1], states[:, 0]))
    phase -= phase[0]
    turns = np.arange(1, math.floor(phase.max() / (2 * np.pi)) + 1) * (2 * np.pi)
    right = np.searchsorted(np.maximum.accumulate(phase), turns)
    left = right - 1
    return left + (turns - phase[left]) / (phase[right] - phase[left])


@torch.no_grad()
def _rollouts(
    student: EnergyShapedPHSStudent, data: GaitData, dt: float
) -> tuple[Tensor, Tensor, Tensor]:
    """A reference seed and four off-orbit seeds per speed, in one batched RK4 integration."""
    speeds = student.skeleton.axes.new_tensor(data.speeds)
    gaits = (speeds >= 6).float()
    reference = np.stack([data.ref_orbits[speed].x[0] for speed in data.speeds])
    initial = speeds.new_tensor(reference).unsqueeze(1)
    offsets = speeds.new_tensor([[1.65, 0.0], [0.0, -1.6], [-0.18, 0.0], [0.0, 0.25]])
    perturbed = student.skeleton.from_unit_circle(offsets)
    seeds = torch.cat((initial, perturbed.expand(len(speeds), -1, -1)), dim=1)
    trajectory = student.rollout_constant_batch(
        seeds.flatten(0, 1),
        speeds.repeat_interleave(5),
        gaits.repeat_interleave(5),
        dt=dt,
        steps=round(12.0 / dt),
    )
    if not torch.isfinite(trajectory).all():
        raise FloatingPointError(
            "Nonfinite RK4 trajectory; check energy gradients and integration step."
        )
    _, targets = student.prior(speeds, gaits)
    return (
        trajectory.reshape(len(trajectory), len(speeds), 5, 2),
        student.prior.cond_vector(speeds, gaits),
        targets,
    )


def _student_metrics(
    student: EnergyShapedPHSStudent,
    orbit: ReferenceOrbit,
    states: Tensor,
    cond: Tensor,
    target: float,
    dt: float,
) -> tuple[dict, np.ndarray]:
    """Estimate lambda_perp = -gamma * time_mean(||grad E||²) over complete strides."""
    steady = states[round(4.0 / dt) :, 0]
    crossings = _stride_crossings(steady.cpu().numpy(), student.skeleton.rotation_sign)
    measured = None
    floquet = None
    chamfer = None
    cycle = np.empty((0, 2))
    if len(crossings) >= 2:
        duration = (crossings[-1] - crossings[0]) * dt
        measured = float((len(crossings) - 1) / duration)
        complete = steady[round(crossings[0]) : round(crossings[-1])]
        _, gradient = student.energy_and_grad(complete, cond.expand_as(complete))
        grad_norm_sq = gradient.square().sum(dim=-1)
        floquet = float(
            (-student.gamma * grad_norm_sq / (grad_norm_sq + student.DAMPING_EPS)).mean()
        )
        stride = steady[round(crossings[-2]) : round(crossings[-1])]
        cycle = stride.cpu().numpy() * student.skeleton.scale_deg + orbit.center_deg
        chamfer = _chamfer_rmse(cycle, orbit.q_deg)
    tail = states[-round(1.0 / dt) :, 1:].reshape(-1, 2)
    residual = (student.energy(tail, cond.expand_as(tail)) - 1.0).abs().reshape(-1, 4)
    worst = residual.amax(dim=0)
    gt_error = None if measured is None else 100 * abs(measured / orbit.frequency_hz - 1)
    target_error = None if measured is None else 100 * abs(measured / target - 1)
    return {
        "chamfer_rmse_deg": chamfer,
        "cadence_gt_hz": orbit.frequency_hz,
        "cadence_target_hz": target,
        "cadence_measured_hz": measured,
        "cadence_error_pct": gt_error,
        "target_error_pct": target_error,
        "target_within_0.5_pct": target_error is not None and target_error < 0.5,
        "floquet_exponent_per_s": floquet,
        "ic_max_abs_energy_error_last_second": worst.cpu().tolist(),
        "all_ics_converged": bool((worst < 0.01).all()),
    }, cycle


def _plot_landscape(
    axis, figure: Figure, student: EnergyShapedPHSStudent, orbit: ReferenceOrbit, cond: Tensor
) -> float:
    """Grid search plus local refinement; this is a diagnostic, not a global proof."""
    grid, hip, knee = _plane_grid(student.skeleton, orbit, 301)
    energies = []
    gradients = []
    for states in grid.split(16384):
        energy, gradient = student.energy_and_grad(states, cond.expand_as(states))
        energies.append(energy)
        gradients.append(gradient)
    field = torch.cat(energies).cpu().numpy().reshape(hip.shape)
    gradient = torch.cat(gradients)
    shading = axis.contourf(
        hip, knee, field, levels=np.linspace(0.0, 5.0, 26), cmap="Blues", extend="both"
    )
    figure.colorbar(shading, ax=axis, shrink=0.8, label="Energy")
    axis.contour(
        hip, knee, field, levels=[0.25, 0.5, 1.5, 2, 3, 4], colors=INK, linewidths=0.5, alpha=0.5
    )
    axis.contour(hip, knee, field, levels=[1.0], colors=ORANGE, linewidths=2.5)
    _quiver(axis, hip, knee, gradient.cpu().numpy(), INK)
    axis.plot(*orbit.center_deg, marker="+", color=INK, ms=9)

    core = student.skeleton.r_core**2
    inside = student.skeleton.hamiltonian(grid).squeeze(-1) < core
    norms = gradient.norm(dim=-1).masked_fill(inside, torch.inf)
    candidates = grid[norms.topk(64, largest=False).indices]
    offsets = grid.new_tensor(
        [[horizontal, vertical] for horizontal in (-1, 0, 1) for vertical in (-1, 0, 1)]
    )
    spacing = (grid[-1] - grid[0]) / (len(hip) - 1)
    for _ in range(9):
        spacing = spacing / 2
        points = (candidates[:, None, :] + offsets * spacing).reshape(-1, 2)
        _, derivatives = student.energy_and_grad(points, cond.expand_as(points))
        inside = student.skeleton.hamiltonian(points).squeeze(-1) < core
        norms = derivatives.norm(dim=-1).masked_fill(inside, torch.inf)
        candidates = points[norms.topk(64, largest=False).indices]
    return float(norms.min())


def _plot_orbits(
    axis, orbit: ReferenceOrbit, paths: np.ndarray, cycle: np.ndarray, metrics: dict
) -> None:
    for subject, points in enumerate(orbit.subject_cycles_deg):
        label = "Subject means" if subject == 0 else None
        axis.plot(*_closed(points).T, color="#788a9c", alpha=0.32, lw=0.9, label=label)
    for index, trajectory in enumerate(paths.transpose(1, 0, 2)):
        color = ORANGE if index < 2 else TEAL
        label = {0: "Outer IC", 2: "Inner IC"}.get(index)
        axis.plot(*trajectory.T, color=color, alpha=0.7, lw=1.05, label=label)
        axis.scatter(*trajectory[0], color=color, s=20, zorder=4)
    axis.plot(*_closed(orbit.q_deg).T, "--", color=INK, lw=2, label="RHS mean", zorder=5)
    text = "No complete steady strides"
    if len(cycle):
        axis.plot(*_closed(cycle).T, color=BLUE, lw=2.6, label="SD-EPHS", zorder=4)
        text = (
            f"RMSE {metrics['chamfer_rmse_deg']:.2f}°\n"
            f"{metrics['cadence_measured_hz']:.3f} Hz · {metrics['cadence_error_pct']:.2f}% error\n"
            f"λ⊥ {metrics['floquet_exponent_per_s']:.2f} /s"
        )
    axis.text(
        0.025,
        0.025,
        text,
        transform=axis.transAxes,
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
    )
    axis.legend(loc="upper right", fontsize=7, ncol=2, framealpha=0.9)
    axis.margins(0.16)


@torch.no_grad()
def evaluate_and_plot_student(
    student: EnergyShapedPHSStudent,
    data: GaitData,
    output_dir: Path,
    *,
    skip_video: bool = False,
) -> dict:
    """Compare steady rollouts to measured RHS orbits, then probe the learned field."""
    ensure_dir(output_dir)
    student.eval()
    dt = 1.0 / 240
    paths, conditions, targets = _rollouts(student, data, dt)
    with mpl.rc_context(PUB_STYLE):
        orbit_figure, orbit_axes = _panels(len(data.speeds))
        energy_figure, energy_axes = _panels(len(data.speeds))
        metrics = {}
        for index, speed in enumerate(data.speeds):
            orbit = data.ref_orbits[speed]
            states = paths[:, index]
            cond = conditions[index]
            record, cycle = _student_metrics(
                student, orbit, states, cond, float(targets[index]), dt
            )
            minimum = _plot_landscape(energy_axes[index], energy_figure, student, orbit, cond)
            record["min_grad_norm_outside_core"] = minimum
            record["near_critical_detected"] = minimum < 1e-3
            metrics[speed] = record
            trajectories = (
                states[:, 1:].cpu().numpy() * student.skeleton.scale_deg + orbit.center_deg
            )
            _plot_orbits(orbit_axes[index], orbit, trajectories, cycle, record)
            _label_plane(orbit_axes[index], speed)
            _label_plane(energy_axes[index], speed)
        energy_figure.suptitle("Learned energy · orange: E = 1 · arrows: gradient direction")
        _save_figure(orbit_figure, output_dir, "student_orbits_vs_reference")
        _save_figure(energy_figure, output_dir, "student_energy_landscapes")
        _report(
            metrics,
            {
                "chamfer_rmse_deg": "Chamfer RMSE (°)",
                "cadence_error_pct": "Cadence error vs RHS (%)",
                "floquet_exponent_per_s": "Transverse exponent (1/s)",
            },
            output_dir,
            "student",
        )
    if not skip_video:
        _render_sweep(student, data, output_dir / "walk_to_run_sweep.mp4")
    return metrics


def _sweep_schedule(speeds: tuple[int, ...], sample_rate: int) -> tuple[np.ndarray, ...]:
    """Hold each endpoint for convergence, smoothly interpolating consecutive commands."""
    duration = 7 if len(speeds) == 1 else 6 + 2 * (len(speeds) - 1)
    time = np.arange(duration * sample_rate + 1) / sample_rate
    speed = np.full_like(time, float(speeds[0]))
    gait = np.full_like(time, float(speeds[0] >= 6))
    for index, (start, end) in enumerate(itertools.pairwise(speeds)):
        fraction = np.clip((time - 3.0 - 2.0 * index) / 2.0, 0.0, 1.0)
        blend = fraction**2 * (3.0 - 2.0 * fraction)
        speed += (end - start) * blend
        gait += (int(end >= 6) - int(start >= 6)) * blend
    return time, speed, gait


@torch.no_grad()
def _render_sweep(student: EnergyShapedPHSStudent, data: GaitData, path: Path) -> None:
    """Simulate once on device. Frame rendering only accesses host-side arrays."""
    import imageio_ffmpeg

    fps = 30
    sample_rate = 240
    time, speed, gait = _sweep_schedule(data.speeds, sample_rate)
    speeds = student.skeleton.axes.new_tensor(speed)
    gaits = speeds.new_tensor(gait)
    initial = student.skeleton.from_unit_circle(speeds.new_tensor([1.55, 0.25]))
    states = student.rollout_schedule(initial, speeds, gaits, dt=1.0 / sample_rate)
    centers, frequency = student.prior(speeds, gaits)
    angles = (centers + states * student.skeleton.scale_deg).cpu().numpy()
    frequency = frequency.cpu().numpy()
    if not np.isfinite(angles).all():
        raise FloatingPointError("Nonfinite schedule rollout; cannot render video.")

    # Preserve the original video palette independently of static plot styles.
    BLUE, ORANGE = "#1366a3", "#d45626"
    figure = Figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    phase = figure.add_axes([0.065, 0.19, 0.385, 0.70])
    cax = figure.add_axes([0.095, 0.105, 0.325, 0.018])
    wave = figure.add_axes([0.55, 0.57, 0.38, 0.32])
    command = figure.add_axes([0.55, 0.13, 0.38, 0.29])
    mode = command.twinx()
    minimum, maximum = data.speeds[0], data.speeds[-1]
    if minimum == maximum:
        minimum -= 0.5
        maximum += 0.5
    norm = Normalize(minimum, maximum)
    palette = colormaps["viridis"]
    for value, orbit in data.ref_orbits.items():
        phase.plot(
            *_closed(orbit.q_deg).T,
            "--",
            lw=1.4,
            color=palette(norm(value)),
            alpha=0.85,
            label=f"RHS {value} km/h",
        )
    phase.update_datalim(angles)
    phase.margins(x=0.15, y=0.24)
    phase.autoscale_view()
    phase.set_autoscale_on(False)
    phase.set_aspect("equal", adjustable="datalim")
    phase.set(
        title="SD-EPHS · Hip–knee phase plane", xlabel="Left hip pitch (°)", ylabel="Left knee (°)"
    )
    phase.legend(loc="upper right", fontsize=8)
    trail = LineCollection([], cmap=palette, norm=norm, linewidth=3, zorder=4)
    phase.add_collection(trail, autolim=False)
    figure.colorbar(
        trail, cax=cax, orientation="horizontal", ticks=list(data.speeds), label="Command (km/h)"
    )
    (marker,) = phase.plot([], [], "o", ms=8, mec="white", zorder=5)
    hud = phase.text(
        0.025,
        0.975,
        "",
        transform=phase.transAxes,
        va="top",
        family="monospace",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none"},
    )

    (hip_line,) = wave.plot([], [], color=BLUE, lw=1.9, label="Hip")
    (knee_line,) = wave.plot([], [], color=ORANGE, lw=1.9, label="Knee")
    wave.set(
        title="Joint angles",
        ylabel="Angle (°)",
        xlim=(0, time[-1]),
        ylim=(angles.min() - 6, angles.max() + 6),
    )
    wave.legend(loc="upper right", ncol=2)
    command.plot(time, speed, color=BLUE, lw=2)
    command.set(
        title="Command schedule",
        xlim=(0, time[-1]),
        ylim=(minimum - 0.3, maximum + 0.3),
        xlabel="Time (s)",
        yticks=list(data.speeds),
    )
    command.set_ylabel("Speed (km/h)", color=BLUE)
    mode.plot(time, gait, color=ORANGE, lw=1.8, ls="--")
    mode.set(ylim=(-0.12, 1.12), yticks=[0, 1], yticklabels=["Walk", "Run"])
    mode.set_ylabel("Gait mode", color=ORANGE)
    cursors = [axis.axvline(0, color=INK, alpha=0.65) for axis in (wave, command)]
    for axis in (phase, wave, command):
        axis.grid(alpha=0.16)
    segments = np.stack((angles[:-1], angles[1:]), axis=1)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        canvas.get_width_height(),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=16,
    )
    writer.send(None)
    try:
        for index in range(0, len(time), sample_rate // fps):
            start = max(0, index - 2 * sample_rate)
            trail.set_segments(segments[start:index])
            trail.set_array(speed[start:index])
            marker.set_data(angles[index : index + 1, 0], angles[index : index + 1, 1])
            marker.set_color(palette(norm(speed[index])))
            label = "Walk" if gait[index] < 0.001 else "Run"
            if 0.001 <= gait[index] <= 0.999:
                label = f"Blend {gait[index]:.2f}"
            hud.set_text(
                f"t {time[index]:5.2f} s\nv {speed[index]:5.2f} "
                f"km/h\n{label}\nf {frequency[index]:5.2f} Hz"
            )
            hip_line.set_data(time[: index + 1], angles[: index + 1, 0])
            knee_line.set_data(time[: index + 1], angles[: index + 1, 1])
            for cursor in cursors:
                cursor.set_xdata([time[index], time[index]])
            canvas.draw()
            rgb = np.asarray(canvas.buffer_rgba())[..., :3]
            writer.send(rgb.tobytes())
    finally:
        writer.close()
        figure.clear()
