"""Evaluate one exported G1 policy against flat-ground Human gait cycles.

Usage:
    python scripts/deploy/eval_mujoco.py g1_heuristic
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import circstd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis.data import (
    RESAMPLE_POINTS,
    compute_hilbert_phase,
    extract_trial_cycles,
)
from src.config import (
    G1_XML_PATH,
    PROCESSED_DATA_DIR,
    discover_locomotion_trials,
    write_json,
)
from src.deploy.mujoco_sim import CONTACT_THRESHOLD_N, TRAINING_DIR, G1MujocoDeployer
from src.plotting import BLUE, GREEN, INK, ORANGE, PUB_STYLE, SKY, save_figure

SPEEDS_KPH = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0)
HUMAN_SPEEDS = (3, 4, 5, 6, 7, 8)
REPRESENTATIVE_SPEEDS = (3, 5, 8)
HOLD_S = 12
WINDOW_S = 8
STARTS = 4 + (HOLD_S + 1.5) * np.arange(len(SPEEDS_KPH))
PHASE = np.arange(RESAMPLE_POINTS) / RESAMPLE_POINTS
HIP, KNEE, ANKLE, PELVIS, CRP = range(5)
LEGS = (("Left leg", BLUE, "-"), ("Right leg", ORANGE, "--"))
Metrics = dict[str, float]
Signals = dict[str, np.ndarray]


class Reference(NamedTuple):
    """Equal-weight mean and between-subject SD of 100-point cycles in degrees."""

    mean: np.ndarray
    std: np.ndarray


class Result(NamedTuple):
    """One steady window with left and right mean cycles and pooled metrics."""

    human: Reference
    robot: np.ndarray
    metrics: Metrics


def mean_cycle(cycles: np.ndarray) -> np.ndarray:
    """Average hip, knee, ankle and pelvis angles linearly and CRP circularly."""
    mean = cycles.mean(axis=0)
    mean[:, CRP] = np.angle(np.exp(1j * np.deg2rad(cycles[..., CRP])).mean(axis=0), deg=True)
    return mean


def load_human_reference() -> dict[int, Reference]:
    """Pool right-touchdown cycles within each subject before averaging subjects."""
    grouped = {speed: defaultdict(list) for speed in HUMAN_SPEEDS}
    for trial in discover_locomotion_trials(exclude_corrupted=True):
        if trial.grade or trial.speed_kph not in HUMAN_SPEEDS:
            continue
        data = extract_trial_cycles(
            PROCESSED_DATA_DIR / trial.subject / trial.csv_name, trial.mat_path, trial.grade
        )
        phase = data.cycles_hilbert_phase
        cycles = np.dstack(
            (
                data.cycles_q[..., [6, 9, 10]],
                data.cycles_aux[..., 2],
                phase[..., 9] - phase[..., 6],
            )
        )
        grouped[trial.speed_kph][trial.subject].append(np.rad2deg(cycles))

    references = {}
    for speed, subjects in grouped.items():
        if len(subjects) != 12:
            raise ValueError(f"{speed} km/h requires 12 subjects, found {len(subjects)}")
        curves = np.stack([mean_cycle(np.concatenate(parts)) for parts in subjects.values()])
        std = curves.std(axis=0)
        std[:, CRP] = circstd(curves[..., CRP], high=180, low=-180, axis=0)
        references[speed] = Reference(mean_cycle(curves), std)
    return references


def schedule(dt: float) -> np.ndarray:
    """Sample the piecewise linear command at the start of each policy tick."""
    knots = np.column_stack((STARTS, STARTS + HOLD_S)).ravel()
    targets = np.repeat(np.asarray(SPEEDS_KPH) / 3.6, 2)
    times = np.arange(round(knots[-1] / dt)) * dt
    return np.interp(times, np.r_[0, knots], np.r_[0, targets])


def rollout(sim: G1MujocoDeployer, commands: np.ndarray) -> tuple[np.ndarray, Signals]:
    """Record end-of-step physics signals and 50 Hz poses including the initial pose."""
    poses = np.empty((len(commands) + 1, 7))
    poses[0] = (*sim.sagittal_leg_angles(), sim.pelvis_pitch())
    chunks = defaultdict(list)
    for i, vx in enumerate(commands, 1):
        sim.command = sim.command_handler.clip_command(vx, 0.0, 0.0)
        samples = sim.step(record_substeps=True)
        if sim.fallen:
            raise RuntimeError(f"{sim.run_dir} fell at {sim.data.time:.3f} s")
        poses[i] = (*sim.sagittal_leg_angles(), sim.pelvis_pitch())
        for key, values in samples.items():
            chunks[key].append(values)
    return np.rad2deg(poses), {key: np.concatenate(parts) for key, parts in chunks.items()}


def telemetry(dt: float, commands: np.ndarray, poses: np.ndarray, samples: Signals) -> Signals:
    """Aggregate each physics block and retain its end pose in degrees."""
    n = len(commands)
    columns = {
        "time": np.arange(1, n + 1) * dt,
        "cmd_vx": commands,
        "vx_raw": samples["vx_raw"].reshape(n, -1).mean(axis=1),
        "pos_power": samples["pos_power"].reshape(n, -1).mean(axis=1),
        "torque_rms": np.sqrt(samples["tau_sq_mean"].reshape(n, -1).mean(axis=1)),
        "fz_left_peak": samples["fz_left"].reshape(n, -1).max(axis=1),
        "fz_right_peak": samples["fz_right"].reshape(n, -1).max(axis=1),
        "com_z": samples["com_xyz"][:, 2].reshape(n, -1).mean(axis=1),
    }
    joints = [f"{side}_{joint}_deg" for side in ("l", "r") for joint in ("hip", "knee", "ankle")]
    columns.update(zip([*joints, "pelvis_pitch_deg"], poses[1:].T, strict=True))
    return columns


def touchdowns(force: np.ndarray, dt: float) -> np.ndarray:
    """Backdate stable 40 ms stance and swing transitions to the first crossing."""
    contact = force > CONTACT_THRESHOLD_N
    edges = np.r_[0, np.flatnonzero(np.diff(contact)) + 1, len(force)]
    stable = edges[:-1][np.diff(edges) >= round(0.04 / dt)]
    states = contact[stable]
    return stable[states & ~np.r_[False, states[:-1]]]


def robot_cycle(angles: np.ndarray, strikes: np.ndarray) -> np.ndarray:
    """Compute continuous steady-state Hilbert phase before sampling complete strides."""
    if len(strikes) < 2:
        raise ValueError("No complete ipsilateral stride in steady window")
    phase = compute_hilbert_phase(angles[:, :2])
    crp = np.unwrap(phase[:, KNEE] - phase[:, HIP])
    signals = np.column_stack((angles, np.rad2deg(crp)))
    query = strikes[:-1, None] + np.diff(strikes)[:, None] * PHASE
    return mean_cycle(CubicSpline(np.arange(len(signals)), signals)(query))


def elevations(cycle: np.ndarray) -> np.ndarray:
    """Accumulate sagittal joint rotations from pelvis to thigh, shank and foot."""
    return cycle[..., PELVIS, None] + np.cumsum(cycle[..., :3], axis=-1)


def plane_axes(loop: np.ndarray) -> np.ndarray:
    """Return principal directions in descending variance order, normal last."""
    centered = loop - loop.mean(axis=-2, keepdims=True)
    return np.linalg.svd(centered, full_matrices=False)[-1]


def normalize(curve: np.ndarray) -> np.ndarray:
    """Center each cyclogram and divide both coordinates by the same RMS radius."""
    centered = curve - curve.mean(axis=-2, keepdims=True)
    radius = np.sqrt(np.sum(centered**2, axis=-1).mean(axis=-1))
    return centered / radius[..., None, None]


def coordination(robot: np.ndarray, human: np.ndarray) -> Metrics:
    """Compare each ipsilateral mean cycle with the same Human mean."""
    legs, target = robot[..., :2], human[:, :2]
    distances = np.linalg.norm(legs[:, :, None] - target, axis=-1)
    nearest = np.stack((distances.min(axis=1), distances.min(axis=2)))
    ssd = np.linalg.norm(normalize(legs) - normalize(target), axis=(1, 2))
    normals = plane_axes(elevations(robot))[:, -1]
    cosine = np.abs(normals @ plane_axes(elevations(human))[-1])
    error = robot - human
    crp_error = (error[..., CRP] + 180) % 360 - 180
    return {
        "hip_knee_chamfer_deg": np.sqrt(np.mean(nearest**2)),
        "hip_knee_ssd": ssd.mean(),
        "crp_rmse_deg": np.sqrt(np.mean(crp_error**2)),
        "pcl_plane_angle_deg": np.rad2deg(np.arccos(np.minimum(cosine, 1))).mean(),
        "ankle_rmse_deg": np.sqrt(np.mean(error[..., ANKLE] ** 2)),
    }


def margin(
    samples: Signals, strikes: np.ndarray, side: str, sign: int, height: float, gravity: float
) -> np.ndarray:
    """Project foot minus extrapolated CoM onto the heading-frame lateral axis."""
    yaw = samples["yaw"][strikes]
    lateral = np.column_stack((-np.sin(yaw), np.cos(yaw)))
    offset = samples[f"foot_{side}_xy"][strikes] - samples["com_xyz"][strikes, :2]
    omega = np.sqrt(gravity / height)
    offset -= samples["com_vxyz"][strikes, :2] / omega
    return (sign * np.sum(offset * lateral, axis=1) + 0.03) / height


def recovery(samples: Signals, mass: float, gravity: float) -> float:
    """Compute pendular recovery from all positive energy increments in the window."""
    vx, vy, vz = samples["com_vxyz"].T
    yaw = samples["yaw"]
    forward = vx * np.cos(yaw) + vy * np.sin(yaw)
    ef = 0.5 * mass * forward**2
    ev = mass * (gravity * samples["com_xyz"][:, 2] + 0.5 * vz**2)

    def work(energy: np.ndarray) -> float:
        return float(np.maximum(np.diff(energy), 0).sum())

    return 100 * (1 - work(ef + ev) / (work(ef) + work(ev)))


def evaluate(
    sim: G1MujocoDeployer,
    poses: np.ndarray,
    samples: Signals,
    human: dict[int, Reference],
    height: float,
) -> tuple[dict[float, Metrics], dict[int, Result]]:
    """Score the final 8 s at every speed and align cycles at MoCap speeds."""
    dt = sim.model.opt.timestep
    mass = sim.total_mass
    gravity = -sim.model.opt.gravity[2]
    weight = mass * gravity
    pose = CubicSpline(np.arange(len(poses)) * sim.control_decimation, poses)
    strikes = [touchdowns(samples[key], dt) for key in ("fz_left", "fz_right")]
    rows, matched = {}, {}
    for speed, end in zip(SPEEDS_KPH, STARTS + HOLD_S, strict=True):
        start, stop = round((end - WINDOW_S) / dt), round(end / dt)
        data = {key: values[start:stop] for key, values in samples.items()}
        left, right = [s[(s >= start) & (s < stop)] - start for s in strikes]
        mos = np.r_[
            margin(data, left, "l", 1, height, gravity),
            margin(data, right, "r", -1, height, gravity),
        ]
        vx = data["vx_raw"]
        distance = vx.sum() * dt
        if distance <= 0:
            raise ValueError(f"Nonpositive forward displacement at {speed} km/h")
        work = data["pos_power"].sum() * dt
        peak = max(data["fz_left"].max(), data["fz_right"].max())
        metrics = {
            "vx_rmse_mps": np.sqrt(np.mean((vx - speed / 3.6) ** 2)),
            "cot_pos": work / (weight * distance),
            "power_pos_w": work / WINDOW_S,
            "power_pos_w_per_kg": work / (WINDOW_S * mass),
            "torque_rms_nm": np.sqrt(data["tau_sq_mean"].mean()),
            "peak_grf_bw": peak / weight,
            "peak_grf_n": peak,
            "energy_recovery_pct": recovery(data, mass, gravity),
            "mos_ml_mean_norm": mos.mean(),
            "mos_ml_p05_norm": np.percentile(mos, 5),
        }
        if speed in HUMAN_SPEEDS:
            # Physics sample i follows step i + 1. Pose zero precedes the rollout.
            angles = pose(np.arange(start + 1, stop + 1))
            robot = np.stack(
                (
                    robot_cycle(angles[:, [0, 1, 2, 6]], left),
                    robot_cycle(angles[:, [3, 4, 5, 6]], right),
                )
            )
            ref = human[int(speed)]
            metrics.update(coordination(robot, ref.mean))
            matched[int(speed)] = Result(ref, robot, metrics)
        rows[speed] = metrics
    return rows, matched


def save_cycles(out: Path, matched: dict[int, Result]) -> None:
    """Store degrees by speed, leg (left, right), phase and angle channel."""
    sagittal = np.stack([matched[s].robot[..., :4] for s in HUMAN_SPEEDS])
    np.savez_compressed(
        out / "eval_cycles.npz",
        speeds_kph=HUMAN_SPEEDS,
        sagittal_deg=sagittal,
        elevation_deg=elevations(sagittal),
    )


def write_reports(
    out: Path, run_name: str, label: str, height: float, rows: dict[float, Metrics]
) -> None:
    """Write the same per-speed scores and unweighted means to JSON and Markdown."""
    mean = {
        key: np.mean([row[key] for row in rows.values() if key in row])
        for key in rows[SPEEDS_KPH[0]]
    }
    write_json(
        out / "eval_metrics.json",
        {
            "run_name": run_name,
            "label": label,
            "nominal_com_height_m": height,
            "by_speed_kph": {f"{s:.1f}": row for s, row in rows.items()},
            "mean_all_speeds": mean,
        },
    )
    duration_s = int(round(STARTS[-1] + HOLD_S))
    lines = [
        f"# {label} · MuJoCo evaluation",
        "",
        f"Run {run_name} · {duration_s} s · 500 Hz physics and PD · 50 Hz policy",
        "",
        (
            "Each column covers the final 8 s of a 12 s plateau. "
            f"Means weight all {len(SPEEDS_KPH)} speeds equally for mechanics "
            f"and the {len(HUMAN_SPEEDS)} MoCap speeds equally for coordination."
        ),
        (
            "Human curves weight all 12 subjects equally. Each 100-point cycle starts at "
            "ipsilateral touchdown. Contact transitions require 40 ms on the new side of 5 N."
        ),
        "",
        (
            "CoT uses integrated forward speed. Peak GRF is the largest single-foot vertical "
            "force in the window. MoS uses both feet at touchdown and the reset pose CoM "
            f"height of {height:.4f} m."
        ),
        "",
        "| Metric | " + " | ".join(f"{s} km/h" for s in SPEEDS_KPH) + " | Mean |",
        "|:---|" + "---:|" * (len(SPEEDS_KPH) + 1),
    ]
    for key, value in mean.items():
        cells = " | ".join(f"{row[key]:.6g}" if key in row else "—" for row in rows.values())
        lines.append(f"| {key} | {cells} | {value:.6g} |")
    (out / "eval_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_velocity(data: Signals) -> Figure:
    """Shade the scoring intervals behind the 50 Hz trace."""
    fig, ax = plt.subplots(figsize=(13, 3.6), layout="constrained")
    for speed, end in zip(SPEEDS_KPH, STARTS + HOLD_S, strict=True):
        ax.axvspan(end - WINDOW_S, end, color=SKY, alpha=0.14, lw=0)
        ax.text(
            end - WINDOW_S / 2,
            0.94,
            f"{speed} km/h",
            fontsize=8.5,
            ha="center",
            va="top",
            color=INK,
            transform=ax.get_xaxis_transform(),
        )
    t = data["time"]
    ax.plot(t, data["cmd_vx"], "--", color=INK, lw=1.6, label="Command", zorder=3)
    ax.plot(t, data["vx_raw"], color=BLUE, lw=1, label="Actual")
    ax.set(xlim=(0, t[-1]), xlabel="Time (s)", ylabel="Forward speed (m/s)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.2)
    ax.grid()
    ax.legend(loc="lower right", ncols=2)
    return fig


def plot_cyclograms(results: dict[int, Result]) -> Figure:
    """Overlay closed hip–knee loops with touchdown markers and distance scores."""
    fig, axes = plt.subplots(
        1, len(HUMAN_SPEEDS), sharex=True, sharey=True,
        figsize=(15.5, 3.8), layout="constrained",
    )
    for ax, (speed, result) in zip(axes, results.items(), strict=True):
        scores = result.metrics
        ax.set_title(
            f"{speed} km/h\nChamfer {scores['hip_knee_chamfer_deg']:.2f}°"
            f"  ·  SSD {scores['hip_knee_ssd']:.2f}",
            fontsize=10,
        )
        curves = (result.human.mean, *result.robot)
        for curve, (name, color, style) in zip(curves, (("Human", INK, "-"), *LEGS), strict=True):
            loop = np.vstack((curve, curve[0]))
            ax.plot(
                *loop[:, :2].T,
                style,
                color=color,
                label=name,
                lw=1.8,
                marker="o",
                markevery=[0],
                ms=5,
            )
        ax.set_xlabel("Hip pitch (°)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid()
    axes[0].set_ylabel("Knee pitch (°)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def plot_waveforms(results: dict[int, Result]) -> Figure:
    """Plot wrapped CRP and ankle pitch with Human ±1 SD."""
    fig, axes = plt.subplots(
        2, len(HUMAN_SPEEDS), sharex=True, sharey="row",
        figsize=(15.5, 5.4), layout="constrained",
    )
    x = PHASE * 100
    for column, (speed, result) in enumerate(results.items()):
        axes[0, column].set_title(f"{speed} km/h")
        for ax, channel in zip(axes[:, column], (CRP, ANKLE), strict=True):
            sd = result.human.std[:, channel]
            curves = (result.human.mean, *result.robot)
            for cycle, (name, color, style) in zip(
                curves, (("Human", INK, "-"), *LEGS), strict=True
            ):
                y = cycle[:, channel]
                phase = x
                if channel == CRP:
                    breaks = np.flatnonzero(np.abs(np.diff(y)) > 180) + 1
                    phase = np.insert(x, breaks, np.nan)
                    y = np.insert(y, breaks, np.nan)
                    ax.set(ylim=(-180, 180), yticks=[-180, -90, 0, 90, 180])
                    if name == "Human":
                        sd = np.insert(sd, breaks, np.nan)
                if name == "Human":
                    for shift in (0, -360, 360) if channel == CRP else (0,):
                        ax.fill_between(
                            phase, y + shift - sd, y + shift + sd, color=INK, alpha=0.14, lw=0
                        )
                ax.plot(phase, y, style, color=color, lw=1.7, label=name)
            ax.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100])
            ax.grid()
    axes[0, 0].set_ylabel("Hip–knee CRP (°)")
    axes[1, 0].set_ylabel("Ankle pitch (°)")
    fig.supxlabel("Gait cycle from ipsilateral touchdown (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def plane_patch(loop: np.ndarray) -> np.ndarray:
    """Span the loop's projected extent in its first two principal directions."""
    center = loop.mean(axis=0)
    basis = plane_axes(loop)[:2]
    xy = (loop - center) @ basis.T
    corners = np.meshgrid(*zip(xy.min(axis=0), xy.max(axis=0)))
    return center + np.stack(corners, axis=-1) @ basis


def plot_planes(results: dict[int, Result]) -> Figure:
    """Draw the Human and bilateral robot loops and their covariance planes."""
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.7), subplot_kw={"projection": "3d", "computed_zorder": False}
    )
    fig.subplots_adjust(left=0.02, right=0.96, bottom=0.18, top=0.84, wspace=0.16)
    for ax, speed in zip(axes, REPRESENTATIVE_SPEEDS, strict=True):
        result = results[speed]
        angle = result.metrics["pcl_plane_angle_deg"]
        ax.set_title(rf"{speed} km/h    $\Delta\theta_{{\mathrm{{PCL}}}}$ = {angle:.1f}°")
        curves = (result.human.mean, *result.robot)
        for cycle, (name, color, style) in zip(curves, (("Human", INK, "-"), *LEGS), strict=True):
            loop = elevations(cycle)
            patch = plane_patch(loop)
            ax.plot_surface(
                *np.moveaxis(patch, -1, 0),
                color=color,
                alpha=0.13,
                edgecolor=color,
                linewidth=0.6,
                shade=False,
                zorder=1,
            )
            ax.plot(*np.vstack((loop, loop[0])).T, style, color=color, lw=1.8, label=name, zorder=2)
        ax.set(xlabel="Thigh (°)", ylabel="Shank (°)", zlabel="Foot (°)")
        ax.set_box_aspect(np.ptp(np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]), axis=1))
        ax.view_init(elev=23, azim=-55)
    handles, _ = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor=INK, alpha=0.2, label="Human plane"))
    fig.legend(handles=handles, loc="lower center", ncols=4)
    return fig


def plot_mechanics(rows: dict[float, Metrics], mass: float, weight: float) -> Figure:
    """Show speed trends, secondary units and the lower tail of stability margins."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, layout="constrained")
    panels = (
        ("cot_pos", "Positive cost of transport", "CoT⁺"),
        ("power_pos_w", "Positive power", "Power (W)"),
        ("torque_rms_nm", "Joint torque", "RMS (N·m)"),
        ("peak_grf_bw", "Peak vertical GRF", "Body weights"),
        ("energy_recovery_pct", "Energy recovery", "R (%)"),
        ("mos_ml_mean_norm", "Lateral stability", r"$\mathrm{MoS}_{\mathrm{ML}}/l$"),
    )
    for ax, (key, title, unit) in zip(axes.flat, panels, strict=True):
        values = [rows[s][key] for s in SPEEDS_KPH]
        ax.plot(SPEEDS_KPH, values, "o-", color=BLUE, ms=5)
        ax.set(title=title, ylabel=unit, xticks=(3, 4, 5, 6, 7, 8, 9))
        ax.margins(x=0.08, y=0.15)
        ax.grid()
    for ax, scale, unit in ((axes[0, 1], mass, "W/kg"), (axes[1, 0], 1 / weight, "N")):
        secondary = ax.secondary_yaxis(
            "right", functions=(lambda y, s=scale: y / s, lambda y, s=scale: y * s)
        )
        secondary.set_ylabel(unit)
    mos = axes[1, 2]
    p05 = [rows[s]["mos_ml_p05_norm"] for s in SPEEDS_KPH]
    mos.plot(SPEEDS_KPH, p05, "s--", color=GREEN, ms=4, lw=1.5)
    mos.set_title("Lateral stability · mean (solid), P05 (dashed)", fontsize=10)
    mos.axhline(0, lw=0.8, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("Speed (km/h)")
    return fig


def main() -> None:
    """Run one seamless speed sweep and export all diagnostics beside the policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path", help="Run relative to outputs/training")
    parser.add_argument("--base-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--xml", type=Path, default=G1_XML_PATH)
    args = parser.parse_args()
    sim = G1MujocoDeployer(args.run_path, base_dir=args.base_dir, xml_path=args.xml)
    run_name = sim.run_dir.relative_to(args.base_dir.resolve()).as_posix()
    labels = {"g1_heuristic": "AirTime-RL", "g1_dwl": "Clock-RL"}
    label = "SD-EPHS-RL" if sim.task_name.startswith("g1_sdephs") else labels[sim.task_name]
    height = float(sim.data.body("pelvis").subtree_com[2])
    human = load_human_reference()
    commands = schedule(sim.control_dt)
    poses, samples = rollout(sim, commands)
    rows, matched = evaluate(sim, poses, samples, human, height)
    data = telemetry(sim.control_dt, commands, poses, samples)

    out = sim.run_dir / "sim2sim_eval"
    out.mkdir(exist_ok=True)
    with (out / "telemetry.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(data)
        writer.writerows(zip(*data.values(), strict=True))
    write_reports(out, run_name, label, height, rows)
    save_cycles(out, matched)

    def save(fig: Figure, stem: str) -> None:
        fig.suptitle(label, color=INK, weight="bold")
        save_figure(fig, out / stem, dpi=300)

    with plt.rc_context(PUB_STYLE):
        save(plot_velocity(data), "01_velocity_tracking")
        save(plot_cyclograms(matched), "02_hip_knee_cyclograms")
        save(plot_waveforms(matched), "03_crp_and_ankle_waveforms")
        save(plot_planes(matched), "04_planar_covariation")
        mass = sim.total_mass
        save(
            plot_mechanics(rows, mass, -mass * sim.model.opt.gravity[2]),
            "05_biomechanics_energy_stability",
        )
    print(f"{label} · {out}")


if __name__ == "__main__":
    main()
