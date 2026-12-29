"""Evaluate an exported G1 policy on a 33 s headless MuJoCo velocity sequence."""

import argparse
import csv
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
import torch

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import G1_XML_PATH
from src.deploy.mujoco_sim import (
    CONTACT_THRESHOLD_N,
    TRAINING_DIR,
    G1MujocoDeployer,
    build_reference_planner,
)
from src.plotting import (
    BLUE,
    GREEN,
    INK,
    ORANGE,
    PUB_STYLE,
    PURPLE,
    RED,
    SKY,
    add_panel_label,
    save_figure,
)


class Hold(NamedTuple):
    """Constant command interval preceded by a linear ramp from the previous hold."""

    name: str
    start: float
    end: float
    vx: float
    window: float = 0.0


HOLDS = (
    Hold("Stand", 0, 2, 0.0),
    Hold("Walk 0.8", 3, 8, 0.8, 3.5),
    Hold("Walk 1.2", 9, 14, 1.2, 3.5),
    Hold("Trans 1.35", 15, 20, 1.35, 3.5),
    Hold("Run 1.8", 21, 26, 1.8, 3.5),
    Hold("Decel 0.6", 27.5, 30.5, 0.6, 2.0),
    Hold("Stop", 31.5, 33, 0.0),
)
PLATEAUS = HOLDS[1:-1]
JOINTS = ("l_hip", "l_knee", "r_hip", "r_knee")
COLUMNS = (
    "time",
    "segment",
    "cmd_vx",
    "cmd_wz",
    "vx_raw",
    "vx_filt",
    "wz_raw",
    "wz_filt",
    "height",
    "tilt_deg",
    *(f"{joint}_{kind}_deg" for kind in ("act", "ref") for joint in JOINTS),
    "fz_left",
    "fz_right",
    "left_contact",
    "right_contact",
    "double_support",
    "flight",
)


def schedule(dt: float) -> Iterator[tuple[float, str, float]]:
    """Yield end-of-step time, segment and speed using integer control ticks."""
    tick = 0
    previous = 0.0
    for hold in HOLDS:
        start = round(hold.start / dt)
        for i in range(tick + 1, start + 1):
            fraction = (i - tick) / (start - tick)
            yield i * dt, "Ramp", previous + fraction * (hold.vx - previous)
        tick = round(hold.end / dt)
        for i in range(start + 1, tick + 1):
            yield i * dt, hold.name, hold.vx
        previous = hold.vx


def evaluate(deployer: G1MujocoDeployer) -> tuple[np.recarray, bool]:
    """Collect synchronous measurements, including the first fallen sample."""
    deployer.reset()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    standalone = build_reference_planner(device) if deployer.planner is None else None
    rows = []
    for t, segment, vx in schedule(deployer.control_dt):
        cmd = deployer.command_handler.clip_command(vx, 0.0, 0.0)
        deployer.command = cmd
        deployer.step()
        if standalone is None:
            reference = deployer.reference_angles
        else:
            command = torch.as_tensor(cmd, device=device)
            reference = (
                standalone.step(command[:1], command[2:], deployer.control_dt)[0].cpu().numpy()
            )
        left, right = deployer.foot_normal_forces()
        lc, rc = left > CONTACT_THRESHOLD_N, right > CONTACT_THRESHOLD_N
        rows.append(
            (
                t,
                segment,
                cmd[0],
                cmd[2],
                deployer.forward_speed,
                deployer.filtered_vx,
                deployer.yaw_rate,
                deployer.filtered_wz,
                deployer.base_height,
                math.degrees(deployer.tilt_rad),
                *np.rad2deg(deployer.hip_knee_angles()),
                *np.rad2deg(reference),
                left,
                right,
                int(lc),
                int(rc),
                int(lc and rc),
                int(not (lc or rc)),
            )
        )
        fallen = bool(deployer.fallen)
        if fallen:
            break
    return np.rec.fromrecords(rows, names=COLUMNS), fallen


def save_csv(data: np.recarray, path: Path) -> None:
    """Write the measured signals in control-step order."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(data)


def steady_mask(data: np.recarray, hold: Hold) -> np.ndarray:
    """Select only a fully observed steady-state window."""
    return (
        (data.time[-1] >= hold.end) & (data.time > hold.end - hold.window) & (data.time <= hold.end)
    )


def rms(values: np.ndarray) -> float:
    """Return RMS across all samples and channels."""
    return float(np.sqrt(np.mean(np.square(values))))


def joint_metrics(data: np.recarray, joints: tuple[str, ...]) -> tuple[float, float]:
    """Return pooled RMSE and mean within-joint Pearson correlation."""
    errors, correlations = [], []
    for joint in joints:
        actual = data[f"{joint}_act_deg"]
        ref = data[f"{joint}_ref_deg"]
        errors.append(actual - ref)
        if np.ptp(actual) and np.ptp(ref):
            correlations.append(np.corrcoef(actual, ref)[0, 1])
    return rms(np.array(errors)), float(np.mean(correlations)) if correlations else math.nan


def phase_chamfer_rmse(data: np.recarray) -> float:
    """Return symmetric hip–knee Chamfer RMSE in degrees pooled across both legs."""
    nearest_sq = []
    for side in ("l", "r"):
        actual = np.column_stack(
            (data[f"{side}_hip_act_deg"], data[f"{side}_knee_act_deg"])
        )
        ref = np.column_stack(
            (data[f"{side}_hip_ref_deg"], data[f"{side}_knee_ref_deg"])
        )
        dist_sq = np.sum((actual[:, None, :] - ref[None, :, :]) ** 2, axis=-1)
        nearest_sq.extend((dist_sq.min(axis=1), dist_sq.min(axis=0)))
    return float(np.sqrt(np.mean(np.concatenate(nearest_sq))))


def contact_percentages(data: np.recarray) -> tuple[float, float, float, float]:
    """Compute duty, double support and flight percentages over full cycles if available."""
    touchdowns = np.flatnonzero(data.left_contact[1:] > data.left_contact[:-1]) + 1
    if len(touchdowns) >= 2:
        data = data[touchdowns[0] : touchdowns[-1]]
    return (
        100 * data.left_contact.mean(),
        100 * data.right_contact.mean(),
        100 * data.double_support.mean(),
        100 * data.flight.mean(),
    )


def write_summary(data: np.recarray, fallen: bool, path: Path) -> None:
    """Report filtered velocity tracking and joint and contact metrics."""
    duration = data.time[-1]
    lines = [
        "# MuJoCo sim-to-sim evaluation",
        "",
        f"**fallen={fallen}** · Duration {duration:.2f} s · 50 Hz"
        + (f" · Fall time {duration:.2f} s" if fallen else ""),
        "",
        "Samples are timestamped at the end of each control step. Velocity metrics use "
        "the deployer's filtered signals (0.25 s time constant). Contact requires more "
        f"than {CONTACT_THRESHOLD_N:g} N per foot.",
        "",
        "Metrics cover the final 3.5 s of each 5 s plateau and the final 2 s of Decel. "
        "Contact percentages use complete gait cycles from the first left-foot touchdown "
        "up to but excluding the last, or the full steady window if it contains fewer "
        "than two left-foot touchdowns. "
        "Joint RMSE pools all four angles. Mean r averages defined joint correlations. "
        "Phase Chamfer is the phase-invariant symmetric 2D hip–knee Chamfer RMSE "
        "pooled across both legs. "
        "A dash indicates an unavailable result.",
        "",
        "| Plateau | vx RMSE (m/s) | vx MAE (m/s) | wz RMS (rad/s) | Joint RMSE (°) "
        "| Mean r | Phase Chamfer (°) | Left duty (%) | Right duty (%) "
        "| Double support (%) | Flight (%) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for hold in PLATEAUS:
        window = data[steady_mask(data, hold)]
        if not len(window):
            lines.append(f"| {hold.name} |" + " — |" * 10)
            continue
        error = window.vx_filt - window.cmd_vx
        rmse, r = joint_metrics(window, JOINTS)
        corr = f"{r:.3f}" if np.isfinite(r) else "—"
        chamfer = phase_chamfer_rmse(window)
        contacts = " | ".join(f"{p:.1f}" for p in contact_percentages(window))
        lines.append(
            f"| {hold.name} | {rms(error):.3f} | {np.abs(error).mean():.3f} | "
            f"{rms(window.wz_filt):.3f} | {rmse:.2f} | {corr} | {chamfer:.2f} | {contacts} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def time_axis(ax: Axes, duration: float, letter: str) -> None:
    """Give full-length traces a common time scale."""
    add_panel_label(ax, letter)
    ax.set_xlim(0, duration)
    if duration == HOLDS[-1].end:
        ax.set_xticks(np.arange(0, duration + 1, 3))
    ax.grid()


def plot_velocity(data: np.recarray) -> Figure:
    """Compare raw and filtered base motion with the command sequence."""
    fig, (speed, yaw) = plt.subplots(2, sharex=True, figsize=(11, 5.5), layout="constrained")
    duration = data.time[-1]
    for ax, key, letter in ((speed, "vx", "a"), (yaw, "wz", "b")):
        for hold, color in zip(PLATEAUS, (SKY, SKY, PURPLE, ORANGE, SKY)):
            if hold.start < duration:
                ax.axvspan(hold.start, hold.end, color=color, alpha=0.11, lw=0)
        ax.plot(data.time, data[f"{key}_raw"], color=SKY, alpha=0.55, lw=0.9, label="Raw")
        ax.plot(data.time, data[f"{key}_filt"], color=BLUE, lw=1.7, label="Filtered")
        ax.plot(data.time, data[f"cmd_{key}"], "--", color=INK, lw=1.4, label="Target")
        time_axis(ax, duration, letter)
    for hold in PLATEAUS:
        if hold.end <= duration:
            speed.text(
                (hold.start + hold.end) / 2,
                0.95,
                hold.name,
                transform=speed.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=9,
                color=INK,
            )
    bottom, top = speed.get_ylim()
    speed.set_ylim(bottom, top + 0.18 * (top - bottom))
    error = data.vx_filt - data.cmd_vx
    steady = np.logical_or.reduce([steady_mask(data, h) for h in PLATEAUS])
    score = f"Filtered RMSE    Overall {rms(error):.3f} m/s"
    if steady.any():
        score += f"    Plateaus {rms(error[steady]):.3f} m/s"
    speed.set_title(score, loc="right", fontsize=10, color=INK)
    speed.set_ylabel(r"Forward speed $v_x$ (m/s)")
    yaw.set_title(
        f"Filtered RMS drift    {rms(data.wz_filt):.3f} rad/s", loc="right", fontsize=10, color=INK
    )
    yaw.set_ylabel(r"Yaw rate $\omega_z$ (rad/s)")
    yaw.set_xlabel("Time (s)")
    handles, labels = speed.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside upper center", ncols=3)
    return fig


def plot_joints(data: np.recarray) -> Figure:
    """Show joint tracking with statistics over all positive command speeds."""
    fig, axes = plt.subplots(4, sharex=True, figsize=(11, 8), layout="constrained")
    moving = data[data.cmd_vx > 0]
    for ax, letter, joint in zip(axes, "abcd", ("l_hip", "r_hip", "l_knee", "r_knee")):
        time_axis(ax, data.time[-1], letter)
        side, name = joint.split("_")
        ax.set_title(f"{'Left' if side == 'l' else 'Right'} {name.title()}", color=INK)
        ax.set_ylabel("Pitch (°)")
        ax.plot(data.time, data[f"{joint}_act_deg"], color=BLUE, lw=1.35, label="MuJoCo Actual")
        ax.plot(data.time, data[f"{joint}_ref_deg"], "--", color=INK, lw=1.1, label="SD-EPHS Ref")
        if len(moving):
            rmse, r = joint_metrics(moving, (joint,))
            corr = f"{r:.2f}" if np.isfinite(r) else "—"
            ax.set_title(
                f"Moving RMSE {rmse:.1f}°    r = {corr}", loc="right", fontsize=10, color=INK
            )
    axes[-1].set_xlabel("Time (s)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    return fig


def plot_phase(data: np.recarray) -> Figure:
    """Overlay bilateral hip-knee cycles on common axes for the four long holds."""
    fig, axes = plt.subplots(
        1, 4, sharex=True, sharey=True, figsize=(12, 3.6), layout="constrained"
    )
    for ax, letter, hold in zip(axes, "abcd", PLATEAUS[:4]):
        add_panel_label(ax, letter)
        ax.set_title(hold.name, color=INK)
        ax.set_xlabel("Hip pitch (°)")
        ax.grid()
        window = data[steady_mask(data, hold)]
        if not len(window):
            ax.text(0.5, 0.5, "Window incomplete", ha="center", transform=ax.transAxes)
            continue
        ax.plot(
            window.l_hip_act_deg, window.l_knee_act_deg, color=BLUE, lw=1.9, label="Left Actual"
        )
        ax.plot(
            window.r_hip_act_deg,
            window.r_knee_act_deg,
            color=ORANGE,
            lw=0.9,
            marker="o",
            markersize=3,
            markevery=9,
            label="Right Actual",
        )
        # Repeated passes fill in the dashes. Show one complete reference cycle.
        hip = window.l_hip_ref_deg
        crossings = np.flatnonzero((hip[:-1] < 0) & (hip[1:] >= 0))
        cycle = window[crossings[-2] : crossings[-1] + 2] if len(crossings) >= 2 else window
        ax.plot(
            cycle.l_hip_ref_deg,
            cycle.l_knee_ref_deg,
            "--",
            color=INK,
            lw=1.45,
            label="SD-EPHS Ref",
        )
    axes[0].set_ylabel("Knee pitch (°)")
    if axes[0].lines:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    return fig


def intervals(time: np.ndarray, flag: np.ndarray) -> np.ndarray:
    """Convert consecutive positive samples to (start, width) pairs."""
    edges = np.r_[0, time]
    changes = np.flatnonzero(np.diff(flag, prepend=0, append=0))
    start, end = edges[changes].reshape(-1, 2).T
    return np.column_stack((start, end - start))


def plot_duty(ax: Axes, data: np.recarray) -> None:
    """Compare steady duty factors with the 50% walk-to-run threshold."""
    add_panel_label(ax, "c")
    x = np.arange(len(PLATEAUS))
    duty = np.full((len(x), 2), np.nan)
    labels = []
    for i, hold in enumerate(PLATEAUS):
        window = data[steady_mask(data, hold)]
        if len(window):
            left, right, support, flight = contact_percentages(window)
            duty[i] = left, right
            labels.append(f"{hold.name}\nFlight {flight:.1f}%\nDouble support {support:.1f}%")
        else:
            labels.append(f"{hold.name}\nIncomplete")
    for offset, values, color, label in zip(
        (-0.16, 0.16), duty.T, (BLUE, ORANGE), ("Left", "Right")
    ):
        bars = ax.bar(x + offset, values, width=0.29, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9, color=color)
    ax.axhline(50, color=INK, ls="--", lw=1.2, label="50% duty factor")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", pad=5)
    ax.set(ylim=(0, 110), yticks=[0, 25, 50, 75, 100], ylabel="Duty factor (%)")
    ax.grid(axis="y")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3)


def plot_gait(data: np.recarray) -> Figure:
    """Align a Hildebrand gait diagram with ground reaction forces and duty factors."""
    fig, (gait, force, duty) = plt.subplots(
        3, figsize=(11, 7.5), height_ratios=(1, 2, 2.1), layout="constrained"
    )
    force.sharex(gait)
    time_axis(gait, data.time[-1], "a")
    gait.tick_params(labelbottom=False, left=False)
    gait.grid(False, axis="y")
    gait.set(ylim=(0, 2), yticks=[1.5, 0.5], yticklabels=["Left stance", "Right stance"])
    gait.broken_barh(
        intervals(data.time, data.double_support),
        (0, 2),
        color=GREEN,
        alpha=0.23,
        label="Double support",
    )
    gait.broken_barh(intervals(data.time, data.flight), (0, 2), color=RED, zorder=3, label="Flight")
    gait.broken_barh(intervals(data.time, data.left_contact), (1.2, 0.6), color=BLUE)
    gait.broken_barh(intervals(data.time, data.right_contact), (0.2, 0.6), color=ORANGE)
    gait.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    time_axis(force, data.time[-1], "b")
    force.set_title("60 ms moving average", color=INK, fontsize=10)
    for signal, color, label in ((data.fz_left, BLUE, "Left"), (data.fz_right, ORANGE, "Right")):
        smooth = np.convolve(np.pad(signal, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        force.plot(data.time, smooth, color=color, lw=1.1, label=label)
    force.set_ylabel(r"Vertical force $F_z$ (N)")
    force.set_xlabel("Time (s)")
    force.set_ylim(bottom=0)
    force.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    plot_duty(duty, data)
    return fig


def main() -> None:
    """Run the preset evaluation and export telemetry, a summary and four figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path", help=r"Training run, e.g. g1_sdephs/v1 or \g1_sdephs\v1")
    parser.add_argument("--base-dir", type=Path, default=TRAINING_DIR, help="Training root")
    parser.add_argument("--xml", type=Path, default=G1_XML_PATH, help="G1 robot XML")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default 300)")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")

    deployer = G1MujocoDeployer(args.run_path, base_dir=args.base_dir, xml_path=args.xml)
    output = deployer.run_dir / "sim2sim_eval"
    output.mkdir(parents=True, exist_ok=True)
    data, fallen = evaluate(deployer)
    save_csv(data, output / "telemetry.csv")
    write_summary(data, fallen, output / "eval_summary.md")
    with plt.rc_context(PUB_STYLE):
        save_figure(plot_velocity(data), output / "01_velocity_tracking", dpi=args.dpi)
        save_figure(plot_joints(data), output / "02_hip_knee_tracking", dpi=args.dpi)
        save_figure(plot_phase(data), output / "03_hip_knee_phase_portraits", dpi=args.dpi)
        save_figure(plot_gait(data), output / "04_gait_contact_rhythm", dpi=args.dpi)
    print(f"{data.time[-1]:.2f} s, fallen={fallen}, outputs in {output}")


if __name__ == "__main__":
    main()
