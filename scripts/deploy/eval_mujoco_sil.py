"""Validate the G1 C++ controller with a CPU TorchScript policy in MuJoCo."""

import argparse
import ctypes as ct
import math
import os
import re
import sys
from enum import IntEnum
from pathlib import Path
from typing import Self

import matplotlib as mpl
import mujoco
import numpy as np
import torch

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.deploy import eval_mujoco
from src.config import G1_XML_PATH, PROJECT_ROOT
from src.deploy import mujoco_sim
from src.deploy.commands import resolve_command_handler
from src.deploy.mujoco_sim import (
    CONTACT_THRESHOLD_N,
    POLICY_JOINT_NAMES,
    TRAINING_DIR,
    G1MujocoDeployer,
    resolve_run_dir,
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
    YELLOW,
    add_panel_label,
    save_figure,
)

_DEPLOY = PROJECT_ROOT / "deploy/g1_sdephs_deploy"
_LIBRARY = _DEPLOY / "build" / ("g1_sdephs_sil.dll" if os.name == "nt" else "g1_sdephs_sil.so")
_WEIGHTS = _DEPLOY / "assets/sdephs_student.bin"
_RUN = "g1_sdephs_w05_sgm005"
_JOINTS = len(POLICY_JOINT_NAMES)


class OutputState(IntEnum):
    """Output states from controller_core.hpp."""

    WAIT_ARM = 0
    DAMPING = 1
    MOVE_TO_DEFAULT = 2
    HOLD_DEFAULT = 3
    POLICY_CONTROL = 4
    EMERGENCY_ZERO_TORQUE = 5


def _load_library(path: Path) -> ct.CDLL:
    """Bind sil_c_api.h with size-checked, contiguous float buffers."""
    lib = ct.CDLL(str(path.resolve()))
    lib.g1_sdephs_last_error.argtypes = []
    lib.g1_sdephs_last_error.restype = ct.c_char_p
    lib.g1_sdephs_create.argtypes = [ct.c_char_p, ct.c_float, ct.c_int]
    lib.g1_sdephs_create.restype = ct.c_void_p
    lib.g1_sdephs_destroy.argtypes = [ct.c_void_p]
    lib.g1_sdephs_destroy.restype = None

    def check(status, func, args):
        if status:
            raise RuntimeError(f"{func.__name__} failed: {lib.g1_sdephs_last_error().decode()}")
        return status

    def bind(name, *args):
        func = getattr(lib, f"g1_sdephs_{name}")
        func.argtypes = [ct.c_void_p, *args]
        func.restype = ct.c_int
        func.errcheck = check

    def vector(size):
        return np.ctypeslib.ndpointer(np.float32, shape=(size,), flags="C_CONTIGUOUS")

    joint, xyz, four, obs = vector(29), vector(3), vector(4), vector(129)
    bind("reset", ct.c_int)
    bind("set_virtual_tau", joint)
    bind("start_move_to_default", ct.c_double, joint)
    bind("start_policy", ct.c_double)
    bind("trigger_estop")
    bind("recover_damping")
    bind("log_open", ct.c_char_p)
    bind("log_write")
    bind("log_close")
    bind("print_status_card", ct.c_double)
    bind("pre_step", joint, joint, joint, four, xyz, xyz, ct.c_float, ct.c_int, obs, four)
    bind(
        "post_step",
        joint,
        ct.c_int,
        ct.c_double,
        joint,
        joint,
        joint,
        joint,
        joint,
        ct.POINTER(ct.c_int),
    )
    return lib


class CppSilController:
    """Own one virtual-PD controller and its reusable policy-order buffers."""

    _handle = None
    _logging = False

    def __init__(self, library: Path = _LIBRARY, weights: Path = _WEIGHTS) -> None:
        self._lib = _load_library(library)
        self._handle = self._lib.g1_sdephs_create(os.fsencode(weights), 2.0, 0)
        if not self._handle:
            raise RuntimeError(self._lib.g1_sdephs_last_error().decode())
        self._tau_est = np.zeros(_JOINTS, np.float32)  # Unused in virtual PD mode.
        self.obs = np.empty(129, np.float32)
        self.reference = np.zeros(4, np.float32)
        self.q_des = np.empty(_JOINTS, np.float32)
        self.kp = np.empty(_JOINTS, np.float32)
        self.kd = np.empty(_JOINTS, np.float32)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        """Release the native handle once."""
        if self._handle:
            try:
                if self._logging:
                    self._lib.g1_sdephs_log_close(self._handle)
            finally:
                self._lib.g1_sdephs_destroy(self._handle)
                self._handle = None

    def open_log(self, path: Path) -> None:
        """Write each completed policy tick to the deployment CSV."""
        self._lib.g1_sdephs_log_open(self._handle, os.fsencode(path))
        self._logging = True

    def print_status_card(self, control_hz: float) -> None:
        """Print the latest native snapshot with the simulated PD rate."""
        self._lib.g1_sdephs_print_status_card(self._handle, control_hz)

    def reset(self, immediate_policy: bool) -> None:
        """Reset the planner and FSM, optionally bypassing startup."""
        self._lib.g1_sdephs_reset(self._handle, immediate_policy)
        self.reference.fill(0)

    def start_move_to_default(self, now_s: float, q: np.ndarray) -> None:
        """Begin interpolation from the measured joint pose."""
        self._lib.g1_sdephs_start_move_to_default(self._handle, now_s, q.astype(np.float32))

    def start_policy(self, now_s: float) -> None:
        """Begin the one-second policy blend."""
        self._lib.g1_sdephs_start_policy(self._handle, now_s)

    def trigger_estop(self) -> None:
        """Request zero torque."""
        self._lib.g1_sdephs_trigger_estop(self._handle)

    def recover_damping(self) -> None:
        """Leave emergency stop in damping mode."""
        self._lib.g1_sdephs_recover_damping(self._handle)

    def set_virtual_tau(self, tau: np.ndarray) -> None:
        """Feed the final saturated substep torque into the next observation."""
        self._lib.g1_sdephs_set_virtual_tau(self._handle, tau.astype(np.float32))

    def pre_step(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        quat_wxyz: np.ndarray,
        gyro: np.ndarray,
        cmd: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Advance the reference and return the current observation."""
        # G1 PR mode has an identity policy-to-DDS mapping in robot_config.hpp.
        self._lib.g1_sdephs_pre_step(
            self._handle,
            q,
            dq,
            self._tau_est,
            quat_wxyz.astype(np.float32),
            gyro.astype(np.float32),
            cmd,
            dt,
            1,
            self.obs,
            self.reference,
        )
        return self.obs

    def post_step(
        self, action: np.ndarray, now_s: float, q: np.ndarray, dq: np.ndarray
    ) -> OutputState:
        """Update action history, target pose and gains for the next PD interval."""
        state = ct.c_int()
        self._lib.g1_sdephs_post_step(
            self._handle,
            action,
            1,
            now_s,
            q,
            dq,
            self.q_des,
            self.kp,
            self.kd,
            ct.byref(state),
        )
        if self._logging:
            self._lib.g1_sdephs_log_write(self._handle)
        return OutputState(state.value)


class SilMujocoDeployer(G1MujocoDeployer):
    """Run the C++ planner and output FSM around the exported policy."""

    def __init__(
        self,
        controller: CppSilController,
        run_path: str = _RUN,
        base_dir: Path = TRAINING_DIR,
        xml_path: Path = G1_XML_PATH,
        *,
        print_card: bool = False,
    ) -> None:
        # The base constructor always builds a Python planner for 129 inputs.
        self.run_dir = resolve_run_dir(run_path, base_dir)
        self.task_name = self.run_dir.relative_to(base_dir.resolve()).parts[0]
        self.command_handler = resolve_command_handler(self.task_name)
        self.command = self.command_handler.clip_command(0, 0, 0)
        self.policy = torch.jit.load(
            str(self.run_dir / "exported/policy.pt"), map_location="cpu"
        ).eval()
        self.planner = controller
        self._print_card = print_card
        self._reference = controller.reference
        self.kp, self.kd = controller.kp, controller.kd

        joints = {
            name: cfg
            for name in POLICY_JOINT_NAMES
            for pattern, cfg in mujoco_sim._JOINT_CONFIGS.items()
            if re.fullmatch(pattern, name)
        }
        self.model = mujoco_sim._build_model(xml_path, joints)
        self.data = mujoco.MjData(self.model)
        self.control_dt = self.control_decimation * self.model.opt.timestep
        self._velocity_alpha = 1 - math.exp(-self.control_dt / 0.25)
        self._ground = self.model.geom("ground").id
        self._left_foot = self._foot_geom_ids("left")
        self._right_foot = self._foot_geom_ids("right")
        self.effort_limit = np.array([cfg.effort_limit for cfg in joints.values()])
        self.q_default = np.array([cfg.default for cfg in joints.values()])
        ids = [self.model.joint(name).id for name in POLICY_JOINT_NAMES]
        self._qpos = self.model.jnt_qposadr[ids]
        self._qvel = self.model.jnt_dofadr[ids]
        self._hip_knee_qpos = self._qpos[[0, 3, 6, 9]]
        self._ctrl = [self.model.actuator(name).id for name in POLICY_JOINT_NAMES]
        self._base = self.data.joint("floating_base_joint")
        self._rotation = self.data.body("pelvis").xmat.reshape(3, 3)
        self.tau = np.zeros(_JOINTS)
        self.peak_tau = np.zeros(_JOINTS)
        self.reset()

    def reset(self, immediate_policy: bool = True) -> None:
        """Reset the physical state and native controller on the same tick."""
        mujoco.mj_resetData(self.model, self.data)
        self._base.qpos[:] = [0, 0, 0.80, 1, 0, 0, 0]
        self.data.qpos[self._qpos] = self.q_default
        self.tau.fill(0)
        self.peak_tau.fill(0)
        self._forward_speed = self.filtered_vx = self.filtered_wz = 0.0
        self.planner.reset(immediate_policy)
        self._next_card_s = 0.0
        self.state = OutputState.POLICY_CONTROL if immediate_policy else OutputState.WAIT_ARM
        mujoco.mj_forward(self.model, self.data)

    @torch.inference_mode()
    def step(self) -> None:
        """Advance one policy tick and feed back the last motor torques."""
        q = self.data.qpos[self._qpos].astype(np.float32)
        dq = self.data.qvel[self._qvel].astype(np.float32)
        obs = self.planner.pre_step(
            q, dq, self._base.qpos[3:7], self._base.qvel[3:6], self.command, self.control_dt
        )
        action = self.policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        self.state = self.planner.post_step(action, self.data.time, q, dq)
        # Round to the nearest policy tick to avoid floating-point drift.
        if (
            self._print_card
            and self.data.time + self.control_dt / 2 >= self._next_card_s
        ):
            self.planner.print_status_card(1.0 / self.model.opt.timestep)
            self._next_card_s += 0.5
        for _ in range(self.control_decimation):
            q = self.data.qpos[self._qpos]
            dq = self.data.qvel[self._qvel]
            torque = self.kp * (self.planner.q_des - q) - self.kd * dq
            np.clip(torque, -self.effort_limit, self.effort_limit, out=self.tau)
            np.maximum(self.peak_tau, np.abs(self.tau), out=self.peak_tau)
            self.data.ctrl[self._ctrl] = self.tau
            mujoco.mj_step(self.model, self.data)
        self.planner.set_virtual_tau(self.tau)
        mujoco.mj_kinematics(self.model, self.data)
        yaw = self.yaw
        dx, dy = self._base.qvel[:2]
        self._forward_speed = math.cos(yaw) * dx + math.sin(yaw) * dy
        self.filtered_vx += self._velocity_alpha * (self.forward_speed - self.filtered_vx)
        self.filtered_wz += self._velocity_alpha * (self.yaw_rate - self.filtered_wz)

    def _handle_key(self, key: int) -> None:
        """Apply viewer input without printing the command."""
        import glfw

        vx, vy, wz = self.command.tolist()
        if key in (glfw.KEY_W, glfw.KEY_UP):
            vx += 0.1
        elif key in (glfw.KEY_S, glfw.KEY_DOWN):
            vx -= 0.1
        elif key in (glfw.KEY_A, glfw.KEY_LEFT):
            wz += 0.1
        elif key in (glfw.KEY_D, glfw.KEY_RIGHT):
            wz -= 0.1
        elif key == glfw.KEY_SPACE:
            vx = vy = wz = 0.0
        elif key == glfw.KEY_R:
            self.reset()
        else:
            return
        self.command = self.command_handler.clip_command(round(vx, 6), vy, round(wz, 6))


def _compare_summary(summary: str, baseline: Path) -> None:
    """Compare matched plateau values at the precision of the Markdown tables."""

    def metrics(markdown: str) -> dict[tuple[str, str], float]:
        rows = [
            [cell.strip() for cell in line.strip("|").split("|")]
            for line in markdown.splitlines()
            if line.startswith("|")
        ]
        return {
            (name, column): float(value)
            for name, *values in rows[2:]
            for column, value in zip(rows[0][1:], values, strict=True)
            if value != "—"
        }

    sil = metrics(summary)
    python = metrics(baseline.read_text(encoding="utf-8"))
    diffs = {key: abs(value - python[key]) for key, value in sil.items() if key in python}
    if not diffs:
        print("No shared plateau metrics with the Python baseline.")
        return
    key = max(diffs, key=diffs.get)
    print(
        f"Max absolute difference vs Python = {diffs[key]:.4g} ({key[0]}, {key[1]}, "
        f"SIL {sil[key]:g} vs Python {python[key]:g})"
    )


def benchmark(
    sim: SilMujocoDeployer, out_dir: Path | None, dpi: int = 300, *, verbose_fsm: bool = False
) -> None:
    """Run the 33 s benchmark and physical FSM test, then export five figures."""
    output = out_dir or sim.run_dir / "sim2sim_sil_eval"
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "eval_summary.md"
    baseline = sim.run_dir / "sim2sim_eval"
    baseline_summary = baseline / "eval_summary.md"
    if summary_path.resolve() == baseline_summary.resolve():
        raise ValueError("Choose an output directory separate from the Python baseline")
    data, fallen = eval_mujoco.evaluate(sim)
    eval_mujoco.save_csv(data, output / "telemetry.csv")
    eval_mujoco.write_summary(data, fallen, summary_path)
    summary = summary_path.read_text(encoding="utf-8")
    print(summary)
    if baseline_summary.is_file():
        _compare_summary(summary, baseline_summary)
    if fallen:
        raise SystemExit(f"FAIL: fell at {data.time[-1]:.2f} s")

    # Preserve the 400 Hz walk-to-run peaks before the FSM reset.
    utilization = 100 * sim.peak_tau / sim.effort_limit
    fsm = check_fsm(sim, verbose=verbose_fsm)
    with plt.rc_context(PUB_STYLE):
        save_figure(eval_mujoco.plot_velocity(data), output / "01_velocity_tracking", dpi=dpi)
        save_figure(eval_mujoco.plot_joints(data), output / "02_hip_knee_tracking", dpi=dpi)
        save_figure(eval_mujoco.plot_phase(data), output / "03_hip_knee_phase_portraits", dpi=dpi)
        save_figure(eval_mujoco.plot_gait(data), output / "04_gait_contact_rhythm", dpi=dpi)
        fig = plot_verification(data, baseline / "telemetry.csv", utilization, fsm)
        save_figure(fig, output / "05_sil_parity_and_fsm", dpi=dpi)
    print(f"Saved SIL benchmark and FSM figures in {output}")


def check_fsm(sim: SilMujocoDeployer, *, verbose: bool = True) -> np.recarray:
    """Verify the physical FSM sequence and sample every control interval."""
    rows = []

    def check(passed: bool, metrics: str) -> None:
        message = f"{sim.data.time:.2f} s {sim.state.name}  {metrics}"
        if not passed:
            raise SystemExit(f"FAIL  {message}")
        if verbose:
            print(f"PASS  {message}")

    def step() -> None:
        sim.step()
        if sim.fallen:
            check(False, "fallen=True")
        rows.append(
            (
                sim.data.time,
                sim.state,
                sim.base_height,
                math.degrees(sim.tilt_rad),
                sim.filtered_vx,
                np.max(np.abs(sim.tau)),
            )
        )

    def advance(seconds: float) -> None:
        for _ in range(round(seconds / sim.control_dt)):
            step()

    sim.reset(immediate_policy=False)
    sim.command = sim.command_handler.clip_command(0, 0, 0)
    shoulders = [
        POLICY_JOINT_NAMES.index(f"{side}_shoulder_pitch_joint") for side in ("left", "right")
    ]
    sim.data.qpos[sim._qpos[shoulders]] += 0.05
    mujoco.mj_forward(sim.model, sim.data)
    core = sim.planner
    start_q = sim.data.qpos[sim._qpos]
    core.start_move_to_default(sim.data.time, start_q)
    # Fixed joint PD alone tips forward. A temporary pelvis tether keeps the
    # center of mass over the ankles until the five-second move ends.
    ankle_x = sim.data.body("left_ankle_roll_link").xpos[0]
    support = sim.data.body("pelvis").xfrc_applied
    for tick in range(round(5.0 / sim.control_dt)):
        support[0] = 2000 * (ankle_x - sim.data.subtree_com[0, 0]) - 300 * sim._base.qvel[0]
        step()
        if tick == 0:
            check(
                sim.state == OutputState.MOVE_TO_DEFAULT and np.allclose(core.q_des, start_q),
                "shoulder offset=0.05 rad  pelvis tether for 5 s",
            )
    support.fill(0)
    advance(0.2)
    tilt = math.degrees(sim.tilt_rad)
    check(
        sim.state == OutputState.HOLD_DEFAULT
        and tilt < 10
        and sim.base_height > 0.7
        and min(sim.foot_normal_forces()) > CONTACT_THRESHOLD_N
        and np.allclose(core.q_des, sim.q_default),
        f"height={sim.base_height:.3f} m  tilt={tilt:.2f} deg  support off",
    )
    core.start_policy(sim.data.time)
    step()
    blend_started_at_default = np.allclose(core.q_des, sim.q_default)
    advance(1.0 - sim.control_dt)
    check(
        sim.state == OutputState.POLICY_CONTROL
        and blend_started_at_default
        and not np.allclose(core.q_des, sim.q_default),
        "1 s blend  support off",
    )
    sim.command = sim.command_handler.clip_command(0.8, 0, 0)
    advance(3.0)
    check(
        sim.state == OutputState.POLICY_CONTROL and abs(sim.filtered_vx - 0.8) < 0.2,
        f"3 s walk  filtered vx={sim.filtered_vx:.3f} m/s  fallen={sim.fallen}",
    )
    core.trigger_estop()
    step()
    check(
        sim.state == OutputState.EMERGENCY_ZERO_TORQUE
        and not (sim.kp.any() or sim.kd.any() or sim.tau.any()),
        f"max |torque|={np.max(np.abs(sim.tau)):.3f} Nm",
    )
    core.recover_damping()
    step()
    check(
        sim.state == OutputState.DAMPING and not sim.kp.any() and np.all(sim.kd == 8),
        f"kp={np.unique(sim.kp)}  kd={np.unique(sim.kd)}",
    )
    return np.rec.fromrecords(rows, names="time,state,height,tilt_deg,vx_filt,max_tau_nm")


def _right_axis(ax: Axes, label: str) -> Axes:
    """Match the secondary scale to its trace."""
    right = ax.twinx()
    right.set_ylabel(label, color=ORANGE)
    right.tick_params(axis="y", colors=ORANGE)
    right.spines["right"].set_visible(True)
    right.spines["right"].set_color(ORANGE)
    return right


def _plot_parity(ax: Axes, data: np.recarray, baseline: Path) -> None:
    """Compare the two planners at matching control ticks and commands."""
    eval_mujoco.time_axis(ax, data.time[-1], "a")
    ax.set(xlabel="Time (s)", ylabel=r"Filtered $v_x$ (m/s)")
    ax.plot(data.time, data.vx_filt, color=BLUE, label="C++ SIL")
    if not baseline.is_file():
        ax.set_title("C++ SIL only (Python telemetry unavailable)", color=INK)
        return

    refs = [f"{joint}_ref_deg" for joint in eval_mujoco.JOINTS]
    schedule = ["time", "cmd_vx", "cmd_wz"]
    python = np.genfromtxt(
        baseline, delimiter=",", names=True, usecols=[*schedule, "vx_filt", *refs]
    )
    if len(python) != len(data) or any(not np.allclose(python[key], data[key]) for key in schedule):
        raise ValueError(f"Python telemetry does not match the SIL schedule: {baseline}")
    # Restore the planner's float32 precision after the CSV round trip.
    error = np.maximum.reduce([np.abs(data[key] - python[key].astype(np.float32)) for key in refs])
    ax.plot(data.time, python["vx_filt"], "--", color=INK, lw=1.3, label="Python")
    right = _right_axis(ax, "Max. reference error (°)")
    right.plot(data.time, error, color=ORANGE, lw=0.9, label="Max. absolute error (4 joints)")
    right.set_ylim(bottom=0)
    ax.set_title(f"Peak error {error.max():.6f}°", loc="right", color=INK, fontsize=10)
    ax.legend(handles=ax.lines + right.lines, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)


def _plot_utilization(ax: Axes, utilization: np.ndarray) -> None:
    """Pool normalized peaks in policy order, including all waist and arm motors."""
    add_panel_label(ax, "b")
    labels = (
        "Hip Pitch",
        "Hip Roll",
        "Hip Yaw",
        "Knee",
        "Ankle Pitch",
        "Ankle Roll",
        "Waist",
        "Arms",
    )
    legs = np.maximum(utilization[:6], utilization[6:12])
    peaks = [*legs, utilization[12:15].max(), utilization[15:].max()]
    bars = ax.bar(labels, peaks, width=0.62, color=[RED if p >= 100 else BLUE for p in peaks])
    ax.bar_label(bars, fmt="%.1f%%", padding=4, color=INK, fontsize=9.5)
    ax.axhline(100, color=RED, ls="--", lw=1.3, label="100% saturation")
    ax.set_title("Peak torque utilization during the 33 s benchmark", color=INK)
    ax.set(ylabel="Effort limit (%)", ylim=(0, 118), yticks=np.arange(0, 101, 20))
    ax.grid(axis="y")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1))


def _plot_fsm(ax: Axes, fsm: np.recarray) -> None:
    """Show end-of-step measurements and magnify the two final 20 ms states."""
    add_panel_label(ax, "c")
    ax.set_title("FSM test (tethered for first 5 s)", loc="right", color=INK, fontsize=10)
    ax.set(xlabel="Time (s)", ylabel=r"Height (m), $v_x$ (m/s)", xlim=(0, fsm.time[-1]))
    ax.plot(fsm.time, fsm.height, color=BLUE, lw=1.6, label="Base height")
    ax.plot(fsm.time, fsm.vx_filt, color=INK, lw=1.6, ls="--", label=r"Filtered $v_x$")
    ax.set_ylim(top=max(fsm.height.max(), fsm.vx_filt.max()) + 0.25)
    ax.grid(axis="y")
    right = _right_axis(ax, r"Max. $|\tau|$ (Nm)")
    right.step(fsm.time, fsm.max_tau_nm, where="pre", color=ORANGE, lw=1.2, label="Peak torque")
    peak = fsm.max_tau_nm.max()
    right.set_ylim(0, 1.25 * peak)
    ax.legend(handles=ax.lines + right.lines, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)

    detail = ax.inset_axes([0.12, 0.36, 0.29, 0.30])
    detail.step(fsm.time[-3:], fsm.max_tau_nm[-3:], where="pre", color=ORANGE, lw=1.5)
    detail.set(
        xlim=(fsm.time[-3], fsm.time[-1]), xticks=fsm.time[-3:], yticks=[0, fsm.max_tau_nm[-1]]
    )
    detail.set_ylim(-0.1 * peak, 1.5 * peak)
    detail.tick_params(labelsize=8)
    detail.set_ylabel("Nm", fontsize=8, color=ORANGE)
    for state, label, color in (
        (OutputState.MOVE_TO_DEFAULT, "MOVE", SKY),
        (OutputState.HOLD_DEFAULT, "HOLD", YELLOW),
        (OutputState.POLICY_CONTROL, "POLICY", GREEN),
        (OutputState.EMERGENCY_ZERO_TORQUE, "ESTOP", RED),
        (OutputState.DAMPING, "DAMP", PURPLE),
    ):
        for start, width in eval_mujoco.intervals(fsm.time, fsm.state == state):
            ax.axvspan(start, start + width, color=color, alpha=0.13, lw=0)
            target = ax
            if state in (OutputState.EMERGENCY_ZERO_TORQUE, OutputState.DAMPING):
                detail.axvspan(start, start + width, color=color, alpha=0.2, lw=0)
                target = detail
            target.text(
                start + width / 2,
                0.94,
                label,
                transform=target.get_xaxis_transform(),
                ha="center",
                va="top",
                color=INK,
                fontsize=8.5,
                weight="bold",
            )


def plot_verification(
    data: np.recarray, baseline: Path, utilization: np.ndarray, fsm: np.recarray
) -> Figure:
    """Combine planner parity, torque headroom and physical FSM verification."""
    fig, (parity, torque, timeline) = plt.subplots(
        3, figsize=(11, 9), height_ratios=(1, 0.85, 1.15), layout="constrained"
    )
    _plot_parity(parity, data, baseline)
    _plot_utilization(torque, utilization)
    _plot_fsm(timeline, fsm)
    return fig


def main() -> None:
    """Run both verification passes or the interactive viewer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path", nargs="?", default=_RUN, help="Training-relative run")
    parser.add_argument("--base-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--xml", type=Path, default=G1_XML_PATH)
    parser.add_argument("--lib", type=Path, default=_LIBRARY)
    parser.add_argument("--weights", type=Path, default=_WEIGHTS)
    parser.add_argument(
        "--cpp-log", type=Path, help="Write the C++ deployment CSV"
    )
    parser.add_argument(
        "--print-card",
        action="store_true",
        help="Print C++ cards every 0.5 simulated seconds (default in viewer)",
    )
    parser.add_argument("--out-dir", type=Path, help="Benchmark output directory")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default 300)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--test-fsm", action="store_true", help="Report each FSM check after the 33 s benchmark"
    )
    modes.add_argument("--viewer", action="store_true", help="Play with WASD or arrow keys")
    parser.add_argument(
        "--vx", type=float, default=0.0, help="Initial viewer speed in m/s"
    )
    parser.add_argument("--wz", type=float, default=0.0, help="Initial viewer yaw rate in rad/s")
    parser.add_argument(
        "--duration", type=float, default=0.0, help="Viewer seconds (0 for unlimited)"
    )
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if not all(map(math.isfinite, (args.vx, args.wz, args.duration))) or args.duration < 0:
        parser.error("Viewer commands must be finite and duration nonnegative")

    torch.set_num_threads(1)
    with CppSilController(args.lib, args.weights) as controller:
        sim = SilMujocoDeployer(
            controller,
            args.run_path,
            args.base_dir,
            args.xml,
            print_card=args.viewer or args.print_card,
        )
        if args.cpp_log is not None:
            controller.open_log(args.cpp_log)
        if args.viewer:
            sim.run_viewer(args.vx, 0.0, args.wz, args.duration)
        else:
            benchmark(sim, args.out_dir, args.dpi, verbose_fsm=args.test_fsm)


if __name__ == "__main__":
    main()
