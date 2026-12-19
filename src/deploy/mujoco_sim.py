"""Deploy a Newton-trained Unitree G1 policy in MuJoCo."""

import math
import re
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np
import torch

from src.config import G1_XML_PATH, OUTPUTS_DIR

from .commands import resolve_command_handler

TRAINING_DIR = OUTPUTS_DIR / "training"

# Newton MJWarp depth-first order, shared by observations and actions.
POLICY_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


class _JointConfig(NamedTuple):
    kp: float
    kd: float
    effort_limit: float
    armature: float
    default: float = 0.0


_JOINT_CONFIGS = {
    ".*_hip_pitch_joint": _JointConfig(100, 2.5, 88, 0.03, -0.1),
    ".*_hip_(roll|yaw)_joint": _JointConfig(100, 2.5, 88, 0.03),
    ".*_knee_joint": _JointConfig(200, 5, 139, 0.03, 0.3),
    ".*_ankle_pitch_joint": _JointConfig(20, 0.2, 50, 0.03, -0.2),
    ".*_ankle_roll_joint": _JointConfig(20, 0.1, 50, 0.03),
    "waist_yaw_joint": _JointConfig(200, 5, 88, 0.001),
    "waist_(roll|pitch)_joint": _JointConfig(200, 5, 50, 0.001),
    ".*_(shoulder_.*|elbow|wrist_.*)_joint": _JointConfig(40, 1, 300, 0.001),
}


def resolve_run_dir(run_path: str | Path, base_dir: str | Path = TRAINING_DIR) -> Path:
    """Resolve a slash- or backslash-separated run under the training directory."""
    path = Path(str(run_path).replace("\\", "/").lstrip("/"))
    if path.parts[:2] == ("outputs", "training"):
        path = path.relative_to("outputs/training")
    if path.anchor or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a training-relative run path, got {run_path!r}")
    return Path(base_dir).resolve() / path


def _add_scene(spec: mujoco.MjSpec) -> None:
    """Add a subtly checkered floor and sunlight to the robot spec."""
    spec.add_texture(
        name="tiles",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=256,
        height=256,
        rgb1=[0.30, 0.34, 0.37],
        rgb2=[0.37, 0.41, 0.44],
    )
    material = spec.add_material(name="floor", texuniform=True, texrepeat=[1, 1])
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0, 0, 0],
        size=[0, 0, 1],
        friction=[1.0, 0.005, 0.0001],
        material="floor",
    )
    spec.worldbody.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 4], dir=[-0.4, 0.2, -1]
    )


def _build_model(xml_path: Path, joints: dict[str, _JointConfig]) -> mujoco.MjModel:
    """Compile the unmodified robot XML with direct torque motors."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.option.timestep = 0.0025
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    _add_scene(spec)
    for name, cfg in joints.items():
        spec.joint(name).armature = cfg.armature
        motor = spec.add_actuator(
            name=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            target=name,
            ctrllimited=True,
            ctrlrange=[-cfg.effort_limit, cfg.effort_limit],
        )
        motor.set_to_motor()
    return spec.compile()


class G1MujocoDeployer:
    """Run a 50 Hz G1 policy with 400 Hz joint PD control."""

    control_decimation = 8

    def __init__(
        self,
        run_path: str | Path,
        base_dir: str | Path = TRAINING_DIR,
        xml_path: str | Path = G1_XML_PATH,
    ) -> None:
        self.run_dir = resolve_run_dir(run_path, base_dir)
        self.task_name = self.run_dir.relative_to(Path(base_dir).resolve()).parts[0]
        self.command_handler = resolve_command_handler(self.task_name)
        policy_path = self.run_dir / "exported" / "policy.pt"
        self.policy = torch.jit.load(str(policy_path), map_location="cpu").eval()

        joints = {
            name: cfg
            for name in POLICY_JOINT_NAMES
            for pattern, cfg in _JOINT_CONFIGS.items()
            if re.fullmatch(pattern, name)
        }
        self.model = _build_model(Path(xml_path), joints)
        self.data = mujoco.MjData(self.model)
        self.control_dt = self.control_decimation * self.model.opt.timestep
        self.kp = np.array([cfg.kp for cfg in joints.values()])
        self.kd = np.array([cfg.kd for cfg in joints.values()])
        self.effort_limit = np.array([cfg.effort_limit for cfg in joints.values()])
        self.q_default = np.array([cfg.default for cfg in joints.values()])

        ids = [self.model.joint(name).id for name in POLICY_JOINT_NAMES]
        self._qpos = self.model.jnt_qposadr[ids]
        self._qvel = self.model.jnt_dofadr[ids]
        self._ctrl = [self.model.actuator(name).id for name in POLICY_JOINT_NAMES]
        self._base = self.data.joint("floating_base_joint")
        self._rotation = self.data.body("pelvis").xmat.reshape(3, 3)
        self.command = self.command_handler.clip_command(0, 0, 0)
        self.last_action = np.zeros(len(joints), dtype=np.float32)
        self.tau = np.zeros(len(joints))
        self.reset()

    def reset(self) -> None:
        """Restore the training pose and clear control history, keeping the command."""
        mujoco.mj_resetData(self.model, self.data)
        self._base.qpos[:] = [0, 0, 0.80, 1, 0, 0, 0]
        self.data.qpos[self._qpos] = self.q_default
        self.last_action.fill(0)
        self.tau.fill(0)
        mujoco.mj_forward(self.model, self.data)

    def _observation(self) -> np.ndarray:
        """Pack the 125 policy inputs in Newton observation order."""
        return np.concatenate(
            (
                self._base.qvel[3:6] * 0.2,
                -self._rotation[2],  # R.T @ [0, 0, -1]
                self.command,
                self.data.qpos[self._qpos] - self.q_default,
                self.data.qvel[self._qvel] * 0.05,
                self.tau * 0.01,
                self.last_action,
            ),
            dtype=np.float32,
        )

    @torch.inference_mode()
    def step(self) -> None:
        """Infer one target pose and update saturated torques at every physics step."""
        obs = torch.from_numpy(self._observation()).unsqueeze(0)
        action = self.policy(obs).squeeze(0).numpy()
        np.clip(action, -5.0, 5.0, out=self.last_action)
        target = self.q_default + 0.25 * self.last_action
        for _ in range(self.control_decimation):
            q = self.data.qpos[self._qpos]
            qd = self.data.qvel[self._qvel]
            torque = self.kp * (target - q) - self.kd * qd
            np.clip(torque, -self.effort_limit, self.effort_limit, out=self.tau)
            self.data.ctrl[self._ctrl] = self.tau
            mujoco.mj_step(self.model, self.data)
        # mj_step integrates qpos after computing body transforms.
        mujoco.mj_kinematics(self.model, self.data)

    def run_headless(self, vx: float, vy: float, wz: float, duration: float) -> dict:
        """Measure tracking at policy ticks until the horizon or a training fall condition."""
        if duration <= 0:
            raise ValueError("Headless duration must be positive")
        self.reset()
        self.command = self.command_handler.clip_command(vx, vy, wz)
        totals = np.zeros(4)
        steps = 0
        while steps * self.control_dt < duration:
            self.step()
            steps += 1
            # Training measures forward speed in the yaw-only frame.
            yaw = math.atan2(self._rotation[1, 0], self._rotation[0, 0])
            dx, dy = self._base.qvel[:2]
            forward = math.cos(yaw) * dx + math.sin(yaw) * dy
            height = self._base.qpos[2]
            totals += (forward, abs(forward - self.command[0]), self._base.qvel[5], height)
            fallen = height < 0.2 or self._rotation[2, 2] < math.cos(0.8)
            if fallen:
                break
        mean_vx, vx_mae, mean_wz, mean_height = (totals / steps).tolist()
        return {
            "steps": steps,
            "sim_time": self.data.time,
            "fallen": bool(fallen),
            "mean_vx": mean_vx,
            "vx_mae": vx_mae,
            "mean_wz": mean_wz,
            "mean_height": mean_height,
        }

    def _handle_key(self, key: int) -> None:
        """Apply viewer input on the simulation thread."""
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
        print(self.command_handler.describe(self.command))

    def run_viewer(self, vx: float, vy: float, wz: float, duration: float = 0.0) -> None:
        """Play at real-time speed, indefinitely when duration is zero."""
        from mujoco import viewer

        self.reset()
        self.command = self.command_handler.clip_command(vx, vy, wz)
        print("W/S: speed | A/D: yaw | Arrow keys: same | Space: stop | R: reset")
        print(self.command_handler.describe(self.command))
        keys: deque[int] = deque()
        with viewer.launch_passive(self.model, self.data, key_callback=keys.append) as window:
            with window.lock():
                window.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                window.cam.trackbodyid = self.model.body("pelvis").id
                window.cam.distance = 2.5
                window.cam.azimuth = 125
                window.cam.elevation = -15
                window.opt.geomgroup[3] = 0  # Hide collision geometry.
            start = time.perf_counter()
            steps = 0
            while window.is_running() and (duration == 0 or steps * self.control_dt < duration):
                with window.lock():
                    while keys:
                        self._handle_key(keys.popleft())
                    self.step()
                window.sync()
                steps += 1
                time.sleep(max(0.0, start + steps * self.control_dt - time.perf_counter()))
