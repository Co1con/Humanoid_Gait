"""Deploy a Newton-trained Unitree G1 policy in MuJoCo."""

import importlib.util
import math
import re
import sys
import time
from collections import deque
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import mujoco
import numpy as np
import torch

from src.config import G1_XML_PATH, OUTPUTS_DIR, SAGITTAL_INDICES

from .commands import resolve_command_handler
from .hud import GaitHudOverlay

if TYPE_CHECKING:
    from humanoid_gait_rl.planners.sd_ephs import SDEPHSPlanner

TRAINING_DIR = OUTPUTS_DIR / "training"
CONTACT_THRESHOLD_N = 5.0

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
    spec.option.timestep = 0.002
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


def build_reference_planner(device: str) -> "SDEPHSPlanner":
    """Build a single-environment SD-EPHS planner on the requested device."""
    if importlib.util.find_spec("humanoid_gait_rl") is None:
        training_src = Path(__file__).resolve().parents[1] / "training"
        sys.path.insert(0, str(training_src / "humanoid_gait_rl" / "src"))
    from humanoid_gait_rl.planners.sd_ephs import SDEPHSPlannerCfg

    # The phase table is built before the planner calls .to(device).
    with torch.device(device):
        return SDEPHSPlannerCfg(num_envs=1).build(device)


class G1MujocoDeployer:
    """Run a 50 Hz G1 policy with 500 Hz joint PD control."""

    control_decimation = 10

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
        self.obs_dim = next((p.shape[1] for p in self.policy.parameters() if p.ndim == 2), None)
        if self.obs_dim not in (125, 127, 129):
            raise ValueError(f"Expected 125, 127, or 129 policy inputs, got {self.obs_dim}")

        self.planner = None
        if self.obs_dim == 129:
            self._planner_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.planner = build_reference_planner(self._planner_device)
            self._reference = np.zeros(4, dtype=np.float32)
        else:
            self._reference = np.empty(0, dtype=np.float32)
        if self.obs_dim == 127:
            self._dwl_cycle_time = 0.64
            self._gait_phase = np.zeros(2, dtype=np.float32)

        joints = {
            name: cfg
            for name in POLICY_JOINT_NAMES
            for pattern, cfg in _JOINT_CONFIGS.items()
            if re.fullmatch(pattern, name)
        }
        self.model = _build_model(Path(xml_path), joints)
        self.data = mujoco.MjData(self.model)
        self.control_dt = self.control_decimation * self.model.opt.timestep
        self._velocity_alpha = 1 - math.exp(-self.control_dt / 0.25)
        self._ground = self.model.geom("ground").id
        self._pelvis_id = self.model.body("pelvis").id
        self._left_foot_body_id = self.model.body("left_ankle_roll_link").id
        self._right_foot_body_id = self.model.body("right_ankle_roll_link").id
        self._left_foot = self._foot_geom_ids("left")
        self._right_foot = self._foot_geom_ids("right")
        self.kp = np.array([cfg.kp for cfg in joints.values()])
        self.kd = np.array([cfg.kd for cfg in joints.values()])
        self.effort_limit = np.array([cfg.effort_limit for cfg in joints.values()])
        self.q_default = np.array([cfg.default for cfg in joints.values()])

        ids = [self.model.joint(name).id for name in POLICY_JOINT_NAMES]
        self._qpos = self.model.jnt_qposadr[ids]
        self._sagittal_qpos = self._qpos[list(SAGITTAL_INDICES)]
        self._hip_knee_qpos = self._sagittal_qpos[[0, 1, 3, 4]]
        self._qvel = self.model.jnt_dofadr[ids]
        self._ctrl = [self.model.actuator(name).id for name in POLICY_JOINT_NAMES]
        self._base = self.data.joint("floating_base_joint")
        self._rotation = self.data.xmat[self._pelvis_id].reshape(3, 3)
        self.command = self.command_handler.clip_command(0, 0, 0)
        self.last_action = np.zeros(len(joints), dtype=np.float32)
        self.tau = np.zeros(len(joints))
        self.reset()

    def _foot_geom_ids(self, side: str) -> set[int]:
        """Resolve the collision geoms for one foot at startup."""
        pattern = f"{side}_foot*_collision"
        ids = {i for i in range(self.model.ngeom) if fnmatchcase(self.model.geom(i).name, pattern)}
        if not ids:
            raise ValueError(f"No collision geoms matching {pattern}")
        return ids

    def foot_normal_forces(self) -> tuple[float, float]:
        """Sum positive ground normal forces per foot in newtons, left then right."""
        return self._foot_forces(vertical=False)

    def foot_vertical_grf_world(self) -> tuple[float, float]:
        """Sum upward world-frame ground forces in newtons, left then right."""
        return self._foot_forces(vertical=True)

    def _foot_forces(self, vertical: bool) -> tuple[float, float]:
        left = right = 0.0
        force = np.empty(6)
        for i, contact in enumerate(self.data.contact[: self.data.ncon]):
            if contact.geom1 == self._ground:
                foot = contact.geom2
            elif contact.geom2 == self._ground:
                foot = contact.geom1
            else:
                continue
            if foot not in self._left_foot and foot not in self._right_foot:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force)
            if vertical:
                # Contact axes are rows. MuJoCo reports the force on geom2.
                world = contact.frame.reshape(3, 3).T @ force[:3]
                component = world[2] if contact.geom1 == self._ground else -world[2]
            else:
                component = force[0]
            contribution = max(0.0, float(component))
            if foot in self._left_foot:
                left += contribution
            else:
                right += contribution
        return left, right

    def foot_air_states(self) -> tuple[bool, bool, bool]:
        """Return left air, right air and flight using a 5 N normal force threshold."""
        left, right = self.foot_normal_forces()
        left_air = left <= CONTACT_THRESHOLD_N
        right_air = right <= CONTACT_THRESHOLD_N
        return left_air, right_air, left_air and right_air

    def hip_knee_angles(self) -> np.ndarray:
        """Return hip pitch and knee angles in radians, left pair then right pair."""
        return self.data.qpos[self._hip_knee_qpos]

    def sagittal_leg_angles(self) -> np.ndarray:
        """Return hip pitch, knee and ankle pitch in radians, left then right."""
        return self.data.qpos[self._sagittal_qpos]

    def pelvis_pitch(self) -> float:
        """Return sagittal pelvis pitch in radians."""
        return math.atan2(
            -self._rotation[2, 0], math.hypot(self._rotation[2, 1], self._rotation[2, 2])
        )

    @property
    def total_mass(self) -> float:
        """Return total model mass in kilograms."""
        return float(np.sum(self.model.body_mass))

    @property
    def reference_angles(self) -> np.ndarray:
        """Return planner angles in radians or an empty array without a planner."""
        return self._reference.copy()

    @property
    def forward_speed(self) -> float:
        """Return unfiltered heading-frame forward speed in m/s."""
        return self._forward_speed

    @property
    def yaw(self) -> float:
        """Return pelvis heading in radians relative to the world x-axis."""
        return math.atan2(self._rotation[1, 0], self._rotation[0, 0])

    @property
    def yaw_rate(self) -> float:
        """Return unfiltered base angular velocity about local z in rad/s."""
        return float(self._base.qvel[5])

    @property
    def base_height(self) -> float:
        """Return base height above ground in meters."""
        return float(self._base.qpos[2])

    @property
    def tilt_rad(self) -> float:
        """Return the angle between the pelvis and world vertical axes."""
        return math.acos(np.clip(self._rotation[2, 2], -1.0, 1.0))

    @property
    def fallen(self) -> bool:
        """Check the training height and tilt termination conditions."""
        return self.base_height < 0.2 or self._rotation[2, 2] < math.cos(0.8)

    def reset(self) -> None:
        """Restore the training pose and clear control history, keeping the command."""
        mujoco.mj_resetData(self.model, self.data)
        self._base.qpos[:] = [0, 0, 0.80, 1, 0, 0, 0]
        self.data.qpos[self._qpos] = self.q_default
        self.last_action.fill(0)
        self.tau.fill(0)
        self._forward_speed = 0.0
        self.filtered_vx = 0.0
        self.filtered_wz = 0.0
        if self.obs_dim == 127:
            self._step_count = 0
            self._gait_phase.fill(0)
        if self.planner is not None:
            self.planner.reset(torch.tensor([0], device=self._planner_device))
            self._reference.fill(0)
        mujoco.mj_forward(self.model, self.data)

    def _observation(self) -> np.ndarray:
        """Pack proprioception with the optional gait clock or reference angles."""
        return np.concatenate(
            (
                self._base.qvel[3:6] * 0.2,
                -self._rotation[2],  # R.T @ [0, 0, -1]
                self.command,
                self.data.qpos[self._qpos] - self.q_default,
                self.data.qvel[self._qvel] * 0.05,
                self.tau * 0.01,
                self.last_action,
                self._gait_phase if self.obs_dim == 127 else self._reference,
            ),
            dtype=np.float32,
        )

    def _update_forward_speed(self) -> None:
        # mj_step integrates qpos after computing body transforms.
        mujoco.mj_kinematics(self.model, self.data)
        yaw = self.yaw
        dx, dy = self._base.qvel[:2]
        self._forward_speed = math.cos(yaw) * dx + math.sin(yaw) * dy

    @torch.inference_mode()
    def step(self, record_substeps: bool = False) -> dict[str, np.ndarray] | None:
        """Advance one policy tick, optionally recording physics-rate telemetry."""
        if self.obs_dim == 127:
            cycle = self._dwl_cycle_time
            phase = ((self._step_count * self.control_dt) % cycle) / cycle
            angle = 2.0 * math.pi * phase
            vx, vy, wz = map(float, self.command)
            moving = math.hypot(vx, vy) > 0.1 or abs(wz) > 0.1
            self._gait_phase[:] = (math.sin(angle), math.cos(angle)) if moving else 0.0
        if self.planner is not None:
            cmd = torch.as_tensor(self.command, device=self._planner_device).unsqueeze(0)
            reference = self.planner.step(cmd[:, 0], cmd[:, 2], self.control_dt)
            self._reference[:] = reference[0].cpu().numpy()
        obs = torch.from_numpy(self._observation()).unsqueeze(0)
        action = self.policy(obs).squeeze(0).numpy()
        np.clip(action, -5.0, 5.0, out=self.last_action)
        target = self.q_default + 0.25 * self.last_action
        if record_substeps:
            samples = {
                key: np.empty(self.control_decimation)
                for key in ("pos_power", "tau_sq_mean", "fz_left", "fz_right", "vx_raw", "yaw")
            }
            for key in ("com_xyz", "com_vxyz"):
                samples[key] = np.empty((self.control_decimation, 3))
            for key in ("foot_l_xy", "foot_r_xy"):
                samples[key] = np.empty((self.control_decimation, 2))
        for i in range(self.control_decimation):
            q = self.data.qpos[self._qpos]
            qd = self.data.qvel[self._qvel]
            torque = self.kp * (target - q) - self.kd * qd
            np.clip(torque, -self.effort_limit, self.effort_limit, out=self.tau)
            self.data.ctrl[self._ctrl] = self.tau
            if record_substeps:
                samples["pos_power"][i] = np.maximum(self.tau * qd, 0.0).sum()
                samples["tau_sq_mean"][i] = np.mean(self.tau ** 2)
            mujoco.mj_step(self.model, self.data)
            if record_substeps:
                self._update_forward_speed()
                # Refresh integrated CoM positions and body velocities without
                # recomputing the contact forces from the completed step.
                mujoco.mj_comPos(self.model, self.data)
                mujoco.mj_comVel(self.model, self.data)
                mujoco.mj_subtreeVel(self.model, self.data)
                samples["fz_left"][i], samples["fz_right"][i] = self.foot_vertical_grf_world()
                samples["vx_raw"][i] = self._forward_speed
                samples["yaw"][i] = self.yaw
                samples["com_xyz"][i] = self.data.subtree_com[self._pelvis_id]
                samples["com_vxyz"][i] = self.data.subtree_linvel[self._pelvis_id]
                samples["foot_l_xy"][i] = self.data.xpos[self._left_foot_body_id, :2]
                samples["foot_r_xy"][i] = self.data.xpos[self._right_foot_body_id, :2]
        if not record_substeps:
            self._update_forward_speed()
        self.filtered_vx += self._velocity_alpha * (self._forward_speed - self.filtered_vx)
        self.filtered_wz += self._velocity_alpha * (self._base.qvel[5] - self.filtered_wz)
        if self.obs_dim == 127:
            self._step_count += 1
        return samples if record_substeps else None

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
            forward = self._forward_speed
            height = self._base.qpos[2]
            totals += (
                forward,
                abs(forward - self.command[0]),
                self._base.qvel[5],
                height,
            )
            fallen = self.fallen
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
        hud = GaitHudOverlay()
        with viewer.launch_passive(self.model, self.data, key_callback=keys.append) as window:
            with window.lock():
                window.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                window.cam.trackbodyid = self._pelvis_id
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
                    # Flight may last only one control tick.
                    air = self.foot_air_states()
                overlay = hud.render(
                    window.viewport,
                    self.command_handler.stage(self.command),
                    (self.command[0], self.command[2]),
                    (self.filtered_vx, self.filtered_wz),
                    air,
                )
                if overlay is not None:
                    window.set_images(overlay)
                window.sync()
                steps += 1
                time.sleep(max(0.0, start + steps * self.control_dt - time.perf_counter()))
