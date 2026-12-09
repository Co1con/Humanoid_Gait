"""Shared G1 kinematics, calibrated targets, CSV I/O, and trajectory metrics."""

import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from src.preprocess.loader import (
    BoolArray,
    FloatArray,
    Pose,
    SubjectInfo,
    Trial,
    load_npose,
    load_subject_info,
    load_trial,
    make_csv_filename,
)

SIDES = ("left", "right")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
G1_LOWER_JOINTS = tuple(f"{side}_{joint}_joint" for side in SIDES for joint in LEG_JOINTS)
ROOT_DOF_COUNT = 5
STATE_SIZE = ROOT_DOF_COUNT + len(G1_LOWER_JOINTS)
CSV_COLUMNS = (
    "time",
    *(f"joint_angle_{name.removesuffix('_joint')}" for name in G1_LOWER_JOINTS),
    *(f"root_pelvis_{axis}" for axis in ("x", "y", "z", "qw", "qx", "qy", "qz")),
    "com_x",
    "com_y",
    "com_z",
)
DEFAULT_XML = Path(sys.prefix) / "Lib/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
DIRECTION_WEIGHT = 0.12
FOOT_ROTATION_WEIGHT = 0.15
IK_DAMPING = 0.015
IK_MAX_STEP = 0.20
ACTIVE_BOUND_TOLERANCE = 1e-10
STANCE_CLEARANCE = 0.04
JOINT_LIMIT_HIT_TOLERANCE = 1e-4
CSV_QUATERNION_TOLERANCE = 1e-5
VIEW_AZIMUTH = 135
VIEW_ELEVATION = -25
VIEW_SHADOW_SIZE = 8192
VIEW_HEADLIGHT_AMBIENT = (0.3, 0.3, 0.3)
VIEW_HEADLIGHT_DIFFUSE = (0.6, 0.6, 0.6)
VIEW_HAZE_COLOR = (0.15, 0.25, 0.35, 1.0)
FLOOR_TEXTURE_COLORS = ((0.2, 0.3, 0.4), (0.1, 0.2, 0.3), (0.8, 0.8, 0.8))
FLOOR_TEXTURE_SIZE = 300
FLOOR_TEXTURE_REPEAT = (4.0, 4.0)
FLOOR_REFLECTANCE = 0.2
FLOOR_RENDER_SPACING = 0.01
VIEW_LIGHT_HEIGHT = 1.5
METRIC_LABELS = {
    "skating_mps": "Stance skating (m/s)",
    "com_margin_m": "CoM to stance foot (m)",
    "penetration_mm": "Peak foot penetration (mm)",
    "limit_hit_pct": "Joint limit hits (%)",
    "acceleration_rms": "Joint acceleration RMS (rad/s²)",
}


def slope_normal(grade: int) -> FloatArray:
    """Return the unit normal of the plane z = (grade / 100) x."""
    normal = np.array([-grade / 100.0, 0.0, 1.0])
    return normal / np.linalg.norm(normal)


class G1KinematicsHelper:
    """Access full-body MuJoCo kinematics with a fixed upper-body reference pose."""

    def __init__(self, xml_path: str | Path = DEFAULT_XML, floor_grade: int | None = None):
        if floor_grade is None:
            self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        else:
            spec = mujoco.MjSpec.from_file(str(xml_path))
            spec.visual.global_.azimuth = VIEW_AZIMUTH
            spec.visual.global_.elevation = VIEW_ELEVATION
            spec.visual.quality.shadowsize = VIEW_SHADOW_SIZE
            spec.visual.headlight.ambient = VIEW_HEADLIGHT_AMBIENT
            spec.visual.headlight.diffuse = VIEW_HEADLIGHT_DIFFUSE
            spec.visual.headlight.specular = [0.0, 0.0, 0.0]
            spec.visual.rgba.haze = VIEW_HAZE_COLOR
            spec.add_texture(
                name="groundplane",
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                mark=mujoco.mjtMark.mjMARK_EDGE,
                rgb1=FLOOR_TEXTURE_COLORS[0],
                rgb2=FLOOR_TEXTURE_COLORS[1],
                markrgb=FLOOR_TEXTURE_COLORS[2],
                width=FLOOR_TEXTURE_SIZE,
                height=FLOOR_TEXTURE_SIZE,
            )
            spec.add_material(
                name="groundplane",
                texuniform=True,
                texrepeat=FLOOR_TEXTURE_REPEAT,
                reflectance=FLOOR_REFLECTANCE,
            ).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
            spec.worldbody.add_light(
                name="sun",
                pos=[0.0, 0.0, VIEW_LIGHT_HEIGHT],
                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            )
            angle = -np.arctan(floor_grade / 100.0)
            spec.worldbody.add_geom(
                name="playback_floor",
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[0.0, 0.0, FLOOR_RENDER_SPACING],
                quat=[np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0],
                material="groundplane",
            )
            self.model = spec.compile()

        self.data = mujoco.MjData(self.model)
        self.joint_ids = np.array([self.model.joint(name).id for name in G1_LOWER_JOINTS])
        self.qpos_indices = self.model.jnt_qposadr[self.joint_ids]
        self.dof_indices = self.model.jnt_dofadr[self.joint_ids]
        self.joint_limits = self.model.jnt_range[self.joint_ids].copy()
        self.pelvis_id = self.model.body("pelvis").id
        links = ("hip_roll", "knee", "ankle_pitch", "ankle_roll")
        self.leg_body_ids = np.array(
            [[self.model.body(f"{side}_{link}_link").id for link in links] for side in SIDES]
        )
        self.forward()
        neutral = self.data.xpos[self.leg_body_ids]
        self.limb_lengths = np.linalg.norm(np.diff(neutral[:, :3], axis=1), axis=2)
        self.leg_length = float(self.limb_lengths.sum(axis=1).mean())
        self.hip_offsets = neutral[:, 0] - self.data.xpos[self.pelvis_id]
        self.neutral_foot_rotation = self.data.xmat[self.leg_body_ids[:, 3]].reshape(2, 3, 3)
        self.foot_capsules = tuple(self._foot_capsules(body) for body in self.leg_body_ids[:, 3])
        self.sole_centers = np.array(
            [self._sole_center(points, radii) for points, radii in self.foot_capsules]
        )
        up = np.array([0.0, 0.0, 1.0])
        sole_z = min(self.foot_support(side, up)[2] for side in range(2))
        self.neutral_root_height = float(self.data.qpos[2] - sole_z)

    def forward(self) -> None:
        """Update body and geom poses and subtree CoMs from the current qpos."""
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def set_pose(self, root: FloatArray, joints: FloatArray) -> None:
        """Set root xyz and wxyz (7,) and lower joints (12,) in metres and radians."""
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[:7] = root
        self.data.qpos[self.qpos_indices] = joints
        self.forward()

    def full_body_com(self) -> FloatArray:
        """Return the full-model CoM (3,) in world metres."""
        return self.data.subtree_com[0].copy()

    def com_jacobian(self) -> FloatArray:
        """Return the world CoM Jacobian (3, nv) with respect to qvel."""
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacSubtreeCom(self.model, self.data, jac, 0)
        return jac

    def body_jacobians(self, body: int) -> tuple[FloatArray, FloatArray]:
        """Return translational and angular world Jacobians, each shaped (3, nv)."""
        position = np.zeros((3, self.model.nv))
        angular = np.zeros_like(position)
        mujoco.mj_jacBody(self.model, self.data, position, angular, body)
        return position, angular

    def point_jacobian(self, body: int, point: FloatArray) -> FloatArray:
        """Return the world Jacobian (3, nv) of a body-fixed point in metres."""
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, self.data, jac, None, point, body)
        return jac

    def _foot_capsules(self, body: int) -> tuple[FloatArray, FloatArray]:
        model = self.model
        geom_ids = np.flatnonzero(
            (model.geom_bodyid == body)
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)
            & ((model.geom_contype | model.geom_conaffinity) != 0)
        )
        if not geom_ids.size:
            raise ValueError(f"No foot collision capsules on {model.body(body).name}")
        rotation = Rotation.from_quat(model.geom_quat[geom_ids], scalar_first=True)
        half_axes = rotation.apply([0.0, 0.0, 1.0]) * model.geom_size[geom_ids, 1, None]
        centers = model.geom_pos[geom_ids]
        points = np.concatenate((centers - half_axes, centers + half_axes))
        return points, np.tile(model.geom_size[geom_ids, 0], 2)

    @staticmethod
    def _sole_center(points: FloatArray, radii: FloatArray) -> FloatArray:
        lower = (points - radii[:, None]).min(axis=0)
        upper = (points + radii[:, None]).max(axis=0)
        return np.array([*(0.5 * (lower + upper))[:2], lower[2]])

    def foot_center(self, side: int) -> FloatArray:
        """Return the world position (3,) of the fixed sole reference point."""
        body = self.leg_body_ids[side, 3]
        rotation = self.data.xmat[body].reshape(3, 3)
        return self.data.xpos[body] + rotation @ self.sole_centers[side]

    def foot_support(self, side: int, normal: FloatArray) -> FloatArray:
        """Return the deepest world point (3,) of the foot along the floor normal."""
        body = self.leg_body_ids[side, 3]
        rotation = self.data.xmat[body].reshape(3, 3)
        local_normal = rotation.T @ normal
        points, radii = self.foot_capsules[side]
        deepest = np.argmin(points @ local_normal - radii)
        return self.data.xpos[body] + rotation @ points[deepest] - radii[deepest] * normal


def _unit(vectors: FloatArray) -> FloatArray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _frame(forward: FloatArray, left: FloatArray) -> FloatArray:
    x_axis = _unit(forward)
    z_axis = _unit(np.cross(x_axis, left))
    y_axis = np.cross(z_axis, x_axis)
    return np.stack((x_axis, y_axis, z_axis), axis=-1)


def _pelvis(pose: Pose) -> tuple[FloatArray, FloatArray]:
    left, right = pose.point("LHJC"), pose.point("RHJC")
    front = (pose.point("LASI") + pose.point("RASI")) / 2
    back = (pose.point("LPSI") + pose.point("RPSI")) / 2
    return (left + right) / 2, _frame(front - back, left - right)


def _leg(pose: Pose, side: str) -> tuple[FloatArray, FloatArray, FloatArray]:
    lateral, medial = pose.point(f"{side}ANKL"), pose.point(f"{side}ANKM")
    points = np.stack([pose.point(f"{side}{joint}") for joint in ("HJC", "KJC", "AJC")], axis=1)
    toe, heel = pose.point(f"{side}TOE"), pose.point(f"{side}HEE")
    left = lateral - medial if side == "L" else medial - lateral
    return points, _frame(toe - heel, left), (toe + heel) / 2


@dataclass(frozen=True)
class Calibration:
    """Human hip height, yaw-free neutral tilt offsets and per-side limb lengths in metres."""

    pelvis_height: float
    pelvis_tilt_offset: FloatArray
    foot_tilt_offsets: FloatArray
    limb_lengths: FloatArray


def _remove_yaw(rotation: FloatArray) -> FloatArray:
    """Strip heading yaw around world +Z, keeping only neutral roll/pitch tilt."""
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return Rotation.from_euler("z", -yaw).as_matrix() @ rotation


def calibrate_subject_npose(pose: Pose) -> Calibration:
    """Calibrate neutral pelvis/foot roll-pitch tilts (yaw-free) and limb lengths."""
    pelvis, pelvis_rotation = _pelvis(pose)
    legs = [_leg(pose, side) for side in ("L", "R")]
    lengths = np.array(
        [np.linalg.norm(np.diff(points, axis=1), axis=2).mean(axis=0) for points, _, _ in legs]
    )
    pv_mean = Rotation.from_matrix(pelvis_rotation).mean().as_matrix()
    pelvis_tilt = _remove_yaw(pv_mean)
    foot_tilts = np.array(
        [_remove_yaw(Rotation.from_matrix(rotation).mean().as_matrix()) for _, rotation, _ in legs]
    )
    return Calibration(
        float(pelvis[:, 2].mean()),
        pelvis_tilt,
        foot_tilts,
        lengths,
    )


@dataclass(frozen=True)
class Targets:
    """Time (T,), root xyz (T, 3), Euler xyz (T, 3), and per-side leg targets.

    Directions and unscaled segment vectors have shape (T, 2, 2, 3).
    Knee/ankle positions have shape (T, 2, 2, 3) and foot rotations (T, 2, 3, 3).
    Positions are in metres and angles in radians.
    """

    time: FloatArray
    root: FloatArray
    euler: FloatArray
    directions: FloatArray
    segment_vectors: FloatArray
    positions: FloatArray
    foot_rotations: FloatArray
    human_feet: FloatArray
    scale: float


def build_targets(
    trial: Trial, subject: SubjectInfo, calibration: Calibration, g1: G1KinematicsHelper
) -> Targets:
    """Build world-space targets and apply Froude scaling to speed and time."""
    scale = g1.leg_length / subject.leg_length
    time = trial.time * np.sqrt(scale)
    pelvis, pelvis_rotation = _pelvis(trial.pose)
    rotation = pelvis_rotation @ calibration.pelvis_tilt_offset.T
    euler = Rotation.from_matrix(rotation).as_euler("xyz")
    root = scale * pelvis
    root[:, 0] += trial.meta.speed_mps * np.sqrt(scale) * time - root[:, 0].mean()
    root[:, 1] -= root[:, 1].mean()
    grade = trial.meta.grade
    slope = grade / 100.0
    root[:, 2] += (
        g1.neutral_root_height
        - scale * (calibration.pelvis_height + trial.belt_offset)
        + slope * (root[:, 0] - scale * pelvis[:, 0])
    )
    legs = [_leg(trial.pose, side) for side in ("L", "R")]
    vectors = np.diff(np.stack([leg[0] for leg in legs], axis=1), axis=2)
    hips = root[:, None, :] + np.einsum("tij,sj->tsi", rotation, g1.hip_offsets)
    limb_scale = g1.limb_lengths / calibration.limb_lengths
    positions = hips[:, :, None, :] + np.cumsum(vectors * limb_scale[..., None], axis=2)
    foot = np.stack([leg[1] for leg in legs], axis=1)
    foot = foot @ calibration.foot_tilt_offsets.transpose(0, 2, 1) @ g1.neutral_foot_rotation
    return Targets(
        time,
        root,
        euler,
        _unit(vectors),
        vectors,
        positions,
        foot,
        np.stack([leg[2] for leg in legs], axis=1),
        scale,
    )


def save_retargeted_csv(path: str | Path, rows: FloatArray) -> None:
    """Write the exact 23-column interface from a (frames, 23) array."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows.ndim != 2 or rows.shape[1] != len(CSV_COLUMNS):
        raise ValueError(f"Expected (frames, {len(CSV_COLUMNS)}) CSV data, got {rows.shape}.")
    np.savetxt(path, rows, delimiter=",", header=",".join(CSV_COLUMNS), comments="", fmt="%.10f")


def load_retargeted_csv(path: str | Path) -> FloatArray:
    """Read validated (frames, 23) data with seconds, metres and radians."""
    with Path(path).open(encoding="utf-8") as stream:
        if tuple(stream.readline().strip().split(",")) != CSV_COLUMNS:
            raise ValueError(f"Unexpected CSV header in {path}.")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2)
    if rows.shape[1] != len(CSV_COLUMNS) or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError(f"Invalid trajectory data in {path}.")
    if np.any(np.diff(rows[:, 0]) <= 0) or not np.allclose(
        np.linalg.norm(rows[:, 16:20], axis=1), 1.0, atol=CSV_QUATERNION_TOLERANCE
    ):
        raise ValueError(f"Expected increasing timestamps and unit root quaternions in {path}.")
    return rows


def grade_from_filename(path: str | Path) -> int:
    """Extract a supported whole-percent grade from a standard trajectory name."""
    match = re.fullmatch(r"S\d{2}_V\d{2}_D(00|05|10)", Path(path).stem)
    if match is None:
        raise ValueError("The CSV name must match Sxx_Vxx_Dxx.csv or supply --grade.")
    return int(match[1])


def evaluate_retargeted_trajectory(
    rows: FloatArray,
    g1: G1KinematicsHelper,
    grade: int,
    stance: BoolArray | None = None,
) -> dict[str, float]:
    """Measure skating, horizontal CoM distance, peak depth, limits and acceleration.

    Args:
        rows: Trajectory shaped (frames, 23).
        g1: Robot model used to recompute foot geometry and whole-body CoM.
        grade: Floor grade in percent.
        stance: Optional (frames, 2) left/right GRF stance mask. When omitted,
            estimate stance from sole clearance within 4 cm of the floor.
    """
    normal = slope_normal(grade)
    feet = np.empty((len(rows), 2, 3))
    clearance = np.empty((len(rows), 2))
    com = np.empty((len(rows), 3))
    for index, row in enumerate(rows):
        g1.set_pose(row[13:20], row[1:13])
        for side in range(2):
            feet[index, side] = g1.foot_center(side)
            clearance[index, side] = g1.foot_support(side, normal) @ normal
        com[index] = g1.full_body_com()

    if stance is None:
        stance = clearance <= STANCE_CLEARANCE
    dt = np.diff(rows[:, 0])
    velocity = np.diff(feet, axis=0) / dt[:, None, None]
    tangent_velocity = velocity - (velocity @ normal)[..., None] * normal
    skating = np.linalg.norm(tangent_velocity, axis=2)[stance[1:] & stance[:-1]]
    margin = np.linalg.norm(com[:, None, :2] - feet[:, :, :2], axis=2)[stance]
    joints = rows[:, 1:13]
    lower, upper = g1.joint_limits.T
    hits = (joints <= lower + JOINT_LIMIT_HIT_TOLERANCE) | (
        joints >= upper - JOINT_LIMIT_HIT_TOLERANCE
    )
    joint_velocity = np.diff(joints, axis=0) / dt[:, None]
    acceleration = np.diff(joint_velocity, axis=0) / ((dt[:-1] + dt[1:])[:, None] / 2)
    return {
        "skating_mps": float(skating.mean()) if skating.size else np.nan,
        "com_margin_m": float(margin.mean()) if margin.size else np.nan,
        "penetration_mm": 1000.0 * max(0.0, -float(clearance.min())),
        "limit_hit_pct": 100.0 * float(hits.mean()),
        "acceleration_rms": (
            float(np.sqrt(np.mean(acceleration**2))) if acceleration.size else np.nan
        ),
    }


def set_retargeting_state(
    g1: G1KinematicsHelper,
    nominal_root: FloatArray,
    nominal_euler: FloatArray,
    state: FloatArray,
) -> None:
    """Apply root translation/tilt corrections (5,) and lower joints (12,)."""
    euler = nominal_euler + np.array([state[3], state[4], 0.0])
    quat = Rotation.from_euler("xyz", euler).as_quat(scalar_first=True)
    g1.set_pose(np.concatenate((nominal_root + state[:3], quat)), state[ROOT_DOF_COUNT:])


def retargeting_velocity_map(g1: G1KinematicsHelper, pitch: float, yaw: float) -> FloatArray:
    """Map the 17 optimization increments to MuJoCo generalized velocities."""
    mapping = np.zeros((g1.model.nv, STATE_SIZE))
    mapping[:3, :3] = np.eye(3)
    roll_axis = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    pitch_axis = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    pelvis_rotation = g1.data.xmat[g1.pelvis_id].reshape(3, 3)
    mapping[3:6, 3:5] = pelvis_rotation.T @ np.column_stack((roll_axis, pitch_axis))
    mapping[g1.dof_indices, np.arange(ROOT_DOF_COUNT, STATE_SIZE)] = 1.0
    return mapping


def leg_tracking_terms(
    g1: G1KinematicsHelper,
    targets: Targets,
    frame: int,
    velocity_map: FloatArray,
    direction_weight: float = DIRECTION_WEIGHT,
    rotation_weight: float = FOOT_ROTATION_WEIGHT,
) -> tuple[FloatArray, FloatArray]:
    """Return the weighted Jacobian and target-minus-pose error.

    Each leg contributes five 3-vectors in order: knee and ankle positions,
    thigh and shank directions, and foot rotation.
    """
    jacobians = []
    errors = []
    for side, bodies in enumerate(g1.leg_body_ids):
        hip, knee, ankle, foot = bodies
        points = g1.data.xpos[bodies[:3]]
        point_jac = np.array(
            [g1.point_jacobian(body, point) for body, point in zip((hip, knee, ankle), points)]
        )
        point_jac = point_jac @ velocity_map
        jacobians.extend(point_jac[1:])
        errors.extend(targets.positions[frame, side] - points[1:])

        for link, vector in enumerate(np.diff(points, axis=0)):
            length = np.linalg.norm(vector)
            direction = vector / length
            projection = (np.eye(3) - np.outer(direction, direction)) / length
            vector_jac = point_jac[link + 1] - point_jac[link]
            jacobians.append(direction_weight * projection @ vector_jac)
            errors.append(direction_weight * (targets.directions[frame, side, link] - direction))

        rotation = g1.data.xmat[foot].reshape(3, 3)
        rot_err = Rotation.from_matrix(targets.foot_rotations[frame, side] @ rotation.T)
        jacobians.append(rotation_weight * g1.body_jacobians(foot)[1] @ velocity_map)
        errors.append(rotation_weight * rot_err.as_rotvec())
    return np.concatenate(jacobians), np.concatenate(errors)


def damped_step(
    jacobian: FloatArray,
    error: FloatArray,
    state: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    damping: float = IK_DAMPING,
    max_step: float = IK_MAX_STEP,
) -> FloatArray:
    """Solve a projected damped least-squares step within box constraints."""
    hessian = jacobian.T @ jacobian + damping**2 * np.eye(state.size)
    gradient = jacobian.T @ error
    step = np.linalg.solve(hessian, gradient)
    at_lower = (state <= lower + ACTIVE_BOUND_TOLERANCE) & (step < 0.0)
    at_upper = (state >= upper - ACTIVE_BOUND_TOLERANCE) & (step > 0.0)
    free = ~(at_lower | at_upper)
    if not free.all():
        step[~free] = 0.0
        step[free] = np.linalg.solve(hessian[np.ix_(free, free)], gradient[free])
    return np.clip(state + np.clip(step, -max_step, max_step), lower, upper)


def trajectory_row(time: float, g1: G1KinematicsHelper) -> FloatArray:
    """Pack current G1 pose and full-body CoM into a single 23-column CSV row."""
    return np.concatenate(
        (
            [time],
            g1.data.qpos[g1.qpos_indices],
            g1.data.qpos[:7],
            g1.full_body_com(),
        )
    )


@lru_cache(maxsize=32)
def _load_subject_calibration(subject_dir: Path, subject: str) -> tuple[SubjectInfo, Calibration]:
    """Load and cache subject anthropometry and Npose calibration per subject."""
    info = load_subject_info(subject_dir / f"{subject}_SubjectInfo.mat")
    calibration = calibrate_subject_npose(load_npose(subject_dir / f"{subject}_Npose.mat"))
    return info, calibration


def run_retarget_file(
    mat_path: str | Path,
    method: str,
    retarget_fn: Callable[[Trial, SubjectInfo, Calibration, G1KinematicsHelper], FloatArray],
    output_root: str | Path | None = None,
    *,
    g1: G1KinematicsHelper | None = None,
    cycles: int | None = None,
) -> Path:
    """Retarget one raw .mat trial file and save to processed/Sxx/<method>/Sxx_Vxx_Dxx.csv."""
    mat_path = Path(mat_path).resolve()
    trial = load_trial(mat_path, cycles=cycles)
    subject, calibration = _load_subject_calibration(mat_path.parent, trial.meta.subject)
    robot = g1 if g1 is not None else G1KinematicsHelper()
    rows = retarget_fn(trial, subject, calibration, robot)
    processed_root = Path(output_root) if output_root is not None else mat_path.parents[2] / "processed"
    output_path = processed_root / trial.meta.subject / method / make_csv_filename(trial.meta)
    save_retargeted_csv(output_path, rows)
    return output_path
