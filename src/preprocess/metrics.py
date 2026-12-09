"""Per-metric evaluation functions for G1 lower-body motion retargeting."""

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.preprocess.common import (
    CSV_COLUMNS,
    CSV_QUATERNION_TOLERANCE,
    G1_LOWER_JOINTS,
    JOINT_LIMIT_HIT_TOLERANCE,
    STANCE_CLEARANCE,
    G1KinematicsHelper,
    Targets,
    _load_subject_calibration,
    build_targets,
    slope_normal,
)
from src.preprocess.loader import BoolArray, FloatArray, load_trial

# Unitree G1 29-DoF lower-body actuator velocity limits (rad/s), left then right:
# (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll).
G1_LOWER_VEL_LIMITS = np.array(
    [32.0, 20.0, 32.0, 20.0, 37.0, 37.0] * 2,
    dtype=float,
)
SELF_COLLISION_TOLERANCE = 1e-4
CYCLE_RESAMPLE_POINTS = 101
SAGITTAL_JOINT_INDICES = {
    "hip_pitch": (0, 6),
    "knee": (3, 9),
    "ankle_pitch": (4, 10),
}
SUMMARY_METRIC_LABELS = {
    "mpjpe_mm": "Keypoint MPJPE (mm)",
    "link_dir_err_deg": "Link direction err (deg)",
    "foot_rot_err_deg": "Foot orientation err (deg)",
    "skating_mps": "Stance skating (m/s)",
    "penetration_mean_mm": "Mean penetration (mm)",
    "penetration_peak_mm": "Peak penetration (mm)",
    "contact_f1": "Contact consistency F1",
    "self_collision_pct": "Self-collision (%)",
    "com_margin_m": "CoM to stance foot (m)",
    "limit_hit_pct": "Joint pos limit hits (%)",
    "vel_limit_pct": "Joint vel limit hits (%)",
    "acceleration_rms": "Joint acc RMS (rad/s²)",
    "jerk_rms": "Joint jerk RMS (rad/s³)",
    "jerk_peak": "Joint jerk peak (rad/s³)",
    "rom_hip_pitch_deg": "ROM hip_pitch (deg)",
    "rom_knee_deg": "ROM knee (deg)",
    "rom_ankle_pitch_deg": "ROM ankle_pitch (deg)",
}


@dataclass(frozen=True)
class TrajectoryKinematics:
    """Per-frame forward kinematics and geometry extracted in a single MuJoCo pass."""

    time: FloatArray
    joints: FloatArray
    root: FloatArray
    knee_ankle_pos: FloatArray
    leg_dirs: FloatArray
    foot_rotations: FloatArray
    foot_centers: FloatArray
    sole_clearance: FloatArray
    com: FloatArray
    self_collision: BoolArray
    self_penetration_m: FloatArray
    grade: int


def extract_trajectory_kinematics(
    rows: FloatArray,
    g1: G1KinematicsHelper,
    grade: int,
) -> TrajectoryKinematics:
    """Run one MuJoCo FK + collision pass over (frames, 23) trajectory rows."""
    n_frames = len(rows)
    normal = slope_normal(grade)
    knee_ankle_pos = np.empty((n_frames, 2, 2, 3), dtype=float)
    leg_dirs = np.empty((n_frames, 2, 2, 3), dtype=float)
    foot_rotations = np.empty((n_frames, 2, 3, 3), dtype=float)
    foot_centers = np.empty((n_frames, 2, 3), dtype=float)
    sole_clearance = np.empty((n_frames, 2), dtype=float)
    com = np.empty((n_frames, 3), dtype=float)
    self_collision = np.zeros(n_frames, dtype=bool)
    self_penetration_m = np.zeros(n_frames, dtype=float)

    leg_ids = g1.leg_body_ids
    for idx, row in enumerate(rows):
        g1.set_pose(row[13:20], row[1:13])
        mujoco.mj_collision(g1.model, g1.data)

        pts = g1.data.xpos[leg_ids[:, :3]]
        knee_ankle_pos[idx] = pts[:, 1:3]
        vecs = np.diff(pts, axis=1)
        leg_dirs[idx] = vecs / np.linalg.norm(vecs, axis=-1, keepdims=True)
        foot_rotations[idx] = g1.data.xmat[leg_ids[:, 3]].reshape(2, 3, 3)

        for side in range(2):
            foot_centers[idx, side] = g1.foot_center(side)
            sole_clearance[idx, side] = float(g1.foot_support(side, normal) @ normal)
        com[idx] = g1.full_body_com()

        if g1.data.ncon > 0:
            min_dist = min(float(g1.data.contact[c].dist) for c in range(g1.data.ncon))
            if min_dist < -SELF_COLLISION_TOLERANCE:
                self_collision[idx] = True
                self_penetration_m[idx] = -min_dist

    return TrajectoryKinematics(
        time=rows[:, 0],
        joints=rows[:, 1:13],
        root=rows[:, 13:20],
        knee_ankle_pos=knee_ankle_pos,
        leg_dirs=leg_dirs,
        foot_rotations=foot_rotations,
        foot_centers=foot_centers,
        sole_clearance=sole_clearance,
        com=com,
        self_collision=self_collision,
        self_penetration_m=self_penetration_m,
        grade=grade,
    )


def check_trajectory_integrity(
    rows: FloatArray,
    expected_frames: int | None = None,
) -> dict[str, Any]:
    """Check finite values, timestamp monotonicity, unit quaternions, and step jumps."""
    dt = np.diff(rows[:, 0])
    quat_norms = np.linalg.norm(rows[:, 16:20], axis=1)
    dq = np.diff(rows[:, 1:13], axis=0)
    vel = dq / dt[:, None]
    return {
        "frames": len(rows),
        "duration_s": float(rows[-1, 0] - rows[0, 0]),
        "dt_mean_ms": float(dt.mean() * 1000.0),
        "dt_std_ms": float(dt.std() * 1000.0),
        "finite_ok": bool(np.isfinite(rows).all()),
        "monotonic_time_ok": bool(np.all(dt > 0.0)),
        "unit_quat_ok": bool(np.allclose(quat_norms, 1.0, atol=CSV_QUATERNION_TOLERANCE)),
        "frame_match_ok": True if expected_frames is None else len(rows) == expected_frames,
        "max_joint_jump_rad": float(np.max(np.abs(dq))),
        "max_joint_vel_rads": float(np.max(np.abs(vel))),
    }


def compute_foot_skating(kin: TrajectoryKinematics, stance: BoolArray) -> float:
    """Return mean tangential foot speed (m/s) during consecutive stance frames."""
    normal = slope_normal(kin.grade)
    dt = np.diff(kin.time)
    velocity = np.diff(kin.foot_centers, axis=0) / dt[:, None, None]
    tangent = velocity - (velocity @ normal)[..., None] * normal
    active = stance[1:] & stance[:-1]
    speeds = np.linalg.norm(tangent, axis=2)[active]
    return float(speeds.mean()) if speeds.size else float("nan")


def compute_ground_penetration(kin: TrajectoryKinematics) -> tuple[float, float]:
    """Return mean and peak foot ground penetration depth in millimetres."""
    depth_mm = 1000.0 * np.maximum(0.0, -kin.sole_clearance)
    return float(depth_mm.mean()), float(depth_mm.max())


def compute_contact_consistency_f1(kin: TrajectoryKinematics, grf_stance: BoolArray) -> float:
    """Return F1 score between clearance-estimated stance and human GRF stance."""
    pred = kin.sole_clearance <= STANCE_CLEARANCE
    tp = int(np.sum(pred & grf_stance))
    fp = int(np.sum(pred & ~grf_stance))
    fn = int(np.sum(~pred & grf_stance))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else float("nan")


def compute_self_collision_metrics(kin: TrajectoryKinematics) -> tuple[float, float]:
    """Return self-collision frame percentage (%) and peak penetration depth (mm)."""
    pct = 100.0 * float(kin.self_collision.mean())
    peak_mm = 1000.0 * float(kin.self_penetration_m.max())
    return pct, peak_mm


def compute_com_margin(kin: TrajectoryKinematics, stance: BoolArray) -> float:
    """Return mean horizontal distance (m) from CoM to stance foot sole center."""
    margin = np.linalg.norm(kin.com[:, None, :2] - kin.foot_centers[:, :, :2], axis=2)[stance]
    return float(margin.mean()) if margin.size else float("nan")


def compute_joint_limit_hit_rate(joints: FloatArray, joint_limits: FloatArray) -> float:
    """Return percentage (%) of joint samples touching mechanical position limits."""
    lower, upper = joint_limits.T
    hits = (joints <= lower + JOINT_LIMIT_HIT_TOLERANCE) | (
        joints >= upper - JOINT_LIMIT_HIT_TOLERANCE
    )
    return 100.0 * float(hits.mean())


def compute_joint_velocity_violation_rate(
    joints: FloatArray,
    time: FloatArray,
    vel_limits: FloatArray = G1_LOWER_VEL_LIMITS,
) -> float:
    """Return percentage (%) of joint velocity samples exceeding hardware limits."""
    dt = np.diff(time)
    vel = np.abs(np.diff(joints, axis=0) / dt[:, None])
    return 100.0 * float((vel > vel_limits[None, :]).mean())


def compute_acceleration_rms(joints: FloatArray, time: FloatArray) -> float:
    """Return joint angular acceleration RMS in rad/s²."""
    dt = np.diff(time)
    vel = np.diff(joints, axis=0) / dt[:, None]
    dt_mid = 0.5 * (dt[:-1] + dt[1:])
    acc = np.diff(vel, axis=0) / dt_mid[:, None]
    return float(np.sqrt(np.mean(acc**2))) if acc.size else float("nan")


def compute_jerk_metrics(joints: FloatArray, time: FloatArray) -> tuple[float, float]:
    """Return joint angular jerk RMS and peak absolute jerk in rad/s³."""
    dt = np.diff(time)
    vel = np.diff(joints, axis=0) / dt[:, None]
    dt_mid = 0.5 * (dt[:-1] + dt[1:])
    acc = np.diff(vel, axis=0) / dt_mid[:, None]
    dt_jerk = 0.5 * (dt_mid[:-1] + dt_mid[1:])
    jerk = np.diff(acc, axis=0) / dt_jerk[:, None]
    if not jerk.size:
        return float("nan"), float("nan")
    return float(np.sqrt(np.mean(jerk**2))), float(np.max(np.abs(jerk)))


def compute_keypoint_mpjpe(kin: TrajectoryKinematics, targets: Targets) -> float:
    """Return mean 3D Euclidean position error (mm) of left/right knee and ankle."""
    err = np.linalg.norm(kin.knee_ankle_pos - targets.positions, axis=-1)
    return 1000.0 * float(err.mean())


def compute_link_direction_error(kin: TrajectoryKinematics, targets: Targets) -> float:
    """Return mean thigh/shank unit direction angular error in degrees."""
    dots = np.sum(kin.leg_dirs * targets.directions, axis=-1)
    angles = np.arccos(np.clip(dots, -1.0, 1.0))
    return float(np.degrees(angles.mean()))


def compute_foot_orientation_error(kin: TrajectoryKinematics, targets: Targets) -> float:
    """Return mean SO(3) geodesic foot rotation error in degrees."""
    rel = np.einsum("tsij,tskj->tsik", targets.foot_rotations, kin.foot_rotations)
    rotvecs = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec()
    angles = np.linalg.norm(rotvecs, axis=-1)
    return float(np.degrees(angles.mean()))


def resample_gait_cycles(
    values: FloatArray,
    rhs_indices: NDArray[np.int64],
    num_points: int = CYCLE_RESAMPLE_POINTS,
) -> FloatArray:
    """Resample each RHS-to-RHS gait cycle onto a uniform phase grid (n_cycles, P, D)."""
    phase_grid = np.linspace(0.0, 1.0, num_points)
    cycles = []
    for start, end in itertools.pairwise(rhs_indices):
        if end <= start + 1:
            continue
        seg = values[start : end + 1]
        src = np.linspace(0.0, 1.0, len(seg))
        resampled = np.column_stack([np.interp(phase_grid, src, seg[:, d]) for d in range(seg.shape[1])])
        cycles.append(resampled)
    if not cycles:
        return np.empty((0, num_points, values.shape[1]), dtype=float)
    return np.stack(cycles, axis=0)


def compute_sagittal_rom(cycle_joints: FloatArray) -> dict[str, float]:
    """Return mean per-cycle sagittal joint ROM (degrees) for hip_pitch, knee, ankle_pitch."""
    result: dict[str, float] = {}
    for name, (left_idx, right_idx) in SAGITTAL_JOINT_INDICES.items():
        if len(cycle_joints) == 0:
            result[f"rom_{name}_deg"] = float("nan")
            continue
        rom_l = np.ptp(cycle_joints[:, :, left_idx], axis=1)
        rom_r = np.ptp(cycle_joints[:, :, right_idx], axis=1)
        result[f"rom_{name}_deg"] = float(np.degrees(0.5 * (rom_l.mean() + rom_r.mean())))
    return result


def compute_cross_subject_std(subject_mean_curves: FloatArray) -> float:
    """Return mean across-subject standard deviation (deg) over phase and 12 joints."""
    if len(subject_mean_curves) < 2:
        return float("nan")
    return float(np.degrees(np.std(subject_mean_curves, axis=0, ddof=1).mean()))


def load_raw_csv_unchecked(path: Path) -> FloatArray:
    """Load CSV without rejecting invalid rows so integrity checks can diagnose issues."""
    with path.open(encoding="utf-8") as stream:
        header = tuple(stream.readline().strip().split(","))
        if header != CSV_COLUMNS:
            raise ValueError(f"Unexpected CSV header in {path}.")
        return np.loadtxt(stream, delimiter=",", ndmin=2)


def evaluate_trial_full(
    csv_path: Path,
    mat_path: Path,
    g1: G1KinematicsHelper,
) -> tuple[dict[str, Any], FloatArray, FloatArray]:
    """Evaluate one retargeted CSV against its raw .mat trial and return mean cycle curves.

    Returns:
        metrics: Flat dictionary of integrity, physical, smoothness, and fidelity metrics.
        mean_cycle_q: Phase-normalized mean joint angles shaped (101, 12) in radians.
        mean_cycle_dq: Phase-normalized mean joint velocities shaped (101, 12) in rad/s.
    """
    trial = load_trial(mat_path)
    subject, calibration = _load_subject_calibration(mat_path.parent, trial.meta.subject)
    targets = build_targets(trial, subject, calibration, g1)

    rows = load_raw_csv_unchecked(csv_path)
    integrity = check_trajectory_integrity(rows, expected_frames=len(trial.time))
    kin = extract_trajectory_kinematics(rows, g1, trial.meta.grade)

    stance = trial.stance if len(trial.stance) == len(rows) else (kin.sole_clearance <= STANCE_CLEARANCE)
    pen_mean_mm, pen_peak_mm = compute_ground_penetration(kin)
    self_col_pct, self_pen_mm = compute_self_collision_metrics(kin)
    jerk_rms, jerk_peak = compute_jerk_metrics(kin.joints, kin.time)

    # Central-difference joint velocity on the full trajectory for phase-portrait analysis.
    q_dot = np.gradient(kin.joints, kin.time, axis=0)
    cycle_q = resample_gait_cycles(kin.joints, trial.rhs)
    cycle_dq = resample_gait_cycles(q_dot, trial.rhs)
    mean_cycle_q = cycle_q.mean(axis=0) if len(cycle_q) else np.full((CYCLE_RESAMPLE_POINTS, len(G1_LOWER_JOINTS)), np.nan)
    mean_cycle_dq = cycle_dq.mean(axis=0) if len(cycle_dq) else np.full((CYCLE_RESAMPLE_POINTS, len(G1_LOWER_JOINTS)), np.nan)
    rom = compute_sagittal_rom(cycle_q)

    metrics: dict[str, Any] = {
        "subject": trial.meta.subject,
        "speed_kph": trial.meta.speed_kph,
        "grade": trial.meta.grade,
        "gait_type": "running" if trial.meta.speed_kph >= 6 else "walking",
        "condition_group": (
            "Run (6-8 km/h)"
            if trial.meta.speed_kph >= 6
            else ("Walk Flat (0%)" if trial.meta.grade == 0 else "Walk Incline (5-10%)")
        ),
        "n_cycles": len(cycle_q),
        **integrity,
        "mpjpe_mm": compute_keypoint_mpjpe(kin, targets) if integrity["frame_match_ok"] else float("nan"),
        "link_dir_err_deg": compute_link_direction_error(kin, targets) if integrity["frame_match_ok"] else float("nan"),
        "foot_rot_err_deg": compute_foot_orientation_error(kin, targets) if integrity["frame_match_ok"] else float("nan"),
        "skating_mps": compute_foot_skating(kin, stance),
        "penetration_mean_mm": pen_mean_mm,
        "penetration_peak_mm": pen_peak_mm,
        "contact_f1": compute_contact_consistency_f1(kin, stance),
        "self_collision_pct": self_col_pct,
        "self_penetration_peak_mm": self_pen_mm,
        "com_margin_m": compute_com_margin(kin, stance),
        "limit_hit_pct": compute_joint_limit_hit_rate(kin.joints, g1.joint_limits),
        "vel_limit_pct": compute_joint_velocity_violation_rate(kin.joints, kin.time),
        "acceleration_rms": compute_acceleration_rms(kin.joints, kin.time),
        "jerk_rms": jerk_rms,
        "jerk_peak": jerk_peak,
        **rom,
    }
    return metrics, mean_cycle_q, mean_cycle_dq
