"""M2: Whole-body CoM- and contact-aware projected Gauss-Newton retargeting.

References:
    Penco et al., IEEE-RAS Humanoids 2018;
    Schumacher, Knoop & Bacher, IEEE RA-L 2021;
    McCrory et al., IEEE RA-L 2025.
"""

from pathlib import Path

import numpy as np

from src.preprocess.common import (
    ROOT_DOF_COUNT,
    STATE_SIZE,
    Calibration,
    G1KinematicsHelper,
    build_targets,
    damped_step,
    leg_tracking_terms,
    retargeting_velocity_map,
    run_retarget_file,
    set_retargeting_state,
    slope_normal,
    trajectory_row,
)
from src.preprocess.loader import (
    BoolArray,
    FloatArray,
    SubjectInfo,
    Trial,
    compute_human_com,
)

ROOT_WEIGHTS = np.array([0.65, 0.55, 0.45, 0.20, 0.20])
TEMPORAL_WEIGHTS = np.array([0.30, 0.30, 0.35, 0.12, 0.12, *([0.035] * 12)])
ROOT_BOUNDS = np.array([0.20, 0.15, 0.24, 0.30, 0.30])
STANCE_FLOOR_WEIGHT = 12.0
SWING_FLOOR_WEIGHT = 3.0
COM_WEIGHT = 1.15
SKATING_WEIGHT = 6.0
MAX_ITERATIONS = 16
STEP_TOLERANCE = 1e-4


def _contact_and_com_terms(
    g1: G1KinematicsHelper,
    mapping: FloatArray,
    normal: FloatArray,
    active: BoolArray,
    previous_active: BoolArray,
    previous_feet: FloatArray,
    com_offsets: FloatArray,
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Build floor-clearance, CoM-to-foot, and stance-skating residual terms."""
    tangent = np.eye(3) - np.outer(normal, normal)
    jacobians = []
    errors = []
    com = g1.full_body_com()
    com_jac = g1.com_jacobian() @ mapping if active.any() else None

    for side, body in enumerate(g1.leg_body_ids[:, 3]):
        support = g1.foot_support(side, normal)
        height = normal @ support
        if active[side] or height < 0.0:
            weight = STANCE_FLOOR_WEIGHT if active[side] else SWING_FLOOR_WEIGHT
            support_jac = g1.point_jacobian(body, support) @ mapping
            jacobians.append(weight * (normal @ support_jac)[None, :])
            errors.append(np.array([-weight * height]))
        if active[side]:
            foot = g1.foot_center(side)
            foot_jac = g1.point_jacobian(body, foot) @ mapping
            jacobians.append(COM_WEIGHT * (com_jac - foot_jac)[:2])
            errors.append(COM_WEIGHT * (com_offsets[side] - (com - foot)[:2]))
            if previous_active[side]:
                jacobians.append(SKATING_WEIGHT * tangent @ foot_jac)
                errors.append(SKATING_WEIGHT * tangent @ (previous_feet[side] - foot))
    return jacobians, errors


def retarget_trajectory(
    trial: Trial, subject: SubjectInfo, calibration: Calibration, g1: G1KinematicsHelper
) -> FloatArray:
    """Jointly retarget root and legs and return (frames, 23) trajectory data."""
    targets = build_targets(trial, subject, calibration, g1)
    human_com = compute_human_com(trial, subject)
    com_offsets = targets.scale * (human_com[:, None, :2] - targets.human_feet[:, :, :2])
    stance = trial.stance
    normal = slope_normal(trial.meta.grade)
    joint_lower, joint_upper = g1.joint_limits.T
    lower = np.concatenate((-ROOT_BOUNDS, joint_lower))
    upper = np.concatenate((ROOT_BOUNDS, joint_upper))
    state = np.concatenate((np.zeros(ROOT_DOF_COUNT), g1.model.qpos0[g1.qpos_indices]))
    root_jac = np.eye(STATE_SIZE)[:ROOT_DOF_COUNT] * ROOT_WEIGHTS[:, None]
    temporal_jac = np.diag(TEMPORAL_WEIGHTS)
    previous_active = np.zeros(2, dtype=bool)
    previous_feet = np.zeros((2, 3))
    rows = []

    for frame, time in enumerate(targets.time):
        root, euler = targets.root[frame], targets.euler[frame]
        active = stance[frame]
        previous_state = state.copy()
        for _ in range(MAX_ITERATIONS):
            set_retargeting_state(g1, root, euler, state)
            mapping = retargeting_velocity_map(g1, euler[1] + state[4], euler[2])
            jac, error = leg_tracking_terms(g1, targets, frame, mapping)
            contact_jac, contact_error = _contact_and_com_terms(
                g1, mapping, normal, active, previous_active, previous_feet, com_offsets[frame]
            )
            jacobians = [jac, root_jac, *contact_jac]
            errors = [error, -ROOT_WEIGHTS * state[:ROOT_DOF_COUNT], *contact_error]
            if frame:
                jacobians.append(temporal_jac)
                errors.append(TEMPORAL_WEIGHTS * (previous_state - state))
            updated = damped_step(
                np.concatenate(jacobians), np.concatenate(errors), state, lower, upper
            )
            change = np.max(np.abs(updated - state))
            state = updated
            if change < STEP_TOLERANCE:
                break

        set_retargeting_state(g1, root, euler, state)
        if active.any():
            clearance = min(
                normal @ g1.foot_support(side, normal) for side in np.flatnonzero(active)
            )
            state[2] += max(0.0, -clearance / normal[2])
            set_retargeting_state(g1, root, euler, state)
        previous_feet = np.array([g1.foot_center(side) for side in range(2)])
        previous_active = active
        rows.append(trajectory_row(time, g1))
    return np.stack(rows)


def retarget_file(
    mat_path: str | Path,
    output_root: str | Path | None = None,
    *,
    g1: G1KinematicsHelper | None = None,
    cycles: int | None = None,
) -> Path:
    """Retarget one raw trial .mat file with M2 and save to processed/Sxx/m2/."""
    return run_retarget_file(
        mat_path, "m2", retarget_trajectory, output_root=output_root, g1=g1, cycles=cycles
    )
