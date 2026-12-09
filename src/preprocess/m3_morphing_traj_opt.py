"""Lower-body morphing and trajectory refinement for the Unitree G1.

Adapts Ayusawa and Yoshida (IEEE T-RO 2017) to five morphing parameters,
continuous foot contact, and a linear inverted pendulum dynamics model.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.optimize import least_squares

from src.preprocess.common import (
    ACTIVE_BOUND_TOLERANCE,
    CSV_COLUMNS,
    ROOT_DOF_COUNT,
    STATE_SIZE,
    Calibration,
    G1KinematicsHelper,
    Targets,
    build_targets,
    damped_step,
    leg_tracking_terms,
    retargeting_velocity_map,
    run_retarget_file,
    set_retargeting_state,
    slope_normal,
    trajectory_row,
)
from src.preprocess.loader import FloatArray, SubjectInfo, Trial, compute_human_com

MORPH_FRAME_COUNT = 36
MORPH_MAX_EVALUATIONS = 24
MORPH_SCALE_LIMITS = (0.65, 1.35)
MORPH_HEIGHT_LIMIT = 0.12
MORPH_REG_WEIGHT = np.array([0.12, 0.12, 0.12, 0.12, 1.0])
JOINT_LIMIT_MARGIN = 0.05
JOINT_LIMIT_WEIGHT = 0.30
CONTACT_FORCE_START = 20.0
CONTACT_FORCE_SPAN = 100.0
STANCE_FLOOR_WEIGHT = 14.0
SWING_FLOOR_WEIGHT = 4.0
FLOOR_TRANSITION_WIDTH = 0.005
ROOT_BOUNDS = np.array([0.20, 0.15, 0.24, 0.30, 0.30])
ROOT_WEIGHTS = np.array([0.65, 0.55, 0.45, 0.20, 0.20])
WARM_START_ITERATIONS = 3
WARM_START_TOLERANCE = 2e-3
WARM_START_COM_WEIGHT = 0.90
WARM_START_SKATING_WEIGHT = 5.0
WARM_START_TEMPORAL_WEIGHTS = np.array([0.30, 0.30, 0.35, 0.12, 0.12, *([0.035] * 12)])
REFINEMENT_SWEEPS = 4
REFINEMENT_DAMPING = 0.05
REFINEMENT_MAX_STEP = 0.12
VELOCITY_WEIGHTS = np.array([0.015, 0.015, 0.020, 0.008, 0.008, *([0.00072] * 12)])
ACCELERATION_WEIGHTS = np.array([0.002, 0.002, 0.003, 0.001, 0.001, *([0.00010] * 12)])
SKATING_VELOCITY_WEIGHT = 0.055
ZMP_WEIGHT = 0.065
ZMP_HUMAN_COM_FRACTION = 0.25
GRAVITY = 9.81
HEIGHT_PROJECTION_WINDOW = 7
ROOT_JACOBIAN = ROOT_WEIGHTS[:, None] * np.eye(STATE_SIZE)[:ROOT_DOF_COUNT]


def _contact_weights(trial: Trial) -> FloatArray:
    """Ease the clipped GRF ramp to zero slope at contact onset and saturation."""
    ramp = np.clip((trial.grf[:, :, 2] - CONTACT_FORCE_START) / CONTACT_FORCE_SPAN, 0, 1)
    return ramp**2 * (3 - 2 * ramp)


def _block_jacobian(blocks: FloatArray) -> sparse.csr_matrix:
    """Pack one Jacobian block per frame into a sparse block diagonal matrix."""
    return sparse.bsr_matrix((blocks, np.arange(len(blocks)), np.arange(len(blocks) + 1))).tocsr()


def _morphed_targets(targets: Targets, phi: FloatArray, phi_init: FloatArray) -> Targets:
    """Apply per-link scale changes and a shared root height offset."""
    scale_delta = (phi[:4] - phi_init[:4]).reshape(2, 2)
    offset = np.array([0.0, 0.0, phi[4]])
    positions = targets.positions + np.cumsum(
        targets.segment_vectors * scale_delta[..., None], axis=2
    )
    return replace(targets, root=targets.root + offset, positions=positions + offset)


def _floor_terms(
    g1: G1KinematicsHelper,
    normal: FloatArray,
    mapping: FloatArray,
    contact: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Linearize signed stance clearance and penalize swing penetration."""
    jacobian = np.empty((2, mapping.shape[1]))
    error = np.empty(2)
    weights = np.empty(2)
    for side, body in enumerate(g1.leg_body_ids[:, 3]):
        point = g1.foot_support(side, normal)
        height = normal @ point
        stance_weight = STANCE_FLOOR_WEIGHT * contact[side]
        swing_weight = SWING_FLOOR_WEIGHT * (1.0 - contact[side])
        depth = max(0.0, -height)
        transition = min(depth, FLOOR_TRANSITION_WIDTH)
        penetration = depth - transition + transition**2 / (2 * FLOOR_TRANSITION_WIDTH)
        weight = stance_weight + swing_weight * transition / FLOOR_TRANSITION_WIDTH
        jacobian[side] = weight * (normal @ g1.point_jacobian(body, point) @ mapping)
        error[side] = -stance_weight * height + swing_weight * penetration
        weights[side] = weight
    return jacobian, error, weights


def _identify_morphing(
    targets: Targets,
    calibration: Calibration,
    g1: G1KinematicsHelper,
    normal: FloatArray,
    contact: FloatArray,
) -> Targets:
    """Jointly fit shared morphology and the joint pose of each sampled frame."""
    phi_init = np.r_[(g1.limb_lengths / calibration.limb_lengths).ravel(), 0.0]
    frames = np.linspace(
        0, len(targets.time) - 1, min(MORPH_FRAME_COUNT, len(targets.time)), dtype=int
    )
    sample_count = len(frames)
    lower, upper = g1.joint_limits.T
    neutral = np.clip(g1.model.qpos0[g1.qpos_indices], lower, upper)
    mapping = np.eye(g1.model.nv)[:, g1.dof_indices]
    limit_identity = np.eye(len(neutral))
    root_correction = np.zeros(ROOT_DOF_COUNT)
    inner_lower = lower + JOINT_LIMIT_MARGIN
    inner_upper = upper - JOINT_LIMIT_MARGIN
    # Per leg, the first two feature vectors are the knee and ankle positions.
    position_jac = np.zeros((sample_count, 2, 5, 3, len(phi_init)))
    for side in range(2):
        thigh_index = 2 * side
        thigh = targets.segment_vectors[frames, side, 0]
        position_jac[:, side, :2, :, thigh_index] = thigh[:, None, :]
        position_jac[:, side, 1, :, thigh_index + 1] = targets.segment_vectors[frames, side, 1]

    def _linearize(parameters: FloatArray) -> tuple[FloatArray, sparse.csr_matrix]:
        phi = parameters[: len(phi_init)]
        joints = parameters[len(phi_init) :].reshape(sample_count, -1)
        morphed = _morphed_targets(targets, phi, phi_init)
        errors = []
        joint_blocks = []
        morph_blocks = []
        for index, frame in enumerate(frames):
            state = np.r_[root_correction, joints[index]]
            set_retargeting_state(g1, morphed.root[frame], morphed.euler[frame], state)
            leg_jac, leg_error = leg_tracking_terms(g1, morphed, frame, mapping)
            floor_jac, floor_error, weights = _floor_terms(g1, normal, mapping, contact[frame])
            joint = joints[index]
            limit_error = joint - np.clip(joint, inner_lower, inner_upper)
            limit_jac = limit_identity * (limit_error != 0.0)[:, None]

            floor_morph_jac = np.zeros((2, len(phi_init)))
            floor_morph_jac[:, -1] = weights * normal[2]
            errors.append(np.r_[-leg_error, -floor_error, JOINT_LIMIT_WEIGHT * limit_error])
            joint_blocks.append(np.vstack((leg_jac, floor_jac, JOINT_LIMIT_WEIGHT * limit_jac)))
            morph_blocks.append(
                np.vstack(
                    (
                        -position_jac[index].reshape(-1, len(phi_init)),
                        floor_morph_jac,
                        np.zeros((len(neutral), len(phi_init))),
                    )
                )
            )

        jacobian = sparse.hstack(
            (
                sparse.csr_matrix(np.vstack(morph_blocks)),
                _block_jacobian(np.array(joint_blocks)),
            )
        )
        prior = sparse.hstack(
            (
                sparse.diags(MORPH_REG_WEIGHT),
                sparse.csr_matrix((len(phi_init), joints.size)),
            )
        )
        residual = np.r_[np.concatenate(errors), MORPH_REG_WEIGHT * (phi - phi_init)]
        return residual, sparse.vstack((jacobian, prior), format="csr")

    initial = np.r_[phi_init, np.tile(neutral, sample_count)]
    bounds = (
        np.r_[
            MORPH_SCALE_LIMITS[0] * phi_init[:4], -MORPH_HEIGHT_LIMIT, np.tile(lower, sample_count)
        ],
        np.r_[
            MORPH_SCALE_LIMITS[1] * phi_init[:4], MORPH_HEIGHT_LIMIT, np.tile(upper, sample_count)
        ],
    )
    result = least_squares(
        lambda parameters: _linearize(parameters)[0],
        initial,
        jac=lambda parameters: _linearize(parameters)[1],
        bounds=bounds,
        max_nfev=MORPH_MAX_EVALUATIONS,
    )
    return _morphed_targets(targets, result.x[: len(phi_init)], phi_init)


def _frame_terms(
    g1: G1KinematicsHelper,
    targets: Targets,
    frame: int,
    state: FloatArray,
    normal: FloatArray,
    contact: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Set the pose and linearize per-frame tracking, root and floor terms."""
    euler = targets.euler[frame]
    set_retargeting_state(g1, targets.root[frame], euler, state)
    mapping = retargeting_velocity_map(g1, euler[1] + state[4], euler[2])
    leg_jac, leg_error = leg_tracking_terms(g1, targets, frame, mapping)
    floor_jac, floor_error, _ = _floor_terms(g1, normal, mapping, contact)
    jacobian = np.vstack((leg_jac, ROOT_JACOBIAN, floor_jac))
    error = np.r_[leg_error, -ROOT_WEIGHTS * state[:ROOT_DOF_COUNT], floor_error]
    return jacobian, error, mapping


def _foot_terms(
    g1: G1KinematicsHelper,
    mapping: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Return both sole centers and their state Jacobians."""
    feet = np.array([g1.foot_center(side) for side in range(2)])
    jacobian = np.array(
        [g1.point_jacobian(body, foot) @ mapping for body, foot in zip(g1.leg_body_ids[:, 3], feet)]
    )
    return feet, jacobian


def _warm_start(
    g1: G1KinematicsHelper,
    targets: Targets,
    normal: FloatArray,
    contact: FloatArray,
    com_offsets: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Track morphed targets frame by frame with soft CoM and skating terms."""
    state = np.r_[np.zeros(ROOT_DOF_COUNT), g1.model.qpos0[g1.qpos_indices]]
    states = np.empty((len(targets.time), STATE_SIZE))
    tangent = np.eye(3) - np.outer(normal, normal)
    temporal_jac = np.diag(WARM_START_TEMPORAL_WEIGHTS)
    previous_feet = np.zeros((2, 3))
    for frame, weights in enumerate(contact):
        previous_state = state
        for _ in range(WARM_START_ITERATIONS):
            pose_jac, pose_error, mapping = _frame_terms(g1, targets, frame, state, normal, weights)
            feet, foot_jac = _foot_terms(g1, mapping)
            com = g1.full_body_com()
            com_jac = g1.com_jacobian() @ mapping
            com_weight = WARM_START_COM_WEIGHT * weights[:, None]
            relative_com_jac = (com_jac - foot_jac)[:, :2]
            relative_com_error = com_offsets[frame] - (com - feet)[:, :2]
            jacobians = [
                pose_jac,
                (com_weight[..., None] * relative_com_jac).reshape(-1, STATE_SIZE),
            ]
            errors = [pose_error, (com_weight * relative_com_error).ravel()]
            if frame:
                edge_weight = WARM_START_SKATING_WEIGHT * weights * contact[frame - 1]
                jacobians.extend(
                    (
                        temporal_jac,
                        (edge_weight[:, None, None] * (tangent @ foot_jac)).reshape(-1, STATE_SIZE),
                    )
                )
                errors.extend(
                    (
                        WARM_START_TEMPORAL_WEIGHTS * (previous_state - state),
                        (edge_weight[:, None] * ((previous_feet - feet) @ tangent)).ravel(),
                    )
                )
            updated = damped_step(np.vstack(jacobians), np.concatenate(errors), state, lower, upper)
            change = np.max(np.abs(updated - state))
            state = updated
            if change < WARM_START_TOLERANCE:
                break
        states[frame] = state
        set_retargeting_state(g1, targets.root[frame], targets.euler[frame], state)
        previous_feet = np.array([g1.foot_center(side) for side in range(2)])
    return states


def _refine_trajectory(
    g1: G1KinematicsHelper,
    targets: Targets,
    states: FloatArray,
    normal: FloatArray,
    contact: FloatArray,
    zmp_reference: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Solve sparse trajectory-wide Gauss–Newton steps with box projection."""
    count = len(states)
    dt = (targets.time[-1] - targets.time[0]) / (count - 1)
    difference = sparse.diags((-1.0, 1.0), (0, 1), shape=(count - 1, count), format="csr") / dt
    second_difference = difference[:-1, :-1] @ difference
    motion_jac = sparse.vstack(
        (
            sparse.kron(difference, sparse.diags(VELOCITY_WEIGHTS)),
            sparse.kron(second_difference, sparse.diags(ACCELERATION_WEIGHTS)),
        ),
        format="csr",
    )
    nominal = np.zeros_like(states)
    nominal[:, :3] = targets.root
    nominal[:, 3:5] = np.unwrap(targets.euler[:, :2], axis=0)
    tangent = np.eye(3) - np.outer(normal, normal)
    skate_weights = SKATING_VELOCITY_WEIGHT * contact[1:] * contact[:-1]
    skating = sparse.diags(np.repeat(skate_weights.ravel(), 3)) @ sparse.kron(
        difference, sparse.eye(6)
    )
    zmp_weights = ZMP_WEIGHT * (1.0 - np.prod(1.0 - contact[1:-1], axis=1))
    weighted_zmp = sparse.diags(np.repeat(zmp_weights, 2))
    com_acceleration = sparse.kron(second_difference, sparse.eye(2), format="csr")
    damping = REFINEMENT_DAMPING**2 * sparse.eye(states.size, format="csc")
    motion_gram = (motion_jac.T @ motion_jac).tocsc() + damping

    for _ in range(REFINEMENT_SWEEPS):
        pose_jacobians = []
        pose_errors = []
        foot_jacobians = []
        com_jacobians = []
        feet = np.empty((count, 2, 3))
        com = np.empty((count, 3))
        for frame, state in enumerate(states):
            jacobian, error, mapping = _frame_terms(
                g1, targets, frame, state, normal, contact[frame]
            )
            pose_jacobians.append(jacobian)
            pose_errors.append(error)
            feet[frame], foot_jac = _foot_terms(g1, mapping)
            foot_jacobians.append((tangent @ foot_jac).reshape(-1, STATE_SIZE))
            com[frame] = g1.full_body_com()
            com_jacobians.append(g1.com_jacobian() @ mapping)

        com_jac = np.array(com_jacobians)
        height = (com[1:-1] @ normal) / normal[2]
        acceleration = second_difference @ com[:, :2]
        zmp = com[1:-1, :2] - height[:, None] * acceleration / GRAVITY
        horizontal_jac = _block_jacobian(com_jac[:, :2])
        height_jac = (normal @ com_jac[1:-1]) / normal[2]
        height_term = _block_jacobian(-acceleration[..., None] * height_jac[:, None] / GRAVITY)
        edge_cols = sparse.csr_matrix((height_term.shape[0], STATE_SIZE))
        height_term = sparse.hstack((edge_cols, height_term, edge_cols), format="csr")
        acceleration_term = sparse.diags(np.repeat(height / GRAVITY, 2)) @ com_acceleration
        zmp_jac = horizontal_jac[2:-2] - acceleration_term @ horizontal_jac + height_term

        dyn_jac = sparse.vstack(
            (
                _block_jacobian(np.array(pose_jacobians)),
                skating @ _block_jacobian(np.array(foot_jacobians)),
                weighted_zmp @ zmp_jac,
            ),
            format="csr",
        )
        dyn_err = np.r_[
            np.concatenate(pose_errors),
            -skating @ (feet @ tangent).ravel(),
            weighted_zmp @ (zmp_reference[1:-1] - zmp).ravel(),
        ]
        hessian = (dyn_jac.T @ dyn_jac).tocsc() + motion_gram
        gradient = dyn_jac.T @ dyn_err - motion_jac.T @ (motion_jac @ (states + nominal).ravel())
        del dyn_jac
        step = _solve_spd_banded(hessian, gradient).reshape(states.shape)
        at_lower = (states <= lower + ACTIVE_BOUND_TOLERANCE) & (step < 0.0)
        at_upper = (states >= upper - ACTIVE_BOUND_TOLERANCE) & (step > 0.0)
        free = ~(at_lower | at_upper).ravel()
        if not free.all():
            step.fill(0.0)
            step.ravel()[free] = _solve_spd_banded(hessian[free][:, free], gradient[free])
        del hessian
        states = np.clip(
            states + np.clip(step, -REFINEMENT_MAX_STEP, REFINEMENT_MAX_STEP), lower, upper
        )
    return states


def _solve_spd_banded(hessian: sparse.spmatrix, rhs: FloatArray) -> FloatArray:
    """Solve a symmetric positive-definite banded sparse system via in-place Cholesky."""
    coo = hessian.tocoo()
    lower = coo.row >= coo.col
    rows = coo.row[lower]
    cols = coo.col[lower]
    offset = rows - cols
    bandwidth = int(offset.max()) if offset.size else 0
    ab = np.zeros((bandwidth + 1, hessian.shape[0]), dtype=np.float64)
    ab[offset, cols] = coo.data[lower]
    factor = cholesky_banded(ab, lower=True, overwrite_ab=True, check_finite=False)
    return cho_solve_banded((factor, True), rhs, check_finite=False)


def _trajectory_rows(
    g1: G1KinematicsHelper,
    targets: Targets,
    states: FloatArray,
    normal: FloatArray,
) -> FloatArray:
    """Lift the root with a smooth upper envelope of the required floor correction."""
    lift = np.empty(len(states))
    for frame, state in enumerate(states):
        set_retargeting_state(g1, targets.root[frame], targets.euler[frame], state)
        clearance = min(g1.foot_support(side, normal) @ normal for side in range(2))
        lift[frame] = max(0.0, -clearance / normal[2])
    envelope = maximum_filter1d(lift, size=HEIGHT_PROJECTION_WINDOW, mode="nearest")
    lift = uniform_filter1d(envelope, size=HEIGHT_PROJECTION_WINDOW, mode="nearest")
    states[:, 2] = np.minimum(states[:, 2] + lift, ROOT_BOUNDS[2])

    rows = np.empty((len(states), len(CSV_COLUMNS)))
    for frame, state in enumerate(states):
        set_retargeting_state(g1, targets.root[frame], targets.euler[frame], state)
        rows[frame] = trajectory_row(targets.time[frame], g1)
    return rows


def retarget_trajectory(
    trial: Trial, subject: SubjectInfo, calibration: Calibration, g1: G1KinematicsHelper
) -> FloatArray:
    """Identify the trial morphology and return a refined (frames, 23) trajectory."""
    normal = slope_normal(trial.meta.grade)
    contact = _contact_weights(trial)
    targets = build_targets(trial, subject, calibration, g1)
    targets = _identify_morphing(targets, calibration, g1, normal, contact)
    human_com = compute_human_com(trial, subject)
    com_offsets = targets.scale * (human_com[:, None, :2] - targets.human_feet[:, :, :2])
    joint_lower, joint_upper = g1.joint_limits.T
    lower = np.r_[-ROOT_BOUNDS, joint_lower]
    upper = np.r_[ROOT_BOUNDS, joint_upper]
    states = _warm_start(g1, targets, normal, contact, com_offsets, lower, upper)

    # Express treadmill measurements in the same moving world frame as the G1.
    pelvis = (trial.pose.point("LHJC") + trial.pose.point("RHJC")) / 2
    translation = targets.root[:, :2] - targets.scale * pelvis[:, :2]
    world_com = targets.scale * human_com[:, :2] + translation
    world_feet = targets.scale * targets.human_feet[:, :, :2] + translation[:, None]
    total_contact = contact.sum(axis=1)
    support = np.divide(
        (contact[..., None] * world_feet).sum(axis=1),
        total_contact[:, None],
        out=world_com.copy(),
        where=total_contact[:, None] > 0.0,
    )
    zmp_reference = ZMP_HUMAN_COM_FRACTION * world_com + (1.0 - ZMP_HUMAN_COM_FRACTION) * support
    if len(states) >= 3:
        states = _refine_trajectory(
            g1, targets, states, normal, contact, zmp_reference, lower, upper
        )
    return _trajectory_rows(g1, targets, states, normal)


def retarget_file(
    mat_path: str | Path,
    output_root: str | Path | None = None,
    *,
    g1: G1KinematicsHelper | None = None,
    cycles: int | None = None,
) -> Path:
    """Retarget one raw trial .mat file with M3 and save to processed/Sxx/m3/."""
    return run_retarget_file(
        mat_path, "m3", retarget_trajectory, output_root=output_root, g1=g1, cycles=cycles
    )
