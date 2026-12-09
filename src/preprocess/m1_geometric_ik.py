"""M1: Segment-scaled geometric inverse kinematics retargeting.

Reference:
    Darvish et al., "Whole-Body Geometric Retargeting for Humanoid Robots",
    IEEE-RAS Humanoids 2019; Darvish et al., IEEE T-RO 2023.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from src.preprocess.common import (
    Calibration,
    G1KinematicsHelper,
    build_targets,
    damped_step,
    leg_tracking_terms,
    run_retarget_file,
    trajectory_row,
)
from src.preprocess.loader import FloatArray, SubjectInfo, Trial

MAX_ITERATIONS = 16
STEP_TOLERANCE = 1e-4


def retarget_trajectory(
    trial: Trial, subject: SubjectInfo, calibration: Calibration, g1: G1KinematicsHelper
) -> FloatArray:
    """Retarget a trial with fixed-root geometric IK and return (frames, 23) data."""
    targets = build_targets(trial, subject, calibration, g1)
    angles = g1.model.qpos0[g1.qpos_indices].copy()
    lower, upper = g1.joint_limits.T
    velocity_map = np.eye(g1.model.nv)[:, g1.dof_indices]
    quat = Rotation.from_euler("xyz", targets.euler).as_quat(scalar_first=True)
    rows = []

    for frame, time in enumerate(targets.time):
        root = np.concatenate((targets.root[frame], quat[frame]))
        for _ in range(MAX_ITERATIONS):
            g1.set_pose(root, angles)
            jac, error = leg_tracking_terms(g1, targets, frame, velocity_map)
            updated = damped_step(jac, error, angles, lower, upper)
            change = np.max(np.abs(updated - angles))
            angles = updated
            if change < STEP_TOLERANCE:
                break
        g1.set_pose(root, angles)
        rows.append(trajectory_row(time, g1))
    return np.stack(rows)


def retarget_file(
    mat_path: str | Path,
    output_root: str | Path | None = None,
    *,
    g1: G1KinematicsHelper | None = None,
    cycles: int | None = None,
) -> Path:
    """Retarget one raw trial .mat file with M1 and save to processed/Sxx/m1/."""
    return run_retarget_file(
        mat_path, "m1", retarget_trajectory, output_root=output_root, g1=g1, cycles=cycles
    )
