"""Flat, left sagittal hip/knee trials and subject-balanced RHS references."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Polygon
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

from src.analysis.data import (
    RESAMPLE_POINTS,
    compute_angular_velocity,
    extract_trial_cycles,
)
from src.config import (
    CSV_COLUMNS,
    FLAT_SPEEDS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    discover_locomotion_trials,
)

from .model import ConditionPriorParams, EllipseParams

SUBJECTS = tuple(f"S{number:02d}" for number in range(1, 13))
JOINTS = (0, 3)


@dataclass(frozen=True)
class ReferenceOrbit:
    """One periodic RHS stride, sampled on [0,1) without a duplicate endpoint."""

    q_deg: np.ndarray  # (100, 2)
    x: np.ndarray  # (100, 2)
    dq_ref: np.ndarray  # (100, 2), degrees/s
    subject_cycles_deg: np.ndarray  # (12, 100, 2), one mean per subject
    frequency_hz: float
    center_deg: np.ndarray


@dataclass(frozen=True)
class GaitData:
    """All original frames plus separate references, in one fixed coordinate system."""

    speeds: tuple[int, ...]
    prior_params: ConditionPriorParams
    ellipse_params: EllipseParams
    ref_orbits: dict[int, ReferenceOrbit]
    x: np.ndarray  # (N, 2)
    dx: np.ndarray  # (N, 2), normalized units/s
    speed_kph: np.ndarray  # (N,)
    gait_code: np.ndarray  # (N,)

    def metadata(self) -> dict:
        """Use plain Python values so checkpoints can be read with weights_only=True."""
        return {
            "speeds": self.speeds,
            "subjects": SUBJECTS,
            "joints": JOINTS,
            "points": RESAMPLE_POINTS,
            "prior": asdict(self.prior_params),
            "ellipse": asdict(self.ellipse_params),
        }


def _chebyshev_interior_center(orbit_deg: np.ndarray) -> np.ndarray:
    """Find the maximum inscribed circle center (Chebyshev center) inside a closed 2D orbit.

    For highly non-convex Run gaits, the arithmetic mean sits near the stance notch edge;
    placing the repelling origin at the Chebyshev center maximizes clearance to the entire loop.
    """
    smooth = savgol_filter(orbit_deg, window_length=7, polyorder=3, axis=0, mode="wrap")
    polygon = Polygon(np.vstack((smooth, smooth[0])), closed=True)
    tree = cKDTree(smooth)
    lo = smooth.min(axis=0)
    hi = smooth.max(axis=0)

    def _best_in_box(box_lo: np.ndarray, box_hi: np.ndarray, n: int) -> np.ndarray | None:
        gx = np.linspace(box_lo[0], box_hi[0], n)
        gy = np.linspace(box_lo[1], box_hi[1], n)
        xx, yy = np.meshgrid(gx, gy, indexing="xy")
        pts = np.column_stack((xx.ravel(), yy.ravel()))
        inside = polygon.contains_points(pts)
        if not np.any(inside):
            return None
        cand = pts[inside]
        dists, _ = tree.query(cand, k=1)
        return cand[int(np.argmax(dists))]

    coarse = _best_in_box(lo, hi, 81)
    if coarse is None:
        return orbit_deg.mean(axis=0)
    pad = 0.05 * (hi - lo)
    fine = _best_in_box(coarse - pad, coarse + pad, 41)
    return fine if fine is not None else coarse


def fit_condition_prior(
    centers: dict[int, np.ndarray], frequencies: dict[int, float]
) -> ConditionPriorParams:
    """Least-squares affine fits to the three physical outputs, separately per gait."""
    speeds = np.array(sorted(centers), dtype=float)
    if not len(speeds):
        raise ValueError("At least one speed is required.")
    targets = np.array([(*centers[speed], frequencies[speed]) for speed in sorted(centers)])
    intercepts = []
    slopes = []
    for is_run in (False, True):
        selected = (speeds >= 6) == is_run
        if not selected.any():
            selected = np.ones_like(selected)
        branch = speeds[selected]
        outputs = targets[selected]
        slope = np.zeros(3)
        if len(branch) > 1:
            deviation = branch - branch.mean()
            slope = (deviation @ outputs) / (deviation @ deviation)
        intercept = outputs.mean(axis=0) - slope * branch.mean()
        intercepts.append(tuple(intercept.tolist()))
        slopes.append(tuple(slope.tolist()))
    return ConditionPriorParams(
        float(speeds.min()), float(speeds.max()), tuple(intercepts), tuple(slopes)
    )


def _fit_ellipse(centered_deg: np.ndarray, velocity_deg: np.ndarray) -> EllipseParams:
    """Match second moments about the physical prior, with RMS radius as the common scale.

    A uniformly traversed ellipse has principal second moments A²/2 and
    B²/2. Mean signed angular momentum selects the direction of circulation.
    """
    moment = centered_deg.T @ centered_deg / len(centered_deg)
    eigenvalues, eigenvectors = np.linalg.eigh(moment)
    if eigenvalues[0] <= 1e-10:
        raise ValueError("Degenerate hip/knee covariance; cannot fit an ellipse.")
    scale = np.sqrt(np.trace(moment))
    major, minor = np.sqrt(2.0 * eigenvalues[::-1]) / scale
    direction = eigenvectors[:, -1]
    angle = np.arctan2(direction[1], direction[0]) % np.pi
    circulation = centered_deg[:, 0] * velocity_deg[:, 1] - centered_deg[:, 1] * velocity_deg[:, 0]
    sign = 1.0 if circulation.mean() >= 0 else -1.0
    return EllipseParams(float(major), float(minor), float(angle), sign, float(scale))


def _reference(
    subject_cycles: np.ndarray,
    frequency: float,
    center: np.ndarray,
    scale: float,
) -> ReferenceOrbit:
    """Smooth across the RHS seam, then differentiate the same periodic curve in seconds."""
    population = subject_cycles.mean(axis=0)
    smooth = savgol_filter(population, window_length=7, polyorder=3, axis=0, mode="wrap")
    time = np.linspace(0.0, 1.0 / frequency, len(smooth) + 1)
    closed = np.vstack((smooth, smooth[0]))
    spline = CubicSpline(time, closed, bc_type="periodic", axis=0)
    velocity = spline(time[:-1], 1)
    return ReferenceOrbit(
        smooth, (smooth - center) / scale, velocity, subject_cycles, frequency, center
    )


def load_gait_data(
    speeds: tuple[int, ...] = FLAT_SPEEDS,
    *,
    raw_root: Path = RAW_DATA_DIR,
    processed_root: Path = PROCESSED_DATA_DIR,
    prior_params: ConditionPriorParams | None = None,
    ellipse_params: EllipseParams | None = None,
) -> GaitData:
    """Load every S01–S12 trial for the selected speeds, failing on incomplete data.

    Cycle means give each subject equal weight regardless of trial duration.
    DSM instead sees every original frame. Pass both checkpoint fits when
    evaluating a subset so that neither the origin nor the units change.
    """
    speeds = tuple(sorted(set(speeds)))
    if not speeds or not set(speeds).issubset(FLAT_SPEEDS):
        raise ValueError(f"Choose one or more flat speeds from {FLAT_SPEEDS}.")
    if (prior_params is None) != (ellipse_params is None):
        raise ValueError("Supply both checkpoint fits or neither.")
    trials = {}
    for trial in discover_locomotion_trials(raw_root):
        if trial.subject not in SUBJECTS or trial.speed_kph not in speeds or trial.grade != 0:
            continue
        key = (trial.subject, trial.speed_kph)
        if key in trials or (trial.gait_type == "running") != (trial.speed_kph >= 6):
            raise ValueError(f"Ambiguous flat trial: {trial.mat_path}")
        trials[key] = trial

    frame_angles = []
    frame_velocities = []
    frame_speeds = []
    subjects_by_speed = {}
    centers = {}
    frequencies = {}
    for speed in speeds:
        subject_cycles = []
        subject_frequencies = []
        for subject in SUBJECTS:
            if (subject, speed) not in trials:
                raise FileNotFoundError(f"Missing flat MAT trial for {subject} at {speed} km/h.")
            trial = trials[subject, speed]
            csv_path = processed_root / subject / trial.csv_name
            with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream), [])
            if tuple(header[:20]) != CSV_COLUMNS[:20]:
                raise ValueError(f"Unexpected joint or pelvis column order in {csv_path}")
            cycles = extract_trial_cycles(
                csv_path, trial.mat_path, grade=0, n_points=RESAMPLE_POINTS
            )
            angles = np.rad2deg(cycles.joints[:, JOINTS])
            velocity = compute_angular_velocity(cycles.time, angles)
            mean_cycle = np.rad2deg(cycles.cycles_q[:, :, JOINTS].mean(axis=0))
            if not all(np.isfinite(array).all() for array in (angles, velocity, mean_cycle)):
                raise ValueError(f"Nonfinite kinematics in {csv_path}")
            if not np.isfinite(cycles.stride_freq_hz) or cycles.stride_freq_hz <= 0:
                raise ValueError(f"Invalid RHS cadence in {trial.mat_path}")
            frame_angles.append(angles)
            frame_velocities.append(velocity)
            frame_speeds.append(np.full(len(angles), speed, dtype=np.float32))
            subject_cycles.append(mean_cycle)
            subject_frequencies.append(cycles.stride_freq_hz)
        subjects_by_speed[speed] = np.stack(subject_cycles)
        centers[speed] = _chebyshev_interior_center(subjects_by_speed[speed].mean(axis=0))
        frequencies[speed] = float(np.mean(subject_frequencies))

    if prior_params is None:
        prior_params = fit_condition_prior(centers, frequencies)
    speed_kph = np.concatenate(frame_speeds)
    gait_code = (speed_kph >= 6).astype(np.float32)
    centered = np.concatenate(frame_angles)
    velocity = np.concatenate(frame_velocities)
    for speed in speeds:
        gait = int(speed >= 6)
        intercept = np.asarray(prior_params.intercepts[gait][:2])
        slope = np.asarray(prior_params.slopes[gait][:2])
        centers[speed] = intercept + slope * speed
        centered[speed_kph == speed] -= centers[speed]
    if ellipse_params is None:
        ellipse_params = _fit_ellipse(centered, velocity)
    scale = ellipse_params.scale_deg
    references = {
        speed: _reference(subjects_by_speed[speed], frequencies[speed], centers[speed], scale)
        for speed in speeds
    }
    return GaitData(
        speeds,
        prior_params,
        ellipse_params,
        references,
        (centered / scale).astype(np.float32),
        (velocity / scale).astype(np.float32),
        speed_kph,
        gait_code,
    )
