"""Data loading, filtering, Hilbert phase extraction, and RHS cycle slicing for gait analysis."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.io import loadmat
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.spatial.transform import Rotation

from src.preprocess.loader import FloatArray, get_steady_state_slice

AUX_CHANNELS = ("pelvis_z", "pelvis_roll", "pelvis_pitch")
RESAMPLE_POINTS = 100
BUTTER_ORDER = 4
BUTTER_CUTOFF_HZ = 15.0
EPS = 1e-12


@dataclass(frozen=True)
class TrialCycles:
    """Phase-aligned per-cycle kinematics, analytic phases, and metadata for one trial."""

    time: FloatArray
    joints: FloatArray
    aux: FloatArray
    rhs: NDArray[np.int64]
    rto: NDArray[np.int64]
    cycles_q: FloatArray
    cycles_dq: FloatArray
    cycles_hilbert_phase: FloatArray
    cycles_aux: FloatArray
    stride_freq_hz: float
    duty_factor: float


def load_gait_events(mat_path: str | Path) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Read local steady-state RHS and RTO frame indices aligned with the exported CSV."""
    record = loadmat(
        mat_path,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["GaitEvent", "FP"],
    )
    n_frames = np.asarray(record["FP"].RGRF, dtype=float).reshape(3, -1).shape[1]
    events = record["GaitEvent"]
    crop = get_steady_state_slice(events.RHS, n_frames)

    def _local_indices(raw_events: object) -> NDArray[np.int64]:
        frames = np.atleast_2d(raw_events)[:, 1]
        idx = np.rint(frames[np.isfinite(frames)]).astype(np.int64) - 1
        idx = np.unique(idx[(idx >= crop.start) & (idx < crop.stop)]) - crop.start
        return idx

    return _local_indices(events.RHS), _local_indices(events.RTO)


def load_csv_trajectory(
    csv_path: str | Path, grade: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Load time (T,), lower-limb joints (T, 12), and detrended pelvis aux channels (T, 3)."""
    rows = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=float)
    time = rows[:, 0]
    joints = rows[:, 1:13]
    root_xyz = rows[:, 13:16]
    # CSV quaternion order is (qw, qx, qy, qz); scipy Rotation expects (qx, qy, qz, qw).
    quat_xyzw = rows[:, [17, 18, 19, 16]]
    euler_xyz = Rotation.from_quat(quat_xyzw).as_euler("xyz", degrees=False)
    pelvis_z_detrended = root_xyz[:, 2] - root_xyz[:, 0] * (grade / 100.0)
    aux = np.column_stack((pelvis_z_detrended, euler_xyz[:, 0], euler_xyz[:, 1]))
    return time, joints, aux


def compute_angular_velocity(
    time: FloatArray,
    signals: FloatArray,
    cutoff_hz: float = BUTTER_CUTOFF_HZ,
    order: int = BUTTER_ORDER,
) -> FloatArray:
    """Compute angular velocities with second-order differences and zero-phase filtering."""
    dt = float(np.median(np.diff(time)))
    fs = 1.0 / dt
    nyq = 0.5 * fs
    if cutoff_hz < 0.9 * nyq and len(time) > 3 * order + 1:
        sos = butter(order, cutoff_hz / nyq, btype="low", output="sos")
        filtered = sosfiltfilt(sos, signals, axis=0)
    else:
        filtered = signals
    return np.gradient(filtered, time, axis=0, edge_order=2)


def compute_hilbert_phase(signals: FloatArray) -> FloatArray:
    """Extract instantaneous phase angles via full-sequence zero-centered Hilbert transform."""
    centered = signals - np.mean(signals, axis=0, keepdims=True)
    analytic = hilbert(centered, axis=0)
    return np.angle(analytic)


def resample_cycle(
    t_cycle: FloatArray,
    values: FloatArray,
    t_query: FloatArray,
) -> FloatArray:
    """Resample cycle values onto query phase times via cubic spline."""
    spline = CubicSpline(t_cycle, values, axis=0)
    return spline(t_query)


def _build_piecewise_query(
    t_start: float,
    t_end: float,
    rto_time: float | None,
    target_duty: float,
    n_points: int,
) -> FloatArray:
    phase = np.linspace(0.0, 1.0, n_points, endpoint=False)
    if rto_time is None or not (t_start < rto_time < t_end):
        return t_start + phase * (t_end - t_start)
    query = np.empty(n_points, dtype=float)
    stance_mask = phase < target_duty
    query[stance_mask] = t_start + (phase[stance_mask] / target_duty) * (rto_time - t_start)
    query[~stance_mask] = rto_time + ((phase[~stance_mask] - target_duty) / (1.0 - target_duty)) * (
        t_end - rto_time
    )
    return query


def extract_trial_cycles(
    csv_path: str | Path,
    mat_path: str | Path,
    grade: int,
    n_points: int = RESAMPLE_POINTS,
    piecewise_rto: bool = False,
) -> TrialCycles:
    """Compute velocities and Hilbert phases before slicing a trial by right heel strikes."""
    time, joints, aux = load_csv_trajectory(csv_path, grade)
    rhs, rto = load_gait_events(mat_path)
    rhs = rhs[rhs < len(time)]
    rto = rto[rto < len(time)]

    dq = compute_angular_velocity(time, joints)
    hilbert_phase_unwrapped = np.unwrap(compute_hilbert_phase(joints), axis=0)

    durations: list[float] = []
    duties: list[float] = []
    rto_per_cycle: list[float | None] = []
    valid_pairs: list[tuple[int, int]] = []
    for start, end in pairwise(rhs):
        if end - start < 10:
            continue
        valid_pairs.append((int(start), int(end)))
        dur = float(time[end] - time[start])
        durations.append(dur)
        in_cycle = rto[(rto > start) & (rto < end)]
        if len(in_cycle) > 0:
            t_rto = float(time[in_cycle[0]])
            rto_per_cycle.append(t_rto)
            duties.append((t_rto - float(time[start])) / dur)
        else:
            rto_per_cycle.append(None)

    mean_duty = float(np.mean(duties)) if duties else 0.60
    stride_freq_hz = 1.0 / float(np.mean(durations))

    n_cycles = len(valid_pairs)
    cycles_q = np.empty((n_cycles, n_points, joints.shape[1]), dtype=float)
    cycles_dq = np.empty_like(cycles_q)
    cycles_phase = np.empty_like(cycles_q)
    cycles_aux = np.empty((n_cycles, n_points, aux.shape[1]), dtype=float)

    for idx, ((start, end), t_rto) in enumerate(zip(valid_pairs, rto_per_cycle)):
        t_seg = time[start : end + 1]
        if piecewise_rto:
            t_query = _build_piecewise_query(t_seg[0], t_seg[-1], t_rto, mean_duty, n_points)
        else:
            t_query = np.linspace(t_seg[0], t_seg[-1], n_points, endpoint=False)

        cycles_q[idx] = resample_cycle(t_seg, joints[start : end + 1], t_query)
        cycles_dq[idx] = resample_cycle(t_seg, dq[start : end + 1], t_query)
        phase_interp = resample_cycle(t_seg, hilbert_phase_unwrapped[start : end + 1], t_query)
        cycles_phase[idx] = (phase_interp + np.pi) % (2.0 * np.pi) - np.pi
        cycles_aux[idx] = resample_cycle(t_seg, aux[start : end + 1], t_query)

    return TrialCycles(
        time=time,
        joints=joints,
        aux=aux,
        rhs=rhs,
        rto=rto,
        cycles_q=cycles_q,
        cycles_dq=cycles_dq,
        cycles_hilbert_phase=cycles_phase,
        cycles_aux=cycles_aux,
        stride_freq_hz=stride_freq_hz,
        duty_factor=mean_duty,
    )


def load_raw_hip_knee_cycle_mean(
    mat_path: str | Path,
    n_points: int = RESAMPLE_POINTS,
) -> FloatArray:
    """Return mean raw human left hip/knee sagittal cycle (n_points, 2) in deg with DC preserved."""
    record = loadmat(
        mat_path,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["Joint", "GaitEvent", "FP"],
    )
    n_frames = np.asarray(record["FP"].RGRF, dtype=float).reshape(3, -1).shape[1]
    events = record["GaitEvent"]
    crop = get_steady_state_slice(events.RHS, n_frames)

    lhip = -np.asarray(record["Joint"].LHip.Angle, dtype=float)[crop, 1]
    lknee = np.asarray(record["Joint"].LKnee.Angle, dtype=float)[crop, 1]
    signals = np.column_stack((lhip, lknee))

    frames = np.atleast_2d(events.RHS)[:, 1]
    rhs = np.rint(frames[np.isfinite(frames)]).astype(np.int64) - 1
    rhs = np.unique(rhs[(rhs >= crop.start) & (rhs < crop.stop)]) - crop.start
    rhs = rhs[rhs < len(signals)]

    cycles: list[FloatArray] = []
    for start, end in pairwise(rhs):
        if end - start < 10:
            continue
        t_seg = np.linspace(0.0, 1.0, end - start + 1)
        t_query = np.linspace(0.0, 1.0, n_points, endpoint=False)
        cycles.append(resample_cycle(t_seg, signals[start : end + 1], t_query))
    return np.mean(np.stack(cycles, axis=0), axis=0)


def extract_raw_human_cycles(
    mat_path: str | Path,
    n_points: int = RESAMPLE_POINTS,
) -> tuple[FloatArray, FloatArray]:
    """Return raw human angles and Hilbert phases in radians, aligned to G1 (cycles, points, 12)."""
    data = loadmat(
        mat_path,
        variable_names=["Joint", "GaitEvent", "FP"],
        squeeze_me=True,
        struct_as_record=False,
    )
    joint = data["Joint"]
    events = data["GaitEvent"]
    n_frames = np.asarray(data["FP"].RGRF, dtype=float).reshape(3, -1).shape[1]
    steady = get_steady_state_slice(events.RHS, n_frames)

    lhip = np.asarray(joint.LHip.Angle, dtype=float)[steady]
    lknee = np.asarray(joint.LKnee.Angle, dtype=float)[steady]
    lankle = np.asarray(joint.LAnkle.Angle, dtype=float)[steady]
    rhip = np.asarray(joint.RHip.Angle, dtype=float)[steady]
    rknee = np.asarray(joint.RKnee.Angle, dtype=float)[steady]
    rankle = np.asarray(joint.RAnkle.Angle, dtype=float)[steady]

    signals = np.deg2rad(
        np.column_stack(
            (
                -lhip[:, 1],
                lhip[:, 0],
                lhip[:, 2],
                lknee[:, 1],
                lankle[:, 1],
                lankle[:, 0],
                -rhip[:, 1],
                -rhip[:, 0],
                -rhip[:, 2],
                rknee[:, 1],
                rankle[:, 1],
                -rankle[:, 0],
            )
        )
    )
    phase = np.unwrap(compute_hilbert_phase(signals), axis=0)

    raw_frames = np.atleast_2d(events.RHS)[:, 1]
    rhs = np.rint(raw_frames[np.isfinite(raw_frames)]).astype(np.int64) - 1
    rhs = np.unique(rhs[(rhs >= steady.start) & (rhs < steady.stop)]) - steady.start
    rhs = rhs[rhs < len(signals)]

    cycles_q: list[FloatArray] = []
    cycles_phase: list[FloatArray] = []
    for start, end in pairwise(rhs):
        if end - start < 10:
            continue
        t_cycle = np.linspace(0.0, 1.0, end - start + 1)
        t_query = np.linspace(0.0, 1.0, n_points, endpoint=False)
        cycles_q.append(resample_cycle(t_cycle, signals[start : end + 1], t_query))
        cycles_phase.append(resample_cycle(t_cycle, phase[start : end + 1], t_query))

    q = np.stack(cycles_q, axis=0)
    phi = np.stack(cycles_phase, axis=0)
    return q, (phi + np.pi) % (2.0 * np.pi) - np.pi
