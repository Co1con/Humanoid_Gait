"""Quantitative periodicity, coordination, and low-dimensional manifold analysis for G1 gait."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.io import loadmat
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.spatial.transform import Rotation

from src.config import D_PER_INDICES, G1_LOWER_JOINTS, LEG_JOINTS
from src.preprocess.loader import FloatArray, get_steady_state_slice

# Mirror sign convention verified from Unitree G1 g1.xml joint axes:
# pitch/knee share +Y axis (+1); hip_roll/ankle_roll (+X) and hip_yaw (+Z) invert between left/right (-1).
MIRROR_SIGNS = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=float)
AUX_CHANNELS = ("pelvis_z", "pelvis_roll", "pelvis_pitch")
SAGITTAL_PLUS_HIP_ROLL_INDICES = D_PER_INDICES
CRP_JOINT_PAIRS = (
    ("hip_pitch-knee", (0, 3), (6, 9)),
    ("knee-ankle_pitch", (3, 4), (9, 10)),
    ("hip_pitch-ankle_pitch", (0, 4), (6, 10)),
    ("hip_pitch-hip_roll", (0, 1), (6, 7)),
    ("hip_pitch-hip_yaw", (0, 2), (6, 8)),
)

RESAMPLE_POINTS = 100
BUTTER_ORDER = 4
BUTTER_CUTOFF_HZ = 15.0
HER_BAND_RATIO = 0.10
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


def load_csv_trajectory(csv_path: str | Path, grade: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Load time (T,), lower-limb joints (T, 12), and detrended pelvis aux channels (T, 3)."""
    rows = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=float)
    time = rows[:, 0]
    joints = rows[:, 1:13]
    root_xyz = rows[:, 13:16]
    # CSV quaternion order is (qw, qx, qy, qz); scipy Rotation expects (qx, qy, qz, qw).
    quat_xyzw = rows[:, [17, 18, 19, 16]]
    euler_xyz = Rotation.from_quat(quat_xyzw).as_euler("xyz", degrees=False)
    # Remove linear ramp elevation along inclined treadmill to isolate cyclic vertical CoM/pelvis bounce.
    pelvis_z_detrended = root_xyz[:, 2] - root_xyz[:, 0] * (grade / 100.0)
    aux = np.column_stack((pelvis_z_detrended, euler_xyz[:, 0], euler_xyz[:, 1]))
    return time, joints, aux


def compute_angular_velocity(
    time: FloatArray,
    signals: FloatArray,
    cutoff_hz: float = BUTTER_CUTOFF_HZ,
    order: int = BUTTER_ORDER,
) -> FloatArray:
    """Compute zero-phase Butterworth filtered angular velocities via second-order differentiation."""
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
    """Extract instantaneous phase angles via full-sequence zero-centered Hilbert transform (Lamb & Stockl, 2014)."""
    centered = signals - np.mean(signals, axis=0, keepdims=True)
    analytic = hilbert(centered, axis=0)
    return np.angle(analytic)


def _resample_cycle(
    t_cycle: FloatArray,
    values: FloatArray,
    t_query: FloatArray,
) -> FloatArray:
    spline = CubicSpline(t_cycle, values, axis=0)
    return spline(t_query)


def _build_piecewise_query(
    t_start: float,
    t_end: float,
    rto_time: float | None,
    target_duty: float,
    n_points: int,
) -> FloatArray:
    """Build piecewise-linear query times aligning RTO to target_duty (Helwig et al., 2011)."""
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
    """Load one trial, compute velocities and Hilbert phases on the full series, and slice by RHS."""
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

        cycles_q[idx] = _resample_cycle(t_seg, joints[start : end + 1], t_query)
        cycles_dq[idx] = _resample_cycle(t_seg, dq[start : end + 1], t_query)
        phase_interp = _resample_cycle(t_seg, hilbert_phase_unwrapped[start : end + 1], t_query)
        cycles_phase[idx] = (phase_interp + np.pi) % (2.0 * np.pi) - np.pi
        cycles_aux[idx] = _resample_cycle(t_seg, aux[start : end + 1], t_query)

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


def compute_her_welch(
    time: FloatArray,
    signals: FloatArray,
    stride_freq_hz: float,
    max_harmonic: int = 3,
    band_ratio: float = HER_BAND_RATIO,
) -> FloatArray:
    """Compute time-domain Harmonic Energy Ratio via Hann-windowed Welch PSD."""
    dt = float(np.median(np.diff(time)))
    fs = 1.0 / dt
    # Use ~8 strides per Welch segment for fine frequency resolution with low variance.
    nperseg = min(len(time), max(256, round(8.0 * fs / max(stride_freq_hz, 0.2))))
    centered = signals - np.mean(signals, axis=0, keepdims=True)
    freqs, psd = welch(centered, fs=fs, window="hann", nperseg=nperseg, axis=0)

    total_power = np.trapezoid(psd, freqs, axis=0)
    harmonic_mask = np.zeros_like(freqs, dtype=bool)
    half_band = max(band_ratio * stride_freq_hz, 1.5 * float(freqs[1] - freqs[0]))
    for k in range(1, max_harmonic + 1):
        center = k * stride_freq_hz
        harmonic_mask |= np.abs(freqs - center) <= half_band

    harmonic_power = np.trapezoid(psd * harmonic_mask[:, None], freqs, axis=0)
    return np.divide(harmonic_power, np.maximum(total_power, EPS))


def compute_her_phase_domain(
    cycles_q: FloatArray,
    max_harmonic: int = 3,
) -> tuple[FloatArray, FloatArray]:
    """Compute leakage-free phase-domain HER (K harmonics) and K95 harmonic truncation order."""
    centered = cycles_q - np.mean(cycles_q, axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, axis=1)
    # Exclude DC (k=0); double interior bins for one-sided Parseval power.
    power = np.abs(spectrum[:, 1:, :]) ** 2
    if centered.shape[1] % 2 == 0:
        power[:, :-1, :] *= 2.0
    else:
        power *= 2.0

    total = np.maximum(np.sum(power, axis=1), EPS)
    her_per_cycle = np.sum(power[:, :max_harmonic, :], axis=1) / total
    her_mean = np.mean(her_per_cycle, axis=0)

    cum_ratio = np.cumsum(np.mean(power / total[:, None, :], axis=0), axis=0)
    k95 = np.argmax(cum_ratio >= 0.95, axis=0) + 1
    return her_mean, k95.astype(float)


def compute_orbital_coherence(
    cycles_q: FloatArray,
    cycles_dq: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute normalized phase-plane tube width, Orbital Coherence (OC), and phase monotonicity."""
    n_channels = cycles_q.shape[2]
    q_mean = np.mean(cycles_q, axis=(0, 1), keepdims=True)
    q_std = np.maximum(np.std(cycles_q, axis=(0, 1), keepdims=True), EPS)
    dq_mean = np.mean(cycles_dq, axis=(0, 1), keepdims=True)
    dq_std = np.maximum(np.std(cycles_dq, axis=(0, 1), keepdims=True), EPS)

    qn = (cycles_q - q_mean) / q_std
    dqn = (cycles_dq - dq_mean) / dq_std

    mean_qn = np.mean(qn, axis=0, keepdims=True)
    mean_dqn = np.mean(dqn, axis=0, keepdims=True)
    dist_sq = (qn - mean_qn) ** 2 + (dqn - mean_dqn) ** 2

    # Per-phase cross-sectional RMS radius, averaged across the gait cycle.
    tube_width = np.mean(np.sqrt(np.mean(dist_sq, axis=0)), axis=0)
    # Exact phase-plane R^2 (total mean squared norm of standardized [qn, dqn] is 2.0).
    oc = np.clip(1.0 - np.mean(dist_sq, axis=(0, 1)) / 2.0, 0.0, 1.0)

    # Monotonicity score of the mean phase-portrait angle (Villarreal et al., 2017):
    # fraction of phase steps advancing in the dominant winding direction.
    monotonicity = np.empty(n_channels, dtype=float)
    for ch in range(n_channels):
        angles = np.arctan2(mean_dqn[0, :, ch], mean_qn[0, :, ch])
        dtheta = np.diff(np.unwrap(np.append(angles, angles[0])))
        dominant_sign = 1.0 if np.sum(dtheta) >= 0 else -1.0
        monotonicity[ch] = float(np.mean(dominant_sign * dtheta > 0.0))

    return tube_width, oc, monotonicity


def compute_bilateral_symmetry(mean_q: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Compute bilateral anti-phase correlation (BAS) and left/right ROM symmetry ratio for 6 joint pairs."""
    n_points = mean_q.shape[0]
    half_shift = n_points // 2
    bas = np.empty(len(LEG_JOINTS), dtype=float)
    rom_ratio = np.empty(len(LEG_JOINTS), dtype=float)

    for j in range(len(LEG_JOINTS)):
        left = mean_q[:, j]
        right_shifted = MIRROR_SIGNS[j] * np.roll(mean_q[:, j + 6], half_shift)
        l_cent = left - np.mean(left)
        r_cent = right_shifted - np.mean(right_shifted)
        denom = float(np.linalg.norm(l_cent) * np.linalg.norm(r_cent))
        bas[j] = float(np.dot(l_cent, r_cent) / denom) if denom > EPS else 0.0

        rom_l = float(np.ptp(left))
        rom_r = float(np.ptp(mean_q[:, j + 6]))
        rom_ratio[j] = min(rom_l, rom_r) / max(rom_l, rom_r, EPS)

    return bas, rom_ratio


def compute_cmc(curves: FloatArray, remove_offset: bool = False) -> FloatArray:
    """Compute Coefficient of Multiple Correlation (Kadaba 1989 / Ferrari 2010) over (N, M, C) curves."""
    data = curves - np.mean(curves, axis=1, keepdims=True) if remove_offset else curves
    n_curves, n_points, _ = data.shape
    if n_curves < 2:
        return np.full(data.shape[2], np.nan, dtype=float)

    mean_wave = np.mean(data, axis=0, keepdims=True)
    grand_mean = np.mean(data, axis=(0, 1), keepdims=True)
    num = np.sum((data - mean_wave) ** 2, axis=(0, 1)) / (n_points * (n_curves - 1))
    den = np.sum((data - grand_mean) ** 2, axis=(0, 1)) / (n_curves * n_points - 1)

    ratio = np.divide(num, np.maximum(den, EPS))
    # Per clinical convention, negative variance difference yields CMC = 0.0.
    return np.sqrt(np.clip(1.0 - ratio, 0.0, 1.0))


def compute_inter_protocol_cmc(
    curves_a: FloatArray,
    curves_b: FloatArray,
    remove_offset: bool = True,
) -> FloatArray:
    """Compute Ferrari et al. (2010) inter-protocol CMC between two retargeting methods of shape (N, M, C)."""
    pair = np.stack((curves_a, curves_b), axis=0)  # (2, N, M, C)
    if remove_offset:
        pair = pair - np.mean(pair, axis=2, keepdims=True)
    # Compute per-trial CMC across the 2 protocols, then average over trials.
    n_trials = curves_a.shape[0]
    cmcs = np.empty((n_trials, curves_a.shape[2]), dtype=float)
    for idx in range(n_trials):
        cmcs[idx] = compute_cmc(pair[:, idx, :, :], remove_offset=False)
    return np.mean(cmcs, axis=0)


def compute_crp_deviation_phase(cycles_hilbert_phase: FloatArray) -> dict[str, float]:
    """Compute Hilbert-based Continuous Relative Phase Deviation Phase (deg) for key joint pairs."""
    results: dict[str, float] = {}
    for pair_name, (l_a, l_b), (r_a, r_b) in CRP_JOINT_PAIRS:
        dps: list[float] = []
        for idx_a, idx_b in ((l_a, l_b), (r_a, r_b)):
            diff = cycles_hilbert_phase[:, :, idx_a] - cycles_hilbert_phase[:, :, idx_b]
            # Circular standard deviation across cycles at each phase point.
            r_bar = np.abs(np.mean(np.exp(1j * diff), axis=0))
            circ_sd = np.sqrt(np.maximum(-2.0 * np.log(np.clip(r_bar, EPS, 1.0)), 0.0))
            dps.append(float(np.degrees(np.mean(circ_sd))))
        results[pair_name] = float(np.mean(dps))
    return results


def compute_pca_vaf(curves: FloatArray) -> FloatArray:
    """Compute cumulative Variance Accounted For (VAF) via SVD on standardized (N, D) trajectory data."""
    x = curves.reshape(-1, curves.shape[-1])
    x = (x - np.mean(x, axis=0, keepdims=True)) / np.maximum(np.std(x, axis=0, keepdims=True), EPS)
    _, singular_values, _ = np.linalg.svd(x, full_matrices=False)
    eigvals = singular_values**2
    return np.cumsum(eigvals) / np.maximum(np.sum(eigvals), EPS)


def joint_display_names() -> list[str]:
    """Return short joint names without the '_joint' suffix."""
    return [name.removesuffix("_joint") for name in G1_LOWER_JOINTS]


def load_raw_hip_knee_cycle_mean(
    mat_path: str | Path,
    n_points: int = RESAMPLE_POINTS,
) -> FloatArray:
    """Return mean raw human left hip/knee sagittal cycle (n_points, 2) in deg with DC preserved.

    LHip pitch is negated to align sign convention with Unitree G1 (+Y axis: flexion negative).
    """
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
        cycles.append(_resample_cycle(t_seg, signals[start : end + 1], t_query))
    return np.mean(np.stack(cycles, axis=0), axis=0)


def compute_phase_space_embedding_health(
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    mean_dq_by_key: dict[tuple[str, int, int], FloatArray],
    indices: tuple[int, ...] = D_PER_INDICES,
    min_phase_sep: float = 0.15,
) -> list[dict[str, Any]]:
    """Measures mean orbit separation and subject spread by speed and grade."""
    groups = defaultdict(list)
    for key in sorted(mean_q_by_key):
        groups[key[1:]].append(key)

    rows = []
    width = len(indices)
    channels = indices if 4 in indices else (*indices, 4)
    ankle = channels.index(4)
    for (sp, gr), keys in sorted(groups.items()):
        if len(keys) < 2:
            continue

        q_all = np.stack([mean_q_by_key[k][:, channels] for k in keys])
        dq_all = np.stack([mean_dq_by_key[k][:, channels] for k in keys])
        axes = (0, 1)
        qn = (q_all - q_all.mean(axis=axes)) / np.maximum(q_all.std(axis=axes), EPS)
        dqn = (dq_all - dq_all.mean(axis=axes)) / np.maximum(
            dq_all.std(axis=axes), EPS
        )

        x_all = np.concatenate((qn[..., :width], dqn[..., :width]), axis=2)
        x_mean = x_all.mean(axis=0)
        ankle_mean = np.stack(
            (qn[..., ankle].mean(axis=0), dqn[..., ankle].mean(axis=0)), axis=1
        )
        m = len(x_mean)
        delta = np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
        mask = np.minimum(delta, m - delta) / m >= min_phase_sep
        distances = np.linalg.norm(x_mean[:, None] - x_mean[None], axis=2)
        ankle_distances = np.linalg.norm(
            ankle_mean[:, None] - ankle_mean[None], axis=2
        )
        separation = float(np.min(distances[mask]))
        # Project subject deviations onto the 15D normal space orthogonal to the mean orbit tangent.
        tangents = np.roll(x_mean, -1, axis=0) - np.roll(x_mean, 1, axis=0)
        tangents = tangents / np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), EPS)
        diff = x_all - x_mean[None]
        tangential = np.sum(diff * tangents[None], axis=2, keepdims=True) * tangents[None]
        normal_diff = diff - tangential
        radius = float(np.sqrt(np.mean(np.sum(normal_diff**2, axis=2))))
        rows.append({
            "speed_kph": sp,
            "grade": gr,
            "d_nonlocal_16d": separation,
            "r_transverse_16d": radius,
            "sep_ratio_16d": separation / max(radius, EPS),
            "orbit_diam_16d": float(np.max(distances)),
            "d_nonlocal_ankle2d": float(np.min(ankle_distances[mask])),
        })
    return rows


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
        cycles_q.append(_resample_cycle(t_cycle, signals[start : end + 1], t_query))
        cycles_phase.append(_resample_cycle(t_cycle, phase[start : end + 1], t_query))

    q = np.stack(cycles_q, axis=0)
    phi = np.stack(cycles_phase, axis=0)
    return q, (phi + np.pi) % (2.0 * np.pi) - np.pi
