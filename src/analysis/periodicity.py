"""Single-joint periodicity metrics (HER, K95, Orbital Coherence, and phase monotonicity)."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

from src.analysis.data import EPS
from src.config import G1_LOWER_JOINTS
from src.preprocess.loader import FloatArray

HER_BAND_RATIO = 0.10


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

    tube_width = np.mean(np.sqrt(np.mean(dist_sq, axis=0)), axis=0)
    oc = np.clip(1.0 - np.mean(dist_sq, axis=(0, 1)) / 2.0, 0.0, 1.0)

    monotonicity = np.empty(n_channels, dtype=float)
    for ch in range(n_channels):
        angles = np.arctan2(mean_dqn[0, :, ch], mean_qn[0, :, ch])
        dtheta = np.diff(np.unwrap(np.append(angles, angles[0])))
        dominant_sign = 1.0 if np.sum(dtheta) >= 0 else -1.0
        monotonicity[ch] = float(np.mean(dominant_sign * dtheta > 0.0))

    return tube_width, oc, monotonicity


def joint_display_names() -> list[str]:
    """Return short joint names without the '_joint' suffix."""
    return [name.removesuffix("_joint") for name in G1_LOWER_JOINTS]
