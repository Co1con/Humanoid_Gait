"""Bilateral symmetry (BAS), waveform consistency (CMC), and phase-locking (DP) metrics."""

import numpy as np

from src.analysis.data import EPS
from src.config import LEG_JOINTS
from src.preprocess.loader import FloatArray

# Mirror sign convention verified from Unitree G1 g1.xml joint axes:
# pitch/knee share +Y axis (+1); hip_roll/ankle_roll (+X) and hip_yaw (+Z) invert between left/right (-1).
MIRROR_SIGNS = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=float)
CRP_JOINT_PAIRS = (
    ("hip_pitch-knee", (0, 3), (6, 9)),
    ("knee-ankle_pitch", (3, 4), (9, 10)),
    ("hip_pitch-ankle_pitch", (0, 4), (6, 10)),
    ("hip_pitch-hip_roll", (0, 1), (6, 7)),
    ("knee-hip_roll", (3, 1), (9, 7)),
    ("ankle_pitch-hip_roll", (4, 1), (10, 7)),
    ("hip_pitch-hip_yaw", (0, 2), (6, 8)),
)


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
    return np.sqrt(np.clip(1.0 - ratio, 0.0, 1.0))


def compute_leave_one_out_cmc(
    curves: FloatArray,
    remove_offset: bool = True,
) -> FloatArray:
    """Compute each subject's CMC against the mean template of the other S-1 subjects; shape (S, C)."""
    n_subj, _, n_ch = curves.shape
    out = np.full((n_subj, n_ch), np.nan, dtype=float)
    if n_subj < 2:
        return out
    for s in range(n_subj):
        others_mean = np.mean(np.delete(curves, s, axis=0), axis=0)
        pair = np.stack((curves[s], others_mean), axis=0)
        out[s] = compute_cmc(pair, remove_offset=remove_offset)
    return out


def compute_inter_protocol_cmc(
    curves_a: FloatArray,
    curves_b: FloatArray,
    remove_offset: bool = True,
) -> FloatArray:
    """Compute Ferrari et al. (2010) inter-protocol CMC between two retargeting methods of shape (N, M, C)."""
    pair = np.stack((curves_a, curves_b), axis=0)
    if remove_offset:
        pair = pair - np.mean(pair, axis=2, keepdims=True)
    n_trials = curves_a.shape[0]
    cmcs = np.empty((n_trials, curves_a.shape[2]), dtype=float)
    for idx in range(n_trials):
        cmcs[idx] = compute_cmc(pair[:, idx, :, :], remove_offset=False)
    return np.mean(cmcs, axis=0)


def compute_crp_deviation_phase(cycles_hilbert_phase: FloatArray) -> dict[str, float]:
    """Compute within-trial Hilbert CRP Deviation Phase (deg) for all configured joint pairs."""
    results: dict[str, float] = {}
    for pair_name, (l_a, l_b), (r_a, r_b) in CRP_JOINT_PAIRS:
        dps: list[float] = []
        for idx_a, idx_b in ((l_a, l_b), (r_a, r_b)):
            diff = cycles_hilbert_phase[:, :, idx_a] - cycles_hilbert_phase[:, :, idx_b]
            r_bar = np.abs(np.mean(np.exp(1j * diff), axis=0))
            circ_sd = np.sqrt(np.maximum(-2.0 * np.log(np.clip(r_bar, EPS, 1.0)), 0.0))
            dps.append(float(np.degrees(np.mean(circ_sd))))
        results[pair_name] = float(np.mean(dps))
    return results


def compute_mean_crp_curve(cycles_hilbert_phase: FloatArray) -> dict[str, FloatArray]:
    """Compute per-trial circular-mean CRP curve (M,) for each pair (left leg) for between-subject DP."""
    curves: dict[str, FloatArray] = {}
    for pair_name, (l_a, l_b), _ in CRP_JOINT_PAIRS:
        diff = cycles_hilbert_phase[:, :, l_a] - cycles_hilbert_phase[:, :, l_b]
        curves[pair_name] = np.angle(np.mean(np.exp(1j * diff), axis=0))
    return curves


def compute_between_subject_dp(mean_crp_curves: list[dict[str, FloatArray]]) -> dict[str, float]:
    """Compute between-subject circular SD (DP in deg) across a list of subjects' mean CRP curves."""
    return {k: v[0] for k, v in compute_between_subject_dp_stats(mean_crp_curves).items()}


def compute_between_subject_dp_stats(
    mean_crp_curves: list[dict[str, FloatArray]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Compute between-subject DP (mean, bootstrap CI low, CI high in deg) across subjects."""
    rng = np.random.default_rng(seed)
    results: dict[str, tuple[float, float, float]] = {}

    def _dp_deg(phase_stack: FloatArray) -> float:
        r_bar = np.abs(np.mean(np.exp(1j * phase_stack), axis=0))
        circ_sd = np.sqrt(np.maximum(-2.0 * np.log(np.clip(r_bar, EPS, 1.0)), 0.0))
        return float(np.degrees(np.mean(circ_sd)))

    for pair_name, _, _ in CRP_JOINT_PAIRS:
        stacked = np.stack([c[pair_name] for c in mean_crp_curves if pair_name in c], axis=0)
        n_subj = len(stacked)
        if n_subj < 2:
            results[pair_name] = (float("nan"), float("nan"), float("nan"))
            continue
        point = _dp_deg(stacked)
        idx = rng.integers(0, n_subj, size=(n_bootstrap, n_subj))
        boot_vals = np.array([_dp_deg(stacked[sample]) for sample in idx], dtype=float)
        ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])
        results[pair_name] = (point, float(ci_lo), float(ci_hi))
    return results
