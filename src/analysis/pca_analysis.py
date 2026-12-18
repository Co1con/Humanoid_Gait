"""Standardized PCA and 2D Hip-Knee ellipse geometry diagnostics for Unitree G1 gait."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.analysis.data import EPS
from src.config import D_PER_INDICES, SAGITTAL_INDICES
from src.preprocess.loader import FloatArray

LEFT_HIP_PITCH_IDX = 0
LEFT_KNEE_IDX = 3

HIP_KNEE_SAG_INDICES = (0, 3, 6, 9)

JOINT_SUBSETS = {
    "Hip-Knee Sag 4-DoF": HIP_KNEE_SAG_INDICES,
    "All Sag 6-DoF": SAGITTAL_INDICES,
    "HipRoll + All Sag 8-DoF": D_PER_INDICES,
    "All Lower 12-DoF": tuple(range(12)),
}


@dataclass(frozen=True)
class EllipseFit:
    """2D covariance PCA ellipse fit in (left_hip_pitch, left_knee) degree coordinates."""

    mean_hip_deg: float
    mean_knee_deg: float
    semi_major_a_deg: float
    semi_minor_b_deg: float
    aspect_ratio_ab: float
    theta_deg: float
    v1: FloatArray
    v2: FloatArray


def compute_pca_vaf(curves: FloatArray) -> FloatArray:
    """Returns cumulative standardized VAF, flattening all observation axes."""
    return fit_standardized_pca(curves.reshape(-1, curves.shape[-1]))[3]


def fit_standardized_pca(
    x_2d: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Returns column means, safe scales, full row PCs and cumulative VAF.

    For an (N, D) input, the basis is (D, D) even if N < D. Constant
    columns use unit scale. An entirely constant input has zero VAF.
    """
    n, d = x_2d.shape
    if not n or not d:
        raise ValueError("PCA requires at least one observation and one feature.")
    mean = x_2d.mean(axis=0)
    std = x_2d.std(axis=0)
    std = np.where(std > EPS, std, 1.0)
    z = (x_2d - mean) / std
    _, singular, vt = np.linalg.svd(z, full_matrices=n < d)
    energy = np.cumsum(singular**2)
    vaf = np.pad(energy, (0, d - energy.size), mode="edge")
    return mean, std, vt, vaf / max(energy[-1], EPS)


def compute_subspace_alignment(u_a: FloatArray, u_b: FloatArray, k: int = 2) -> tuple[float, float]:
    """Returns mean squared cosine and largest principal angle in degrees."""
    if not 1 <= k <= min(len(u_a), len(u_b)):
        raise ValueError("Both bases must contain at least k rows and k must be positive.")
    s = np.linalg.svd(u_a[:k] @ u_b[:k].T, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return float(np.mean(s**2)), float(np.degrees(np.arccos(np.min(s))))


def _pool(curves: list[FloatArray]) -> FloatArray:
    """Stacks centered curves with equal subject weight in the covariance."""
    # Scaling by inverse sqrt(length) cancels differences in sample count.
    length = np.mean([len(q) for q in curves])
    return np.concatenate([q * np.sqrt(length / len(q)) for q in curves])


def _transfer(z: FloatArray, basis: FloatArray) -> tuple[float, float]:
    """Returns rank-2 and rank-3 VAF in the target's standardized coordinates."""
    energy = np.sum((z @ basis[:3].T) ** 2, axis=0)
    vaf = np.cumsum(energy) / max(np.sum(z**2), EPS)
    return float(vaf[1]), float(vaf[2])


def _subject_row(
    name: str, subject: str, speed: int, curves: dict[str, FloatArray]
) -> dict[str, Any]:
    """Fits one subject and compares against the remaining subjects."""
    q = curves[subject]
    mean, std, basis, vaf = fit_standardized_pca(q)
    others = [x for key, x in curves.items() if key != subject]
    cos2 = angle = shared2 = shared3 = np.nan
    if others:
        shared = fit_standardized_pca(_pool(others))[2]
        cos2, angle = compute_subspace_alignment(basis, shared)
        shared2, shared3 = _transfer((q - mean) / std, shared)

    return {
        "subset_name": name,
        "subject": subject,
        "speed_kph": speed,
        **{f"vaf_r{i + 1}": float(value) for i, value in enumerate(vaf[:4])},
        "r90": int(np.searchsorted(vaf, 0.90)) + 1 if vaf[-1] >= 0.90 else None,
        "r95": int(np.searchsorted(vaf, 0.95)) + 1 if vaf[-1] >= 0.95 else None,
        "loo_subspace_cos2": cos2,
        "loo_max_angle_deg": angle,
        "personal_vaf_r2": float(vaf[1]),
        "shared_loo_vaf_r2": shared2,
        "shared_loo_vaf_r3": shared3,
    }


def evaluate_pca_flat_6speed(
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    speeds: tuple[int, ...] = (3, 4, 5, 6, 7, 8),
) -> dict[str, Any]:
    """Evaluates personal, leave-one-out and cross-speed PCA on level ground.

    Args:
        mean_q_by_key: (M, 12) radian curves keyed by subject, speed and grade.
        speeds: Speeds in km/h in the desired matrix order.

    Returns:
        Subject rows, pooled VAF by speed, rank-2 and rank-3 transfer matrices
        and speed order. Rows train and columns test. Missing speeds and
        unavailable leave-one-out comparisons use NaN.
    """
    centered: dict[int, dict[str, FloatArray]] = {sp: {} for sp in speeds}
    for (subject, sp, grade), q in mean_q_by_key.items():
        if grade == 0 and sp in centered:
            centered[sp][subject] = q - q.mean(axis=0, keepdims=True)

    rows = []
    pooled = {}
    transfer2 = {}
    transfer3 = {}
    shape = (len(speeds), len(speeds))
    for name, indices in JOINT_SUBSETS.items():
        pooled[name] = {}
        transfer2[name] = np.full(shape, np.nan)
        transfer3[name] = np.full(shape, np.nan)
        bases = {}
        targets = {}
        for i, sp in enumerate(speeds):
            curves = {s: q[:, indices] for s, q in centered[sp].items()}
            if not curves:
                pooled[name][sp] = np.full(len(indices), np.nan)
                continue
            x = _pool(list(curves.values()))
            mean, std, bases[i], pooled[name][sp] = fit_standardized_pca(x)
            targets[i] = (x - mean) / std
            rows.extend(_subject_row(name, s, sp, curves) for s in sorted(curves))

        for i, basis in bases.items():
            for j, z in targets.items():
                transfer2[name][i, j], transfer3[name][i, j] = _transfer(z, basis)

    return {
        "per_subject_rows": rows,
        "pooled_vaf_by_speed": pooled,
        "cross_speed_transfer_r2": transfer2,
        "cross_speed_transfer_r3": transfer3,
        "speeds": speeds,
    }


def fit_2d_pca_ellipse(xy_deg: FloatArray) -> EllipseFit:
    """Fit a 2D covariance PCA ellipse with deterministic principal-axis sign (v1_knee >= 0)."""
    mean = np.mean(xy_deg, axis=0)
    centered = xy_deg - mean[None, :]
    cov = np.cov(centered.T, ddof=0)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    lam1, lam2 = float(max(eigvals[order[0]], 0.0)), float(max(eigvals[order[1]], 0.0))
    v1 = eigvecs[:, order[0]].astype(float)
    v2 = eigvecs[:, order[1]].astype(float)

    if v1[1] < 0.0 or (abs(v1[1]) <= EPS and v1[0] < 0.0):
        v1 = -v1
    if v1[0] * v2[1] - v1[1] * v2[0] < 0.0:
        v2 = -v2

    semi_a = float(np.sqrt(2.0 * lam1))
    semi_b = float(np.sqrt(2.0 * lam2))
    theta_deg = float(np.degrees(np.arctan2(v1[1], v1[0])))
    return EllipseFit(
        mean_hip_deg=float(mean[0]),
        mean_knee_deg=float(mean[1]),
        semi_major_a_deg=semi_a,
        semi_minor_b_deg=semi_b,
        aspect_ratio_ab=semi_a / max(semi_b, EPS),
        theta_deg=theta_deg,
        v1=v1,
        v2=v2,
    )


def sample_ellipse_curve(
    fit: EllipseFit,
    n_points: int = 240,
    *,
    centered: bool = False,
) -> FloatArray:
    """Sample closed parametric 2D ellipse coordinates of shape (n_points, 2) in degrees."""
    phi = np.linspace(0.0, 2.0 * np.pi, n_points)
    pts = (
        fit.semi_major_a_deg * np.cos(phi)[:, None] * fit.v1[None, :]
        + fit.semi_minor_b_deg * np.sin(phi)[:, None] * fit.v2[None, :]
    )
    if not centered:
        pts = pts + np.array([[fit.mean_hip_deg, fit.mean_knee_deg]])
    return pts


def _linear_fit(x: FloatArray, y: FloatArray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(slope), float(intercept), float(1.0 - ss_res / max(ss_tot, EPS))


def _cv_pct(values: FloatArray) -> float:
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return 100.0 * sd / max(abs(mean), EPS)


def evaluate_hip_knee_geometry_flat_6speed(
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    freq_by_key: dict[tuple[str, int, int], float],
    speeds: tuple[int, ...] = (3, 4, 5, 6, 7, 8),
) -> dict[str, Any]:
    """Compute per-subject and pooled 2D Hip-Knee PCA ellipse geometry across flat 6 speeds."""
    per_subject_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    mean_loops_by_speed: dict[int, FloatArray] = {}
    centered_loops_by_speed: dict[int, FloatArray] = {}
    pooled_fits_by_speed: dict[int, EllipseFit] = {}
    all_centered_curves: list[FloatArray] = []

    subjects = sorted({s for (s, sp, gr) in mean_q_by_key if gr == 0 and sp in speeds})
    for sp in speeds:
        sp_subjs = [s for s in subjects if (s, sp, 0) in mean_q_by_key]
        if not sp_subjs:
            continue

        loops_raw: list[FloatArray] = []
        loops_cent: list[FloatArray] = []
        sp_rows: list[dict[str, Any]] = []
        for subj in sp_subjs:
            xy_deg = np.rad2deg(
                mean_q_by_key[(subj, sp, 0)][:, [LEFT_HIP_PITCH_IDX, LEFT_KNEE_IDX]]
            )
            fit = fit_2d_pca_ellipse(xy_deg)
            freq = float(freq_by_key[(subj, sp, 0)])

            loops_raw.append(xy_deg)
            xy_c = xy_deg - np.array([[fit.mean_hip_deg, fit.mean_knee_deg]])
            loops_cent.append(xy_c)
            all_centered_curves.append(xy_c)

            row = {
                "subject": subj,
                "speed_kph": sp,
                "gait": "Walk" if sp <= 5 else "Run",
                "mean_hip_deg": fit.mean_hip_deg,
                "mean_knee_deg": fit.mean_knee_deg,
                "semi_major_a_deg": fit.semi_major_a_deg,
                "semi_minor_b_deg": fit.semi_minor_b_deg,
                "aspect_ratio_ab": fit.aspect_ratio_ab,
                "theta_deg": fit.theta_deg,
                "stride_freq_hz": freq,
            }
            per_subject_rows.append(row)
            sp_rows.append(row)

        stacked_raw = np.stack(loops_raw, axis=0)
        mean_loops_by_speed[sp] = np.mean(stacked_raw, axis=0)
        centered_loops_by_speed[sp] = np.mean(np.stack(loops_cent, axis=0), axis=0)
        pooled_fit = fit_2d_pca_ellipse(stacked_raw.reshape(-1, 2))
        pooled_fits_by_speed[sp] = pooled_fit

        def _stats(col: str, rows_sp: list[dict[str, Any]] = sp_rows) -> tuple[float, float, float]:
            arr = np.array([r[col] for r in rows_sp], dtype=float)
            return (
                float(np.mean(arr)),
                float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                _cv_pct(arr),
            )

        mh_m, mh_s, mh_cv = _stats("mean_hip_deg")
        mk_m, mk_s, mk_cv = _stats("mean_knee_deg")
        a_m, a_s, a_cv = _stats("semi_major_a_deg")
        b_m, b_s, b_cv = _stats("semi_minor_b_deg")
        ab_m, ab_s, ab_cv = _stats("aspect_ratio_ab")
        th_m, th_s, th_cv = _stats("theta_deg")
        fr_m, fr_s, fr_cv = _stats("stride_freq_hz")

        summary_rows.append(
            {
                "speed_kph": sp,
                "gait": "Walk" if sp <= 5 else "Run",
                "n_subjects": len(sp_subjs),
                "mean_hip_mean": mh_m,
                "mean_hip_sd": mh_s,
                "mean_hip_cv_pct": mh_cv,
                "mean_knee_mean": mk_m,
                "mean_knee_sd": mk_s,
                "mean_knee_cv_pct": mk_cv,
                "a_mean": a_m,
                "a_sd": a_s,
                "a_cv_pct": a_cv,
                "b_mean": b_m,
                "b_sd": b_s,
                "b_cv_pct": b_cv,
                "ab_mean": ab_m,
                "ab_sd": ab_s,
                "ab_cv_pct": ab_cv,
                "theta_mean": th_m,
                "theta_sd": th_s,
                "theta_cv_pct": th_cv,
                "freq_mean": fr_m,
                "freq_sd": fr_s,
                "freq_cv_pct": fr_cv,
                "pooled_mean_hip_deg": pooled_fit.mean_hip_deg,
                "pooled_mean_knee_deg": pooled_fit.mean_knee_deg,
                "pooled_a_deg": pooled_fit.semi_major_a_deg,
                "pooled_b_deg": pooled_fit.semi_minor_b_deg,
                "pooled_ab": pooled_fit.aspect_ratio_ab,
                "pooled_theta_deg": pooled_fit.theta_deg,
                "pooled_a_inflation_pct": 100.0
                * (pooled_fit.semi_major_a_deg - a_m)
                / max(a_m, EPS),
                "pooled_b_inflation_pct": 100.0
                * (pooled_fit.semi_minor_b_deg - b_m)
                / max(b_m, EPS),
            }
        )

    global_centered_fit = fit_2d_pca_ellipse(np.concatenate(all_centered_curves, axis=0))
    walk_rows = [r for r in summary_rows if r["speed_kph"] in (3, 4, 5)]
    walk_x = np.array([r["speed_kph"] for r in walk_rows], dtype=float)
    walk_trends = {
        "mean_hip": _linear_fit(
            walk_x, np.array([r["mean_hip_mean"] for r in walk_rows], dtype=float)
        ),
        "mean_knee": _linear_fit(
            walk_x, np.array([r["mean_knee_mean"] for r in walk_rows], dtype=float)
        ),
        "freq": _linear_fit(walk_x, np.array([r["freq_mean"] for r in walk_rows], dtype=float)),
    }

    return {
        "subjects": subjects,
        "speeds": speeds,
        "per_subject_rows": per_subject_rows,
        "summary_rows": summary_rows,
        "mean_loops_by_speed": mean_loops_by_speed,
        "centered_loops_by_speed": centered_loops_by_speed,
        "pooled_fits_by_speed": pooled_fits_by_speed,
        "global_centered_fit": global_centered_fit,
        "walk_trends": walk_trends,
    }
