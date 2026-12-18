"""Diagnostic analysis & visualization of fixed PHS elliptical skeleton residuals
across 12 subjects and 6 flat speeds (Walk 3-5 km/h, Run 6-8 km/h).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
from scipy.signal import savgol_filter

mpl.use("Agg")
import matplotlib.pyplot as plt

from src.config import FLAT_SPEEDS, PROCESSED_DATA_DIR, ensure_dir
from src.plotting import PUB_STYLE, SPEED_COLORS, save_figure


@dataclass(frozen=True)
class FixedSkeleton:
    """Global shared centered PCA elliptical skeleton in physical degrees."""

    A_deg: float
    B_deg: float
    theta_rad: float
    rotation_sign: float
    gamma: float = 0.35

    @property
    def R(self) -> np.ndarray:
        c, s = math.cos(self.theta_rad), math.sin(self.theta_rad)
        return np.array([[c, s], [-s, c]], dtype=np.float64)

    @property
    def J_signed(self) -> np.ndarray:
        return np.array([[0.0, -self.rotation_sign], [self.rotation_sign, 0.0]], dtype=np.float64)

    def ellipse_curve(self, n_pts: int = 360) -> np.ndarray:
        phi = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=True)
        hat_q = np.column_stack([self.A_deg * np.cos(phi), self.B_deg * np.sin(phi)])
        return hat_q @ self.R  # R^T @ hat_q^T -> hat_q @ R

    def phase_and_radius(self, q_centered_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ellipse phase phi in [0, 2*pi) and normalized radius r = sqrt(e_f^2)."""
        hat_q = q_centered_deg @ self.R.T
        u = hat_q[:, 0] / self.A_deg
        v = hat_q[:, 1] / self.B_deg
        r = np.sqrt(u**2 + v**2)
        phi = np.mod(np.arctan2(v, u), 2.0 * np.pi)
        return phi, r

    def velocity_deg_s(
        self, q_centered_deg: np.ndarray, freq_hz: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate fixed PHS skeleton velocity (tangent, radial) in deg/s."""
        hat_q = q_centered_deg @ self.R.T
        e_f_sq = (hat_q[:, 0] / self.A_deg) ** 2 + (hat_q[:, 1] / self.B_deg) ** 2
        grad_hat = np.column_stack([hat_q[:, 0] / (self.A_deg**2), hat_q[:, 1] / (self.B_deg**2)])
        grad_H = grad_hat @ self.R
        omega_tan = (
            2.0 * np.pi * self.A_deg * self.B_deg * freq_hz
        )  # deg^2 / s -> * grad_H (1/deg) = deg/s
        omega_rad = 2.0 * np.pi * freq_hz  # rad / s -> * q_centered_deg (deg) = deg/s
        v_tan = omega_tan * (grad_H @ self.J_signed.T)
        # Standard Hopf radial damping: gamma * (1 - e_f^2) * q_centered
        coeff = np.clip(self.gamma * (e_f_sq - 1.0), -10.0, 10.0)[:, None]
        v_rad = -omega_rad * coeff * q_centered_deg
        return v_tan, v_rad


@dataclass
class SubjectSpeedTrial:
    subject: str
    speed_kph: int
    gait: str
    dt: float
    freq_hz: float
    center_deg: np.ndarray
    q_centered_deg: np.ndarray
    dq_deg_s: np.ndarray


def _estimate_freq(time_s: np.ndarray, sig: np.ndarray) -> float:
    dt = float(np.median(np.diff(time_s)))
    s = sig - float(np.mean(sig))
    freqs = np.fft.rfftfreq(len(s), d=dt)
    power = np.abs(np.fft.rfft(s))
    return float(freqs[int(np.argmax(power[1:])) + 1]) if len(power) > 1 else 1.0


def _smooth_vel(q_deg: np.ndarray, dt: float) -> np.ndarray:
    win = max(7, round(0.08 / dt))
    if win % 2 == 0:
        win += 1
    win = min(win, len(q_deg) - 1 if len(q_deg) % 2 == 0 else len(q_deg))
    if win < 5:
        return np.gradient(q_deg, dt, axis=0)
    return savgol_filter(q_deg, window_length=win, polyorder=3, deriv=1, delta=dt, axis=0)


def load_trials_and_fixed_skeleton(
    processed_root: Path = PROCESSED_DATA_DIR,
    speeds: tuple[int, ...] = FLAT_SPEEDS,
    trim_edge: int = 10,
) -> tuple[list[SubjectSpeedTrial], FixedSkeleton, dict[int, np.ndarray], dict[int, float]]:
    """Load 12 subjects x 6 flat speeds and fit a single global shared centered PCA ellipse."""
    raw = []
    for sdir in sorted(processed_root.glob("S*")):
        if not sdir.is_dir():
            continue
        for v in speeds:
            csv_path = sdir / f"{sdir.name}_V{v:02d}_D00.csv"
            if not csv_path.exists():
                continue
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                t_l, h_l, k_l = [], [], []
                for row in reader:
                    t_l.append(float(row["time"]))
                    h_l.append(float(row["joint_angle_left_hip_pitch"]))
                    k_l.append(float(row["joint_angle_left_knee"]))
            t = np.asarray(t_l, dtype=np.float64)
            dt = float(np.median(np.diff(t)))
            q = np.column_stack([np.rad2deg(h_l), np.rad2deg(k_l)])
            dq = _smooth_vel(q, dt)
            if len(q) > 2 * trim_edge + 20:
                t, q, dq = (
                    t[trim_edge:-trim_edge],
                    q[trim_edge:-trim_edge],
                    dq[trim_edge:-trim_edge],
                )
            raw.append(
                {
                    "subject": sdir.name,
                    "speed_kph": v,
                    "gait": "Walk" if v <= 5 else "Run",
                    "dt": dt,
                    "freq_hz": _estimate_freq(t, q[:, 0]),
                    "q": q,
                    "dq": dq,
                }
            )

    # Speed-level population center & frequency
    speed_centers: dict[int, np.ndarray] = {}
    speed_freqs: dict[int, float] = {}
    for v in speeds:
        entries_v = [r for r in raw if r["speed_kph"] == v]
        speed_centers[v] = np.vstack([r["q"] for r in entries_v]).mean(axis=0)
        speed_freqs[v] = float(np.mean([r["freq_hz"] for r in entries_v]))

    trials: list[SubjectSpeedTrial] = []
    q_c_all, dq_all = [], []
    for r in raw:
        qc = speed_centers[r["speed_kph"]]
        q_c = r["q"] - qc[None, :]
        trials.append(
            SubjectSpeedTrial(
                subject=r["subject"],
                speed_kph=r["speed_kph"],
                gait=r["gait"],
                dt=r["dt"],
                freq_hz=r["freq_hz"],
                center_deg=qc,
                q_centered_deg=q_c,
                dq_deg_s=r["dq"],
            )
        )
        q_c_all.append(q_c)
        dq_all.append(r["dq"])

    Q = np.vstack(q_c_all)
    DQ = np.vstack(dq_all)
    cov = np.cov(Q.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    v1 = eigvecs[:, 0]
    if v1[1] < 0.0:
        v1 = -v1
    theta_rad = float(np.arctan2(v1[1], v1[0]))
    A_deg = float(np.sqrt(2.0 * eigvals[0]))
    B_deg = float(np.sqrt(2.0 * eigvals[1]))
    cross_z = Q[:, 0] * DQ[:, 1] - Q[:, 1] * DQ[:, 0]
    rot_sign = 1.0 if float(np.mean(cross_z)) >= 0.0 else -1.0

    skeleton = FixedSkeleton(A_deg=A_deg, B_deg=B_deg, theta_rad=theta_rad, rotation_sign=rot_sign)
    return trials, skeleton, speed_centers, speed_freqs


def _bin_by_phase(
    phi: np.ndarray,
    values: np.ndarray,
    n_bins: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin arbitrary (N, ...) signal by ellipse phase phi in [0, 2*pi)."""
    edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    shape = (n_bins,) + values.shape[1:]
    out = np.full(shape, np.nan, dtype=np.float64)
    for i in range(n_bins):
        mask = (phi >= edges[i]) & (phi < edges[i + 1])
        if np.any(mask):
            out[i] = values[mask].mean(axis=0)
    # Fill any rare empty bin via circular linear interpolation
    valid = ~np.isnan(out).any(axis=tuple(range(1, out.ndim))) if out.ndim > 1 else ~np.isnan(out)
    if not np.all(valid) and np.any(valid):
        idx_valid = np.where(valid)[0]
        xp = np.concatenate([idx_valid - n_bins, idx_valid, idx_valid + n_bins])
        if out.ndim == 1:
            fp = np.concatenate([out[idx_valid], out[idx_valid], out[idx_valid]])
            out = np.interp(np.arange(n_bins), xp, fp)
        else:
            for col in range(out.shape[1]):
                fp = np.concatenate([out[idx_valid, col], out[idx_valid, col], out[idx_valid, col]])
                out[:, col] = np.interp(np.arange(n_bins), xp, fp)
    return centers, out


def plot_skeleton_residuals(
    trials: list[SubjectSpeedTrial],
    skeleton: FixedSkeleton,
    speed_freqs: dict[int, float],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Generate two diagnostic figures:
    1. 2x3 phase-space overlay of fixed ellipse skeleton, 12 subject orbits, population mean,
       and geometric + velocity residual vectors at each speed.
    2. 1x3 phase-unwrapped residual curves (geometric radial, tangential velocity, normal velocity)
       with 12-subject Mean +/- SD bands across all 6 speeds.
    """
    ensure_dir(output_dir)
    ellipse_xy = skeleton.ellipse_curve(360)

    n_bins = 120
    # Store per-speed phase-binned statistics for Fig 2
    geom_rad_stats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    vel_tan_stats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    vel_rad_stats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    phi_deg_grid: np.ndarray | None = None

    with mpl.rc_context(PUB_STYLE):
        # ------------------------------------------------------------------
        # Figure 1: 2x3 Hip-Knee Phase-Space Fixed Skeleton vs Subject Orbits & Residuals
        # ------------------------------------------------------------------
        fig1, axes1 = plt.subplots(
            2, 3, figsize=(15.0, 9.4), sharex=True, sharey=True, constrained_layout=True
        )

        print(
            f"\nFixed Shared PCA Skeleton: A={skeleton.A_deg:.2f} deg, B={skeleton.B_deg:.2f} deg, "
            f"theta={np.rad2deg(skeleton.theta_rad):.2f} "
            f"deg, rot_sign={skeleton.rotation_sign:+.0f}"
        )
        print(
            f"{'Speed':>5} | {'Geom RMS(deg)':>13} | {'Vel Res RMS(deg/s)':>18} "
            f"| {'Rel Vel Res(%)':>14} | {'Subj SD(deg)':>12}"
        )
        print("-" * 74)

        for idx, v in enumerate(FLAT_SPEEDS):
            ax = axes1[idx // 3, idx % 3]
            trs = [tr for tr in trials if tr.speed_kph == v]
            f_v = speed_freqs[v]
            col_v = SPEED_COLORS[v]

            subj_curves = []
            subj_geom_err = []
            subj_vtan_res = []
            subj_vrad_res = []
            subj_v_res_xy = []

            for tr in trs:
                phi, _r = skeleton.phase_and_radius(tr.q_centered_deg)
                # Closest radial point on ellipse at same ellipse phase
                hat_ell = np.column_stack(
                    [skeleton.A_deg * np.cos(phi), skeleton.B_deg * np.sin(phi)]
                )
                q_ell = hat_ell @ skeleton.R
                geom_diff = tr.q_centered_deg - q_ell
                # Signed radial geometric error (deg): positive = outside ellipse, negative = inside
                radial_dir = q_ell / np.linalg.norm(q_ell, axis=1, keepdims=True).clip(min=1e-6)
                signed_geom_deg = np.sum(geom_diff * radial_dir, axis=1)

                # Velocity residual against fixed PHS skeleton (deg/s)
                v_phs_tan, v_phs_rad = skeleton.velocity_deg_s(tr.q_centered_deg, f_v)
                v_res = tr.dq_deg_s - (v_phs_tan + v_phs_rad)

                # Project velocity residual onto local ellipse tangent & outward radial unit vectors
                t_hat = v_phs_tan / np.linalg.norm(v_phs_tan, axis=1, keepdims=True).clip(min=1e-6)
                n_hat = radial_dir
                v_res_tan_norm = np.sum(v_res * t_hat, axis=1) / f_v
                v_res_rad_norm = np.sum(v_res * n_hat, axis=1) / f_v

                phi_c, q_bin = _bin_by_phase(phi, tr.q_centered_deg, n_bins=n_bins)
                _, g_bin = _bin_by_phase(phi, signed_geom_deg, n_bins=n_bins)
                _, vt_bin = _bin_by_phase(phi, v_res_tan_norm, n_bins=n_bins)
                _, vr_bin = _bin_by_phase(phi, v_res_rad_norm, n_bins=n_bins)
                _, vxy_bin = _bin_by_phase(phi, v_res, n_bins=n_bins)

                if phi_deg_grid is None:
                    phi_deg_grid = np.rad2deg(phi_c)

                subj_curves.append(q_bin)
                subj_geom_err.append(g_bin)
                subj_vtan_res.append(vt_bin)
                subj_vrad_res.append(vr_bin)
                subj_v_res_xy.append(vxy_bin)

                # Plot individual subject closed orbit (thin light line)
                q_closed = np.vstack([q_bin, q_bin[0]])
                ax.plot(q_closed[:, 0], q_closed[:, 1], color=col_v, lw=0.85, alpha=0.32)

            subj_curves_arr = np.stack(subj_curves, axis=0)  # (12, n_bins, 2)
            mean_curve = subj_curves_arr.mean(axis=0)
            mean_closed = np.vstack([mean_curve, mean_curve[0]])
            mean_v_res_xy = np.stack(subj_v_res_xy, axis=0).mean(axis=0)

            geom_arr = np.stack(subj_geom_err, axis=0)
            vtan_arr = np.stack(subj_vtan_res, axis=0)
            vrad_arr = np.stack(subj_vrad_res, axis=0)
            geom_rad_stats[v] = (geom_arr.mean(axis=0), geom_arr.std(axis=0))
            vel_tan_stats[v] = (vtan_arr.mean(axis=0), vtan_arr.std(axis=0))
            vel_rad_stats[v] = (vrad_arr.mean(axis=0), vrad_arr.std(axis=0))

            # Quantitative summary metrics
            geom_rms = float(np.sqrt(np.mean(geom_arr**2)))
            subj_sd = float(np.mean(np.sqrt(np.sum(subj_curves_arr.var(axis=0), axis=-1))))
            all_q = np.vstack([tr.q_centered_deg for tr in trs])
            all_dq = np.vstack([tr.dq_deg_s for tr in trs])
            v_p_t, v_p_r = skeleton.velocity_deg_s(all_q, f_v)
            vel_res_rms = float(np.sqrt(np.mean(np.sum((all_dq - (v_p_t + v_p_r)) ** 2, axis=1))))
            vel_data_rms = float(np.sqrt(np.mean(np.sum(all_dq**2, axis=1))))
            rel_vel_pct = 100.0 * vel_res_rms / max(vel_data_rms, 1e-6)
            print(
                f"{v:2d}kph | {geom_rms:13.2f} | {vel_res_rms:18.1f} "
                f"| {rel_vel_pct:13.1f}% | {subj_sd:12.2f}"
            )

            # Plot fixed skeleton ellipse & population mean orbit
            ax.plot(
                ellipse_xy[:, 0],
                ellipse_xy[:, 1],
                color="#111111",
                lw=1.9,
                linestyle="--",
                label="Fixed PCA ellipse",
                zorder=4,
            )
            ax.plot(
                mean_closed[:, 0],
                mean_closed[:, 1],
                color=col_v,
                lw=2.4,
                label="Mean orbit (12 subj)",
                zorder=5,
            )

            # Show displacement from ellipse to mean orbit every five bins.
            step = 5
            phi_sub = np.deg2rad(phi_deg_grid[::step])
            ell_sub = (
                np.column_stack(
                    [skeleton.A_deg * np.cos(phi_sub), skeleton.B_deg * np.sin(phi_sub)]
                )
                @ skeleton.R
            )
            diff_sub = mean_curve[::step] - ell_sub
            ax.quiver(
                ell_sub[:, 0],
                ell_sub[:, 1],
                diff_sub[:, 0],
                diff_sub[:, 1],
                angles="xy",
                scale_units="xy",
                scale=1.0,
                color="#D62728",
                alpha=0.82,
                width=0.0042,
                headwidth=3.6,
                zorder=6,
                label="Geom residual (ellipse→data)" if idx == 0 else None,
            )

            # Plot velocity residual arrows along the mean orbit (normalized scale for readability)
            v_scale = 0.045 / max(f_v, 0.5)
            ax.quiver(
                mean_curve[::step, 0],
                mean_curve[::step, 1],
                mean_v_res_xy[::step, 0] * v_scale,
                mean_v_res_xy[::step, 1] * v_scale,
                angles="xy",
                scale_units="xy",
                scale=1.0,
                color="#6A3D9A",
                alpha=0.68,
                width=0.0036,
                headwidth=3.2,
                zorder=6,
                label="Vel residual (data−PHS)" if idx == 0 else None,
            )

            gait_tag = "Walk" if v <= 5 else "Run"
            ax.set_title(f"{gait_tag} {v} km/h (f = {f_v:.2f} Hz)")
            ax.text(
                0.03,
                0.96,
                f"Geom RMS: {geom_rms:.1f}°\nSubj 2D SD: "
                f"{subj_sd:.1f}°\nRel Vel Res: {rel_vel_pct:.1f}%",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.5,
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": "white",
                    "alpha": 0.88,
                    "edgecolor": "#CCCCCC",
                },
            )
            ax.grid(alpha=0.22)
            ax.set_xlim(-34, 34)
            ax.set_ylim(-34, 48)
            if idx // 3 == 1:
                ax.set_xlabel("Centered hip pitch q₁ − q_c (°)")
            if idx % 3 == 0:
                ax.set_ylabel("Centered knee pitch q₂ − q_c (°)")
            if idx == 0:
                ax.legend(
                    loc="lower right",
                    fontsize=8.0,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.88,
                    edgecolor="none",
                )

        fig1.suptitle(
            f"Fixed PCA Ellipse Skeleton "
                f"(A={skeleton.A_deg:.1f}°, "
            f"B={skeleton.B_deg:.1f}°, θ={np.rad2deg(skeleton.theta_rad):.1f}°) "
            f"vs. 12-Subject Orbits & Residuals",
            fontsize=12.5,
            fontweight="bold",
        )
        out1 = output_dir / "fig1_skeleton_phase_residuals.png"
        save_figure(fig1, out1.with_suffix(""))

        # ------------------------------------------------------------------
        # Figure 2: 1x3 Phase-Unwrapped Residuals (Cross-Speed & Cross-Subject Comparison)
        # ------------------------------------------------------------------
        fig2, axes2 = plt.subplots(1, 3, figsize=(15.5, 4.6), sharex=True, constrained_layout=True)
        assert phi_deg_grid is not None

        panels = [
            (
                axes2[0],
                geom_rad_stats,
                "Radial Geometric Residual (°)",
                "(a) Geometric Offset (Data − Ellipse)",
            ),
            (
                axes2[1],
                vel_tan_stats,
                "Tangential Vel Residual / Freq (°/cycle)",
                "(b) Tangential Velocity Residual",
            ),
            (
                axes2[2],
                vel_rad_stats,
                "Radial Vel Residual / Freq (°/cycle)",
                "(c) Normal / Radial Velocity Residual",
            ),
        ]
        for ax, stats_dict, ylabel, title in panels:
            ax.axhline(0.0, color="#333333", lw=1.0, linestyle=":")
            for v in FLAT_SPEEDS:
                mean_y, sd_y = stats_dict[v]
                col = SPEED_COLORS[v]
                ls = "-" if v <= 5 else "--"
                lbl = f"{'W' if v <= 5 else 'R'}{v}"
                ax.plot(phi_deg_grid, mean_y, color=col, lw=2.0, linestyle=ls, label=lbl)
                ax.fill_between(phi_deg_grid, mean_y - sd_y, mean_y + sd_y, color=col, alpha=0.10)
            ax.set_title(title)
            ax.set_xlabel("Ellipse Phase φ (°)")
            ax.set_ylabel(ylabel)
            ax.set_xlim(0, 360)
            ax.set_xticks([0, 90, 180, 270, 360])
            ax.grid(alpha=0.22)

        axes2[0].legend(loc="upper right", ncol=2, fontsize=8.5)
        fig2.suptitle(
            "Phase-Aligned Residuals Against Fixed PHS Skeleton (Mean ± 1 SD across 12 Subjects)",
            fontsize=12,
            fontweight="bold",
        )

        out2 = output_dir / "fig2_skeleton_residual_by_phase.png"
        save_figure(fig2, out2.with_suffix(""))

    return out1, out2


def _bin_mean_and_std_by_phase(
    phi: np.ndarray,
    values: np.ndarray,
    n_bins: int = 120,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return phase bin centers, means, and standard deviations."""
    edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    shape = (n_bins,) + values.shape[1:]
    mean_out = np.full(shape, np.nan, dtype=np.float64)
    std_out = np.full(shape, 0.0, dtype=np.float64)
    for i in range(n_bins):
        mask = (phi >= edges[i]) & (phi < edges[i + 1])
        if np.any(mask):
            mean_out[i] = values[mask].mean(axis=0)
            std_out[i] = values[mask].std(axis=0)

    valid = (
        ~np.isnan(mean_out).any(axis=tuple(range(1, mean_out.ndim)))
        if mean_out.ndim > 1
        else ~np.isnan(mean_out)
    )
    if not np.all(valid) and np.any(valid):
        idx_valid = np.where(valid)[0]
        xp = np.concatenate([idx_valid - n_bins, idx_valid, idx_valid + n_bins])
        if mean_out.ndim == 1:
            mean_out = np.interp(np.arange(n_bins), xp, np.tile(mean_out[idx_valid], 3))
            std_out = np.interp(np.arange(n_bins), xp, np.tile(std_out[idx_valid], 3))
        else:
            for col in range(mean_out.shape[1]):
                mean_out[:, col] = np.interp(
                    np.arange(n_bins), xp, np.tile(mean_out[idx_valid, col], 3)
                )
                std_out[:, col] = np.interp(
                    np.arange(n_bins), xp, np.tile(std_out[idx_valid, col], 3)
                )
    return centers, mean_out, std_out


def plot_per_subject_skeleton_and_errors(
    trials: list[SubjectSpeedTrial],
    skeleton: FixedSkeleton,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Generate 12 per-subject 2x3 phase-space figures (fixed ellipse + single subject-speed)
    and 12 matching 2x3 hip/knee error figures using P2's RHS gait-cycle slicing (0-100% cycle)
    for smooth, artifact-free curves.
    """
    from src.analysis.data import extract_trial_cycles
    from src.config import RAW_DATA_DIR, discover_locomotion_trials

    phase_dir = output_dir / "per_subject" / "phase_space"
    err_dir = output_dir / "per_subject" / "joint_error"
    ensure_dir(phase_dir)
    ensure_dir(err_dir)

    # Map (subject, speed_kph) -> (csv_path, mat_path) for flat 6 speeds
    discovered = discover_locomotion_trials(RAW_DATA_DIR, exclude_corrupted=True)
    flat_meta = {
        (item.subject, item.speed_kph): (
            PROCESSED_DATA_DIR / item.subject / item.csv_name,
            item.mat_path,
        )
        for item in discovered
        if item.grade == 0 and item.speed_kph in FLAT_SPEEDS
    }

    ellipse_xy = skeleton.ellipse_curve(360)
    subjects = sorted({subj for subj, _ in flat_meta})
    gait_pct = np.linspace(0.0, 100.0, 100, endpoint=False)

    with mpl.rc_context(PUB_STYLE):
        for subj in subjects:
            fig_p, axes_p = plt.subplots(
                2, 3, figsize=(14.4, 9.0), sharex=True, sharey=True, constrained_layout=True
            )
            fig_e, axes_e = plt.subplots(
                2, 3, figsize=(14.4, 8.6), sharex=True, sharey=True, constrained_layout=True
            )

            for idx, v in enumerate(FLAT_SPEEDS):
                ax_p = axes_p[idx // 3, idx % 3]
                ax_e = axes_e[idx // 3, idx % 3]
                pair = flat_meta.get((subj, v))
                gait_tag = "Walk" if v <= 5 else "Run"
                col_v = SPEED_COLORS[v]

                if pair is None or not pair[0].exists():
                    ax_p.set_title(f"{gait_tag} {v} km/h (missing)")
                    ax_e.set_title(f"{gait_tag} {v} km/h (missing)")
                    continue

                csv_path, mat_path = pair
                tc = extract_trial_cycles(csv_path, mat_path, grade=0, n_points=100)
                # Indices in G1_LOWER_JOINTS: 0 = left_hip_pitch, 3 = left_knee
                cycles_hk = np.rad2deg(tc.cycles_q[:, :, [0, 3]])  # (n_cycles, 100, 2)
                subj_center = cycles_hk.mean(axis=(0, 1))
                cycles_c = cycles_hk - subj_center[None, None, :]  # centered per (subject, speed)
                mean_c = cycles_c.mean(axis=0)  # (100, 2), smooth cycle-averaged orbit

                # Compute per-cycle joint error against fixed PCA ellipse at matching ellipse phase
                flat_c = cycles_c.reshape(-1, 2)
                phi_flat, _ = skeleton.phase_and_radius(flat_c)
                ell_flat = (
                    np.column_stack(
                        [skeleton.A_deg * np.cos(phi_flat), skeleton.B_deg * np.sin(phi_flat)]
                    )
                    @ skeleton.R
                )
                err_cycles = (flat_c - ell_flat).reshape(cycles_c.shape)  # (n_cycles, 100, 2)

                err_mean = err_cycles.mean(axis=0)
                err_std = err_cycles.std(axis=0)
                hip_rmse = float(np.sqrt(np.mean(err_cycles[:, :, 0] ** 2)))
                knee_rmse = float(np.sqrt(np.mean(err_cycles[:, :, 1] ** 2)))
                total_rms = float(np.sqrt(np.mean(np.sum(err_cycles**2, axis=2))))

                # --- Phase-space subplot (smooth closed gait cycles) ---
                for c_idx in range(len(cycles_c)):
                    cyc_closed = np.vstack([cycles_c[c_idx], cycles_c[c_idx, 0]])
                    ax_p.plot(
                        cyc_closed[:, 0],
                        cyc_closed[:, 1],
                        color=col_v,
                        lw=0.8,
                        alpha=0.22,
                        label=f"{subj} cycles (n={len(cycles_c)})"
                        if (idx == 0 and c_idx == 0)
                        else None,
                    )
                mean_closed = np.vstack([mean_c, mean_c[0]])
                ax_p.plot(
                    ellipse_xy[:, 0],
                    ellipse_xy[:, 1],
                    color="#111111",
                    lw=1.9,
                    linestyle="--",
                    label="Fixed PCA ellipse",
                    zorder=4,
                )
                ax_p.plot(
                    mean_closed[:, 0],
                    mean_closed[:, 1],
                    color=col_v,
                    lw=2.4,
                    label=f"{subj} mean orbit",
                    zorder=5,
                )
                ax_p.set_title(f"{subj} | {gait_tag} {v} km/h (f = {tc.stride_freq_hz:.2f} Hz)")
                ax_p.text(
                    0.03,
                    0.96,
                    f"Center: ({subj_center[0]:.1f}°, "
                    f"{subj_center[1]:.1f}°)\n2D RMS err: {total_rms:.1f}°",
                    transform=ax_p.transAxes,
                    va="top",
                    ha="left",
                    fontsize=8.5,
                    bbox={
                        "boxstyle": "round,pad=0.3",
                        "facecolor": "white",
                        "alpha": 0.88,
                        "edgecolor": "#CCCCCC",
                    },
                )
                ax_p.set_xlim(-36, 36)
                ax_p.set_ylim(-36, 52)
                ax_p.grid(alpha=0.22)
                if idx // 3 == 1:
                    ax_p.set_xlabel("Centered hip pitch (°)")
                if idx % 3 == 0:
                    ax_p.set_ylabel("Centered knee pitch (°)")
                if idx == 0:
                    ax_p.legend(
                        loc="lower right",
                        fontsize=8.2,
                        frameon=True,
                        facecolor="white",
                        framealpha=0.88,
                        edgecolor="none",
                    )

                # --- Joint error subplot (Hip & Knee Error vs 0-100% Gait Cycle) ---
                ax_e.axhline(0.0, color="#333333", lw=1.0, linestyle=":")
                ax_e.plot(
                    gait_pct,
                    err_mean[:, 0],
                    color="#1D70B8",
                    lw=2.1,
                    label="Hip error (Data − Ellipse)",
                )
                ax_e.fill_between(
                    gait_pct,
                    err_mean[:, 0] - err_std[:, 0],
                    err_mean[:, 0] + err_std[:, 0],
                    color="#1D70B8",
                    alpha=0.16,
                )
                ax_e.plot(
                    gait_pct,
                    err_mean[:, 1],
                    color="#D55E00",
                    lw=2.1,
                    label="Knee error (Data − Ellipse)",
                )
                ax_e.fill_between(
                    gait_pct,
                    err_mean[:, 1] - err_std[:, 1],
                    err_mean[:, 1] + err_std[:, 1],
                    color="#D55E00",
                    alpha=0.16,
                )
                ax_e.set_title(f"{subj} | {gait_tag} {v} km/h")
                ax_e.text(
                    0.03,
                    0.96,
                    f"Hip RMSE: {hip_rmse:.1f}°\nKnee RMSE: "
                    f"{knee_rmse:.1f}°\n2D RMS: {total_rms:.1f}°",
                    transform=ax_e.transAxes,
                    va="top",
                    ha="left",
                    fontsize=8.5,
                    bbox={
                        "boxstyle": "round,pad=0.3",
                        "facecolor": "white",
                        "alpha": 0.88,
                        "edgecolor": "#CCCCCC",
                    },
                )
                ax_e.set_xlim(0, 100)
                ax_e.set_xticks([0, 25, 50, 75, 100])
                ax_e.set_ylim(-32, 32)
                ax_e.grid(alpha=0.22)
                if idx // 3 == 1:
                    ax_e.set_xlabel("Gait Cycle (%)")
                if idx % 3 == 0:
                    ax_e.set_ylabel("Joint Angle Error (°)")
                if idx == 0:
                    ax_e.legend(
                        loc="lower right",
                        fontsize=8.2,
                        frameon=True,
                        facecolor="white",
                        framealpha=0.88,
                        edgecolor="none",
                    )

            fig_p.suptitle(
                f"{subj} — Fixed PCA Ellipse Skeleton "
                f"(A={skeleton.A_deg:.1f}°, B={skeleton.B_deg:.1f}°, "
                f"θ={np.rad2deg(skeleton.theta_rad):.1f}°) vs. 6-Speed Phase Orbits",
                fontsize=12.5,
                fontweight="bold",
            )
            save_figure(fig_p, phase_dir / f"{subj}_phase_skeleton")

            fig_e.suptitle(
                f"{subj} — Hip & Knee Angle Error Against Fixed PCA "
                "Ellipse Skeleton (Data − Ellipse, Mean ± 1 SD)",
                fontsize=12.5,
                fontweight="bold",
            )
            save_figure(fig_e, err_dir / f"{subj}_joint_error")

    return phase_dir, err_dir
