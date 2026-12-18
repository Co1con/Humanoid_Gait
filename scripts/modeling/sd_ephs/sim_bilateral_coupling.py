"""Independent verification script for bilateral anti-phase Kuramoto coupling on SD-EPHS.

Uses an isochronous (time-uniform) phase map theta_iso(psi; v, g) calibrated directly on
the uncoupled E = 1 limit cycle so that:
  - d(theta_iso)/dt = 2*pi*f(v, g) is constant along the uncoupled orbit;
  - at steady 180 deg anti-phase (theta_L - theta_R = pi), sin(theta_L - theta_R) == 0,
    meaning the bilateral coupling is strictly non-invasive to single-leg intra-stride rhythm.

Verifies three bilateral locomotion scenarios using a shared SD-EPHS student oscillator:
  1. Symmetry breaking (Walk 4 km/h): both legs start near the same phase (delta_theta ~ 5 deg)
     and automatically separate into strict 180 deg anti-phase coordination.
  2. Mid-gait recovery (Walk 4 km/h): strong push on the right leg at t=4.0 s
     verifying both rapid orbital energy recovery and rapid anti-phase re-locking.
  3. Continuous Walk (3->5 km/h) -> Run (6->8 km/h) sweep with bilateral anti-phase coupling.

Usage:
    python scripts/modeling/sd_ephs/sim_bilateral_coupling.py --run-name flat_all_speed_w2r
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch import Tensor

# Direct execution requires the project root on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELING_OUTPUT_DIR, ensure_dir, write_json
from src.modeling.sd_ephs.model import EnergyShapedPHSStudent
from src.modeling.sd_ephs.train_utils import load_checkpoint, restore_model
from src.plotting import BLUE, ORANGE, PUB_STYLE, TEAL, save_figure


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _ellipse_phase(student: EnergyShapedPHSStudent, x: Tensor) -> Tensor:
    """Return signed geometric phase psi(x) in [-pi, pi) increasing along rotation_sign."""
    principal = x @ student.skeleton.R.T  # (B, 2)
    u = principal[:, 0] / student.skeleton.axes[0]
    v = principal[:, 1] / student.skeleton.axes[1]
    return student.skeleton.rotation_sign * torch.atan2(v, u)


class IsochronousPhaseMap:
    """Time-uniform phase lookup table theta_iso(psi; v(t), g(t)) anchored at psi = 0."""

    def __init__(
        self,
        tables: Tensor,
        step_indices: np.ndarray,
        orbits_x: Tensor,
        orbits_theta: Tensor,
    ) -> None:
        # tables: (K, N + 1) on device, monotonically increasing from 0 to 2*pi
        self.tables = tables
        self.n_bins = tables.shape[1] - 1
        self.step_indices = step_indices
        self.orbits_x = orbits_x  # (K, M, 2)
        self.orbits_theta = orbits_theta  # (K, M)

    @classmethod
    @torch.no_grad()
    def build_for_schedule(
        cls,
        student: EnergyShapedPHSStudent,
        speeds: np.ndarray,
        gaits: np.ndarray,
        n_bins: int = 512,
        n_keyframes: int = 41,
    ) -> IsochronousPhaseMap:
        """Build batched isochronous phase tables along a (speed, gait) schedule."""
        device = student.skeleton.axes.device
        steps = len(speeds)
        is_constant = bool(
            np.allclose(speeds, speeds[0], atol=1e-6) and np.allclose(gaits, gaits[0], atol=1e-6)
        )
        if is_constant:
            kf_idx = np.array([0], dtype=np.int64)
        else:
            kf_idx = np.unique(np.linspace(0, steps - 1, n_keyframes).round().astype(np.int64))

        v_kf = torch.as_tensor(speeds[kf_idx], device=device, dtype=torch.float32)
        g_kf = torch.as_tensor(gaits[kf_idx], device=device, dtype=torch.float32)
        k_count = len(kf_idx)

        conds, factors = student._controls(v_kf, g_kf)  # (K, 2), (K, 1)
        _, freqs = student.prior(v_kf, g_kf)  # (K,)
        dt_cal = 1.0 / 480.0

        def _uncoupled_vel(x: Tensor) -> Tensor:
            energy, gradient = student.energy_and_grad(x, conds, create_graph=False)
            tangent = gradient @ student.skeleton.J_signed.T
            omega = factors * student.rhythm_net(x, conds)
            grad_norm_sq = gradient.square().sum(dim=-1, keepdim=True)
            damping = student.gamma / (grad_norm_sq + student.DAMPING_EPS)
            return omega * tangent - damping * (energy - 1.0) * gradient

        # 1. Warmup onto exact E = 1 limit cycle (1.5 s -> |E - 1| < 1e-6)
        x = student.skeleton.from_unit_circle(
            torch.tensor([[1.0, 0.0]], device=device, dtype=torch.float32).expand(k_count, 2)
        )
        warmup_steps = round(1.5 / dt_cal)
        for _ in range(warmup_steps):
            k1 = _uncoupled_vel(x)
            k2 = _uncoupled_vel(x + 0.5 * dt_cal * k1)
            k3 = _uncoupled_vel(x + 0.5 * dt_cal * k2)
            k4 = _uncoupled_vel(x + dt_cal * k3)
            x = x + (dt_cal / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # 2. Record >= 1.25 full periods at 480 Hz to extract exact 2*pi cycle
        min_freq = float(freqs.min().item())
        rec_steps = math.ceil(1.35 / (min_freq * dt_cal)) + 10
        hist_x = torch.empty((rec_steps, k_count, 2), device=device, dtype=torch.float32)
        hist_psi = torch.empty((rec_steps, k_count), device=device, dtype=torch.float32)
        for i in range(rec_steps):
            hist_x[i] = x
            hist_psi[i] = _ellipse_phase(student, x)
            if i + 1 < rec_steps:
                k1 = _uncoupled_vel(x)
                k2 = _uncoupled_vel(x + 0.5 * dt_cal * k1)
                k3 = _uncoupled_vel(x + 0.5 * dt_cal * k2)
                k4 = _uncoupled_vel(x + dt_cal * k3)
                x = x + (dt_cal / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        psi_np = hist_psi.cpu().numpy()  # (rec_steps, K)
        x_np = hist_x.cpu().numpy()  # (rec_steps, K, 2)
        psi_grid = np.linspace(0.0, 2.0 * math.pi, n_bins, endpoint=False)
        tables = np.zeros((k_count, n_bins + 1), dtype=np.float32)
        orb_m = 512
        orb_theta_grid = np.linspace(0.0, 2.0 * math.pi, orb_m, endpoint=False)
        orbits_x = np.zeros((k_count, orb_m, 2), dtype=np.float32)

        for k in range(k_count):
            psi_unwrapped = np.unwrap(psi_np[:, k])
            if psi_unwrapped[-1] < psi_unwrapped[0]:
                psi_unwrapped = -psi_unwrapped
            # Ensure monotonic non-decreasing for safe interpolation
            psi_mono = np.maximum.accumulate(psi_unwrapped)
            target_end = psi_mono[0] + 2.0 * math.pi
            end_idx = int(np.searchsorted(psi_mono, target_end))
            end_idx = min(max(end_idx, 2), rec_steps - 1)
            # Linear interpolation for exact cycle duration T
            denom = max(float(psi_mono[end_idx] - psi_mono[end_idx - 1]), 1e-8)
            alpha = float(np.clip((target_end - psi_mono[end_idx - 1]) / denom, 0.0, 1.0))
            period_steps = (end_idx - 1) + alpha

            t_norm = np.arange(end_idx, dtype=np.float64) / period_steps
            psi_seg = psi_mono[:end_idx]
            x_seg = x_np[:end_idx, k, :]
            # Append exact closure point
            t_seg = np.append(t_norm, 1.0)
            psi_seg = np.append(psi_seg, target_end)
            x_end = (1.0 - alpha) * x_np[end_idx - 1, k] + alpha * x_np[end_idx, k]
            x_seg = np.vstack((x_seg, x_end[None, :]))

            # Map psi -> theta_raw in [0, 2*pi), then anchor theta(psi=0) = 0
            theta_seg = 2.0 * math.pi * t_seg
            # Shift psi_grid into [psi_seg[0], psi_seg[0] + 2*pi)
            base_shift = math.floor(psi_seg[0] / (2.0 * math.pi)) * 2.0 * math.pi
            psi_query = psi_grid + base_shift
            psi_query = np.where(psi_query < psi_seg[0], psi_query + 2.0 * math.pi, psi_query)
            psi_query = np.where(psi_query > target_end, psi_query - 2.0 * math.pi, psi_query)
            theta_on_grid = np.interp(psi_query, psi_seg, theta_seg)
            # Anchor at psi = 0 (index 0) and unwrap monotonically to [0, 2*pi]
            theta_anchored = np.mod(theta_on_grid - theta_on_grid[0], 2.0 * math.pi)
            theta_anchored[0] = 0.0
            theta_anchored = np.maximum.accumulate(theta_anchored)
            tables[k, :n_bins] = theta_anchored.astype(np.float32)
            tables[k, n_bins] = float(2.0 * math.pi)

            # Store orbit x(theta_anchored) for exact initial condition sampling
            theta_shift = float(theta_on_grid[0])
            theta_seg_anchored = np.mod(theta_seg - theta_shift, 2.0 * math.pi)
            order = np.argsort(theta_seg_anchored)
            th_sorted = theta_seg_anchored[order]
            xs_sorted = x_seg[order]
            th_ext = np.concatenate(
                ([th_sorted[-1] - 2.0 * math.pi], th_sorted, [th_sorted[0] + 2.0 * math.pi])
            )
            x0_ext = np.concatenate(([xs_sorted[-1, 0]], xs_sorted[:, 0], [xs_sorted[0, 0]]))
            x1_ext = np.concatenate(([xs_sorted[-1, 1]], xs_sorted[:, 1], [xs_sorted[0, 1]]))
            orbits_x[k, :, 0] = np.interp(orb_theta_grid, th_ext, x0_ext).astype(np.float32)
            orbits_x[k, :, 1] = np.interp(orb_theta_grid, th_ext, x1_ext).astype(np.float32)

        return cls(
            tables=torch.as_tensor(tables, device=device, dtype=torch.float32),
            step_indices=kf_idx,
            orbits_x=torch.as_tensor(orbits_x, device=device, dtype=torch.float32),
            orbits_theta=torch.as_tensor(orb_theta_grid, device=device, dtype=torch.float32),
        )

    def sample_orbit(self, theta_rad: float, keyframe: int = 0) -> Tensor:
        """Return exact E = 1 state x at given isochronous phase theta_rad in [0, 2*pi)."""
        m = self.orbits_x.shape[1]
        pos = (theta_rad % (2.0 * math.pi)) * (m / (2.0 * math.pi))
        i0 = math.floor(pos) % m
        i1 = (i0 + 1) % m
        frac = pos - math.floor(pos)
        return (1.0 - frac) * self.orbits_x[keyframe, i0] + frac * self.orbits_x[keyframe, i1]

    def table_at_step(self, step: int) -> Tensor:
        """Interpolate the periodic theta(psi) table at simulation step."""
        if len(self.step_indices) == 1:
            return self.tables[0]
        pos = int(np.searchsorted(self.step_indices, step, side="right")) - 1
        pos = min(max(pos, 0), len(self.step_indices) - 2)
        s0 = int(self.step_indices[pos])
        s1 = int(self.step_indices[pos + 1])
        alpha = float(step - s0) / max(float(s1 - s0), 1.0)
        return (1.0 - alpha) * self.tables[pos] + alpha * self.tables[pos + 1]

    def eval_theta(self, psi: Tensor, table: Tensor) -> Tensor:
        """Evaluate isochronous phase theta_iso in [0, 2*pi) from geometric psi."""
        two_pi = 2.0 * math.pi
        psi_mod = torch.remainder(psi, two_pi)
        idx_f = psi_mod * (self.n_bins / two_pi)
        i0 = torch.floor(idx_f).long().clamp(0, self.n_bins - 1)
        frac = idx_f - i0.to(psi.dtype)
        return (1.0 - frac) * table[i0] + frac * table[i0 + 1]


def _wrap_deg_0_360(rad: np.ndarray) -> np.ndarray:
    return np.mod(np.rad2deg(rad), 360.0)


def _anti_phase_err_deg(phase_diff_rad: np.ndarray) -> np.ndarray:
    """Signed angular error from strict anti-phase (180 deg), wrapped to [-180, 180]."""
    err = np.arctan2(np.sin(phase_diff_rad - np.pi), np.cos(phase_diff_rad - np.pi))
    return np.rad2deg(err)


@torch.no_grad()
def simulate_bilateral(
    student: EnergyShapedPHSStudent,
    x0_left: Tensor,
    x0_right: Tensor,
    speeds: np.ndarray,
    gaits: np.ndarray,
    dt: float,
    k_cpl: float = 0.35,
    perturbation: tuple[float, Tensor] | None = None,
    phase_map: IsochronousPhaseMap | None = None,
) -> dict:
    """Integrate coupled left/right SD-EPHS oscillators via RK4 using isochronous phase.

    Coupling acts purely on tangential speed multiplier (1 + k_cpl * sin(theta_i - theta_j)),
    preserving exact Lyapunov orbital stability dV_i/dt <= 0 for both legs and vanishing
    identically (sin(pi) = 0) once locked at 180 deg anti-phase.
    """
    device = student.skeleton.axes.device
    steps = len(speeds)
    if phase_map is None:
        phase_map = IsochronousPhaseMap.build_for_schedule(student, speeds, gaits)
    v_all = torch.as_tensor(speeds, device=device, dtype=torch.float32)
    g_all = torch.as_tensor(gaits, device=device, dtype=torch.float32)
    conds, factors = student._controls(v_all, g_all)  # (T, 2), (T, 1)

    def _coupled_vel(x_lr: Tensor, cond: Tensor, factor: Tensor, table: Tensor) -> Tensor:
        energy, gradient = student.energy_and_grad(x_lr, cond.expand(2, -1), create_graph=False)
        psi = _ellipse_phase(student, x_lr)  # (2,)
        theta = phase_map.eval_theta(psi, table)  # (2,)
        dtheta = theta[0] - theta[1]
        # +k_cpl * sin(theta_L - theta_R) repels at zero and attracts at pi.
        cpl = torch.stack((1.0 + k_cpl * torch.sin(dtheta), 1.0 - k_cpl * torch.sin(dtheta))).clamp(
            min=0.25, max=1.75
        )
        tangent = gradient @ student.skeleton.J_signed.T
        omega = factor * student.rhythm_net(x_lr, cond.expand(2, -1)) * cpl.unsqueeze(-1)
        grad_norm_sq = gradient.square().sum(dim=-1, keepdim=True)
        damping = student.gamma / (grad_norm_sq + student.DAMPING_EPS)
        restoring = -damping * (energy - 1.0) * gradient
        return omega * tangent + restoring

    x_lr = torch.stack((x0_left, x0_right), dim=0)  # (2, 2)
    hist_x = torch.empty((steps, 2, 2), device=device, dtype=torch.float32)
    hist_theta = torch.empty((steps, 2), device=device, dtype=torch.float32)
    hist_e = torch.empty((steps, 2), device=device, dtype=torch.float32)

    pert_step = round(perturbation[0] / dt) if perturbation is not None else -1
    pert_vec = perturbation[1].to(device) if perturbation is not None else None

    for i in range(steps):
        if i == pert_step and pert_vec is not None:
            x_lr = x_lr.clone()
            x_lr[1] = x_lr[1] + pert_vec
        table_i = phase_map.table_at_step(i)
        hist_x[i] = x_lr
        hist_theta[i] = phase_map.eval_theta(_ellipse_phase(student, x_lr), table_i)
        hist_e[i] = student.energy(x_lr, conds[i].expand(2, -1)).squeeze(-1)
        if i + 1 < steps:
            c_i, f_i = conds[i], factors[i]
            k1 = _coupled_vel(x_lr, c_i, f_i, table_i)
            k2 = _coupled_vel(x_lr + 0.5 * dt * k1, c_i, f_i, table_i)
            k3 = _coupled_vel(x_lr + 0.5 * dt * k2, c_i, f_i, table_i)
            k4 = _coupled_vel(x_lr + dt * k3, c_i, f_i, table_i)
            x_lr = x_lr + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    centers, freqs = student.prior(v_all, g_all)
    q_deg = (centers.unsqueeze(1) + student.skeleton.scale_deg * hist_x).cpu().numpy()  # (T, 2, 2)
    theta_np = hist_theta.cpu().numpy()
    e_np = hist_e.cpu().numpy()
    dtheta_rad = theta_np[:, 0] - theta_np[:, 1]
    anti_err_deg = _anti_phase_err_deg(dtheta_rad)
    times = np.arange(steps, dtype=np.float32) * float(dt)

    return {
        "time_s": times,
        "speed_kph": speeds,
        "gait_code": gaits,
        "freq_hz": freqs.cpu().numpy(),
        "q_left_deg": q_deg[:, 0, :],
        "q_right_deg": q_deg[:, 1, :],
        "phase_diff_deg": _wrap_deg_0_360(dtheta_rad),
        "anti_phase_err_deg": anti_err_deg,
        "energy_err_left": np.abs(e_np[:, 0] - 1.0),
        "energy_err_right": np.abs(e_np[:, 1] - 1.0),
    }


def _settling_time(
    times: np.ndarray, abs_err: np.ndarray, start_t: float, thresh: float
) -> float | None:
    mask = times >= start_t
    t_sub = times[mask]
    e_sub = abs_err[mask]
    bad = np.where(e_sub > thresh)[0]
    if len(bad) == 0:
        return 0.0
    if bad[-1] + 1 >= len(t_sub):
        return None
    return float(t_sub[bad[-1] + 1] - start_t)


def plot_bilateral_overview(cases: list[tuple[str, dict, float | None]], output_dir: Path) -> Path:
    """Plot bilateral orbits, waveforms, phase differences, and energy errors."""
    with mpl.rc_context(PUB_STYLE):
        fig = Figure(figsize=(16.5, 4.3 * len(cases)), layout="constrained")

        for row, (title, res, pert_t) in enumerate(cases):
            t = res["time_s"]
            ql = res["q_left_deg"]
            qr = res["q_right_deg"]
            dpsi = res["phase_diff_deg"]
            anti_err = res["anti_phase_err_deg"]

            # Col 1: Left & Right phase portraits
            ax1 = fig.add_subplot(len(cases), 3, 3 * row + 1)
            ax1.plot(ql[:, 0], ql[:, 1], color=BLUE, lw=1.6, alpha=0.85, label="Left leg")
            ax1.plot(
                qr[:, 0],
                qr[:, 1],
                color=ORANGE,
                lw=1.4,
                linestyle="--",
                alpha=0.85,
                label="Right leg",
            )
            ax1.scatter([ql[0, 0]], [ql[0, 1]], color=BLUE, s=45, marker="o", zorder=6)
            ax1.scatter([qr[0, 0]], [qr[0, 1]], color=ORANGE, s=45, marker="^", zorder=6)
            ax1.set_title(title, fontsize=10, fontweight="bold")
            ax1.set_xlabel("Hip pitch (°)")
            ax1.set_ylabel("Knee pitch (°)")
            ax1.grid(alpha=0.22)
            if row == 0:
                ax1.legend(
                    loc="upper right",
                    fontsize=8.5,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.85,
                    edgecolor="none",
                )

            # Col 2: Left vs Right Hip & Knee time-domain waveforms
            ax2 = fig.add_subplot(len(cases), 3, 3 * row + 2)
            ax2.plot(t, ql[:, 1], color=BLUE, lw=1.6, label="Left knee (°)")
            ax2.plot(t, qr[:, 1], color=ORANGE, lw=1.6, linestyle="--", label="Right knee (°)")
            ax2.plot(t, ql[:, 0], color=TEAL, lw=1.1, alpha=0.75, label="Left hip (°)")
            ax2.plot(
                t,
                qr[:, 0],
                color="#CC79A7",
                lw=1.1,
                linestyle="--",
                alpha=0.75,
                label="Right hip (°)",
            )
            if pert_t is not None:
                ax2.axvline(pert_t, color="#D62728", lw=1.4, linestyle=":", label="Right-leg push")
            ax2.set_title("Bilateral Joint Waveforms (180° Anti-Phase)", fontsize=10)
            ax2.set_xlabel("Time (s)")
            ax2.set_ylabel("Angle (°)")
            ax2.set_xlim(0.0, float(t[-1]))
            ax2.grid(alpha=0.22)
            if row == 0 or pert_t is not None:
                ax2.legend(
                    loc="upper right",
                    fontsize=7.8,
                    ncol=2,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.85,
                    edgecolor="none",
                )

            # Col 3: Phase difference -> 180 deg & energy tracking
            ax3 = fig.add_subplot(len(cases), 3, 3 * row + 3)
            ax3.axhline(180.0, color="#333333", lw=1.2, linestyle=":")
            ax3.fill_between(t, 175.0, 185.0, color=TEAL, alpha=0.14, label="180° ± 5° band")
            ax3.plot(t, dpsi, color=TEAL, lw=1.9, label="Isochronous Δθ (°)")
            if pert_t is not None:
                ax3.axvline(pert_t, color="#D62728", lw=1.4, linestyle=":")
            ax3.set_xlim(0.0, float(t[-1]))
            ax3.set_ylim(0.0, 360.0)
            ax3.set_yticks([0, 90, 180, 270, 360])
            ax3.set_xlabel("Time (s)")
            ax3.set_ylabel("Isochronous phase diff Δθ (°)", color=TEAL)
            ax3.grid(alpha=0.22)

            ax3_r = ax3.twinx()
            ax3_r.plot(t, res["energy_err_left"], color=BLUE, lw=1.1, alpha=0.7, label="|E_L - 1|")
            ax3_r.plot(
                t, res["energy_err_right"], color=ORANGE, lw=1.1, alpha=0.7, label="|E_R - 1|"
            )
            ax3_r.set_ylabel("Orbital error |E - 1|", color=ORANGE)
            ax3_r.set_ylim(
                -0.02,
                max(
                    0.35,
                    float(max(res["energy_err_left"].max(), res["energy_err_right"].max())) * 1.15,
                ),
            )

            tail_err = float(np.max(np.abs(anti_err[-int(len(t) * 0.2) :])))
            ax3.set_title(f"Anti-Phase Locking (tail max |Δθ-180°| = {tail_err:.2f}°)", fontsize=10)
            if row == 0:
                h1, l1 = ax3.get_legend_handles_labels()
                h2, l2 = ax3_r.get_legend_handles_labels()
                ax3.legend(
                    h1 + h2,
                    l1 + l2,
                    loc="lower right",
                    fontsize=7.8,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.85,
                    edgecolor="none",
                )

        out_png = output_dir / "bilateral_coupling_verification.png"
        save_figure(fig, out_png.with_suffix(""))
    return out_png


def save_bilateral_video(res: dict, output_dir: Path, fps: int = 30) -> Path:
    """Record H.264 MP4 animation of bilateral anti-phase Walk -> Run sweep."""
    import imageio_ffmpeg

    t = res["time_s"]
    v = res["speed_kph"]
    g = res["gait_code"]
    ql = res["q_left_deg"]
    qr = res["q_right_deg"]
    dpsi = res["phase_diff_deg"]
    dt = float(t[1] - t[0])
    stride = max(1, round(1.0 / (dt * fps)))
    frame_idx = list(range(1, len(t), stride))
    if frame_idx[-1] != len(t) - 1:
        frame_idx.append(len(t) - 1)

    # Preserve the original video palette independently of static plot styles.
    BLUE, ORANGE = "#1366a3", "#d45626"
    fig = Figure(figsize=(12.2, 5.8), dpi=120)
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.065, right=0.95, top=0.91, bottom=0.11)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.15], wspace=0.25, hspace=0.36)
    ax_p = fig.add_subplot(gs[:, 0])
    ax_w = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1])

    (trail_l,) = ax_p.plot([], [], color=BLUE, lw=2.2, alpha=0.85, label="Left leg")
    (trail_r,) = ax_p.plot(
        [], [], color=ORANGE, lw=2.0, linestyle="--", alpha=0.85, label="Right leg"
    )
    (head_l,) = ax_p.plot([], [], "o", color=BLUE, markersize=8.5, zorder=8)
    (head_r,) = ax_p.plot([], [], "o", color=ORANGE, markersize=8.5, zorder=8)
    ax_p.set_xlim(-32, 28)
    ax_p.set_ylim(-5, 80)
    ax_p.set_xlabel("Hip pitch (°)")
    ax_p.set_ylabel("Knee pitch (°)")
    ax_p.set_title("Bilateral Coupled SD-EPHS (Left vs Right)")
    ax_p.legend(
        loc="upper right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        framealpha=0.85,
        edgecolor="none",
    )
    ax_p.grid(alpha=0.22)

    hud = ax_p.text(
        0.03,
        0.96,
        "",
        transform=ax_p.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        family="DejaVu Sans Mono",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "#CCCCCC",
        },
        zorder=9,
    )

    (kl_line,) = ax_w.plot([], [], color=BLUE, lw=1.8, label="Left knee (°)")
    (kr_line,) = ax_w.plot([], [], color=ORANGE, lw=1.8, linestyle="--", label="Right knee (°)")
    ax_w.set_xlim(0.0, float(t[-1]))
    ax_w.set_ylim(-5, 80)
    ax_w.set_ylabel("Knee (°)")
    ax_w.set_title("Left vs Right Knee Angle Waveforms")
    ax_w.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=False)
    ax_w.grid(alpha=0.22)

    ax_d.axhline(180.0, color="#333333", lw=1.1, linestyle=":")
    ax_d.fill_between(t, 175.0, 185.0, color="#2CA02C", alpha=0.14)
    (dpsi_line,) = ax_d.plot([], [], color="#2CA02C", lw=1.8, label="Isochronous Δθ (°)")
    ax_d.set_xlim(0.0, float(t[-1]))
    ax_d.set_ylim(0.0, 360.0)
    ax_d.set_yticks([0, 90, 180, 270, 360])
    ax_d.set_xlabel("Time (s)")
    ax_d.set_ylabel("Δθ (°)", color="#2CA02C")
    ax_d.set_title("Bilateral Anti-Phase Locking & Speed Schedule")
    ax_d.grid(alpha=0.22)
    ax_dv = ax_d.twinx()
    ax_dv.plot(t, v, color="#9467BD", lw=1.4, linestyle="--", alpha=0.75)
    ax_dv.set_ylabel("Speed (km/h)", color="#9467BD")
    ax_dv.set_ylim(2.0, 9.0)

    canvas.draw()
    width, height = canvas.get_width_height()
    out_mp4 = output_dir / "bilateral_walk_to_run.mp4"
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    trail_n = round(1.6 / dt)
    assert proc.stdin is not None
    try:
        for idx in frame_idx:
            s0 = max(0, idx - trail_n)
            trail_l.set_data(ql[s0 : idx + 1 : 2, 0], ql[s0 : idx + 1 : 2, 1])
            trail_r.set_data(qr[s0 : idx + 1 : 2, 0], qr[s0 : idx + 1 : 2, 1])
            head_l.set_data([ql[idx, 0]], [ql[idx, 1]])
            head_r.set_data([qr[idx, 0]], [qr[idx, 1]])
            g_now = float(g[idx])
            mode = "Walk     " if g_now < 0.05 else ("Run      " if g_now > 0.95 else "Walk->Run")
            hud.set_text(
                f"t  = {t[idx]:5.2f} s\n"
                f"v  = {v[idx]:5.2f} km/h | {mode}\n"
                f"Δθ = {dpsi[idx]:5.1f}° (target 180°)"
            )
            kl_line.set_data(t[: idx + 1 : 2], ql[: idx + 1 : 2, 1])
            kr_line.set_data(t[: idx + 1 : 2], qr[: idx + 1 : 2, 1])
            dpsi_line.set_data(t[: idx + 1 : 2], dpsi[: idx + 1 : 2])
            canvas.draw()
            proc.stdin.write(canvas.buffer_rgba())
    finally:
        proc.stdin.close()
        proc.wait()
    return out_mp4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-name", default="flat_all_speed_w2r")
    parser.add_argument(
        "--k-cpl", type=float, default=0.35, help="Anti-phase Kuramoto coupling gain in (0, 0.5)"
    )
    parser.add_argument("--gamma", type=float, default=10.0)
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = MODELING_OUTPUT_DIR / "sd_ephs" / args.run_name
    ckpt_path = run_dir / "student_checkpoint.pt"
    out_dir = run_dir / "sim_bilateral_coupling"
    ensure_dir(out_dir)

    checkpoint = load_checkpoint(ckpt_path, "student")
    student = restore_model(checkpoint, args.device)
    assert isinstance(student, EnergyShapedPHSStudent)
    student.gamma = float(args.gamma)

    dt = 1.0 / 240.0

    # Test 1: Near-identical standing initiation (Walk 4 km/h, initial isochronous gap ≈ 5 deg)
    n1 = round(8.0 / dt)
    v1 = np.full(n1, 4.0, dtype=np.float32)
    g1 = np.zeros(n1, dtype=np.float32)
    pmap_w4 = IsochronousPhaseMap.build_for_schedule(student, v1, g1)
    x0_l = pmap_w4.sample_orbit(math.radians(5.0))
    x0_r = pmap_w4.sample_orbit(0.0)
    res1 = simulate_bilateral(
        student,
        x0_l,
        x0_r,
        speeds=v1,
        gaits=g1,
        dt=dt,
        k_cpl=args.k_cpl,
        phase_map=pmap_w4,
    )

    # Test 2: Unilateral right-leg strong push at t=4.0 s during steady anti-phase Walk 4 km/h
    n2 = round(9.0 / dt)
    x0_l2 = pmap_w4.sample_orbit(0.0)
    x0_r2 = pmap_w4.sample_orbit(math.pi)
    pert_vec = torch.tensor(
        [0.75, 0.55], dtype=torch.float32
    )  # ~20+ deg violent push in normalized plane
    res2 = simulate_bilateral(
        student,
        x0_l2,
        x0_r2,
        speeds=np.full(n2, 4.0, dtype=np.float32),
        gaits=np.zeros(n2, dtype=np.float32),
        dt=dt,
        k_cpl=args.k_cpl,
        perturbation=(4.0, pert_vec),
        phase_map=pmap_w4,
    )

    # Test 3: Full Walk (3->5) -> Run (6->8) continuous sweep starting at exact anti-phase on E=1
    segs = [
        (2.0, 3.0, 3.0, 0.0, 0.0),
        (2.5, 3.0, 5.0, 0.0, 0.0),
        (1.0, 5.0, 6.0, 0.0, 1.0),
        (2.5, 6.0, 8.0, 1.0, 1.0),
        (2.0, 8.0, 8.0, 1.0, 1.0),
    ]
    v_parts, g_parts = [], []
    for dur, v0, v1_s, g0, g1_s in segs:
        n = round(dur / dt)
        s = _smoothstep(np.linspace(0.0, 1.0, n, endpoint=False))
        v_parts.append(v0 + (v1_s - v0) * s)
        g_parts.append(g0 + (g1_s - g0) * s)
    v3 = np.concatenate(v_parts).astype(np.float32)
    g3 = np.concatenate(g_parts).astype(np.float32)
    pmap_sweep = IsochronousPhaseMap.build_for_schedule(student, v3, g3, n_keyframes=41)
    x0_l3 = pmap_sweep.sample_orbit(0.0, keyframe=0)
    x0_r3 = pmap_sweep.sample_orbit(math.pi, keyframe=0)
    res3 = simulate_bilateral(
        student,
        x0_l3,
        x0_r3,
        speeds=v3,
        gaits=g3,
        dt=dt,
        k_cpl=args.k_cpl,
        phase_map=pmap_sweep,
    )

    metrics = {
        "phase_definition": "isochronous",
        "k_cpl": args.k_cpl,
        "test1_standing_initiation": {
            "initial_phase_diff_deg": round(float(res1["phase_diff_deg"][0]), 2),
            "settling_time_within_5deg_s": _settling_time(
                res1["time_s"], np.abs(res1["anti_phase_err_deg"]), 0.0, 5.0
            ),
            "final_2s_max_err_deg": round(
                float(np.max(np.abs(res1["anti_phase_err_deg"][-int(2.0 / dt) :]))), 3
            ),
        },
        "test2_unilateral_push_recovery": {
            "push_time_s": 4.0,
            "peak_phase_err_after_push_deg": round(
                float(np.max(np.abs(res2["anti_phase_err_deg"][int(4.0 / dt) :]))), 2
            ),
            "recovery_time_within_5deg_s": _settling_time(
                res2["time_s"], np.abs(res2["anti_phase_err_deg"]), 4.0, 5.0
            ),
            "final_2s_max_err_deg": round(
                float(np.max(np.abs(res2["anti_phase_err_deg"][-int(2.0 / dt) :]))), 3
            ),
        },
        "test3_walk_to_run_bilateral": {
            "max_phase_err_entire_sweep_deg": round(
                float(np.max(np.abs(res3["anti_phase_err_deg"]))), 3
            ),
            "mean_phase_err_entire_sweep_deg": round(
                float(np.mean(np.abs(res3["anti_phase_err_deg"]))), 3
            ),
            "max_energy_err_left": round(float(np.max(res3["energy_err_left"])), 5),
            "max_energy_err_right": round(float(np.max(res3["energy_err_right"])), 5),
        },
    }
    write_json(out_dir / "bilateral_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))

    cases = [
        (
            f"T1: Standing Symmetry Breaking (Walk 4 km/h, Δθ₀={res1['phase_diff_deg'][0]:.1f}°)",
            res1,
            None,
        ),
        ("T2: Right-Leg Violent Push Recovery (t = 4.0 s)", res2, 4.0),
        ("T3: Continuous Walk (3->5) -> Run (6->8) Bilateral Sweep", res3, None),
    ]
    fig_path = plot_bilateral_overview(cases, out_dir)
    print(f"Saved bilateral verification figure: {fig_path}")

    if not args.skip_video:
        mp4_path = save_bilateral_video(res3, out_dir)
        print(f"Saved bilateral Walk->Run video: {mp4_path}")


if __name__ == "__main__":
    main()
