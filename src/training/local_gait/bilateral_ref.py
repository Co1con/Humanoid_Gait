"""GPU-batched bilateral anti-phase SD-EPHS local reference generator.

Adapts the isochronous-phase Kuramoto coupling from
``scripts/modeling/sd_ephs/sim_bilateral_coupling.py`` into a fully vectorized,
stop-gradient GPU module suitable for thousands of parallel environments inside
both ``mjlab`` and SuperMimic's differentiable ``WorldModelEnv``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.modeling.sd_ephs.model import EnergyShapedPHSStudent
from src.modeling.sd_ephs.train_utils import load_checkpoint, restore_model

G1_LOCAL_TRACK_JOINTS: tuple[str, str, str, str] = (
    "left_hip_pitch_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
)


@dataclass
class BilateralLocalRefCfg:
    """Configuration for the bilateral SD-EPHS local reference generator."""

    checkpoint_path: str = "outputs/modeling/sd_ephs/flat_all_speed_w2r/student_checkpoint.pt"
    k_cpl: float = 0.35
    integrator: str = "rk2"  # "rk2" (fast, accurate at 50 Hz) or "rk4"
    # Piecewise vx (m/s) -> (speed_kph, gait_code) boundaries:
    #   [0.0, 1.20]: Walk (gait=0, mapped to 3..5 km/h)
    #   (1.20, 1.45): Transition (gait 0->1, mapped to 5..6 km/h)
    #   [1.45, 2.00]: Run (gait=1, mapped to 6..8 km/h)
    walk_vx_max: float = 1.20
    run_vx_min: float = 1.45
    run_vx_max: float = 2.00
    walk_to_run_low_kph: float = 5.0
    walk_to_run_high_kph: float = 6.0
    phase_table_bins: int = 256
    phase_table_speeds: int = 16
    field_grid_size: int = 65
    field_grid_bound: float = 2.2
    use_field_lut: bool = False


def _ellipse_phase(student: EnergyShapedPHSStudent, x: Tensor) -> Tensor:
    """Signed geometric phase psi(x) in [-pi, pi) increasing along rotation_sign."""
    principal = x @ student.skeleton.R.T
    u = principal[..., 0] / student.skeleton.axes[0]
    v = principal[..., 1] / student.skeleton.axes[1]
    return student.skeleton.rotation_sign * torch.atan2(v, u)


def _load_student(checkpoint_path: str | Path, device: str | torch.device) -> EnergyShapedPHSStudent:
    """Restore a frozen ``EnergyShapedPHSStudent`` from a training checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"SD-EPHS student checkpoint not found: {ckpt_path}")
    ckpt = load_checkpoint(ckpt_path, stage="student")
    student = restore_model(ckpt, device=str(device))
    assert isinstance(student, EnergyShapedPHSStudent)
    return student


class BatchedIsochronousPhaseTable(nn.Module):
    """Precomputed lookup table ``theta_iso(psi; speed)`` along the physical Walk->Run curve.

    Grid axes:
      - ``speed`` uniformly spanning ``[v_min, v_max]`` with physical ``gait(speed)``;
      - ``psi`` uniformly spanning ``[0, 2*pi]`` with ``n_bins`` intervals.
    """

    def __init__(
        self,
        tables: Tensor,
        v_min: float,
        v_max: float,
    ) -> None:
        super().__init__()
        # tables: (S, n_bins + 1)
        self.register_buffer("tables", tables)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.n_speeds = int(tables.shape[0])
        self.n_bins = int(tables.shape[1] - 1)

    @classmethod
    def build(
        cls,
        student: EnergyShapedPHSStudent,
        n_speeds: int = 16,
        n_bins: int = 256,
        walk_to_run_low_kph: float = 5.0,
        walk_to_run_high_kph: float = 6.0,
    ) -> "BatchedIsochronousPhaseTable":
        """Calibrate time-uniform phase tables along the physical (speed, gait(speed)) curve."""
        device = student.skeleton.axes.device
        v_min = float(student.prior.v_min)
        v_max = float(student.prior.v_max)
        v_grid = np.linspace(v_min, v_max, n_speeds, dtype=np.float32)
        span = max(walk_to_run_high_kph - walk_to_run_low_kph, 1e-6)
        g_grid = np.clip((v_grid - walk_to_run_low_kph) / span, 0.0, 1.0).astype(np.float32)

        v_t = torch.as_tensor(v_grid, device=device, dtype=torch.float32)
        g_t = torch.as_tensor(g_grid, device=device, dtype=torch.float32)
        k_count = len(v_grid)

        conds, factors = student._controls(v_t, g_t)
        _, freqs = student.prior(v_t, g_t)
        dt_cal = 1.0 / 240.0

        def _uncoupled_vel(x: Tensor) -> Tensor:
            with torch.enable_grad():
                x_in = x.detach().requires_grad_(True)
                energy, gradient = student.energy_and_grad(x_in, conds, create_graph=False)
            tangent = gradient @ student.skeleton.J_signed.T
            with torch.no_grad():
                omega = factors * student.rhythm_net(x_in, conds)
                grad_norm_sq = gradient.square().sum(dim=-1, keepdim=True)
                damping = student.gamma / (grad_norm_sq + student.DAMPING_EPS)
                return (omega * tangent - damping * (energy - 1.0) * gradient).detach()

        with torch.no_grad():
            x = student.skeleton.from_unit_circle(
                torch.tensor([[1.0, 0.0]], device=device, dtype=torch.float32).expand(k_count, 2)
            )
            warmup_steps = int(round(1.0 / dt_cal))
            for _ in range(warmup_steps):
                k1 = _uncoupled_vel(x)
                k2 = _uncoupled_vel(x + 0.5 * dt_cal * k1)
                k3 = _uncoupled_vel(x + 0.5 * dt_cal * k2)
                k4 = _uncoupled_vel(x + dt_cal * k3)
                x = x + (dt_cal / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            min_freq = float(freqs.min().item())
            rec_steps = int(math.ceil(1.30 / (min_freq * dt_cal))) + 8
            hist_psi = torch.empty((rec_steps, k_count), device=device, dtype=torch.float32)
            for i in range(rec_steps):
                hist_psi[i] = _ellipse_phase(student, x)
                if i + 1 < rec_steps:
                    k1 = _uncoupled_vel(x)
                    k2 = _uncoupled_vel(x + 0.5 * dt_cal * k1)
                    k3 = _uncoupled_vel(x + 0.5 * dt_cal * k2)
                    k4 = _uncoupled_vel(x + dt_cal * k3)
                    x = x + (dt_cal / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        psi_np = hist_psi.cpu().numpy()
        psi_grid = np.linspace(0.0, 2.0 * math.pi, n_bins, endpoint=False)
        tables = np.zeros((k_count, n_bins + 1), dtype=np.float32)

        for k in range(k_count):
            psi_unwrapped = np.unwrap(psi_np[:, k])
            if psi_unwrapped[-1] < psi_unwrapped[0]:
                psi_unwrapped = -psi_unwrapped
            psi_mono = np.maximum.accumulate(psi_unwrapped)
            target_end = psi_mono[0] + 2.0 * math.pi
            end_idx = int(np.searchsorted(psi_mono, target_end))
            end_idx = min(max(end_idx, 2), rec_steps - 1)
            denom = max(float(psi_mono[end_idx] - psi_mono[end_idx - 1]), 1e-8)
            alpha = float(np.clip((target_end - psi_mono[end_idx - 1]) / denom, 0.0, 1.0))
            period_steps = (end_idx - 1) + alpha

            t_norm = np.arange(end_idx, dtype=np.float64) / period_steps
            psi_seg = np.append(psi_mono[:end_idx], target_end)
            t_seg = np.append(t_norm, 1.0)
            theta_seg = 2.0 * math.pi * t_seg

            base_shift = math.floor(psi_seg[0] / (2.0 * math.pi)) * 2.0 * math.pi
            psi_query = psi_grid + base_shift
            psi_query = np.where(psi_query < psi_seg[0], psi_query + 2.0 * math.pi, psi_query)
            psi_query = np.where(psi_query > target_end, psi_query - 2.0 * math.pi, psi_query)
            theta_on_grid = np.interp(psi_query, psi_seg, theta_seg)
            theta_anchored = np.mod(theta_on_grid - theta_on_grid[0], 2.0 * math.pi)
            theta_anchored[0] = 0.0
            theta_anchored = np.maximum.accumulate(theta_anchored)
            tables[k, :n_bins] = theta_anchored.astype(np.float32)
            tables[k, n_bins] = float(2.0 * math.pi)

        tables_t = torch.as_tensor(tables, device=device, dtype=torch.float32)
        return cls(tables=tables_t, v_min=v_min, v_max=v_max)

    def eval_theta(self, psi: Tensor, speed_kph: Tensor, gait_code: Tensor | None = None) -> Tensor:
        """Evaluate ``theta_iso`` in ``[0, 2*pi)`` for ``psi: (B, 2)``, ``speed_kph: (B,)``."""
        del gait_code
        two_pi = 2.0 * math.pi
        psi_mod = torch.remainder(psi, two_pi)
        bin_f = psi_mod * (self.n_bins / two_pi)
        b0 = torch.floor(bin_f).long().clamp(0, self.n_bins - 1)
        b1 = b0 + 1
        bf = bin_f - b0.to(psi.dtype)

        span = max(self.v_max - self.v_min, 1e-6)
        s_norm = ((speed_kph - self.v_min) / span).clamp(0.0, 1.0) * (self.n_speeds - 1)
        s0 = torch.floor(s_norm).long().clamp(0, self.n_speeds - 2)
        s1 = s0 + 1
        sf = (s_norm - s0.to(psi.dtype)).unsqueeze(-1)  # (B, 1)

        s0_e = s0.unsqueeze(-1).expand_as(b0)
        s1_e = s1.unsqueeze(-1).expand_as(b0)

        t00 = self.tables[s0_e, b0]
        t01 = self.tables[s0_e, b1]
        t10 = self.tables[s1_e, b0]
        t11 = self.tables[s1_e, b1]
        return (1.0 - sf) * ((1.0 - bf) * t00 + bf * t01) + sf * ((1.0 - bf) * t10 + bf * t11)


class VectorFieldLUT3D(nn.Module):
    """Precomputed 3D GPU lookup table of smooth ``(E, dE/dx0, dE/dx1, omega)``.

    Storing the smooth C-infinity energy, gradient, and rhythm channels avoids
    interpolating across the 1/||grad E|| restoring singularity near the origin,
    while replacing per-step ``torch.autograd.grad`` with a single
    ``F.grid_sample`` kernel (~1 MB VRAM, >100x faster).
    """

    def __init__(
        self,
        grid_data: Tensor,
        v_min: float,
        v_max: float,
        bound: float,
    ) -> None:
        super().__init__()
        # grid_data: (1, 4, S, G_x1, G_x0) -> channels [energy, grad_0, grad_1, omega]
        self.register_buffer("grid_data", grid_data)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.bound = float(bound)

    @classmethod
    def build(
        cls,
        student: EnergyShapedPHSStudent,
        n_speeds: int = 16,
        grid_size: int = 65,
        bound: float = 2.5,
        walk_to_run_low_kph: float = 5.0,
        walk_to_run_high_kph: float = 6.0,
    ) -> "VectorFieldLUT3D":
        device = student.skeleton.axes.device
        v_min = float(student.prior.v_min)
        v_max = float(student.prior.v_max)
        v_grid = np.linspace(v_min, v_max, n_speeds, dtype=np.float32)
        span = max(walk_to_run_high_kph - walk_to_run_low_kph, 1e-6)
        g_grid = np.clip((v_grid - walk_to_run_low_kph) / span, 0.0, 1.0).astype(np.float32)

        axis = torch.linspace(-bound, bound, grid_size, device=device, dtype=torch.float32)
        # H = x1, W = x0 so grid_sample coordinate order (W, H, D) = (x0, x1, speed).
        x1_mesh, x0_mesh = torch.meshgrid(axis, axis, indexing="ij")
        xy_flat = torch.stack((x0_mesh.reshape(-1), x1_mesh.reshape(-1)), dim=-1)  # (G*G, 2)
        n_pts = xy_flat.shape[0]

        out = torch.empty((4, n_speeds, grid_size, grid_size), device=device, dtype=torch.float32)
        for s in range(n_speeds):
            v_s = torch.full((n_pts,), float(v_grid[s]), device=device, dtype=torch.float32)
            g_s = torch.full((n_pts,), float(g_grid[s]), device=device, dtype=torch.float32)
            conds, factors = student._controls(v_s, g_s)
            with torch.enable_grad():
                x_in = xy_flat.detach().requires_grad_(True)
                energy, gradient = student.energy_and_grad(x_in, conds, create_graph=False)
            with torch.no_grad():
                omega = factors * student.rhythm_net(x_in.detach(), conds)
                merged = torch.cat((energy.detach(), gradient.detach(), omega), dim=-1)  # (G*G, 4)
                out[:, s] = merged.T.view(4, grid_size, grid_size)

        return cls(grid_data=out.unsqueeze(0), v_min=v_min, v_max=v_max, bound=bound)

    def query(self, x_lr: Tensor, speed_kph: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(energy (B,2,1), gradient (B,2,2), omega (B,2,1))``."""
        bsz = x_lr.shape[0]
        x0_norm = (x_lr[..., 0] / self.bound).clamp(-1.0, 1.0)  # (B, 2)
        x1_norm = (x_lr[..., 1] / self.bound).clamp(-1.0, 1.0)  # (B, 2)
        v_span = max(self.v_max - self.v_min, 1e-6)
        s_norm = (2.0 * (speed_kph - self.v_min) / v_span - 1.0).clamp(-1.0, 1.0)
        s_norm = s_norm.unsqueeze(-1).expand_as(x0_norm)  # (B, 2)

        coords = torch.stack((x0_norm, x1_norm, s_norm), dim=-1).view(1, 1, bsz, 2, 3)
        sampled = F.grid_sample(
            self.grid_data,
            coords,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # (1, 4, 1, B, 2)
        vals = sampled[0, :, 0].permute(1, 2, 0)  # (B, 2, 4)
        return vals[..., 0:1], vals[..., 1:3], vals[..., 3:4]


class BilateralLocalRefGenerator(nn.Module):
    """Stop-gradient GPU local reference generator for G1's 4 hip/knee joints.

    Given current joint angles ``q_hk_rad: (B, 4)`` ordered as
    ``[left_hip_pitch, left_knee, right_hip_pitch, right_knee]`` and velocity
    commands ``vel_cmd: (B, 3)`` ``[vx, vy, wz]``, integrates one step ``dt``
    forward along the coupled bilateral SD-EPHS vector field to produce the
    next local target angles ``q_ref_rad: (B, 4)``.
    """

    def __init__(self, cfg: BilateralLocalRefCfg, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.cfg = cfg
        self.student = _load_student(cfg.checkpoint_path, device=device)
        self.phase_table = BatchedIsochronousPhaseTable.build(
            self.student,
            n_speeds=cfg.phase_table_speeds,
            n_bins=cfg.phase_table_bins,
            walk_to_run_low_kph=cfg.walk_to_run_low_kph,
            walk_to_run_high_kph=cfg.walk_to_run_high_kph,
        )
        self.field_lut: VectorFieldLUT3D | None = (
            VectorFieldLUT3D.build(
                self.student,
                n_speeds=cfg.phase_table_speeds,
                grid_size=cfg.field_grid_size,
                bound=cfg.field_grid_bound,
                walk_to_run_low_kph=cfg.walk_to_run_low_kph,
                walk_to_run_high_kph=cfg.walk_to_run_high_kph,
            )
            if cfg.use_field_lut
            else None
        )
        self._deg_to_rad = math.pi / 180.0
        self._rad_to_deg = 180.0 / math.pi

    def cmd_to_controls(self, vel_cmd: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Map ``vel_cmd (B, 3)`` using ``vx`` only (ignoring ``vy``) to ``(speed_kph, gait_code, vx)``.

        Piecewise linear mapping:
          - ``0.0 <= vx <= 1.20 m/s``  -> ``gait_code = 0.0``, ``speed_kph in [3.0, 5.0]``
          - ``1.20 < vx < 1.45 m/s``   -> ``gait_code in (0.0, 1.0)``, ``speed_kph in (5.0, 6.0)``
          - ``1.45 <= vx <= 2.00 m/s`` -> ``gait_code = 1.0``, ``speed_kph in [6.0, 8.0]``
        """
        cfg = self.cfg
        vx = vel_cmd[..., 0].clamp(min=0.0, max=cfg.run_vx_max)
        v_min = float(self.student.prior.v_min)
        v_max = float(self.student.prior.v_max)

        trans_span = max(cfg.run_vx_min - cfg.walk_vx_max, 1e-6)
        run_span = max(cfg.run_vx_max - cfg.run_vx_min, 1e-6)

        gait_code = ((vx - cfg.walk_vx_max) / trans_span).clamp(0.0, 1.0)

        kph_walk = (vx * (cfg.walk_to_run_low_kph / max(cfg.walk_vx_max, 1e-6))).clamp(
            v_min, cfg.walk_to_run_low_kph
        )
        kph_trans = cfg.walk_to_run_low_kph + gait_code * (
            cfg.walk_to_run_high_kph - cfg.walk_to_run_low_kph
        )
        kph_run = (
            cfg.walk_to_run_high_kph
            + ((vx - cfg.run_vx_min) / run_span).clamp(0.0, 1.0)
            * (v_max - cfg.walk_to_run_high_kph)
        )
        speed_kph = torch.where(
            vx <= cfg.walk_vx_max,
            kph_walk,
            torch.where(vx < cfg.run_vx_min, kph_trans, kph_run),
        ).clamp(v_min, v_max)
        return speed_kph, gait_code, vx

    def _coupled_velocity(
        self,
        x_lr: Tensor,
        speed_kph: Tensor,
        gait_code: Tensor,
        cond_flat: Tensor,
        factor_flat: Tensor,
    ) -> Tensor:
        """Coupled bilateral vector field for ``x_lr: (B, 2, 2)`` -> ``dx_lr: (B, 2, 2)``."""
        with torch.no_grad():
            psi = _ellipse_phase(self.student, x_lr)  # (B, 2)
            theta = self.phase_table.eval_theta(psi, speed_kph, gait_code)  # (B, 2)
            dtheta = theta[:, 0] - theta[:, 1]  # (B,)
            sin_d = torch.sin(dtheta)
            cpl = torch.stack(
                (1.0 + self.cfg.k_cpl * sin_d, 1.0 - self.cfg.k_cpl * sin_d),
                dim=-1,
            ).clamp(0.25, 1.75)  # (B, 2)

            if self.field_lut is not None:
                energy, gradient, omega = self.field_lut.query(x_lr, speed_kph)
                tangent = gradient @ self.student.skeleton.J_signed.T
                grad_norm_sq = gradient.square().sum(dim=-1, keepdim=True)
                damping = self.student.gamma / (grad_norm_sq + self.student.DAMPING_EPS)
                restoring = -damping * (energy - 1.0) * gradient
                return (cpl.unsqueeze(-1) * omega) * tangent + restoring

        bsz = x_lr.shape[0]
        x_flat = x_lr.reshape(bsz * 2, 2)
        with torch.enable_grad():
            x_in = x_flat.detach().requires_grad_(True)
            energy, gradient = self.student.energy_and_grad(x_in, cond_flat, create_graph=False)

        with torch.no_grad():
            tangent = gradient.detach() @ self.student.skeleton.J_signed.T
            rhythm = self.student.rhythm_net(x_in.detach(), cond_flat)
            omega = factor_flat * rhythm * cpl.reshape(bsz * 2, 1)
            grad_norm_sq = gradient.detach().square().sum(dim=-1, keepdim=True)
            damping = self.student.gamma / (grad_norm_sq + self.student.DAMPING_EPS)
            restoring = -damping * (energy.detach() - 1.0) * gradient.detach()
            dx_flat = omega * tangent + restoring
            return dx_flat.reshape(bsz, 2, 2)

    @torch.no_grad()
    def step(
        self,
        q_hk_rad: Tensor,
        vel_cmd: Tensor,
        dt: float,
    ) -> tuple[Tensor, Tensor]:
        """Advance current 4-DoF hip/knee angles by ``dt`` along the coupled SD-EPHS field.

        Args:
            q_hk_rad: ``(B, 4)`` current angles in radians
                ``[L_hip_pitch, L_knee, R_hip_pitch, R_knee]``.
            vel_cmd: ``(B, 3)`` velocity command ``[vx, vy, wz]`` in m/s and rad/s.
            dt: control timestep in seconds (e.g., 0.02).

        Returns:
            ``(q_ref_rad, dq_ref_rad_s)`` each of shape ``(B, 4)``, detached.
        """
        q_hk = q_hk_rad.detach().float()
        cmd = vel_cmd.detach().float()
        bsz = q_hk.shape[0]

        speed_kph, gait_code, _ = self.cmd_to_controls(cmd)
        centers_deg, _ = self.student.prior(speed_kph, gait_code)  # (B, 2)
        conds, factors = self.student._controls(speed_kph, gait_code)  # (B, 2), (B, 1)
        cond_flat = conds.unsqueeze(1).expand(bsz, 2, 2).reshape(bsz * 2, 2)
        factor_flat = factors.unsqueeze(1).expand(bsz, 2, 1).reshape(bsz * 2, 1)

        scale_deg = float(self.student.skeleton.scale_deg)
        q_deg = q_hk.reshape(bsz, 2, 2) * self._rad_to_deg
        x0 = (q_deg - centers_deg.unsqueeze(1)) / scale_deg

        k1 = self._coupled_velocity(x0, speed_kph, gait_code, cond_flat, factor_flat)
        if self.cfg.integrator == "rk4":
            k2 = self._coupled_velocity(x0 + 0.5 * dt * k1, speed_kph, gait_code, cond_flat, factor_flat)
            k3 = self._coupled_velocity(x0 + 0.5 * dt * k2, speed_kph, gait_code, cond_flat, factor_flat)
            k4 = self._coupled_velocity(x0 + dt * k3, speed_kph, gait_code, cond_flat, factor_flat)
            dx = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        else:
            # RK2 midpoint: 2x faster than RK4, O(dt^3) accurate at 50 Hz.
            k2 = self._coupled_velocity(x0 + 0.5 * dt * k1, speed_kph, gait_code, cond_flat, factor_flat)
            dx = k2

        x1 = x0 + dt * dx
        q_ref_deg = centers_deg.unsqueeze(1) + scale_deg * x1
        dq_ref_deg = scale_deg * dx

        q_ref_rad = (q_ref_deg * self._deg_to_rad).reshape(bsz, 4).to(q_hk_rad.dtype)
        dq_ref_rad = (dq_ref_deg * self._deg_to_rad).reshape(bsz, 4).to(q_hk_rad.dtype)
        return q_ref_rad, dq_ref_rad
