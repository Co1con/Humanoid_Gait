"""Self-contained GPU bilateral anti-phase SD-EPHS local gait planner.

Loads ``student_checkpoint.pt`` trained by ``src/modeling/sd_ephs`` using pure
PyTorch (no ``mujoco`` or preprocessing imports required on remote GPU servers)
and integrates bilateral hip-pitch / knee targets via isochronous-phase Kuramoto
anti-phase coupling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base import GaitPlanner, GaitPlannerCfg

CHECKPOINT_VERSION = 1


class _ConditionPrior(nn.Module):
    def __init__(
        self, v_min: float, v_max: float, intercepts: list[list[float]], slopes: list[list[float]]
    ) -> None:
        super().__init__()
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.register_buffer("intercepts", torch.tensor(intercepts, dtype=torch.float32))
        self.register_buffer("slopes", torch.tensor(slopes, dtype=torch.float32))

    def controls(self, speed_kph: Tensor, gait_code: Tensor) -> tuple[Tensor, Tensor]:
        return speed_kph.clamp(self.v_min, self.v_max), gait_code.clamp(0.0, 1.0)

    def cond_vector(self, speed_kph: Tensor, gait_code: Tensor) -> Tensor:
        speed, gait = self.controls(speed_kph, gait_code)
        span = max(self.v_max - self.v_min, 1e-8)
        return torch.stack(((speed - self.v_min) / span, gait), dim=-1)

    def forward(self, speed_kph: Tensor, gait_code: Tensor) -> tuple[Tensor, Tensor]:
        speed, gait = self.controls(speed_kph, gait_code)
        s = speed.unsqueeze(-1)
        walk = self.intercepts[0] + s * self.slopes[0]
        run = self.intercepts[1] + s * self.slopes[1]
        values = walk + gait.unsqueeze(-1) * (run - walk)
        return values[..., :2], values[..., 2].clamp_min(0.20)


class _PCAEllipseSkeleton(nn.Module):
    def __init__(
        self,
        A: float,
        B: float,
        theta_rad: float,
        rotation_sign: float,
        scale_deg: float,
        r_core: float = 0.05,
        r_inner_full: float = 0.16,
        r_far: float = 2.2,
    ) -> None:
        super().__init__()
        self.r_core = r_core
        self.r_inner_full = r_inner_full
        self.r_far = r_far
        self.scale_deg = float(scale_deg)
        self.rotation_sign = float(rotation_sign)
        c, s = math.cos(theta_rad), math.sin(theta_rad)
        self.register_buffer("axes", torch.tensor([A, B], dtype=torch.float32))
        self.register_buffer("R", torch.tensor([[c, s], [-s, c]], dtype=torch.float32))
        self.register_buffer(
            "J_signed", torch.tensor([[0.0, -rotation_sign], [rotation_sign, 0.0]], dtype=torch.float32)
        )

    def from_unit_circle(self, points: Tensor) -> Tensor:
        return (points * self.axes) @ self.R

    def hamiltonian(self, x: Tensor) -> Tensor:
        principal = x @ self.R.T
        return (principal / self.axes).square().sum(dim=-1, keepdim=True)

    @staticmethod
    def _smooth_step(fraction: Tensor) -> Tensor:
        f = fraction.clamp(0.0, 1.0)
        return f.pow(3) * (10.0 - 15.0 * f + 6.0 * f.square())

    def gate_window(self, x: Tensor, quadratic: Tensor | None = None) -> Tensor:
        if quadratic is None:
            quadratic = self.hamiltonian(x)
        radius = quadratic.clamp_min(1e-12).sqrt()
        inner = self._smooth_step((radius - self.r_core) / (self.r_inner_full - self.r_core))
        outer = self._smooth_step((self.r_far - radius) / (self.r_far - 1.75))
        return inner * outer


class _StandalonePHSStudent(nn.Module):
    """Exact state_dict-compatible inference mirror of ``EnergyShapedPHSStudent``."""

    DAMPING_EPS: float = 0.002

    def __init__(
        self,
        prior: _ConditionPrior,
        skeleton: _PCAEllipseSkeleton,
        period_table: Tensor,
        hidden_dim: int = 64,
        gamma: float = 10.0,
    ) -> None:
        super().__init__()
        self.prior = prior
        self.skeleton = skeleton
        self.gamma = float(gamma)
        self.energy_layers = nn.ModuleList(
            [
                nn.Linear(4, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Linear(hidden_dim, 1),
            ]
        )
        self.rhythm_layers = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer("period_table", period_table.detach().clone())

    def _delta_E_raw(self, x: Tensor, cond: Tensor) -> Tensor:
        features = torch.cat((x, cond), dim=-1)
        hidden = F.silu(self.energy_layers[0](features))
        hidden = hidden + F.silu(self.energy_layers[1](hidden))
        return self.energy_layers[2](hidden)

    def delta_E_net(self, x: Tensor, cond: Tensor) -> Tensor:
        cond_full = cond.expand_as(x)
        g = cond_full[:, 1:2]
        if bool(torch.all((g == 0.0) | (g == 1.0))):
            return self._delta_E_raw(x, cond_full)
        cond_walk = torch.cat((cond_full[:, 0:1], torch.zeros_like(g)), dim=-1)
        cond_run = torch.cat((cond_full[:, 0:1], torch.ones_like(g)), dim=-1)
        return (1.0 - g) * self._delta_E_raw(x, cond_walk) + g * self._delta_E_raw(x, cond_run)

    def energy(self, x: Tensor, cond: Tensor) -> Tensor:
        quad = self.skeleton.hamiltonian(x)
        window = self.skeleton.gate_window(x, quad)
        return quad + window * self.delta_E_net(x, cond)

    def energy_and_grad(self, x: Tensor, cond: Tensor) -> tuple[Tensor, Tensor]:
        with torch.enable_grad():
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            energy = self.energy(x, cond)
            (grad,) = torch.autograd.grad(energy.sum(), x, create_graph=False)
        return energy.detach(), grad.detach()

    def _rhythm_raw(self, x: Tensor, cond: Tensor) -> Tensor:
        return 0.1 + F.softplus(self.rhythm_layers(torch.cat((x, cond), dim=-1)))

    def rhythm_net(self, x: Tensor, cond: Tensor) -> Tensor:
        cond_full = cond.expand_as(x)
        g = cond_full[:, 1:2]
        if bool(torch.all((g == 0.0) | (g == 1.0))):
            return self._rhythm_raw(x, cond_full)
        cond_walk = torch.cat((cond_full[:, 0:1], torch.zeros_like(g)), dim=-1)
        cond_run = torch.cat((cond_full[:, 0:1], torch.ones_like(g)), dim=-1)
        return (1.0 - g) * self._rhythm_raw(x, cond_walk) + g * self._rhythm_raw(x, cond_run)

    def _interpolate_branch(self, speed_kph: Tensor, gait: int) -> Tensor:
        speeds, gaits, factors = self.period_table.unbind(dim=-1)
        available = gaits == gait
        available = available | ~available.any()
        distance = speed_kph.unsqueeze(-1) - speeds
        left_distance = distance.masked_fill((distance < 0) | ~available, torch.inf)
        right_distance = (-distance).masked_fill((distance > 0) | ~available, torch.inf)
        left_gap, left = left_distance.min(dim=-1)
        right_gap, right = right_distance.min(dim=-1)
        left = torch.where(left_gap.isinf(), right, left)
        right = torch.where(right_gap.isinf(), left, right)
        span = (speeds[right] - speeds[left]).clamp_min(1e-8)
        fraction = ((speed_kph - speeds[left]) / span).clamp(0.0, 1.0)
        return torch.lerp(factors[left], factors[right], fraction)

    def period_normalization(self, speed_kph: Tensor, gait_code: Tensor) -> Tensor:
        speed, gait = self.prior.controls(speed_kph, gait_code)
        if len(self.period_table) == 0:
            return torch.ones_like(speed) * math.pi * self.skeleton.axes.prod()
        walk = self._interpolate_branch(speed, gait=0)
        run = self._interpolate_branch(speed, gait=1)
        return torch.lerp(walk, run, gait)

    def controls(self, speed_kph: Tensor, gait_code: Tensor) -> tuple[Tensor, Tensor]:
        cond = self.prior.cond_vector(speed_kph, gait_code)
        _, freq = self.prior(speed_kph, gait_code)
        z_ref = self.period_normalization(speed_kph, gait_code)
        return cond, (freq * z_ref).unsqueeze(-1)


def _ellipse_phase(student: _StandalonePHSStudent, x: Tensor) -> Tensor:
    principal = x @ student.skeleton.R.T
    u = principal[..., 0] / student.skeleton.axes[0]
    v = principal[..., 1] / student.skeleton.axes[1]
    return student.skeleton.rotation_sign * torch.atan2(v, u)


def _load_standalone_student(path: str | Path, device: str | torch.device) -> _StandalonePHSStudent:
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        # Walk up ancestor directories so relative paths resolve regardless of cwd
        for parent in Path(__file__).resolve().parents:
            candidate = parent / ckpt_path
            if candidate.exists():
                ckpt_path = candidate
                break
        else:
            repo_root = Path(__file__).resolve().parents[6]
            raise FileNotFoundError(
                f"SD-EPHS student checkpoint not found at '{path}' or '{repo_root / ckpt_path}'."
            )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if ckpt.get("version") != CHECKPOINT_VERSION or ckpt.get("stage") != "student":
        raise ValueError(f"{ckpt_path} is not a compatible SD-EPHS student checkpoint.")

    meta = ckpt["metadata"]
    state = ckpt["state_dict"]
    prior = _ConditionPrior(**meta["prior"])
    skeleton = _PCAEllipseSkeleton(**meta["ellipse"])
    student = _StandalonePHSStudent(
        prior=prior,
        skeleton=skeleton,
        period_table=state["period_table"],
        **ckpt["model_args"],
    )
    student.load_state_dict(state, strict=True)
    return student.to(device).eval().requires_grad_(False)


class _IsochronousPhaseTable(nn.Module):
    """1D speed-indexed isochronous phase table along the physical Walk->Run curve."""

    def __init__(self, tables: Tensor, v_min: float, v_max: float) -> None:
        super().__init__()
        self.register_buffer("tables", tables)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.n_speeds = int(tables.shape[0])
        self.n_bins = int(tables.shape[1] - 1)

    @classmethod
    def build(
        cls,
        student: _StandalonePHSStudent,
        n_speeds: int = 16,
        n_bins: int = 256,
        walk_to_run_low_kph: float = 5.0,
        walk_to_run_high_kph: float = 6.0,
    ) -> "_IsochronousPhaseTable":
        device = student.skeleton.axes.device
        v_min, v_max = student.prior.v_min, student.prior.v_max
        v_grid = np.linspace(v_min, v_max, n_speeds, dtype=np.float32)
        span = max(walk_to_run_high_kph - walk_to_run_low_kph, 1e-6)
        g_grid = np.clip((v_grid - walk_to_run_low_kph) / span, 0.0, 1.0).astype(np.float32)

        v_t = torch.as_tensor(v_grid, device=device, dtype=torch.float32)
        g_t = torch.as_tensor(g_grid, device=device, dtype=torch.float32)
        conds, factors = student.controls(v_t, g_t)
        _, freqs = student.prior(v_t, g_t)
        dt_cal = 1.0 / 240.0

        def _vel(x: Tensor) -> Tensor:
            with torch.enable_grad():
                x_in = x.detach().requires_grad_(True)
                energy, grad = student.energy_and_grad(x_in, conds)
            with torch.no_grad():
                g_det = grad.detach()
                tangent = g_det @ student.skeleton.J_signed.T
                omega = factors * student.rhythm_net(x_in.detach(), conds)
                damping = student.gamma / (
                    g_det.square().sum(dim=-1, keepdim=True) + student.DAMPING_EPS
                )
                return omega * tangent - damping * (energy.detach() - 1.0) * g_det

        with torch.no_grad():
            x = student.skeleton.from_unit_circle(
                torch.tensor([[1.0, 0.0]], device=device, dtype=torch.float32).expand(n_speeds, 2)
            )
            for _ in range(int(round(1.0 / dt_cal))):
                k1 = _vel(x)
                k2 = _vel(x + 0.5 * dt_cal * k1)
                k3 = _vel(x + 0.5 * dt_cal * k2)
                k4 = _vel(x + dt_cal * k3)
                x = x + (dt_cal / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            rec_steps = int(math.ceil(1.30 / (float(freqs.min().item()) * dt_cal))) + 8
            hist_psi = torch.empty((rec_steps, n_speeds), device=device, dtype=torch.float32)
            for i in range(rec_steps):
                hist_psi[i] = _ellipse_phase(student, x)
                if i + 1 < rec_steps:
                    k1 = _vel(x)
                    k2 = _vel(x + 0.5 * dt_cal * k1)
                    k3 = _vel(x + 0.5 * dt_cal * k2)
                    k4 = _vel(x + dt_cal * k3)
                    x = x + (dt_cal / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        psi_np = hist_psi.cpu().numpy()
        psi_grid = np.linspace(0.0, 2.0 * math.pi, n_bins, endpoint=False)
        tables = np.zeros((n_speeds, n_bins + 1), dtype=np.float32)

        for k in range(n_speeds):
            psi_unwrapped = np.unwrap(psi_np[:, k])
            if psi_unwrapped[-1] < psi_unwrapped[0]:
                psi_unwrapped = -psi_unwrapped
            psi_mono = np.maximum.accumulate(psi_unwrapped)
            target_end = psi_mono[0] + 2.0 * math.pi
            end_idx = min(max(int(np.searchsorted(psi_mono, target_end)), 2), rec_steps - 1)
            denom = max(float(psi_mono[end_idx] - psi_mono[end_idx - 1]), 1e-8)
            alpha = float(np.clip((target_end - psi_mono[end_idx - 1]) / denom, 0.0, 1.0))
            period_steps = (end_idx - 1) + alpha

            t_norm = np.arange(end_idx, dtype=np.float64) / period_steps
            psi_seg = np.append(psi_mono[:end_idx], target_end)
            theta_seg = 2.0 * math.pi * np.append(t_norm, 1.0)
            base_shift = math.floor(psi_seg[0] / (2.0 * math.pi)) * 2.0 * math.pi
            psi_query = psi_grid + base_shift
            psi_query = np.where(psi_query < psi_seg[0], psi_query + 2.0 * math.pi, psi_query)
            psi_query = np.where(psi_query > target_end, psi_query - 2.0 * math.pi, psi_query)
            theta_on_grid = np.interp(psi_query, psi_seg, theta_seg)
            theta_anchored = np.mod(theta_on_grid - theta_on_grid[0], 2.0 * math.pi)
            theta_anchored[0] = 0.0
            tables[k, :n_bins] = np.maximum.accumulate(theta_anchored).astype(np.float32)
            tables[k, n_bins] = float(2.0 * math.pi)

        return cls(torch.as_tensor(tables, device=device, dtype=torch.float32), v_min, v_max)

    def eval_theta(self, psi: Tensor, speed_kph: Tensor) -> Tensor:
        two_pi = 2.0 * math.pi
        bin_f = torch.remainder(psi, two_pi) * (self.n_bins / two_pi)
        b0 = torch.floor(bin_f).long().clamp(0, self.n_bins - 1)
        bf = bin_f - b0.to(psi.dtype)

        span = max(self.v_max - self.v_min, 1e-6)
        s_norm = ((speed_kph - self.v_min) / span).clamp(0.0, 1.0) * (self.n_speeds - 1)
        s0 = torch.floor(s_norm).long().clamp(0, self.n_speeds - 2)
        sf = (s_norm - s0.to(psi.dtype)).unsqueeze(-1)

        s0_e = s0.unsqueeze(-1).expand_as(b0)
        s1_e = (s0 + 1).unsqueeze(-1).expand_as(b0)
        t0 = (1.0 - bf) * self.tables[s0_e, b0] + bf * self.tables[s0_e, b0 + 1]
        t1 = (1.0 - bf) * self.tables[s1_e, b0] + bf * self.tables[s1_e, b0 + 1]
        return (1.0 - sf) * t0 + sf * t1


@dataclass
class SDEPHSPlannerCfg(GaitPlannerCfg):
    """Configuration for the bilateral anti-phase SD-EPHS local gait planner."""

    checkpoint_path: str = "outputs/modeling/sd_ephs/flat_all_speed_w2r/student_checkpoint.pt"
    k_cpl: float = 0.35
    integrator: str = "rk2"  # "rk2" or "rk4"
    walk_to_run_low_kph: float = 5.0
    walk_to_run_high_kph: float = 6.0
    phase_table_speeds: int = 16
    phase_table_bins: int = 256

    def build(self, device: str | torch.device) -> "SDEPHSPlanner":
        return SDEPHSPlanner(self, device=device)


class SDEPHSPlanner(GaitPlanner):
    """Bilateral anti-phase SD-EPHS local reference planner for 4 hip/knee joints."""

    def __init__(self, cfg: SDEPHSPlannerCfg, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.cfg = cfg
        self.student = _load_standalone_student(cfg.checkpoint_path, device=device)
        self.phase_table = _IsochronousPhaseTable.build(
            self.student,
            n_speeds=cfg.phase_table_speeds,
            n_bins=cfg.phase_table_bins,
            walk_to_run_low_kph=cfg.walk_to_run_low_kph,
            walk_to_run_high_kph=cfg.walk_to_run_high_kph,
        )
        self._deg_to_rad = math.pi / 180.0
        self._rad_to_deg = 180.0 / math.pi

    @property
    def num_tracked_joints(self) -> int:
        return 4

    def cmd_to_controls(self, vel_cmd: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Map ``vx`` only (ignoring ``vy``) to ``(speed_kph, gait_code, vx)``."""
        cfg = self.cfg
        vx = vel_cmd[..., 0].clamp(min=0.0, max=cfg.run_vx_max)
        v_min, v_max = self.student.prior.v_min, self.student.prior.v_max

        trans_span = max(cfg.run_vx_min - cfg.walk_vx_max, 1e-6)
        run_span = max(cfg.run_vx_max - cfg.run_vx_min, 1e-6)
        gait_code = ((vx - cfg.walk_vx_max) / trans_span).clamp(0.0, 1.0)

        kph_walk = (vx * (cfg.walk_to_run_low_kph / max(cfg.walk_vx_max, 1e-6))).clamp(
            v_min, cfg.walk_to_run_low_kph
        )
        kph_trans = cfg.walk_to_run_low_kph + gait_code * (
            cfg.walk_to_run_high_kph - cfg.walk_to_run_low_kph
        )
        kph_run = cfg.walk_to_run_high_kph + ((vx - cfg.run_vx_min) / run_span).clamp(0.0, 1.0) * (
            v_max - cfg.walk_to_run_high_kph
        )
        speed_kph = torch.where(
            vx <= cfg.walk_vx_max,
            kph_walk,
            torch.where(vx < cfg.run_vx_min, kph_trans, kph_run),
        ).clamp(v_min, v_max)
        return speed_kph, gait_code, vx

    def _coupled_velocity(
        self, x_lr: Tensor, speed_kph: Tensor, cond_flat: Tensor, factor_flat: Tensor
    ) -> Tensor:
        bsz = x_lr.shape[0]
        x_flat = x_lr.reshape(bsz * 2, 2)
        with torch.enable_grad():
            x_in = x_flat.detach().requires_grad_(True)
            energy, grad = self.student.energy_and_grad(x_in, cond_flat)

        with torch.no_grad():
            psi = _ellipse_phase(self.student, x_lr)
            theta = self.phase_table.eval_theta(psi, speed_kph)
            sin_d = torch.sin(theta[:, 0] - theta[:, 1])
            cpl = torch.stack(
                (1.0 + self.cfg.k_cpl * sin_d, 1.0 - self.cfg.k_cpl * sin_d), dim=-1
            ).clamp(0.25, 1.75)

            g_det = grad.detach()
            tangent = g_det @ self.student.skeleton.J_signed.T
            omega = (
                factor_flat
                * self.student.rhythm_net(x_in.detach(), cond_flat)
                * cpl.reshape(bsz * 2, 1)
            )
            damping = self.student.gamma / (
                g_det.square().sum(dim=-1, keepdim=True) + self.student.DAMPING_EPS
            )
            restoring = -damping * (energy.detach() - 1.0) * g_det
            return (omega * tangent + restoring).reshape(bsz, 2, 2)

    @torch.no_grad()
    def step(self, q_tracked_rad: Tensor, vel_cmd: Tensor, dt: float) -> tuple[Tensor, Tensor]:
        q_hk = q_tracked_rad.detach().float()
        cmd = vel_cmd.detach().float()
        bsz = q_hk.shape[0]

        speed_kph, gait_code, _ = self.cmd_to_controls(cmd)
        centers_deg, _ = self.student.prior(speed_kph, gait_code)
        conds, factors = self.student.controls(speed_kph, gait_code)
        cond_flat = conds.unsqueeze(1).expand(bsz, 2, 2).reshape(bsz * 2, 2)
        factor_flat = factors.unsqueeze(1).expand(bsz, 2, 1).reshape(bsz * 2, 1)

        scale_deg = self.student.skeleton.scale_deg
        x0 = (q_hk.reshape(bsz, 2, 2) * self._rad_to_deg - centers_deg.unsqueeze(1)) / scale_deg

        k1 = self._coupled_velocity(x0, speed_kph, cond_flat, factor_flat)
        if self.cfg.integrator == "rk4":
            k2 = self._coupled_velocity(x0 + 0.5 * dt * k1, speed_kph, cond_flat, factor_flat)
            k3 = self._coupled_velocity(x0 + 0.5 * dt * k2, speed_kph, cond_flat, factor_flat)
            k4 = self._coupled_velocity(x0 + dt * k3, speed_kph, cond_flat, factor_flat)
            dx = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        else:
            k2 = self._coupled_velocity(x0 + 0.5 * dt * k1, speed_kph, cond_flat, factor_flat)
            dx = k2

        x1 = x0 + dt * dx
        q_ref_rad = ((centers_deg.unsqueeze(1) + scale_deg * x1) * self._deg_to_rad).reshape(bsz, 4)
        dq_ref_rad = ((scale_deg * dx) * self._deg_to_rad).reshape(bsz, 4)
        return q_ref_rad.to(q_tracked_rad.dtype), dq_ref_rad.to(q_tracked_rad.dtype)
