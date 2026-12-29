"""Standalone bilateral SD-EPHS oscillator for sagittal gait references."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base import BaseGaitPlanner, BaseGaitPlannerCfg, configclass


@configclass
class SDEPHSPlannerCfg(BaseGaitPlannerCfg):
    """Bilateral oscillator settings. Joint offsets are in robot-frame radians."""

    checkpoint_path: str = "outputs/modeling/sd_ephs/flat_all_speed_w2r/student_checkpoint.pt"
    num_envs: int | None = None
    k_cpl: float = 0.35
    joint_signs: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    hip_offset: float = 0.0
    knee_offset: float = 0.0

    def build(self, device: str) -> SDEPHSPlanner:
        return SDEPHSPlanner(self, device)


def _resolve_checkpoint(path: str) -> Path:
    checkpoint = Path(path)
    if checkpoint.is_file():
        return checkpoint
    if not checkpoint.is_absolute():
        for parent in Path(__file__).resolve().parents:
            candidate = parent / checkpoint
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"SD-EPHS student checkpoint {path!r} not found (cwd={Path.cwd()}, module={__file__}).")


def _speed_and_gait(vx: Tensor) -> tuple[Tensor, Tensor]:
    """Convert m/s to km/h and blend walking into running from 5 to 6 km/h."""
    v_kph = vx * 3.6
    gait = (v_kph - 5.0).clamp(0.0, 1.0)
    return v_kph, gait


def _smooth_step(t: Tensor) -> Tensor:
    t = t.clamp(0, 1)
    return t.pow(3) * (10.0 - 15.0 * t + 6.0 * t.square())


class _PHSStudent(nn.Module):
    """Frozen energy-shaped port-Hamiltonian student in normalized joint coordinates."""

    DAMPING_EPS = 0.002

    def __init__(self, path: Path) -> None:
        super().__init__()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("version") != 1 or checkpoint.get("stage") != "student":
            raise ValueError(f"Incompatible SD-EPHS student checkpoint: {path}")
        metadata = checkpoint["metadata"]
        args = checkpoint["model_args"]
        state = checkpoint["state_dict"]
        self.v_min = metadata["prior"]["v_min"]
        self.v_max = metadata["prior"]["v_max"]
        self.scale_deg = metadata["ellipse"]["scale_deg"]
        self.rotation_sign = metadata["ellipse"]["rotation_sign"]
        self.gamma = args.get("gamma", 10.0)
        hidden = args.get("hidden_dim", 64)

        # Preserve the nested buffer names and shapes used during training.
        self.prior = nn.Module()
        self.prior.register_buffer("intercepts", torch.empty(2, 3))
        self.prior.register_buffer("slopes", torch.empty(2, 3))
        self.skeleton = nn.Module()
        self.skeleton.register_buffer("axes", torch.empty(2))
        self.skeleton.register_buffer("R", torch.empty(2, 2))
        self.skeleton.register_buffer("J_signed", torch.empty(2, 2))
        self.register_buffer("period_table", torch.empty(len(state["period_table"]), 3))
        self.energy_layers = nn.ModuleList([nn.Linear(4, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)])
        self.rhythm_layers = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.load_state_dict(state, strict=True)
        self.eval().requires_grad_(False)

    def _branch_period(self, speed: Tensor, branch: int) -> Tensor:
        """Interpolate Z between adjacent knots, holding endpoint values outside the branch."""
        knots, labels, z = self.period_table.unbind(-1)
        available = labels == branch
        available = available | ~available.any()
        gap = speed.unsqueeze(-1) - knots
        lower, left = gap.masked_fill((gap < 0) | ~available, torch.inf).min(-1)
        upper, right = (-gap).masked_fill((gap > 0) | ~available, torch.inf).min(-1)
        left = torch.where(lower.isinf(), right, left)
        right = torch.where(upper.isinf(), left, right)
        span = (knots[right] - knots[left]).clamp_min(1e-8)
        return torch.lerp(z[left], z[right], ((speed - knots[left]) / span).clamp(0, 1))

    def controls(self, speed: Tensor, gait: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return neural conditions, centers in degrees, cadence in Hz and f Z."""
        speed_nn = speed.clamp(self.v_min, self.v_max)
        normalized = (speed_nn - self.v_min) / max(self.v_max - self.v_min, 1e-8)
        conds = torch.stack((normalized, gait), -1)
        speed_prior = speed.clamp(1.5, 9.5)
        walk, run = (
            self.prior.intercepts + speed_prior[:, None, None] * self.prior.slopes
        ).unbind(1)
        values = walk + gait[:, None] * (run - walk)
        freq = values[:, 2].clamp_min(0.20)
        if len(self.period_table):
            z = torch.lerp(
                self._branch_period(speed_nn, 0), self._branch_period(speed_nn, 1), gait
            )
        else:
            z = math.pi * self.skeleton.axes.prod()
        return conds, values[:, :2], freq, (freq * z)[:, None]

    def phase(self, x: Tensor) -> Tensor:
        """Signed geometric phase increasing in the direction of circulation."""
        u, v = ((x @ self.skeleton.R.T) / self.skeleton.axes).unbind(-1)
        return self.rotation_sign * torch.atan2(v, u)

    @staticmethod
    def _blend(x: Tensor, conds: Tensor, network: Callable[[Tensor], Tensor]) -> Tensor:
        """Blend endpoint predictions without synchronizing the device to inspect gaits."""
        speed, gait = conds.expand_as(x).split(1, dim=-1)
        walk = torch.cat((x, speed, torch.zeros_like(gait)), -1)
        run = torch.cat((x, speed, torch.ones_like(gait)), -1)
        return (1.0 - gait) * network(walk) + gait * network(run)

    def _residual(self, features: Tensor) -> Tensor:
        hidden = F.silu(self.energy_layers[0](features))
        hidden = hidden + F.silu(self.energy_layers[1](hidden))
        return self.energy_layers[2](hidden)

    def _rhythm(self, features: Tensor) -> Tensor:
        return 0.1 + F.softplus(self.rhythm_layers(features))

    def energy(self, x: Tensor, conds: Tensor) -> Tensor:
        """Evaluate the gated residual Hamiltonian with convex Walk/Run blending."""
        quadratic = ((x @ self.skeleton.R.T) / self.skeleton.axes).square().sum(-1, keepdim=True)
        radius = quadratic.clamp_min(1e-12).sqrt()
        window = _smooth_step((radius - 0.05) / (0.16 - 0.05)) * _smooth_step((2.2 - radius) / (2.2 - 1.75))
        return quadratic + window * self._blend(x, conds, self._residual)

    def energy_and_grad(self, x: Tensor, conds: Tensor) -> tuple[Tensor, Tensor]:
        """Differentiate only the state, even for inference tensors from rollouts."""
        with torch.inference_mode(False), torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)
            conds = conds.detach().clone()
            energy = self.energy(x, conds)
            (gradient,) = torch.autograd.grad(energy.sum(), x, create_graph=False)
        return energy.detach(), gradient

    def velocity(self, x: Tensor, conds: Tensor, factor: Tensor, coupling: Tensor | float = 1.0) -> Tensor:
        """Scale only the tangential velocity by the bilateral coupling."""
        energy, gradient = self.energy_and_grad(x, conds)
        rhythm = self._blend(x, conds, self._rhythm)
        omega = factor * rhythm * coupling
        damping = self.gamma / (gradient.square().sum(-1, keepdim=True) + self.DAMPING_EPS)
        return omega * (gradient @ self.skeleton.J_signed.T) - damping * (energy - 1.0) * gradient


def _rk4(x: Tensor, dt: float, velocity: Callable[[Tensor], Tensor]) -> Tensor:
    k1 = velocity(x)
    k2 = velocity(x + 0.5 * dt * k1)
    k3 = velocity(x + 0.5 * dt * k2)
    k4 = velocity(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class _IsochronousPhaseTable(nn.Module):
    """Time-uniform phase and anti-phase reset states along the speed curriculum."""

    def __init__(self, tables: Tensor, starts: Tensor) -> None:
        super().__init__()
        self.register_buffer("tables", tables, persistent=False)
        self.register_buffer("starts", starts, persistent=False)

    @classmethod
    def build(cls, student: _PHSStudent, n_bins: int = 512, n_keyframes: int = 41) -> _IsochronousPhaseTable:
        """Calibrate one complete uncoupled cycle per speed at 480 Hz."""
        with torch.inference_mode(False), torch.enable_grad():
            speed = torch.linspace(3.0, 8.0, n_keyframes, device=student.period_table.device)
            conds, _, freq, factor = student.controls(speed, (speed - 5.0).clamp(0, 1))
            dt = 1.0 / 480.0

            def velocity(x: Tensor) -> Tensor:
                return student.velocity(x, conds, factor)

            skeleton = student.skeleton
            x = (speed.new_tensor([1.0, 0.0]) * skeleton.axes @ skeleton.R).expand(n_keyframes, 2)
            for _ in range(round(1.5 / dt)):
                x = _rk4(x, dt, velocity)

            steps = math.ceil(1.35 / (freq.min().item() * dt)) + 10
            history = [x]
            for _ in range(steps - 1):
                history.append(_rk4(history[-1], dt, velocity))
            orbit = torch.stack(history, dim=1)
            psi = student.phase(orbit)

            # Unwrap signed angles and suppress local reversals before inverting phase.
            delta = (psi.diff() + math.pi).remainder(math.tau) - math.pi
            psi = torch.cat((psi[:, :1], psi[:, :1] + delta.cumsum(1)), dim=1).cummax(1).values
            start = psi[:, :1]

            def time_at(query: Tensor) -> Tensor:
                right = torch.searchsorted(psi, query).clamp(1, steps - 1)
                low = psi.gather(1, right - 1)
                high = psi.gather(1, right)
                return right - 1 + ((query - low) / (high - low).clamp_min(1e-8)).clamp(0, 1)

            # Interpolate the exact period in sample units and anchor theta(psi=0) at zero.
            period = time_at(start + math.tau)
            grid = torch.arange(n_bins, device=speed.device) * (math.tau / n_bins)
            times = time_at(start + (grid - start).remainder(math.tau))
            theta = ((times - times[:, :1]) / period).remainder(1.0) * math.tau
            tables = torch.cat((theta.cummax(1).values, torch.full_like(period, math.tau)), dim=1)

            # Only the states at theta = 0 and pi are needed for resets.
            sample = (times[:, :1] + period * speed.new_tensor([0.0, 0.5])).remainder(period)
            index = sample.long()
            rows = torch.arange(n_keyframes, device=speed.device)[:, None]
            starts = torch.lerp(orbit[rows, index], orbit[rows, index + 1], (sample - index).unsqueeze(-1))
            return cls(tables, starts)

    def bracket(self, speed: Tensor) -> tuple[Tensor, Tensor]:
        """Find adjacent keyframes and the interpolation fraction for each environment."""
        pos = (speed.clamp(3.0, 8.0) - 3.0) * ((len(self.tables) - 1) / 5.0)
        row = pos.long().clamp(0, len(self.tables) - 2)
        return row, (pos - row).clamp(0.0, 1.0)

    def evaluate(self, psi: Tensor, row: Tensor, weight: Tensor) -> Tensor:
        """Interpolate theta in geometric phase and speed without expanding whole tables."""
        bins = self.tables.shape[1] - 1
        pos = psi.remainder(math.tau) * (bins / math.tau)
        col = pos.long().clamp(0, bins - 1)
        row = row[:, None]
        lower = torch.lerp(self.tables[row, col], self.tables[row, col + 1], pos - col)
        upper = torch.lerp(self.tables[row + 1, col], self.tables[row + 1, col + 1], pos - col)
        return torch.lerp(lower, upper, weight[:, None])


class SDEPHSPlanner(BaseGaitPlanner):
    """Batched left/right oscillators with tangential anti-phase coupling."""

    @torch.inference_mode(False)
    def __init__(self, cfg: SDEPHSPlannerCfg, device: str, num_envs: int | None = None) -> None:
        super().__init__()
        self.k_cpl = cfg.k_cpl
        self.student = _PHSStudent(_resolve_checkpoint(cfg.checkpoint_path))
        self.phase_table = _IsochronousPhaseTable.build(self.student)
        self.register_buffer("joint_signs", torch.tensor(cfg.joint_signs))
        self.register_buffer("offsets", torch.tensor([cfg.hip_offset, cfg.knee_offset] * 2))
        self.register_buffer("_state", None, persistent=False)
        self.register_buffer("_initial", None, persistent=False)
        self.register_buffer("_center", None, persistent=False)
        self.register_buffer("_pending", None, persistent=False)
        self.num_envs = cfg.num_envs if num_envs is None else num_envs
        if self.num_envs is not None:
            self._initialize(self.num_envs)
        self.to(device)

    @torch.inference_mode(False)
    def _initialize(self, num_envs: int) -> None:
        """Allocate ordinary buffers so reset can also run outside inference mode."""
        if num_envs <= 0:
            raise ValueError("num_envs must be positive.")
        self.num_envs = num_envs
        self._state = self.student.period_table.new_zeros((num_envs, 2, 2))
        self._initial = torch.zeros_like(self._state)
        self._center = self._state.new_zeros((num_envs, 2))
        self._pending = torch.ones(num_envs, device=self._state.device, dtype=torch.bool)

    def reset(self, env_ids: Tensor) -> None:
        """Defer orbit selection until the first command of the new episode."""
        if self._pending is not None:
            self._pending[env_ids] = True

    def current_reference(self, env_ids: torch.Tensor) -> torch.Tensor | None:
        """Use the last command's orbit start for pending resets without advancing phase."""
        if self._state is None:
            return None
        state = torch.where(self._pending[env_ids, None, None], self._initial[env_ids], self._state[env_ids])
        degrees = self._center[env_ids, None] + self.student.scale_deg * state
        return torch.deg2rad(degrees.flatten(1)) * self.joint_signs + self.offsets

    @torch.no_grad()
    def step(self, lin_vel_x: Tensor, ang_vel_z: Tensor, dt: float) -> Tensor:
        """Advance both legs under constant commands. Sagittal motion ignores yaw."""
        if lin_vel_x.ndim != 1 or ang_vel_z.shape != lin_vel_x.shape:
            raise ValueError("Expected matching (num_envs,) forward and yaw command tensors.")
        if self.num_envs is None:
            self._initialize(len(lin_vel_x))
        if len(lin_vel_x) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} commands, got {len(lin_vel_x)}.")

        speed, gait = _speed_and_gait(lin_vel_x.to(self._state))
        conds, center, _, factor = self.student.controls(speed, gait)
        row, weight = self.phase_table.bracket(speed)
        starts = self.phase_table.starts
        initial = torch.lerp(starts[row], starts[row + 1], weight[:, None, None])
        self._initial = initial
        self._center = center
        state = torch.where(self._pending[:, None, None], initial, self._state)

        def velocity(x: Tensor) -> Tensor:
            theta = self.phase_table.evaluate(self.student.phase(x), row, weight)
            correction = self.k_cpl * torch.sin(theta[:, 0] - theta[:, 1])
            coupling = torch.stack((1.0 + correction, 1.0 - correction), dim=1).clamp(0.25, 1.75)
            return self.student.velocity(x, conds[:, None], factor[:, None], coupling.unsqueeze(-1))

        self._state.copy_(_rk4(state, dt, velocity))
        self._pending.zero_()
        degrees = center[:, None] + self.student.scale_deg * self._state
        return torch.deg2rad(degrees.flatten(1)) * self.joint_signs + self.offsets
