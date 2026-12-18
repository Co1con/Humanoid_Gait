"""Score-distilled energy-shaped port-Hamiltonian gait dynamics.

States are row vectors x = (q_deg - q_c) / scale_deg. A condition contains
normalized speed and a Walk-to-Run blend. Physical controls use km/h and
frequencies count full RHS strides/s. Deployment does not need the teacher.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ConditionPriorParams:
    """Each row is (hip_deg, knee_deg, Hz), ordered Walk then Run."""

    v_min: float
    v_max: float
    intercepts: tuple[tuple[float, ...], ...]
    slopes: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class EllipseParams:
    """Dimensionless semiaxes, orientation, signed circulation and unit conversion."""

    A: float
    B: float
    theta_rad: float
    rotation_sign: float
    scale_deg: float


class ConditionPrior(nn.Module):
    """Physical prior p(v,g) = (1-g) p_walk(v) + g p_run(v).

    Each p is affine in speed. The fitter sets singleton slopes to zero and
    duplicates the available branch if one gait is absent. Clamping prevents
    extrapolation outside the training range, including the one-speed case.
    """

    def __init__(self, params: ConditionPriorParams) -> None:
        super().__init__()
        self.v_min = params.v_min
        self.v_max = params.v_max
        self.allow_extrapolation = False
        self.register_buffer("intercepts", torch.tensor(params.intercepts, dtype=torch.float32))
        self.register_buffer("slopes", torch.tensor(params.slopes, dtype=torch.float32))

    def controls(
        self,
        speed_kph: Tensor | float,
        gait_code: Tensor | float,
        *,
        clamp_speed: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Broadcast controls on the prior's device; optionally clamp speed to fitted domain."""
        speed = torch.as_tensor(speed_kph, device=self.slopes.device, dtype=self.slopes.dtype)
        gait = torch.as_tensor(gait_code, device=self.slopes.device, dtype=self.slopes.dtype)
        speed, gait = torch.broadcast_tensors(speed, gait)
        if clamp_speed:
            speed = speed.clamp(self.v_min, self.v_max)
        return speed, gait.clamp(0.0, 1.0)

    def cond_vector(self, speed_kph: Tensor | float, gait_code: Tensor | float) -> Tensor:
        """Map scalar or batch-shaped controls to (..., 2), clamping neural input to [0,1]."""
        speed, gait = self.controls(speed_kph, gait_code, clamp_speed=True)
        span = max(self.v_max - self.v_min, 1e-8)
        normalized = (speed - self.v_min) / span
        return torch.stack((normalized, gait), dim=-1)

    def forward(
        self, speed_kph: Tensor | float, gait_code: Tensor | float
    ) -> tuple[Tensor, Tensor]:
        """Return the joint center (..., 2) in degrees and cadence (...) in Hz."""
        speed, gait = self.controls(speed_kph, gait_code, clamp_speed=not self.allow_extrapolation)
        speed = speed.unsqueeze(-1)
        walk = self.intercepts[0] + speed * self.slopes[0]
        run = self.intercepts[1] + speed * self.slopes[1]
        values = walk + gait.unsqueeze(-1) * (run - walk)
        return values[..., :2], values[..., 2].clamp_min(0.20)


class PCAEllipseSkeleton(nn.Module):
    """Quadratic reference H_ell = (x_hat_1/A)^2 + (x_hat_2/B)^2.

    x_hat = x @ R.T is expressed in the principal frame. The elliptical
    radius r = sqrt(H_ell) is one on the reference ellipse. J_signed turns
    a column gradient by +/- pi/2 according to the observed circulation.
    """

    def __init__(
        self,
        params: EllipseParams,
        r_core: float = 0.05,
        r_inner_full: float = 0.16,
        r_far: float = 2.2,
    ) -> None:
        super().__init__()
        if min(params.A, params.B, params.scale_deg) <= 0 or abs(params.rotation_sign) != 1:
            raise ValueError("Expected positive axes and scale, and rotation_sign = +/-1.")
        if not 0 < r_core < r_inner_full < 1.75 or r_far <= 1.75:
            raise ValueError(
                "Gate transitions must satisfy 0 < r_core < r_inner_full < 1.75 < r_far."
            )
        self.r_core = r_core
        self.r_inner_full = r_inner_full
        self.r_far = r_far
        self.scale_deg = params.scale_deg
        self.theta_rad = params.theta_rad
        self.rotation_sign = params.rotation_sign
        cosine = math.cos(params.theta_rad)
        sine = math.sin(params.theta_rad)
        sign = params.rotation_sign
        self.register_buffer("axes", torch.tensor([params.A, params.B], dtype=torch.float32))
        self.register_buffer("R", torch.tensor([[cosine, sine], [-sine, cosine]]))
        self.register_buffer("J_signed", torch.tensor([[0.0, -sign], [sign, 0.0]]))

    def from_unit_circle(self, points: Tensor) -> Tensor:
        """Map circular coordinates to the normalized hip/knee plane."""
        return (points * self.axes) @ self.R

    def hamiltonian(self, x: Tensor) -> Tensor:
        """Return H_ell(x), retaining a singleton energy channel."""
        principal = x @ self.R.T  # (B, 2)
        return (principal / self.axes).square().sum(dim=-1, keepdim=True)  # (B, 1)

    @staticmethod
    def _smooth_step(fraction: Tensor) -> Tensor:
        """Quintic step with zero first and second derivatives at both ends."""
        fraction = fraction.clamp(0.0, 1.0)
        return fraction.pow(3) * (10.0 - 15.0 * fraction + 6.0 * fraction.square())

    def gate_window(self, x: Tensor, quadratic: Tensor | None = None) -> Tensor:
        """Compact C² window: zero in the core and far field, one on [r_inner_full, 1.75].

        Clamping before sqrt keeps the backward pass finite at the origin.
        Outside the support E = H_ell exactly, hence E is radially unbounded.
        """
        if quadratic is None:
            quadratic = self.hamiltonian(x)
        radius = quadratic.clamp_min(1e-12).sqrt()
        inner = self._smooth_step((radius - self.r_core) / (self.r_inner_full - self.r_core))
        outer = self._smooth_step((self.r_far - radius) / (self.r_far - 1.75))
        return inner * outer  # (B, 1)


class DiffusionScoreTeacher(nn.Module):
    """Conditional denoising score matching with additive Gaussian noise.

    Train epsilon_hat(x_clean + sigma * epsilon, log sigma, c) against
    epsilon ~ N(0,I). The corresponding score is -epsilon_hat / sigma.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_blocks: int = 3,
        sigma_min: float = 0.04,
        sigma_max: float = 1.0,
    ) -> None:
        super().__init__()
        if not 0 < sigma_min < sigma_max:
            raise ValueError("Require 0 < sigma_min < sigma_max.")
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.register_buffer("frequencies", torch.logspace(0.0, 2.0, 16))
        self.input_layer = nn.Linear(2 + 2 + 32, hidden_dim)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(num_blocks)
        )
        self.output_layer = nn.Linear(hidden_dim, 2)

    def forward(self, x: Tensor, sigma: Tensor | float, cond: Tensor) -> Tensor:
        """Predict noise for a scalar or one positive noise level per state."""
        sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype)
        log_sigma = sigma.reshape(-1, 1).expand(len(x), 1).log()
        angles = log_sigma * self.frequencies  # (B, 16)
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)  # (B, 32)
        features = torch.cat((x, cond.expand_as(x), embedding), dim=-1)
        hidden = F.silu(self.input_layer(features))
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.output_layer(F.silu(hidden))  # (B, 2)

    def score(self, x: Tensor, sigma: Tensor | float, cond: Tensor) -> Tensor:
        """Estimate grad_x log p_sigma(x | c)."""
        sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype)
        return -self(x, sigma, cond) / sigma.reshape(-1, 1)

    def dsm_loss(self, x_clean: Tensor, cond: Tensor) -> Tensor:
        """Mean squared noise error with log-uniform sigma in [sigma_min, sigma_max]."""
        log_sigma = x_clean.new_empty((len(x_clean), 1))
        log_sigma.uniform_(math.log(self.sigma_min), math.log(self.sigma_max))
        sigma = log_sigma.exp()
        noise = torch.randn_like(x_clean)
        noisy = x_clean + sigma * noise
        return F.mse_loss(self(noisy, sigma, cond), noise)


class EnergyShapedPHSStudent(nn.Module):
    """Autonomous oscillator with learned geometry and positive tangential speed.

    E = H_ell + window * delta_E,  omega = f Z b_phi,
    R(x) = gamma / (||grad E||² + eps) * I,
    dx/dt = omega J_signed grad E - R(x) (E - 1) grad E.

    For constant controls, d(E-1)/dt = -gamma * ||grad E||² / (||grad E||² + eps) * (E-1),
    giving uniform exponential convergence across both steep and shallow walls.
    """

    DAMPING_EPS: float = 0.002

    def __init__(
        self,
        prior: ConditionPrior,
        skeleton: PCAEllipseSkeleton,
        hidden_dim: int = 64,
        gamma: float = 10.0,
        period_table: Tensor | None = None,
    ) -> None:
        super().__init__()
        if gamma <= 0:
            raise ValueError("gamma must be positive.")
        self.prior = prior
        self.skeleton = skeleton
        self.gamma = gamma
        self.energy_layers = nn.ModuleList(
            [
                nn.Linear(4, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Linear(hidden_dim, 1),
            ]
        )
        nn.init.zeros_(self.energy_layers[-1].weight)
        nn.init.zeros_(self.energy_layers[-1].bias)
        self.rhythm_layers = nn.Sequential(
            nn.Linear(4, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1)
        )
        nn.init.zeros_(self.rhythm_layers[-1].weight)
        nn.init.constant_(self.rhythm_layers[-1].bias, math.log(math.expm1(0.9)))
        if period_table is None:
            period_table = torch.empty(0, 3)
        self.register_buffer("period_table", period_table)  # (K, 3): speed, gait, Z

    def _delta_E_raw(self, x: Tensor, cond: Tensor) -> Tensor:
        """Three affine layers with a smooth residual block and zero initial output."""
        features = torch.cat((x, cond), dim=-1)  # (B, 4)
        hidden = F.silu(self.energy_layers[0](features))
        hidden = hidden + F.silu(self.energy_layers[1](hidden))
        return self.energy_layers[2](hidden)  # (B, 1)

    def delta_E_net(self, x: Tensor, cond: Tensor) -> Tensor:
        """Evaluate residual Hamiltonian; use convex Walk/Run homotopy blending when g in (0, 1)."""
        cond_full = cond.expand_as(x)  # (B, 2): [v_norm, g]
        g = cond_full[:, 1:2]
        if bool(torch.all((g == 0.0) | (g == 1.0))):
            return self._delta_E_raw(x, cond_full)
        cond_walk = torch.cat((cond_full[:, 0:1], torch.zeros_like(g)), dim=-1)
        cond_run = torch.cat((cond_full[:, 0:1], torch.ones_like(g)), dim=-1)
        return (1.0 - g) * self._delta_E_raw(x, cond_walk) + g * self._delta_E_raw(x, cond_run)

    def energy(self, x: Tensor, cond: Tensor) -> Tensor:
        """Evaluate the scalar shaped Hamiltonian, E(x,c)."""
        quadratic = self.skeleton.hamiltonian(x)
        window = self.skeleton.gate_window(x, quadratic)
        return quadratic + window * self.delta_E_net(x, cond)  # (B, 1)

    def energy_and_grad(
        self,
        x: Tensor,
        cond: Tensor,
        create_graph: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return E and its spatial gradient, including inside a no_grad rollout.

        Each output depends only on its own row, so differentiating the sum
        yields all per-state gradients. Stage 2A needs the mixed derivatives
        with respect to network parameters; deployment discards the graph.
        """
        with torch.enable_grad():
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            energy = self.energy(x, cond)  # (B, 1)
            (gradient,) = torch.autograd.grad(energy.sum(), x, create_graph=create_graph)
        if not create_graph:
            energy = energy.detach()
        return energy, gradient  # (B, 1), (B, 2)

    def _rhythm_raw(self, x: Tensor, cond: Tensor) -> Tensor:
        features = torch.cat((x, cond), dim=-1)
        return 0.1 + F.softplus(self.rhythm_layers(features))  # (B, 1)

    def rhythm_net(self, x: Tensor, cond: Tensor) -> Tensor:
        """Return positive within-stride modulation with convex walk/run blending."""
        cond_full = cond.expand_as(x)
        g = cond_full[:, 1:2]
        if bool(torch.all((g == 0.0) | (g == 1.0))):
            return self._rhythm_raw(x, cond_full)
        cond_walk = torch.cat((cond_full[:, 0:1], torch.zeros_like(g)), dim=-1)
        cond_run = torch.cat((cond_full[:, 0:1], torch.ones_like(g)), dim=-1)
        return (1.0 - g) * self._rhythm_raw(x, cond_walk) + g * self._rhythm_raw(x, cond_run)

    @torch.no_grad()
    def _contour_integral(self, cond: Tensor, resolution: int) -> Tensor:
        """March E=1 in the PCA frame, project vertices, then integrate in x.

        Marching squares allows multiple intersections of a ray with the Run
        notch. Beyond r_far the energy is quadratic, so this box contains
        the entire unit level. Contour extraction is offline, never in RK4.
        """
        import contourpy
        import numpy as np

        extent = self.skeleton.r_far
        axis = torch.linspace(-extent, extent, resolution, device=cond.device, dtype=cond.dtype)
        vertical, horizontal = torch.meshgrid(axis, axis, indexing="ij")
        grid = torch.stack((horizontal, vertical), dim=-1).reshape(-1, 2)
        values = []
        for points in grid.split(16384):
            states = self.skeleton.from_unit_circle(points)
            values.append(self.energy(states, cond.expand_as(states)))
        field = torch.cat(values).reshape(resolution, resolution).cpu().numpy()
        coords = axis.cpu().numpy()
        curves = contourpy.contour_generator(
            x=coords, y=coords, z=field, line_type="Separate"
        ).lines(1.0)
        if len(curves) != 1 or not np.allclose(curves[0][0], curves[0][-1]):
            raise ValueError(f"Expected one closed E=1 contour, found {len(curves)} components.")

        vertices = self.skeleton.from_unit_circle(cond.new_tensor(curves[0][:-1]))
        conditions = cond.expand_as(vertices)
        for _ in range(8):
            energy, gradient = self.energy_and_grad(vertices, conditions)
            norm_sq = gradient.square().sum(dim=-1, keepdim=True)
            step = (energy - 1.0) * gradient / norm_sq.clamp_min(1e-6)
            step_norm = step.norm(dim=-1, keepdim=True)
            step = step * (0.08 / step_norm.clamp_min(0.08))
            vertices = vertices - step

        energy, gradient = self.energy_and_grad(vertices, conditions)
        magnitude = gradient.norm(dim=-1)
        if magnitude.min() < 1e-5 or (energy - 1.0).abs().max() > 5e-3:
            raise ValueError(
                f"Could not resolve a regular E=1 contour "
                f"(min |grad|={magnitude.min().item():.2e}, max "
                f"|E-1|={(energy - 1.0).abs().max().item():.2e})."
            )
        rhythm = self.rhythm_net(vertices, conditions).squeeze(-1)
        integrand = 1.0 / (rhythm * magnitude)
        length = (vertices.roll(-1, dims=0) - vertices).norm(dim=-1)
        return (length * (integrand + integrand.roll(-1)) * 0.5).sum()

    @torch.no_grad()
    def calibrate_period_normalization(self, speeds: Tensor, gaits: Tensor) -> Tensor:
        """Store Z(c) = integral ds / (b_phi ||grad E||) for each supplied knot.

        The period is Z/(f Z) = 1/f. Require successive grid refinements to
        agree within 0.1%; actual RK4 cadence is measured independently.
        """
        speeds = torch.as_tensor(
            speeds, device=self.skeleton.axes.device, dtype=self.skeleton.axes.dtype
        )
        gaits = torch.as_tensor(gaits, device=speeds.device, dtype=speeds.dtype)
        if speeds.ndim != 1 or not len(speeds) or speeds.shape != gaits.shape:
            raise ValueError("Supply equally sized, nonempty vectors of speeds and gaits.")
        order = speeds.argsort()
        speeds, gaits = speeds[order], gaits[order]
        if not torch.isfinite(speeds).all() or (speeds.diff() <= 0).any():
            raise ValueError("Expected distinct, finite speeds.")
        if (speeds < self.prior.v_min).any() or (speeds > self.prior.v_max).any():
            raise ValueError("Calibration speeds must be in the training range.")
        if not ((gaits == 0) | (gaits == 1)).all():
            raise ValueError("Expected binary gait labels at observed speeds.")
        factors = []
        for cond in self.prior.cond_vector(speeds, gaits):
            previous = self._contour_integral(cond, 513)
            for resolution in (1025, 2049):
                refined = self._contour_integral(cond, resolution)
                if torch.isclose(refined, previous, rtol=0.002, atol=0.0) and torch.isfinite(
                    refined
                ):
                    break
                previous = refined
            else:
                raise ValueError(
                    "Period quadrature did not converge; check the learned energy landscape."
                )
            factors.append(refined)
        self.period_table = torch.stack((speeds, gaits, torch.stack(factors)), dim=-1)
        return self.period_table

    def _interpolate_branch(self, speed_kph: Tensor, gait: int) -> Tensor:
        """Bracket every query using a fixed-size mask, without CUDA boolean indexing.

        Use the other branch if this gait was absent. Beyond the first or
        last knot, collapse both interpolation endpoints onto the nearer knot.
        """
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
        """Interpolate Z within each gait and blend branches for transitions.

        The initial ellipse with b=1 has Z=pi*A*B. After calibration, exact
        quadrature values apply at the knots; intermediate Z is interpolated.
        """
        speed, gait = self.prior.controls(speed_kph, gait_code)
        if len(self.period_table) == 0:
            return torch.ones_like(speed) * math.pi * self.skeleton.axes.prod()
        walk = self._interpolate_branch(speed, gait=0)
        run = self._interpolate_branch(speed, gait=1)
        return torch.lerp(walk, run, gait)

    def _controls(self, speed_kph: Tensor, gait_code: Tensor) -> tuple[Tensor, Tensor]:
        """Precompute neural conditions and f Z before stepping the ODE."""
        cond = self.prior.cond_vector(speed_kph, gait_code)
        _, frequency = self.prior(speed_kph, gait_code)
        factor = self.period_normalization(speed_kph, gait_code)
        return cond, (frequency * factor).unsqueeze(-1)

    def _velocity(self, x: Tensor, cond: Tensor, cadence_factor: Tensor) -> Tensor:
        energy, gradient = self.energy_and_grad(x, cond, create_graph=torch.is_grad_enabled())
        tangent = gradient @ self.skeleton.J_signed.T  # (B, 2)
        omega = cadence_factor * self.rhythm_net(x, cond)  # (B, 1)
        grad_norm_sq = gradient.square().sum(dim=-1, keepdim=True)  # (B, 1)
        damping = self.gamma / (
            grad_norm_sq + self.DAMPING_EPS
        )  # R(x) = gamma / (||grad E||^2 + eps)
        restoring = -damping * (energy - 1.0) * gradient
        return omega * tangent + restoring  # (B, 2)

    def forward(self, x: Tensor, speed_kph: Tensor, gait_code: Tensor) -> Tensor:
        """Evaluate dx/dt at (B, 2) states given (B,) physical controls."""
        return self._velocity(x, *self._controls(speed_kph, gait_code))

    def _rk4(
        self,
        x: Tensor,
        dt: float,
        start: tuple[Tensor, Tensor],
        middle: tuple[Tensor, Tensor],
        end: tuple[Tensor, Tensor],
    ) -> Tensor:
        first = self._velocity(x, *start)
        second = self._velocity(x + 0.5 * dt * first, *middle)
        third = self._velocity(x + 0.5 * dt * second, *middle)
        fourth = self._velocity(x + dt * third, *end)
        return x + (dt / 6.0) * (first + 2.0 * second + 2.0 * third + fourth)

    @torch.no_grad()
    def step_rk4(self, x: Tensor, speed_kph: Tensor, gait_code: Tensor, dt: float) -> Tensor:
        """Advance a batch by dt seconds with constant controls."""
        controls = self._controls(speed_kph, gait_code)
        return self._rk4(x, dt, controls, controls, controls)

    @torch.no_grad()
    def rollout_constant_batch(
        self,
        x0: Tensor,
        speeds: Tensor,
        gaits: Tensor,
        dt: float,
        steps: int,
    ) -> Tensor:
        """Integrate all conditions/initial states together; return (steps+1, B, 2)."""
        controls = self._controls(speeds, gaits)
        states = [x0]
        for _ in range(steps):
            states.append(self._rk4(states[-1], dt, controls, controls, controls))
        return torch.stack(states)

    @torch.no_grad()
    def rollout_schedule(self, x0: Tensor, speeds: Tensor, gaits: Tensor, dt: float) -> Tensor:
        """Integrate normalized x with linearly interpolated controls at RK4 substeps.

        Use (T,) controls for one or several initial states, or (T,B) for
        independent commands. Return (T,2) for x0=(2,) or (T,B,2) for
        x0=(B,2). Recover q(t) = q_c(t) + scale_deg * x(t).
        Controls, including midpoint normalization, are prepared on device.
        """
        if speeds.shape != gaits.shape or speeds.ndim not in (1, 2) or not len(speeds):
            raise ValueError("Schedules must have matching nonempty (T,) or (T,B) shapes.")
        if x0.ndim not in (1, 2) or x0.shape[-1] != 2:
            raise ValueError("Initial states must have shape (2,) or (B,2).")
        if speeds.ndim == 1:
            speeds, gaits = speeds[:, None], gaits[:, None]
        if speeds.shape[1] not in (1, x0.numel() // 2):
            raise ValueError("Provide one shared command or one command per initial state.")
        cond, factor = self._controls(speeds, gaits)
        mid_speed = 0.5 * (speeds[1:] + speeds[:-1])
        mid_gait = 0.5 * (gaits[1:] + gaits[:-1])
        mid_cond, mid_factor = self._controls(mid_speed, mid_gait)
        states = [x0.reshape(-1, 2)]
        for index in range(len(speeds) - 1):
            start = (cond[index], factor[index])
            middle = (mid_cond[index], mid_factor[index])
            end = (cond[index + 1], factor[index + 1])
            states.append(self._rk4(states[-1], dt, start, middle, end))
        trajectory = torch.stack(states)
        return trajectory[:, 0] if x0.ndim == 1 else trajectory
