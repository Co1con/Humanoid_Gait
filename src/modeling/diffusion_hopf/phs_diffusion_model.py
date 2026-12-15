"""Standalone PHS-SGVF (Port-Hamiltonian Score-Guided Vector Field) model.

Combines:
1. ConditionPrior: smooth linear condition mapping (speed_kph, gait_code) -> (q_c, freq_hz)
   for clean Walk->Run phase-center shift and reliable low-speed extrapolation.
2. SharedPHSSkeleton: centered Port-Hamiltonian elliptical oscillator with soft-margin
   deadzone damping (far-field stability guardrail while yielding near-field shaping
   to the learned diffusion score field).
3. ConditionalScoreNet: multi-scale Denoising Score Matching (DSM) network inspired by
   SGVF (Chen et al., ICRA) & Song et al. (ICLR 2021), learning the data-driven normal
   attraction field toward the 12-subject hip-knee gait manifold.
4. ConditionalTangentNet: conditional residual velocity/tangent shaping network trained
   with real angular velocity supervision + SGVF orthogonality regularization.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import GaitMetadata


class ConditionPrior(nn.Module):
    """Differentiable/vectorized condition prior for center q_c(v, g) and freq f(v, g)."""

    def __init__(self, metadata: GaitMetadata):
        super().__init__()
        p = metadata.prior
        self.register_buffer("walk_hip_slope", torch.tensor(p.walk_hip.slope, dtype=torch.float32))
        self.register_buffer("walk_hip_inter", torch.tensor(p.walk_hip.intercept, dtype=torch.float32))
        self.register_buffer("walk_knee_slope", torch.tensor(p.walk_knee.slope, dtype=torch.float32))
        self.register_buffer("walk_knee_inter", torch.tensor(p.walk_knee.intercept, dtype=torch.float32))
        self.register_buffer("walk_freq_slope", torch.tensor(p.walk_freq.slope, dtype=torch.float32))
        self.register_buffer("walk_freq_inter", torch.tensor(p.walk_freq.intercept, dtype=torch.float32))

        self.register_buffer("run_hip_slope", torch.tensor(p.run_hip.slope, dtype=torch.float32))
        self.register_buffer("run_hip_inter", torch.tensor(p.run_hip.intercept, dtype=torch.float32))
        self.register_buffer("run_knee_slope", torch.tensor(p.run_knee.slope, dtype=torch.float32))
        self.register_buffer("run_knee_inter", torch.tensor(p.run_knee.intercept, dtype=torch.float32))
        self.register_buffer("run_freq_slope", torch.tensor(p.run_freq.slope, dtype=torch.float32))
        self.register_buffer("run_freq_inter", torch.tensor(p.run_freq.intercept, dtype=torch.float32))

        self.register_buffer("min_freq_hz", torch.tensor(p.min_freq_hz, dtype=torch.float32))
        self.register_buffer("scale_deg", torch.tensor(metadata.scale_deg, dtype=torch.float32))
        self.register_buffer("speed_mean", torch.tensor(metadata.speed_mean, dtype=torch.float32))
        self.register_buffer("speed_std", torch.tensor(metadata.speed_std, dtype=torch.float32))

    def center_deg(self, speed_kph: torch.Tensor, gait_code: torch.Tensor) -> torch.Tensor:
        """Return condition center q_c(v, g) in degrees, shape (..., 2)."""
        g = torch.clamp(gait_code, 0.0, 1.0)
        hip_w = self.walk_hip_slope * speed_kph + self.walk_hip_inter
        knee_w = self.walk_knee_slope * speed_kph + self.walk_knee_inter
        hip_r = self.run_hip_slope * speed_kph + self.run_hip_inter
        knee_r = self.run_knee_slope * speed_kph + self.run_knee_inter
        hip = (1.0 - g) * hip_w + g * hip_r
        knee = (1.0 - g) * knee_w + g * knee_r
        return torch.cat([hip, knee], dim=-1)

    def freq_hz(self, speed_kph: torch.Tensor, gait_code: torch.Tensor) -> torch.Tensor:
        """Return condition baseline gait frequency f(v, g) in Hz, shape (..., 1)."""
        g = torch.clamp(gait_code, 0.0, 1.0)
        fw = self.walk_freq_slope * speed_kph + self.walk_freq_inter
        fr = self.run_freq_slope * speed_kph + self.run_freq_inter
        freq = (1.0 - g) * fw + g * fr
        return torch.clamp(freq, min=float(self.min_freq_hz.item()))

    def cond_vector(self, speed_kph: torch.Tensor, gait_code: torch.Tensor) -> torch.Tensor:
        """Return normalized condition vector [v_norm, gait_code], shape (..., 2)."""
        v_norm = (speed_kph - self.speed_mean) / self.speed_std
        return torch.cat([v_norm, gait_code], dim=-1)


class SharedPHSSkeleton(nn.Module):
    """Centered shared Port-Hamiltonian elliptical oscillator with soft-margin damping.

    In normalized centered coordinates q_tilde = (q - q_c(v, g)) / scale_deg:
      hat_q = R(theta) q_tilde
      e_f^2 = hat_q1^2 / A^2 + hat_q2^2 / B^2
      H(q_tilde) = 0.5 * e_f^2
      grad_H = R^T diag(1/A^2, 1/B^2) R q_tilde

    The skeleton vector field is:
      v_phs = omega(v, g) * (J_signed - R_src(e_f^2)) grad_H
    where:
      - omega(v, g) = 2 * pi * A * B * freq_hz(v, g) matches the physical gait frequency
      - R_src uses a smooth soft-margin deadzone over [r_min^2, r_max^2] so that near
        the gait manifold the skeleton yields radial control to the Diffusion Score field,
        while strongly stabilizing far-field states and preventing origin collapse.
    """

    def __init__(
        self,
        A: float,
        B: float,
        theta_rad: float,
        rotation_sign: float = 1.0,
        gamma: float = 0.35,
        r_min: float = 0.65,
        r_max: float = 1.35,
        band_beta: float = 6.0,
    ):
        super().__init__()
        self.register_buffer("A", torch.tensor(float(A), dtype=torch.float32))
        self.register_buffer("B", torch.tensor(float(B), dtype=torch.float32))
        self.register_buffer("theta", torch.tensor(float(theta_rad), dtype=torch.float32))
        self.register_buffer("rotation_sign", torch.tensor(float(rotation_sign), dtype=torch.float32))
        self.register_buffer("gamma", torch.tensor(float(gamma), dtype=torch.float32))
        self.register_buffer("r_min_sq", torch.tensor(float(r_min) ** 2, dtype=torch.float32))
        self.register_buffer("r_max_sq", torch.tensor(float(r_max) ** 2, dtype=torch.float32))
        self.register_buffer("band_beta", torch.tensor(float(band_beta), dtype=torch.float32))

        c = math.cos(theta_rad)
        s = math.sin(theta_rad)
        self.register_buffer("R", torch.tensor([[c, s], [-s, c]], dtype=torch.float32))
        self.register_buffer("R_T", torch.tensor([[c, -s], [s, c]], dtype=torch.float32))
        self.register_buffer(
            "J_signed",
            torch.tensor([[0.0, -rotation_sign], [rotation_sign, 0.0]], dtype=torch.float32),
        )
        # M = diag(A^2, B^2) cancels Lambda = diag(1/A^2, 1/B^2) to give isotropic radial Hopf damping
        self.register_buffer(
            "M",
            torch.diag(torch.tensor([float(A) ** 2, float(B) ** 2], dtype=torch.float32)),
        )
        self.register_buffer("base_omega_factor", torch.tensor(2.0 * math.pi * A * B, dtype=torch.float32))

    def compute_hamiltonian(self, q_tilde: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hat_q = torch.matmul(q_tilde, self.R.T)
        e_f_sq = (hat_q[..., 0] ** 2) / (self.A**2) + (hat_q[..., 1] ** 2) / (self.B**2)
        return 0.5 * e_f_sq, e_f_sq

    def compute_gradient_H(self, q_tilde: torch.Tensor) -> torch.Tensor:
        hat_q = torch.matmul(q_tilde, self.R.T)
        grad_hat = torch.stack(
            [hat_q[..., 0] / (self.A**2), hat_q[..., 1] / (self.B**2)],
            dim=-1,
        )
        return torch.matmul(grad_hat, self.R)

    def compute_damping_R(self, e_f_sq: torch.Tensor) -> torch.Tensor:
        """Soft-margin deadzone damping matrix R_src(e_f^2), shape (B, 2, 2)."""
        rotated_M = self.R_T @ self.M @ self.R
        # Soft deadzone: ~0 inside [r_min^2, r_max^2], positive outside, negative near origin
        over = F.softplus(self.band_beta * (e_f_sq - self.r_max_sq)) / self.band_beta
        under = F.softplus(self.band_beta * (self.r_min_sq - e_f_sq)) / self.band_beta
        coeff = torch.clamp(self.gamma * (over - under), -12.0, 12.0)
        return coeff.view(-1, 1, 1) * rotated_M.view(1, 2, 2)

    def forward(
        self,
        q_tilde: torch.Tensor,
        freq_hz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (tangential_flow, radial_guardrail_flow), each shape (B, 2)."""
        _, e_f_sq = self.compute_hamiltonian(q_tilde)
        grad_H = self.compute_gradient_H(q_tilde)
        omega = self.base_omega_factor * freq_hz  # (B, 1)

        tangent = omega * torch.matmul(grad_H, self.J_signed.T)
        R_src = self.compute_damping_R(e_f_sq)
        radial = -omega * torch.bmm(R_src, grad_H.unsqueeze(-1)).squeeze(-1)
        return tangent, radial


class _ResMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(x)))


class _LogSigmaEmbedding(nn.Module):
    """Sinusoidal embedding for continuous noise scale log(sigma)."""

    def __init__(self, embed_dim: int = 32):
        super().__init__()
        half = embed_dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), half))
        self.register_buffer("freqs", freqs)

    def forward(self, log_sigma: torch.Tensor) -> torch.Tensor:
        args = log_sigma * self.freqs.view(1, -1)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ConditionalScoreNet(nn.Module):
    """Multi-scale conditional Denoising Score Matching network s_theta(q_tilde, sigma | c).

    Predicts standardized noise epsilon_theta so that:
      score(q_tilde, sigma | c) = -epsilon_theta(q_tilde, sigma | c) / sigma
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_blocks: int = 3,
        sigma_embed_dim: int = 32,
        sigma_min: float = 0.04,
        sigma_max: float = 1.0,
    ):
        super().__init__()
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.sigma_embed = _LogSigmaEmbedding(sigma_embed_dim)
        in_dim = 2 + 2 + sigma_embed_dim  # q_tilde (2) + cond (2) + sigma_embed
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_proj = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2))

    def predict_eps(
        self,
        q_noisy: torch.Tensor,
        sigma: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        log_sigma = torch.log(torch.clamp(sigma, min=1e-5))
        s_emb = self.sigma_embed(log_sigma)
        h = self.in_proj(torch.cat([q_noisy, cond, s_emb], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)

    def score(
        self,
        q_tilde: torch.Tensor,
        sigma: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        eps_hat = self.predict_eps(q_tilde, sigma, cond)
        return -eps_hat / torch.clamp(sigma, min=1e-5)

    def dsm_loss(self, q_clean: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Multi-scale Denoising Score Matching loss with log-uniform sigma sampling."""
        bsz = q_clean.shape[0]
        u = torch.rand(bsz, 1, device=q_clean.device, dtype=q_clean.dtype)
        log_min = math.log(self.sigma_min)
        log_max = math.log(self.sigma_max)
        sigma = torch.exp(log_min + u * (log_max - log_min))
        eps = torch.randn_like(q_clean)
        q_noisy = q_clean + sigma * eps
        eps_hat = self.predict_eps(q_noisy, sigma, cond)
        return F.mse_loss(eps_hat, eps)


class ConditionalTangentNet(nn.Module):
    """Conditional residual velocity/tangent shaping field v_phi(q_tilde | c)."""

    def __init__(self, hidden_dim: int = 128, num_blocks: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(4, hidden_dim)  # q_tilde (2) + cond (2)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden_dim, 2)
        # Zero-init final layer so initial dynamics match the clean PHS + Score baseline
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, q_tilde: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([q_tilde, cond], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_act(h))


class PHSSGVFModel(nn.Module):
    """Unified autonomous PHS-SGVF limit-cycle dynamical system.

    Normalized centered velocity field:
      dq_tilde/dt = v_phs_tangent + v_phs_radial + lambda_s * clip(score) + v_tangent_net
    """

    def __init__(
        self,
        metadata: GaitMetadata,
        hidden_dim: int = 128,
        num_blocks: int = 3,
        sigma_min: float = 0.04,
        sigma_max: float = 1.0,
        eval_sigma: float = 0.14,
        score_gain: float = 0.45,
        score_max_norm: float = 8.0,
        phs_gamma: float = 0.35,
    ):
        super().__init__()
        self.metadata = metadata
        self.prior = ConditionPrior(metadata)
        self.phs = SharedPHSSkeleton(
            A=metadata.ellipse_A,
            B=metadata.ellipse_B,
            theta_rad=metadata.ellipse_theta_rad,
            rotation_sign=metadata.rotation_sign,
            gamma=phs_gamma,
        )
        self.score_net = ConditionalScoreNet(
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        )
        self.tangent_net = ConditionalTangentNet(
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
        )
        self.eval_sigma = float(eval_sigma)
        self.score_max_norm = float(score_max_norm)
        # Learnable positive score attraction gain (initialized near score_gain)
        init_raw = math.log(math.expm1(max(score_gain, 1e-3)))
        self.raw_score_gain = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))

    @property
    def score_gain(self) -> torch.Tensor:
        return F.softplus(self.raw_score_gain)

    def _clip_score(self, s: torch.Tensor) -> torch.Tensor:
        """Smooth norm saturation so far-field score never explodes."""
        norm = torch.linalg.norm(s, dim=-1, keepdim=True).clamp(min=1e-6)
        scale = self.score_max_norm * torch.tanh(norm / self.score_max_norm) / norm
        return s * scale

    def score_field(
        self,
        q_tilde: torch.Tensor,
        speed_kph: torch.Tensor,
        gait_code: torch.Tensor,
        sigma: float | None = None,
    ) -> torch.Tensor:
        cond = self.prior.cond_vector(speed_kph, gait_code)
        sig_val = self.eval_sigma if sigma is None else float(sigma)
        sig = torch.full((q_tilde.shape[0], 1), sig_val, device=q_tilde.device, dtype=q_tilde.dtype)
        s_raw = self.score_net.score(q_tilde, sig, cond)
        return self._clip_score(s_raw)

    def components(
        self,
        q_tilde: torch.Tensor,
        speed_kph: torch.Tensor,
        gait_code: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return decomposed vector field components in normalized centered space."""
        freq_hz = self.prior.freq_hz(speed_kph, gait_code)
        cond = self.prior.cond_vector(speed_kph, gait_code)

        phs_tan, phs_rad = self.phs(q_tilde, freq_hz)
        score_vec = self.score_field(q_tilde, speed_kph, gait_code)
        # Scale normal attraction proportionally with baseline frequency
        score_term = self.score_gain * freq_hz * score_vec
        res_tan = freq_hz * self.tangent_net(q_tilde, cond)

        total = phs_tan + phs_rad + score_term + res_tan
        return {
            "phs_tangent": phs_tan,
            "phs_radial": phs_rad,
            "score_raw": score_vec,
            "score_term": score_term,
            "residual_tangent": res_tan,
            "total": total,
        }

    def velocity_tilde(
        self,
        q_tilde: torch.Tensor,
        speed_kph: torch.Tensor,
        gait_code: torch.Tensor,
    ) -> torch.Tensor:
        return self.components(q_tilde, speed_kph, gait_code)["total"]

    def step_rk4(
        self,
        q_tilde: torch.Tensor,
        speed_kph: torch.Tensor,
        gait_code: torch.Tensor,
        dt: torch.Tensor | float,
    ) -> torch.Tensor:
        """Single RK4 integration step in normalized centered space."""
        k1 = self.velocity_tilde(q_tilde, speed_kph, gait_code)
        k2 = self.velocity_tilde(q_tilde + 0.5 * dt * k1, speed_kph, gait_code)
        k3 = self.velocity_tilde(q_tilde + 0.5 * dt * k2, speed_kph, gait_code)
        k4 = self.velocity_tilde(q_tilde + dt * k3, speed_kph, gait_code)
        return q_tilde + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def to_physical_deg(
        self,
        q_tilde: torch.Tensor,
        speed_kph: torch.Tensor,
        gait_code: torch.Tensor,
    ) -> torch.Tensor:
        q_c = self.prior.center_deg(speed_kph, gait_code)
        return q_c + self.prior.scale_deg * q_tilde

    def to_centered_tilde(
        self,
        q_deg: torch.Tensor,
        speed_kph: torch.Tensor,
        gait_code: torch.Tensor,
    ) -> torch.Tensor:
        q_c = self.prior.center_deg(speed_kph, gait_code)
        return (q_deg - q_c) / self.prior.scale_deg

    @torch.no_grad()
    def rollout_schedule(
        self,
        q0_deg: np.ndarray,
        speed_schedule: np.ndarray,
        gait_schedule: np.ndarray,
        dt: float = 0.01,
    ) -> dict[str, np.ndarray]:
        """Integrate the autonomous system under an arbitrary time-varying (v(t), g(t)) schedule."""
        device = next(self.parameters()).device
        steps = len(speed_schedule)
        v0 = torch.tensor([[float(speed_schedule[0])]], device=device, dtype=torch.float32)
        g0 = torch.tensor([[float(gait_schedule[0])]], device=device, dtype=torch.float32)
        q0_t = torch.tensor(q0_deg, device=device, dtype=torch.float32).view(1, 2)
        q_tilde = self.to_centered_tilde(q0_t, v0, g0)

        q_deg_hist = np.zeros((steps, 2), dtype=np.float32)
        q_tilde_hist = np.zeros((steps, 2), dtype=np.float32)
        freq_hist = np.zeros((steps,), dtype=np.float32)

        for i in range(steps):
            v_i = torch.tensor([[float(speed_schedule[i])]], device=device, dtype=torch.float32)
            g_i = torch.tensor([[float(gait_schedule[i])]], device=device, dtype=torch.float32)
            q_deg_i = self.to_physical_deg(q_tilde, v_i, g_i)
            q_deg_hist[i] = q_deg_i[0].cpu().numpy()
            q_tilde_hist[i] = q_tilde[0].cpu().numpy()
            freq_hist[i] = float(self.prior.freq_hz(v_i, g_i)[0, 0].item())
            if i + 1 < steps:
                q_tilde = self.step_rk4(q_tilde, v_i, g_i, dt)

        return {
            "time_s": np.arange(steps, dtype=np.float32) * float(dt),
            "q_deg": q_deg_hist,
            "q_tilde": q_tilde_hist,
            "speed_kph": np.asarray(speed_schedule, dtype=np.float32),
            "gait_code": np.asarray(gait_schedule, dtype=np.float32),
            "freq_hz": freq_hist,
        }
