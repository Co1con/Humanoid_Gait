"""Training utilities and checkpoint I/O for PHS-SGVF."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import FlatGaitDataset, GaitMetadata, GaitTrial, sample_rollout_windows
from .phs_diffusion_model import PHSSGVFModel


@dataclass
class TrainConfig:
    """Hyperparameters for two-stage PHS-SGVF training."""

    seed: int = 42
    batch_size: int = 1024
    stride: int = 1
    hidden_dim: int = 128
    num_blocks: int = 3
    sigma_min: float = 0.04
    sigma_max: float = 1.0
    eval_sigma: float = 0.14
    score_gain: float = 0.45
    score_max_norm: float = 8.0
    phs_gamma: float = 0.35

    # Stage 1: Conditional Multi-Scale DSM
    epochs_score: int = 150
    lr_score: float = 2e-3

    # Stage 2: Conditional Tangent Shaping + SGVF Orthogonality + Short Rollout
    epochs_tangent: int = 150
    lr_tangent: float = 1.5e-3
    lambda_orth: float = 0.15
    lambda_rollout: float = 2.5
    lambda_reg: float = 1e-3
    rollout_windows_per_epoch: int = 256
    rollout_horizon: int = 25
    orth_noise_std: float = 0.15


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _orthogonality_loss(score_vec: torch.Tensor, res_tan: torch.Tensor) -> torch.Tensor:
    """SGVF orthogonality loss: E[ <s_hat, v_hat>^2 ] on active score regions."""
    s_norm = torch.linalg.norm(score_vec, dim=-1, keepdim=True)
    v_norm = torch.linalg.norm(res_tan, dim=-1, keepdim=True)
    mask = (s_norm > 0.2) & (v_norm > 1e-3)
    if not torch.any(mask):
        return torch.tensor(0.0, device=score_vec.device, dtype=score_vec.dtype)
    s_hat = score_vec / s_norm.clamp(min=1e-6)
    v_hat = res_tan / v_norm.clamp(min=1e-6)
    cos_sq = (s_hat * v_hat).sum(dim=-1, keepdim=True).pow(2)
    return cos_sq[mask].mean()


def train_phs_sgvf(
    train_trials: list[GaitTrial],
    metadata: GaitMetadata,
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[PHSSGVFModel, dict[str, list[float]]]:
    """Run Stage 1 (Score DSM) followed by Stage 2 (Frozen-Score Tangent Shaping)."""
    set_seed(cfg.seed)
    dataset = FlatGaitDataset(train_trials, metadata, stride=cfg.stride)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = PHSSGVFModel(
        metadata=metadata,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        sigma_min=cfg.sigma_min,
        sigma_max=cfg.sigma_max,
        eval_sigma=cfg.eval_sigma,
        score_gain=cfg.score_gain,
        score_max_norm=cfg.score_max_norm,
        phs_gamma=cfg.phs_gamma,
    ).to(device)

    history: dict[str, list[float]] = {
        "stage1_dsm": [],
        "stage2_total": [],
        "stage2_vel": [],
        "stage2_orth": [],
        "stage2_rollout": [],
    }

    # ------------------------------------------------------------------
    # Stage 1: Multi-scale Conditional Denoising Score Matching (DSM)
    # ------------------------------------------------------------------
    print(f"[Stage 1] Training ConditionalScoreNet on {len(dataset)} frames ({cfg.epochs_score} epochs)...")
    opt1 = torch.optim.AdamW(model.score_net.parameters(), lr=cfg.lr_score, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, cfg.epochs_score))

    model.train()
    for epoch in range(1, cfg.epochs_score + 1):
        running = 0.0
        n_batches = 0
        for q_tilde, _, v_kph, g_code in loader:
            q_tilde = q_tilde.to(device)
            v_kph = v_kph.to(device)
            g_code = g_code.to(device)
            cond = model.prior.cond_vector(v_kph, g_code)

            loss = model.score_net.dsm_loss(q_tilde, cond)
            opt1.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.score_net.parameters(), 2.0)
            opt1.step()

            running += float(loss.item())
            n_batches += 1
        sched1.step()
        avg = running / max(1, n_batches)
        history["stage1_dsm"].append(avg)
        if epoch == 1 or epoch % 30 == 0 or epoch == cfg.epochs_score:
            print(f"  [Stage 1] Epoch {epoch:03d}/{cfg.epochs_score} | DSM Loss: {avg:.5f}")

    # Freeze ScoreNet (strictly following SGVF two-step paradigm)
    for p in model.score_net.parameters():
        p.requires_grad_(False)
    model.score_net.eval()

    # ------------------------------------------------------------------
    # Stage 2: Conditional Tangent Shaping + Orthogonality + RK4 Rollout
    # ------------------------------------------------------------------
    print(f"[Stage 2] Training ConditionalTangentNet with frozen ScoreNet ({cfg.epochs_tangent} epochs)...")
    stage2_params = list(model.tangent_net.parameters()) + [model.raw_score_gain]
    opt2 = torch.optim.AdamW(stage2_params, lr=cfg.lr_tangent, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, cfg.epochs_tangent))
    rng = np.random.default_rng(cfg.seed)

    for epoch in range(1, cfg.epochs_tangent + 1):
        model.tangent_net.train()
        tot_sum = vel_sum = orth_sum = 0.0
        n_batches = 0

        for q_tilde, dq_tilde, v_kph, g_code in loader:
            q_tilde = q_tilde.to(device)
            dq_tilde = dq_tilde.to(device)
            v_kph = v_kph.to(device)
            g_code = g_code.to(device)

            comps = model.components(q_tilde, v_kph, g_code)
            loss_vel = F.mse_loss(comps["total"], dq_tilde)

            # Evaluate SGVF orthogonality on slightly perturbed off-manifold samples
            q_pert = q_tilde + cfg.orth_noise_std * torch.randn_like(q_tilde)
            comps_pert = model.components(q_pert, v_kph, g_code)
            loss_orth = _orthogonality_loss(comps_pert["score_raw"].detach(), comps_pert["residual_tangent"])

            loss_reg = comps["residual_tangent"].pow(2).mean()
            loss = loss_vel + cfg.lambda_orth * loss_orth + cfg.lambda_reg * loss_reg

            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(stage2_params, 2.0)
            opt2.step()

            tot_sum += float(loss.item())
            vel_sum += float(loss_vel.item())
            orth_sum += float(loss_orth.item())
            n_batches += 1

        # Short-horizon RK4 rollout consistency step per epoch
        rollout_val = 0.0
        if cfg.lambda_rollout > 0.0 and cfg.rollout_horizon > 1:
            q_seqs, v_win, g_win, dt_win = sample_rollout_windows(
                train_trials,
                num_windows=cfg.rollout_windows_per_epoch,
                horizon=cfg.rollout_horizon,
                rng=rng,
            )
            q_seqs = q_seqs.to(device)
            v_win = v_win.to(device)
            g_win = g_win.to(device)
            dt_win = dt_win.to(device)

            q_curr = q_seqs[:, 0, :]
            preds = []
            for t_idx in range(1, cfg.rollout_horizon):
                q_curr = model.step_rk4(q_curr, v_win, g_win, dt_win)
                preds.append(q_curr)
            q_pred = torch.stack(preds, dim=1)
            loss_roll = F.mse_loss(q_pred, q_seqs[:, 1:, :])

            opt2.zero_grad()
            (cfg.lambda_rollout * loss_roll).backward()
            torch.nn.utils.clip_grad_norm_(stage2_params, 2.0)
            opt2.step()
            rollout_val = float(loss_roll.item())

        sched2.step()
        history["stage2_total"].append(tot_sum / max(1, n_batches))
        history["stage2_vel"].append(vel_sum / max(1, n_batches))
        history["stage2_orth"].append(orth_sum / max(1, n_batches))
        history["stage2_rollout"].append(rollout_val)

        if epoch == 1 or epoch % 30 == 0 or epoch == cfg.epochs_tangent:
            print(
                f"  [Stage 2] Epoch {epoch:03d}/{cfg.epochs_tangent} | "
                f"Vel: {history['stage2_vel'][-1]:.4f} | "
                f"Orth: {history['stage2_orth'][-1]:.4f} | "
                f"Rollout: {rollout_val:.4f} | "
                f"score_gain: {model.score_gain.item():.3f}"
            )

    model.eval()
    return model, history


def save_checkpoint(
    path: Path,
    model: PHSSGVFModel,
    cfg: TrainConfig,
    history: dict[str, list[float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "metadata": model.metadata.to_dict(),
        "train_config": asdict(cfg),
        "history": history,
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[PHSSGVFModel, TrainConfig, dict[str, list[float]]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    metadata = GaitMetadata.from_dict(payload["metadata"])
    cfg = TrainConfig(**payload["train_config"])
    model = PHSSGVFModel(
        metadata=metadata,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        sigma_min=cfg.sigma_min,
        sigma_max=cfg.sigma_max,
        eval_sigma=cfg.eval_sigma,
        score_gain=cfg.score_gain,
        score_max_norm=cfg.score_max_norm,
        phs_gamma=cfg.phs_gamma,
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, cfg, payload.get("history", {})
