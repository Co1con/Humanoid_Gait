"""CLI entry point to train the PHS-SGVF 2D hip-knee limit-cycle model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import OUTPUTS_DIR, PROCESSED_DATA_DIR
from src.modeling.diffusion_hopf.data import load_flat_6speed_dataset
from src.modeling.diffusion_hopf.train_utils import (
    TrainConfig,
    save_checkpoint,
    train_phs_sgvf,
)


def _plot_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    axes[0].plot(history["stage1_dsm"], color="#1D70B8", lw=1.8)
    axes[0].set_title("Stage 1: Multi-Scale DSM Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE (eps)")
    axes[0].grid(alpha=0.25)

    axes[1].plot(history["stage2_vel"], color="#D55E00", lw=1.8, label="Velocity MSE")
    axes[1].plot(history["stage2_rollout"], color="#009E73", lw=1.8, label="RK4 Rollout MSE")
    axes[1].plot(history["stage2_orth"], color="#9467BD", lw=1.5, linestyle="--", label="SGVF Orthogonality")
    axes[1].set_title("Stage 2: Tangent Shaping Losses")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PHS-SGVF on flat 6-speed 12-subject gait data.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "modeling" / "diffusion_hopf")
    parser.add_argument("--holdout-speed", type=int, default=None, help="Optional held-out speed (e.g. 4 or 7).")
    parser.add_argument("--epochs-score", type=int, default=150)
    parser.add_argument("--epochs-tangent", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--eval-sigma", type=float, default=0.14)
    parser.add_argument("--lambda-orth", type=float, default=0.15)
    parser.add_argument("--lambda-rollout", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    train_trials, eval_trials, metadata = load_flat_6speed_dataset(
        processed_root=args.data_dir,
        holdout_speed=args.holdout_speed,
    )
    print(f"Loaded {len(train_trials)} train trials, {len(eval_trials)} eval trials on device={device}.")
    print(
        f"Shared centered PCA ellipse: A={metadata.ellipse_A:.3f}, B={metadata.ellipse_B:.3f}, "
        f"theta={np.rad2deg(metadata.ellipse_theta_rad):.2f} deg, scale={metadata.scale_deg:.2f} deg, "
        f"rot_sign={metadata.rotation_sign:+.0f}"
    )

    cfg = TrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        eval_sigma=args.eval_sigma,
        epochs_score=args.epochs_score,
        epochs_tangent=args.epochs_tangent,
        lambda_orth=args.lambda_orth,
        lambda_rollout=args.lambda_rollout,
    )

    model, history = train_phs_sgvf(train_trials, metadata, cfg, device)

    ckpt_path = args.output_dir / "checkpoint.pt"
    save_checkpoint(ckpt_path, model, cfg, history)
    _plot_training_curves(history, args.output_dir / "training_curves.png")
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
