"""CLI entry point to evaluate PHS-SGVF and generate plots & Walk->Run animation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.config import OUTPUTS_DIR, PROCESSED_DATA_DIR
from src.modeling.diffusion_hopf.data import load_flat_6speed_dataset
from src.modeling.diffusion_hopf.eval_viz import (
    create_walk_to_run_animation,
    evaluate_model_metrics,
    plot_speed_generalization,
    plot_vector_fields,
)
from src.modeling.diffusion_hopf.train_utils import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PHS-SGVF checkpoint and generate visualizations.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=OUTPUTS_DIR / "modeling" / "diffusion_hopf" / "checkpoint.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to checkpoint parent directory.")
    parser.add_argument("--skip-gif", action="store_true", help="Skip generating the Walk->Run GIF animation.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = args.output_dir if args.output_dir is not None else args.checkpoint.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    model, _, _ = load_checkpoint(args.checkpoint, device=device)
    all_trials, _, _ = load_flat_6speed_dataset(processed_root=args.data_dir, holdout_speed=None)

    metrics = evaluate_model_metrics(model, all_trials, output_dir)
    print("\n=== PHS-SGVF Quantitative Evaluation ===")
    print(f"{'Speed':>5} | {'Gait':>4} | {'Holdout':>7} | {'Chamfer(deg)':>12} | {'GT Freq':>8} | {'Pred Freq':>9}")
    print("-" * 62)
    for v_str, row in metrics["per_speed"].items():
        print(
            f"{v_str:>2}kph | {row['gait']:>4} | {str(row['is_holdout']):>7} | "
            f"{row['chamfer_pooled_deg']:12.3f} | {row['gt_freq_hz']:8.3f} | {row['pred_freq_hz']:9.3f}"
        )

    fig1 = plot_vector_fields(model, all_trials, output_dir)
    print(f"\nSaved vector field figure: {fig1}")

    fig2 = plot_speed_generalization(model, all_trials, output_dir)
    print(f"Saved generalization figure: {fig2}")

    if not args.skip_gif:
        gif_path = create_walk_to_run_animation(model, all_trials, output_dir)
        print(f"Saved Walk->Run sweep animation: {gif_path}")


if __name__ == "__main__":
    main()
