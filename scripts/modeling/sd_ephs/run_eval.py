"""Evaluate an SD-EPHS checkpoint, writing diagnostics into an eval/ subfolder.

python scripts/modeling/sd_ephs/run_eval.py --run-name pair --stage teacher
python scripts/modeling/sd_ephs/run_eval.py --run-name pair --stage student --speeds 7 --skip-video
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Direct execution requires the project root on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELING_OUTPUT_DIR, ensure_dir
from src.modeling.sd_ephs import ConditionPriorParams, EllipseParams
from src.modeling.sd_ephs.data import FLAT_SPEEDS, load_gait_data
from src.modeling.sd_ephs.eval_viz import (
    evaluate_and_plot_student,
    evaluate_and_plot_teacher,
)
from src.modeling.sd_ephs.train_utils import load_checkpoint, restore_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-name", help="Directory name under outputs/modeling/sd_ephs")
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stage", choices=("teacher", "student"), required=True)
    parser.add_argument(
        "--speeds", nargs="+", type=int, choices=FLAT_SPEEDS, help="Subset of checkpoint speeds"
    )
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument(
        "--gamma", type=float, default=10.0, help="Override student restoring gain gamma for eval."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory (defaults to <run_dir>/eval).",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.run_name is not None:
        if Path(args.run_name).name != args.run_name or args.run_name in ("", ".", ".."):
            parser.error("--run-name must be a single directory name.")
        directory = MODELING_OUTPUT_DIR / "sd_ephs" / args.run_name
        args.checkpoint = directory / f"{args.stage}_checkpoint.pt"
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    return args


def main() -> None:
    args = parse_args()
    checkpoint = load_checkpoint(args.checkpoint, args.stage)
    metadata = checkpoint["metadata"]
    speeds = tuple(args.speeds or metadata["speeds"])
    if not set(speeds).issubset(metadata["speeds"]):
        raise ValueError(f"Choose speeds from this checkpoint's conditions: {metadata['speeds']}.")
    data = load_gait_data(
        speeds,
        prior_params=ConditionPriorParams(**metadata["prior"]),
        ellipse_params=EllipseParams(**metadata["ellipse"]),
    )
    torch.manual_seed(checkpoint["config"]["seed"])
    model = restore_model(checkpoint, args.device)
    if args.stage == "student" and args.gamma is not None:
        model.gamma = float(args.gamma)
    output_dir = args.output_dir if args.output_dir is not None else args.checkpoint.parent / "eval"
    ensure_dir(output_dir)
    if args.stage == "teacher":
        evaluate_and_plot_teacher(model, data, output_dir)
    else:
        evaluate_and_plot_student(model, data, output_dir, skip_video=args.skip_video)
    print(f"Saved {args.stage} diagnostics in {output_dir}")


if __name__ == "__main__":
    main()
