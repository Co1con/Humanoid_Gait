"""Train one SD-EPHS stage. Reuse the same run name and speeds for both stages.

python scripts/modeling/sd_ephs/run_train.py --run-name pair --stage teacher --speeds 4 7
python scripts/modeling/sd_ephs/run_train.py --run-name pair --stage student --speeds 4 7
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
from src.modeling.sd_ephs.data import FLAT_SPEEDS, load_gait_data
from src.modeling.sd_ephs.train_utils import (
    TrainingConfig,
    train_student,
    train_teacher,
)


def parse_args() -> argparse.Namespace:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run-name", required=True, help="Directory name under outputs/modeling/sd_ephs"
    )
    parser.add_argument("--stage", required=True, choices=("teacher", "student"))
    parser.add_argument("--speeds", nargs="+", type=int, choices=FLAT_SPEEDS, default=FLAT_SPEEDS)
    parser.add_argument(
        "--teacher-ckpt", type=Path, help="Defaults to this run's teacher_checkpoint.pt"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    teacher = parser.add_argument_group("Stage 1 · teacher")
    teacher.add_argument("--teacher-epochs", type=int, default=defaults.teacher_epochs)
    teacher.add_argument("--sigma-min", type=float, default=defaults.sigma_min)
    teacher.add_argument("--sigma-max", type=float, default=defaults.sigma_max)
    student = parser.add_argument_group("Stage 2 · student")
    student.add_argument("--energy-epochs", type=int, default=defaults.energy_epochs)
    student.add_argument("--rhythm-epochs", type=int, default=defaults.rhythm_epochs)
    student.add_argument("--score-weight", type=float, default=defaults.score_weight)
    student.add_argument("--orbit-weight", type=float, default=defaults.orbit_weight)
    student.add_argument("--tangent-weight", type=float, default=defaults.tangent_weight)
    student.add_argument("--critical-weight", type=float, default=defaults.critical_weight)
    student.add_argument("--gradient-margin", type=float, default=defaults.gradient_margin)
    student.add_argument("--gamma", type=float, default=defaults.gamma)
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in ("", ".", ".."):
        parser.error("--run-name must be a single directory name.")
    args.output_dir = MODELING_OUTPUT_DIR / "sd_ephs" / args.run_name
    if args.stage == "student":
        if args.teacher_ckpt is None:
            args.teacher_ckpt = args.output_dir / "teacher_checkpoint.pt"
        if not args.teacher_ckpt.is_file():
            parser.error(
                f"No teacher at {args.teacher_ckpt}; supply --teacher-ckpt or train Stage 1 first."
            )
    elif args.teacher_ckpt is not None:
        parser.error("--teacher-ckpt applies only to --stage student.")
    return args


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        teacher_epochs=args.teacher_epochs,
        energy_epochs=args.energy_epochs,
        rhythm_epochs=args.rhythm_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        score_weight=args.score_weight,
        orbit_weight=args.orbit_weight,
        tangent_weight=args.tangent_weight,
        critical_weight=args.critical_weight,
        gradient_margin=args.gradient_margin,
        gamma=args.gamma,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
    )
    data = load_gait_data(tuple(args.speeds))
    ensure_dir(args.output_dir)
    if args.stage == "teacher":
        checkpoint = train_teacher(data, args.output_dir, config, args.device)
    else:
        checkpoint = train_student(data, args.output_dir, args.teacher_ckpt, config, args.device)
    print(f"Saved {args.stage} checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
