"""CLI script to plot fixed PHS elliptical skeleton vs 12-subject residuals across 6 flat speeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Direct execution requires the project root on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELING_OUTPUT_DIR, PROCESSED_DATA_DIR
from src.modeling.skeleton_diagnostics import (
    load_trials_and_fixed_skeleton,
    plot_per_subject_skeleton_and_errors,
    plot_skeleton_residuals,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot fixed PHS skeleton residuals across 6 flat speeds."
    )
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=MODELING_OUTPUT_DIR / "diagnostics")
    parser.add_argument(
        "--skip-pooled", action="store_true", help="Skip the pooled overview figures."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trials, skeleton, _, speed_freqs = load_trials_and_fixed_skeleton(args.data_dir)
    if not args.skip_pooled:
        fig1, fig2 = plot_skeleton_residuals(trials, skeleton, speed_freqs, args.output_dir)
        print(f"\nSaved phase-space residual figure: {fig1}")
        print(f"Saved phase-unwrapped residual figure: {fig2}")
    phase_dir, err_dir = plot_per_subject_skeleton_and_errors(trials, skeleton, args.output_dir)
    print(f"Saved 12 per-subject phase figures to: {phase_dir}")
    print(f"Saved 12 per-subject hip/knee error figures to: {err_dir}")


if __name__ == "__main__":
    main()
