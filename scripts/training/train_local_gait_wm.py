"""CLI entry point for local gait tracking with SuperMimic differentiable WM.

Velocity bounds (vx in [0.0, 2.0] m/s via 3-stage curriculum, vy = 0, wz in
[-0.3, 0.3] -> [-0.5, 0.5] rad/s) are fixed in code.

Usage (PowerShell, run manually after verifying GPU memory):
    conda activate humanoid_gait
    python scripts/training/train_local_gait_wm.py --num-envs 512 --runner.run-name g1_sd_ephs_h1_v1
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.local_gait.env_cfg import local_gait_g1_flat_env_cfg
from src.training.local_gait.runner import (
    LocalGaitRunner,
    LocalGaitRunnerCfg,
    configure_platform_compile,
)


@dataclass
class TrainLocalGaitArgs:
    """Command-line arguments for local gait world-model training."""

    num_envs: int = 128
    device: str = "cuda:0"
    runner: LocalGaitRunnerCfg = field(default_factory=LocalGaitRunnerCfg)


def main() -> None:
    args = tyro.cli(TrainLocalGaitArgs)
    configure_platform_compile()

    device = args.device if torch.cuda.is_available() else "cpu"
    curr_cfg = args.runner.curriculum
    env_cfg = local_gait_g1_flat_env_cfg(
        play=False,
        lin_vel_x=(0.0, curr_cfg.init_vx_max),
        ang_vel_z=(-curr_cfg.stage_wz_caps[0], curr_cfg.stage_wz_caps[0]),
        min_base_height=args.runner.min_base_height,
    )
    env_cfg.scene.num_envs = args.num_envs

    print(f"[INFO] Creating mjlab G1 flat env ({args.num_envs} envs on {device})...")
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)

    runner = LocalGaitRunner(env=env, cfg=args.runner, device=device)
    try:
        runner.run()
    finally:
        env.close()


if __name__ == "__main__":
    main()
