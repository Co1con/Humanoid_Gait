"""Playback & evaluation script for a trained minimal proprioceptive local-gait policy.

Usage:
    conda activate humanoid_gait
    python scripts/training/play_local_gait_wm.py --checkpoint outputs/training/local_gait/<run>/latest.pt
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.local_gait.env_cfg import local_gait_g1_flat_env_cfg
from src.training.local_gait.runner import configure_platform_compile
from src.training.local_gait.wm_env import ProprioVelocityActor


@dataclass
class PlayLocalGaitArgs:
    checkpoint: str
    num_envs: int = 4
    steps: int = 500
    cmd_vx: float = 1.0
    cmd_vy: float = 0.0
    cmd_wz: float = 0.0
    device: str = "cuda:0"


def main() -> None:
    args = tyro.cli(PlayLocalGaitArgs)
    configure_platform_compile()
    device = args.device if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    actor_hidden = tuple(ckpt["cfg"]["actor_hidden_dims"])
    history_length = int(ckpt["history_length"])
    actor = ProprioVelocityActor(
        proprio_dim=int(ckpt["proprio_dim"]),
        cmd_dim=int(ckpt["cmd_dim"]),
        action_dim=int(ckpt["action_dim"]),
        history_length=history_length,
        hidden_dims=actor_hidden,
    ).to(device)
    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()

    env_cfg = local_gait_g1_flat_env_cfg(
        play=True,
        lin_vel_x=(args.cmd_vx, args.cmd_vx),
        ang_vel_z=(args.cmd_wz, args.cmd_wz),
    )
    env_cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)

    try:
        obs, _ = env.reset()
        ring = obs["actor"].unsqueeze(1).repeat(1, history_length, 1)
        cmd = torch.tensor(
            [[args.cmd_vx, args.cmd_vy, args.cmd_wz]], device=device, dtype=torch.float32
        ).expand(args.num_envs, 3)

        t0 = time.perf_counter()
        lin_vels: list[float] = []
        heights: list[float] = []
        falls = 0

        for _ in range(args.steps):
            proprio = obs["actor"]
            if history_length > 1:
                ring = torch.cat([ring[:, 1:], proprio.unsqueeze(1)], dim=1)
            else:
                ring = proprio.unsqueeze(1)

            with torch.no_grad():
                action = actor.forward_tensors(ring, cmd)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
            falls += int(terminated.sum().item())
            if done.any() and history_length > 1:
                done_ids = done.nonzero(as_tuple=False).squeeze(-1)
                ring[done_ids] = obs["actor"][done_ids].unsqueeze(1)

            robot = env.scene["robot"]
            lin_vels.append(float(robot.data.root_link_lin_vel_b[:, 0].mean().item()))
            heights.append(float(robot.data.root_link_pos_w[:, 2].mean().item()))

        elapsed = time.perf_counter() - t0
        print(
            f"[Play] {args.steps} steps ({args.num_envs} envs) in {elapsed:.2f}s | "
            f"cmd_vx={args.cmd_vx:.2f} -> mean_vx={sum(lin_vels)/len(lin_vels):.3f} m/s | "
            f"mean_z={sum(heights)/len(heights):.3f} m | falls={falls}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
