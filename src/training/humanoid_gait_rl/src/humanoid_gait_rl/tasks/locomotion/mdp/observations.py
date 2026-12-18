"""Shared gait planner state and privileged gait observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from humanoid_gait_rl.planners import BaseGaitPlannerCfg


def _to_torch(x) -> torch.Tensor:
    """Unwrap an Isaac Lab proxy or pass through a native tensor."""
    return x.torch if hasattr(x, "torch") else x


def _step_gait_planner(
    env: ManagerBasedRLEnv,
    planner_cfg: BaseGaitPlannerCfg,
    command_name: str = "base_velocity",
    cache_key: str = "gait_planner",
) -> torch.Tensor:
    """Advance one shared planner at most once per control step."""
    planner = getattr(env, cache_key, None)
    if planner is None:
        planner = planner_cfg.build(device=env.device).to(env.device)
        setattr(env, cache_key, planner)

    step = env.common_step_counter
    # Rewards run before resets, observations afterwards, with the same counter.
    if getattr(planner, "_reset_step", None) != step:
        reset_ids = torch.nonzero(env.episode_length_buf == 0, as_tuple=False).flatten()
        if reset_ids.numel():
            planner.reset(reset_ids)
            if hasattr(planner, "_reference"):
                reset_reference = planner.current_reference(reset_ids)
                if reset_reference is not None:
                    planner._reference[reset_ids] = reset_reference
            planner._reset_step = step

    if getattr(planner, "_reference_step", None) != step:
        cmd = env.command_manager.get_command(command_name)
        reference = planner.step(cmd[:, 0], cmd[:, 2], env.step_dt)
        if reference.shape != (env.num_envs, 4):
            raise ValueError(f"Expected {env.num_envs} hip/knee reference pairs per leg, got {reference.shape}.")
        planner._reference = reference
        planner._reference_step = step
    return planner._reference


def planner_joint_reference(
    env: ManagerBasedRLEnv,
    planner_cfg: BaseGaitPlannerCfg,
    command_name: str = "base_velocity",
    cache_key: str = "gait_planner",
) -> torch.Tensor:
    """Return left hip, left knee, right hip and right knee angles in radians."""
    return _step_gait_planner(env, planner_cfg, command_name, cache_key)
