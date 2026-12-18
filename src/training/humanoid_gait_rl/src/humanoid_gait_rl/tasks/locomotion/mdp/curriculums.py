"""Command curricula for flat-terrain locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from isaaclab.envs import ManagerBasedRLEnv


def staged_forward_velocity_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | slice,
    command_name: str = "base_velocity",
    reward_term_name: str = "track_lin_vel_xy",
    reward_threshold: float = 0.8,
    step_delta: float = 0.2,
) -> float:
    """Increase forward speed and yaw limits as tracking improves."""
    ranges = env.command_manager.get_term(command_name).cfg.ranges
    vx_max = ranges.lin_vel_x[1]
    if not isinstance(env_ids, slice) and len(env_ids) == 0:
        return vx_max

    rewards = env.reward_manager
    mean_rate = rewards._episode_sums[reward_term_name][env_ids].mean() / env.max_episode_length_s
    if mean_rate > reward_threshold * rewards.get_term_cfg(reward_term_name).weight:
        vx_max = min(round(vx_max + step_delta, 10), 2.0)
        yaw_limit = 0.3 if vx_max <= 1.20 else 0.4 if vx_max <= 1.45 else 0.5
        ranges.lin_vel_x = (0.0, vx_max)
        ranges.lin_vel_y = (0.0, 0.0)
        ranges.ang_vel_z = (-yaw_limit, yaw_limit)
    return vx_max
