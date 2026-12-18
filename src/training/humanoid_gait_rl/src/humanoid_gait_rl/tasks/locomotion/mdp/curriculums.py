"""Three-stage forward-velocity curriculum (0 -> 1.2 -> 1.45 -> 2.0 m/s) for Isaac Lab 3.0."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def staged_forward_velocity_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "base_velocity",
    reward_term_name: str = "track_lin_vel_xy_exp",
    stage_vx_caps: tuple[float, ...] = (1.20, 1.45, 2.00),
    stage_wz_caps: tuple[float, ...] = (0.30, 0.40, 0.50),
    vx_step: float = 0.20,
    track_ratio_threshold: float = 0.80,
    min_ep_ratio: float = 0.50,
    cooldown_steps: int = 1000,
) -> torch.Tensor:
    """Expand ``lin_vel_x`` upper bound in +0.2 m/s micro-steps across 3 macro-stages.

    - Stage 1 (Walk, gait=0):       vx in [0.0, 1.20] m/s, wz in [-0.3, 0.3] rad/s
    - Stage 2 (Transition, 0 -> 1): vx in [0.0, 1.45] m/s, wz in [-0.4, 0.4] rad/s
    - Stage 3 (Run, gait=1):        vx in [0.0, 2.00] m/s, wz in [-0.5, 0.5] rad/s

    Lateral velocity ``lin_vel_y`` is fixed to ``(0.0, 0.0)``. Whenever episode-mean
    velocity tracking reaches ``>= track_ratio_threshold`` of its maximum weight and
    mean survival reaches ``>= min_ep_ratio`` of ``max_episode_length``, increases
    ``vx_max`` by ``+vx_step`` (clamped to the current stage cap).

    Returns:
        Scalar tensor of current ``vx_max`` for automatic TensorBoard logging.
    """
    cmd_term = env.command_manager.get_term(command_name)
    ranges = cmd_term.cfg.ranges

    if not hasattr(env, "_gait_curr_stage_idx"):
        env._gait_curr_stage_idx = 0
        env._gait_curr_last_step = 0
        ranges.lin_vel_y = (0.0, 0.0)
        ranges.ang_vel_z = (-stage_wz_caps[0], stage_wz_caps[0])

    vx_max = float(ranges.lin_vel_x[1])
    if not isinstance(env_ids, slice) and len(env_ids) == 0:
        return torch.tensor(vx_max, device=env.device)

    common_step = int(getattr(env, "common_step_counter", 0))
    if common_step - env._gait_curr_last_step < cooldown_steps:
        return torch.tensor(vx_max, device=env.device)

    reward_term_cfg = env.reward_manager.get_term_cfg(reward_term_name)
    ep_sums = env.reward_manager._episode_sums[reward_term_name]
    mean_ep_reward = torch.mean(ep_sums[env_ids]) / max(float(env.max_episode_length_s), 1e-6)
    max_possible = max(float(reward_term_cfg.weight), 1e-6)
    track_ratio = float((mean_ep_reward / max_possible).item())

    ep_len_buf = getattr(env, "episode_length_buf", None)
    if ep_len_buf is not None:
        mean_ep_ratio = float(torch.mean(ep_len_buf[env_ids].float()).item()) / max(
            float(env.max_episode_length), 1.0
        )
    else:
        mean_ep_ratio = 1.0

    if track_ratio >= track_ratio_threshold and mean_ep_ratio >= min_ep_ratio:
        stage_idx = env._gait_curr_stage_idx
        stage_cap = stage_vx_caps[stage_idx]
        if vx_max < stage_cap - 1e-6:
            vx_max = round(min(vx_max + vx_step, stage_cap), 4)
            ranges.lin_vel_x = (0.0, vx_max)
            env._gait_curr_last_step = common_step
        elif stage_idx + 1 < len(stage_vx_caps):
            stage_idx += 1
            env._gait_curr_stage_idx = stage_idx
            new_cap = stage_vx_caps[stage_idx]
            vx_max = round(min(vx_max + vx_step, new_cap), 4)
            wz_cap = stage_wz_caps[stage_idx]
            ranges.lin_vel_x = (0.0, vx_max)
            ranges.ang_vel_z = (-wz_cap, wz_cap)
            env._gait_curr_last_step = common_step

    return torch.tensor(vx_max, device=env.device)
