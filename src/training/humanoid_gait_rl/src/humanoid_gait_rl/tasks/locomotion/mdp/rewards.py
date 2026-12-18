# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat-terrain velocity, foot placement and gait rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .observations import _step_gait_planner, _to_torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from isaaclab.envs import ManagerBasedRLEnv

    from humanoid_gait_rl.planners import BaseGaitPlannerCfg

_ROBOT = SceneEntityCfg("robot")


def track_lin_vel_xy_yaw_frame_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Reward planar velocity tracking in the yaw frame, attenuated by tilt."""
    data = env.scene[asset_cfg.name].data
    velocity = quat_apply_inverse(yaw_quat(_to_torch(data.root_quat_w)), _to_torch(data.root_lin_vel_w))
    error = env.command_manager.get_command(command_name)[:, :2] - velocity[:, :2]
    upright = (-_to_torch(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
    return torch.exp(-error.square().sum(dim=1) / std**2) * upright


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Sum absolute mechanical power across the selected joints."""
    asset = env.scene[asset_cfg.name]
    velocity = _to_torch(asset.data.joint_vel)[:, asset_cfg.joint_ids]
    effort = _to_torch(asset.actuators.applied_effort)[:, asset_cfg.joint_ids]
    return (velocity * effort).abs().sum(dim=1)


def feet_slide(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize squared horizontal foot speed during ground contact."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = _to_torch(sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids]
    contacts = forces.norm(dim=-1).amax(dim=1) > 1.0
    velocity = _to_torch(env.scene[asset_cfg.name].data.body_lin_vel_w)[:, asset_cfg.body_ids, :2]
    return (contacts * velocity.square().sum(dim=-1)).sum(dim=1)


def foot_clearance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Reward swing-foot height weighted by horizontal speed."""
    data = env.scene[asset_cfg.name].data
    height = _to_torch(data.body_pos_w)[:, asset_cfg.body_ids, 2]
    speed = _to_torch(data.body_lin_vel_w)[:, asset_cfg.body_ids, :2].norm(dim=-1)
    error = (height - target_height).square() * torch.tanh(tanh_mult * speed)
    return torch.exp(-error.sum(dim=1) / std)


def _joint_ids(env: ManagerBasedRLEnv, asset_name: str, names: Sequence[str]) -> torch.Tensor:
    """Resolve joints once in reference order, independent of articulation order."""
    if not hasattr(env, "_gait_joint_ids"):
        env._gait_joint_ids = {}
    key = (asset_name, tuple(names))
    if key not in env._gait_joint_ids:
        ids, _ = env.scene[asset_name].find_joints(names, preserve_order=True)
        if len(ids) != 4:
            raise ValueError(f"Expected four joints for {names}, got {ids}.")
        env._gait_joint_ids[key] = torch.tensor(ids, device=env.device)
    return env._gait_joint_ids[key]


def planner_joint_tracking(
    env: ManagerBasedRLEnv,
    planner_cfg: BaseGaitPlannerCfg,
    joint_names: Sequence[str],
    command_name: str = "base_velocity",
    sigma_sq: float = 0.1,
    moving_cmd_threshold: float = 0.1,
    cache_key: str = "gait_planner",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Reward bilateral hip and knee tracking during commanded movement."""
    ids = _joint_ids(env, asset_cfg.name, joint_names)
    q_actual = _to_torch(env.scene[asset_cfg.name].data.joint_pos)[:, ids]
    q_ref = _step_gait_planner(env, planner_cfg, command_name, cache_key)
    reward = torch.exp(-(q_actual - q_ref).square() / sigma_sq).sum(dim=1)
    cmd = env.command_manager.get_command(command_name)
    return reward * (cmd[:, 0].abs() > moving_cmd_threshold).float()


def shoulder_hip_coordination(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    command_name: str = "base_velocity",
    arm_hip_ratio: float = 0.6,
    std: float = 0.35,
    moving_cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """Match each shoulder displacement to the opposite hip displacement."""
    names = ("left_hip_pitch_joint", "right_hip_pitch_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint")
    ids = _joint_ids(env, asset_cfg.name, names)
    data = env.scene[asset_cfg.name].data
    dq = _to_torch(data.joint_pos)[:, ids] - _to_torch(data.default_joint_pos)[:, ids]
    left_hip, right_hip, left_shoulder, right_shoulder = dq.unbind(dim=1)
    err = (right_shoulder - arm_hip_ratio * left_hip).square() + (left_shoulder - arm_hip_ratio * right_hip).square()
    cmd = env.command_manager.get_command(command_name)
    return torch.exp(-err / (2.0 * std**2)) * (cmd[:, 0].abs() > moving_cmd_threshold).float()
