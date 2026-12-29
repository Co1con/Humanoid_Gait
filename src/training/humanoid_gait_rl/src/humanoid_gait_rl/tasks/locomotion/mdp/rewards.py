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

from .observations import _gait_phase, _moving_command, _step_gait_planner, _to_torch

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


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward sustained single stance during commanded movement."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    air_time = _to_torch(contact_sensor.data.current_air_time)[:, sensor_cfg.body_ids]
    contact_time = _to_torch(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0].clamp(max=threshold)
    return reward * _moving_command(env, command_name, 0.1).float()


def _dwl_foot_phases(env: ManagerBasedRLEnv, cfg: SceneEntityCfg, cycle_time: float) -> torch.Tensor:
    """Assign the two feet phases half a cycle apart."""
    if len(cfg.body_ids) != 2:
        raise ValueError(f"Expected two feet for {cfg.name}, got {cfg.body_ids}.")
    phase = _gait_phase(env, cycle_time)
    return torch.stack((phase, (phase + 0.5) % 1.0), dim=-1)


def dwl_periodic_foot_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    cycle_time: float = 0.64,
    stance_ratio: float = 0.55,
    contact_threshold: float = 1.0,
    command_name: str = "base_velocity",
    moving_cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward alternating stance while moving and double support while standing."""
    phases = _dwl_foot_phases(env, sensor_cfg, cycle_time)
    moving = _moving_command(env, command_name, moving_cmd_threshold)
    desired_stance = torch.where(moving.unsqueeze(-1), phases < stance_ratio, torch.ones_like(phases, dtype=torch.bool))
    forces = _to_torch(env.scene.sensors[sensor_cfg.name].data.net_forces_w_history)[:, :, sensor_cfg.body_ids]
    in_contact = forces.norm(dim=-1).amax(dim=1) > contact_threshold
    return (in_contact == desired_stance).float().mean(dim=1)


def dwl_periodic_swing_height(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    cycle_time: float = 0.64,
    stance_ratio: float = 0.55,
    target_height: float = 0.10,
    std: float = 0.05,
    command_name: str = "base_velocity",
    moving_cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward swing feet for following a symmetric quintic height profile."""
    phases = _dwl_foot_phases(env, asset_cfg, cycle_time)
    moving = _moving_command(env, command_name, moving_cmd_threshold)
    in_swing = (phases >= stance_ratio) & moving.unsqueeze(-1)
    u = ((phases - stance_ratio) / (1.0 - stance_ratio)).clamp(0.0, 1.0)
    s = torch.where(u <= 0.5, 2.0 * u, 2.0 * (1.0 - u))
    z_ref = target_height * (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5)
    z = _to_torch(env.scene[asset_cfg.name].data.body_pos_w)[:, asset_cfg.body_ids, 2]
    return (torch.exp(-((z - z_ref) / std).square()) * in_swing.float()).mean(dim=1)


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
