"""Robot-agnostic & planner-agnostic reward terms for Isaac Lab 3.0.

Combines the validated Unitree locomotion rewards from ``BSRL_Low_Limb_PPO``
with the pluggable :class:`GaitPlanner` local tracking reward.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from humanoid_gait_rl.planners.base import GaitPlanner, GaitPlannerCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def _as_torch(arr: Any) -> torch.Tensor:
    """Convert Isaac Lab 3.0 Warp-backed views or plain tensors to torch.Tensor."""
    return arr.torch if hasattr(arr, "torch") else arr


def _get_or_create_planner(
    env: ManagerBasedRLEnv,
    planner_cfg: GaitPlannerCfg,
    cache_key: str,
) -> GaitPlanner:
    planners: dict[str, GaitPlanner] = getattr(env, "_humanoid_gait_planners", None)
    if planners is None:
        planners = {}
        env._humanoid_gait_planners = planners
    if cache_key not in planners:
        planners[cache_key] = planner_cfg.build(device=env.device).to(env.device)
    return planners[cache_key]


def track_lin_vel_xy_yaw_frame_upright_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Yaw-frame xy velocity tracking gated by torso uprightness (from BSRL_Low_Limb_PPO)."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_quat_w = _as_torch(asset.data.root_quat_w)
    root_lin_vel_w = _as_torch(asset.data.root_lin_vel_w)[:, :3]
    proj_g_b = _as_torch(asset.data.projected_gravity_b)

    vel_yaw = quat_apply_inverse(yaw_quat(root_quat_w), root_lin_vel_w)
    cmd = _as_torch(env.command_manager.get_command(command_name))
    lin_vel_err = torch.sum(torch.square(cmd[:, :2] - vel_yaw[:, :2]), dim=1)
    reward = torch.exp(-lin_vel_err / (std**2))
    reward *= torch.clamp(-proj_g_b[:, 2], 0.0, 0.7) / 0.7
    return reward


def joint_energy_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize mechanical power sum(|qvel| * |applied_torque|) (from BSRL_Low_Limb_PPO)."""
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = _as_torch(asset.data.joint_vel)[:, asset_cfg.joint_ids]
    qfrc = _as_torch(asset.data.applied_torque)[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float = 0.78,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize squared deviation of root height from ``target_height``."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_z = _as_torch(asset.data.root_pos_w)[:, 2]
    return torch.square(root_z - target_height)


def foot_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.10,
    std: float = 0.05,
    tanh_mult: float = 2.0,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Reward swinging feet for clearing ``target_height`` off the ground (from BSRL_Low_Limb_PPO)."""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos_w = _as_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    foot_vel_w = _as_torch(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :]

    foot_z_err = torch.square(foot_pos_w[:, :, 2] - target_height)
    foot_vel_tanh = torch.tanh(tanh_mult * torch.linalg.norm(foot_vel_w[:, :, :2], dim=-1))
    cmd = _as_torch(env.command_manager.get_command(command_name))
    move_mask = (cmd[:, 0].abs() > 0.05).float()
    return torch.exp(-torch.sum(foot_z_err * foot_vel_tanh, dim=-1) / std) * move_mask


def feet_slide_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize horizontal foot velocity while in ground contact (from BSRL_Low_Limb_PPO)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    net_forces = _as_torch(contact_sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
    contacts = net_forces.norm(dim=-1).max(dim=1)[0] > force_threshold
    feet_vel_xy = _as_torch(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :2]
    return torch.sum(contacts * torch.sum(torch.square(feet_vel_xy), dim=-1), dim=1)


def planner_joint_tracking(
    env: ManagerBasedRLEnv,
    planner_cfg: GaitPlannerCfg,
    joint_names: tuple[str, ...],
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std_sq: float = 0.1,
    move_cmd_low: float = 0.05,
    move_cmd_high: float = 0.15,
    cache_key: str = "default",
) -> torch.Tensor:
    """Reward tracked joints for following any pluggable :class:`GaitPlanner` local reference.

    Matches the exponential tracking kernel ``sum(exp(-(q - q_ref)^2 / std_sq))``
    validated in ``BSRL_Low_Limb_PPO.halo_joint_tracking``, generalized across
    arbitrary bipedal robots and arbitrary local gait planners.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    planner = _get_or_create_planner(env, planner_cfg, cache_key)

    id_cache: dict[str, list[int]] = getattr(env, "_humanoid_gait_joint_ids", None)
    if id_cache is None:
        id_cache = {}
        env._humanoid_gait_joint_ids = id_cache
    if cache_key not in id_cache:
        all_names = list(asset.joint_names)
        id_cache[cache_key] = [all_names.index(name) for name in joint_names]
    joint_ids = id_cache[cache_key]

    q_actual = _as_torch(asset.data.joint_pos)[:, joint_ids]
    cmd = _as_torch(env.command_manager.get_command(command_name))

    # Evaluate post-step q_actual against the target predicted from the previous step
    # (on reset envs, fall back to current q_ref_next to avoid stale cross-episode targets).
    ref_cache: dict[str, torch.Tensor] = getattr(env, "_humanoid_gait_ref_buf", None)
    if ref_cache is None:
        ref_cache = {}
        env._humanoid_gait_ref_buf = ref_cache

    q_ref_next, _ = planner.step(q_actual, cmd, dt=float(env.step_dt))
    if cache_key in ref_cache:
        q_ref_eval = ref_cache[cache_key]
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            fresh = (ep_len <= 1).unsqueeze(-1)
            q_ref_eval = torch.where(fresh, q_ref_next, q_ref_eval)
    else:
        q_ref_eval = q_ref_next
    ref_cache[cache_key] = q_ref_next

    # Smooth move gate on vx only (stand-still commands disable gait tracking)
    vx_abs = cmd[:, 0].abs()
    move_gate = ((vx_abs - move_cmd_low) / max(move_cmd_high - move_cmd_low, 1e-6)).clamp(0.0, 1.0)
    return torch.sum(torch.exp(-torch.square(q_actual - q_ref_eval) / std_sq), dim=-1) * move_gate


def contralateral_shoulder_hip_coordination(
    env: ManagerBasedRLEnv,
    hip_joint_names: tuple[str, str],
    opp_shoulder_joint_names: tuple[str, str],
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    direction_smoothing: float = 0.1,
    shoulder_velocity_scale: float = 0.1,
    move_cmd_low: float = 0.05,
    move_cmd_high: float = 0.15,
) -> torch.Tensor:
    """Reward contralateral arm swing aligned with hip-pitch velocity (from BSRL_Low_Limb_PPO)."""
    asset: Articulation = env.scene[asset_cfg.name]
    all_names = list(asset.joint_names)
    hip_ids = [all_names.index(n) for n in hip_joint_names]
    shoulder_ids = [all_names.index(n) for n in opp_shoulder_joint_names]

    q_vel = _as_torch(asset.data.joint_vel)
    hip_vel = q_vel[:, hip_ids]
    shoulder_vel = q_vel[:, shoulder_ids]
    hip_dir = hip_vel / (hip_vel.abs() + direction_smoothing)

    cmd = _as_torch(env.command_manager.get_command(command_name))
    vx_abs = cmd[:, 0].abs()
    move_gate = ((vx_abs - move_cmd_low) / max(move_cmd_high - move_cmd_low, 1e-6)).clamp(0.0, 1.0)
    return torch.tanh(hip_dir * shoulder_vel / shoulder_velocity_scale).mean(dim=-1) * move_gate
