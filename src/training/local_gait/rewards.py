"""Fully differentiable hybrid reward for 4-DoF local gait tracking + 25-DoF locomotion.

Ported from the validated Isaac Lab PPO reward suite
(``g1_29dof_halo_velocity_env_cfg.py`` & ``mdp/rewards.py``) and expressed purely
in terms of differentiable ``WorldModel`` kinematics so BPTT receives clean
analytic gradients without needing contact sensors inside imagination.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat
from supermimic.utils.gencoord_helpers import decompose_rep_state
from torch import Tensor

from src.training.local_gait.bilateral_ref import G1_LOCAL_TRACK_JOINTS


@dataclass
class LocalGaitRewardCfg:
    """Weights and shaping parameters for the differentiable local-gait reward."""

    # Core task tracking
    w_track_lin_vel_xy: float = 1.5
    std_track_lin_vel_xy: float = 0.5
    w_track_ang_vel_z: float = 1.0
    std_track_ang_vel_z: float = 0.5
    w_alive: float = 0.15

    # SD-EPHS 4-DoF local gait tracking & arm-leg coordination
    w_sd_ephs_tracking: float = 0.5
    std_sq_sd_ephs: float = 0.1  # matches exp(-(q - q_ref)^2 / 0.1) from PPO baseline
    w_shoulder_coordination: float = 0.3
    shoulder_dir_smooth: float = 0.02
    shoulder_vel_scale: float = 0.3

    # Base posture & velocity regularization
    w_lin_vel_z_l2: float = -2.0
    w_ang_vel_xy_l2: float = -0.05
    w_flat_orientation_l2: float = -5.0
    w_base_height_l2: float = -10.0
    target_base_height: float = 0.78

    # Joint smoothness & limits
    w_joint_vel_l2: float = -0.001
    w_action_rate_l2: float = -0.05
    w_joint_pos_limits: float = -5.0

    # Remaining 25-DoF soft posture regularization (encourages natural balance/exploration)
    w_joint_dev_arms: float = -0.1
    w_joint_dev_waists: float = -0.5
    w_joint_dev_legs: float = -1.0  # hip_roll & hip_yaw only

    # Kinematic foot shaping (differentiable via FK, no contact sensor needed)
    w_foot_clearance: float = 1.0
    foot_target_height: float = 0.10
    foot_clearance_std: float = 0.05
    foot_clearance_tanh_mult: float = 2.0
    w_feet_slide: float = -0.2
    foot_contact_height: float = 0.055
    foot_contact_softness: float = 0.01

    # Smooth stand-still gating for locomotion-only terms
    move_cmd_low: float = 0.05
    move_cmd_high: float = 0.15


class LocalGaitRewardFn:
    """Pre-indexed differentiable reward evaluator for ``LocalGaitWorldModelEnv``."""

    def __init__(
        self,
        cfg: LocalGaitRewardCfg,
        joint_names: list[str],
        default_joint_pos: Tensor,
        soft_joint_pos_limits: Tensor,
        dt: float,
        device: str | torch.device,
    ) -> None:
        self.cfg = cfg
        self.dt = float(dt)
        self.default_joint_pos = default_joint_pos.to(device)
        self.soft_joint_pos_limits = soft_joint_pos_limits.to(device)

        def _match(patterns: list[str]) -> Tensor:
            ids = [i for i, n in enumerate(joint_names) if any(re.fullmatch(p, n) for p in patterns)]
            return torch.tensor(ids, dtype=torch.long, device=device)

        self.track_joint_ids = torch.tensor(
            [joint_names.index(n) for n in G1_LOCAL_TRACK_JOINTS],
            dtype=torch.long,
            device=device,
        )
        self.hip_pitch_ids = torch.tensor(
            [joint_names.index("left_hip_pitch_joint"), joint_names.index("right_hip_pitch_joint")],
            dtype=torch.long,
            device=device,
        )
        self.opp_shoulder_pitch_ids = torch.tensor(
            [joint_names.index("right_shoulder_pitch_joint"), joint_names.index("left_shoulder_pitch_joint")],
            dtype=torch.long,
            device=device,
        )
        self.arm_joint_ids = _match([r".*_shoulder_.*_joint", r".*_elbow_joint", r".*_wrist_.*"])
        self.waist_joint_ids = _match([r"waist.*"])
        self.leg_dev_joint_ids = _match([r".*_hip_roll_joint", r".*_hip_yaw_joint"])

        # Analytic upper bound for critic V_max clamping.
        pos_max = (
            max(cfg.w_track_lin_vel_xy, 0.0)
            + max(cfg.w_track_ang_vel_z, 0.0)
            + max(cfg.w_alive, 0.0)
            + 4.0 * max(cfg.w_sd_ephs_tracking, 0.0)
            + max(cfg.w_shoulder_coordination, 0.0)
            + max(cfg.w_foot_clearance, 0.0)
        )
        self.max_step_reward = self.dt * pos_max

    @staticmethod
    def _smooth_l1(x: Tensor, eps: float = 1e-4) -> Tensor:
        return torch.sqrt(x.square() + eps) - (eps**0.5)

    def __call__(
        self,
        aux_state: Tensor,
        rep_state: Tensor,
        vel_cmd: Tensor,
        q_ref_hk: Tensor,
        foot_pos_w: Tensor,
        foot_lin_vel_w: Tensor,
        action: Tensor,
        last_action: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute ``(total_reward, term_dict)`` scaled by ``dt``.

        Args:
            aux_state: ``(B, 7)`` ``[root_pos_w(3), root_quat_w(4)]``.
            rep_state: ``(B, 10 + 2J)`` ``[z(1), g_b(3), v_b(3), w_b(3), qj(J), vj(J)]``.
            vel_cmd: ``(B, 3)`` ``[vx, vy, wz]`` in yaw-aligned base frame.
            q_ref_hk: ``(B, 4)`` detached SD-EPHS local target angles (rad).
            foot_pos_w: ``(B, 2, 3)`` world positions of left/right ankle_roll links.
            foot_lin_vel_w: ``(B, 2, 3)`` world linear velocities of left/right ankle_roll links.
            action: ``(B, A)`` current raw policy action.
            last_action: ``(B, A)`` previous raw policy action.
        """
        cfg = self.cfg
        z, g_b, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
        root_quat = aux_state[..., 3:7]

        # Velocity in gravity-aligned yaw frame (matches Isaac Lab track_lin_vel_xy_yaw_frame_exp).
        v_w = quat_apply(root_quat, v_b)
        v_yaw = quat_apply_inverse(yaw_quat(root_quat), v_w)

        upright_gate = torch.clamp(-g_b[..., 2], min=0.0, max=0.7) / 0.7
        cmd_speed = vel_cmd[..., 0].abs()
        move_gate = ((cmd_speed - cfg.move_cmd_low) / max(cfg.move_cmd_high - cfg.move_cmd_low, 1e-6)).clamp(0.0, 1.0)

        # 1. Velocity tracking & alive
        lin_vel_err = (vel_cmd[..., :2] - v_yaw[..., :2]).square().sum(dim=-1)
        r_lin_vel = torch.exp(-lin_vel_err / (cfg.std_track_lin_vel_xy**2)) * upright_gate

        ang_vel_err = (vel_cmd[..., 2] - w_b[..., 2]).square()
        r_ang_vel = torch.exp(-ang_vel_err / (cfg.std_track_ang_vel_z**2))

        r_alive = torch.ones_like(r_lin_vel)

        # 2. SD-EPHS 4-DoF local trajectory tracking (hip_pitch & knee)
        q_actual_hk = qj[..., self.track_joint_ids]
        r_sd_ephs = torch.exp(-(q_actual_hk - q_ref_hk.detach()).square() / cfg.std_sq_sd_ephs).sum(dim=-1) * move_gate

        # Contralateral hip-shoulder coordination
        hip_vel = vj[..., self.hip_pitch_ids]
        shoulder_vel = vj[..., self.opp_shoulder_pitch_ids]
        hip_dir = hip_vel / (hip_vel.abs() + cfg.shoulder_dir_smooth)
        r_shoulder_coord = torch.tanh(hip_dir * shoulder_vel / cfg.shoulder_vel_scale).mean(dim=-1) * move_gate

        # 3. Base posture & stability
        r_lin_vel_z = v_b[..., 2].square()
        r_ang_vel_xy = w_b[..., :2].square().sum(dim=-1)
        r_flat_ori = g_b[..., :2].square().sum(dim=-1)
        r_base_height = (z[..., 0] - cfg.target_base_height).square()

        # 4. Smoothness, limits, and remaining-joint soft posture regularization
        r_joint_vel = vj.square().sum(dim=-1)
        r_action_rate = (action - last_action).square().sum(dim=-1)

        lo, hi = self.soft_joint_pos_limits.unbind(-1)
        r_joint_limits = ((lo - qj).clamp(min=0.0) + (qj - hi).clamp(min=0.0)).sum(dim=-1)

        q_dev = qj - self.default_joint_pos
        r_dev_arms = self._smooth_l1(q_dev[..., self.arm_joint_ids]).sum(dim=-1)
        r_dev_waists = self._smooth_l1(q_dev[..., self.waist_joint_ids]).sum(dim=-1)
        r_dev_legs = self._smooth_l1(q_dev[..., self.leg_dev_joint_ids]).sum(dim=-1)

        # 5. Kinematic foot clearance & soft contact slip penalty
        foot_z = foot_pos_w[..., 2]  # (B, 2)
        foot_v_xy_norm = torch.sqrt(foot_lin_vel_w[..., :2].square().sum(dim=-1) + 1e-8)  # (B, 2)
        foot_z_err = (foot_z - cfg.foot_target_height).square()
        foot_v_tanh = torch.tanh(cfg.foot_clearance_tanh_mult * foot_v_xy_norm)
        r_foot_clearance = torch.exp(-(foot_z_err * foot_v_tanh).sum(dim=-1) / cfg.foot_clearance_std) * move_gate

        soft_contact = torch.sigmoid((cfg.foot_contact_height - foot_z) / cfg.foot_contact_softness)
        r_feet_slide = (soft_contact * foot_lin_vel_w[..., :2].square().sum(dim=-1)).sum(dim=-1)

        weighted = {
            "track_lin_vel_xy": cfg.w_track_lin_vel_xy * r_lin_vel,
            "track_ang_vel_z": cfg.w_track_ang_vel_z * r_ang_vel,
            "alive": cfg.w_alive * r_alive,
            "sd_ephs_tracking": cfg.w_sd_ephs_tracking * r_sd_ephs,
            "shoulder_coord": cfg.w_shoulder_coordination * r_shoulder_coord,
            "lin_vel_z": cfg.w_lin_vel_z_l2 * r_lin_vel_z,
            "ang_vel_xy": cfg.w_ang_vel_xy_l2 * r_ang_vel_xy,
            "flat_ori": cfg.w_flat_orientation_l2 * r_flat_ori,
            "base_height": cfg.w_base_height_l2 * r_base_height,
            "joint_vel": cfg.w_joint_vel_l2 * r_joint_vel,
            "action_rate": cfg.w_action_rate_l2 * r_action_rate,
            "joint_limits": cfg.w_joint_pos_limits * r_joint_limits,
            "dev_arms": cfg.w_joint_dev_arms * r_dev_arms,
            "dev_waists": cfg.w_joint_dev_waists * r_dev_waists,
            "dev_legs": cfg.w_joint_dev_legs * r_dev_legs,
            "foot_clearance": cfg.w_foot_clearance * r_foot_clearance,
            "feet_slide": cfg.w_feet_slide * r_feet_slide,
        }
        total = self.dt * sum(weighted.values())
        return total, weighted
