"""Unitree G1 29-DoF flat-terrain environment config for local gait WM training.

Builds on ``mjlab``'s native ``unitree_g1_flat_env_cfg`` without modifying any
upstream files, while exposing exact observation groups required by SuperMimic's
``GenCoordRepresentation``:
  - ``actor``: 93-dim pure proprioception ``[g_b(3), w_b(3), qj_rel(29), vj(29), a_prev(29)]``
  - ``state``: 71-dim full generalized state ``[root_pos(3), root_quat(4), qj(29), v_w(3), w_w(3), vj(29)]``
  - ``cmd``:   3-dim velocity command ``[vx, vy, wz]``
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

_ROBOT_CFG = SceneEntityCfg("robot")


def _make_asset_obs_fn(attr_name: str, *, subtract_origins: bool = False):
    def fn(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT_CFG) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        val = getattr(asset.data, attr_name)
        return val - env.scene.env_origins if subtract_origins else val

    return fn


_root_pos = _make_asset_obs_fn("root_link_pos_w", subtract_origins=True)
_root_ori = _make_asset_obs_fn("root_link_quat_w")
_root_lin_vel = _make_asset_obs_fn("root_link_lin_vel_w")
_root_ang_vel = _make_asset_obs_fn("root_link_ang_vel_w")
_joint_pos = _make_asset_obs_fn("joint_pos")
_joint_vel = _make_asset_obs_fn("joint_vel")


def _base_height_below(
    env: ManagerBasedRlEnv,
    min_height: float = 0.45,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return asset.data.root_link_pos_w[:, 2] < min_height


def local_gait_g1_flat_env_cfg(
    *,
    play: bool = False,
    lin_vel_x: tuple[float, float] = (0.0, 0.4),
    ang_vel_z: tuple[float, float] = (-0.3, 0.3),
    rel_standing_envs: float = 0.02,
    min_base_height: float = 0.45,
) -> ManagerBasedRlEnvCfg:
    """Create a 29-DoF G1 flat velocity environment aligned with SuperMimic GenCoord.

    Lateral velocity ``lin_vel_y`` is fixed to ``(0.0, 0.0)``; ``lin_vel_x`` and
    ``ang_vel_z`` start from Stage 1 and are expanded by the velocity curriculum
    up to ``(0.0, 2.0)`` m/s and ``(-0.5, 0.5)`` rad/s.
    """
    cfg = unitree_g1_flat_env_cfg(play=play)

    # Raise MuJoCo-Warp solver limits from (10, 20) to (30, 40) so early falls
    # and high-speed running impacts produce clean contact dynamics for the WM.
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 40

    # Configure velocity command ranges (vx-only forward speed + PPO wz range).
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = lin_vel_x
    twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
    twist_cmd.ranges.ang_vel_z = ang_vel_z
    twist_cmd.rel_standing_envs = rel_standing_envs
    twist_cmd.rel_world_envs = 0.0
    twist_cmd.rel_forward_envs = 0.0
    twist_cmd.heading_command = False
    twist_cmd.ranges.heading = None

    # Pure proprioception matching GenCoordRepresentation.compute_wm_obs order:
    # [projected_gravity(3), base_ang_vel(3), joint_pos_rel(29), joint_vel(29), last_action(29)]
    actor_obs = ObservationGroupCfg(
        terms={
            "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
            "base_ang_vel": ObservationTermCfg(func=envs_mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}),
            "joint_pos": ObservationTermCfg(func=envs_mdp.joint_pos_rel),
            "joint_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel),
            "actions": ObservationTermCfg(func=envs_mdp.last_action),
        },
        concatenate_terms=True,
        enable_corruption=False,  # noise is injected uniformly via GenCoordRepresentation.add_proprio_noise
    )

    # Full generalized state matching GenCoordRepresentation.represent order:
    # [root_pos(3), root_quat(4), qj(29), root_lin_vel(3), root_ang_vel(3), vj(29)]
    state_obs = ObservationGroupCfg(
        terms={
            "root_pos": ObservationTermCfg(func=_root_pos),
            "root_ori": ObservationTermCfg(func=_root_ori),
            "joint_pos": ObservationTermCfg(func=_joint_pos),
            "root_lin_vel": ObservationTermCfg(func=_root_lin_vel),
            "root_ang_vel": ObservationTermCfg(func=_root_ang_vel),
            "joint_vel": ObservationTermCfg(func=_joint_vel),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    cmd_obs = ObservationGroupCfg(
        terms={
            "twist": ObservationTermCfg(
                func=envs_mdp.generated_commands,
                params={"command_name": "twist"},
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    cfg.observations = {
        "actor": actor_obs,
        "state": state_obs,
        "cmd": cmd_obs,
    }

    # Add physical base-height termination alongside fell_over & time_out.
    cfg.terminations["base_height"] = TerminationTermCfg(
        func=_base_height_below,
        params={"min_height": min_base_height},
    )

    # Disable velocity curriculum on flat terrain (we sample the full configured range directly).
    cfg.curriculum = {}

    return cfg
