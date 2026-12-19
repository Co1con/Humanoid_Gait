# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 flat-terrain locomotion tasks."""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from isaaclab_assets.robots.unitree import G1_29DOF_CFG

from humanoid_gait_rl.assets import HUMANOID_GAIT_RL_ASSETS_DIR
from humanoid_gait_rl.planners import SDEPHSPlannerCfg

from ... import mdp
from ...gait_env_cfg import HumanoidGaitFlatEnvCfg

G1_29DOF_USD_PATH = HUMANOID_GAIT_RL_ASSETS_DIR / "g1_29dof" / "g1_29dof_rev_1_0.usd"
if not G1_29DOF_USD_PATH.is_file():
    raise FileNotFoundError(f"Missing Unitree G1 29-DoF USD asset: {G1_29DOF_USD_PATH}")

G1_29DOF_LOCOMOTION_CFG = G1_29DOF_CFG.copy()
G1_29DOF_LOCOMOTION_CFG.spawn.usd_path = str(G1_29DOF_USD_PATH)
G1_29DOF_LOCOMOTION_CFG.spawn.activate_contact_sensors = True
G1_29DOF_LOCOMOTION_CFG.init_state.pos = (0.0, 0.0, 0.80)
G1_29DOF_LOCOMOTION_CFG.init_state.rot = (0.0, 0.0, 0.0, 1.0)
G1_29DOF_LOCOMOTION_CFG.actuators.pop("hands", None)
G1_29DOF_LOCOMOTION_CFG.actuators["waist"].stiffness = 200.0
G1_29DOF_LOCOMOTION_CFG.actuators["waist"].damping = 5.0
G1_29DOF_LOCOMOTION_CFG.actuators["arms"].stiffness = 40.0
G1_29DOF_LOCOMOTION_CFG.actuators["arms"].damping = 1.0

_PLANNER_JOINTS = ("left_hip_pitch_joint", "left_knee_joint", "right_hip_pitch_joint", "right_knee_joint")


@configclass
class G1BaselineFlatEnvCfg(HumanoidGaitFlatEnvCfg):
    """G1 velocity tracking without reference trajectories."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = G1_29DOF_LOCOMOTION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class G1SDEPHSFlatEnvCfg(G1BaselineFlatEnvCfg):
    """G1 velocity tracking with SD-EPHS supervision and privileged references."""

    def __post_init__(self):
        super().__post_init__()
        planner = {"planner_cfg": SDEPHSPlannerCfg(), "cache_key": "sd_ephs"}
        self.rewards.planner_tracking = RewTerm(
            func=mdp.planner_joint_tracking,
            weight=0.5,
            params={**planner, "joint_names": _PLANNER_JOINTS, "sigma_sq": 0.05},
        )
        self.observations.policy.planner_joint_ref = ObsTerm(func=mdp.planner_joint_reference, params=planner)
        self.observations.critic.planner_joint_ref = ObsTerm(func=mdp.planner_joint_reference, params=planner)
