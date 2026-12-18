"""Unitree G1 flat-terrain configurations (Baseline & SD-EPHS local tracking).

Inherits the explicit top-level ``HumanoidGaitFlatEnvCfg`` template and only
populates Unitree G1 asset/joint names and planner-specific reward terms.
"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab_assets import G1_MINIMAL_CFG

from humanoid_gait_rl.planners import SDEPHSPlannerCfg
from humanoid_gait_rl.tasks.locomotion import mdp
from humanoid_gait_rl.tasks.locomotion.gait_env_cfg import HumanoidGaitFlatEnvCfg

G1_LOCAL_TRACK_JOINTS: tuple[str, str, str, str] = (
    "left_hip_pitch_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
)


@configclass
class G1BaselineEnvCfg(HumanoidGaitFlatEnvCfg):
    """Unitree G1 B0 Baseline: pure PPO velocity tracking (no gait planner)."""

    def __post_init__(self):
        super().__post_init__()

        # Robot asset
        self.scene.robot = replace(G1_MINIMAL_CFG, prim_path="{ENV_REGEX_NS}/Robot")

        # Robot-specific posture deviation regularizers (matches BSRL_Low_Limb_PPO)
        self.rewards.joint_deviation_arms = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.1,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        ".*_shoulder_.*_joint",
                        ".*_elbow_.*joint",
                    ],
                )
            },
        )
        self.rewards.joint_deviation_waists = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.5,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=["torso_joint"],
                )
            },
        )
        self.rewards.joint_deviation_legs = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-1.0,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"],
                )
            },
        )

        # Robot-specific foot & contact rewards
        self.rewards.feet_slide = RewTerm(
            func=mdp.feet_slide_contact,
            weight=-0.2,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
            },
        )
        self.rewards.feet_clearance = RewTerm(
            func=mdp.foot_clearance_reward,
            weight=1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
                "target_height": 0.10,
                "std": 0.05,
                "tanh_mult": 2.0,
                "command_name": "base_velocity",
            },
        )
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-1.0,
            params={
                "threshold": 1.0,
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]),
            },
        )


@configclass
class G1SDEPHSEnvCfg(G1BaselineEnvCfg):
    """Unitree G1 + SD-EPHS bilateral anti-phase local trajectory tracking."""

    def __post_init__(self):
        super().__post_init__()

        self.rewards.planner_joint_tracking = RewTerm(
            func=mdp.planner_joint_tracking,
            weight=0.5,
            params={
                "planner_cfg": SDEPHSPlannerCfg(
                    checkpoint_path="outputs/modeling/sd_ephs/flat_all_speed_w2r/student_checkpoint.pt",
                    k_cpl=0.35,
                    integrator="rk2",
                ),
                "joint_names": G1_LOCAL_TRACK_JOINTS,
                "command_name": "base_velocity",
                "std_sq": 0.1,
            },
        )
        self.rewards.shoulder_coordination = RewTerm(
            func=mdp.contralateral_shoulder_hip_coordination,
            weight=0.3,
            params={
                "hip_joint_names": ("left_hip_pitch_joint", "right_hip_pitch_joint"),
                "opp_shoulder_joint_names": ("right_shoulder_pitch_joint", "left_shoulder_pitch_joint"),
                "command_name": "base_velocity",
                "direction_smoothing": 0.1,
                "shoulder_velocity_scale": 0.1,
            },
        )


@configclass
class G1SDEPHSPlayEnvCfg(G1SDEPHSEnvCfg):
    """Playback / evaluation variant across the full 0 -> 2.0 m/s speed range."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.curriculum.velocity_stage = None
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 2.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)


# Keep template default class name pointing to the main SD-EPHS task
LocomotionEnvCfg = G1SDEPHSEnvCfg
