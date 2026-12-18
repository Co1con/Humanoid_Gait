# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import humanoid_gait_rl.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "HumanoidGaitRl-Locomotion-G1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "humanoid_gait_rl.tasks.locomotion.config.g1.env_cfg:LocomotionEnvCfg",
            "default_agent": "rsl_rl",
        },
        "HumanoidGaitRl-Locomotion-G1-Baseline": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "humanoid_gait_rl.tasks.locomotion.config.g1.env_cfg:G1BaselineEnvCfg",
            "default_agent": "rsl_rl",
        },
        "HumanoidGaitRl-Locomotion-G1-SDEPHS": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "humanoid_gait_rl.tasks.locomotion.config.g1.env_cfg:G1SDEPHSEnvCfg",
            "default_agent": "rsl_rl",
        },
        "HumanoidGaitRl-Locomotion-G1-SDEPHS-Play": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "humanoid_gait_rl.tasks.locomotion.config.g1.env_cfg:G1SDEPHSPlayEnvCfg",
            "default_agent": "rsl_rl",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        assert spec.kwargs["default_agent"] == expected_values["default_agent"]
