# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the G1 task and PPO entry points without starting a simulator."""

import gymnasium as gym
import pytest

import humanoid_gait_rl.tasks  # noqa: F401


@pytest.mark.parametrize(
    ("task_id", "env_class"),
    [
        ("HumanoidGaitRl-Locomotion-G1-Baseline", "G1BaselineFlatEnvCfg"),
        ("HumanoidGaitRl-Locomotion-G1-SDEPHS", "G1SDEPHSFlatEnvCfg"),
    ],
)
def test_task_registrations(task_id: str, env_class: str):
    """Both variants use the manager-based environment and the G1 PPO runner."""
    spec = gym.spec(task_id)
    module = "humanoid_gait_rl.tasks.locomotion.config.g1"
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.disable_env_checker
    assert spec.kwargs["env_cfg_entry_point"] == f"{module}.env_cfg:{env_class}"
    assert spec.kwargs["default_agent"] == "rsl_rl"
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == f"{module}.agents.rsl_rl_ppo_cfg:PPORunnerCfg"
