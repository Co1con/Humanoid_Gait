# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gymnasium registrations for flat-terrain G1 locomotion."""

import gymnasium as gym

from . import agents

for variant in ("Baseline", "Heuristic", "DWL", "SDEPHS"):
    gym.register(
        id=f"HumanoidGaitRl-Locomotion-G1-{variant}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:G1{variant}FlatEnvCfg",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        },
    )
