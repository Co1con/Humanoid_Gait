"""Interfaces for stateful, batched gait reference generators."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

try:
    from isaaclab.utils import configclass
except ModuleNotFoundError as error:
    if error.name != "isaaclab":
        raise
    # Standalone PyTorch use outside the Isaac Lab environment.
    from dataclasses import dataclass as configclass


@configclass
class BaseGaitPlannerCfg:
    """Configuration for a gait planner."""

    def build(self, device: str) -> BaseGaitPlanner:
        """Construct the configured planner on the requested device."""
        raise NotImplementedError


class BaseGaitPlanner(nn.Module, ABC):
    """Generate joint references for independent environments."""

    @abstractmethod
    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset only the selected environments."""

    def current_reference(self, env_ids: torch.Tensor) -> torch.Tensor | None:
        """Return (len(env_ids), 4) radians in robot joint order, or None before initialization."""
        return None

    @abstractmethod
    def step(self, lin_vel_x: torch.Tensor, ang_vel_z: torch.Tensor, dt: float) -> torch.Tensor:
        """Advance by dt seconds given forward (m/s) and yaw (rad/s) commands.

        Returns:
            A (num_envs, 4) tensor of radians in robot joint order
            [left_hip_pitch, left_knee, right_hip_pitch, right_knee].
        """
