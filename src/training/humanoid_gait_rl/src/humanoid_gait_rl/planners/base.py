"""Abstract interface for pluggable local gait planners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class GaitPlannerCfg:
    """Base configuration shared by all local gait planners.

    Velocity-to-gait piecewise boundaries (forward velocity ``vx`` only, ``vy = 0``):
      - ``[0.0, walk_vx_max]``: Walk (``gait = 0.0``)
      - ``(walk_vx_max, run_vx_min)``: Linear Walk->Run transition (``gait: 0.0 -> 1.0``)
      - ``[run_vx_min, run_vx_max]``: Run (``gait = 1.0``)
    """

    walk_vx_max: float = 1.20
    run_vx_min: float = 1.45
    run_vx_max: float = 2.00

    def build(self, device: str | torch.device) -> "GaitPlanner":
        raise NotImplementedError("Subclasses must implement GaitPlannerCfg.build(device).")


class GaitPlanner(nn.Module, ABC):
    """Stop-gradient GPU local trajectory generator for bipedal locomotion."""

    @property
    @abstractmethod
    def num_tracked_joints(self) -> int:
        """Number of tracked joints output per environment."""

    def reset(self, env_ids: Tensor | None = None) -> None:
        """Optional reset hook for stateful planners (no-op for phase-free oscillators)."""
        del env_ids

    @abstractmethod
    @torch.no_grad()
    def step(
        self,
        q_tracked_rad: Tensor,
        vel_cmd: Tensor,
        dt: float,
    ) -> tuple[Tensor, Tensor]:
        """Advance current tracked joint angles ``(B, D)`` by ``dt`` -> ``(q_ref, dq_ref)``."""
