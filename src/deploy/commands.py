"""Planner-specific velocity commands for policy deployment."""

from abc import ABC, abstractmethod

import numpy as np


class CommandHandler(ABC):
    """Map user inputs to a planner's velocity command."""

    name: str

    @abstractmethod
    def clip_command(self, vx: float, vy: float, wz: float) -> np.ndarray:
        """Return the supported (vx, vy, wz) as a float32 vector."""

    @abstractmethod
    def describe(self, cmd: np.ndarray) -> str:
        """Format a clipped command for display."""


class SDEPHSCommandHandler(CommandHandler):
    """Forward locomotion and turning commands for SD-EPHS."""

    name = "sdephs"

    def clip_command(self, vx: float, vy: float, wz: float) -> np.ndarray:
        """Clamp forward and yaw speeds and disable lateral motion."""
        return np.array([np.clip(vx, 0.0, 2.0), 0.0, np.clip(wz, -0.5, 0.5)], dtype=np.float32)

    def describe(self, cmd: np.ndarray) -> str:
        """Show the gait stage and requested speeds."""
        vx, _, wz = np.asarray(cmd, dtype=np.float32)
        if vx <= np.float32(1.20):
            stage = "Walk"
        elif vx < np.float32(1.45):
            stage = "Transition"
        else:
            stage = "Run"
        return f"{stage}  vx={vx:.2f} m/s  wz={wz:+.2f} rad/s"


_HANDLERS = {"g1_sdephs": SDEPHSCommandHandler}


def resolve_command_handler(task_name: str) -> CommandHandler:
    """Look up the planner registered for a training task."""
    handler = _HANDLERS.get(task_name.lower())
    if handler is None:
        raise ValueError(
            f"Unknown deployment task {task_name!r}. Available: {', '.join(_HANDLERS)}"
        )
    return handler()
