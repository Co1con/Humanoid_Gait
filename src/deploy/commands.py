"""Velocity commands for policy deployment."""

from abc import ABC, abstractmethod

import numpy as np


class CommandHandler(ABC):
    """Map user inputs to a policy's velocity command."""

    name: str

    @abstractmethod
    def clip_command(self, vx: float, vy: float, wz: float) -> np.ndarray:
        """Return the supported (vx, vy, wz) as a float32 vector."""

    @abstractmethod
    def stage(self, cmd: np.ndarray) -> str:
        """Return the gait stage for a clipped command."""

    def describe(self, cmd: np.ndarray) -> str:
        """Format a clipped command for display."""
        vx, _, wz = np.asarray(cmd, dtype=np.float32)
        return f"{self.stage(cmd)}  vx={vx:.2f} m/s  wz={wz:+.2f} rad/s"


class SDEPHSCommandHandler(CommandHandler):
    """Forward locomotion and turning commands for flat-terrain G1 policies."""

    name = "sdephs"

    def clip_command(self, vx: float, vy: float, wz: float) -> np.ndarray:
        """Clamp forward and yaw speeds and disable lateral motion."""
        return np.array(
            [np.clip(vx, 0.0, 2.5), 0.0, np.clip(wz, -0.5, 0.5)], dtype=np.float32
        )

    def stage(self, cmd: np.ndarray) -> str:
        """Classify the requested forward speed."""
        vx = np.float32(cmd[0])
        if vx <= np.float32(5.0 / 3.6):
            return "Walk"
        if vx < np.float32(6.0 / 3.6):
            return "Transition"
        return "Run"


_HANDLERS = {
    "g1_baseline": SDEPHSCommandHandler,
    "g1_heuristic": SDEPHSCommandHandler,
    "g1_dwl": SDEPHSCommandHandler,
    "g1_ellipse_phs": SDEPHSCommandHandler,
    "g1_sdephs": SDEPHSCommandHandler,
}


def resolve_command_handler(task_name: str) -> CommandHandler:
    """Resolve an exact task name or an underscore-delimited variant."""
    name = task_name.lower()
    if name in _HANDLERS:
        return _HANDLERS[name]()
    for key, handler in _HANDLERS.items():
        if name.startswith(key + "_"):
            return handler()
    raise ValueError(f"Unknown deployment task {task_name!r}. Available: {', '.join(_HANDLERS)}")
