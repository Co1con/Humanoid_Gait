"""Phase-free local gait tracking with SuperMimic differentiable world model."""

from src.training.local_gait.bilateral_ref import (
    G1_LOCAL_TRACK_JOINTS,
    BilateralLocalRefCfg,
    BilateralLocalRefGenerator,
)

__all__ = [
    "G1_LOCAL_TRACK_JOINTS",
    "BilateralLocalRefCfg",
    "BilateralLocalRefGenerator",
]
