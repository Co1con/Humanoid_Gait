"""Sagittal reflection for flat-terrain RSL-RL batches."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tensordict import TensorDict

    from isaaclab.envs import ManagerBasedRLEnv


_VECTOR_SIGNS = {
    "base_lin_vel": (1, -1, 1),
    "base_ang_vel": (-1, 1, -1),
    "projected_gravity": (1, -1, 1),
    "velocity_commands": (1, -1, -1),
}
_JOINT_TERMS = {"joint_pos_rel", "joint_vel_rel", "joint_effort", "last_action"}


def _opposite(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name.removeprefix("left_")
    if name.startswith("right_"):
        return "left_" + name.removeprefix("right_")
    return name


def _height_permutation(env: ManagerBasedRLEnv) -> list[int]:
    """Reflect y in the flattened meshgrid used by Isaac Lab's grid_pattern."""
    cfg = env.scene["height_scanner"].cfg.pattern_cfg
    nx, ny = (torch.arange(-s / 2, s / 2 + 1.0e-9, cfg.resolution).numel() for s in cfg.size)
    indices = torch.arange(nx * ny)
    # meshgrid(indexing="xy") stores x contiguously, "yx" uses indexing="ij".
    if cfg.ordering == "xy":
        return indices.view(ny, nx).flip(0).flatten().tolist()
    return indices.view(nx, ny).flip(1).flatten().tolist()


def _mirror_map(env: ManagerBasedRLEnv, group: str) -> tuple[list[int], list[int]]:
    """Build one signed permutation for an entire observation group or action."""
    if not hasattr(env, "_gait_joint_mirror"):
        names = env.scene["robot"].data.joint_names
        indices = {name: i for i, name in enumerate(names)}
        perm = [indices[_opposite(name)] for name in names]
        signs = [-1 if name.endswith(("_roll_joint", "_yaw_joint")) else 1 for name in names]
        env._gait_joint_mirror = perm, signs
    if group == "actions":
        return env._gait_joint_mirror

    manager = env.observation_manager
    permutation, signs = [], []
    for term, shape in zip(manager.active_terms[group], manager.group_obs_term_dim[group], strict=True):
        if term in _JOINT_TERMS:
            local, factors = env._gait_joint_mirror
        elif term in _VECTOR_SIGNS:
            local, factors = range(3), _VECTOR_SIGNS[term]
        elif term == "planner_joint_ref":
            local, factors = [2, 3, 0, 1], [1] * 4
        elif term == "gait_phase":
            local, factors = [0, 1], [-1, -1]
        elif term == "height_scanner":
            local = _height_permutation(env)
            factors = [1] * len(local)
        else:
            raise ValueError(f"No mirror rule for {group}.{term}.")
        if math.prod(shape) != len(local):
            raise ValueError(f"Expected {len(local)} features for {group}.{term}, got {shape}.")
        start = len(permutation)
        permutation.extend(start + i for i in local)
        signs.extend(factors)
    return permutation, signs


def _mirror(env: ManagerBasedRLEnv, group: str, values: torch.Tensor) -> torch.Tensor:
    """Cache device indices so each reflection needs only one gather and multiply."""
    if not hasattr(env, "_gait_mirrors"):
        env._gait_mirrors = {}
    key = (group, values.device, values.dtype)
    if key not in env._gait_mirrors:
        indices, signs = _mirror_map(env, group)
        env._gait_mirrors[key] = torch.tensor(indices, device=values.device), values.new_tensor(signs)
    indices, signs = env._gait_mirrors[key]
    if values.shape[-1] != len(indices):
        raise ValueError(f"Expected {len(indices)} {group} features, got {values.shape[-1]}.")
    return values.index_select(-1, indices) * signs


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Append mirrored observations and actions after the original batch."""
    env = env.unwrapped
    augmented = None
    if obs is not None:
        augmented = obs.repeat(2)
        for group in ("policy", "critic"):
            if group in obs:
                augmented[group][obs.batch_size[0] :] = _mirror(env, group, obs[group])
    if actions is not None:
        actions = torch.cat((actions, _mirror(env, "actions", actions)), dim=0)
    return augmented, actions
