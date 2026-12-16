"""Differentiable world-model environment and minimal proprioceptive actor for local gait."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from supermimic.models import Dynamics, _CudaGraphNormalization, build_mlp
from supermimic.representations import GenCoordRepresentation
from supermimic.utils.gencoord_helpers import decompose_rep_state
from tensordict import TensorDict
from torch import Tensor

from src.training.local_gait.bilateral_ref import BilateralLocalRefGenerator
from src.training.local_gait.rewards import LocalGaitRewardFn


class ProprioVelocityActor(nn.Module):
    """Minimal deployable actor: ``(proprio_history, vel_cmd) -> action``.

    Takes only onboard proprioception (93-dim per frame) and a 3-dim velocity
    command ``[vx, vy, wz]``. No reference trajectory, no global position, and
    no online ODE integration are needed at deployment time.
    """

    def __init__(
        self,
        proprio_dim: int,
        cmd_dim: int,
        action_dim: int,
        history_length: int = 1,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
    ) -> None:
        super().__init__()
        self.proprio_dim = proprio_dim
        self.cmd_dim = cmd_dim
        self.action_dim = action_dim
        self.history_length = history_length

        self.proprio_normalizer = _CudaGraphNormalization(proprio_dim)
        self.cmd_normalizer = _CudaGraphNormalization(cmd_dim)
        self.net = build_mlp(
            history_length * proprio_dim + cmd_dim,
            hidden_dims,
            output_dim=action_dim,
        )

    def forward_tensors(self, history: Tensor, cmd: Tensor) -> Tensor:
        """Pure-tensor forward path (used directly for ONNX export & hardware deploy)."""
        h_norm = self.proprio_normalizer(history).flatten(1)
        c_norm = self.cmd_normalizer(cmd)
        return self.net(torch.cat([h_norm, c_norm], dim=-1))

    def forward(self, obs_td: TensorDict) -> Tensor:
        return self.forward_tensors(obs_td["history"], obs_td["cmd"])

    def normalizers(self) -> list[_CudaGraphNormalization]:
        return [self.proprio_normalizer, self.cmd_normalizer]


class LocalGaitWorldModelEnv:
    """Differentiable imagination environment backed by SuperMimic's ``Dynamics``.

    At each step:
      1. Queries the frozen ``BilateralLocalRefGenerator`` (stop-gradient) on
         the current 4 hip/knee angles + velocity command to obtain ``q_ref``.
      2. Steps the learned ``Dynamics`` forward to predict next ``(aux, rep)``.
      3. Computes foot kinematics via ``GenCoordRepresentation.fk``.
      4. Evaluates differentiable hybrid locomotion + 4-DoF local tracking reward
         and smooth physical fall termination probability.
    """

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        ref_generator: BilateralLocalRefGenerator,
        reward_fn: LocalGaitRewardFn,
        *,
        history_length: int = 1,
        min_base_height: float = 0.45,
        max_tilt_deg: float = 60.0,
        termination_softness: float = 0.05,
    ) -> None:
        self.dynamics = dynamics
        self.representation = representation
        self.ref_generator = ref_generator
        self.reward_fn = reward_fn
        self.history_length = history_length
        self.max_step_reward = reward_fn.max_step_reward

        self._min_base_height = float(min_base_height)
        self._min_gravity_z = -math.cos(math.radians(max_tilt_deg))
        self._termination_softness = float(termination_softness)
        self._track_joint_ids = reward_fn.track_joint_ids

        # Runtime state populated on reset()
        self.aux_state: Tensor
        self.rep_state: Tensor
        self.joint_state: Tensor
        self.last_actions: Tensor
        self.sim_ctx: Tensor
        self.cmd: Tensor
        self._past_sensors: Tensor
        self._latest_sensor: Tensor
        self.last_reward_terms: dict[str, Tensor] = {}

    def reset(self, batch: TensorDict) -> TensorDict:
        full_states = batch["state"]
        self.aux_state = self.representation.extract_aux_state(full_states).detach()
        self.rep_state = self.representation.represent(full_states).detach()
        self.joint_state = self.representation.joint_state(self.rep_state)
        self.last_actions = batch["prev_action"].detach()
        self.sim_ctx = batch["sim_ctx"].detach()
        self.cmd = batch["cmd"].detach()

        if self.history_length > 1:
            self._past_sensors = self._warmstart_past_sensors(batch)
        self._latest_sensor = self._synth_sensor()
        return self.get_observations()

    def step(self, actions: Tensor) -> tuple[TensorDict, Tensor, Tensor]:
        # 1. Stop-gradient 1-step SD-EPHS local reference from pre-step 4-DoF hip/knee state.
        qj_pre, _ = self.joint_state.chunk(2, dim=-1)
        q_hk_pre = qj_pre[..., self._track_joint_ids]
        q_ref_hk, _ = self.ref_generator.step(q_hk_pre, self.cmd, self.representation.dt)

        # 2. Differentiable world-model step.
        self.aux_state, self.rep_state = self.dynamics(
            self.rep_state, actions, self.aux_state, self.sim_ctx
        )
        self.joint_state = self.representation.joint_state(self.rep_state)

        # 3. Differentiable foot kinematics (2 feet: left & right ankle_roll_link).
        foot_pos_w, _, foot_lin_vel_w, _ = self.representation.world_frame_bodies(
            self.aux_state, self.rep_state
        )

        # 4. Smooth fall termination & differentiable hybrid reward.
        term_prob = self._compute_term_prob(self.rep_state)
        rewards, term_dict = self.reward_fn(
            aux_state=self.aux_state,
            rep_state=self.rep_state,
            vel_cmd=self.cmd,
            q_ref_hk=q_ref_hk,
            foot_pos_w=foot_pos_w,
            foot_lin_vel_w=foot_lin_vel_w,
            action=actions,
            last_action=self.last_actions,
        )
        self.last_reward_terms = {k: v.mean().detach() for k, v in term_dict.items()}
        self.last_actions = actions

        # 5. Advance proprioception history ring.
        if self.history_length > 1:
            self._past_sensors = torch.cat(
                [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
            )
        self._latest_sensor = self._synth_sensor()

        return self.get_observations(), rewards, term_prob

    def _synth_sensor(self) -> Tensor:
        return self.representation.synth_actor_sensor(
            self.rep_state, self.joint_state, self.last_actions, self.sim_ctx, noisy=True
        )

    def get_observations(self) -> TensorDict:
        history = self._latest_sensor.unsqueeze(1)
        if self.history_length > 1:
            history = torch.cat([self._past_sensors, history], dim=1)
        critic = torch.cat([self.rep_state, self.cmd, self.sim_ctx], dim=-1)
        return TensorDict(
            {"history": history, "cmd": self.cmd, "critic": critic},
            batch_size=self.cmd.shape[:1],
        )

    def _compute_term_prob(self, rep_state: Tensor) -> Tensor:
        """Smooth fall probability based on absolute root height & torso tilt."""
        z, g_b, _, _, _, _ = decompose_rep_state(rep_state)
        # g_b[..., 2] is -1.0 when perfectly upright and increases toward 0 when tilting.
        height_violation = (self._min_base_height - z[..., 0]) / 0.15
        tilt_violation = (g_b[..., 2] - self._min_gravity_z) / 0.25
        severity = torch.maximum(height_violation, tilt_violation)
        return torch.sigmoid(severity / self._termination_softness)

    def _warmstart_past_sensors(self, batch: TensorDict) -> Tensor:
        noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
        pad = batch["pad_mask"][:, :-1]
        first_real = (~pad).int().argmax(dim=1)
        shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
        return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)
