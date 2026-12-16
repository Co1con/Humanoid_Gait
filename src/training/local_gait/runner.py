"""Training runner for local gait tracking with SuperMimic's differentiable WM.

Reuses SuperMimic's ``GenCoordRepresentation``, ``Dynamics``, ``ReplayBuffer``,
``SimContext``, ``WorldModelLearner``, and ``gae_returns`` without modifying
any upstream repository files.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from supermimic.learners.learner_utils import _optimize_step, build_optimizers
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg, gae_returns
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import GenCoordRepresentation
from supermimic.sim_context import SimContext
from supermimic.utils.helpers import extract_action_scale_offset
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

from src.training.local_gait.bilateral_ref import (
    BilateralLocalRefCfg,
    BilateralLocalRefGenerator,
)
from src.training.local_gait.rewards import LocalGaitRewardCfg, LocalGaitRewardFn
from src.training.local_gait.wm_env import LocalGaitWorldModelEnv, ProprioVelocityActor

_FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


def configure_platform_compile(*, disable_compile: bool | None = None) -> None:
    """Disable torch.compile on Windows (no triton) so upstream learners run cleanly."""
    if disable_compile is None:
        disable_compile = sys.platform.startswith("win")
    if disable_compile:
        torch._dynamo.config.disable = True


def _format_hms(seconds: float) -> str:
    """Format duration in seconds as HH:MM:SS."""
    secs = max(int(round(seconds)), 0)
    hours, rem = divmod(secs, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


@dataclass
class VelocityCurriculumCfg:
    """Three-stage forward-velocity curriculum (0 -> 1.2 -> 1.45 -> 2.0 m/s).

    - Stage 1 (Walk, gait=0):       vx in [0.0, 1.20] m/s, wz in [-0.3, 0.3] rad/s
    - Stage 2 (Transition, 0 -> 1): vx in [0.0, 1.45] m/s, wz in [-0.4, 0.4] rad/s
    - Stage 3 (Run, gait=1):        vx in [0.0, 2.00] m/s, wz in [-0.5, 0.5] rad/s

    Within each stage, ``vx_max`` increases by ``+0.20 m/s`` (capped at the
    current stage ceiling) whenever real-sim velocity tracking exceeds
    ``vel_track_threshold`` and episodes survive at least ``min_ep_len`` steps.
    """

    enabled: bool = True
    init_vx_max: float = 0.40
    stage_vx_caps: tuple[float, ...] = (1.20, 1.45, 2.00)
    stage_wz_caps: tuple[float, ...] = (0.30, 0.40, 0.50)
    vx_step: float = 0.20
    check_interval: int = 50
    min_iters_per_step: int = 100
    vel_track_threshold: float = 0.75
    min_ep_len: float = 150.0


class VelocityCurriculum:
    """Stateful manager for macro-stage + micro-step velocity expansion."""

    def __init__(self, cfg: VelocityCurriculumCfg, env: ManagerBasedRlEnv) -> None:
        self.cfg = cfg
        self.env = env
        self.stage_idx = 0
        self.vx_max = min(cfg.init_vx_max, cfg.stage_vx_caps[0])
        self.wz_max = cfg.stage_wz_caps[0]
        self._last_advance_iter = 0
        self._apply_to_env()

    @property
    def stage_num(self) -> int:
        return self.stage_idx + 1

    def _apply_to_env(self) -> None:
        twist_cmd = self.env.command_manager.get_term("twist")
        twist_cmd.cfg.ranges.lin_vel_x = (0.0, float(self.vx_max))
        twist_cmd.cfg.ranges.lin_vel_y = (0.0, 0.0)
        twist_cmd.cfg.ranges.ang_vel_z = (-float(self.wz_max), float(self.wz_max))

    def maybe_advance(
        self, iteration: int, mean_vel_track: float, mean_ep_len: float
    ) -> bool:
        cfg = self.cfg
        if not cfg.enabled:
            return False
        if iteration - self._last_advance_iter < cfg.min_iters_per_step:
            return False
        if mean_vel_track < cfg.vel_track_threshold or mean_ep_len < cfg.min_ep_len:
            return False

        stage_cap = cfg.stage_vx_caps[self.stage_idx]
        if self.vx_max < stage_cap - 1e-6:
            self.vx_max = round(min(self.vx_max + cfg.vx_step, stage_cap), 4)
        elif self.stage_idx + 1 < len(cfg.stage_vx_caps):
            self.stage_idx += 1
            new_cap = cfg.stage_vx_caps[self.stage_idx]
            self.vx_max = round(min(self.vx_max + cfg.vx_step, new_cap), 4)
            self.wz_max = cfg.stage_wz_caps[self.stage_idx]
        else:
            return False

        self._last_advance_iter = iteration
        self._apply_to_env()
        print(
            f"[Curriculum] Iter {iteration} -> Stage {self.stage_num} | "
            f"vx_max={self.vx_max:.2f} m/s (cap={cfg.stage_vx_caps[self.stage_idx]:.2f}), "
            f"wz=±{self.wz_max:.2f} rad/s "
            f"(vel_track={mean_vel_track:.3f}, ep_len={mean_ep_len:.1f})"
        )
        return True


@dataclass
class LocalGaitRunnerCfg:
    """Top-level training hyperparameters (sized conservatively for 8 GiB GPUs)."""

    run_name: str = "g1_sd_ephs_wm"
    log_root: str = "outputs/training/local_gait"
    seed: int = 42
    max_iterations: int = 20000
    log_interval: int = 20
    save_interval: int = 500

    # Buffer & architecture
    buffer_size: int = 1024
    history_length: int = 1
    collect_steps_per_iter: int = 4
    replay_ratio: int = 2
    dynamics_hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (256, 128)

    # Real-sim exploration noise (prevents WM distribution-shift exploitation)
    explore_noise_init: float = 0.10
    explore_noise_final: float = 0.01
    explore_decay_iters: int = 8000
    action_clip: float = 10.0

    # Termination thresholds inside imagination
    min_base_height: float = 0.45
    max_tilt_deg: float = 60.0
    termination_softness: float = 0.05

    # Sub-configs
    curriculum: VelocityCurriculumCfg = field(default_factory=VelocityCurriculumCfg)
    ref: BilateralLocalRefCfg = field(default_factory=BilateralLocalRefCfg)
    reward: LocalGaitRewardCfg = field(default_factory=LocalGaitRewardCfg)
    wm: WorldModelLearnerCfg = field(
        default_factory=lambda: WorldModelLearnerCfg(
            lr=2e-4,
            num_batches=4,
            batch_size=512,
            horizon=8,
        )
    )
    policy: ActorCriticPolicyLearnerCfg = field(
        default_factory=lambda: ActorCriticPolicyLearnerCfg(
            lr=2e-4,
            num_batches=1,
            batch_size=512,
            horizon=16,
            gamma=0.99,
            lam=0.95,
            survival_masking=True,
        )
    )


class LocalGaitPolicyLearner:
    """BPTT + GAE Actor-Critic learner for ``LocalGaitWorldModelEnv``."""

    def __init__(
        self,
        actor: ProprioVelocityActor,
        critic: nn.Module,
        wm_env: LocalGaitWorldModelEnv,
        cfg: ActorCriticPolicyLearnerCfg,
        device: str = "cpu",
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.wm_env = wm_env
        self.cfg = cfg
        self.actor_params = list(actor.parameters())
        self.critic_params = list(critic.parameters())
        self.actor_optimizers = build_optimizers(
            [actor], cfg.lr, betas=(0.9, cfg.beta2), device=device
        )
        self.critic_optimizers = build_optimizers([critic], cfg.lr, device=device)
        self._v_max = wm_env.max_step_reward / max(1.0 - cfg.gamma, 1e-4)

    def update(self, starts: list[TensorDict]) -> dict[str, float]:
        self.actor.train()
        self.wm_env.dynamics.eval()
        self.wm_env.dynamics.requires_grad_(False)
        self.wm_env.representation.eval()
        self.wm_env.representation.requires_grad_(False)

        totals: dict[str, torch.Tensor] = {}
        for start in starts:
            stats = self._train_batch(start)
            for k, v in stats.items():
                totals[k] = totals[k] + v if k in totals else v

        n = max(len(starts), 1)
        out: dict[str, float] = {}
        ret_val = totals.pop("return") / self.cfg.horizon / n / self.wm_env.representation.dt
        out["Policy/reward_rate"] = float(ret_val.item())
        for k, v in totals.items():
            out[f"Policy/{k}"] = float((v / n).item())
        for k, v in self.wm_env.last_reward_terms.items():
            out[f"Reward/{k}"] = float(v.item())
        return out

    def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        obs = self.wm_env.reset(start)
        ret = torch.zeros(obs.shape[0], device=obs["cmd"].device)
        survival = torch.ones_like(ret)
        rollout: list[TensorDict] = []

        for t in range(cfg.horizon):
            with torch.autocast("cuda", torch.bfloat16, enabled=obs["cmd"].is_cuda):
                actions = self.actor(obs).float()
            next_obs, reward, term_prob = self.wm_env.step(actions)
            step_td = TensorDict(
                {"critic": obs["critic"], "reward": reward, "done": term_prob},
                batch_size=reward.shape,
            ).detach()
            rollout.append(step_td)
            ret = ret + (cfg.gamma**t) * survival * reward
            if cfg.survival_masking:
                survival = survival * (1.0 - term_prob)
            obs = next_obs

        # Critic bootstrap at terminal imagined state
        self.critic.requires_grad_(False)
        last_val = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
        alive = survival if cfg.survival_masking else (1.0 - term_prob)
        ret = ret + (cfg.gamma**cfg.horizon) * last_val * alive

        loss = (-ret).mean()
        grad_norm = _optimize_step(
            self.actor_optimizers, loss, self.actor_params, 1.0, cfg.grad_clip_value
        )

        # Fit critic via GAE on the imagined rollout
        steps = torch.stack(rollout)
        with torch.no_grad():
            values = self.critic(steps["critic"])
            last_v = self.critic(obs["critic"])
        returns = gae_returns(
            values,
            last_v,
            steps["reward"].unsqueeze(-1),
            steps["done"].unsqueeze(-1),
            cfg.gamma,
            cfg.lam,
        ).clamp(max=self._v_max)

        c_obs = steps["critic"].flatten(0, 1)
        c_ret = returns.flatten(0, 1)
        n_chunks = 4
        usable = (len(c_ret) // n_chunks) * n_chunks
        perm = torch.randperm(usable, device=c_ret.device).view(n_chunks, -1)
        self.critic.requires_grad_(True)
        v_losses: list[torch.Tensor] = []
        for _ in range(5):
            for idx in perm:
                v_loss = (c_ret[idx] - self.critic(c_obs[idx])).pow(2).mean()
                _optimize_step(self.critic_optimizers, v_loss, self.critic_params, max_norm=1.0)
                v_losses.append(v_loss.detach())

        return {
            "return": ret.mean().detach(),
            "step_reward": (steps["reward"].mean() / self.wm_env.representation.dt).detach(),
            "grad_norm": grad_norm.detach() if grad_norm is not None else torch.tensor(0.0, device=ret.device),
            "value_loss": torch.stack(v_losses).mean(),
            "mean_term_prob": steps["done"].mean().detach(),
        }


class LocalGaitRunner:
    """Orchestrates real-sim collection, WM training, and BPTT policy updates."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        cfg: LocalGaitRunnerCfg,
        device: str = "cuda:0",
    ) -> None:
        configure_platform_compile()
        self.env = env
        self.cfg = cfg
        self.device = device
        self.num_envs = env.num_envs

        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        # Reset env once to inspect shapes
        obs_dict, _ = self.env.reset()
        self.proprio_dim = int(obs_dict["actor"].shape[-1])
        self.full_state_dim = int(obs_dict["state"].shape[-1])
        self.cmd_dim = int(obs_dict["cmd"].shape[-1])
        self.num_actions = int(self.env.action_manager.total_action_dim)

        robot = self.env.scene["robot"]
        joint_names = list(robot.joint_names)
        default_joint_pos = robot.data.default_joint_pos[0].to(device)
        soft_limits = robot.data.soft_joint_pos_limits[0].to(device)

        # 1. SimContext & GenCoordRepresentation (bind FK to the 2 foot bodies only)
        self.sim_context = SimContext.from_env(self.env)
        sim_ctx_dim = self.sim_context.output_dim

        self.representation = GenCoordRepresentation(
            num_joints=len(joint_names),
            default_joint_pos=default_joint_pos,
        ).to(device)
        self.representation.actor_obs_mode = "proprio"
        self.representation.register_buffer(
            "_proprio_noise_bounds",
            self.representation.proprio_noise_bounds(self.num_actions, device),
            persistent=False,
        )
        self.representation.dt = float(self.env.step_dt)
        decimation = int(self.env.cfg.decimation)
        self.representation.substep_coeff = (decimation + 1) / (2 * decimation)

        foot_body_ids = torch.tensor(
            robot.find_bodies(_FOOT_BODY_NAMES, preserve_order=True)[0],
            dtype=torch.long,
            device=device,
        )
        self.representation.fk = ForwardKinematics(
            self.env.sim.mj_model,
            robot.indexing.body_ids,
            robot.indexing.joint_q_adr,
            foot_body_ids,
            device=device,
        )

        # 2. World Model (SuperMimic Dynamics + WorldModelLearner)
        action_scale, action_offset = extract_action_scale_offset(self.env)
        self.dynamics = Dynamics(
            self.representation,
            self.num_actions,
            sim_ctx_dim,
            action_scale.to(device),
            action_offset.to(device),
            hidden_dims=cfg.dynamics_hidden_dims,
        ).to(device)
        self.wm_learner = WorldModelLearner(
            self.dynamics, self.representation, cfg.wm, device=device
        )

        # 3. Frozen bilateral SD-EPHS local reference & differentiable hybrid reward
        self.ref_generator = BilateralLocalRefGenerator(cfg.ref, device=device).to(device)
        self.reward_fn = LocalGaitRewardFn(
            cfg=cfg.reward,
            joint_names=joint_names,
            default_joint_pos=default_joint_pos,
            soft_joint_pos_limits=soft_limits,
            dt=float(self.env.step_dt),
            device=device,
        )
        self.wm_env = LocalGaitWorldModelEnv(
            dynamics=self.dynamics,
            representation=self.representation,
            ref_generator=self.ref_generator,
            reward_fn=self.reward_fn,
            history_length=cfg.history_length,
            min_base_height=cfg.min_base_height,
            max_tilt_deg=cfg.max_tilt_deg,
            termination_softness=cfg.termination_softness,
        )

        # 4. Minimal deployable Actor + Privileged Critic + BPTT Learner
        self.actor = ProprioVelocityActor(
            proprio_dim=self.proprio_dim,
            cmd_dim=self.cmd_dim,
            action_dim=self.num_actions,
            history_length=cfg.history_length,
            hidden_dims=cfg.actor_hidden_dims,
        ).to(device)
        critic_dim = self.representation.rep_state_dim + self.cmd_dim + sim_ctx_dim
        self.critic = build_mlp(critic_dim, cfg.critic_hidden_dims, output_dim=1).to(device)
        self.policy_learner = LocalGaitPolicyLearner(
            self.actor, self.critic, self.wm_env, cfg.policy, device=device
        )

        # 5. Replay buffer
        self.buffer = ReplayBuffer(
            schema={
                "state": FieldSpec(dim=self.full_state_dim),
                "actor_obs": FieldSpec(dim=self.proprio_dim),
                "cmd": FieldSpec(dim=self.cmd_dim),
                "action": FieldSpec(dim=self.num_actions),
                "prev_action": FieldSpec(dim=self.num_actions),
                "sim_ctx": FieldSpec(dim=sim_ctx_dim),
                "terminated": FieldSpec(dim=0, dtype=torch.bool),
                "truncated": FieldSpec(dim=0, dtype=torch.bool),
            },
            buffer_size=cfg.buffer_size,
            num_envs=self.num_envs,
            device=device,
        )

        # 6. Velocity curriculum & TensorBoard
        self.curriculum = VelocityCurriculum(cfg.curriculum, self.env)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = Path(cfg.log_root) / f"{stamp}_{cfg.run_name}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        # Collection state buffers
        self._obs_dict = obs_dict
        self._prev_actions = torch.zeros(self.num_envs, self.num_actions, device=device)
        self._sensor_ring = obs_dict["actor"].unsqueeze(1).repeat(1, cfg.history_length, 1)
        self._ep_len = torch.zeros(self.num_envs, device=device)
        self._completed_ep_lens: list[float] = []
        self._real_vel_track_scores: list[float] = []
        self._total_env_steps = 0

        print(
            f"[LocalGait] Ready | envs={self.num_envs} | proprio={self.proprio_dim} | "
            f"cmd={self.cmd_dim} | state={self.full_state_dim} | sim_ctx={sim_ctx_dim} | "
            f"stage={self.curriculum.stage_num} vx_max={self.curriculum.vx_max:.2f} | "
            f"log_dir={self.log_dir}"
        )

    def _current_explore_std(self, iteration: int) -> float:
        frac = min(iteration / max(self.cfg.explore_decay_iters, 1), 1.0)
        return self.cfg.explore_noise_init + frac * (
            self.cfg.explore_noise_final - self.cfg.explore_noise_init
        )

    def _collect_steps(self, num_steps: int, explore_std: float) -> None:
        self.actor.eval()
        collected_states: list[torch.Tensor] = []
        collected_actions: list[torch.Tensor] = []
        collected_proprio: list[torch.Tensor] = []
        collected_cmds: list[torch.Tensor] = []

        for _ in range(num_steps):
            state = self._obs_dict["state"]
            proprio = self._obs_dict["actor"]
            cmd = self._obs_dict["cmd"]
            sim_ctx = self.sim_context.read(self.env)

            # Add proprioception noise matching imagination
            noisy_proprio = self.representation.add_proprio_noise(proprio)
            if self.cfg.history_length > 1:
                self._sensor_ring = torch.cat(
                    [self._sensor_ring[:, 1:], noisy_proprio.unsqueeze(1)], dim=1
                )
            else:
                self._sensor_ring = noisy_proprio.unsqueeze(1)

            with torch.no_grad():
                action = self.actor.forward_tensors(self._sensor_ring, cmd)
                if explore_std > 0.0:
                    action = action + explore_std * torch.randn_like(action)
                action = action.clamp(-self.cfg.action_clip, self.cfg.action_clip)

            next_obs, _, terminated, truncated, _ = self.env.step(action)
            done = terminated | truncated

            # Real-sim yaw-frame velocity tracking score in [0, 1] for curriculum gating
            robot = self.env.scene["robot"]
            v_yaw = quat_apply_inverse(
                yaw_quat(robot.data.root_link_quat_w), robot.data.root_link_lin_vel_w
            )
            vel_err = (cmd[:, :2] - v_yaw[:, :2]).square().sum(dim=-1)
            vel_score = torch.exp(-vel_err / (self.cfg.reward.std_track_lin_vel_xy**2))
            self._real_vel_track_scores.append(float(vel_score.mean().item()))

            self.buffer.insert(
                TensorDict(
                    {
                        "state": state,
                        "actor_obs": proprio,
                        "cmd": cmd,
                        "action": action,
                        "prev_action": self._prev_actions,
                        "sim_ctx": sim_ctx,
                        "terminated": terminated.bool(),
                        "truncated": truncated.bool(),
                    },
                    batch_size=[self.num_envs],
                )
            )

            collected_states.append(state)
            collected_actions.append(action)
            collected_proprio.append(proprio)
            collected_cmds.append(cmd)

            self._ep_len += 1.0
            if done.any():
                done_ids = done.nonzero(as_tuple=False).squeeze(-1)
                self._completed_ep_lens.extend(self._ep_len[done_ids].tolist())
                self._ep_len[done_ids] = 0.0
                self._prev_actions[done_ids] = 0.0
                if self.cfg.history_length > 1:
                    self._sensor_ring[done_ids] = next_obs["actor"][done_ids].unsqueeze(1)
            self._prev_actions = torch.where(done.unsqueeze(-1), torch.zeros_like(action), action)
            self._obs_dict = next_obs
            self._total_env_steps += self.num_envs

        # Update empirical normalizers on fresh transitions
        states_cat = torch.cat(collected_states, dim=0)
        actions_cat = torch.cat(collected_actions, dim=0)
        self.wm_learner.update_normalization(states_cat, actions_cat)

        for n in self.actor.normalizers():
            n.train()
        self.actor.proprio_normalizer.update(torch.cat(collected_proprio, dim=0))
        self.actor.cmd_normalizer.update(torch.cat(collected_cmds, dim=0))
        for n in self.actor.normalizers():
            n.eval()

    def _sample_starts(self, num_batches: int, batch_size: int) -> list[TensorDict]:
        starts: list[TensorDict] = []
        for _ in range(num_batches):
            if self.cfg.history_length == 1:
                starts.append(self.buffer.sample(1, batch_size).squeeze(1))
            else:
                window, padded = self.buffer.sample_causal(self.cfg.history_length, batch_size)
                starts.append(
                    window[:, -1]
                    .set("sensor_window", window["actor_obs"])
                    .set("pad_mask", padded)
                )
        return starts

    def save(self, iteration: int) -> Path:
        ckpt_path = self.log_dir / f"checkpoint_{iteration:06d}.pt"
        payload = {
            "iteration": iteration,
            "total_env_steps": self._total_env_steps,
            "cfg": asdict(self.cfg),
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "dynamics_state_dict": self.dynamics.state_dict(),
            "sim_context_state_dict": self.sim_context.state_dict(),
            "proprio_dim": self.proprio_dim,
            "cmd_dim": self.cmd_dim,
            "action_dim": self.num_actions,
            "history_length": self.cfg.history_length,
        }
        torch.save(payload, ckpt_path)
        torch.save(payload, self.log_dir / "latest.pt")
        self._export_onnx(self.log_dir / "policy.onnx")
        return ckpt_path

    def _export_onnx(self, path: Path) -> None:
        class _DeployWrapper(nn.Module):
            def __init__(self, actor: ProprioVelocityActor) -> None:
                super().__init__()
                self.actor = actor

            def forward(self, proprio_history: torch.Tensor, vel_cmd: torch.Tensor) -> torch.Tensor:
                return self.actor.forward_tensors(proprio_history, vel_cmd)

        wrapper = _DeployWrapper(self.actor).eval()
        dummy_hist = torch.zeros(1, self.cfg.history_length, self.proprio_dim, device=self.device)
        dummy_cmd = torch.zeros(1, self.cmd_dim, device=self.device)
        try:
            torch.onnx.export(
                wrapper,
                (dummy_hist, dummy_cmd),
                str(path),
                input_names=["proprio_history", "vel_cmd"],
                output_names=["action"],
                opset_version=18,
            )
        except Exception as exc:
            print(f"[WARN] ONNX export skipped ({exc})")

    def _print_iteration_table(
        self,
        it: int,
        *,
        wm_stats: dict[str, torch.Tensor],
        policy_stats: dict[str, float],
        mean_ep: float,
        mean_real_vel: float,
        explore_std: float,
        iter_fps: float,
        avg_iter_time: float,
        avg_collect_time: float,
        avg_wm_time: float,
        avg_policy_time: float,
        elapsed: float,
    ) -> None:
        """Print an Isaac Lab / RSL-RL style columnar training table with ETA."""
        width = 80
        pad = 35
        title = f" Learning iteration {it}/{self.cfg.max_iterations} "
        remaining_iters = max(self.cfg.max_iterations - it, 0)
        eta_str = _format_hms(avg_iter_time * remaining_iters)
        total_time_str = _format_hms(elapsed)
        ep_sec = mean_ep * float(self.env.step_dt)

        wm_state = float(wm_stats["Loss/state"].item())
        wm_pos = float(wm_stats.get("Loss/root_pos", torch.tensor(0.0)).item())
        wm_ori = float(wm_stats.get("Loss/root_ori", torch.tensor(0.0)).item())
        wm_qj = float(wm_stats.get("Loss/joint_pos", torch.tensor(0.0)).item())
        wm_vj = float(wm_stats.get("Loss/joint_vel", torch.tensor(0.0)).item())

        step_rew = policy_stats.get("Policy/step_reward", 0.0)
        val_loss = policy_stats.get("Policy/value_loss", 0.0)
        grad_norm = policy_stats.get("Policy/grad_norm", 0.0)
        term_prob = policy_stats.get("Policy/mean_term_prob", 0.0)

        lines = [
            "#" * width,
            f"{title.center(width, ' ')}",
            "",
            f"{'Computation:':>{pad}} {iter_fps:,.0f} steps/s "
            f"(collect: {avg_collect_time:.2f}s, wm: {avg_wm_time:.2f}s, policy: {avg_policy_time:.2f}s)",
            f"{'World Model loss:':>{pad}} {wm_state:.4f} "
            f"(pos: {wm_pos:.4f}, ori: {wm_ori:.4f}, qj: {wm_qj:.4f}, vj: {wm_vj:.4f})",
            f"{'Mean step reward:':>{pad}} {step_rew:8.4f}",
            f"{'Mean value function loss:':>{pad}} {val_loss:8.4f}",
            f"{'Mean grad_norm / term_prob:':>{pad}} {grad_norm:8.4f} / {term_prob:.4f}",
            f"{'Real episode length:':>{pad}} {mean_ep:8.2f} steps ({ep_sec:.2f} s)",
            f"{'Real vel_track / explore_std:':>{pad}} {mean_real_vel:8.4f} / {explore_std:.4f}",
            f"{'Curriculum (stage / vx / wz):':>{pad}} Stage {self.curriculum.stage_num} | "
            f"vx <= {self.curriculum.vx_max:.2f} m/s | wz = +/-{self.curriculum.wz_max:.2f} rad/s",
            "-" * width,
        ]

        # Print all reward breakdown terms in clean aligned columns (2 per row)
        reward_items = sorted(
            (k.removeprefix("Reward/"), v)
            for k, v in policy_stats.items()
            if k.startswith("Reward/")
        )
        for i in range(0, len(reward_items), 2):
            left_k, left_v = reward_items[i]
            left_str = f"  {left_k:<22s}: {left_v:8.4f}"
            if i + 1 < len(reward_items):
                right_k, right_v = reward_items[i + 1]
                right_str = f"  |  {right_k:<22s}: {right_v:8.4f}"
            else:
                right_str = ""
            lines.append(left_str + right_str)

        lines += [
            "-" * width,
            f"{'Total timesteps:':>{pad}} {self._total_env_steps:,}",
            f"{'Iteration time:':>{pad}} {avg_iter_time:.2f}s",
            f"{'Total time:':>{pad}} {total_time_str}",
            f"{'ETA:':>{pad}} {eta_str}",
            "",
        ]
        print("\n".join(lines), flush=True)

    def run(self) -> None:
        # Warmup buffer before first WM + policy update
        warmup_steps = max(self.cfg.wm.horizon + 2, self.cfg.history_length + 2)
        print(f"[LocalGait] Collecting {warmup_steps} warmup steps...")
        self._collect_steps(warmup_steps, explore_std=self.cfg.explore_noise_init)

        t0 = time.perf_counter()
        win_collect_t = 0.0
        win_wm_t = 0.0
        win_policy_t = 0.0
        win_iters = 0
        win_steps = 0

        for it in range(1, self.cfg.max_iterations + 1):
            explore_std = self._current_explore_std(it)

            tc0 = time.perf_counter()
            self._collect_steps(self.cfg.collect_steps_per_iter, explore_std=explore_std)
            tc1 = time.perf_counter()

            # 1. Train World Model
            wm_batches = [
                self.buffer.sample(self.cfg.wm.horizon + 1, self.cfg.wm.batch_size)
                for _ in range(self.cfg.wm.num_batches)
            ]
            wm_stats = self.wm_learner.update(wm_batches)
            tw1 = time.perf_counter()

            # 2. Train Policy in imagination via BPTT
            policy_stats: dict[str, float] = {}
            for _ in range(max(self.cfg.replay_ratio, 1)):
                starts = self._sample_starts(
                    self.cfg.policy.num_batches, self.cfg.policy.batch_size
                )
                policy_stats = self.policy_learner.update(starts)
            tp1 = time.perf_counter()

            win_collect_t += tc1 - tc0
            win_wm_t += tw1 - tc1
            win_policy_t += tp1 - tw1
            win_iters += 1
            win_steps += self.cfg.collect_steps_per_iter * self.num_envs

            if it % self.cfg.curriculum.check_interval == 0:
                curr_vel_track = (
                    sum(self._real_vel_track_scores) / len(self._real_vel_track_scores)
                    if self._real_vel_track_scores
                    else 0.0
                )
                curr_ep_len = (
                    sum(self._completed_ep_lens) / len(self._completed_ep_lens)
                    if self._completed_ep_lens
                    else float(self._ep_len.mean().item())
                )
                self.curriculum.maybe_advance(it, curr_vel_track, curr_ep_len)

            if it % self.cfg.log_interval == 0 or it == 1:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                win_total_t = max(win_collect_t + win_wm_t + win_policy_t, 1e-6)
                iter_fps = win_steps / win_total_t
                avg_iter_t = win_total_t / max(win_iters, 1)
                avg_collect_t = win_collect_t / max(win_iters, 1)
                avg_wm_t = win_wm_t / max(win_iters, 1)
                avg_policy_t = win_policy_t / max(win_iters, 1)

                mean_ep = (
                    sum(self._completed_ep_lens) / len(self._completed_ep_lens)
                    if self._completed_ep_lens
                    else float(self._ep_len.mean().item())
                )
                mean_real_vel = (
                    sum(self._real_vel_track_scores) / len(self._real_vel_track_scores)
                    if self._real_vel_track_scores
                    else 0.0
                )
                self._completed_ep_lens.clear()
                self._real_vel_track_scores.clear()
                win_collect_t = 0.0
                win_wm_t = 0.0
                win_policy_t = 0.0
                win_iters = 0
                win_steps = 0

                for k, v in wm_stats.items():
                    self.writer.add_scalar(f"WM/{k}", float(v.item()), it)
                for k, v in policy_stats.items():
                    self.writer.add_scalar(k, v, it)
                self.writer.add_scalar("Perf/env_steps", self._total_env_steps, it)
                self.writer.add_scalar("Perf/fps", iter_fps, it)
                self.writer.add_scalar("Perf/explore_std", explore_std, it)
                self.writer.add_scalar("Sim/mean_ep_len", mean_ep, it)
                self.writer.add_scalar("Sim/real_vel_track", mean_real_vel, it)
                self.writer.add_scalar("Curriculum/stage", self.curriculum.stage_num, it)
                self.writer.add_scalar("Curriculum/vx_max", self.curriculum.vx_max, it)
                self.writer.add_scalar("Curriculum/wz_max", self.curriculum.wz_max, it)

                self._print_iteration_table(
                    it,
                    wm_stats=wm_stats,
                    policy_stats=policy_stats,
                    mean_ep=mean_ep,
                    mean_real_vel=mean_real_vel,
                    explore_std=explore_std,
                    iter_fps=iter_fps,
                    avg_iter_time=avg_iter_t,
                    avg_collect_time=avg_collect_t,
                    avg_wm_time=avg_wm_t,
                    avg_policy_time=avg_policy_t,
                    elapsed=elapsed,
                )

            if it % self.cfg.save_interval == 0 or it == self.cfg.max_iterations:
                saved = self.save(it)
                print(f"[LocalGait] Saved checkpoint: {saved}")

        self.writer.close()
