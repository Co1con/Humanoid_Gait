"""Independent DSM training and two-phase distillation for SD-EPHS."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import Tensor, nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from src.config import ensure_dir
from src.plotting import BLUE, ORANGE, PUB_STYLE, PURPLE, TEAL, YELLOW, save_figure

from .data import GaitData
from .model import (
    ConditionPrior,
    ConditionPriorParams,
    DiffusionScoreTeacher,
    EllipseParams,
    EnergyShapedPHSStudent,
    PCAEllipseSkeleton,
)

CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class TrainingConfig:
    """Epochs count full passes through frames (1, 2A) or reference points (2B)."""

    teacher_epochs: int = 150
    energy_epochs: int = 200
    rhythm_epochs: int = 1000
    batch_size: int = 8192
    lr: float = 1e-3
    score_weight: float = 1.0
    orbit_weight: float = 100.0
    tangent_weight: float = 5.0
    critical_weight: float = 20.0
    gradient_margin: float = 0.3
    gamma: float = 10.0
    sigma_min: float = 0.04
    sigma_max: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.teacher_epochs, self.energy_epochs, self.rhythm_epochs, self.batch_size) < 1:
            raise ValueError("Epoch counts and batch size must be positive.")
        if min(self.lr, self.gradient_margin, self.gamma) <= 0:
            raise ValueError("Learning rate, gradient margin and gamma must be positive.")
        weights = (self.score_weight, self.orbit_weight, self.tangent_weight, self.critical_weight)
        if min(weights) < 0 or max(weights) == 0:
            raise ValueError("Energy loss weights must be nonnegative and not all zero.")


def load_checkpoint(path: Path, stage: str) -> dict:
    """Check stage and schema before constructing a model or loading the dataset."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION or checkpoint.get("stage") != stage:
        raise ValueError(f"{path} is not a compatible SD-EPHS {stage} checkpoint.")
    return checkpoint


def restore_model(checkpoint: dict, device: str) -> DiffusionScoreTeacher | EnergyShapedPHSStudent:
    """Rebuild the original coordinate system, architecture and calibrated Z table."""
    metadata = checkpoint["metadata"]
    state = checkpoint["state_dict"]
    if checkpoint["stage"] == "teacher":
        model = DiffusionScoreTeacher(**checkpoint["model_args"])
    else:
        prior = ConditionPrior(ConditionPriorParams(**metadata["prior"]))
        skeleton = PCAEllipseSkeleton(EllipseParams(**metadata["ellipse"]))
        model = EnergyShapedPHSStudent(
            prior, skeleton, period_table=state["period_table"], **checkpoint["model_args"]
        )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def _save_run(
    output_dir: Path,
    stage: str,
    model: nn.Module,
    model_args: dict,
    data: GaitData,
    config: TrainingConfig,
    curves: dict[str, list[dict[str, float]]],
) -> Path:
    ensure_dir(output_dir)
    path = output_dir / f"{stage}_checkpoint.pt"
    torch.save(
        {
            "version": CHECKPOINT_VERSION,
            "stage": stage,
            "metadata": data.metadata(),
            "model_args": model_args,
            "state_dict": model.state_dict(),
            "config": asdict(config),
            "history": curves,
        },
        path,
    )
    with mpl.rc_context(PUB_STYLE):
        figure = Figure(figsize=(6 * len(curves), 4), layout="constrained")
        for index, (title, history) in enumerate(curves.items(), start=1):
            axis = figure.add_subplot(1, len(curves), index)
            axis.set_prop_cycle(color=[BLUE, ORANGE, TEAL, YELLOW, PURPLE])
            for key in history[0]:
                values = [record[key] for record in history]
                axis.plot(range(1, len(values) + 1), values, label=key)
            axis.set(title=title, xlabel="Epoch", ylabel="Mean loss", yscale="symlog")
            axis.set_yscale("symlog", linthresh=1e-6)
            axis.grid(alpha=0.2)
            axis.legend(frameon=False)
        save_figure(figure, output_dir / f"{stage}_training_curves")
    return path


def _optimize(
    label: str,
    layers: nn.Module,
    epochs: int,
    count: int,
    config: TrainingConfig,
    batch_losses: Callable[[Tensor], dict[str, Tensor]],
) -> list[dict[str, float]]:
    """Shuffle on device and transfer only aggregated epoch statistics to the host."""
    device = next(layers.parameters()).device
    optimizer = torch.optim.Adam(layers.parameters(), lr=config.lr)
    history = []
    with tqdm(range(epochs), desc=label, unit="epoch") as progress:
        for _ in progress:
            order = torch.randperm(count, device=device)
            totals = {}
            for indices in order.split(config.batch_size):
                optimizer.zero_grad(set_to_none=True)
                losses = batch_losses(indices)
                losses["loss"].backward()
                nn.utils.clip_grad_norm_(layers.parameters(), max_norm=5.0)
                optimizer.step()
                for name, value in losses.items():
                    totals[name] = totals.get(name, 0.0) + value.detach() * len(indices)
            averages = (torch.stack(list(totals.values())) / count).cpu().tolist()
            if not all(math.isfinite(value) for value in averages):
                raise FloatingPointError(f"Nonfinite {label} loss at epoch {len(history) + 1}.")
            record = dict(zip(totals, averages))
            history.append(record)
            progress.set_postfix(record)
    return history


def _frames(data: GaitData, prior: ConditionPrior, device: str) -> tuple[Tensor, Tensor]:
    states = torch.as_tensor(data.x, device=device)
    speed = torch.as_tensor(data.speed_kph, device=device)
    gait = torch.as_tensor(data.gait_code, device=device)
    return states, prior.cond_vector(speed, gait)


def train_teacher(
    data: GaitData,
    output_dir: Path,
    config: TrainingConfig,
    device: str,
) -> Path:
    """Stage 1: fit a multi-scale conditional score to the full pooled frame distribution."""
    torch.manual_seed(config.seed)
    model_args = {"sigma_min": config.sigma_min, "sigma_max": config.sigma_max}
    teacher = DiffusionScoreTeacher(**model_args).to(device).train()
    prior = ConditionPrior(data.prior_params).to(device)
    states, conditions = _frames(data, prior, device)

    def batch_losses(indices: Tensor) -> dict[str, Tensor]:
        return {"loss": teacher.dsm_loss(states[indices], conditions[indices])}

    history = _optimize(
        "1 | DSM", teacher, config.teacher_epochs, len(states), config, batch_losses
    )
    return _save_run(
        output_dir,
        "teacher",
        teacher,
        model_args,
        data,
        config,
        {"Denoising score matching": history},
    )


@dataclass(frozen=True)
class _ReferenceBatch:
    states: Tensor
    velocities: Tensor
    conditions: Tensor
    frequencies: Tensor


def _reference_batch(data: GaitData, prior: ConditionPrior, device: str) -> _ReferenceBatch:
    orbits = [data.ref_orbits[speed] for speed in data.speeds]
    positions = np.concatenate([orbit.x for orbit in orbits])
    velocity = np.concatenate([orbit.dq_ref for orbit in orbits]) / data.ellipse_params.scale_deg
    states = torch.as_tensor(positions, dtype=torch.float32, device=device)
    velocities = torch.as_tensor(velocity, dtype=torch.float32, device=device)
    speed = states.new_tensor(data.speeds).repeat_interleave(len(orbits[0].x))
    gait = (speed >= 6).float()
    _, frequency = prior(speed, gait)
    return _ReferenceBatch(states, velocities, prior.cond_vector(speed, gait), frequency)


def _normal_score_loss(
    student: EnergyShapedPHSStudent,
    teacher: DiffusionScoreTeacher,
    states: Tensor,
    cond: Tensor,
) -> Tensor:
    """Match only the normal component; tangential dwell-time density is irrelevant.

    Locally d ≈ (E-1)/||grad E||. For Gaussian broadening, the normal score
    is -d/sigma². Thus alpha_sigma = 1/(sigma² ||grad E||²), using a detached
    local metric with a floor near critical points. Weight residuals by sigma
    before squaring to balance scales, as in noise-prediction DSM.
    """
    upper = min(teacher.sigma_max, max(teacher.sigma_min, 0.3))
    log_sigma = states.new_empty((len(states), 1))
    sigma = log_sigma.uniform_(math.log(teacher.sigma_min), math.log(upper)).exp()
    noisy = states + sigma * torch.randn_like(states)
    with torch.no_grad():
        score = teacher.score(noisy, sigma, cond)
    energy, gradient = student.energy_and_grad(noisy, cond, create_graph=True)
    magnitude = gradient.norm(dim=-1, keepdim=True)
    normal = F.normalize(gradient.detach(), dim=-1)
    normal_score = (normal * score).sum(dim=-1, keepdim=True)
    alpha = 1.0 / (sigma * magnitude.detach().clamp_min(0.5)).square()
    residual = normal_score + alpha * (energy - 1.0) * magnitude
    return (sigma * residual).square().mean()


def _critical_loss(
    student: EnergyShapedPHSStudent,
    reference: _ReferenceBatch,
    count: int,
    margin: float,
) -> Tensor:
    """Penalize small gradients throughout the active annulus and near notches.

    Uniform radius deliberately oversamples the inner hole relative to area.
    The second proposal follows the actual reference, including concavities.
    Outside the annulus the known quadratic has no nonzero critical point.
    """
    skeleton = student.skeleton
    samples = reference.states.new_empty((count, 1))
    radius = samples.uniform_(skeleton.r_core, skeleton.r_far)
    angle = torch.rand_like(radius) * (2.0 * math.pi)
    direction = torch.cat((angle.cos(), angle.sin()), dim=-1)
    global_states = skeleton.from_unit_circle(direction * radius)
    selected = torch.randint(len(reference.states), (count,), device=samples.device)
    local_states = reference.states[selected] + 0.15 * torch.randn_like(global_states)
    use_local = (torch.rand_like(radius) < 0.35) & (
        skeleton.hamiltonian(local_states) > skeleton.r_core**2
    )
    states = torch.where(use_local, local_states, global_states)
    _, gradient = student.energy_and_grad(states, reference.conditions[selected], create_graph=True)
    violations = F.relu(margin - gradient.norm(dim=-1)).square()
    return violations.topk(max(1, count // 10)).values.mean()


def _energy_losses(
    student: EnergyShapedPHSStudent,
    teacher: DiffusionScoreTeacher,
    reference: _ReferenceBatch,
    states: Tensor,
    conditions: Tensor,
    config: TrainingConfig,
) -> dict[str, Tensor]:
    score = _normal_score_loss(student, teacher, states, conditions)
    energy, gradient = student.energy_and_grad(
        reference.states, reference.conditions, create_graph=True
    )
    orbit = (energy - 1.0).square().mean()
    tangent = gradient @ student.skeleton.J_signed.T
    alignment = F.cosine_similarity(tangent, reference.velocities, dim=-1)
    tangent_loss = (1.0 - alignment).mean()
    critical = _critical_loss(
        student, reference, max(len(states), len(reference.states)), config.gradient_margin
    )
    total = (
        config.score_weight * score
        + config.orbit_weight * orbit
        + config.tangent_weight * tangent_loss
        + config.critical_weight * critical
    )
    return {
        "loss": total,
        "score": score,
        "orbit": orbit,
        "tangent": tangent_loss,
        "critical": critical,
    }


def _train_rhythm(
    student: EnergyShapedPHSStudent,
    reference: _ReferenceBatch,
    config: TrainingConfig,
) -> list[dict[str, float]]:
    """Fit b up to a condition-wise constant, which Z subsequently cancels.

    On E=1, |dx/dt| = f Z b ||grad E||. Use the ellipse period pi*A*B
    as an initial scale so the typical b is near one. Log speed error gives
    slow stance and fast swing comparable influence.
    """
    student.energy_layers.requires_grad_(False)
    student.rhythm_layers.requires_grad_(True)
    _, gradient = student.energy_and_grad(reference.states, reference.conditions)
    unit_tangent = F.normalize(gradient @ student.skeleton.J_signed.T, dim=-1)
    measured = (unit_tangent * reference.velocities).sum(dim=-1).abs().clamp_min(1e-4)
    ellipse_period = math.pi * student.skeleton.axes.prod()
    base_speed = reference.frequencies * ellipse_period * gradient.norm(dim=-1).clamp_min(1e-5)

    def rhythm_losses(indices: Tensor) -> dict[str, Tensor]:
        rhythm = student.rhythm_net(reference.states[indices], reference.conditions[indices])
        predicted = base_speed[indices] * rhythm.squeeze(-1)
        return {"loss": F.mse_loss(predicted.log(), measured[indices].log())}

    return _optimize(
        "2B | Rhythm",
        student.rhythm_layers,
        config.rhythm_epochs,
        len(measured),
        config,
        rhythm_losses,
    )


def train_student(
    data: GaitData,
    output_dir: Path,
    teacher_ckpt: Path,
    config: TrainingConfig,
    device: str,
) -> Path:
    """Stage 2 only: freeze a compatible teacher, shape energy, fit timing and calibrate."""
    checkpoint = load_checkpoint(teacher_ckpt, "teacher")
    expected = data.metadata()
    stored = checkpoint["metadata"]
    for key in ("speeds", "subjects", "joints", "points"):
        if stored[key] != expected[key]:
            raise ValueError(f"Incompatible teacher {key}: {stored[key]} vs {expected[key]}.")
    for section in ("prior", "ellipse"):
        for key, value in expected[section].items():
            if not np.allclose(stored[section][key], value, atol=1e-6, rtol=1e-6):
                raise ValueError(
                    f"Incompatible teacher {section}.{key}; use the same training trials."
                )

    torch.manual_seed(config.seed)
    teacher = restore_model(checkpoint, device)
    model_args = {"gamma": config.gamma}
    student = (
        EnergyShapedPHSStudent(
            ConditionPrior(data.prior_params),
            PCAEllipseSkeleton(data.ellipse_params),
            **model_args,
        )
        .to(device)
        .train()
    )
    student.rhythm_layers.requires_grad_(False)
    states, conditions = _frames(data, student.prior, device)
    reference = _reference_batch(data, student.prior, device)

    def energy_losses(indices: Tensor) -> dict[str, Tensor]:
        return _energy_losses(
            student, teacher, reference, states[indices], conditions[indices], config
        )

    energy_history = _optimize(
        "2A | Energy",
        student.energy_layers,
        config.energy_epochs,
        len(states),
        config,
        energy_losses,
    )
    rhythm_history = _train_rhythm(student, reference, config)
    student.eval().requires_grad_(False)
    speeds = states.new_tensor(data.speeds)
    student.calibrate_period_normalization(speeds, (speeds >= 6).float())
    curves = {"2A · Energy shaping": energy_history, "2B · Within-stride rhythm": rhythm_history}
    return _save_run(output_dir, "student", student, model_args, data, config, curves)
