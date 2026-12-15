"""Data loading, condition prior fitting, and centered PCA extraction for PHS-SGVF."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.signal import savgol_filter
from torch.utils.data import Dataset

from src.config import PROCESSED_DATA_DIR

FLAT_SPEEDS: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
WALK_SPEEDS: tuple[int, ...] = (3, 4, 5)
RUN_SPEEDS: tuple[int, ...] = (6, 7, 8)


@dataclass(frozen=True)
class LinearFit:
    """Simple 1D linear model y = slope * v + intercept."""

    slope: float
    intercept: float

    def eval_np(self, v: np.ndarray | float) -> np.ndarray | float:
        return self.slope * v + self.intercept


@dataclass(frozen=True)
class ConditionPriorParams:
    """Smooth condition prior mapping (speed_kph, gait_code) -> (center_deg, freq_hz)."""

    walk_hip: LinearFit
    walk_knee: LinearFit
    walk_freq: LinearFit
    run_hip: LinearFit
    run_knee: LinearFit
    run_freq: LinearFit
    min_freq_hz: float = 0.25

    def center_deg_np(self, speed_kph: float, gait_code: float) -> np.ndarray:
        g = float(np.clip(gait_code, 0.0, 1.0))
        c_walk = np.array(
            [self.walk_hip.eval_np(speed_kph), self.walk_knee.eval_np(speed_kph)],
            dtype=np.float32,
        )
        c_run = np.array(
            [self.run_hip.eval_np(speed_kph), self.run_knee.eval_np(speed_kph)],
            dtype=np.float32,
        )
        return (1.0 - g) * c_walk + g * c_run

    def freq_hz_np(self, speed_kph: float, gait_code: float) -> float:
        g = float(np.clip(gait_code, 0.0, 1.0))
        f_walk = float(self.walk_freq.eval_np(speed_kph))
        f_run = float(self.run_freq.eval_np(speed_kph))
        return max(self.min_freq_hz, (1.0 - g) * f_walk + g * f_run)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConditionPriorParams:
        return cls(
            walk_hip=LinearFit(**data["walk_hip"]),
            walk_knee=LinearFit(**data["walk_knee"]),
            walk_freq=LinearFit(**data["walk_freq"]),
            run_hip=LinearFit(**data["run_hip"]),
            run_knee=LinearFit(**data["run_knee"]),
            run_freq=LinearFit(**data["run_freq"]),
            min_freq_hz=float(data.get("min_freq_hz", 0.25)),
        )


@dataclass(frozen=True)
class GaitMetadata:
    """Global normalization, shared centered PCA ellipse, and condition prior."""

    scale_deg: float
    ellipse_A: float
    ellipse_B: float
    ellipse_theta_rad: float
    rotation_sign: float
    speed_mean: float
    speed_std: float
    prior: ConditionPriorParams
    holdout_speed: int | None = None

    def normalize_speed(self, speed_kph: float) -> float:
        return (float(speed_kph) - self.speed_mean) / self.speed_std

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale_deg": self.scale_deg,
            "ellipse_A": self.ellipse_A,
            "ellipse_B": self.ellipse_B,
            "ellipse_theta_rad": self.ellipse_theta_rad,
            "rotation_sign": self.rotation_sign,
            "speed_mean": self.speed_mean,
            "speed_std": self.speed_std,
            "prior": self.prior.to_dict(),
            "holdout_speed": self.holdout_speed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GaitMetadata:
        return cls(
            scale_deg=float(data["scale_deg"]),
            ellipse_A=float(data["ellipse_A"]),
            ellipse_B=float(data["ellipse_B"]),
            ellipse_theta_rad=float(data["ellipse_theta_rad"]),
            rotation_sign=float(data["rotation_sign"]),
            speed_mean=float(data["speed_mean"]),
            speed_std=float(data["speed_std"]),
            prior=ConditionPriorParams.from_dict(data["prior"]),
            holdout_speed=data.get("holdout_speed"),
        )


@dataclass
class GaitTrial:
    """Single subject-speed flat trial in physical deg and centered normalized coordinates."""

    subject: str
    speed_kph: int
    gait_code: float
    dt: float
    freq_hz: float
    q_deg: np.ndarray
    dq_deg: np.ndarray
    q_tilde: np.ndarray
    dq_tilde: np.ndarray


def _estimate_dominant_freq(time_s: np.ndarray, signal: np.ndarray) -> float:
    dt = float(np.median(np.diff(time_s)))
    centered = signal - float(np.mean(signal))
    freqs = np.fft.rfftfreq(len(centered), d=dt)
    power = np.abs(np.fft.rfft(centered))
    if len(power) <= 1:
        return 1.0
    idx = int(np.argmax(power[1:])) + 1
    return float(freqs[idx])


def _compute_smooth_velocity(q_deg: np.ndarray, dt: float) -> np.ndarray:
    """Compute smooth Savitzky-Golay time derivative (deg/s)."""
    win = max(7, int(round(0.08 / dt)))
    if win % 2 == 0:
        win += 1
    win = min(win, len(q_deg) - 1 if len(q_deg) % 2 == 0 else len(q_deg))
    if win < 5:
        return np.gradient(q_deg, dt, axis=0).astype(np.float32)
    dq = savgol_filter(q_deg, window_length=win, polyorder=3, deriv=1, delta=dt, axis=0)
    return dq.astype(np.float32)


def _fit_linear_group(speeds: list[float], values: list[float]) -> LinearFit:
    x = np.asarray(speeds, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if len(np.unique(x)) < 2:
        return LinearFit(slope=0.0, intercept=float(np.mean(y)))
    slope, intercept = np.polyfit(x, y, 1)
    return LinearFit(slope=float(slope), intercept=float(intercept))


def _fit_centered_pca_ellipse(q_tilde_all: np.ndarray) -> tuple[float, float, float]:
    """Fit shared ellipse (A, B, theta_rad) on zero-centered 2D point cloud."""
    cov = np.cov(q_tilde_all.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Consistent principal axis orientation: knee (second) component >= 0
    v1 = eigvecs[:, 0]
    if v1[1] < 0.0:
        v1 = -v1
    theta_rad = float(np.arctan2(v1[1], v1[0]))
    A = float(np.sqrt(max(2.0 * eigvals[0], 1e-6)))
    B = float(np.sqrt(max(2.0 * eigvals[1], 1e-6)))
    return A, B, theta_rad


def load_flat_6speed_dataset(
    processed_root: Path = PROCESSED_DATA_DIR,
    speeds: tuple[int, ...] = FLAT_SPEEDS,
    holdout_speed: int | None = None,
    trim_edge_frames: int = 10,
) -> tuple[list[GaitTrial], list[GaitTrial], GaitMetadata]:
    """Load flat 6-speed trials for S01-S12, fit condition prior & shared PCA skeleton.

    Returns (train_trials, eval_trials, metadata). When holdout_speed is None,
    eval_trials equals train_trials; otherwise eval_trials contains only holdout_speed.
    """
    raw_entries: list[dict[str, Any]] = []
    for sdir in sorted(processed_root.glob("S*")):
        if not sdir.is_dir():
            continue
        subject = sdir.name
        for v in speeds:
            csv_path = sdir / f"{subject}_V{v:02d}_D00.csv"
            if not csv_path.exists():
                continue
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                t_list, hp_list, kn_list = [], [], []
                for row in reader:
                    t_list.append(float(row["time"]))
                    hp_list.append(float(row["joint_angle_left_hip_pitch"]))
                    kn_list.append(float(row["joint_angle_left_knee"]))
            time_s = np.asarray(t_list, dtype=np.float64)
            dt = float(np.median(np.diff(time_s)))
            hip_deg = np.rad2deg(np.asarray(hp_list, dtype=np.float64))
            knee_deg = np.rad2deg(np.asarray(kn_list, dtype=np.float64))
            q_deg = np.column_stack([hip_deg, knee_deg]).astype(np.float32)
            dq_deg = _compute_smooth_velocity(q_deg, dt)

            if len(q_deg) > 2 * trim_edge_frames + 20:
                sl = slice(trim_edge_frames, -trim_edge_frames)
                time_s = time_s[sl]
                q_deg = q_deg[sl]
                dq_deg = dq_deg[sl]

            freq_hz = _estimate_dominant_freq(time_s, q_deg[:, 0])
            gait_code = 0.0 if v <= 5 else 1.0
            raw_entries.append(
                {
                    "subject": subject,
                    "speed_kph": v,
                    "gait_code": gait_code,
                    "dt": dt,
                    "freq_hz": freq_hz,
                    "q_deg": q_deg,
                    "dq_deg": dq_deg,
                }
            )

    if not raw_entries:
        raise FileNotFoundError(f"No flat-speed CSV trials found under {processed_root}")

    fit_entries = [e for e in raw_entries if e["speed_kph"] != holdout_speed]

    walk_v, walk_hip, walk_knee, walk_freq = [], [], [], []
    run_v, run_hip, run_knee, run_freq = [], [], [], []
    for e in fit_entries:
        mu = e["q_deg"].mean(axis=0)
        if e["gait_code"] < 0.5:
            walk_v.append(float(e["speed_kph"]))
            walk_hip.append(float(mu[0]))
            walk_knee.append(float(mu[1]))
            walk_freq.append(float(e["freq_hz"]))
        else:
            run_v.append(float(e["speed_kph"]))
            run_hip.append(float(mu[0]))
            run_knee.append(float(mu[1]))
            run_freq.append(float(e["freq_hz"]))

    prior = ConditionPriorParams(
        walk_hip=_fit_linear_group(walk_v, walk_hip),
        walk_knee=_fit_linear_group(walk_v, walk_knee),
        walk_freq=_fit_linear_group(walk_v, walk_freq),
        run_hip=_fit_linear_group(run_v, run_hip),
        run_knee=_fit_linear_group(run_v, run_knee),
        run_freq=_fit_linear_group(run_v, run_freq),
    )

    centered_fit_q = []
    centered_fit_dq = []
    for e in fit_entries:
        qc = prior.center_deg_np(e["speed_kph"], e["gait_code"])
        centered_fit_q.append(e["q_deg"] - qc[None, :])
        centered_fit_dq.append(e["dq_deg"])

    q_c_all = np.vstack(centered_fit_q)
    dq_c_all = np.vstack(centered_fit_dq)

    # Isotropic global scale so Hip/Knee aspect ratio is preserved in normalized space
    cov_raw = np.cov(q_c_all.T)
    scale_deg = float(np.sqrt(0.5 * np.trace(cov_raw)))

    q_tilde_all = q_c_all / scale_deg
    dq_tilde_all = dq_c_all / scale_deg

    # Determine dominant phase-plane rotation direction (+1 CCW, -1 CW)
    cross_z = q_tilde_all[:, 0] * dq_tilde_all[:, 1] - q_tilde_all[:, 1] * dq_tilde_all[:, 0]
    rotation_sign = 1.0 if float(np.mean(cross_z)) >= 0.0 else -1.0

    ellipse_A, ellipse_B, ellipse_theta_rad = _fit_centered_pca_ellipse(q_tilde_all)

    fit_speeds = [float(e["speed_kph"]) for e in fit_entries]
    metadata = GaitMetadata(
        scale_deg=scale_deg,
        ellipse_A=ellipse_A,
        ellipse_B=ellipse_B,
        ellipse_theta_rad=ellipse_theta_rad,
        rotation_sign=rotation_sign,
        speed_mean=float(np.mean(fit_speeds)),
        speed_std=float(np.std(fit_speeds) + 1e-6),
        prior=prior,
        holdout_speed=holdout_speed,
    )

    train_trials: list[GaitTrial] = []
    eval_trials: list[GaitTrial] = []
    for e in raw_entries:
        qc = prior.center_deg_np(e["speed_kph"], e["gait_code"])
        q_tilde = ((e["q_deg"] - qc[None, :]) / scale_deg).astype(np.float32)
        dq_tilde = (e["dq_deg"] / scale_deg).astype(np.float32)
        trial = GaitTrial(
            subject=e["subject"],
            speed_kph=e["speed_kph"],
            gait_code=e["gait_code"],
            dt=e["dt"],
            freq_hz=e["freq_hz"],
            q_deg=e["q_deg"],
            dq_deg=e["dq_deg"],
            q_tilde=q_tilde,
            dq_tilde=dq_tilde,
        )
        if holdout_speed is None:
            train_trials.append(trial)
            eval_trials.append(trial)
        elif trial.speed_kph == holdout_speed:
            eval_trials.append(trial)
        else:
            train_trials.append(trial)

    return train_trials, eval_trials, metadata


class FlatGaitDataset(Dataset):
    """Frame-level pooled dataset across all subjects (subject-agnostic velocity field)."""

    def __init__(self, trials: list[GaitTrial], metadata: GaitMetadata, stride: int = 1):
        q_list, dq_list, v_list, g_list = [], [], [], []
        for tr in trials:
            q_sub = tr.q_tilde[::stride]
            dq_sub = tr.dq_tilde[::stride]
            n = len(q_sub)
            q_list.append(q_sub)
            dq_list.append(dq_sub)
            v_list.append(np.full((n, 1), float(tr.speed_kph), dtype=np.float32))
            g_list.append(np.full((n, 1), float(tr.gait_code), dtype=np.float32))

        self.q_tilde = torch.from_numpy(np.vstack(q_list))
        self.dq_tilde = torch.from_numpy(np.vstack(dq_list))
        self.speed_kph = torch.from_numpy(np.vstack(v_list))
        self.gait_code = torch.from_numpy(np.vstack(g_list))
        self.metadata = metadata

    def __len__(self) -> int:
        return self.q_tilde.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.q_tilde[idx],
            self.dq_tilde[idx],
            self.speed_kph[idx],
            self.gait_code[idx],
        )


def sample_rollout_windows(
    trials: list[GaitTrial],
    num_windows: int,
    horizon: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample short trajectory windows (q0, q_seq, speed_kph, gait_code) for rollout loss."""
    valid = [tr for tr in trials if len(tr.q_tilde) > horizon + 2]
    q_seqs = np.zeros((num_windows, horizon, 2), dtype=np.float32)
    speeds = np.zeros((num_windows, 1), dtype=np.float32)
    gaits = np.zeros((num_windows, 1), dtype=np.float32)
    dts = np.zeros((num_windows, 1), dtype=np.float32)

    for i in range(num_windows):
        tr = valid[int(rng.integers(0, len(valid)))]
        start = int(rng.integers(0, len(tr.q_tilde) - horizon))
        q_seqs[i] = tr.q_tilde[start : start + horizon]
        speeds[i, 0] = float(tr.speed_kph)
        gaits[i, 0] = float(tr.gait_code)
        dts[i, 0] = float(tr.dt)

    return (
        torch.from_numpy(q_seqs),
        torch.from_numpy(speeds),
        torch.from_numpy(gaits),
        torch.from_numpy(dts),
    )
