"""Read the 100 Hz gait recordings and expose frame-major arrays."""

import re
from dataclasses import dataclass
from math import atan
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
SEGMENTS = (
    "PV",
    "TA",
    "HE",
    "RHA",
    "LHA",
    "RTH",
    "LTH",
    "RSK",
    "LSK",
    "RFT",
    "LFT",
    "RUA",
    "LUA",
    "RFA",
    "LFA",
)
SAMPLE_RATE = 100.0
STANCE_FORCE_THRESHOLD = 50.0


@dataclass(frozen=True)
class TrialMeta:
    """Trial identity, nominal speed in km/h and incline grade in percent."""

    subject: str
    name: str
    speed_kph: int
    grade: int

    @property
    def speed_mps(self) -> float:
        """Return nominal speed in metres per second."""
        return self.speed_kph / 3.6

    @property
    def incline_rad(self) -> float:
        """Return the treadmill incline in radians."""
        return atan(self.grade / 100.0)


@dataclass(frozen=True)
class SubjectInfo:
    """Mean leg length in metres and the 15 segment masses in kilograms."""

    leg_length: float
    segment_masses: dict[str, float]


@dataclass(frozen=True)
class Pose:
    """Named landmarks and markers, each shaped (frames, 3) in metres."""

    landmarks: dict[str, FloatArray]
    markers: dict[str, FloatArray]

    def point(self, name: str) -> FloatArray:
        """Return a named point as (frames, 3) in metres."""
        return self.landmarks[name] if name in self.landmarks else self.markers[name]


@dataclass(frozen=True)
class Trial:
    """Cropped recording with frame-major poses, CoMs, GRFs, and local RHS indices."""

    meta: TrialMeta
    pose: Pose
    time: FloatArray
    segment_com: dict[str, FloatArray]
    grf: FloatArray
    rhs: NDArray[np.int64]
    belt_offset: float = 0.0

    @property
    def stance(self) -> BoolArray:
        """Return (frames, 2) left/right stance flags from vertical GRF in newtons."""
        return self.grf[:, :, 2] > STANCE_FORCE_THRESHOLD


def parse_trial_meta(path: str | Path, subject: str | None = None) -> TrialMeta:
    """Parse a trial stem or MAT path and its subject identifier."""
    path = Path(path)
    pattern = r"(?:(S\d{2})_)?(Walking_([345])KPH_(0|5|10)|Running_([678])KPH)"
    match = re.fullmatch(pattern, path.stem)
    if match is None:
        raise ValueError(f"Unsupported locomotion trial: {path}")
    prefix, name, walking_speed, grade, running_speed = match.groups()
    subject = subject or prefix or path.parent.name
    if not re.fullmatch(r"S\d{2}", subject) or (prefix and prefix != subject):
        raise ValueError(f"Invalid subject for {path}: {subject!r}")
    return TrialMeta(subject, name, int(walking_speed or running_speed), int(grade or 0))


def make_csv_filename(meta: TrialMeta) -> str:
    """Return the standard Sxx_Vxx_Dxx.csv name."""
    return f"{meta.subject}_V{meta.speed_kph:02d}_D{meta.grade:02d}.csv"


def _read_mat(path: str | Path, names: list[str]) -> dict[str, Any]:
    return loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=names)


def _positions(values: object) -> FloatArray:
    return np.asarray(values, dtype=float).reshape(3, -1).T


def load_subject_info(path: str | Path) -> SubjectInfo:
    """Read subject leg length in metres and segment masses in kilograms."""
    info = _read_mat(path, ["SubjectInfo"])["SubjectInfo"]
    leg_length = float(np.mean(info.LegLength))
    masses = {name: float(getattr(info.SegParams, name).Mass) for name in SEGMENTS}
    return SubjectInfo(leg_length, masses)


def _load_pose(record: dict[str, Any]) -> Pose:
    def _points(field: str) -> dict[str, FloatArray]:
        return {
            name: _positions(values)
            for name, values in vars(record[field]).items()
            if not name.startswith("_")
        }

    return Pose(_points("Landmark"), _points("Marker"))


def load_npose(path: str | Path) -> Pose:
    """Load neutral landmarks and markers as (frames, 3) arrays in metres."""
    return _load_pose(_read_mat(path, ["Landmark", "Marker"]))


def _valid_rhs(rhs: FloatArray, frame_count: int) -> NDArray[np.int64]:
    frames = np.atleast_2d(rhs)[:, 1]
    indices = np.rint(frames[np.isfinite(frames)]).astype(np.int64) - 1
    return np.unique(indices[(indices >= 0) & (indices < frame_count)])


def get_steady_state_slice(rhs: FloatArray, frame_count: int, cycles: int | None = None) -> slice:
    """Return an inclusive RHS-to-RHS crop from one-based (events, 2) data."""
    indices = _valid_rhs(rhs, frame_count)
    if cycles is not None and cycles < 1:
        raise ValueError("The number of gait cycles must be positive.")
    end = len(indices) - 1 if cycles is None else cycles
    if end < 1 or end >= len(indices):
        raise ValueError(f"Found {len(indices)} valid right heel strikes for {cycles=}.")
    return slice(int(indices[0]), int(indices[end]) + 1)


def load_trial(path: str | Path, cycles: int | None = None) -> Trial:
    """Load a steady-state trial with time in seconds and GRFs in newtons."""
    meta = parse_trial_meta(path)
    record = _read_mat(path, ["Landmark", "Marker", "Segment", "FP", "GaitEvent"])
    force = record["FP"]
    grf = np.stack((_positions(force.LGRF), _positions(force.RGRF)), axis=1)
    corners = _positions(force.FBCorner)
    grade = meta.grade
    belt_offset = float(np.mean(corners[:, 2] - corners[:, 0] * grade / 100.0))
    rhs = record["GaitEvent"].RHS
    crop = get_steady_state_slice(rhs, len(grf), cycles)
    pose = _load_pose(record)
    pose = Pose(
        {name: points[crop] for name, points in pose.landmarks.items()},
        {name: points[crop] for name, points in pose.markers.items()},
    )
    segments = record["Segment"]
    segment_com = {name: _positions(getattr(segments, name).CoMPos)[crop] for name in SEGMENTS}
    indices = _valid_rhs(rhs, len(grf))
    indices = indices[(indices >= crop.start) & (indices < crop.stop)] - crop.start
    time = np.arange(crop.stop - crop.start, dtype=float) / SAMPLE_RATE
    return Trial(meta, pose, time, segment_com, grf[crop], indices, belt_offset)


def compute_human_com(trial: Trial, subject: SubjectInfo) -> FloatArray:
    """Return mass-weighted whole-body CoM positions shaped (frames, 3) in metres."""
    positions = np.stack([trial.segment_com[name] for name in SEGMENTS], axis=1)
    masses = np.array([subject.segment_masses[name] for name in SEGMENTS])
    return np.average(positions, axis=1, weights=masses)
