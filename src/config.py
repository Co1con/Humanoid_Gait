"""Shared paths, locomotion groups, trial discovery, and CSV utilities."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
G1_XML_PATH = ASSETS_DIR / "unitree_g1" / "g1.xml"
RAW_DATA_DIR = PROJECT_ROOT / "dataset" / "raw"
INTERIM_DATA_DIR = PROJECT_ROOT / "dataset" / "interim"
PROCESSED_DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

PREPROCESS_OUTPUT_DIR = OUTPUTS_DIR / "preprocess"
ANALYSIS_OUTPUT_DIR = OUTPUTS_DIR / "analysis"
MODELING_OUTPUT_DIR = OUTPUTS_DIR / "modeling"

FLAT_SPEEDS = (3, 4, 5, 6, 7, 8)
SIDES = ("left", "right")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
G1_LOWER_JOINTS = tuple(f"{side}_{joint}_joint" for side in SIDES for joint in LEG_JOINTS)
CSV_COLUMNS = (
    "time",
    *(f"joint_angle_{name.removesuffix('_joint')}" for name in G1_LOWER_JOINTS),
    *(f"root_pelvis_{axis}" for axis in ("x", "y", "z", "qw", "qx", "qy", "qz")),
    "com_x",
    "com_y",
    "com_z",
)

CORRUPTED_TRIALS = frozenset({"S03_V04_D10.csv"})
CONDITION_GROUPS = ("Walk Flat (0%)", "Walk Incline (5-10%)", "Run (6-8 km/h)")
D_PER_JOINTS = ("hip_pitch", "knee", "hip_roll", "ankle_pitch")
D_BAL_JOINTS = ("ankle_roll", "hip_yaw")
SAGITTAL_INDICES = (0, 3, 4, 6, 9, 10)
D_PER_INDICES = (0, 1, 3, 4, 6, 7, 9, 10)
D_BAL_INDICES = (2, 5, 8, 11)

_SPEED_PATTERN = re.compile(r"(\d+)KPH", re.IGNORECASE)
_SUBJECT_PATTERN = re.compile(r"S\d{2}")


@dataclass(frozen=True)
class DiscoveredTrial:
    """Raw locomotion trial discovered under dataset/raw/Sxx."""

    subject: str
    mat_path: Path
    gait_type: str
    speed_kph: int
    grade: int

    @property
    def csv_name(self) -> str:
        """Return Sxx_Vxx_Dxx.csv with zero-padded speed and grade (00, 05, 10)."""
        return f"{self.subject}_V{self.speed_kph:02d}_D{self.grade:02d}.csv"


def discover_locomotion_trials(
    raw_root: Path = RAW_DATA_DIR,
    exclude_corrupted: bool = False,
) -> list[DiscoveredTrial]:
    """Scan all Sxx folders for walking/running .mat files and parse speed/grade."""
    trials: list[DiscoveredTrial] = []
    for subject_dir in sorted(raw_root.iterdir()):
        if not subject_dir.is_dir() or _SUBJECT_PATTERN.fullmatch(subject_dir.name) is None:
            continue
        subject = subject_dir.name
        for mat_path in sorted(subject_dir.glob("*.mat")):
            stem = mat_path.stem
            lower = stem.lower()
            is_walking = "walking" in lower
            is_running = "running" in lower
            if not (is_walking or is_running):
                continue
            speed_match = _SPEED_PATTERN.search(stem)
            if speed_match is None:
                raise ValueError(f"Could not parse speed before KPH from {mat_path.name}")
            speed_kph = int(speed_match.group(1))
            grade = int(stem.rsplit("_", 1)[-1]) if is_walking else 0
            gait_type = "walking" if is_walking else "running"
            trial = DiscoveredTrial(subject, mat_path, gait_type, speed_kph, grade)
            if exclude_corrupted and trial.csv_name in CORRUPTED_TRIALS:
                continue
            trials.append(trial)

    trials.sort(key=lambda item: (item.subject, item.speed_kph, item.grade, item.mat_path.name))
    return trials


def condition_group(speed_kph: int, grade: int) -> str:
    """Return the locomotion group for a treadmill condition."""
    if speed_kph >= 6:
        return CONDITION_GROUPS[2]
    return CONDITION_GROUPS[0] if grade == 0 else CONDITION_GROUPS[1]


def ensure_dir(path: Path) -> Path:
    """Create the directory and its parents and return its path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> Path:
    """Write indented UTF-8 JSON and return the file path."""
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def write_dict_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    """Write rows with an explicit header or the first row's key order."""
    if fieldnames is None:
        if not rows:
            return
        fieldnames = list(rows[0])
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
