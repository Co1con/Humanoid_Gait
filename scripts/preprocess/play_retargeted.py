"""Verify a retargeted G1 trajectory with MuJoCo metrics or passive playback."""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAMERA_DISTANCE = 2.5
CAMERA_AZIMUTH = 125
CAMERA_ELEVATION = -15
COLLISION_GEOM_GROUP = 3
IDLE_REFRESH_SECONDS = 0.03
SUPPORTED_METHODS = ("m1", "m2", "m3")
SUPPORTED_VELOCITIES = (3, 4, 5, 6, 7, 8)
SUPPORTED_GRADES = (0, 5, 10)
sys.path.insert(0, str(ROOT))

from src.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from src.preprocess.common import (
    METRIC_LABELS,
    G1KinematicsHelper,
    evaluate_retargeted_trajectory,
    load_retargeted_csv,
)
from src.preprocess.loader import FloatArray


def _play(rows: FloatArray, g1: G1KinematicsHelper) -> None:
    """Play poses from (frames, 23) data at the original CSV timestamps."""
    from mujoco import viewer

    timestamps = rows[:, 0] - rows[0, 0]
    with viewer.launch_passive(g1.model, g1.data) as window:
        with window.lock():
            window.cam.distance = CAMERA_DISTANCE
            window.cam.azimuth = CAMERA_AZIMUTH
            window.cam.elevation = CAMERA_ELEVATION
            window.opt.geomgroup[COLLISION_GEOM_GROUP] = 0
        start = time.perf_counter()
        while window.is_running():
            elapsed = time.perf_counter() - start
            frame = min(np.searchsorted(timestamps, elapsed, side="right") - 1, len(rows) - 1)
            row = rows[frame]
            with window.lock():
                g1.set_pose(row[13:20], row[1:13])
                g1.data.time = float(timestamps[frame])
                mujoco.mj_forward(g1.model, g1.data)
                window.cam.lookat[:] = row[13:16]
            window.sync()
            if frame == len(rows) - 1:
                break
            time.sleep(max(0.0, start + timestamps[frame + 1] - time.perf_counter()))
        while window.is_running():
            window.sync()
            time.sleep(IDLE_REFRESH_SECONDS)


def main() -> None:
    """Resolve the unified CSV from subject/method/vel/deg and play or evaluate it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", default="S01", help="Subject ID, e.g. S01 (default: S01)")
    parser.add_argument(
        "--vel",
        type=int,
        default=4,
        choices=SUPPORTED_VELOCITIES,
        help="Speed in km/h (default: 4)",
    )
    parser.add_argument(
        "--deg",
        type=int,
        default=0,
        choices=SUPPORTED_GRADES,
        help="Treadmill incline grade in percent: 0, 5, or 10 (default: 0)",
    )
    parser.add_argument(
        "--method",
        default=None,
        choices=SUPPORTED_METHODS,
        help="Optional interim method under dataset/interim/Sxx/ (default: play dataset/processed/)",
    )
    parser.add_argument("--headless", action="store_true", help="Print metrics without a viewer")
    args = parser.parse_args()

    subject = f"S{int(args.subject):02d}" if args.subject.isdigit() else args.subject.upper()
    grade = args.deg
    csv_name = f"{subject}_V{args.vel:02d}_D{grade:02d}.csv"
    if args.method is None:
        csv_path = PROCESSED_DATA_DIR / subject / csv_name
        source_label = "processed"
    else:
        csv_path = INTERIM_DATA_DIR / subject / args.method / csv_name
        source_label = args.method
    rows = load_retargeted_csv(csv_path)
    g1 = G1KinematicsHelper(floor_grade=None if args.headless else grade)
    if args.headless:
        metrics = evaluate_retargeted_trajectory(rows, g1, grade)
        print(f"{csv_path.name} [{source_label}] | grade {grade}% | {len(rows)} frames")
        print("Stance estimated from sole clearance.")
        for key, label in METRIC_LABELS.items():
            print(f"{label:<29} {metrics[key]:10.4f}")
    else:
        _play(rows, g1)


if __name__ == "__main__":
    main()
