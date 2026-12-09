"""Main P1 retargeting entry point for all S01-S12 walking and running trials."""

import argparse
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocess import m1_geometric_ik, m2_com_contact_qp, m3_morphing_traj_opt
from src.preprocess.common import G1KinematicsHelper

DEFAULT_RAW_ROOT = ROOT / "dataset" / "raw"
DEFAULT_PROCESSED_ROOT = ROOT / "dataset" / "processed"
METHODS = {
    "m1": m1_geometric_ik.retarget_file,
    "m2": m2_com_contact_qp.retarget_file,
    "m3": m3_morphing_traj_opt.retarget_file,
}
_SPEED_PATTERN = re.compile(r"(\d+)KPH", re.IGNORECASE)
_SUBJECT_PATTERN = re.compile(r"S\d{2}")

_WORKER_G1: G1KinematicsHelper | None = None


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


def discover_locomotion_trials(raw_root: Path) -> list[DiscoveredTrial]:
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
            if is_walking:
                grade = int(stem.rsplit("_", 1)[-1])
                gait_type = "walking"
            else:
                grade = 0
                gait_type = "running"
            trials.append(DiscoveredTrial(subject, mat_path, gait_type, speed_kph, grade))

    trials.sort(key=lambda item: (item.subject, item.speed_kph, item.grade, item.mat_path.name))
    return trials


def _init_worker() -> None:
    """Create one MuJoCo kinematics helper per worker process."""
    global _WORKER_G1
    _WORKER_G1 = G1KinematicsHelper()


def _run_one(
    method: str,
    trial: DiscoveredTrial,
    output_root: Path,
    skip_existing: bool,
) -> tuple[str, DiscoveredTrial, Path, float, bool]:
    """Run one method's unified retarget_file interface on one discovered trial."""
    expected_path = output_root / trial.subject / method / trial.csv_name
    t0 = time.perf_counter()
    if skip_existing and expected_path.exists():
        return method, trial, expected_path, time.perf_counter() - t0, True
    output_path = METHODS[method](trial.mat_path, output_root=output_root, g1=_WORKER_G1)
    return method, trial, output_path, time.perf_counter() - t0, False


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the main P1 retargeting script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("all", *METHODS),
        default="all",
        help="Retargeting method to run (m1, m2, m3, or all).",
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Discover all walking/running trials and run the selected retargeting method(s)."""
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_var] = "1"

    args = parse_args()
    trials = discover_locomotion_trials(args.raw_dir)
    selected_methods = tuple(METHODS) if args.method == "all" else (args.method,)
    jobs = [(method, trial) for method in selected_methods for trial in trials]
    total = len(jobs)

    print(
        f"Discovered {len(trials)} locomotion trials under {args.raw_dir} | "
        f"methods={list(selected_methods)} | total={total} | workers={args.workers}",
        flush=True,
    )

    start = time.perf_counter()
    completed = 0
    if args.workers <= 1:
        _init_worker()
        for method, trial in jobs:
            completed += 1
            print(
                f"[{completed:3d}/{total}] Processing [{method}] {trial.mat_path.name} "
                f"(V{trial.speed_kph:02d}, D{trial.grade:02d}) ...",
                flush=True,
            )
            _, _, out_path, elapsed, skipped = _run_one(
                method, trial, args.output_dir, args.skip_existing
            )
            status = "SKIP" if skipped else f"{elapsed:.1f}s"
            eta_min = ((time.perf_counter() - start) / completed) * (total - completed) / 60.0
            print(
                f"[{completed:3d}/{total}] Done [{method}] {trial.mat_path.name} -> "
                f"{out_path.relative_to(ROOT)} ({status}) | ETA {eta_min:.1f}m",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as executor:
            futures = {
                executor.submit(_run_one, method, trial, args.output_dir, args.skip_existing): (
                    method,
                    trial,
                )
                for method, trial in jobs
            }
            for future in as_completed(futures):
                method, trial, out_path, elapsed, skipped = future.result()
                completed += 1
                status = "SKIP" if skipped else f"{elapsed:.1f}s"
                eta_min = ((time.perf_counter() - start) / completed) * (total - completed) / 60.0
                print(
                    f"[{completed:3d}/{total}] [{method}] {trial.mat_path.name:<24} -> "
                    f"{out_path.relative_to(ROOT)} ({status}) | ETA {eta_min:.1f}m",
                    flush=True,
                )

    total_min = (time.perf_counter() - start) / 60.0
    print(f"\nFinished all {completed}/{total} retargeting jobs in {total_min:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
