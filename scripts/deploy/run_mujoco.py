"""Run an exported Unitree G1 policy in MuJoCo."""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import G1_XML_PATH
from src.deploy import G1MujocoDeployer
from src.deploy.mujoco_sim import TRAINING_DIR


def main() -> None:
    """Launch interactive playback or report headless tracking metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path", help=r"Training run, e.g. g1_sdephs/v1 or \g1_sdephs\v1")
    parser.add_argument(
        "--vx", type=float, default=0.0, help="Forward speed in m/s"
    )
    parser.add_argument("--vy", type=float, default=0.0, help="Lateral speed in m/s")
    parser.add_argument("--wz", type=float, default=0.0, help="Yaw rate in rad/s")
    parser.add_argument("--headless", action="store_true", help="Run without a viewer")
    parser.add_argument(
        "--duration",
        type=float,
        help="Seconds to run (default: unlimited viewer, 10 headless)",
    )
    parser.add_argument("--base-dir", type=Path, default=TRAINING_DIR, help="Training root")
    parser.add_argument("--xml", type=Path, default=G1_XML_PATH, help="G1 robot XML")
    args = parser.parse_args()
    duration = args.duration
    if duration is None:
        duration = 10.0 if args.headless else 0.0
    if not all(map(math.isfinite, (args.vx, args.vy, args.wz, duration))):
        parser.error("Velocity commands and duration must be finite")
    if duration < 0 or (args.headless and duration == 0):
        parser.error("Duration must be positive or zero for unlimited viewer playback")

    deployer = G1MujocoDeployer(args.run_path, base_dir=args.base_dir, xml_path=args.xml)
    if args.headless:
        metrics = deployer.run_headless(args.vx, args.vy, args.wz, duration)
        print(json.dumps(metrics, indent=2))
    else:
        deployer.run_viewer(args.vx, args.vy, args.wz, duration)


if __name__ == "__main__":
    main()
