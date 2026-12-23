"""Export SD-EPHS student weights and an optional C++ parity trace."""

import argparse
import csv
from pathlib import Path
import struct
import sys

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
_DEPLOY = _ROOT / "deploy/g1_sdephs_deploy"
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src/training/humanoid_gait_rl/src"))

from humanoid_gait_rl.planners import sd_ephs  # noqa: E402


def export_weights(
    planner: sd_ephs.SDEPHSPlanner, cfg: sd_ephs.SDEPHSPlannerCfg, path: Path
) -> None:
    """Write the version 1 little-endian student and phase tables."""
    student = planner.student
    phase = planner.phase_table
    energy = student.energy_layers
    rhythm = student.rhythm_layers
    header = struct.pack(
        "<5I",
        1,
        energy[0].out_features,
        len(student.period_table),
        len(phase.tables),
        phase.tables.shape[1] - 1,
    )
    scalars = struct.pack(
        "<13f",
        student.v_min,
        student.v_max,
        student.scale_deg,
        student.rotation_sign,
        student.gamma,
        student.DAMPING_EPS,
        cfg.k_cpl,
        cfg.hip_offset,
        cfg.knee_offset,
        *cfg.joint_signs,
    )
    arrays = (
        student.prior.intercepts,
        student.prior.slopes,
        student.skeleton.axes,
        student.skeleton.R,
        student.skeleton.J_signed,
        student.period_table,
        energy[0].weight,
        energy[0].bias,
        energy[1].weight,
        energy[1].bias,
        energy[2].weight,
        energy[2].bias,
        rhythm[0].weight,
        rhythm[0].bias,
        rhythm[2].weight,
        rhythm[2].bias,
        phase.tables,
        phase.starts,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(b"SDEPHS01")
        stream.write(header)
        stream.write(scalars)
        for tensor in arrays:
            stream.write(np.asarray(tensor, dtype="<f4").tobytes(order="C"))


def export_reference(planner: sd_ephs.SDEPHSPlanner, path: Path) -> None:
    """Write post-step joint angles in radians for the 33 s evaluation."""
    from scripts.deploy import eval_mujoco

    dt = 0.02
    yaw = torch.zeros(1)
    planner.reset(torch.tensor([0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("vx", "wz", "l_hip", "l_knee", "r_hip", "r_knee"))
        for _, _, vx in eval_mujoco.schedule(dt):
            angles = planner.step(torch.tensor([vx]), yaw, dt)[0].tolist()
            writer.writerow(f"{value:.9f}" for value in (vx, 0.0, *angles))


def main() -> None:
    """Load the CPU planner and export the requested files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default=sd_ephs.SDEPHSPlannerCfg().checkpoint_path
    )
    parser.add_argument(
        "--output", type=Path, default=_DEPLOY / "assets/sdephs_student.bin"
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        nargs="?",
        const=_DEPLOY / "tests/reference_trace.csv",
        help="Write a parity trace, optionally overriding its default path.",
    )
    args = parser.parse_args()
    cfg = sd_ephs.SDEPHSPlannerCfg(checkpoint_path=args.checkpoint)
    planner = sd_ephs.SDEPHSPlanner(cfg, device="cpu", num_envs=1)
    export_weights(planner, cfg, args.output)
    if args.reference_csv is not None:
        export_reference(planner, args.reference_csv)


if __name__ == "__main__":
    main()
