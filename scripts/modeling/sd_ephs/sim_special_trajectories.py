"""Independent simulation script for special & extrapolative target trajectories on SD-EPHS.

Tests four challenging schedules on a trained SD-EPHS student checkpoint:
  1. Low-speed Walk extrapolation -> Fast Walk (1.5 -> 5.5 km/h, g=0)
  2. Constant-speed bidirectional Walk <-> Run switching (5.5 km/h, g: 0 -> 1 -> 0)
  3. Low-speed Run deceleration -> High-speed Run sprint extrapolation (6.0 -> 4.5 -> 9.5 km/h, g=1)
  4. Compound mission: 2.0 Walk -> 5.5 Walk -> 5.5 Run -> 9.5 Sprint -> 4.5 Jog -> 3.0 Walk

Usage:
    python scripts/modeling/sd_ephs/sim_special_trajectories.py --run-name flat_all_speed_w2r
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

# Direct execution requires the project root on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELING_OUTPUT_DIR, ensure_dir, write_json
from src.modeling.sd_ephs import ConditionPriorParams, EllipseParams
from src.modeling.sd_ephs.data import load_gait_data
from src.modeling.sd_ephs.model import EnergyShapedPHSStudent
from src.modeling.sd_ephs.train_utils import load_checkpoint, restore_model
from src.plotting import BLUE, ORANGE, PUB_STYLE, TEAL, save_figure


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _piecewise_schedule(
    segments: list[tuple[float, float, float, float, float]],
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth (time_s, speed_kph, gait_code) from (duration_s, v0, v1, g0, g1) segments."""
    v_parts, g_parts = [], []
    for dur, v0, v1, g0, g1 in segments:
        n = max(2, round(dur / dt))
        s = _smoothstep(np.linspace(0.0, 1.0, n, endpoint=False))
        v_parts.append(v0 + (v1 - v0) * s)
        g_parts.append(g0 + (g1 - g0) * s)
    speeds = np.concatenate(v_parts).astype(np.float32)
    gaits = np.concatenate(g_parts).astype(np.float32)
    times = np.arange(len(speeds), dtype=np.float32) * float(dt)
    return times, speeds, gaits


def build_scenarios(dt: float = 1.0 / 240.0) -> list[dict]:
    """Define the four special extrapolation and transition test scenarios."""
    return [
        {
            "id": "S1_low_to_high_walk",
            "title": "S1: Low-Speed Extrap -> Fast Walk (1.5 -> 5.5 km/h)",
            "schedule": _piecewise_schedule(
                [
                    (2.0, 1.5, 1.5, 0.0, 0.0),
                    (6.0, 1.5, 5.5, 0.0, 0.0),
                    (2.0, 5.5, 5.5, 0.0, 0.0),
                ],
                dt,
            ),
        },
        {
            "id": "S2_same_speed_w2r2w",
            "title": "S2: Same-Speed Walk <-> Run Switch (v = 5.5 km/h)",
            "schedule": _piecewise_schedule(
                [
                    (2.2, 5.5, 5.5, 0.0, 0.0),
                    (1.2, 5.5, 5.5, 0.0, 1.0),
                    (2.8, 5.5, 5.5, 1.0, 1.0),
                    (1.2, 5.5, 5.5, 1.0, 0.0),
                    (2.6, 5.5, 5.5, 0.0, 0.0),
                ],
                dt,
            ),
        },
        {
            "id": "S3_slow_jog_to_sprint_run",
            "title": "S3: Decel Slow-Jog -> High-Speed Sprint (6.0 -> 4.5 -> 9.5 km/h)",
            "schedule": _piecewise_schedule(
                [
                    (1.6, 6.0, 6.0, 1.0, 1.0),
                    (2.4, 6.0, 4.5, 1.0, 1.0),
                    (2.0, 4.5, 4.5, 1.0, 1.0),
                    (3.2, 4.5, 9.5, 1.0, 1.0),
                    (2.0, 9.5, 9.5, 1.0, 1.0),
                ],
                dt,
            ),
        },
        {
            "id": "S4_compound_mission",
            "title": "S4: Compound Mission (2.0 W -> 5.5 W->R -> 9.5 R -> 4.5 R -> 3.0 W)",
            "schedule": _piecewise_schedule(
                [
                    (1.8, 2.0, 2.0, 0.0, 0.0),
                    (2.4, 2.0, 5.5, 0.0, 0.0),
                    (1.0, 5.5, 5.5, 0.0, 1.0),
                    (2.6, 5.5, 9.5, 1.0, 1.0),
                    (1.6, 9.5, 9.5, 1.0, 1.0),
                    (2.4, 9.5, 4.5, 1.0, 1.0),
                    (1.2, 4.5, 3.0, 1.0, 0.0),
                    (2.0, 3.0, 3.0, 0.0, 0.0),
                ],
                dt,
            ),
        },
    ]


@torch.no_grad()
def run_scenario(
    student: EnergyShapedPHSStudent,
    times: np.ndarray,
    speeds: np.ndarray,
    gaits: np.ndarray,
    dt: float,
) -> dict:
    """Integrate SD-EPHS over a time-varying schedule and compute physical angles & energy error."""
    device = student.skeleton.axes.device
    v_t = torch.as_tensor(speeds, device=device, dtype=torch.float32)
    g_t = torch.as_tensor(gaits, device=device, dtype=torch.float32)

    # Start slightly off-orbit on the major axis so initial convergence is also verified
    x0 = student.skeleton.from_unit_circle(
        torch.tensor([[1.15, 0.0]], device=device, dtype=torch.float32)
    )[0]
    x_traj = student.rollout_schedule(x0, v_t, g_t, dt=dt)  # (T, 2)
    centers, freqs = student.prior(v_t, g_t)
    q_deg = (centers + student.skeleton.scale_deg * x_traj).cpu().numpy()

    cond = student.prior.cond_vector(v_t, g_t)
    energy = student.energy(x_traj, cond).squeeze(-1).cpu().numpy()
    e_err = np.abs(energy - 1.0)

    # Measure local cadence via hip pitch peak-to-peak or zero crossings
    steady_e = e_err[round(1.0 / dt) :]
    return {
        "time_s": times,
        "speed_kph": speeds,
        "gait_code": gaits,
        "freq_hz": freqs.cpu().numpy(),
        "q_deg": q_deg,
        "energy_err": e_err,
        "summary": {
            "speed_range_kph": [round(float(speeds.min()), 2), round(float(speeds.max()), 2)],
            "freq_range_hz": [
                round(float(freqs.min().item()), 3),
                round(float(freqs.max().item()), 3),
            ],
            "hip_range_deg": [
                round(float(q_deg[:, 0].min()), 2),
                round(float(q_deg[:, 0].max()), 2),
            ],
            "knee_range_deg": [
                round(float(q_deg[:, 1].min()), 2),
                round(float(q_deg[:, 1].max()), 2),
            ],
            "mean_abs_energy_err_after_1s": round(float(np.mean(steady_e)), 5),
            "max_abs_energy_err_after_1s": round(float(np.max(steady_e)), 5),
            "all_finite": bool(np.isfinite(q_deg).all()),
        },
    }


def plot_overview(
    scenarios: list[dict],
    results: list[dict],
    ref_walk: np.ndarray | None,
    ref_run: np.ndarray | None,
    output_dir: Path,
) -> Path:
    """Plot phase portraits, joint waveforms, commands, and energy errors."""
    with mpl.rc_context(PUB_STYLE):
        fig = Figure(figsize=(16.5, 4.1 * len(scenarios)), layout="constrained")
        cmap = colormaps["viridis"]

        for row, (sc, res) in enumerate(zip(scenarios, results)):
            t = res["time_s"]
            v = res["speed_kph"]
            g = res["gait_code"]
            q = res["q_deg"]
            e_err = res["energy_err"]

            # Col 1: Phase portrait colored by speed
            ax1 = fig.add_subplot(len(scenarios), 3, 3 * row + 1)
            if ref_walk is not None:
                ax1.plot(
                    np.append(ref_walk[:, 0], ref_walk[0, 0]),
                    np.append(ref_walk[:, 1], ref_walk[0, 1]),
                    "--",
                    color="#6BAED6",
                    lw=1.2,
                    alpha=0.6,
                    label="Walk 4 ref",
                )
            if ref_run is not None:
                ax1.plot(
                    np.append(ref_run[:, 0], ref_run[0, 0]),
                    np.append(ref_run[:, 1], ref_run[0, 1]),
                    "--",
                    color="#FDAE6B",
                    lw=1.2,
                    alpha=0.6,
                    label="Run 7 ref",
                )

            pts = q[::2].reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            v_min, v_max = float(v.min()), float(v.max())
            norm = Normalize(v_min, v_max if v_max > v_min + 1e-3 else v_min + 1.0)
            lc = LineCollection(segs, cmap=cmap, norm=norm, linewidths=1.8)
            lc.set_array(v[::2][:-1])
            ax1.add_collection(lc)
            ax1.autoscale()
            ax1.set_title(sc["title"], fontsize=10, fontweight="bold")
            ax1.set_xlabel("Left hip pitch (°)")
            ax1.set_ylabel("Left knee (°)")
            ax1.grid(alpha=0.22)
            if row == 0:
                ax1.legend(
                    loc="upper right",
                    fontsize=8,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.85,
                    edgecolor="none",
                )
            fig.colorbar(lc, ax=ax1, fraction=0.046, pad=0.03, label="Speed (km/h)")

            # Col 2: Time-domain hip & knee waveforms
            ax2 = fig.add_subplot(len(scenarios), 3, 3 * row + 2)
            ax2.plot(t, q[:, 0], color=BLUE, lw=1.6, label="Hip pitch (°)")
            ax2.plot(t, q[:, 1], color=ORANGE, lw=1.6, label="Knee pitch (°)")
            ax2.set_title("Time-Domain Joint Angles", fontsize=10)
            ax2.set_xlabel("Time (s)")
            ax2.set_ylabel("Angle (°)")
            ax2.set_xlim(0.0, float(t[-1]))
            ax2.grid(alpha=0.22)
            if row == 0:
                ax2.legend(loc="upper right", fontsize=8.5, frameon=False)

            # Col 3: Commanded speed, gait mode & energy tracking residual
            ax3 = fig.add_subplot(len(scenarios), 3, 3 * row + 3)
            ax3.plot(t, v, color=TEAL, lw=1.8, label="Speed (km/h)")
            ax3.set_ylabel("Speed (km/h)", color=TEAL)
            ax3.set_xlabel("Time (s)")
            ax3.set_xlim(0.0, float(t[-1]))
            ax3.set_ylim(0.8, 10.5)
            ax3.grid(alpha=0.22)
            ax3_r = ax3.twinx()
            ax3_r.plot(t, g, color="#9467BD", lw=1.6, linestyle="--", label="Gait g (0=W,1=R)")
            ax3_r.plot(t, e_err, color="#D62728", lw=1.1, alpha=0.75, label="|E - 1|")
            ax3_r.set_ylabel("Gait g / |E - 1|", color="#9467BD")
            ax3_r.set_ylim(-0.05, 1.18)
            ax3.set_title(
                "Command & Stability (max "
                f"|E-1|={res['summary']['max_abs_energy_err_after_1s']:.4f})",
                fontsize=10,
            )
            if row == 0:
                h1, l1 = ax3.get_legend_handles_labels()
                h2, l2 = ax3_r.get_legend_handles_labels()
                ax3.legend(
                    h1 + h2,
                    l1 + l2,
                    loc="upper left",
                    fontsize=8,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.85,
                    edgecolor="none",
                )

        out_png = output_dir / "special_trajectories_overview.png"
        save_figure(fig, out_png.with_suffix(""))
    return out_png


def save_compound_video(
    res: dict,
    ref_walk: np.ndarray | None,
    ref_run: np.ndarray | None,
    output_dir: Path,
    fps: int = 30,
) -> Path:
    """Record H.264 MP4 animation of the compound extrapolation mission (S4)."""
    import subprocess

    import imageio_ffmpeg

    t = res["time_s"]
    v = res["speed_kph"]
    g = res["gait_code"]
    f_arr = res["freq_hz"]
    q = res["q_deg"]
    dt = float(t[1] - t[0])
    stride = max(1, round(1.0 / (dt * fps)))
    frame_idx = list(range(1, len(t), stride))
    if frame_idx[-1] != len(t) - 1:
        frame_idx.append(len(t) - 1)

    # Preserve the original video palette independently of static plot styles.
    BLUE, ORANGE = "#1366a3", "#d45626"
    fig = Figure(figsize=(12.2, 5.8), dpi=120)
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.065, right=0.93, top=0.91, bottom=0.11)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 0.045, 1.05], wspace=0.22, hspace=0.36)
    ax_p = fig.add_subplot(gs[:, 0])
    cax = fig.add_subplot(gs[:, 1])
    ax_w = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[1, 2])

    if ref_walk is not None:
        ax_p.plot(
            np.append(ref_walk[:, 0], ref_walk[0, 0]),
            np.append(ref_walk[:, 1], ref_walk[0, 1]),
            "--",
            color="#6BAED6",
            lw=1.2,
            alpha=0.55,
            label="Walk 4 ref",
        )
    if ref_run is not None:
        ax_p.plot(
            np.append(ref_run[:, 0], ref_run[0, 0]),
            np.append(ref_run[:, 1], ref_run[0, 1]),
            "--",
            color="#FDAE6B",
            lw=1.2,
            alpha=0.55,
            label="Run 7 ref",
        )

    norm = Normalize(float(v.min()), float(v.max()))
    cmap = colormaps["viridis"]
    lc = LineCollection([], cmap=cmap, norm=norm, linewidths=2.3, zorder=5)
    ax_p.add_collection(lc)
    (head,) = ax_p.plot([], [], "o", color="#D62728", markersize=7.5, zorder=8)
    ax_p.set_xlim(float(q[:, 0].min()) - 6, float(q[:, 0].max()) + 6)
    ax_p.set_ylim(float(q[:, 1].min()) - 6, float(q[:, 1].max()) + 8)
    ax_p.set_xlabel("Left hip pitch (°)")
    ax_p.set_ylabel("Left knee (°)")
    ax_p.set_title("SD-EPHS Extrapolation & Bidirectional Switch Mission")
    ax_p.legend(
        loc="upper right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        framealpha=0.85,
        edgecolor="none",
    )
    ax_p.grid(alpha=0.22)

    sm = colormaps["viridis"]
    from matplotlib import cm

    mappable = cm.ScalarMappable(norm=norm, cmap=sm)
    mappable.set_array(np.array([v.min(), v.max()]))
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Speed (km/h)")

    hud = ax_p.text(
        0.03,
        0.96,
        "",
        transform=ax_p.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        family="DejaVu Sans Mono",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "#CCCCCC",
        },
        zorder=9,
    )

    (hip_l,) = ax_w.plot([], [], color=BLUE, lw=1.8, label="Hip pitch (°)")
    (knee_l,) = ax_w.plot([], [], color=ORANGE, lw=1.8, label="Knee pitch (°)")
    ax_w.set_xlim(0.0, float(t[-1]))
    ax_w.set_ylim(float(q.min()) - 6, float(q.max()) + 8)
    ax_w.set_ylabel("Angle (°)")
    ax_w.set_title("Hip & Knee Time-Domain Waveforms")
    ax_w.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=False)
    ax_w.grid(alpha=0.22)

    ax_c.plot(t, v, color="#2CA02C", lw=1.8)
    ax_cg = ax_c.twinx()
    ax_cg.plot(t, g, color="#9467BD", lw=1.6, linestyle="--")
    cursor = ax_c.axvline(0.0, color="#D62728", lw=1.4)
    ax_c.set_xlim(0.0, float(t[-1]))
    ax_c.set_ylim(1.0, 10.5)
    ax_cg.set_ylim(-0.08, 1.15)
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Speed (km/h)", color="#2CA02C")
    ax_cg.set_ylabel("Gait g (0=W, 1=R)", color="#9467BD")
    ax_c.set_title("Speed & Gait-Mode Command")
    ax_c.grid(alpha=0.22)

    canvas.draw()
    width, height = canvas.get_width_height()
    out_mp4 = output_dir / "special_compound_sweep.mp4"
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    trail_n = round(2.6 / dt)
    assert proc.stdin is not None
    try:
        for idx in frame_idx:
            s0 = max(0, idx - trail_n)
            seg_pts = q[s0 : idx + 1 : 2].reshape(-1, 1, 2)
            if len(seg_pts) >= 2:
                segs = np.concatenate([seg_pts[:-1], seg_pts[1:]], axis=1)
                lc.set_segments(segs)
                lc.set_array(v[s0 : idx + 1 : 2][:-1])
            head.set_data([q[idx, 0]], [q[idx, 1]])
            g_now = float(g[idx])
            mode = "Walk     " if g_now < 0.05 else ("Run      " if g_now > 0.95 else "Switching")
            hud.set_text(
                f"t = {t[idx]:5.2f} s\n"
                f"v = {v[idx]:5.2f} km/h | g = {g_now:4.2f}\n"
                f"f = {f_arr[idx]:5.2f} Hz   | {mode}"
            )
            hip_l.set_data(t[: idx + 1 : 2], q[: idx + 1 : 2, 0])
            knee_l.set_data(t[: idx + 1 : 2], q[: idx + 1 : 2, 1])
            cursor.set_xdata([t[idx], t[idx]])
            canvas.draw()
            proc.stdin.write(canvas.buffer_rgba())
    finally:
        proc.stdin.close()
        proc.wait()
    return out_mp4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-name", default="flat_all_speed_w2r")
    parser.add_argument("--gamma", type=float, default=10.0)
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = MODELING_OUTPUT_DIR / "sd_ephs" / args.run_name
    ckpt_path = run_dir / "student_checkpoint.pt"
    out_dir = run_dir / "sim_special_trajectories"
    ensure_dir(out_dir)

    checkpoint = load_checkpoint(ckpt_path, "student")
    metadata = checkpoint["metadata"]
    student = restore_model(checkpoint, args.device)
    assert isinstance(student, EnergyShapedPHSStudent)
    student.gamma = float(args.gamma)
    student.prior.allow_extrapolation = (
        True  # Extrapolate physical center & cadence; keep neural cond clamped
    )

    data = load_gait_data(
        tuple(metadata["speeds"]),
        prior_params=ConditionPriorParams(**metadata["prior"]),
        ellipse_params=EllipseParams(**metadata["ellipse"]),
    )
    ref_walk = data.ref_orbits[4].q_deg if 4 in data.ref_orbits else None
    ref_run = data.ref_orbits[7].q_deg if 7 in data.ref_orbits else None

    dt = 1.0 / 240.0
    scenarios = build_scenarios(dt=dt)
    results = []
    metrics_out = {}
    for sc in scenarios:
        t, v, g = sc["schedule"]
        res = run_scenario(student, t, v, g, dt=dt)
        results.append(res)
        metrics_out[sc["id"]] = res["summary"]
        print(f"[{sc['id']}] {res['summary']}")

    write_json(out_dir / "special_trajectories_metrics.json", metrics_out)
    fig_path = plot_overview(scenarios, results, ref_walk, ref_run, out_dir)
    print(f"Saved overview figure: {fig_path}")

    if not args.skip_video:
        mp4_path = save_compound_video(results[-1], ref_walk, ref_run, out_dir)
        print(f"Saved compound mission video: {mp4_path}")


if __name__ == "__main__":
    main()
