"""Quantitative evaluation and publication-quality visualizations for PHS-SGVF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection

from .data import FLAT_SPEEDS, GaitTrial
from .phs_diffusion_model import PHSSGVFModel

SPEED_COLORS: dict[int, str] = {
    3: "#4EA8DE",
    4: "#1D70B8",
    5: "#009E73",
    6: "#E69F00",
    7: "#D55E00",
    8: "#CC79A7",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _estimate_freq_from_traj(q_deg: np.ndarray, dt: float) -> float:
    sig = q_deg[:, 0] - np.mean(q_deg[:, 0])
    freqs = np.fft.rfftfreq(len(sig), d=dt)
    power = np.abs(np.fft.rfft(sig))
    if len(power) <= 1:
        return 0.0
    return float(freqs[int(np.argmax(power[1:])) + 1])


def _symmetric_chamfer_deg(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Symmetric nearest-neighbor RMS distance (deg) between two 2D phase-space point clouds."""
    tree_b = cKDTree(pts_b)
    d_ab, _ = tree_b.query(pts_a, k=1)
    tree_a = cKDTree(pts_a)
    d_ba, _ = tree_a.query(pts_b, k=1)
    return float(0.5 * (np.sqrt(np.mean(d_ab**2)) + np.sqrt(np.mean(d_ba**2))))


def _steady_limit_cycle(
    model: PHSSGVFModel,
    speed_kph: float,
    gait_code: float,
    dt: float = 0.01,
    warmup_s: float = 3.0,
    record_s: float = 3.0,
) -> tuple[np.ndarray, float]:
    """Roll out to steady state and return (steady_q_deg, estimated_freq_hz)."""
    qc = model.metadata.prior.center_deg_np(speed_kph, gait_code)
    q0 = qc + np.array([15.0, 0.0], dtype=np.float32)
    total_steps = int(round((warmup_s + record_s) / dt))
    warmup_steps = int(round(warmup_s / dt))
    v_sched = np.full((total_steps,), float(speed_kph), dtype=np.float32)
    g_sched = np.full((total_steps,), float(gait_code), dtype=np.float32)
    out = model.rollout_schedule(q0, v_sched, g_sched, dt=dt)
    steady = out["q_deg"][warmup_steps:]
    freq = _estimate_freq_from_traj(steady, dt=dt)
    return steady, freq


def evaluate_model_metrics(
    model: PHSSGVFModel,
    all_trials: list[GaitTrial],
    output_dir: Path,
) -> dict[str, Any]:
    """Compute per-speed phase-portrait Chamfer RMSE and frequency accuracy."""
    by_speed: dict[int, list[GaitTrial]] = {v: [] for v in FLAT_SPEEDS}
    for tr in all_trials:
        if tr.speed_kph in by_speed:
            by_speed[tr.speed_kph].append(tr)

    metrics: dict[str, Any] = {
        "holdout_speed": model.metadata.holdout_speed,
        "score_gain": float(model.score_gain.item()),
        "per_speed": {},
    }

    for v in FLAT_SPEEDS:
        trs = by_speed[v]
        if not trs:
            continue
        g = 0.0 if v <= 5 else 1.0
        steady_q, pred_freq = _steady_limit_cycle(model, float(v), g)
        gt_cloud = np.vstack([tr.q_deg[::3] for tr in trs])
        gt_freq = float(np.mean([tr.freq_hz for tr in trs]))
        chamfer = _symmetric_chamfer_deg(steady_q, gt_cloud)

        # Also evaluate per-subject mean Chamfer
        subj_chamfers = [_symmetric_chamfer_deg(steady_q, tr.q_deg[::2]) for tr in trs]
        metrics["per_speed"][str(v)] = {
            "gait": "Walk" if g < 0.5 else "Run",
            "is_holdout": bool(model.metadata.holdout_speed == v),
            "chamfer_pooled_deg": round(chamfer, 3),
            "chamfer_subject_mean_deg": round(float(np.mean(subj_chamfers)), 3),
            "gt_freq_hz": round(gt_freq, 3),
            "pred_freq_hz": round(pred_freq, 3),
            "freq_abs_err_hz": round(abs(pred_freq - gt_freq), 3),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


@torch.no_grad()
def plot_vector_fields(
    model: PHSSGVFModel,
    all_trials: list[GaitTrial],
    output_dir: Path,
) -> Path:
    """Plot Fig 1: Diffusion Score attraction field vs PHS-SGVF total field & basin convergence."""
    _configure_style()
    device = next(model.parameters()).device

    cases = [
        (4, 0.0, "Walk 4 km/h (g = 0.0)"),
        (7, 1.0, "Run 7 km/h (g = 1.0)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.2), constrained_layout=True)

    hip_grid = np.linspace(-36.0, 32.0, 26)
    knee_grid = np.linspace(-10.0, 82.0, 26)
    H, K = np.meshgrid(hip_grid, knee_grid)
    pts_deg = np.column_stack([H.ravel(), K.ravel()]).astype(np.float32)

    for row, (v_kph, g_code, label) in enumerate(cases):
        gt_pts = np.vstack([tr.q_deg[::5] for tr in all_trials if tr.speed_kph == v_kph])
        steady_q, _ = _steady_limit_cycle(model, float(v_kph), g_code)

        pts_t = torch.from_numpy(pts_deg).to(device)
        v_t = torch.full((len(pts_deg), 1), float(v_kph), device=device, dtype=torch.float32)
        g_t = torch.full((len(pts_deg), 1), float(g_code), device=device, dtype=torch.float32)
        q_tilde = model.to_centered_tilde(pts_t, v_t, g_t)
        comps = model.components(q_tilde, v_t, g_t)

        score_vec = comps["score_raw"].cpu().numpy()
        total_vec = (comps["total"] * model.prior.scale_deg).cpu().numpy()

        # Left column: Diffusion Score normal attraction field
        ax_l = axes[row, 0]
        s_mag = np.linalg.norm(score_vec, axis=1).reshape(H.shape)
        cf = ax_l.contourf(H, K, s_mag, levels=18, cmap="Blues", alpha=0.55)
        s_unit = score_vec / (np.linalg.norm(score_vec, axis=1, keepdims=True) + 1e-6)
        ax_l.quiver(
            H,
            K,
            s_unit[:, 0].reshape(H.shape),
            s_unit[:, 1].reshape(H.shape),
            color="#1B3B6F",
            alpha=0.65,
            scale=28,
            width=0.0032,
        )
        ax_l.scatter(gt_pts[:, 0], gt_pts[:, 1], s=2.0, color="#66C2A5", alpha=0.28, label="12-subject data")
        ax_l.plot(steady_q[:, 0], steady_q[:, 1], color="#111111", lw=2.2, label="PHS-SGVF limit cycle")
        ax_l.set_title(f"{label} — Diffusion Score Normal Field")
        ax_l.set_xlabel("Left hip pitch (°)")
        ax_l.set_ylabel("Left knee pitch (°)")
        ax_l.set_xlim(-35, 30)
        ax_l.set_ylim(-8, 80)
        if row == 0:
            ax_l.legend(loc="upper right", fontsize=9)
        fig.colorbar(cf, ax=ax_l, fraction=0.046, pad=0.03, label="||Score||")

        # Right column: Total PHS-SGVF velocity field + multi-IC convergence
        ax_r = axes[row, 1]
        t_mag = np.linalg.norm(total_vec, axis=1).reshape(H.shape)
        t_unit = total_vec / (np.linalg.norm(total_vec, axis=1, keepdims=True) + 1e-6)
        ax_r.quiver(
            H,
            K,
            t_unit[:, 0].reshape(H.shape),
            t_unit[:, 1].reshape(H.shape),
            t_mag.reshape(H.shape),
            cmap="viridis",
            alpha=0.75,
            scale=28,
            width=0.0034,
        )
        ax_r.scatter(gt_pts[:, 0], gt_pts[:, 1], s=2.0, color="#BBBBBB", alpha=0.25)

        # Roll out from 4 perturbed initial conditions (outer + inner center)
        qc = model.metadata.prior.center_deg_np(float(v_kph), g_code)
        ics = [
            qc + np.array([28.0, 28.0]),
            qc + np.array([-26.0, -24.0]),
            qc + np.array([2.5, -2.5]),
            qc + np.array([-24.0, 34.0]),
        ]
        ic_colors = ["#D62728", "#FF7F0E", "#9467BD", "#2CA02C"]
        n_steps = 280
        v_sched = np.full((n_steps,), float(v_kph), dtype=np.float32)
        g_sched = np.full((n_steps,), float(g_code), dtype=np.float32)
        for idx, (ic, col) in enumerate(zip(ics, ic_colors)):
            traj = model.rollout_schedule(ic, v_sched, g_sched, dt=0.01)["q_deg"]
            ax_r.plot(traj[:, 0], traj[:, 1], color=col, lw=1.6, alpha=0.9, label="Perturbed ICs" if idx == 0 else None)
            ax_r.scatter([ic[0]], [ic[1]], color=col, s=36, marker="*", zorder=6)

        ax_r.plot(steady_q[:, 0], steady_q[:, 1], color="#111111", lw=2.3, linestyle="--", label="Steady limit cycle")
        ax_r.set_title(f"{label} — PHS-SGVF Total Field & Convergence")
        ax_r.set_xlabel("Left hip pitch (°)")
        ax_r.set_ylabel("Left knee pitch (°)")
        ax_r.set_xlim(-35, 30)
        ax_r.set_ylim(-8, 80)
        if row == 0:
            ax_r.legend(loc="upper right", fontsize=9)

    out_path = output_dir / "fig1_vector_fields.png"
    fig.savefig(out_path)
    fig.savefig(output_dir / "fig1_vector_fields.svg")
    plt.close(fig)
    return out_path


def _build_walk_to_run_schedule(dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Smooth schedule: 3->5 km/h Walk, 5->6 km/h Walk->Run transition, 6->8 km/h Run."""
    # Phase durations in seconds
    t_hold_start = 1.6  # settle at 3 km/h
    t_walk_ramp = 3.2   # 3 -> 5 km/h
    t_trans = 2.4       # 5 -> 6 km/h with gait 0 -> 1
    t_run_ramp = 3.2    # 6 -> 8 km/h
    t_hold_end = 1.6    # settle at 8 km/h

    n1 = int(round(t_hold_start / dt))
    n2 = int(round(t_walk_ramp / dt))
    n3 = int(round(t_trans / dt))
    n4 = int(round(t_run_ramp / dt))
    n5 = int(round(t_hold_end / dt))

    v1 = np.full(n1, 3.0)
    g1 = np.zeros(n1)

    v2 = np.linspace(3.0, 5.0, n2)
    g2 = np.zeros(n2)

    s = np.linspace(0.0, 1.0, n3)
    smooth_s = 0.5 - 0.5 * np.cos(np.pi * s)
    v3 = 5.0 + 1.0 * smooth_s
    g3 = smooth_s

    v4 = np.linspace(6.0, 8.0, n4)
    g4 = np.ones(n4)

    v5 = np.full(n5, 8.0)
    g5 = np.ones(n5)

    return (
        np.concatenate([v1, v2, v3, v4, v5]).astype(np.float32),
        np.concatenate([g1, g2, g3, g4, g5]).astype(np.float32),
    )


def plot_speed_generalization(
    model: PHSSGVFModel,
    all_trials: list[GaitTrial],
    output_dir: Path,
) -> Path:
    """Plot Fig 2: 6-speed fit, interpolation + low-speed extrapolation, gait switch, continuous sweep."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 10.2), constrained_layout=True)

    # Panel (a): 6-speed steady limit cycles vs 12-subject data cloud
    ax = axes[0, 0]
    for v in FLAT_SPEEDS:
        g = 0.0 if v <= 5 else 1.0
        gt_pts = np.vstack([tr.q_deg[::8] for tr in all_trials if tr.speed_kph == v])
        steady_q, freq = _steady_limit_cycle(model, float(v), g)
        col = SPEED_COLORS[v]
        ax.scatter(gt_pts[:, 0], gt_pts[:, 1], s=1.5, color=col, alpha=0.14)
        ls = "-" if g < 0.5 else "--"
        tag = f"{'W' if g < 0.5 else 'R'}{v} ({freq:.2f} Hz)"
        ax.plot(steady_q[:, 0], steady_q[:, 1], color=col, lw=2.0, linestyle=ls, label=tag)
    ax.set_title("(a) 6-Speed Reconstruction vs 12-Subject Data Cloud")
    ax.set_xlabel("Left hip pitch (°)")
    ax.set_ylabel("Left knee pitch (°)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax.grid(alpha=0.22)

    # Panel (b): Unseen speed interpolation & low-speed extrapolation (2.0, 2.5 km/h)
    ax = axes[0, 1]
    query_cases = [
        (2.0, 0.0, "Extrap 2.0 km/h (W)", "#8C564B", ":"),
        (2.5, 0.0, "Extrap 2.5 km/h (W)", "#17BECF", ":"),
        (3.5, 0.0, "Interp 3.5 km/h (W)", "#4EA8DE", "-"),
        (4.5, 0.0, "Interp 4.5 km/h (W)", "#009E73", "-"),
        (6.5, 1.0, "Interp 6.5 km/h (R)", "#E69F00", "--"),
        (7.5, 1.0, "Interp 7.5 km/h (R)", "#CC79A7", "--"),
    ]
    for v_q, g_q, lbl, col, ls in query_cases:
        steady_q, freq = _steady_limit_cycle(model, v_q, g_q)
        ax.plot(steady_q[:, 0], steady_q[:, 1], color=col, lw=2.0, linestyle=ls, label=f"{lbl} [{freq:.2f} Hz]")
    ax.set_title("(b) Unseen Speed Interpolation & Low-Speed Extrapolation")
    ax.set_xlabel("Left hip pitch (°)")
    ax.set_ylabel("Left knee pitch (°)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.22)

    # Panel (c): Continuous Walk -> Run gait-code morphing at fixed v = 5.5 km/h
    ax = axes[1, 0]
    g_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    cmap = plt.get_cmap("plasma")
    for g_val in g_vals:
        steady_q, freq = _steady_limit_cycle(model, 5.5, g_val)
        col = cmap(0.12 + 0.76 * g_val)
        ax.plot(
            steady_q[:, 0],
            steady_q[:, 1],
            color=col,
            lw=2.1,
            label=f"v=5.5, g={g_val:.2f} ({freq:.2f} Hz)",
        )
    ax.set_title("(c) Gait-Code Morphing at Fixed Speed (v = 5.5 km/h)")
    ax.set_xlabel("Left hip pitch (°)")
    ax.set_ylabel("Left knee pitch (°)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.22)

    # Panel (d): Continuous 3 -> 8 km/h Walk-to-Run sweep (static phase portrait)
    ax = axes[1, 1]
    v_sched, g_sched = _build_walk_to_run_schedule(dt=0.01)
    q0 = np.array([22.0, 35.0], dtype=np.float32)  # perturbed off-manifold start
    roll = model.rollout_schedule(q0, v_sched, g_sched, dt=0.01)
    pts = roll["q_deg"].reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="viridis", norm=plt.Normalize(3.0, 8.0), linewidths=1.9)
    lc.set_array(roll["speed_kph"][:-1])
    ax.add_collection(lc)
    ax.scatter([q0[0]], [q0[1]], color="#D62728", s=70, marker="*", zorder=8, label="Perturbed start")
    ax.autoscale()
    ax.set_title("(d) Continuous 3 → 8 km/h Walk-to-Run Sweep")
    ax.set_xlabel("Left hip pitch (°)")
    ax.set_ylabel("Left knee pitch (°)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.22)
    fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.03, label="Speed (km/h)")

    out_path = output_dir / "fig2_speed_generalization.png"
    fig.savefig(out_path)
    fig.savefig(output_dir / "fig2_speed_generalization.svg")
    plt.close(fig)
    return out_path


def create_walk_to_run_animation(
    model: PHSSGVFModel,
    all_trials: list[GaitTrial],
    output_dir: Path,
    dt: float = 0.01,
    frame_stride: int = 4,
    fps: int = 25,
) -> Path:
    """Generate the centerpiece Walk->Run continuous speed-sweep GIF animation."""
    _configure_style()
    v_sched, g_sched = _build_walk_to_run_schedule(dt=dt)
    q0 = np.array([22.0, 35.0], dtype=np.float32)
    roll = model.rollout_schedule(q0, v_sched, g_sched, dt=dt)

    q_deg = roll["q_deg"]
    t_arr = roll["time_s"]
    v_arr = roll["speed_kph"]
    g_arr = roll["gait_code"]
    f_arr = roll["freq_hz"]

    walk_bg = np.vstack([tr.q_deg[::10] for tr in all_trials if tr.speed_kph in (3, 4, 5)])
    run_bg = np.vstack([tr.q_deg[::10] for tr in all_trials if tr.speed_kph in (6, 7, 8)])

    fig = plt.figure(figsize=(11.4, 5.6), dpi=140)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], wspace=0.26, hspace=0.34)
    ax_phase = fig.add_subplot(gs[:, 0])
    ax_wave = fig.add_subplot(gs[0, 1])
    ax_ctrl = fig.add_subplot(gs[1, 1])

    # Background 12-subject Walk / Run clouds
    ax_phase.scatter(walk_bg[:, 0], walk_bg[:, 1], s=2.0, color="#4EA8DE", alpha=0.14, label="Walk 3–5 data")
    ax_phase.scatter(run_bg[:, 0], run_bg[:, 1], s=2.0, color="#E69F00", alpha=0.14, label="Run 6–8 data")
    ax_phase.scatter([q0[0]], [q0[1]], color="#D62728", s=65, marker="*", zorder=7, label="Start")

    norm = plt.Normalize(3.0, 8.0)
    cmap = plt.get_cmap("viridis")
    trail_lc = LineCollection([], cmap=cmap, norm=norm, linewidths=2.2, zorder=5)
    ax_phase.add_collection(trail_lc)
    head_pt, = ax_phase.plot([], [], "o", color="#D62728", markersize=7.5, zorder=8)

    ax_phase.set_xlim(-32, 28)
    ax_phase.set_ylim(-5, 78)
    ax_phase.set_xlabel("Left hip pitch (°)")
    ax_phase.set_ylabel("Left knee pitch (°)")
    ax_phase.set_title("PHS-SGVF Continuous Walk → Run Phase Portrait")
    ax_phase.legend(loc="lower right", fontsize=8.5)
    ax_phase.grid(alpha=0.22)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax_phase, fraction=0.045, pad=0.02, label="Speed (km/h)")

    hud = ax_phase.text(
        0.03,
        0.96,
        "",
        transform=ax_phase.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#CCCCCC"},
    )

    # Right top: real-time hip/knee waveforms
    hip_line, = ax_wave.plot([], [], color="#1D70B8", lw=1.8, label="Hip pitch (°)")
    knee_line, = ax_wave.plot([], [], color="#D55E00", lw=1.8, label="Knee pitch (°)")
    ax_wave.set_xlim(0.0, float(t_arr[-1]))
    ax_wave.set_ylim(-30, 78)
    ax_wave.set_ylabel("Angle (°)")
    ax_wave.set_title("Generated Joint Angles")
    ax_wave.legend(loc="upper left", fontsize=8.5, ncol=2)
    ax_wave.grid(alpha=0.22)

    # Right bottom: speed & gait code command
    ax_ctrl.plot(t_arr, v_arr, color="#2CA02C", lw=1.8, label="Speed (km/h)")
    ax_ctrl_g = ax_ctrl.twinx()
    ax_ctrl_g.plot(t_arr, g_arr, color="#9467BD", lw=1.6, linestyle="--", label="Gait code g")
    cursor_line = ax_ctrl.axvline(0.0, color="#D62728", lw=1.4)
    ax_ctrl.set_xlim(0.0, float(t_arr[-1]))
    ax_ctrl.set_ylim(2.5, 8.6)
    ax_ctrl_g.set_ylim(-0.08, 1.15)
    ax_ctrl.set_xlabel("Time (s)")
    ax_ctrl.set_ylabel("Speed (km/h)", color="#2CA02C")
    ax_ctrl_g.set_ylabel("Gait code (0=W, 1=R)", color="#9467BD")
    ax_ctrl.set_title("Commanded Speed & Gait-Code Schedule")
    ax_ctrl.grid(alpha=0.22)

    frame_indices = list(range(1, len(t_arr), frame_stride))
    if frame_indices[-1] != len(t_arr) - 1:
        frame_indices.append(len(t_arr) - 1)
    trail_window = int(round(3.5 / dt))

    def _update(idx: int):
        start = max(0, idx - trail_window)
        seg_pts = q_deg[start : idx + 1].reshape(-1, 1, 2)
        if len(seg_pts) >= 2:
            segs = np.concatenate([seg_pts[:-1], seg_pts[1:]], axis=1)
            trail_lc.set_segments(segs)
            trail_lc.set_array(v_arr[start:idx])
        head_pt.set_data([q_deg[idx, 0]], [q_deg[idx, 1]])

        g_now = float(g_arr[idx])
        mode = "Walk" if g_now < 0.05 else ("Run" if g_now > 0.95 else "Walk → Run")
        hud.set_text(
            f"t = {t_arr[idx]:4.2f} s\n"
            f"v = {v_arr[idx]:4.2f} km/h  |  g = {g_now:4.2f} ({mode})\n"
            f"f = {f_arr[idx]:4.2f} Hz"
        )

        hip_line.set_data(t_arr[: idx + 1], q_deg[: idx + 1, 0])
        knee_line.set_data(t_arr[: idx + 1], q_deg[: idx + 1, 1])
        cursor_line.set_xdata([t_arr[idx], t_arr[idx]])
        return trail_lc, head_pt, hud, hip_line, knee_line, cursor_line

    anim = FuncAnimation(fig, _update, frames=frame_indices, interval=1000 // fps, blit=False)
    out_path = output_dir / "walk_to_run_sweep.gif"
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path
