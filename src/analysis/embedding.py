"""16D phase-space embedding health and non-local separation diagnostics for P3 readiness."""

from collections import defaultdict
from typing import Any

import numpy as np

from src.analysis.data import EPS
from src.config import D_PER_INDICES
from src.preprocess.loader import FloatArray


def compute_phase_space_embedding_health(
    mean_q_by_key: dict[tuple[str, int, int], FloatArray],
    mean_dq_by_key: dict[tuple[str, int, int], FloatArray],
    indices: tuple[int, ...] = D_PER_INDICES,
    min_phase_sep: float = 0.15,
) -> list[dict[str, Any]]:
    """Measure 16D mean-orbit non-local separation and 15D normal-space transverse radius per condition."""
    groups: dict[tuple[int, int], list[tuple[str, int, int]]] = defaultdict(list)
    for key in sorted(mean_q_by_key):
        groups[key[1:]].append(key)

    rows: list[dict[str, Any]] = []
    width = len(indices)
    channels = indices if 4 in indices else (*indices, 4)
    ankle = channels.index(4)

    for (sp, gr), keys in sorted(groups.items()):
        if len(keys) < 2:
            continue

        q_all = np.stack([mean_q_by_key[k][:, channels] for k in keys])
        dq_all = np.stack([mean_dq_by_key[k][:, channels] for k in keys])
        axes = (0, 1)
        qn = (q_all - q_all.mean(axis=axes)) / np.maximum(q_all.std(axis=axes), EPS)
        dqn = (dq_all - dq_all.mean(axis=axes)) / np.maximum(dq_all.std(axis=axes), EPS)

        x_all = np.concatenate((qn[..., :width], dqn[..., :width]), axis=2)
        x_mean = x_all.mean(axis=0)
        ankle_mean = np.stack((qn[..., ankle].mean(axis=0), dqn[..., ankle].mean(axis=0)), axis=1)

        m = len(x_mean)
        delta = np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
        mask = np.minimum(delta, m - delta) / m >= min_phase_sep
        distances = np.linalg.norm(x_mean[:, None] - x_mean[None], axis=2)
        ankle_distances = np.linalg.norm(ankle_mean[:, None] - ankle_mean[None], axis=2)

        separation = float(np.min(distances[mask]))
        # Project deviations onto the (2*width - 1)-D normal space orthogonal to the mean orbit tangent.
        tangents = np.roll(x_mean, -1, axis=0) - np.roll(x_mean, 1, axis=0)
        tangents = tangents / np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), EPS)
        diff = x_all - x_mean[None]
        tangential = np.sum(diff * tangents[None], axis=2, keepdims=True) * tangents[None]
        normal_diff = diff - tangential
        radius = float(np.sqrt(np.mean(np.sum(normal_diff**2, axis=2))))

        rows.append(
            {
                "speed_kph": sp,
                "grade": gr,
                "d_nonlocal_16d": separation,
                "r_transverse_16d": radius,
                "sep_ratio_16d": separation / max(radius, EPS),
                "orbit_diam_16d": float(np.max(distances)),
                "d_nonlocal_ankle2d": float(np.min(ankle_distances[mask])),
            }
        )
    return rows
