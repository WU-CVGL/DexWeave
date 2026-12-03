from __future__ import annotations

import numpy as np


SINGLE_TOE_HEADING_MIN_HORIZONTAL_RATIO = 0.65


def continuous_single_toe_heading_rad(
    foot_positions: np.ndarray,
    toe_positions: np.ndarray,
    min_horizontal_ratio: float = SINGLE_TOE_HEADING_MIN_HORIZONTAL_RATIO,
) -> np.ndarray:
    """Recover the observable continuous heading from one ankle-to-toe track."""
    foot = np.asarray(foot_positions, dtype=float)
    toe = np.asarray(toe_positions, dtype=float)
    if foot.shape != toe.shape or foot.ndim != 2 or foot.shape[1] != 3:
        raise ValueError(
            "single-toe heading requires matching (T, 3) foot/toe positions"
        )
    if foot.shape[0] <= 0:
        return np.zeros((0,), dtype=float)

    direction = toe - foot
    full_norm = np.linalg.norm(direction, axis=1)
    horizontal_norm = np.linalg.norm(direction[:, :2], axis=1)
    finite = (
        np.all(np.isfinite(direction), axis=1)
        & np.isfinite(full_norm)
        & np.isfinite(horizontal_norm)
        & (full_norm > 1e-8)
        & (horizontal_norm > 1e-8)
    )
    horizontal_ratio = np.zeros_like(full_norm)
    horizontal_ratio[finite] = horizontal_norm[finite] / full_norm[finite]
    marker_heading = np.zeros_like(full_norm)
    marker_heading[finite] = np.arctan2(
        direction[finite, 1],
        direction[finite, 0],
    )

    reliable = finite & (
        horizontal_ratio >= float(min_horizontal_ratio)
    )
    reliable_idx = np.flatnonzero(reliable)
    if reliable_idx.size <= 0:
        finite_idx = np.flatnonzero(finite)
        if finite_idx.size <= 0:
            raise ValueError("single-toe heading has no finite direction sample")
        best_idx = int(finite_idx[np.argmax(horizontal_ratio[finite_idx])])
        return np.full(
            (foot.shape[0],),
            float(marker_heading[best_idx]),
            dtype=float,
        )

    reliable_heading = np.unwrap(marker_heading[reliable_idx])
    return np.interp(
        np.arange(foot.shape[0], dtype=float),
        reliable_idx.astype(float),
        reliable_heading,
    )


def continuous_foot_heading_from_lateral_axis_rad(foot_rotations: np.ndarray, lateral_local: np.ndarray) -> np.ndarray:
    """Recover continuous Z-up heading from a rigid foot axis that remains observable through foot pitch."""
    rotations = np.asarray(foot_rotations, dtype=float)
    lateral = np.asarray(lateral_local, dtype=float).reshape(3)
    lateral_norm = float(np.linalg.norm(lateral))
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or not np.all(np.isfinite(rotations)) or not np.isfinite(lateral_norm) or lateral_norm <= 1e-8:
        raise ValueError("rigid foot heading requires finite (T, 3, 3) rotations and a nonzero local lateral axis")
    lateral_world = np.einsum("tij,j->ti", rotations, lateral / lateral_norm)
    forward_proxy = np.column_stack((lateral_world[:, 1], -lateral_world[:, 0], np.zeros((rotations.shape[0],), dtype=float)))
    return continuous_single_toe_heading_rad(np.zeros_like(forward_proxy), forward_proxy)
