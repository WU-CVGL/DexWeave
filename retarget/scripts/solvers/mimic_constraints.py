from __future__ import annotations

import numpy as np


def ordered_mimic_couplings(position_count: int, couplings) -> tuple[tuple[int, int, float, float], ...]:
    normalized = []
    outgoing = {}
    indegree = {}
    incoming = {}
    for source_q, target_q, multiplier, offset in couplings:
        relation = (int(source_q), int(target_q), float(multiplier), float(offset))
        source_q, target_q, multiplier, offset = relation
        if source_q < 0 or source_q >= int(position_count) or target_q < 0 or target_q >= int(position_count):
            raise ValueError(f"Mimic position index is outside q: source_q={source_q}, target_q={target_q}, nq={position_count}")
        if not np.isfinite(multiplier) or not np.isfinite(offset):
            raise ValueError(f"Mimic relation must be finite: source_q={source_q}, target_q={target_q}")
        if target_q in incoming:
            raise ValueError(f"Mimic target has multiple source joints: target_q={target_q}")
        incoming[target_q] = source_q
        normalized.append(relation)
        outgoing.setdefault(source_q, []).append(relation)
        indegree.setdefault(source_q, 0)
        indegree[target_q] = indegree.get(target_q, 0) + 1
    ready = sorted(node for node, degree in indegree.items() if degree == 0)
    node_order = []
    while ready:
        node = ready.pop(0)
        node_order.append(node)
        for _, target_q, _, _ in outgoing.get(node, ()):
            indegree[target_q] -= 1
            if indegree[target_q] == 0:
                ready.append(target_q)
                ready.sort()
    if len(node_order) != len(indegree):
        raise ValueError("Mimic relations must form an acyclic directed graph")
    rank = {node: index for index, node in enumerate(node_order)}
    return tuple(sorted(normalized, key=lambda relation: (rank[relation[0]], rank[relation[1]])))


def mimic_feasible_position_bounds(q_lower: np.ndarray, q_upper: np.ndarray, couplings) -> tuple[np.ndarray, np.ndarray]:
    """Return joint intervals satisfying every descendant limit in an affine mimic forest."""
    lower = np.asarray(q_lower, dtype=float).copy()
    upper = np.asarray(q_upper, dtype=float).copy()
    if lower.ndim != 1 or upper.ndim != 1 or lower.shape != upper.shape:
        raise ValueError("Mimic joint bounds must be one-dimensional arrays with equal shape")
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
        raise ValueError("Mimic joint bounds must be ordered and contain no NaN")

    def _source_interval_inside_target(target_lower: float, target_upper: float, multiplier: float, offset: float) -> tuple[float, float]:
        source_lower, source_upper = sorted(((target_lower - offset) / multiplier, (target_upper - offset) / multiplier))
        while np.isfinite(source_lower) and not target_lower <= multiplier * source_lower + offset <= target_upper:
            next_lower = float(np.nextafter(source_lower, source_upper))
            if next_lower == source_lower:
                raise ValueError("Mimic relation has no floating-point source value inside target bounds")
            source_lower = next_lower
        while np.isfinite(source_upper) and not target_lower <= multiplier * source_upper + offset <= target_upper:
            next_upper = float(np.nextafter(source_upper, source_lower))
            if next_upper == source_upper:
                raise ValueError("Mimic relation has no floating-point source value inside target bounds")
            source_upper = next_upper
        return source_lower, source_upper

    ordered = ordered_mimic_couplings(lower.size, couplings)
    for source_q, target_q, multiplier, offset in reversed(ordered):
        if multiplier == 0.0:
            if not lower[target_q] <= offset <= upper[target_q]:
                raise ValueError(f"Mimic constant is outside target bounds: source_q={source_q}, target_q={target_q}")
            lower[target_q] = upper[target_q] = offset
            continue
        mapped = _source_interval_inside_target(float(lower[target_q]), float(upper[target_q]), multiplier, offset)
        lower[source_q] = max(float(lower[source_q]), mapped[0])
        upper[source_q] = min(float(upper[source_q]), mapped[1])
        if lower[source_q] > upper[source_q]:
            raise ValueError(f"Mimic relation has no joint-limit-feasible source range: source_q={source_q}, target_q={target_q}")
    for source_q, target_q, multiplier, offset in ordered:
        if multiplier == 0.0:
            lower[target_q] = upper[target_q] = offset
            continue
        mapped = sorted((float(lower[source_q]) * multiplier + offset, float(upper[source_q]) * multiplier + offset))
        lower[target_q] = max(float(lower[target_q]), mapped[0])
        upper[target_q] = min(float(upper[target_q]), mapped[1])
        if lower[target_q] > upper[target_q]:
            raise ValueError(f"Mimic relation has no joint-limit-feasible target range: source_q={source_q}, target_q={target_q}")
    return lower, upper
