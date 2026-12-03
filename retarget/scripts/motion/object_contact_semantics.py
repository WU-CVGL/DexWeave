from typing import Dict, List, Optional, Tuple

import numpy as np

from retargeting.body_retargeting import _build_canonical_hand_frame

CONTACT_MODE_WINDOW_SEC = 4.0 / 30.0


def _frame_point_world(data, fid: int, local_offset: Optional[np.ndarray] = None) -> np.ndarray:
    M = data.oMf[fid]
    if local_offset is None:
        return M.translation.copy()
    o = np.asarray(local_offset, dtype=float)
    if float(np.linalg.norm(o)) < 1e-12:
        return M.translation.copy()
    return M.translation.copy() + M.rotation @ o


def _world_to_obj_point(obj_pose: np.ndarray, p_world: np.ndarray) -> np.ndarray:
    T = np.asarray(obj_pose, dtype=float)
    R = T[:3, :3]
    t = T[:3, 3]
    return R.T @ (np.asarray(p_world, dtype=float) - t)


def _robot_hand_contact_dir_local(
    macro,
    solver,
    data,
    side: str,
    R_hand: np.ndarray,
    p_hand: np.ndarray,
) -> np.ndarray:
    side_prefix = str(side).lower()
    idx_knuckle = macro.ids.get(f"{side_prefix}_index_knuckle", None)
    mid_knuckle = macro.ids.get(f"{side_prefix}_middle_knuckle", None)
    pky_knuckle = macro.ids.get(f"{side_prefix}_pinky_knuckle", None)
    ring_knuckle = macro.ids.get(f"{side_prefix}_ring_knuckle", None)
    thumb_base = macro.ids.get(f"{side_prefix}_thumb_base", None)

    frame_world = None
    if idx_knuckle is not None and mid_knuckle is not None and pky_knuckle is not None:
        frame_world = _build_canonical_hand_frame(
            p_hand,
            data.oMf[idx_knuckle].translation,
            data.oMf[mid_knuckle].translation,
            data.oMf[pky_knuckle].translation,
            side=side_prefix,
            p_thumb=None if thumb_base is None else data.oMf[thumb_base].translation,
            p_ring=None if ring_knuckle is None else data.oMf[ring_knuckle].translation,
        )
    if frame_world is not None:
        d_normal_world = np.asarray(frame_world[2], dtype=float)
        contact_dir_local = R_hand.T @ d_normal_world
        n = float(np.linalg.norm(contact_dir_local))
        if n > 1e-9:
            return contact_dir_local / n
    return np.array([-1.0, 0.0, 0.0], dtype=float)


def _side_wrist_ref(targets: Dict, side: str) -> Optional[np.ndarray]:
    wrist_ref = targets.get("l_wrist_ref" if side == "L" else "r_wrist_ref", None)
    return None if wrist_ref is None else np.array(wrist_ref, dtype=float, copy=True)


def _side_palm_ref(targets: Dict, side: str) -> Optional[np.ndarray]:
    palm_ref = targets.get("l_palm_proxy_ref" if side == "L" else "r_palm_proxy_ref", None)
    return None if palm_ref is None else np.asarray(palm_ref, dtype=float)


def _iter_side_target_points(targets: Dict, side: str) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    prefix = "l" if side == "L" else "r"
    tip_key = f"{prefix}_fingers_tips_true"

    def _select_chain_targets() -> Dict[str, Dict]:
        chain_targets = (
            targets.get(f"{prefix}_fingers_chain_true", None)
            or targets.get(f"{prefix}_hand_shape_joints", None)
            or {}
        )
        out_chain = {}
        for finger in ["thumb", "index", "middle", "ring", "pinky"]:
            chain = chain_targets.get(finger, None)
            if chain:
                out_chain[finger] = chain
        return out_chain

    tip_targets = (
        targets.get(tip_key, None)
        or {}
    )
    for finger, mat in tip_targets.items():
        if mat is not None:
            out[finger] = np.asarray(mat[:3, 3], dtype=float)
    for finger, chain in _select_chain_targets().items():
        for label, mat in chain.items():
            if label == "tip" or mat is None:
                continue
            if label == "j3" and finger not in out:
                out[finger] = np.asarray(mat[:3, 3], dtype=float)
            out[f"{finger}:{label}"] = np.asarray(mat[:3, 3], dtype=float)
    palm_ref = _raw_side_palm_proxy_world(targets, side)
    if palm_ref is None:
        palm_ref = _side_palm_ref(targets, side)
    if palm_ref is not None:
        out["palm_proxy"] = np.asarray(palm_ref, dtype=float)
    wrist_ref = _side_wrist_ref(targets, side)
    if wrist_ref is not None:
        out["wrist"] = np.asarray(wrist_ref[:3, 3], dtype=float)
    return out


def _raw_side_palm_proxy_world(frame_targets: Dict, side: str) -> Optional[np.ndarray]:
    prefix = "l" if side == "L" else "r"
    chain_all = (
        frame_targets.get(f"{prefix}_fingers_chain_true", None)
        or frame_targets.get(f"{prefix}_hand_shape_joints", None)
        or {}
    )
    knuckles = []
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        chain = chain_all.get(finger, None) or {}
        j1 = chain.get("j1", None)
        if j1 is not None:
            knuckles.append(np.asarray(j1[:3, 3], dtype=float))
    if knuckles:
        return np.mean(np.stack(knuckles, axis=0), axis=0)
    wrist_ref = frame_targets.get(f"{prefix}_wrist_ref", None)
    if wrist_ref is not None:
        return np.asarray(wrist_ref[:3, 3], dtype=float)
    return None


def _build_raw_sequence_contact_targets(sequence_data: Dict) -> List[Dict]:
    T = int(len(sequence_data.get("pelvis_T", [])))
    out: List[Dict] = []
    l_chain_all = sequence_data.get("l_chain", None) or {}
    r_chain_all = sequence_data.get("r_chain", None) or {}
    l_tips_all = sequence_data.get("l_tips", None) or {}
    r_tips_all = sequence_data.get("r_tips", None) or {}
    l_shape_all = (
        sequence_data.get("l_hand_shape_joints", None)
        or {}
    )
    r_shape_all = (
        sequence_data.get("r_hand_shape_joints", None)
        or {}
    )
    obj_seq = sequence_data.get("obj_T", None)
    l_wrist_seq = sequence_data.get("l_wrist_T", None)
    r_wrist_seq = sequence_data.get("r_wrist_T", None)

    for t in range(T):
        frame_targets: Dict[str, object] = {
            "obj_pose": None if obj_seq is None else obj_seq[t],
            "l_wrist_ref": None if l_wrist_seq is None else l_wrist_seq[t],
            "r_wrist_ref": None if r_wrist_seq is None else r_wrist_seq[t],
            "l_fingers_tips_true": {
                finger: mats[t] for finger, mats in l_tips_all.items()
            } if l_tips_all else {},
            "r_fingers_tips_true": {
                finger: mats[t] for finger, mats in r_tips_all.items()
            } if r_tips_all else {},
            "l_fingers_chain_true": {
                finger: {label: mats[t] for label, mats in chain.items()}
                for finger, chain in l_chain_all.items()
            } if l_chain_all else {},
            "r_fingers_chain_true": {
                finger: {label: mats[t] for label, mats in chain.items()}
                for finger, chain in r_chain_all.items()
            } if r_chain_all else {},
            "l_hand_shape_joints": {
                finger: {
                    label: mats[t]
                    for label, mats in observations.items()
                }
                for finger, observations in l_shape_all.items()
            } if l_shape_all else {},
            "r_hand_shape_joints": {
                finger: {
                    label: mats[t]
                    for label, mats in observations.items()
                }
                for finger, observations in r_shape_all.items()
            } if r_shape_all else {},
        }
        out.append(frame_targets)
    return out


def _longest_true_run(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for flag in np.asarray(mask, dtype=bool):
        if bool(flag):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def _true_segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size <= 0:
        return []
    out: List[Tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
    for value in idx[1:]:
        value = int(value)
        if value == prev + 1:
            prev = value
            continue
        out.append((start, prev))
        start = value
        prev = value
    out.append((start, prev))
    return out


def _merge_close_segments(segments: List[Tuple[int, int]], max_gap: int) -> List[Tuple[int, int]]:
    if not segments:
        return []
    max_gap = max(0, int(max_gap))
    merged: List[Tuple[int, int]] = [tuple(segments[0])]
    for start, end in segments[1:]:
        prev_start, prev_end = merged[-1]
        if int(start) - int(prev_end) - 1 <= max_gap:
            merged[-1] = (prev_start, int(end))
        else:
            merged.append((int(start), int(end)))
    return merged


def _alpha_from_segments(T: int, segments: List[Tuple[int, int]], transition: int) -> np.ndarray:
    alpha = np.zeros((int(T),), dtype=float)
    if T <= 0:
        return alpha
    transition = max(0, int(transition))
    for start, end in segments:
        start = max(0, int(start))
        end = min(int(T) - 1, int(end))
        if end < start:
            continue
        alpha[start:end + 1] = 1.0
        if transition > 0:
            lo = max(0, start - transition)
            for idx in range(lo, start):
                value = float(idx - lo + 1) / float(start - lo + 1)
                alpha[idx] = max(float(alpha[idx]), value)
            hi = min(int(T) - 1, end + transition)
            for idx in range(end + 1, hi + 1):
                value = float(hi - idx + 1) / float(hi - end + 1)
                alpha[idx] = max(float(alpha[idx]), value)
    return np.clip(alpha, 0.0, 1.0)


def _build_contact_mode_track(
    near_mask: np.ndarray,
    *,
    window: int,
    transition: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    near_mask = np.asarray(near_mask, dtype=bool).reshape(-1)
    window = max(1, int(window))
    transition = max(0, int(transition))
    raw_segments = [
        (start, end)
        for start, end in _true_segments(near_mask)
        if int(end - start + 1) >= window
    ]

    # A local-shape interval is meaningful only when it has room for both
    # blend transitions and the stable evidence window required for contact.
    max_merged_gap = 2 * transition + window - 1
    episodes = _merge_close_segments(raw_segments, max_gap=max_merged_gap)
    alpha = _alpha_from_segments(near_mask.shape[0], episodes, transition)
    mode = np.full((near_mask.shape[0],), "local_shape", dtype=object)
    for start, end in episodes:
        mode[int(start):int(end) + 1] = "world_contact"
    return mode, alpha, episodes


def _load_sequence_contact_geometry(seq_name: str, root: str, sequence_data: Dict, *, strict: bool) -> Tuple[List[Dict], int, List[Dict[str, object]], int]:
    raw_targets_seq = _build_raw_sequence_contact_targets(sequence_data)
    T = len(raw_targets_seq)
    object_sequences: List[Dict[str, object]] = []
    scene_T = sequence_data.get("scene_object_T", None)
    scene_names = [str(x) for x in sequence_data.get("scene_object_names", [])]
    scene_mesh_paths = [str(x) for x in np.asarray(sequence_data.get("scene_object_mesh_paths", ()), dtype=object).reshape(-1)]
    if scene_T is not None:
        scene_arr = np.asarray(scene_T, dtype=float)
        if scene_arr.ndim == 4 and scene_arr.shape[-2:] == (4, 4):
            if scene_arr.shape[0] == T:
                scene_arr = np.swapaxes(scene_arr, 0, 1)
            if scene_arr.shape[1] == T:
                object_count = int(scene_arr.shape[0])
                scene_scale = np.asarray(sequence_data.get("scene_object_demo_scale", sequence_data.get("scene_object_scale", np.ones((object_count, T), dtype=float))), dtype=float)
                scene_active = np.asarray(sequence_data.get("scene_object_active", np.ones((object_count, T), dtype=bool)), dtype=bool)
                scene_auto = np.asarray(sequence_data.get("scene_object_auto_unit_scale", np.ones((object_count,), dtype=bool)), dtype=bool).reshape(-1)
                if scene_scale.shape != (object_count, T) or scene_active.shape != (object_count, T) or scene_auto.shape != (object_count,):
                    raise ValueError("scene object pose/scale/activity metadata is inconsistent")
                for obj_idx in range(object_count):
                    object_sequences.append({"poses": scene_arr[obj_idx], "name": scene_names[obj_idx] if obj_idx < len(scene_names) else f"scene_object_{obj_idx}", "mesh_path": scene_mesh_paths[obj_idx] if obj_idx < len(scene_mesh_paths) else "", "scales": scene_scale[obj_idx], "active": scene_active[obj_idx], "auto_unit_scale": bool(scene_auto[obj_idx])})
    if not object_sequences and sequence_data.get("obj_T", None) is not None:
        object_sequences.append({"poses": np.asarray(sequence_data["obj_T"], dtype=float), "name": sequence_data.get("obj_name", None), "mesh_path": sequence_data.get("object_mesh_path", ""), "scales": np.asarray(sequence_data.get("obj_demo_scale", sequence_data.get("obj_scale", np.ones((T,), dtype=float))), dtype=float), "active": np.ones((T,), dtype=bool), "auto_unit_scale": bool(sequence_data.get("object_mesh_auto_unit_scale", True))})
    try:
        from geometry.humoto_object_sdf import ApproxMeshSDF, HumotoMeshSDF, resolve_object_mesh_path
    except Exception as exc:
        if strict:
            raise RuntimeError("Object surface distances require humoto_object_sdf") from exc
        return raw_targets_seq, T, [], len(object_sequences)
    source_dataset_values = np.asarray(sequence_data.get("source_dataset", ""), dtype=object).reshape(-1)
    source_dataset = str(source_dataset_values[0]).strip().upper() if source_dataset_values.size else ""
    object_sdf_type = HumotoMeshSDF if source_dataset == "HUMOTO" else ApproxMeshSDF
    loaded = []
    for object_spec in object_sequences:
        object_poses = np.asarray(object_spec["poses"], dtype=float)
        object_scales = np.asarray(object_spec["scales"], dtype=float).reshape(-1)
        object_active = np.asarray(object_spec["active"], dtype=bool).reshape(-1)
        if object_poses.shape != (T, 4, 4) or object_scales.shape != (T,) or object_active.shape != (T,) or not np.all(np.isfinite(object_scales)) or np.any(object_scales <= 0.0):
            raise ValueError("object contact sequence has invalid pose/scale metadata")
        obj_name = object_spec.get("name", None)
        obj_name_str = None if obj_name is None else str(obj_name).strip()
        if not obj_name_str:
            if strict:
                raise ValueError("Scene object is missing a stable name")
            continue
        try:
            mesh_path = str(object_spec.get("mesh_path", "")).strip()
            if not mesh_path:
                mesh_path = resolve_object_mesh_path(root, obj_name_str, seq_name=seq_name)
            if mesh_path is None or not str(mesh_path).strip():
                raise FileNotFoundError(f"No mesh found for scene object {obj_name_str!r}")
            sdf = object_sdf_type(mesh_path, auto_unit_scale=bool(object_spec.get("auto_unit_scale", True)))
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Failed to load scene object {obj_name_str!r}") from exc
            continue
        loaded.append({"name": obj_name_str, "poses": object_poses, "scales": object_scales, "active": object_active, "sdf": sdf})
    if strict and len(loaded) != len(object_sequences):
        raise RuntimeError(f"Not every scene object produced a surface-distance track: expected={len(object_sequences)}, got={len(loaded)}")
    return raw_targets_seq, T, loaded, len(object_sequences)


def sequence_side_object_surface_distances(
    seq_name: str,
    root: str,
    sequence_data: Dict,
    *,
    strict: bool = False,
) -> Tuple[List[str], Dict[str, np.ndarray], int]:
    """Measure source hand targets against each demo-side scene geometry."""
    raw_targets_seq, T, loaded_objects, expected_object_count = _load_sequence_contact_geometry(seq_name, root, sequence_data, strict=strict)
    object_names: List[str] = []
    per_object_distances = {side: [] for side in ("L", "R")}
    for object_spec in loaded_objects:
        obj_name_str = str(object_spec["name"])
        object_poses = np.asarray(object_spec["poses"], dtype=float)
        object_scales = np.asarray(object_spec["scales"], dtype=float)
        object_active = np.asarray(object_spec["active"], dtype=bool)
        sdf = object_spec["sdf"]
        query_points_obj = []
        query_frames = []
        query_sides = []
        query_scales = []
        for t in range(T):
            if not bool(object_active[t]):
                continue
            for side in ("L", "R"):
                for _, p_world in _iter_side_target_points(raw_targets_seq[t], side).items():
                    try:
                        p_obj = _world_to_obj_point(
                            object_poses[t],
                            np.asarray(p_world, dtype=float),
                        ) / float(object_scales[t])
                    except Exception:
                        continue
                    query_points_obj.append(np.asarray(p_obj, dtype=float))
                    query_frames.append(int(t))
                    query_sides.append(str(side))
                    query_scales.append(float(object_scales[t]))
        object_distance = {
            side: np.full((T,), np.inf, dtype=float)
            for side in ("L", "R")
        }
        if not query_points_obj:
            if strict:
                raise ValueError(
                    f"No finite hand target points for scene object {obj_name_str!r}"
                )
            continue
        try:
            sdf.update_pose(np.eye(4, dtype=float))
            surface_d, _, _ = sdf.unsigned_surface_query_world(
                np.asarray(query_points_obj, dtype=float),
                need_nearest=False,
            )
            distances = np.asarray(
                surface_d,
                dtype=float,
            ).reshape(-1) * np.asarray(query_scales, dtype=float)
        except Exception as exc:
            if strict:
                raise RuntimeError(
                    f"Surface query failed for scene object {obj_name_str!r}"
                ) from exc
            continue
        for side, t, dist in zip(query_sides, query_frames, distances):
            if np.isfinite(dist) and dist < float(object_distance[side][t]):
                object_distance[side][t] = float(dist)
        object_names.append(obj_name_str)
        for side in ("L", "R"):
            per_object_distances[side].append(object_distance[side])

    if strict and len(object_names) != expected_object_count:
        raise RuntimeError(
            "Not every scene object produced a surface-distance track: "
            f"expected={expected_object_count}, got={len(object_names)}"
        )
    stacked = {
        side: (
            np.stack(per_object_distances[side], axis=0)
            if per_object_distances[side]
            else np.full((0, T), np.inf, dtype=float)
        )
        for side in ("L", "R")
    }
    return object_names, stacked, T


def _sequence_side_surface_distances(
    seq_name: str,
    root: str,
    sequence_data: Dict,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str], int]:
    """Return exact nearest-surface tracks, pruning only objects whose AABB lower bound cannot win."""
    raw_targets_seq, T, loaded_objects, _ = _load_sequence_contact_geometry(seq_name, root, sequence_data, strict=False)
    object_names = [str(spec["name"]) for spec in loaded_objects]
    point_tracks = {}
    for side in ("L", "R"):
        frame_points = [_iter_side_target_points(targets, side) for targets in raw_targets_seq]
        labels = tuple(frame_points[0]) if frame_points else ()
        if any(tuple(points) != labels for points in frame_points):
            raise ValueError(f"{side} contact target topology must remain constant across the sequence")
        point_tracks[side] = np.asarray([[np.asarray(points[label], dtype=float) for label in labels] for points in frame_points], dtype=float)
        if point_tracks[side].shape != (T, len(labels), 3) or not np.all(np.isfinite(point_tracks[side])):
            raise ValueError(f"{side} contact target points must be finite and align with the sequence")
    object_count = len(loaded_objects)
    lower_bounds = {side: np.full((object_count, T), np.inf, dtype=float) for side in ("L", "R")}
    object_points = []
    for object_index, object_spec in enumerate(loaded_objects):
        poses = np.asarray(object_spec["poses"], dtype=float)
        scales = np.asarray(object_spec["scales"], dtype=float)
        active = np.asarray(object_spec["active"], dtype=bool)
        bounds = np.asarray(object_spec["sdf"].mesh.bounds, dtype=float).reshape(2, 3)
        side_points = {}
        for side in ("L", "R"):
            points_obj = np.asarray([[(_world_to_obj_point(poses[frame_index], point) / float(scales[frame_index])) for point in point_tracks[side][frame_index]] for frame_index in range(T)], dtype=float)
            separation = np.maximum(np.maximum(bounds[0] - points_obj, points_obj - bounds[1]), 0.0)
            lower_bounds[side][object_index] = np.min(np.linalg.norm(separation, axis=2) * scales[:, None], axis=1)
            lower_bounds[side][object_index, ~active] = np.inf
            side_points[side] = points_obj
        object_points.append(side_points)
    min_dist = {side: np.full((T,), np.inf, dtype=float) for side in ("L", "R")}
    winning_object = {side: np.full((T,), -1, dtype=int) for side in ("L", "R")}
    for side in ("L", "R"):
        order = np.argsort(lower_bounds[side], axis=0, kind="stable")
        for rank in range(object_count):
            ranked_objects = order[rank]
            for object_index, object_spec in enumerate(loaded_objects):
                active = np.asarray(object_spec["active"], dtype=bool)
                frame_indices = np.flatnonzero((ranked_objects == object_index) & active & (lower_bounds[side][object_index] <= min_dist[side]))
                if frame_indices.size == 0:
                    continue
                points_obj = object_points[object_index][side][frame_indices]
                surface_distance = object_spec["sdf"]._unsigned_surface_query_obj(points_obj.reshape(-1, 3), need_nearest=False)[0]
                frame_distance = np.min(np.asarray(surface_distance, dtype=float).reshape(frame_indices.size, points_obj.shape[1]) * np.asarray(object_spec["scales"], dtype=float)[frame_indices, None], axis=1)
                previous_distance = min_dist[side][frame_indices]
                previous_object = winning_object[side][frame_indices]
                replace = (frame_distance < previous_distance) | ((frame_distance == previous_distance) & ((previous_object < 0) | (object_index < previous_object)))
                min_dist[side][frame_indices[replace]] = frame_distance[replace]
                winning_object[side][frame_indices[replace]] = object_index
    closest_object = {}
    for side in ("L", "R"):
        if object_count == 0:
            closest_object[side] = ""
            continue
        closest_frame = int(np.argmin(min_dist[side]))
        closest_index = int(winning_object[side][closest_frame])
        closest_object[side] = object_names[0 if closest_index < 0 else closest_index]
    return min_dist, closest_object, T


def infer_sequence_contact_side_mode_tracks(
    seq_name: str,
    root: str,
    sequence_data: Dict,
    *,
    window: int = 4,
    near_distance_m: float = 0.05,
    transition_frames: Optional[int] = None,
) -> Tuple[Dict[str, Dict[str, object]], Dict[str, Dict[str, float]]]:
    min_dist, closest_object, T = _sequence_side_surface_distances(
        seq_name,
        root,
        sequence_data,
    )
    window = max(1, int(window))
    transition = window if transition_frames is None else max(0, int(transition_frames))

    tracks: Dict[str, Dict[str, object]] = {}
    report: Dict[str, Dict[str, float]] = {}
    for side in ("L", "R"):
        dist_arr = np.asarray(min_dist[side], dtype=float)
        finite = np.isfinite(dist_arr)
        near_mask = finite & (dist_arr <= float(near_distance_m))
        mode, alpha, episodes = _build_contact_mode_track(
            near_mask,
            window=window,
            transition=transition,
        )
        mode_switch_count = int(np.count_nonzero(mode[1:] != mode[:-1])) if mode.size > 1 else 0
        near_frames = int(np.count_nonzero(near_mask))
        longest_run = _longest_true_run(near_mask)
        min_distance = float(np.min(dist_arr[finite])) if np.any(finite) else float("inf")
        tracks[side] = {
            "mode": mode,
            "alpha": alpha.astype(float),
            "min_distance": dist_arr,
            "near_mask": near_mask,
            "episodes": [(int(start), int(end)) for start, end in episodes],
        }
        report[side] = {
            "near_distance_threshold_m": float(near_distance_m),
            "min_distance_mm": 1000.0 * min_distance if np.isfinite(min_distance) else float("inf"),
            "near_frames": float(near_frames),
            "longest_near_run": float(longest_run),
            "num_world_contact_episodes": float(len(episodes)),
            "mode_switch_count": float(mode_switch_count),
            "transition_frames": float(transition),
            "min_local_shape_dwell_frames": float(window),
            "total_frames": float(T),
            "closest_object": closest_object[side],
            "source": "stable_dwell_hand_points_to_object_surface_distance",
        }

    return tracks, report
