import os
import numpy as np
from scipy.optimize import brentq
import pinocchio as pin
import xml.etree.ElementTree as ET

from geometry.foot_geometry import G1_OFFICIAL_TOE_POINT_LOCAL_M, infer_robot_foot_geometries
from motion.foot_state_utils import (
    _foot_sequence_state,
    _infer_floor_z_from_contact_tracks,
    _infer_support_floor_z_sequence,
    build_source_foot_state_targets,
    map_source_support_floors_to_target,
)
from geometry.humoto_object_sdf import ApproxMeshSDF, HumotoMeshSDF
from robot.robot_semantics import load_robot_semantics


_GROUND_GEOMETRY_GAP_MAX_S = 0.12
_WORLD_TRANSLATION_SCALE_CONTRACTS = {"world_anchored", "robot_only_global_anatomical"}


def _project_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=float))
    Rout = U @ Vt
    if np.linalg.det(Rout) < 0:
        U[:, -1] *= -1.0
        Rout = U @ Vt
    return Rout


def _interpolate_rotation(R_from: np.ndarray, R_to: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate two rotations without changing either endpoint."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    R_from = _project_so3(np.asarray(R_from, dtype=float))
    R_to = _project_so3(np.asarray(R_to, dtype=float))
    if alpha <= 1e-12:
        return R_from
    if alpha >= 1.0 - 1e-12:
        return R_to
    relative = _project_so3(R_from.T @ R_to)
    return _project_so3(R_from @ pin.exp3(alpha * pin.log3(relative)))


def _rotation_zxy(yaw: float, roll: float, pitch: float) -> np.ndarray:
    cy, sy, cr, sr, cp, sp = float(np.cos(yaw)), float(np.sin(yaw)), float(np.cos(roll)), float(np.sin(roll)), float(np.cos(pitch)), float(np.sin(pitch))
    return _project_so3(np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float) @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float) @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float))


def _rotation_zxy_angles(relative_R: np.ndarray) -> tuple[float, float, float]:
    relative_R = _project_so3(relative_R)
    return float(np.arctan2(-relative_R[0, 1], relative_R[1, 1])), float(np.arcsin(np.clip(relative_R[2, 1], -1.0, 1.0))), float(np.arctan2(-relative_R[2, 0], relative_R[2, 2]))


def _supported_noninverted_pelvis_rotation(pelvis_heading_R: np.ndarray, source_pelvis_R: np.ndarray, ground_support_weight: float) -> np.ndarray:
    """Preserve the source branch while ground support prevents backward sagittal inversion."""
    pelvis_yaw, pelvis_roll, pelvis_pitch = _rotation_zxy_angles(np.asarray(pelvis_heading_R, dtype=float).T @ np.asarray(source_pelvis_R, dtype=float))
    supported_pelvis_R = _project_so3(np.asarray(pelvis_heading_R, dtype=float) @ _rotation_zxy(pelvis_yaw, pelvis_roll, max(pelvis_pitch, 0.0)))
    return _interpolate_rotation(source_pelvis_R, supported_pelvis_R, ground_support_weight)


def _flat_heading_rotation(R: np.ndarray) -> np.ndarray:
    R_in = np.asarray(R, dtype=float)
    fwd = np.asarray(R_in[:, 0], dtype=float).copy()
    fwd[2] = 0.0
    nf = float(np.linalg.norm(fwd))
    if nf < 1e-9:
        lat = np.asarray(R_in[:, 1], dtype=float).copy()
        lat[2] = 0.0
        nl = float(np.linalg.norm(lat))
        if nl < 1e-9:
            fwd = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            lat /= nl
            fwd = np.array([lat[1], -lat[0], 0.0], dtype=float)
    else:
        fwd /= nf
    lat = np.array([-fwd[1], fwd[0], 0.0], dtype=float)
    out = np.eye(3, dtype=float)
    out[:, 0] = fwd
    out[:, 1] = lat
    out[:, 2] = np.array([0.0, 0.0, 1.0], dtype=float)
    return out


def _flat_heading_rotation_from_forward(fwd: np.ndarray) -> np.ndarray | None:
    fwd_xy = np.asarray(fwd, dtype=float).reshape(3).copy()
    fwd_xy[2] = 0.0
    nf = float(np.linalg.norm(fwd_xy))
    if nf < 1e-9:
        return None
    fwd_xy /= nf
    lat = np.array([-fwd_xy[1], fwd_xy[0], 0.0], dtype=float)
    out = np.eye(3, dtype=float)
    out[:, 0] = fwd_xy
    out[:, 1] = lat
    out[:, 2] = np.array([0.0, 0.0, 1.0], dtype=float)
    return out


def _body_heading_rotation_from_side_points(l_point, r_point) -> np.ndarray | None:
    if l_point is None or r_point is None:
        return None
    side_vec = np.asarray(l_point, dtype=float).reshape(3) - np.asarray(r_point, dtype=float).reshape(3)
    side_vec[2] = 0.0
    ns = float(np.linalg.norm(side_vec))
    if ns < 1e-9:
        return None
    side_vec /= ns
    return _flat_heading_rotation_from_forward(np.array([side_vec[1], -side_vec[0], 0.0], dtype=float))


def _pelvis_heading_rotation_from_body_points(frame_data: dict, fallback_R: np.ndarray) -> np.ndarray:
    hip_R = _body_heading_rotation_from_side_points(
        frame_data.get('L_Hip_p', None),
        frame_data.get('R_Hip_p', None),
    )
    if hip_R is not None:
        return hip_R
    shoulder_R = _body_heading_rotation_from_side_points(
        frame_data.get('L_Shoulder_p', None),
        frame_data.get('R_Shoulder_p', None),
    )
    if shoulder_R is not None:
        return shoulder_R
    return _flat_heading_rotation(fallback_R)


def _robust_translation_consensus(samples: np.ndarray, base_weights: np.ndarray | None = None):
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("samples must have shape (N, 3)")
    if samples.shape[0] == 1:
        one = np.ones(1, dtype=float)
        if base_weights is not None:
            one *= float(np.asarray(base_weights, dtype=float).reshape(-1)[0])
        return samples[0].copy(), one, 0.0

    if base_weights is None:
        base_weights = np.ones(samples.shape[0], dtype=float)
    else:
        base_weights = np.asarray(base_weights, dtype=float).reshape(-1)
        if base_weights.shape[0] != samples.shape[0]:
            raise ValueError("base_weights must match number of samples")
        base_weights = np.maximum(base_weights, 1e-8)

    center = np.sum(base_weights[:, None] * samples, axis=0) / max(float(np.sum(base_weights)), 1e-9)
    weights = base_weights.copy()
    for _ in range(8):
        residuals = np.linalg.norm(samples - center[None, :], axis=1)
        med = float(np.median(residuals))
        scale = max(1.4826 * med, 1e-4)
        c = 2.5 * scale + 1e-8
        robust = np.where(residuals <= c, 1.0, c / np.maximum(residuals, 1e-8))
        weights = base_weights * robust
        wsum = float(np.sum(weights))
        if wsum <= 1e-9:
            weights = base_weights.copy()
            wsum = float(np.sum(weights))
        new_center = np.sum(weights[:, None] * samples, axis=0) / wsum
        if float(np.linalg.norm(new_center - center)) < 1e-6:
            center = new_center
            break
        center = new_center
    spread = float(np.sqrt(np.mean(np.sum((samples - center[None, :]) ** 2, axis=1))))
    return center, weights, spread


def _capsule_centerline_track(start: np.ndarray, end: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample a world-space anatomical capsule by its rotation-free endpoints."""
    start_arr, end_arr = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    if start_arr.ndim != 2 or start_arr.shape[1] != 3 or end_arr.shape != start_arr.shape or not np.all(np.isfinite(start_arr)) or not np.all(np.isfinite(end_arr)):
        raise ValueError("anatomical capsule endpoints must be matching finite (T, 3) tracks")
    radius_value = float(radius)
    if not np.isfinite(radius_value) or radius_value <= 0.0:
        raise ValueError("anatomical capsule radius must be finite and positive")
    max_length = float(np.max(np.linalg.norm(end_arr - start_arr, axis=1)))
    sample_count = 1 if max_length <= 1e-10 else max(2, int(np.ceil(max_length / max(0.5 * radius_value, 0.005))) + 1)
    fractions = np.linspace(0.0, 1.0, sample_count, dtype=float)
    points = start_arr[:, None, :] + fractions[None, :, None] * (end_arr - start_arr)[:, None, :]
    return points, np.full((start_arr.shape[0], sample_count), radius_value, dtype=float)


def _infer_body_object_contacts(sequence_data: dict | None, robot_body_contact_geometry: tuple[dict, ...]) -> dict[str, object] | None:
    """Infer full-body group-object contact truth without classifying support."""
    if sequence_data is None or not robot_body_contact_geometry:
        return None
    source_dataset_values = np.asarray(sequence_data.get("source_dataset", ""), dtype=object).reshape(-1)
    source_dataset = str(source_dataset_values[0]).strip().upper() if source_dataset_values.size else ""
    object_sdf_type = HumotoMeshSDF if source_dataset == "HUMOTO" else ApproxMeshSDF
    mesh_paths = np.asarray(sequence_data.get("scene_object_mesh_paths", ()), dtype=object).reshape(-1)
    object_names = np.asarray(sequence_data.get("scene_object_names", ()), dtype=object).reshape(-1)
    scene_raw = sequence_data.get("scene_object_T", None)
    if mesh_paths.size == 0 or scene_raw is None:
        return None
    if object_names.shape != mesh_paths.shape or any(not str(name).strip() for name in object_names.tolist()):
        raise ValueError("scene object names and mesh paths must be aligned and non-empty")
    object_count = int(mesh_paths.size)
    scene_arr = np.asarray(scene_raw, dtype=float)
    if scene_arr.ndim != 4 or scene_arr.shape[-2:] != (4, 4):
        raise ValueError("scene_object_T must have shape (N, T, 4, 4) or (T, N, 4, 4)")
    if scene_arr.shape[0] == object_count:
        object_poses = scene_arr
    elif scene_arr.shape[1] == object_count:
        object_poses = np.swapaxes(scene_arr, 0, 1)
    else:
        raise ValueError("scene_object_T does not align with scene objects")
    pelvis_track = np.asarray(sequence_data.get("pelvis_T", None), dtype=float)
    if pelvis_track.ndim != 3 or pelvis_track.shape[1:] != (4, 4) or pelvis_track.shape[0] <= 0:
        raise ValueError("full-body contact inference requires a non-empty pelvis_T track")
    frame_count = int(pelvis_track.shape[0])
    if object_poses.shape[1] != frame_count or not np.all(np.isfinite(object_poses)):
        raise ValueError("scene object poses must be finite and align with the body sequence")
    dt = float(sequence_data.get("dt", 0.02))
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("body-object contact inference requires a finite positive dt")

    position_cache: dict[str, np.ndarray] = {}

    def _positions(key: str, *, required: bool = False) -> np.ndarray | None:
        if key in position_cache:
            return position_cache[key]
        value = sequence_data.get(key, None)
        if value is None:
            if required:
                raise ValueError(f"body-object contact inference requires {key}")
            return None
        arr = np.asarray(value, dtype=float)
        if arr.shape != (frame_count, 4, 4) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{key} must be a finite ({frame_count}, 4, 4) track")
        position_cache[key] = np.asarray(arr[:, :3, 3], dtype=float)
        return position_cache[key]

    geometry_by_group = {}
    for spec in robot_body_contact_geometry:
        group = str(spec.get("group", "")).strip()
        radius = float(spec.get("radius", np.nan))
        detail_radius = float(spec.get("detail_radius", radius))
        if not group or not np.isfinite(radius) or radius <= 0.0 or not np.isfinite(detail_radius) or detail_radius <= 0.0 or group in geometry_by_group:
            raise ValueError(f"invalid or duplicate robot body contact geometry for group {group!r}")
        geometry_by_group[group] = {"radius": radius, "detail_radius": detail_radius}

    pelvis = _positions("pelvis_T", required=True)
    l_hip, l_knee, l_foot = _positions("l_hip_T", required=True), _positions("l_knee_T", required=True), _positions("l_foot_T", required=True)
    r_hip, r_knee, r_foot = _positions("r_hip_T", required=True), _positions("r_knee_T", required=True), _positions("r_foot_T", required=True)
    leg_lengths = np.concatenate((np.linalg.norm(l_hip - l_knee, axis=1) + np.linalg.norm(l_knee - l_foot, axis=1), np.linalg.norm(r_hip - r_knee, axis=1) + np.linalg.norm(r_knee - r_foot, axis=1)))
    valid_leg_lengths = leg_lengths[np.isfinite(leg_lengths) & (leg_lengths > 1e-6)]
    if valid_leg_lengths.size == 0:
        raise ValueError("body-object contact inference received degenerate leg tracks")
    contact_tolerance = 0.012 * float(np.median(valid_leg_lengths))
    centerline_parts: dict[str, list[np.ndarray]] = {}
    radius_parts: dict[str, list[np.ndarray]] = {}

    def _append(group: str, start: np.ndarray | None, end: np.ndarray | None, *, detail: bool = False) -> None:
        if group not in geometry_by_group or start is None or end is None:
            return
        radius = geometry_by_group[group]["detail_radius" if detail else "radius"]
        centerline, radii = _capsule_centerline_track(start, end, radius)
        centerline_parts.setdefault(group, []).append(centerline)
        radius_parts.setdefault(group, []).append(radii)

    l_shoulder, r_shoulder = _positions("l_shoulder_T"), _positions("r_shoulder_T")
    shoulder_center = None if l_shoulder is None or r_shoulder is None else 0.5 * (l_shoulder + r_shoulder)
    torso = _positions("torso_T")
    _append("pelvis", l_hip, r_hip)
    _append("torso", pelvis, shoulder_center if shoulder_center is not None else torso)
    head = _positions("head_T")
    _append("head", head, head)
    for side, hip, knee, foot, shoulder in (("l", l_hip, l_knee, l_foot, l_shoulder), ("r", r_hip, r_knee, r_foot, r_shoulder)):
        elbow, wrist = _positions(f"{side}_elbow_T"), _positions(f"{side}_wrist_T")
        toe = _positions(f"{side}_toe_tip_T")
        if toe is None:
            toe = _positions(f"{side}_toe_base_T")
        _append(f"{side}_thigh", hip, knee)
        _append(f"{side}_shank", knee, foot)
        _append(f"{side}_foot", foot, toe)
        _append(f"{side}_upper_arm", shoulder, elbow)
        _append(f"{side}_forearm", elbow, wrist)
        _append(f"{side}_wrist", wrist, wrist)
        chain_all, tips_all = sequence_data.get(f"{side}_chain", {}) or {}, sequence_data.get(f"{side}_tips", {}) or {}
        hand_segment_count = 0
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            nodes = [wrist] if wrist is not None else []
            chain = chain_all.get(finger, {}) or {}
            for label in ("j1", "j2", "j3"):
                value = chain.get(label, None)
                if value is not None:
                    arr = np.asarray(value, dtype=float)
                    if arr.shape != (frame_count, 4, 4) or not np.all(np.isfinite(arr)):
                        raise ValueError(f"{side}_{finger}_{label} must align with the body sequence")
                    nodes.append(np.asarray(arr[:, :3, 3], dtype=float))
            tip_value = tips_all.get(finger, None)
            if tip_value is not None:
                tip_arr = np.asarray(tip_value, dtype=float)
                if tip_arr.shape != (frame_count, 4, 4) or not np.all(np.isfinite(tip_arr)):
                    raise ValueError(f"{side}_{finger}_tip must align with the body sequence")
                nodes.append(np.asarray(tip_arr[:, :3, 3], dtype=float))
            for node_index in range(len(nodes) - 1):
                _append(f"{side}_hand", nodes[node_index], nodes[node_index + 1], detail=node_index > 0)
                hand_segment_count += 1
        if hand_segment_count == 0:
            _append(f"{side}_hand", wrist, wrist)

    groups = tuple(sorted(centerline_parts))
    if not groups:
        return None
    body_centerlines = {group: np.concatenate(centerline_parts[group], axis=1) for group in groups}
    body_radii = {group: np.concatenate(radius_parts[group], axis=1) for group in groups}
    active = np.asarray(sequence_data.get("scene_object_active", np.ones((object_count, frame_count), dtype=bool)), dtype=bool)
    if active.shape != (object_count, frame_count):
        raise ValueError("scene_object_active must align with scene objects and frames")
    scales = np.asarray(sequence_data.get("scene_object_demo_scale", sequence_data.get("scene_object_scale", np.ones((object_count, frame_count), dtype=float))), dtype=float)
    if scales.shape != (object_count, frame_count) or not np.all(np.isfinite(scales)) or np.any(active & (scales <= 0.0)):
        raise ValueError("scene object demo scales must be positive while active and align with the sequence")
    auto_unit_scale = np.asarray(sequence_data.get("scene_object_auto_unit_scale", np.ones((object_count,), dtype=bool)), dtype=bool).reshape(-1)
    if auto_unit_scale.shape != (object_count,):
        raise ValueError("scene_object_auto_unit_scale must align with scene objects")

    clearances = np.full((len(groups), object_count, frame_count), np.inf, dtype=float)
    side_reference_points = np.full((len(groups), object_count, frame_count, 3), np.nan, dtype=float)
    side_reference_normals = np.full((len(groups), object_count, frame_count, 3), np.nan, dtype=float)
    authoritative_query_tracks = dict(sequence_data.get("intermimic_body_contact_group_weights", {}) or {})
    max_internal_gap_for_query = max(1, int(round(0.04 / dt)))
    raw_contact = np.zeros((len(groups), object_count, frame_count), dtype=bool)
    for object_index, mesh_path_raw in enumerate(mesh_paths.tolist()):
        if not np.any(active[object_index]):
            continue
        mesh_path = os.path.abspath(str(mesh_path_raw).strip())
        if not os.path.isfile(mesh_path):
            raise FileNotFoundError(f"body-object contact mesh does not exist: {mesh_path}")
        object_sdf = object_sdf_type(mesh_path, auto_unit_scale=bool(auto_unit_scale[object_index]), n_samples=60000)
        poses = np.asarray(object_poses[object_index], dtype=float)
        rotations, translations = poses[:, :3, :3], poses[:, :3, 3]
        if not np.allclose(np.einsum("tji,tjk->tik", rotations, rotations), np.eye(3), atol=1e-6, rtol=0.0):
            raise ValueError(f"scene object {object_index} poses must contain rigid rotations")
        mesh_bounds = np.asarray(object_sdf.mesh.bounds, dtype=float).reshape(2, 3)
        screening_specs = []
        exact_query_specs = []
        if object_sdf._feature_samples.shape[0] != 0:
            raise ValueError("body contact screening requires the configured face-sample surface")

        def _store(group_index, group, world_points, frame_indices, per_sample_clearance, nearest_object, surface_normals_object):
            frame_clearance = np.min(per_sample_clearance, axis=1)
            clearances[group_index, object_index, frame_indices] = frame_clearance
            raw_contact[group_index, object_index, frame_indices] = frame_clearance <= contact_tolerance
            closest_sample = np.argmin(per_sample_clearance, axis=1)
            local_frame_indices = np.arange(frame_indices.size, dtype=int)
            nearest_world = np.einsum("tsj,tkj->tsk", nearest_object * scales[object_index, frame_indices, None, None], rotations[frame_indices]) + translations[frame_indices, None, :]
            reference_points = world_points[frame_indices, closest_sample]
            side_vectors = reference_points - nearest_world[local_frame_indices, closest_sample]
            side_norms = np.linalg.norm(side_vectors, axis=1)
            surface_normals_world = np.einsum("tsj,tkj->tsk", surface_normals_object, rotations[frame_indices])[local_frame_indices, closest_sample]
            reference_normals = np.zeros((frame_indices.size, 3), dtype=float)
            separated = side_norms > 1e-10
            reference_normals[separated] = side_vectors[separated] / side_norms[separated, None]
            reference_normals[~separated] = surface_normals_world[~separated] / np.linalg.norm(surface_normals_world[~separated], axis=1)[:, None]
            if not np.all(np.isfinite(reference_points)) or not np.all(np.isfinite(reference_normals)):
                raise FloatingPointError(f"body-object contact side reference is undefined for group={group!r}, object={object_names[object_index]!r}")
            side_reference_points[group_index, object_index, frame_indices] = reference_points
            side_reference_normals[group_index, object_index, frame_indices] = reference_normals

        for group_index, group in enumerate(groups):
            world_points = body_centerlines[group]
            object_points = np.einsum("tsj,tjk->tsk", world_points - translations[:, None, :], rotations) / scales[object_index, :, None, None]
            # Distance to the mesh AABB is a strict lower bound on distance to every sampled surface point.
            bound_separation = np.maximum(np.maximum(mesh_bounds[0] - object_points, object_points - mesh_bounds[1]), 0.0)
            bound_clearance = np.linalg.norm(bound_separation, axis=2) * scales[object_index, :, None] - body_radii[group]
            frame_bound_clearance = np.min(bound_clearance, axis=1)
            clearances[group_index, object_index, active[object_index]] = frame_bound_clearance[active[object_index]]
            broadphase_frames = (frame_bound_clearance <= contact_tolerance) & active[object_index]
            authoritative_track = authoritative_query_tracks.get(group, None)
            if authoritative_track is not None:
                exact_frames = broadphase_frames | (np.asarray(authoritative_track, dtype=float).reshape(frame_count) > 0.0)
                frame_indices = np.flatnonzero(exact_frames & active[object_index])
                if frame_indices.size:
                    exact_query_specs.append((group_index, group, world_points, object_points, frame_indices))
            else:
                broadphase_indices = np.flatnonzero(broadphase_frames)
                if broadphase_indices.size:
                    screening_limit = float(np.max((body_radii[group][broadphase_indices] + contact_tolerance) / scales[object_index, broadphase_indices, None]))
                    screening_specs.append((group_index, group, world_points, object_points, broadphase_indices, screening_limit))
        if screening_specs:
            screening_points = np.concatenate([spec[3][spec[4]].reshape(-1, 3) for spec in screening_specs], axis=0)
            if source_dataset == "HUMOTO":
                screening_distance, screening_nearest, screening_normals = object_sdf._unsigned_surface_query_obj(screening_points, need_nearest=True)
            else:
                screening_limit = max(spec[5] for spec in screening_specs)
                screening_workers = int(object_sdf.query_workers) if int(object_sdf.query_workers) > 0 else -1
                screening_distance, screening_sample = object_sdf._face_kdt.query(screening_points, k=1, distance_upper_bound=screening_limit, workers=screening_workers) if screening_points.shape[0] >= 2048 else object_sdf._face_kdt.query(screening_points, k=1, distance_upper_bound=screening_limit)
            screening_offset = 0
            for group_index, group, world_points, object_points, broadphase_indices, _ in screening_specs:
                sample_count = int(object_points.shape[1])
                screening_count = int(broadphase_indices.size * sample_count)
                sample_distance = np.asarray(screening_distance[screening_offset:screening_offset + screening_count], dtype=float).reshape(broadphase_indices.size, sample_count)
                if source_dataset != "HUMOTO":
                    sample_index = np.asarray(screening_sample[screening_offset:screening_offset + screening_count], dtype=int).reshape(broadphase_indices.size, sample_count)
                screening_clearance = sample_distance * scales[object_index, broadphase_indices, None] - body_radii[group][broadphase_indices]
                candidate_rows = np.flatnonzero(np.min(screening_clearance, axis=1) <= contact_tolerance)
                candidate_frames = np.zeros((frame_count,), dtype=bool)
                candidate_frames[broadphase_indices[candidate_rows]] = True
                if candidate_rows.size:
                    frame_indices = broadphase_indices[candidate_rows]
                    candidate_distance = sample_distance[candidate_rows]
                    candidate_clearance = candidate_distance * scales[object_index, frame_indices, None] - body_radii[group][frame_indices]
                    if np.any(~np.isfinite(np.min(candidate_clearance, axis=1))):
                        raise FloatingPointError(f"body-object contact screening returned an undefined candidate for object {object_index}")
                    if source_dataset == "HUMOTO":
                        sample_count = int(object_points.shape[1])
                        sample_nearest = np.asarray(screening_nearest[screening_offset:screening_offset + screening_count], dtype=float).reshape(broadphase_indices.size, sample_count, 3)
                        sample_normals = np.asarray(screening_normals[screening_offset:screening_offset + screening_count], dtype=float).reshape(broadphase_indices.size, sample_count, 3)
                        _store(group_index, group, world_points, frame_indices, candidate_clearance, sample_nearest[candidate_rows], sample_normals[candidate_rows])
                    else:
                        candidate_sample = sample_index[candidate_rows]
                        finite_sample = np.where(np.isfinite(candidate_distance), candidate_sample, 0)
                        _store(group_index, group, world_points, frame_indices, candidate_clearance, object_sdf._face_samples[finite_sample], object_sdf._face_normals[finite_sample])
                exact_frames = candidate_frames.copy()
                for shift in range(1, max_internal_gap_for_query + 1):
                    exact_frames[shift:] |= candidate_frames[:-shift]
                    exact_frames[:-shift] |= candidate_frames[shift:]
                gap_indices = np.flatnonzero(exact_frames & ~candidate_frames & active[object_index])
                if gap_indices.size:
                    exact_query_specs.append((group_index, group, world_points, object_points, gap_indices))
                screening_offset += screening_count
        if not exact_query_specs:
            continue
        query_points = np.concatenate([spec[3][spec[4]].reshape(-1, 3) for spec in exact_query_specs], axis=0)
        if source_dataset == "HUMOTO":
            unsigned_query, nearest_query, normal_query = object_sdf._unsigned_surface_query_obj(query_points, need_nearest=True)
        else:
            query_workers = int(object_sdf.query_workers) if int(object_sdf.query_workers) > 0 else -1
            unsigned_query, nearest_sample_query = object_sdf._face_kdt.query(query_points, k=1, workers=query_workers) if query_points.shape[0] >= 2048 else object_sdf._face_kdt.query(query_points, k=1)
        query_offset = 0
        for group_index, group, world_points, object_points, frame_indices in exact_query_specs:
            sample_count = int(object_points.shape[1])
            query_count = int(frame_indices.size * sample_count)
            unsigned = np.asarray(unsigned_query[query_offset:query_offset + query_count], dtype=float).reshape(frame_indices.size, sample_count) * scales[object_index, frame_indices, None]
            if not np.all(np.isfinite(unsigned)):
                raise FloatingPointError(f"body-object contact query returned non-finite distances for object {object_index}")
            per_sample_clearance = unsigned - body_radii[group][frame_indices]
            if source_dataset == "HUMOTO":
                nearest_object = np.asarray(nearest_query[query_offset:query_offset + query_count], dtype=float).reshape(frame_indices.size, sample_count, 3)
                surface_normals_object = np.asarray(normal_query[query_offset:query_offset + query_count], dtype=float).reshape(frame_indices.size, sample_count, 3)
                _store(group_index, group, world_points, frame_indices, per_sample_clearance, nearest_object, surface_normals_object)
            else:
                nearest_sample = np.asarray(nearest_sample_query[query_offset:query_offset + query_count], dtype=int).reshape(frame_indices.size, sample_count)
                _store(group_index, group, world_points, frame_indices, per_sample_clearance, object_sdf._face_samples[nearest_sample], object_sdf._face_normals[nearest_sample])
            query_offset += query_count

    max_internal_gap = max(1, int(round(0.04 / dt)))
    min_contact_frames = max(1, int(round(0.08 / dt)))

    def _segments(mask: np.ndarray) -> tuple[tuple[int, int], ...]:
        indices = np.flatnonzero(np.asarray(mask, dtype=bool))
        if indices.size == 0:
            return ()
        boundaries = np.flatnonzero(np.diff(indices) > 1)
        starts = np.concatenate((indices[:1], indices[boundaries + 1]))
        ends = np.concatenate((indices[boundaries], indices[-1:]))
        return tuple((int(start), int(end)) for start, end in zip(starts, ends))

    contact_alpha = np.zeros_like(clearances, dtype=float)
    authoritative_tracks = dict(sequence_data.get("intermimic_body_contact_group_weights", {}) or {})
    if authoritative_tracks:
        group_indices = {group: group_index for group_index, group in enumerate(groups)}
        for group, track_raw in authoritative_tracks.items():
            if str(group) not in group_indices:
                raise ValueError(f"authoritative body contact references unknown group {group!r}")
            track = np.asarray(track_raw, dtype=float).reshape(-1)
            if track.shape != (frame_count,) or not np.all(np.isfinite(track)):
                raise ValueError(f"authoritative body contact track {group!r} must be finite and align with the sequence")
            group_index = int(group_indices[str(group)])
            for frame_index in np.flatnonzero(track > 0.0):
                candidates = np.flatnonzero(active[:, int(frame_index)] & np.isfinite(clearances[group_index, :, int(frame_index)]))
                if candidates.size == 0:
                    raise ValueError(f"authoritative body contact {group!r} has no active scene object at frame {int(frame_index)}")
                object_index = int(candidates[np.argmin(clearances[group_index, candidates, int(frame_index)])])
                contact_alpha[group_index, object_index, int(frame_index)] = float(np.clip(track[int(frame_index)], 0.0, 1.0))
    else:
        for group_index in range(len(groups)):
            for object_index in range(object_count):
                mask = raw_contact[group_index, object_index].copy()
                for start, end in _segments(~mask):
                    if start > 0 and end + 1 < frame_count and end - start + 1 <= max_internal_gap:
                        mask[start:end + 1] = True
                for start, end in _segments(mask):
                    if end - start + 1 >= min_contact_frames:
                        contact_alpha[group_index, object_index, start:end + 1] = 1.0

    contact_pairs = []
    for frame_index in range(frame_count):
        frame_pairs = []
        for group_index, group in enumerate(groups):
            for object_index in np.flatnonzero(contact_alpha[group_index, :, frame_index] > 0.0):
                frame_pairs.append({"group": group, "object_name": str(object_names[int(object_index)]), "alpha": float(contact_alpha[group_index, int(object_index), frame_index]), "side_reference_point": side_reference_points[group_index, int(object_index), frame_index].copy(), "side_reference_normal": side_reference_normals[group_index, int(object_index), frame_index].copy()})
        contact_pairs.append(tuple(frame_pairs))
    return {"contact_pairs": tuple(contact_pairs), "groups": groups, "object_names": tuple(str(name) for name in object_names.tolist()), "clearance_m": clearances, "contact_tolerance_m": float(contact_tolerance)}


def _infer_pelvis_ground_support_mask(
    sequence_data: dict | None,
    foot_support: dict | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Identify sustained low-ground actions from source-body geometry.

    A sustained low pose enters through either bilateral knee flexion or
    prone-contact geometry.  Once entered, the mode follows the whole
    contiguous low-pelvis episode so moving a limb while already on the
    ground cannot switch the target model mid-action.
    """
    if sequence_data is None or foot_support is None:
        return None, None
    dt = float(sequence_data.get("dt", 1.0 / 50.0))
    required = (
        "pelvis_T",
        "l_hip_T",
        "l_knee_T",
        "l_foot_T",
        "r_hip_T",
        "r_knee_T",
        "r_foot_T",
    )
    if any(sequence_data.get(key, None) is None for key in required):
        return None, None
    try:
        tracks = {key: np.asarray(sequence_data[key], dtype=float) for key in required}
        wrist_values = {key: sequence_data.get(key, None) for key in ("l_wrist_T", "r_wrist_T")}
        if all(value is not None for value in wrist_values.values()):
            tracks.update({key: np.asarray(value, dtype=float) for key, value in wrist_values.items()})
        l_support = np.asarray(foot_support["l_support"], dtype=float).reshape(-1)
        r_support = np.asarray(foot_support["r_support"], dtype=float).reshape(-1)
    except (KeyError, TypeError, ValueError):
        return None, None
    if any(
        arr.ndim != 3 or arr.shape[1:] != (4, 4)
        for arr in tracks.values()
    ):
        return None, None
    T = min(
        *(len(arr) for arr in tracks.values()),
        int(l_support.shape[0]),
        int(r_support.shape[0]),
    )
    if T <= 0:
        return None, None

    points = {
        key: np.asarray(arr[:T, :3, 3], dtype=float)
        for key, arr in tracks.items()
    }
    floor_tracks = [points["l_foot_T"], points["r_foot_T"]]
    for key in (
        "l_toe_base_T",
        "r_toe_base_T",
        "l_toe_tip_T",
        "r_toe_tip_T",
    ):
        value = sequence_data.get(key, None)
        if value is None:
            continue
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 3 and arr.shape[1:] == (4, 4):
            floor_tracks.append(np.asarray(arr[:T, :3, 3], dtype=float))
    floor_z = _infer_floor_z_from_contact_tracks(*floor_tracks, dt=dt)

    l_hip = points["l_hip_T"]
    l_knee = points["l_knee_T"]
    l_foot = points["l_foot_T"]
    r_hip = points["r_hip_T"]
    r_knee = points["r_knee_T"]
    r_foot = points["r_foot_T"]
    leg_length = np.concatenate((
        np.linalg.norm(l_hip - l_knee, axis=1)
        + np.linalg.norm(l_knee - l_foot, axis=1),
        np.linalg.norm(r_hip - r_knee, axis=1)
        + np.linalg.norm(r_knee - r_foot, axis=1),
    ))
    leg_length = leg_length[np.isfinite(leg_length) & (leg_length > 1e-6)]
    if leg_length.size == 0:
        return None, None
    leg_scale = float(np.median(leg_length))

    l_flex = np.asarray([
        _knee_flexion_from_points(l_hip[idx], l_knee[idx], l_foot[idx])
        for idx in range(T)
    ], dtype=float)
    r_flex = np.asarray([
        _knee_flexion_from_points(r_hip[idx], r_knee[idx], r_foot[idx])
        for idx in range(T)
    ], dtype=float)
    pelvis_height = points["pelvis_T"][:, 2] - float(floor_z)
    both_feet_support = np.minimum(l_support[:T], r_support[:T])
    ground_owned = (
        (pelvis_height <= 0.30 * leg_scale)
        | (both_feet_support < 0.55)
    )
    finite_posture = (
        np.isfinite(pelvis_height)
        & np.isfinite(l_flex)
        & np.isfinite(r_flex)
    )
    flexed_entry = (
        finite_posture
        & ground_owned
        & (pelvis_height <= 0.40 * leg_scale)
        & (l_flex >= np.deg2rad(70.0))
        & (r_flex >= np.deg2rad(70.0))
    )
    flexed_low_episode = (
        finite_posture
        & (pelvis_height <= 0.95 * leg_scale)
        & (l_flex >= np.deg2rad(20.0))
        & (r_flex >= np.deg2rad(20.0))
    )
    prone_entry = np.zeros((T,), dtype=bool)
    if "l_wrist_T" in points and "r_wrist_T" in points:
        wrist_height = np.maximum(points["l_wrist_T"][:, 2], points["r_wrist_T"][:, 2]) - float(floor_z)
        knee_height = np.maximum(l_knee[:, 2], r_knee[:, 2]) - float(floor_z)
        prone_entry = finite_posture & np.isfinite(wrist_height) & np.isfinite(knee_height) & (pelvis_height <= 0.40 * leg_scale) & (wrist_height <= 0.14 * leg_scale) & (knee_height <= 0.18 * leg_scale)
    entry = flexed_entry | prone_entry
    low_episode = flexed_low_episode | (finite_posture & (pelvis_height <= 0.55 * leg_scale))
    height_w = np.clip(
        (0.95 * leg_scale - pelvis_height) / max(0.55 * leg_scale, 1e-9),
        0.0,
        1.0,
    )
    height_w = height_w * height_w * (3.0 - 2.0 * height_w)
    smooth_window = min(9, T if T % 2 == 1 else T - 1)
    if smooth_window >= 3:
        half_window = smooth_window // 2
        smoothed_height = np.convolve(
            np.pad(pelvis_height, (half_window, half_window), mode="edge"),
            np.full((smooth_window,), 1.0 / float(smooth_window), dtype=float),
            mode="valid",
        )
    else:
        smoothed_height = np.asarray(pelvis_height, dtype=float)
    height_delta = np.diff(smoothed_height)
    descent_peaks = np.flatnonzero(
        (height_delta[:-1] > 0.0) & (height_delta[1:] <= 0.0)
    ) + 1

    mask = np.zeros((T,), dtype=float)
    episode_mask = np.zeros((T,), dtype=float)
    indices = np.flatnonzero(low_episode)
    if indices.size == 0:
        return None, None
    min_segment_frames = max(8, int(round(0.02 * T)))
    start = previous = int(indices[0])
    for value_raw in indices[1:].tolist() + [None]:
        value = None if value_raw is None else int(value_raw)
        if value is not None and value == previous + 1:
            previous = value
            continue
        segment = slice(start, previous + 1)
        if (
            previous - start + 1 >= min_segment_frames
            and np.any(entry[segment])
        ):
            mask[segment] = height_w[segment]
            episode_start = start
            earlier_peaks = descent_peaks[descent_peaks < start]
            prominent_peaks = earlier_peaks[
                smoothed_height[earlier_peaks]
                >= smoothed_height[start] + 0.03 * leg_scale
            ]
            if prominent_peaks.size:
                episode_start = int(prominent_peaks[-1])
            episode_mask[episode_start:previous + 1] = 1.0
        if value is None:
            break
        start = previous = value
    if not np.any(episode_mask > 0.0):
        return None, None
    return mask, episode_mask


def _fill_short_internal_weight_gaps(values: np.ndarray, episode_mask: np.ndarray, max_gap_frames: int) -> np.ndarray:
    weights = np.asarray(values, dtype=float).reshape(-1)
    episode = np.asarray(episode_mask, dtype=float).reshape(-1) > 0.5
    if weights.shape != episode.shape:
        raise ValueError("Weight and episode tracks must have identical shapes")
    out = weights.copy()
    gap = episode & (out <= 1e-9)
    start = None
    for idx in range(gap.size + 1):
        active = bool(gap[idx]) if idx < gap.size else False
        if active and start is None:
            start = idx
        elif not active and start is not None:
            if idx - start <= int(max_gap_frames) and start > 0 and idx < gap.size and episode[start - 1] and episode[idx] and out[start - 1] > 1e-9 and out[idx] > 1e-9:
                out[start:idx] = np.linspace(out[start - 1], out[idx], idx - start + 2, dtype=float)[1:-1]
            start = None
    return out


def _slew_limited_unit_weight(values: np.ndarray, transition_frames: int) -> np.ndarray:
    out = np.clip(np.asarray(values, dtype=float).reshape(-1), 0.0, 1.0).copy()
    if out.size <= 1:
        return out
    max_step = 1.0 / float(max(1, int(transition_frames)))
    for idx in range(1, out.size):
        out[idx] = float(np.clip(out[idx], out[idx - 1] - max_step, out[idx - 1] + max_step))
    return out


def _build_stable_pelvis_target_sequence(
    pelvis_arr: np.ndarray,
    l_foot_arr: np.ndarray,
    r_foot_arr: np.ndarray,
    *,
    l_hip_arr: np.ndarray,
    l_knee_arr: np.ndarray,
    l_source_foot_arr: np.ndarray,
    r_hip_arr: np.ndarray,
    r_knee_arr: np.ndarray,
    r_source_foot_arr: np.ndarray,
    body_axis_map: np.ndarray,
    root_trans: float,
    robot_leg_geometry: dict,
    foot_support: dict | None,
    pelvis_low_posture_mask: np.ndarray | None = None,
    pelvis_ground_support_mask: np.ndarray | None = None,
    pelvis_ground_episode_mask: np.ndarray | None = None,
    pelvis_ground_geometry_mask: np.ndarray | None = None,
    preserve_source_pelvis_rotation: bool = False,
):
    pelvis_arr = np.asarray(pelvis_arr, dtype=float)
    l_foot_arr = np.asarray(l_foot_arr, dtype=float)
    r_foot_arr = np.asarray(r_foot_arr, dtype=float)
    l_hip_arr = np.asarray(l_hip_arr, dtype=float)
    l_knee_arr = np.asarray(l_knee_arr, dtype=float)
    l_source_foot_arr = np.asarray(l_source_foot_arr, dtype=float)
    r_hip_arr = np.asarray(r_hip_arr, dtype=float)
    r_knee_arr = np.asarray(r_knee_arr, dtype=float)
    r_source_foot_arr = np.asarray(r_source_foot_arr, dtype=float)
    leg_tracks = (
        l_hip_arr,
        l_knee_arr,
        l_source_foot_arr,
        r_hip_arr,
        r_knee_arr,
        r_source_foot_arr,
    )
    if (
        pelvis_arr.ndim != 3 or pelvis_arr.shape[1:] != (4, 4)
        or l_foot_arr.ndim != 3 or l_foot_arr.shape[1:] != (4, 4)
        or r_foot_arr.ndim != 3 or r_foot_arr.shape[1:] != (4, 4)
        or any(arr.ndim != 3 or arr.shape[1:] != (4, 4) for arr in leg_tracks)
    ):
        return None, None
    if foot_support is None:
        return None, None

    T = min(
        len(pelvis_arr),
        len(l_foot_arr),
        len(r_foot_arr),
        *(len(arr) for arr in leg_tracks),
    )
    if T <= 0:
        return None, None

    out = np.zeros((T, 3), dtype=float)
    spread_seq = np.zeros((T,), dtype=float)
    prev_target = None
    prev_pelvis_data = None

    def _support_value(key: str, idx: int) -> float:
        arr = foot_support.get(key, None)
        if arr is None or idx >= len(arr):
            return 0.0
        return float(np.clip(np.asarray(arr, dtype=float)[idx], 0.0, 1.0))

    ground_episode = None
    if pelvis_ground_episode_mask is not None:
        ground_episode = np.asarray(pelvis_ground_episode_mask, dtype=float).reshape(-1)
    ground_support = None
    if pelvis_ground_support_mask is not None:
        ground_support = np.asarray(pelvis_ground_support_mask, dtype=float).reshape(-1)
    ground_geometry = None
    if pelvis_ground_geometry_mask is not None:
        ground_geometry = np.asarray(pelvis_ground_geometry_mask, dtype=float).reshape(-1)
    low_posture = None
    if pelvis_low_posture_mask is not None:
        low_posture = np.asarray(pelvis_low_posture_mask, dtype=float).reshape(-1)

    for t_idx in range(T):
        pelvis_data = np.asarray(pelvis_arr[t_idx][:3, 3], dtype=float)
        pelvis_T_full = _remap_body_transform(np.asarray(pelvis_arr[t_idx], dtype=float), body_axis_map)
        pelvis_heading_R = _body_heading_rotation_from_side_points(
            np.asarray(l_hip_arr[t_idx][:3, 3], dtype=float),
            np.asarray(r_hip_arr[t_idx][:3, 3], dtype=float),
        )
        if pelvis_heading_R is None:
            pelvis_heading_R = _flat_heading_rotation(np.asarray(pelvis_T_full[:3, :3], dtype=float))
        ground_support_w = 0.0
        if ground_support is not None and t_idx < ground_support.shape[0]:
            ground_support_w = float(np.clip(
                ground_support[t_idx],
                0.0,
                1.0,
            ))
        ground_geometry_w = 0.0
        if ground_geometry is not None and t_idx < ground_geometry.shape[0]:
            ground_geometry_w = float(np.clip(ground_geometry[t_idx], 0.0, 1.0))
        low_posture_w = 0.0
        if low_posture is not None and t_idx < low_posture.shape[0]:
            low_posture_w = float(np.clip(low_posture[t_idx], 0.0, 1.0))
        pelvis_ref_R = np.asarray(pelvis_T_full[:3, :3], dtype=float) if preserve_source_pelvis_rotation else _interpolate_rotation(pelvis_heading_R, np.asarray(pelvis_T_full[:3, :3], dtype=float), max(low_posture_w, ground_support_w))

        free_prior = pelvis_data.copy()
        if ground_geometry_w > 1e-9:
            pelvis_candidates = []
            for side_key, raw_hip in (
                ('l', np.asarray(l_hip_arr[t_idx][:3, 3], dtype=float)),
                ('r', np.asarray(r_hip_arr[t_idx][:3, 3], dtype=float)),
            ):
                leg_geom = robot_leg_geometry.get(side_key, None)
                if leg_geom is None:
                    continue
                source_hip_target = (
                    pelvis_data
                    + (raw_hip - pelvis_data) * float(root_trans)
                )
                pelvis_candidates.append(
                    source_hip_target
                    - pelvis_ref_R @ np.asarray(leg_geom['hip_local'], dtype=float)
                )
            ground_prior = (
                np.mean(np.asarray(pelvis_candidates, dtype=float), axis=0)
                if pelvis_candidates else free_prior
            )
            base_prior = (1.0 - ground_geometry_w) * free_prior + ground_geometry_w * ground_prior
        else:
            base_prior = free_prior
        prior = np.asarray(base_prior, dtype=float)

        l_owner = _support_value('l_owner', t_idx)
        r_owner = _support_value('r_owner', t_idx)
        # The dataset pelvis remains an independent world-space observation;
        # support-leg reconstruction contributes hypotheses but does not replace it.
        samples = [prior]
        weights = [1.0]
        disagreement_xy = 0.0

        for (
                side_key,
                foot_pose,
                raw_hip,
                raw_knee,
                raw_foot,
                owner_w,
                support_w,
                settle_w,
                motion_w,
        ) in (
                (
                    'l',
                    np.asarray(l_foot_arr[t_idx], dtype=float),
                    np.asarray(l_hip_arr[t_idx][:3, 3], dtype=float),
                    np.asarray(l_knee_arr[t_idx][:3, 3], dtype=float),
                    np.asarray(l_source_foot_arr[t_idx][:3, 3], dtype=float),
                    l_owner,
                    _support_value('l_support', t_idx),
                    _support_value('l_settle', t_idx),
                    _support_value('l_motion', t_idx),
                ),
                (
                    'r',
                    np.asarray(r_foot_arr[t_idx], dtype=float),
                    np.asarray(r_hip_arr[t_idx][:3, 3], dtype=float),
                    np.asarray(r_knee_arr[t_idx][:3, 3], dtype=float),
                    np.asarray(r_source_foot_arr[t_idx][:3, 3], dtype=float),
                    r_owner,
                    _support_value('r_support', t_idx),
                    _support_value('r_settle', t_idx),
                    _support_value('r_motion', t_idx),
                ),
        ):
            leg_geom = robot_leg_geometry.get(side_key, None)
            if leg_geom is None or owner_w <= 1e-6:
                continue
            semantic_flex = _knee_flexion_from_points(raw_hip, raw_knee, raw_foot)
            if semantic_flex is None:
                continue

            flex_lower = max(0.0, float(leg_geom.get('knee_flex_lower', 0.0)))
            flex_upper = min(np.pi, float(leg_geom.get('knee_flex_upper', np.pi)))
            semantic_flex = float(np.clip(semantic_flex, flex_lower, flex_upper))
            thigh_len = float(leg_geom['thigh_len'])
            shank_len = float(leg_geom['shank_len'])
            hip_foot_dist = float(np.sqrt(max(
                    thigh_len * thigh_len
                    + shank_len * shank_len
                    + 2.0 * thigh_len * shank_len * np.cos(semantic_flex),
                    0.0,
            )))
            foot_link_world = (
                    np.asarray(foot_pose[:3, 3], dtype=float)
                    - np.asarray(foot_pose[:3, :3], dtype=float)
                    @ np.asarray(leg_geom['sole_center_local'], dtype=float)
            )
            hip_offset_world = pelvis_ref_R @ np.asarray(
                    leg_geom['hip_local'],
                    dtype=float,
            )
            hip_xy = np.asarray(pelvis_data[:2], dtype=float) + hip_offset_world[:2]
            horizontal_sq = float(np.sum((hip_xy - foot_link_world[:2]) ** 2))
            vertical_abs = float(np.sqrt(max(hip_foot_dist * hip_foot_dist - horizontal_sq, 0.0)))
            raw_vertical = float(raw_hip[2] - raw_foot[2])
            vertical_sign = -1.0 if raw_vertical < 0.0 else 1.0
            pelvis_candidate = np.asarray(pelvis_data, dtype=float).copy()
            pelvis_candidate[2] = (
                    float(foot_link_world[2])
                    + vertical_sign * vertical_abs
                    - float(hip_offset_world[2])
            )

                # Pelvis reconstruction from a foot anchor is reliable only once
                # that foot is materially settled. During landing/release the left
                # and right pelvis candidates can diverge by tens of centimeters;
                # treat them as low-confidence hypotheses rather than hard blend
                # weights so target generation stays continuous through handoff.
            maturity = max(settle_w, 0.45 * support_w) * (1.0 - 0.55 * motion_w)
            candidate_weight = float(owner_w * max(maturity, 1e-3))
            if candidate_weight <= 1e-6:
                continue

            samples.append(np.asarray(pelvis_candidate, dtype=float))
            weights.append(candidate_weight)
            disagreement_xy = max(
                    disagreement_xy,
                    float(np.linalg.norm(np.asarray(pelvis_candidate[:2], dtype=float) - prior[:2])),
            )

        if prev_target is not None:
            prev_target_arr = np.asarray(prev_target, dtype=float)
            conflict_alpha = float(np.clip(min(l_owner, r_owner) / 0.25, 0.0, 1.0))
            disagreement_alpha = float(np.clip(disagreement_xy / 0.12, 0.0, 1.0))
            temporal_weight = float(0.25 + 0.90 * disagreement_alpha + 0.60 * conflict_alpha)
            samples.append(prev_target_arr)
            weights.append(temporal_weight)

        center, _, spread = _robust_translation_consensus(
            np.asarray(samples, dtype=float),
            np.asarray(weights, dtype=float),
        )
        if prev_target is not None and prev_pelvis_data is not None:
            raw_step_xy = float(np.linalg.norm(pelvis_data[:2] - prev_pelvis_data[:2]))
            max_step_xy = float(0.012 + 1.35 * raw_step_xy)
            delta = np.asarray(center, dtype=float) - np.asarray(prev_target, dtype=float)
            delta_xy = float(np.linalg.norm(delta[:2]))
            if delta_xy > max_step_xy:
                delta[:2] *= max_step_xy / max(delta_xy, 1e-9)
            ground_temporal_active = bool(
                ground_episode is not None
                and (
                    (
                        t_idx < ground_episode.shape[0]
                        and float(ground_episode[t_idx]) > 0.5
                    )
                    or (
                        t_idx > 0
                        and t_idx - 1 < ground_episode.shape[0]
                        and float(ground_episode[t_idx - 1]) > 0.5
                    )
                )
            )
            if ground_temporal_active:
                predicted_z = float(
                    prev_target[2]
                    + (pelvis_data[2] - prev_pelvis_data[2])
                )
                correction_step_z = float(center[2] - predicted_z)
                delta[2] = float(
                    predicted_z
                    + np.clip(correction_step_z, -0.006, 0.006)
                    - prev_target[2]
                )
            else:
                dz_limit = float(
                    0.006
                    + 1.50 * abs(float(pelvis_data[2] - prev_pelvis_data[2]))
                )
                delta[2] = float(np.clip(delta[2], -dz_limit, dz_limit))
            center = np.asarray(prev_target, dtype=float) + delta

        out[t_idx] = np.asarray(center, dtype=float)
        spread_seq[t_idx] = float(spread)
        prev_target = np.asarray(center, dtype=float)
        prev_pelvis_data = pelvis_data.copy()

    return out, spread_seq


def _project_point_to_two_ball_intersection(point: np.ndarray, centers: np.ndarray, radii: np.ndarray, preferred_axis: np.ndarray) -> np.ndarray:
    point = np.asarray(point, dtype=float).reshape(3)
    centers = np.asarray(centers, dtype=float).reshape(2, 3)
    radii = np.asarray(radii, dtype=float).reshape(2)
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
        raise ValueError("Bilateral leg reach projection requires finite positive-radius balls")
    tolerance = 1e-10
    if np.all(np.linalg.norm(point[None, :] - centers, axis=1) <= radii + tolerance):
        return point.copy()
    candidates = []
    for center, radius in zip(centers, radii):
        delta = point - center
        delta_norm = float(np.linalg.norm(delta))
        candidate = center + radius * delta / delta_norm if delta_norm > tolerance else center.copy()
        if np.all(np.linalg.norm(candidate[None, :] - centers, axis=1) <= radii + tolerance):
            candidates.append(candidate)
    center_delta = centers[1] - centers[0]
    center_distance = float(np.linalg.norm(center_delta))
    if center_distance > radii[0] + radii[1] + tolerance:
        raise ValueError(f"Bilateral robot leg reach sets are disjoint by {center_distance - radii[0] - radii[1]:.6f} m")
    if center_distance > tolerance and abs(radii[0] - radii[1]) < center_distance + tolerance:
        axis = center_delta / center_distance
        along = float((radii[0] ** 2 - radii[1] ** 2 + center_distance ** 2) / (2.0 * center_distance))
        circle_center = centers[0] + along * axis
        circle_radius = float(np.sqrt(max(radii[0] ** 2 - along ** 2, 0.0)))
        radial = point - circle_center - float(np.dot(point - circle_center, axis)) * axis
        if float(np.linalg.norm(radial)) <= tolerance:
            radial = np.asarray(preferred_axis, dtype=float).reshape(3) - float(np.dot(preferred_axis, axis)) * axis
        radial_norm = float(np.linalg.norm(radial))
        if radial_norm <= tolerance:
            raise ValueError("Bilateral leg reach projection has no geometric branch direction")
        candidates.append(circle_center + circle_radius * radial / radial_norm)
    feasible = [candidate for candidate in candidates if np.all(np.linalg.norm(candidate[None, :] - centers, axis=1) <= radii + 1e-8)]
    if not feasible:
        raise ValueError("Cannot project pelvis into the bilateral robot leg reach intersection")
    return min(feasible, key=lambda candidate: float(np.linalg.norm(candidate - point))).copy()


def _build_bilateral_reachable_pelvis_sequence(pelvis_target: np.ndarray, pelvis_arr: np.ndarray, l_foot_target_arr: np.ndarray, r_foot_target_arr: np.ndarray, *, body_axis_map: np.ndarray, robot_leg_geometry: dict, foot_sole_stick: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    pelvis_target = np.asarray(pelvis_target, dtype=float)
    pelvis_arr = np.asarray(pelvis_arr, dtype=float)
    foot_targets = {"l": np.asarray(l_foot_target_arr, dtype=float), "r": np.asarray(r_foot_target_arr, dtype=float)}
    frame_count = int(pelvis_target.shape[0])
    if pelvis_target.shape != (frame_count, 3) or frame_count <= 0 or pelvis_arr.shape != (frame_count, 4, 4) or any(track.shape != (frame_count, 4, 4) for track in foot_targets.values()):
        raise ValueError("Bilateral reachable pelvis mapping requires aligned pose trajectories")
    sole_stick = {side: np.asarray(foot_sole_stick[side], dtype=bool).reshape(-1) for side in ("l", "r")}
    if any(track.shape != (frame_count,) for track in sole_stick.values()):
        raise ValueError("Bilateral reachable pelvis mapping requires aligned sole-stick trajectories")
    radii = []
    for side in ("l", "r"):
        geometry = robot_leg_geometry[side]
        thigh, shank = float(geometry["thigh_len"]), float(geometry["shank_len"])
        flex_lower = float(np.clip(float(geometry.get("knee_flex_lower", 0.0)), 0.0, np.pi))
        radius = float(np.sqrt(max(thigh ** 2 + shank ** 2 + 2.0 * thigh * shank * np.cos(flex_lower), 0.0)))
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"Cannot resolve the physical maximum reach of the {side} robot leg")
        radii.append(radius)
    radii = np.asarray(radii, dtype=float)
    out = np.zeros_like(pelvis_target)
    correction = np.zeros((frame_count,), dtype=float)
    for frame_index in range(frame_count):
        pelvis_rotation = _remap_body_transform(pelvis_arr[frame_index], body_axis_map)[:3, :3]
        centers = []
        for side in ("l", "r"):
            geometry = robot_leg_geometry[side]
            centers.append(foot_targets[side][frame_index, :3, 3] - pelvis_rotation @ np.asarray(geometry["hip_local"], dtype=float))
        centers = np.asarray(centers, dtype=float)
        if float(np.linalg.norm(centers[1] - centers[0])) <= float(np.sum(radii)) + 1e-10:
            out[frame_index] = _project_point_to_two_ball_intersection(pelvis_target[frame_index], centers, radii, pelvis_rotation[:, 2])
        else:
            locked = np.flatnonzero([sole_stick[side][frame_index] for side in ("l", "r")])
            if locked.size > 1:
                raise ValueError(f"Bilateral sole-stick robot leg reach sets are disjoint by {float(np.linalg.norm(centers[1] - centers[0])) - float(np.sum(radii)):.6f} m")
            out[frame_index] = pelvis_target[frame_index]
            if locked.size == 1:
                locked_index = int(locked[0])
                delta = out[frame_index] - centers[locked_index]
                delta_norm = float(np.linalg.norm(delta))
                if delta_norm > radii[locked_index]:
                    out[frame_index] = centers[locked_index] + radii[locked_index] * delta / delta_norm
        correction[frame_index] = float(np.linalg.norm(out[frame_index] - pelvis_target[frame_index]))
    return out, correction


def _build_canonical_hand_frame(p_hand: np.ndarray,
                                p_index: np.ndarray,
                                p_middle: np.ndarray,
                                p_pinky: np.ndarray,
                                side: str | None = None,
                                p_thumb: np.ndarray | None = None,
                                p_ring: np.ndarray | None = None):
    """Build a stable palm frame from wrist/hand + proximal knuckle anchors.

    This is more stable than using fingertips because the MCP / proximal bases
    stay rigidly attached to the hand even when fingers curl.
    """
    p_h = np.asarray(p_hand, dtype=float).reshape(3)
    p_i = np.asarray(p_index, dtype=float).reshape(3)
    p_m = np.asarray(p_middle, dtype=float).reshape(3)
    p_p = np.asarray(p_pinky, dtype=float).reshape(3)
    knuckles = [p_i, p_m, p_p]
    if p_ring is not None:
        knuckles.append(np.asarray(p_ring, dtype=float).reshape(3))

    d_fwd = np.mean(np.stack(knuckles, axis=0), axis=0) - p_h
    n_fwd = float(np.linalg.norm(d_fwd))
    if n_fwd < 1e-9:
        return None
    d_fwd /= n_fwd

    d_lat = p_i - p_p
    if p_thumb is not None:
        thumb_vec = np.asarray(p_thumb, dtype=float).reshape(3) - p_h
        if float(np.dot(thumb_vec, d_lat)) < 0.0:
            d_lat = -d_lat
    if side is not None and str(side).lower().startswith('r'):
        # Mirror the right-hand lateral axis to keep the palm normal facing the grasp side.
        d_lat = -d_lat
    d_lat = d_lat - float(np.dot(d_lat, d_fwd)) * d_fwd
    n_lat = float(np.linalg.norm(d_lat))
    if n_lat < 1e-9:
        return None
    d_lat /= n_lat

    d_normal = np.cross(d_fwd, d_lat)
    d_normal /= max(float(np.linalg.norm(d_normal)), 1e-9)

    # Match macro_whole_body hand semantics:
    # x = palm normal, y = finger forward, z = across-hand lateral.
    return np.column_stack([d_normal, d_fwd, d_lat])


def _find_frame_id(model: pin.Model, *candidates: str):
    for name in candidates:
        fid = model.getFrameId(name)
        if fid != model.nframes:
            return fid
    return None


def _parse_link_inertial_origin(urdf_path: str, link_name: str) -> np.ndarray:
    root = ET.parse(urdf_path).getroot()
    for link in root.findall("link"):
        if link.get("name", "") != link_name:
            continue
        inertial = link.find("inertial")
        if inertial is None:
            return np.zeros(3, dtype=float)
        origin = inertial.find("origin")
        if origin is None or not origin.get("xyz"):
            return np.zeros(3, dtype=float)
        return np.asarray([float(v) for v in origin.get("xyz").split()], dtype=float)
    raise ValueError(f"BodyScaler: link not found in URDF: {link_name}")


def _parse_fixed_link_mount(urdf_path: str, child_link_name: str) -> tuple[str, np.ndarray]:
    root = ET.parse(urdf_path).getroot()
    matches = [joint for joint in root.findall("joint") if joint.find("child") is not None and joint.find("child").get("link", "") == child_link_name]
    if len(matches) != 1:
        raise ValueError(f"BodyScaler: expected one parent joint for hand link {child_link_name!r}, found {len(matches)}")
    joint = matches[0]
    if joint.get("type", "") != "fixed":
        raise ValueError(f"BodyScaler: hand link {child_link_name!r} must be installed by a fixed joint")
    parent = joint.find("parent")
    if parent is None or not parent.get("link"):
        raise ValueError(f"BodyScaler: fixed hand mount for {child_link_name!r} has no parent link")
    origin = joint.find("origin")
    xyz = np.zeros(3, dtype=float) if origin is None or not origin.get("xyz") else np.asarray([float(value) for value in origin.get("xyz").split()], dtype=float)
    rpy = np.zeros(3, dtype=float) if origin is None or not origin.get("rpy") else np.asarray([float(value) for value in origin.get("rpy").split()], dtype=float)
    if xyz.shape != (3,) or rpy.shape != (3,) or not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(rpy)):
        raise ValueError(f"BodyScaler: fixed hand mount for {child_link_name!r} has invalid xyz/rpy")
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    mount = np.eye(4, dtype=float)
    mount[:3, :3] = np.asarray([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]], dtype=float)
    mount[:3, 3] = xyz
    return str(parent.get("link")), mount


def _infer_neutral_palm_proxy_local(
    model: pin.Model,
    data: pin.Data,
    side: str,
    fallback_local: np.ndarray,
    semantics,
) -> np.ndarray:
    hand_name = semantics.require_frame(f'{side}_hand')
    index_name = semantics.optional_frame(f'{side}_index_knuckle')
    middle_name = semantics.optional_frame(f'{side}_middle_knuckle')
    pinky_name = semantics.optional_frame(f'{side}_pinky_knuckle')
    ring_name = semantics.optional_frame(f'{side}_ring_knuckle')
    thumb_name = semantics.optional_frame(f'{side}_thumb_base')
    hand_fid = _find_frame_id(model, hand_name)
    if hand_fid is None:
        return np.asarray(fallback_local, dtype=float)

    index_fid = None if index_name is None else _find_frame_id(model, index_name)
    middle_fid = None if middle_name is None else _find_frame_id(model, middle_name)
    pinky_fid = None if pinky_name is None else _find_frame_id(model, pinky_name)
    ring_fid = None if ring_name is None else _find_frame_id(model, ring_name)
    thumb_fid = None if thumb_name is None else _find_frame_id(model, thumb_name)
    if index_fid is None or middle_fid is None or pinky_fid is None:
        return np.asarray(fallback_local, dtype=float)

    p_hand = data.oMf[hand_fid].translation.copy()
    p_index = data.oMf[index_fid].translation.copy()
    p_middle = data.oMf[middle_fid].translation.copy()
    p_pinky = data.oMf[pinky_fid].translation.copy()
    p_ring = None if ring_fid is None else data.oMf[ring_fid].translation.copy()
    p_thumb = None if thumb_fid is None else data.oMf[thumb_fid].translation.copy()
    palm_frame = _build_canonical_hand_frame(
        p_hand,
        p_index,
        p_middle,
        p_pinky,
        side=side,
        p_thumb=p_thumb,
        p_ring=p_ring,
    )
    if palm_frame is None:
        return np.asarray(fallback_local, dtype=float)

    knuckles = [p_index, p_middle, p_pinky]
    if p_ring is not None:
        knuckles.append(p_ring)
    centroid = np.mean(np.stack(knuckles, axis=0), axis=0)
    d_normal = palm_frame[:, 0]
    d_forward = palm_frame[:, 1]
    palm_plane_point = centroid - float(np.dot(centroid - p_hand, d_normal)) * d_normal
    forward_depth = max(0.0, float(np.dot(centroid - p_hand, d_forward)))
    palm_center_world = palm_plane_point - 0.5 * forward_depth * d_forward
    return data.oMf[hand_fid].rotation.T @ (palm_center_world - p_hand)


def _infer_neutral_hand_semantic_basis_local(
    model: pin.Model,
    data: pin.Data,
    semantics,
    side: str,
) -> np.ndarray:
    side_key = str(side).strip().lower()
    if side_key not in ("l", "r"):
        raise ValueError(f"Unknown robot hand side: {side!r}")
    frame_names = {
        "hand": semantics.require_frame(f"{side_key}_hand"),
        "index": semantics.optional_frame(f"{side_key}_index_knuckle"),
        "middle": semantics.optional_frame(f"{side_key}_middle_knuckle"),
        "pinky": semantics.optional_frame(f"{side_key}_pinky_knuckle"),
        "ring": semantics.optional_frame(f"{side_key}_ring_knuckle"),
        "thumb": semantics.optional_frame(f"{side_key}_thumb_base"),
    }
    required = ("hand", "index", "middle", "pinky")
    missing = [key for key in required if frame_names[key] is None or _find_frame_id(model, frame_names[key]) is None]
    if missing:
        raise ValueError(f"OMOMO BodyScaler requires robot {side_key} hand semantic frames: {missing}")
    frame_ids = {key: None if name is None else _find_frame_id(model, name) for key, name in frame_names.items()}
    q_neutral = pin.neutral(model)
    pin.forwardKinematics(model, data, q_neutral)
    pin.updateFramePlacements(model, data)
    hand_id = int(frame_ids["hand"])
    palm_frame_world = _build_canonical_hand_frame(
        data.oMf[hand_id].translation,
        data.oMf[int(frame_ids["index"])].translation,
        data.oMf[int(frame_ids["middle"])].translation,
        data.oMf[int(frame_ids["pinky"])].translation,
        side=side_key,
        p_thumb=None if frame_ids["thumb"] is None else data.oMf[int(frame_ids["thumb"])].translation,
        p_ring=None if frame_ids["ring"] is None else data.oMf[int(frame_ids["ring"])].translation,
    )
    if palm_frame_world is None:
        raise ValueError(f"OMOMO BodyScaler cannot construct the robot {side_key} neutral palm frame")
    return _project_so3(data.oMf[hand_id].rotation.T @ palm_frame_world)


def _infer_source_hand_semantic_basis_local(sequence_data: dict, side: str) -> np.ndarray:
    side_key = str(side).strip().lower()
    wrist = np.asarray(sequence_data.get(f"{side_key}_wrist_T", None), dtype=float)
    chain = sequence_data.get(f"{side_key}_chain", None)
    if wrist.ndim != 3 or wrist.shape[1:] != (4, 4) or not isinstance(chain, dict):
        raise ValueError(f"BodyScaler requires {side_key} wrist poses and articulated finger chains to calibrate the source palm frame")
    required = {finger: (chain.get(finger) or {}).get("j1", None) for finger in ("thumb", "index", "middle", "ring", "pinky")}
    if any(value is None for value in required.values()):
        raise ValueError(f"BodyScaler source {side_key} hand is missing proximal finger anchors")
    anchors = {finger: np.asarray(value, dtype=float) for finger, value in required.items()}
    if any(value.shape != wrist.shape for value in anchors.values()):
        raise ValueError(f"BodyScaler source {side_key} hand anchors must align with the wrist trajectory")
    bases = []
    for frame_idx in range(wrist.shape[0]):
        semantic_world = _build_canonical_hand_frame(wrist[frame_idx, :3, 3], anchors["index"][frame_idx, :3, 3], anchors["middle"][frame_idx, :3, 3], anchors["pinky"][frame_idx, :3, 3], side=side_key, p_thumb=anchors["thumb"][frame_idx, :3, 3], p_ring=anchors["ring"][frame_idx, :3, 3])
        if semantic_world is None:
            raise ValueError(f"BodyScaler cannot construct source {side_key} palm semantics at frame {frame_idx}")
        bases.append(np.asarray(wrist[frame_idx, :3, :3], dtype=float).T @ semantic_world)
    return _project_so3(np.sum(np.asarray(bases, dtype=float), axis=0))


def _map_articulated_source_hand_pose(wrist_pose: np.ndarray, chain_world: dict, side: str, source_semantic_basis_local: np.ndarray, robot_semantic_basis_local: np.ndarray, robot_palm_proxy_local: np.ndarray) -> np.ndarray:
    wrist = np.asarray(wrist_pose, dtype=float)
    if wrist.shape != (4, 4) or not np.all(np.isfinite(wrist)):
        raise ValueError(f"BodyScaler requires a finite articulated {side} wrist pose")
    source_palm_world = _semantic_palm_center_world(wrist[:3, 3], chain_world, side)
    if source_palm_world is None:
        raise ValueError(f"BodyScaler cannot construct the articulated source {side} palm center")
    mapped = wrist.copy()
    mapped[:3, :3] = _project_so3(wrist[:3, :3] @ np.asarray(source_semantic_basis_local, dtype=float) @ np.asarray(robot_semantic_basis_local, dtype=float).T)
    mapped[:3, 3] = np.asarray(source_palm_world, dtype=float) - mapped[:3, :3] @ np.asarray(robot_palm_proxy_local, dtype=float)
    return mapped


def _source_chain_frame(sequence_chain: dict, frame_idx: int) -> dict:
    return {finger: {label: np.asarray(poses, dtype=float)[frame_idx] for label, poses in joints.items()} for finger, joints in sequence_chain.items()}


def _infer_source_robot_hand_origin_trajectory(sequence_data: dict, side: str, source_semantic_basis_local: np.ndarray, robot_semantic_basis_local: np.ndarray, robot_palm_proxy_local: np.ndarray) -> np.ndarray:
    wrist = np.asarray(sequence_data.get(f"{side}_wrist_T", None), dtype=float)
    chain = sequence_data.get(f"{side}_chain", None)
    if wrist.ndim != 3 or wrist.shape[1:] != (4, 4) or not isinstance(chain, dict):
        raise ValueError(f"BodyScaler requires an articulated source {side} hand trajectory")
    return np.asarray([_map_articulated_source_hand_pose(wrist[frame_idx], _source_chain_frame(chain, frame_idx), side, source_semantic_basis_local, robot_semantic_basis_local, robot_palm_proxy_local)[:3, 3] for frame_idx in range(wrist.shape[0])], dtype=float)


def _map_omomo_wrist_and_palm_targets(
    wrist_pose: np.ndarray,
    palm_pose: np.ndarray,
    source_axis_map: np.ndarray,
    hand_semantic_basis_local: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    wrist = np.asarray(wrist_pose, dtype=float)
    palm = np.asarray(palm_pose, dtype=float)
    axis_map = np.asarray(source_axis_map, dtype=float)
    semantic_basis_local = np.asarray(hand_semantic_basis_local, dtype=float)
    if wrist.shape != (4, 4) or palm.shape != (4, 4) or axis_map.shape != (3, 3) or semantic_basis_local.shape != (3, 3):
        raise ValueError("OMOMO wrist, palm, axis-map, and robot hand-basis shapes are invalid")
    if not all(np.all(np.isfinite(value)) for value in (wrist, palm, axis_map, semantic_basis_local)):
        raise ValueError("OMOMO wrist, palm, axis-map, and robot hand-basis values must be finite")
    palm_ref = palm.copy()
    palm_ref[:3, :3] = _project_so3(palm[:3, :3] @ axis_map)
    wrist_ref = wrist.copy()
    wrist_ref[:3, :3] = _project_so3(palm_ref[:3, :3] @ semantic_basis_local.T)
    return wrist_ref, palm_ref


def _chain_entry_world_pos(entry) -> np.ndarray | None:
    if entry is None:
        return None
    arr = np.asarray(entry, dtype=float)
    if arr.shape == (4, 4):
        return np.asarray(arr[:3, 3], dtype=float)
    if arr.shape == (3,):
        return np.asarray(arr, dtype=float)
    return None


def _semantic_palm_center_world(
    p_hand: np.ndarray,
    chain_world: dict | None,
    side: str,
) -> np.ndarray | None:
    if chain_world is None:
        return None

    index_entry = (chain_world.get('index') or {}).get('j1', None)
    middle_entry = (chain_world.get('middle') or {}).get('j1', None)
    pinky_entry = (chain_world.get('pinky') or {}).get('j1', None)
    ring_entry = (chain_world.get('ring') or {}).get('j1', None)
    thumb_entry = (chain_world.get('thumb') or {}).get('j1', None)

    p_index = _chain_entry_world_pos(index_entry)
    p_middle = _chain_entry_world_pos(middle_entry)
    p_pinky = _chain_entry_world_pos(pinky_entry)
    if p_index is None or p_middle is None or p_pinky is None:
        return None

    p_ring = _chain_entry_world_pos(ring_entry)
    p_thumb = _chain_entry_world_pos(thumb_entry)
    p_hand = np.asarray(p_hand, dtype=float).reshape(3)
    palm_frame = _build_canonical_hand_frame(
        p_hand,
        p_index,
        p_middle,
        p_pinky,
        side=side,
        p_thumb=p_thumb,
        p_ring=p_ring,
    )
    if palm_frame is None:
        return None

    knuckles = [p_index, p_middle, p_pinky]
    if p_ring is not None:
        knuckles.append(p_ring)
    centroid = np.mean(np.stack(knuckles, axis=0), axis=0)
    d_normal = palm_frame[:, 0]
    d_forward = palm_frame[:, 1]
    palm_plane_point = centroid - float(np.dot(centroid - p_hand, d_normal)) * d_normal
    forward_depth = max(0.0, float(np.dot(centroid - p_hand, d_forward)))
    return palm_plane_point - 0.5 * forward_depth * d_forward


def _signed_permutation_rotations() -> list[np.ndarray]:
    mats = []
    eye = np.eye(3)
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        P = eye[:, perm]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    R = P @ np.diag([sx, sy, sz])
                    if round(float(np.linalg.det(R))) != 1:
                        continue
                    if not any(np.allclose(R, prev) for prev in mats):
                        mats.append(R)
    return mats


def _normalize_xy(v: np.ndarray) -> np.ndarray | None:
    out = np.asarray(v, dtype=float).reshape(3).copy()
    out[2] = 0.0
    n = float(np.linalg.norm(out))
    if n < 1e-9:
        return None
    return out / n


def _angle_deg_between(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    na = float(np.linalg.norm(aa))
    nb = float(np.linalg.norm(bb))
    if na < 1e-9 or nb < 1e-9:
        return None
    aa /= na
    bb /= nb
    c = float(np.clip(np.dot(aa, bb), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _project_to_plane(v: np.ndarray, normal: np.ndarray) -> np.ndarray:
    vec = np.asarray(v, dtype=float).reshape(3)
    n = np.asarray(normal, dtype=float).reshape(3)
    return vec - float(np.dot(vec, n)) * n


def _unit_or_none(v: np.ndarray | None) -> np.ndarray | None:
    if v is None:
        return None
    arr = np.asarray(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < 1e-9:
        return None
    return arr / n


def _leg_axis_transport_rotation(
    source_axis_world: np.ndarray,
    target_axis_world: np.ndarray,
    source_bend_world: np.ndarray,
) -> np.ndarray:
    source_axis = _unit_or_none(source_axis_world)
    target_axis = _unit_or_none(target_axis_world)
    source_bend = None if source_axis is None else _unit_or_none(_project_to_plane(source_bend_world, source_axis))
    if source_axis is None or target_axis is None or source_bend is None:
        raise ValueError("Leg-plane transport requires nondegenerate source and target geometry")
    cross_axis = np.cross(source_axis, target_axis)
    sine = float(np.linalg.norm(cross_axis))
    cosine = float(np.clip(np.dot(source_axis, target_axis), -1.0, 1.0))
    if sine <= 1e-9:
        return np.eye(3, dtype=float) if cosine >= 0.0 else 2.0 * np.outer(source_bend, source_bend) - np.eye(3, dtype=float)
    rotation_axis = cross_axis / sine
    skew = np.array([[0.0, -rotation_axis[2], rotation_axis[1]], [rotation_axis[2], 0.0, -rotation_axis[0]], [-rotation_axis[1], rotation_axis[0], 0.0]], dtype=float)
    return _project_so3(np.eye(3, dtype=float) + sine * skew + (1.0 - cosine) * (skew @ skew))


def _closest_planar_heading_rotation(body_R: np.ndarray) -> np.ndarray:
    R = _project_so3(np.asarray(body_R, dtype=float))
    heading = _unit_or_none(np.array([R[0, 0] + R[1, 1], R[1, 0] - R[0, 1], 0.0], dtype=float))
    if heading is None:
        raise ValueError("Body heading is unobservable because the planar SO(2) projection is singular")
    return np.column_stack([heading, np.array([-heading[1], heading[0], 0.0], dtype=float), np.array([0.0, 0.0, 1.0], dtype=float)])


def _closest_planar_heading_rad(body_R: np.ndarray) -> float:
    heading_R = _closest_planar_heading_rotation(body_R)
    return float(np.arctan2(heading_R[1, 0], heading_R[0, 0]))


def _mapped_leg_anatomical_bend_direction(source_hip_transform: np.ndarray, source_foot_world: np.ndarray, target_hip_world: np.ndarray, target_foot_world: np.ndarray) -> np.ndarray:
    source_hip_T = np.asarray(source_hip_transform, dtype=float)
    if source_hip_T.shape != (4, 4) or not np.all(np.isfinite(source_hip_T)):
        raise ValueError("LAFAN1 anatomical knee mapping requires a finite source hip transform")
    source_axis = _unit_or_none(np.asarray(source_foot_world, dtype=float) - source_hip_T[:3, 3])
    source_hinge = None if source_axis is None else _unit_or_none(_project_to_plane(source_hip_T[:3, 2], source_axis))
    source_bend = None if source_hinge is None else _unit_or_none(np.cross(source_hinge, source_axis))
    target_axis = _unit_or_none(np.asarray(target_foot_world, dtype=float) - np.asarray(target_hip_world, dtype=float))
    if source_axis is None or source_bend is None or target_axis is None:
        raise ValueError("LAFAN1 anatomical knee mapping requires a nondegenerate hip hinge and leg axis")
    direction = _unit_or_none(_leg_axis_transport_rotation(source_axis, target_axis, source_bend) @ source_bend)
    if direction is None:
        raise ValueError("LAFAN1 anatomical knee transport became degenerate")
    return direction


def _ground_anatomical_foot_rotation(foot_rotation: np.ndarray, hip_world: np.ndarray, knee_world: np.ndarray, foot_world: np.ndarray, bend_direction_world: np.ndarray, ankle_pitch_lower: float, ankle_pitch_upper: float, ankle_roll_lower: float, ankle_roll_upper: float) -> np.ndarray:
    desired = _project_so3(np.asarray(foot_rotation, dtype=float))
    leg_axis = _unit_or_none(np.asarray(foot_world, dtype=float) - np.asarray(hip_world, dtype=float))
    bend = None if leg_axis is None else _unit_or_none(_project_to_plane(np.asarray(bend_direction_world, dtype=float), leg_axis))
    lateral = None if bend is None else _unit_or_none(-np.cross(leg_axis, bend))
    shank_up = None if lateral is None else _unit_or_none(_project_to_plane(np.asarray(knee_world, dtype=float) - np.asarray(foot_world, dtype=float), lateral))
    if lateral is None or shank_up is None:
        raise ValueError("Ground foot mapping requires a nondegenerate reachable knee and shank plane")
    forward_zero = np.cross(lateral, shank_up)
    forward = _unit_or_none(_project_to_plane(desired[:, 0], lateral))
    if forward is None:
        raise ValueError("Ground foot mapping requires an observable toe-forward axis")
    pitch = float(np.arctan2(-np.dot(forward, shank_up), np.dot(forward, forward_zero)))
    source_pitched = np.column_stack([forward_zero, lateral, shank_up]) @ pin.exp3(np.array([0., pitch, 0.]))
    desired_lateral = _unit_or_none(_project_to_plane(desired[:, 1], source_pitched[:, 0]))
    if desired_lateral is None:
        raise ValueError("Ground foot mapping requires an observable lateral axis")
    roll = float(np.arctan2(np.dot(desired_lateral, source_pitched[:, 2]), np.dot(desired_lateral, source_pitched[:, 1])))
    return _project_so3(np.column_stack([forward_zero, lateral, shank_up]) @ pin.exp3(np.array([0., np.clip(pitch, ankle_pitch_lower, ankle_pitch_upper), 0.])) @ pin.exp3(np.array([np.clip(roll, ankle_roll_lower, ankle_roll_upper), 0., 0.])))


def _mapped_leg_bend_plane_direction(
    source_hip_transform: np.ndarray,
    source_hip_world: np.ndarray,
    source_knee_world: np.ndarray,
    source_foot_world: np.ndarray,
    target_hip_world: np.ndarray,
    target_foot_world: np.ndarray,
) -> np.ndarray:
    source_axis = _unit_or_none(np.asarray(source_foot_world, dtype=float) - np.asarray(source_hip_world, dtype=float))
    source_upper = np.asarray(source_knee_world, dtype=float) - np.asarray(source_hip_world, dtype=float)
    source_bend = None if source_axis is None else _unit_or_none(_project_to_plane(source_upper, source_axis))
    if source_bend is None:
        return _mapped_leg_anatomical_bend_direction(source_hip_transform, source_foot_world, target_hip_world, target_foot_world)
    target_axis = _unit_or_none(np.asarray(target_foot_world, dtype=float) - np.asarray(target_hip_world, dtype=float))
    if source_axis is None or target_axis is None:
        raise ValueError("LAFAN1 knee mapping requires nondegenerate source and target leg geometry")
    direction = _unit_or_none(_leg_axis_transport_rotation(source_axis, target_axis, source_bend) @ source_bend)
    if direction is None:
        raise ValueError("LAFAN1 knee branch transport became degenerate")
    return direction


def _closest_point_on_leg_knee_circle(
    hip_world: np.ndarray,
    foot_world: np.ndarray,
    thigh_len: float,
    shank_len: float,
    preferred_knee_world: np.ndarray | None = None,
    fallback_hint_world: np.ndarray | None = None,
) -> np.ndarray:
    hip = np.asarray(hip_world, dtype=float).reshape(3)
    foot = np.asarray(foot_world, dtype=float).reshape(3)
    thigh_len = float(thigh_len)
    shank_len = float(shank_len)
    leg_axis = foot - hip
    leg_dist = float(np.linalg.norm(leg_axis))

    def _preferred_thigh_point() -> np.ndarray:
        dir_hint = None
        if preferred_knee_world is not None:
            dir_hint = _unit_or_none(np.asarray(preferred_knee_world, dtype=float).reshape(3) - hip)
        if dir_hint is None and fallback_hint_world is not None:
            dir_hint = _unit_or_none(fallback_hint_world)
        if dir_hint is None:
            dir_hint = np.array([1.0, 0.0, 0.0], dtype=float)
        return hip + thigh_len * dir_hint

    if leg_dist < 1e-9:
        return _preferred_thigh_point()

    leg_dir = leg_axis / leg_dist
    reach_lower = abs(thigh_len - shank_len)
    reach_upper = thigh_len + shank_len

    def _folded_lower_boundary() -> np.ndarray:
        folded_center_dist = float(
            (thigh_len ** 2 - shank_len ** 2 + reach_lower ** 2)
            / max(2.0 * reach_lower, 1e-9)
        )
        return hip + folded_center_dist * leg_dir

    def _extended_upper_boundary() -> np.ndarray:
        return hip + thigh_len * leg_dir

    if leg_dist < reach_lower - 1e-9:
        if reach_lower <= 1e-9:
            return _preferred_thigh_point()
        return _folded_lower_boundary()
    if leg_dist > reach_upper + 1e-9:
        # Outside the two-link reach set, the closest continuous limit of the
        # feasible knee circle is the fully extended hip-foot line.
        return _extended_upper_boundary()

    circle_center_dist = float(
        (thigh_len ** 2 - shank_len ** 2 + leg_dist ** 2) / max(2.0 * leg_dist, 1e-9)
    )
    circle_center = hip + circle_center_dist * leg_dir
    circle_radius_sq = thigh_len ** 2 - circle_center_dist ** 2
    if circle_radius_sq <= 1e-12:
        return circle_center

    preferred_plane_vec = None
    if preferred_knee_world is not None:
        preferred_plane_vec = _project_to_plane(
            np.asarray(preferred_knee_world, dtype=float).reshape(3) - circle_center,
            leg_dir,
        )
    plane_dir = _unit_or_none(preferred_plane_vec)
    if plane_dir is None and fallback_hint_world is not None:
        plane_dir = _unit_or_none(_project_to_plane(fallback_hint_world, leg_dir))
    if plane_dir is None:
        plane_dir = _unit_or_none(_project_to_plane(np.array([0.0, 0.0, 1.0], dtype=float), leg_dir))
    if plane_dir is None:
        plane_dir = _unit_or_none(_project_to_plane(np.array([1.0, 0.0, 0.0], dtype=float), leg_dir))
    if plane_dir is None:
        return circle_center
    circle_radius = float(np.sqrt(max(circle_radius_sq, 0.0)))
    return circle_center + circle_radius * plane_dir


def _knee_flexion_from_points(hip_world, knee_world, foot_world) -> float | None:
    hip = np.asarray(hip_world, dtype=float).reshape(3)
    knee = np.asarray(knee_world, dtype=float).reshape(3)
    foot = np.asarray(foot_world, dtype=float).reshape(3)
    a = hip - knee
    b = foot - knee
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return None
    interior = float(np.arccos(np.clip(float(np.dot(a, b)) / (na * nb), -1.0, 1.0)))
    return float(np.clip(np.pi - interior, 0.0, np.pi))


def _infer_low_posture_weight(sequence_data: dict | None) -> np.ndarray | None:
    """Return a continuous bilateral deep-flexion coordinate.

    Normal walking can flex one swing knee substantially, so the coordinate is
    driven by the less-flexed leg.  It becomes active only when both legs leave
    the ordinary locomotion range; there is no framewise low/normal mode switch.
    """
    if sequence_data is None:
        return None
    required = (
        "l_hip_T",
        "l_knee_T",
        "l_foot_T",
        "r_hip_T",
        "r_knee_T",
        "r_foot_T",
    )
    if any(sequence_data.get(key, None) is None for key in required):
        return None
    tracks = {
        key: np.asarray(sequence_data[key], dtype=float)
        for key in required
    }
    if any(
        arr.ndim != 3 or arr.shape[1:] != (4, 4)
        for arr in tracks.values()
    ):
        return None
    T = min(len(arr) for arr in tracks.values())
    if T <= 0:
        return None
    bilateral_flex = np.zeros((T,), dtype=float)
    for frame_idx in range(T):
        side_flex = []
        for side in ("l", "r"):
            flex = _knee_flexion_from_points(
                tracks[f"{side}_hip_T"][frame_idx, :3, 3],
                tracks[f"{side}_knee_T"][frame_idx, :3, 3],
                tracks[f"{side}_foot_T"][frame_idx, :3, 3],
            )
            side_flex.append(0.0 if flex is None else float(flex))
        bilateral_flex[frame_idx] = min(side_flex)
    alpha = np.clip(
        (bilateral_flex - np.deg2rad(35.0))
        / np.deg2rad(30.0),
        0.0,
        1.0,
    )
    return alpha * alpha * (3.0 - 2.0 * alpha)


def _infer_toe_support_weight_sequence(
    sequence_data: dict | None,
    foot_geometries: dict,
) -> dict[str, np.ndarray | None]:
    """Infer settled toe-anchor support independently of ankle/heel motion."""
    out: dict[str, np.ndarray | None] = {"l": None, "r": None}
    if sequence_data is None:
        return out

    tracks = {}
    contact_positions = []
    for side in ("l", "r"):
        foot = sequence_data.get(f"{side}_foot_T", None)
        toe_base = sequence_data.get(f"{side}_toe_base_T", None)
        toe_tip = sequence_data.get(f"{side}_toe_tip_T", None)
        if foot is None or toe_base is None or toe_tip is None:
            continue
        foot_arr = np.asarray(foot, dtype=float)
        toe_base_arr = np.asarray(toe_base, dtype=float)
        toe_tip_arr = np.asarray(toe_tip, dtype=float)
        if any(
            arr.ndim != 3 or arr.shape[1:] != (4, 4)
            for arr in (foot_arr, toe_base_arr, toe_tip_arr)
        ):
            continue
        T = min(len(foot_arr), len(toe_base_arr), len(toe_tip_arr))
        if T <= 0:
            continue
        heading_seq = sequence_data.get(f"{side}_foot_heading_rad", None)
        heading_arr = (
            None
            if heading_seq is None
            else np.asarray(heading_seq, dtype=float).reshape(-1)
        )
        contact_poses = [
            _foot_contact_transform_from_markers(
                foot_arr[idx],
                toe_base_arr[idx],
                toe_tip_arr[idx],
                foot_geometries[side],
                heading_rad=_sequence_baseline_value(heading_arr, idx),
            )
            for idx in range(T)
        ]
        contact_pos = np.asarray(
            [pose[:3, 3] for pose in contact_poses],
            dtype=float,
        )
        contact_yaw = np.unwrap(np.asarray(
            [
                np.arctan2(pose[1, 0], pose[0, 0])
                for pose in contact_poses
            ],
            dtype=float,
        ))
        tracks[side] = (contact_pos, contact_yaw)
        contact_positions.append(contact_pos)

    if not contact_positions:
        return out
    dt = float(sequence_data.get("dt", 1.0 / 30.0))
    source_dataset_raw = np.asarray(sequence_data.get("source_dataset", ""), dtype=object).reshape(-1)
    require_stationary_elevated_support = bool(source_dataset_raw.size and str(source_dataset_raw[0]).strip().upper() == "LAFAN1")
    floor_z = float(
        _infer_floor_z_from_contact_tracks(*contact_positions, dt=dt)
    )
    for side, (contact_pos, contact_yaw) in tracks.items():
        support_floor_z = _infer_support_floor_z_sequence(
            contact_pos,
            contact_yaw,
            floor_z,
            dt,
        )
        # A toe anchor can remain loaded while the ankle rotates above it.
        # Therefore support evidence is inferred from the toe/contact track
        # itself, not from the ankle-height track that toe-pivot will modify.
        state = _foot_sequence_state(
            contact_pos,
            contact_yaw,
            floor_z,
            lift_pos=contact_pos,
            dt=dt,
            support_floor_z=support_floor_z,
            require_stationary_elevated_support=require_stationary_elevated_support,
        )
        out[side] = np.asarray(state["settle_w"], dtype=float)
    return out


def _supported_low_posture_weight(
    low_posture_weight: np.ndarray | None,
    foot_support: dict | None,
    toe_support_weight: dict[str, np.ndarray | None],
    dt: float,
) -> np.ndarray | None:
    """Keep ordinary low-pose remapping only inside a persistent bilateral foot chain."""
    if low_posture_weight is None:
        return None
    low = np.asarray(low_posture_weight, dtype=float).reshape(-1)
    stable_sides = []
    for side in ("l", "r"):
        stable = np.zeros_like(low)
        has_support_evidence = False
        for values in (
            None if foot_support is None else foot_support.get(f"{side}_settle"),
            toe_support_weight.get(side, None),
        ):
            if values is None:
                continue
            arr = np.asarray(values, dtype=float).reshape(-1)
            count = min(stable.shape[0], arr.shape[0])
            if count <= 0:
                continue
            stable[:count] = np.maximum(
                stable[:count],
                np.clip(arr[:count], 0.0, 1.0),
            )
            has_support_evidence = True
        if not has_support_evidence:
            return np.zeros_like(low)
        stable_sides.append(stable)
    bilateral_chain = np.minimum(stable_sides[0], stable_sides[1])
    frame_dt = float(dt)
    if not np.isfinite(frame_dt) or frame_dt <= 0.0:
        raise ValueError("Low-posture support inference requires a positive finite dt")
    persistence_frames = max(1, int(np.ceil(0.12 / frame_dt)))
    if persistence_frames > 1:
        persistent_chain = np.zeros_like(bilateral_chain)
        left_extent = (persistence_frames - 1) // 2
        right_extent = persistence_frames // 2
        for frame_idx in range(bilateral_chain.shape[0]):
            start = max(0, frame_idx - left_extent)
            end = min(bilateral_chain.shape[0], frame_idx + right_extent + 1)
            persistent_chain[frame_idx] = float(np.min(bilateral_chain[start:end]))
        bilateral_chain = persistent_chain
    return np.clip(low * bilateral_chain, 0.0, 1.0)


def _support_validated_low_posture_weight(
    low_posture_weight: np.ndarray | None,
    supported_low_posture_weight: np.ndarray | None,
) -> np.ndarray | None:
    """Retain established low-pose confidence until the source posture exits."""
    if low_posture_weight is None:
        return None
    low = np.asarray(low_posture_weight, dtype=float).reshape(-1)
    supported = np.zeros_like(low)
    if supported_low_posture_weight is not None:
        values = np.asarray(
            supported_low_posture_weight,
            dtype=float,
        ).reshape(-1)
        count = min(low.shape[0], values.shape[0])
        supported[:count] = np.clip(values[:count], 0.0, 1.0)

    out = np.zeros_like(low)
    established_confidence = 0.0
    for frame_idx in range(low.shape[0]):
        posture_w = float(low[frame_idx])
        if not np.isfinite(posture_w) or posture_w <= 0.0:
            established_confidence = 0.0
            continue
        frame_confidence = float(np.clip(
            supported[frame_idx] / posture_w,
            0.0,
            1.0,
        ))
        established_confidence = max(
            established_confidence,
            frame_confidence,
        )
        out[frame_idx] = posture_w * established_confidence
    return np.clip(out, 0.0, 1.0)


def _infer_low_pose_foot_clearance_baselines(
    sequence_data: dict | None,
    toe_support_weight: dict[str, np.ndarray | None],
) -> dict[str, float | None]:
    """Infer flat-foot clearance only from physically supported toe anchors."""
    out: dict[str, float | None] = {"l": None, "r": None}
    if sequence_data is None:
        return out
    for side in ("l", "r"):
        foot = sequence_data.get(f"{side}_foot_T", None)
        toe_base = sequence_data.get(f"{side}_toe_base_T", None)
        toe_tip = sequence_data.get(f"{side}_toe_tip_T", None)
        support = toe_support_weight.get(side, None)
        if (
            foot is None
            or toe_base is None
            or toe_tip is None
            or support is None
        ):
            continue
        foot_arr = np.asarray(foot, dtype=float)
        toe_base_arr = np.asarray(toe_base, dtype=float)
        toe_tip_arr = np.asarray(toe_tip, dtype=float)
        support_arr = np.asarray(support, dtype=float).reshape(-1)
        if any(
            arr.ndim != 3 or arr.shape[1:] != (4, 4)
            for arr in (foot_arr, toe_base_arr, toe_tip_arr)
        ):
            continue
        T = min(
            len(foot_arr),
            len(toe_base_arr),
            len(toe_tip_arr),
            support_arr.shape[0],
        )
        if T <= 0:
            continue
        clearance = (
            foot_arr[:T, 2, 3]
            - np.minimum(
                toe_base_arr[:T, 2, 3],
                toe_tip_arr[:T, 2, 3],
            )
        )
        valid = (
            np.isfinite(clearance)
            & np.isfinite(support_arr[:T])
            & (support_arr[:T] >= 0.5)
            # A horizontal support can produce a toe pivot only when the ankle
            # is above the supported toe. Supine/in-air foot orientations must
            # not define the flat-foot reference.
            & (clearance > 0.0)
        )
        candidates = clearance[valid]
        if candidates.size < 5:
            continue
        out[side] = float(np.percentile(candidates, 5.0))
    return out


def _infer_toe_pivot_weight_sequence(
    sequence_data: dict | None,
    supported_low_posture_weight: np.ndarray | None,
    clearance_baseline: dict[str, float | None],
    foot_geometries: dict,
    root_trans: float,
) -> dict[str, np.ndarray | None]:
    """Map heel rise only in a settled bilateral low-pose foot chain."""
    out: dict[str, np.ndarray | None] = {"l": None, "r": None}
    if sequence_data is None or supported_low_posture_weight is None:
        return out
    low_arr = np.asarray(supported_low_posture_weight, dtype=float).reshape(-1)
    for side in ("l", "r"):
        foot = sequence_data.get(f"{side}_foot_T", None)
        toe_base = sequence_data.get(f"{side}_toe_base_T", None)
        toe_tip = sequence_data.get(f"{side}_toe_tip_T", None)
        baseline = clearance_baseline.get(side, None)
        if (
            foot is None
            or toe_base is None
            or toe_tip is None
            or baseline is None
        ):
            continue
        foot_arr = np.asarray(foot, dtype=float)
        toe_base_arr = np.asarray(toe_base, dtype=float)
        toe_tip_arr = np.asarray(toe_tip, dtype=float)
        T = min(
            len(foot_arr),
            len(toe_base_arr),
            len(toe_tip_arr),
            low_arr.shape[0],
        )
        if T <= 0:
            continue
        clearance = (
            foot_arr[:T, 2, 3]
            - np.minimum(
                toe_base_arr[:T, 2, 3],
                toe_tip_arr[:T, 2, 3],
            )
        )
        toe_local = np.asarray(foot_geometries[side].toe, dtype=float)
        toe_x = float(toe_local[0])
        toe_z = float(toe_local[2])
        peak_angle = float(np.clip(
            np.arctan2(max(toe_x, 0.0), max(-toe_z, 1e-9)),
            0.0,
            0.5 * np.pi,
        ))
        attainable_lift = max(
            float(
                toe_x * np.sin(peak_angle)
                + toe_z * (1.0 - np.cos(peak_angle))
            ),
            0.0,
        )
        if attainable_lift <= 1e-9:
            continue
        desired_lift = float(root_trans) * np.clip(
            clearance - float(baseline),
            0.0,
            None,
        )
        rise_w = np.clip(desired_lift / attainable_lift, 0.0, 1.0)
        rise_w = rise_w * rise_w * (3.0 - 2.0 * rise_w)
        out[side] = np.clip(
            low_arr[:T] * rise_w,
            0.0,
            1.0,
        )
    return out


def _remove_knee_abduction_component(
    knee_delta_world: np.ndarray,
    pelvis_R: np.ndarray,
    neutral_lateral: float = 0.0,
) -> np.ndarray:
    delta = np.asarray(knee_delta_world, dtype=float).reshape(3)
    R = _project_so3(np.asarray(pelvis_R, dtype=float))
    lat_axis = np.asarray(R[:, 1], dtype=float)
    lateral = float(np.dot(delta, lat_axis))
    return delta + (float(neutral_lateral) - lateral) * lat_axis


def _infer_body_axis_map(sequence_data: dict | None) -> tuple[np.ndarray, dict]:
    """Infer Mixamo-body -> optimizer-body axis remap from sequence geometry.

    We score signed permutations of the raw pelvis local basis against
    data-derived semantics:
      - forward: shoulder / hip line derived facing in the horizontal plane
      - left: left-minus-right shoulder / hip line
      - up: world +Z

    The optimizer expects x=forward, y=left, z=up.
    """
    default_map = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    report = {"chosen_kind": "default", "best_mean_deg": None, "frames_used": 0}
    if sequence_data is None:
        report["reason"] = "no_sequence_data"
        return default_map, report

    pelvis_seq = sequence_data.get("pelvis_T", None)
    if pelvis_seq is None or len(pelvis_seq) == 0:
        report["reason"] = "no_pelvis_seq"
        return default_map, report

    l_sh_seq = sequence_data.get("l_shoulder_T", None)
    r_sh_seq = sequence_data.get("r_shoulder_T", None)
    l_hip_seq = sequence_data.get("l_hip_T", None)
    r_hip_seq = sequence_data.get("r_hip_T", None)

    frame_targets: list[tuple[int, np.ndarray, np.ndarray]] = []
    T = int(len(pelvis_seq))
    for t in range(T):
        lateral_candidates = []
        if l_sh_seq is not None and r_sh_seq is not None:
            lat = _normalize_xy(np.asarray(l_sh_seq[t][:3, 3], dtype=float) - np.asarray(r_sh_seq[t][:3, 3], dtype=float))
            if lat is not None:
                lateral_candidates.append(lat)
        if l_hip_seq is not None and r_hip_seq is not None:
            lat = _normalize_xy(np.asarray(l_hip_seq[t][:3, 3], dtype=float) - np.asarray(r_hip_seq[t][:3, 3], dtype=float))
            if lat is not None:
                lateral_candidates.append(lat)
        if not lateral_candidates:
            continue
        lateral = _normalize_xy(np.mean(np.stack(lateral_candidates, axis=0), axis=0))
        if lateral is None:
            continue
        forward = _normalize_xy(np.array([lateral[1], -lateral[0], 0.0], dtype=float))
        if forward is None:
            continue
        frame_targets.append((t, forward, lateral))

    report["frames_used"] = len(frame_targets)
    if len(frame_targets) < 5:
        report["reason"] = "insufficient_body_frames"
        return default_map, report

    up_world = np.array([0.0, 0.0, 1.0], dtype=float)
    best_map = default_map
    best_err = float("inf")
    for axis_map in _signed_permutation_rotations():
        errs = []
        for t, fwd_tgt, lat_tgt in frame_targets:
            R_pel = _project_so3(np.asarray(pelvis_seq[t][:3, :3], dtype=float))
            R_body = _project_so3(R_pel @ axis_map)
            fwd_err = _angle_deg_between(_normalize_xy(R_body[:, 0]), fwd_tgt)
            lat_err = _angle_deg_between(_normalize_xy(R_body[:, 1]), lat_tgt)
            up_err = _angle_deg_between(R_body[:, 2], up_world)
            if fwd_err is None or lat_err is None or up_err is None:
                continue
            errs.append(0.35 * fwd_err + 0.25 * lat_err + 0.40 * up_err)
        if not errs:
            continue
        mean_err = float(np.mean(errs))
        if mean_err < best_err:
            best_err = mean_err
            best_map = np.asarray(axis_map, dtype=float).copy()

    report["chosen_kind"] = "signed_permutation"
    report["best_mean_deg"] = None if not np.isfinite(best_err) else float(best_err)
    return best_map, report


def _remap_body_transform(T: np.ndarray, axis_map: np.ndarray) -> np.ndarray:
    out = np.array(T, dtype=float, copy=True)
    out[:3, :3] = _project_so3(out[:3, :3] @ np.asarray(axis_map, dtype=float))
    return out


_FOOT_AXIS_MAP = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=float,
)

_LAFAN1_FOOT_AXIS_MAP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=float,
)


def _remap_foot_transform(T: np.ndarray, axis_map: np.ndarray = _FOOT_AXIS_MAP) -> np.ndarray:
    out = np.array(T, dtype=float, copy=True)
    out[:3, :3] = _project_so3(out[:3, :3] @ np.asarray(axis_map, dtype=float))
    return out


def _scale_pose_world_translation(T: np.ndarray, scale: float) -> np.ndarray:
    out = np.asarray(T, dtype=float).copy()
    out[:3, 3] *= float(scale)
    return out


def _scale_pose_track_world_translation(track: np.ndarray, scale: float) -> np.ndarray:
    out = np.asarray(track, dtype=float).copy()
    if out.ndim != 3 or out.shape[1:] != (4, 4):
        raise ValueError("Pose-track world scaling requires an (T,4,4) trajectory")
    out[:, :3, 3] *= float(scale)
    return out


def _foot_target_transform(
    foot_T: np.ndarray,
    toe_base_T: np.ndarray | None,
    toe_tip_T: np.ndarray | None,
    geometry,
    root_trans: float,
    *,
    heading_rad: float | None,
    toe_pivot_weight: float,
    source_clearance_baseline: float | None,
    source_axis_map: np.ndarray,
    world_translation_scale: float,
) -> np.ndarray:
    return _foot_swing_transform_from_markers(_scale_pose_world_translation(foot_T, world_translation_scale), None if toe_base_T is None else _scale_pose_world_translation(toe_base_T, world_translation_scale), None if toe_tip_T is None else _scale_pose_world_translation(toe_tip_T, world_translation_scale), geometry, root_trans, heading_rad=heading_rad, toe_pivot_weight=toe_pivot_weight, source_clearance_baseline=source_clearance_baseline, source_axis_map=source_axis_map)


def _pose_or_none(value) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=float)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        return None
    return arr


def _finite_heading_or_none(value) -> float | None:
    if value is None:
        return None
    try:
        heading = float(np.asarray(value, dtype=float).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return None
    return heading if np.isfinite(heading) else None


def _lafan1_official_toe_contact_point(toe_base_T: np.ndarray, foot_heading_rad: float, geometry, world_translation_scale: float) -> np.ndarray:
    toe_base = _pose_or_none(_scale_pose_world_translation(toe_base_T, world_translation_scale))
    heading = _finite_heading_or_none(foot_heading_rad)
    if toe_base is None or heading is None:
        raise ValueError("LAFAN1 hard contact point requires a finite ToeBase pose and source foot heading")
    c, s = float(np.cos(heading)), float(np.sin(heading))
    heading_rotation = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return np.asarray(toe_base[:3, 3], dtype=float) + heading_rotation @ (np.asarray(G1_OFFICIAL_TOE_POINT_LOCAL_M, dtype=float) - np.asarray(geometry.toe, dtype=float))


def _foot_contact_transform_from_markers(
    foot_T: np.ndarray,
    toe_base_T: np.ndarray | None,
    toe_tip_T: np.ndarray | None,
    geometry,
    heading_rad: float | None = None,
    world_translation_scale: float = 1.0,
) -> np.ndarray:
    foot_raw = _pose_or_none(_scale_pose_world_translation(foot_T, world_translation_scale))
    if foot_raw is None:
        raise ValueError("foot_T must be a finite 4x4 pose")
    fallback = _remap_foot_transform(foot_raw)
    toe_base_pose = _pose_or_none(None if toe_base_T is None else _scale_pose_world_translation(toe_base_T, world_translation_scale))
    toe_tip_pose = _pose_or_none(None if toe_tip_T is None else _scale_pose_world_translation(toe_tip_T, world_translation_scale))
    toe_markers = [pose for pose in (toe_base_pose, toe_tip_pose) if pose is not None]
    if not toe_markers:
        return fallback

    p_foot = np.asarray(foot_raw[:3, 3], dtype=float)
    toe_points = [np.asarray(pose[:3, 3], dtype=float) for pose in toe_markers]
    if toe_base_pose is not None and toe_tip_pose is not None:
        toe_base_world = np.asarray(toe_base_pose[:3, 3], dtype=float)
        p_toe = np.asarray(toe_tip_pose[:3, 3], dtype=float)
        fwd_xy = np.asarray(p_toe[:2] - toe_base_world[:2], dtype=float)
    else:
        p_toe = max(toe_points, key=lambda point: float(np.linalg.norm(point[:2] - p_foot[:2])))
        fwd_xy = np.asarray(p_toe[:2] - p_foot[:2], dtype=float)
    heading = _finite_heading_or_none(heading_rad)
    if heading is None:
        nf = float(np.linalg.norm(fwd_xy))
        if nf < 1e-6:
            return fallback
        fwd = np.asarray(
            [fwd_xy[0] / nf, fwd_xy[1] / nf, 0.0],
            dtype=float,
        )
    else:
        fwd = np.asarray(
            [np.cos(heading), np.sin(heading), 0.0],
            dtype=float,
        )
    lat = np.asarray([-fwd[1], fwd[0], 0.0], dtype=float)
    up = np.asarray([0.0, 0.0, 1.0], dtype=float)
    R = _project_so3(np.column_stack([fwd, lat, up]))

    contact_z = float(min(point[2] for point in toe_points))
    heel_world = np.asarray([p_foot[0], p_foot[1], contact_z], dtype=float)
    toe_world = np.asarray([p_toe[0], p_toe[1], contact_z], dtype=float)
    sole_center = np.asarray(geometry.sole_center, dtype=float)
    p_from_heel = heel_world - R @ (np.asarray(geometry.heel, dtype=float) - sole_center)
    p_from_toe = toe_world - R @ (np.asarray(geometry.toe, dtype=float) - sole_center)

    out = np.array(fallback, dtype=float, copy=True)
    out[:3, :3] = R
    out[:3, 3] = 0.5 * (p_from_heel + p_from_toe)
    out[2, 3] = contact_z
    return out


def _foot_swing_transform_from_markers(
    foot_T: np.ndarray,
    toe_base_T: np.ndarray | None,
    toe_tip_T: np.ndarray | None,
    geometry,
    root_trans: float,
    heading_rad: float | None = None,
    toe_pivot_weight: float = 0.0,
    source_clearance_baseline: float | None = None,
    source_axis_map: np.ndarray = _FOOT_AXIS_MAP,
    preserve_source_rotation: bool = False,
) -> np.ndarray:
    foot_raw = _pose_or_none(foot_T)
    if foot_raw is None:
        raise ValueError("foot_T must be a finite 4x4 pose")
    fallback = _remap_foot_transform(foot_raw, source_axis_map)
    toe_base_pose = _pose_or_none(toe_base_T)
    toe_tip_pose = _pose_or_none(toe_tip_T)
    toe_markers = [pose for pose in (toe_base_pose, toe_tip_pose) if pose is not None]
    if not toe_markers:
        return fallback

    foot_world = np.asarray(foot_raw[:3, 3], dtype=float)
    toe_points = [np.asarray(pose[:3, 3], dtype=float) for pose in toe_markers]
    if toe_base_pose is not None and toe_tip_pose is not None:
        toe_base_world = np.asarray(toe_base_pose[:3, 3], dtype=float)
        toe_world = np.asarray(toe_tip_pose[:3, 3], dtype=float)
        x_axis = np.asarray(toe_world - toe_base_world, dtype=float)
    else:
        toe_world = max(toe_points, key=lambda point: float(np.linalg.norm(point[:2] - foot_world[:2])))
        x_axis = np.asarray(toe_world - foot_world, dtype=float)
    if preserve_source_rotation:
        R = np.asarray(fallback[:3, :3], dtype=float)
    else:
        nx = float(np.linalg.norm(x_axis))
        if nx < 1e-6:
            return fallback
        x_axis /= nx
        heading = _finite_heading_or_none(heading_rad)
        if heading is None:
            x_xy = x_axis.copy()
            x_xy[2] = 0.0
            nxy = float(np.linalg.norm(x_xy))
            if nxy < 1e-6:
                return fallback
            x_xy /= nxy
            y_axis = np.asarray([-x_xy[1], x_xy[0], 0.0], dtype=float)
        else:
            horizontal = float(np.linalg.norm(x_axis[:2]))
            x_axis = np.asarray([horizontal * np.cos(heading), horizontal * np.sin(heading), x_axis[2]], dtype=float)
            x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
            y_axis = np.asarray([-np.sin(heading), np.cos(heading), 0.0], dtype=float)
        y_axis = y_axis - float(np.dot(y_axis, x_axis)) * x_axis
        ny = float(np.linalg.norm(y_axis))
        if ny < 1e-6:
            return fallback
        y_axis /= ny
        z_axis = np.cross(x_axis, y_axis)
        nz = float(np.linalg.norm(z_axis))
        if nz < 1e-6:
            return fallback
        z_axis /= nz
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= max(float(np.linalg.norm(y_axis)), 1e-9)
        R = _project_so3(np.column_stack([x_axis, y_axis, z_axis]))

    out = np.array(fallback, dtype=float, copy=True)
    out[:3, :3] = R
    out[:3, 3] = toe_world - R @ np.asarray(geometry.toe, dtype=float)
    contact_z = float(min(point[2] for point in toe_points))

    pivot_w = float(np.clip(toe_pivot_weight, 0.0, 1.0))
    if pivot_w <= 1e-12 or source_clearance_baseline is None:
        return out
    try:
        clearance_baseline = float(source_clearance_baseline)
    except (TypeError, ValueError):
        return out
    if not np.isfinite(clearance_baseline):
        return out

    # In a deep crouch the ankle marker can rise while the toe stays planted.
    # That is a toe pivot, not a translating flat foot.  Map the source
    # ankle-to-toe clearance change onto the robot rigid foot while keeping the
    # robot toe at the dataset contact anchor.
    source_clearance = float(
        foot_world[2] - min(point[2] for point in toe_points)
    )
    desired_origin_lift = float(
        float(root_trans) * max(source_clearance - clearance_baseline, 0.0)
    )
    toe_local = np.asarray(geometry.toe, dtype=float)

    toe_x = float(toe_local[0])
    toe_z = float(toe_local[2])
    peak_angle = float(np.clip(
        np.arctan2(max(toe_x, 0.0), max(-toe_z, 1e-9)),
        0.0,
        0.5 * np.pi,
    ))

    def _origin_lift_at(angle: float) -> float:
        return float(
            toe_x * np.sin(angle)
            + toe_z * (1.0 - np.cos(angle))
        )

    attainable_lift = max(_origin_lift_at(peak_angle), 0.0)
    requested_lift = min(desired_origin_lift, attainable_lift)
    lo = 0.0
    hi = peak_angle
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if _origin_lift_at(mid) < requested_lift:
            lo = mid
        else:
            hi = mid
    pivot_angle = 0.5 * (lo + hi)
    c = float(np.cos(pivot_angle))
    s = float(np.sin(pivot_angle))
    pitch_R = np.asarray(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=float,
    )
    base_R = np.asarray(out[:3, :3], dtype=float)
    base_origin = np.asarray(out[:3, 3], dtype=float)
    base_toe_world = base_origin + base_R @ toe_local
    pivot_toe_world = base_toe_world.copy()
    # Only the measured heel-rise component may move the mapped toe toward
    # the support surface. This makes zero heel rise exactly identical to the
    # original foot target, independent of foot-frame origin conventions.
    pivot_toe_world[2] -= min(
        max(float(base_toe_world[2] - contact_z), 0.0),
        requested_lift,
    )
    pivot_R = _project_so3(base_R @ pitch_R)
    blended_R = _interpolate_rotation(base_R, pivot_R, pivot_w)
    blended_toe_world = (
        (1.0 - pivot_w) * base_toe_world
        + pivot_w * pivot_toe_world
    )
    out[:3, :3] = blended_R
    out[:3, 3] = blended_toe_world - blended_R @ toe_local
    return out


def _sequence_baseline_value(values: np.ndarray | None, idx: int | None) -> float | None:
    if values is None or idx is None:
        return None
    arr = np.asarray(values, dtype=float).reshape(-1)
    idx = int(idx)
    if idx < 0 or idx >= arr.shape[0]:
        return None
    value = float(arr[idx])
    return value if np.isfinite(value) else None


def _sequence_position_track(value) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 3 and arr.shape[1:] == (4, 4):
        return np.asarray(arr[:, :3, 3], dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return np.asarray(arr, dtype=float)
    return None


def sequence_median_anatomical_leg_length(sequence_data: dict) -> float:
    """Return the exact source leg length used by the BodyScaler root scale."""
    lengths = []
    pelvis = _sequence_position_track(sequence_data.get("pelvis_T", None))
    for side in ("l", "r"):
        hip = _sequence_position_track(sequence_data.get(f"{side}_hip_T", None))
        knee = _sequence_position_track(sequence_data.get(f"{side}_knee_T", None))
        foot = _sequence_position_track(sequence_data.get(f"{side}_foot_T", None))
        if pelvis is None or hip is None or knee is None or foot is None:
            raise ValueError(
                "BodyScaler requires pelvis/hip/knee/foot tracks to infer root_trans"
            )
        frame_count = min(
            pelvis.shape[0],
            hip.shape[0],
            knee.shape[0],
            foot.shape[0],
        )
        if frame_count <= 0:
            continue
        side_lengths = (
            np.linalg.norm(pelvis[:frame_count] - hip[:frame_count], axis=1)
            + np.linalg.norm(hip[:frame_count] - knee[:frame_count], axis=1)
            + np.linalg.norm(knee[:frame_count] - foot[:frame_count], axis=1)
        )
        valid = np.isfinite(side_lengths) & (side_lengths > 1e-8)
        lengths.extend(side_lengths[valid].tolist())
    if not lengths:
        raise ValueError("BodyScaler could not infer a finite anatomical leg length")
    return float(np.median(np.asarray(lengths, dtype=float)))


def robot_anatomical_leg_length(model, data, semantics) -> float:
    """Return the neutral robot leg length used by the BodyScaler root scale."""
    q_neutral = pin.neutral(model)
    pin.forwardKinematics(model, data, q_neutral)
    pin.updateFramePlacements(model, data)

    def _frame_distance(frame_key_a: str, frame_key_b: str) -> float:
        id_a = model.getFrameId(semantics.require_frame(frame_key_a))
        id_b = model.getFrameId(semantics.require_frame(frame_key_b))
        if id_a == model.nframes or id_b == model.nframes:
            raise ValueError(
                "BodyScaler cannot find robot frames "
                f"{frame_key_a!r}, {frame_key_b!r}"
            )
        return float(
            np.linalg.norm(
                data.oMf[id_a].translation
                - data.oMf[id_b].translation
            )
        )

    return float(
        np.mean(
            [
                _frame_distance("pelvis", f"{side}_hip")
                + _frame_distance(f"{side}_hip", f"{side}_knee")
                + _frame_distance(f"{side}_knee", f"{side}_foot")
                for side in ("l", "r")
            ]
        )
    )


class ReferenceTargetBuilder:
    """Map reconstructed dataset targets into the robot macro world."""

    _WRIST_SOURCE_ENDPOINT_CONTRACT = {
        'HUMOTO': 'tracked_hand',
        'OMOMO': 'tracked_hand',
        'GRAB': 'tracked_hand',
        'LAFAN1': 'fixed_hand_mount_parent',
    }

    # Wrist frames are dataset conventions. Production paths therefore use
    # explicit, dataset-owned maps instead of diagnosing them per sequence.
    _HUMOTO_WRIST_AXIS_MAP = {
        'l': np.array([[0.0, 0.0, -1.0],
                       [0.0, -1.0, 0.0],
                       [-1.0, 0.0, 0.0]], dtype=float),
        'r': np.array([[0.0, 0.0, -1.0],
                       [0.0, -1.0, 0.0],
                       [-1.0, 0.0, 0.0]], dtype=float),
    }
    _OMOMO_WRIST_AXIS_MAP = {
        'l': np.eye(3, dtype=float),
        'r': np.eye(3, dtype=float),
    }
    _GRAB_WRIST_AXIS_MAP = {
        'l': np.array([[0.0, -1.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0]], dtype=float),
        'r': np.array([[0.0, 1.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [0.0, 0.0, -1.0]], dtype=float),
    }
    _HUMOTO_BODY_AXIS_MAP = np.array(
        [[0.0, 1.0, 0.0],
         [0.0, 0.0, 1.0],
         [1.0, 0.0, 0.0]],
        dtype=float,
    )
    _LAFAN1_WRIST_AXIS_MAP = {
        'l': np.array([[1.0, 0.0, 0.0],
                       [0.0, 0.0, -1.0],
                       [0.0, 1.0, 0.0]], dtype=float),
        'r': np.array([[1.0, 0.0, 0.0],
                       [0.0, 0.0, -1.0],
                       [0.0, 1.0, 0.0]], dtype=float),
    }
    _LAFAN1_BODY_AXIS_MAP = np.array(
        [[0.0, 0.0, 1.0],
         [1.0, 0.0, 0.0],
         [0.0, 1.0, 0.0]],
        dtype=float,
    )

    @classmethod
    def dedicated_wrist_axis_map(cls, dataset: str):
        dataset_key = str(dataset).strip().lower()
        dataset_maps = {
            'humoto': cls._HUMOTO_WRIST_AXIS_MAP,
            'omomo': cls._OMOMO_WRIST_AXIS_MAP,
            'grab': cls._GRAB_WRIST_AXIS_MAP,
            'lafan1': cls._LAFAN1_WRIST_AXIS_MAP,
        }
        if dataset_key not in dataset_maps:
            raise ValueError(
                f"No dedicated wrist axis map is defined for dataset '{dataset}'."
            )
        maps = {
            side: np.asarray(matrix, dtype=float).copy()
            for side, matrix in dataset_maps[dataset_key].items()
        }
        return maps

    @classmethod
    def dedicated_body_axis_map(cls, dataset: str) -> np.ndarray:
        dataset_key = str(dataset).strip().lower()
        dataset_maps = {'humoto': cls._HUMOTO_BODY_AXIS_MAP, 'lafan1': cls._LAFAN1_BODY_AXIS_MAP}
        if dataset_key not in dataset_maps:
            raise ValueError(
                f"No dedicated body axis map is defined for dataset '{dataset}'."
            )
        return np.asarray(dataset_maps[dataset_key], dtype=float).copy()

    def __init__(self, urdf_path: str, wrist_axis_map: dict | None = None,
                 sequence_data: dict | None = None, reference_sequence_data: dict | None = None,
                 source_foot_state_sequence_data: dict | None = None,
                 robot_body_contact_geometry: tuple[dict, ...] = (),
                 body_axis_map: np.ndarray | None = None):
        self.model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        self.semantics = load_robot_semantics(urdf_path, model=self.model)
        self.robot_body_contact_geometry = tuple(
            robot_body_contact_geometry or ()
        )
        source_dataset = "" if sequence_data is None else sequence_data.get("source_dataset", "")
        self.source_dataset = str(np.asarray(source_dataset, dtype=object).reshape(-1)[0]).strip().upper() if np.asarray(source_dataset, dtype=object).size else ""
        self.foot_geometries = infer_robot_foot_geometries(
            urdf_path,
            model=self.model,
            semantics=self.semantics,
        )
        sequence_ref = reference_sequence_data if reference_sequence_data is not None else sequence_data
        if source_foot_state_sequence_data is None:
            raise ValueError("BodyScaler requires explicit source_foot_state_sequence_data")
        self.source_foot_state_targets = build_source_foot_state_targets(source_foot_state_sequence_data)
        if sequence_ref is None or len(self.source_foot_state_targets) != len(np.asarray(sequence_ref.get("pelvis_T"), dtype=float)):
            raise ValueError("BodyScaler source foot-state trajectory must align with the reference sequence")
        if body_axis_map is None and self.source_dataset == 'HUMOTO':
            self.body_axis_map = self.dedicated_body_axis_map('humoto')
            self.body_axis_report = {"chosen_kind": "dataset_fixed"}
        elif body_axis_map is None:
            self.body_axis_map, self.body_axis_report = _infer_body_axis_map(
                sequence_ref
            )
        else:
            explicit_body_axis_map = np.asarray(body_axis_map, dtype=float)
            if explicit_body_axis_map.shape != (3, 3):
                raise ValueError(
                    "BodyScaler body_axis_map must have shape (3, 3)"
                )
            if (
                not np.all(np.isfinite(explicit_body_axis_map))
                or not np.allclose(
                    explicit_body_axis_map.T @ explicit_body_axis_map,
                    np.eye(3),
                    atol=1e-12,
                    rtol=0.0,
                )
                or not np.isclose(
                    np.linalg.det(explicit_body_axis_map),
                    1.0,
                    atol=1e-12,
                    rtol=0.0,
                )
            ):
                raise ValueError(
                    "BodyScaler body_axis_map must be a finite SO(3) matrix"
                )
            self.body_axis_map = explicit_body_axis_map.copy()
            self.body_axis_report = {
                "chosen_kind": "dataset_fixed",
            }
        if wrist_axis_map is None:
            raise ValueError("BodyScaler requires an explicit dataset wrist axis map")
        missing_wrist_sides = [side for side in ('l', 'r') if side not in wrist_axis_map]
        if missing_wrist_sides:
            raise ValueError(f"BodyScaler wrist axis map is missing sides: {missing_wrist_sides}")
        self.wrist_axis_map = {
            side: np.asarray(wrist_axis_map[side], dtype=float).copy()
            for side in ('l', 'r')
        }
        if self.source_dataset not in self._WRIST_SOURCE_ENDPOINT_CONTRACT:
            raise ValueError(f"BodyScaler has no wrist source endpoint contract for dataset {self.source_dataset!r}")
        self.wrist_source_endpoint_contract = self._WRIST_SOURCE_ENDPOINT_CONTRACT[self.source_dataset]
        if self.wrist_source_endpoint_contract == 'fixed_hand_mount_parent':
            parsed_endpoints = {side: _parse_fixed_link_mount(urdf_path, self.semantics.require_frame(f'{side}_hand')) for side in ('l', 'r')}
            self.arm_scale_endpoint_frame = {side: parsed_endpoints[side][0] for side in ('l', 'r')}
            self.arm_endpoint_to_hand = {side: parsed_endpoints[side][1] for side in ('l', 'r')}
        elif self.wrist_source_endpoint_contract == 'tracked_hand':
            self.arm_scale_endpoint_frame = {side: self.semantics.require_frame(f'{side}_hand') for side in ('l', 'r')}
            self.arm_endpoint_to_hand = {side: np.eye(4, dtype=float) for side in ('l', 'r')}
        else:
            raise ValueError(f"Unsupported wrist source endpoint contract {self.wrist_source_endpoint_contract!r}")
        self.arm_hand_to_endpoint = {side: np.linalg.inv(self.arm_endpoint_to_hand[side]) for side in ('l', 'r')}
        for side in ('l', 'r'):
            if self.model.getFrameId(self.arm_scale_endpoint_frame[side]) == self.model.nframes:
                raise ValueError(f"BodyScaler arm scale endpoint frame is missing: {self.arm_scale_endpoint_frame[side]}")
        inertial_palm_proxy_local = {
            'l': _parse_link_inertial_origin(urdf_path, self.semantics.require_frame('l_hand')),
            'r': _parse_link_inertial_origin(urdf_path, self.semantics.require_frame('r_hand')),
        }

        q_neutral = pin.neutral(self.model)
        pin.forwardKinematics(self.model, self.data, q_neutral)
        pin.updateFramePlacements(self.model, self.data)
        self.palm_proxy_local = {
            side: _infer_neutral_palm_proxy_local(
                self.model,
                self.data,
                side,
                inertial_palm_proxy_local[side],
                semantics=self.semantics,
            )
            for side in ('l', 'r')
        }
        articulated_hand_source = self.source_dataset in {'HUMOTO', 'GRAB', 'OMOMO'}
        self.hand_semantic_basis_local = {side: _infer_neutral_hand_semantic_basis_local(self.model, self.data, self.semantics, side) for side in ('l', 'r')} if articulated_hand_source else {}
        self.source_hand_semantic_basis_local = {side: _infer_source_hand_semantic_basis_local(sequence_ref, side) for side in ('l', 'r')} if self.source_dataset in {'HUMOTO', 'GRAB'} else {}
        self.source_robot_hand_origin_trajectory = {side: _infer_source_robot_hand_origin_trajectory(sequence_ref, side, self.source_hand_semantic_basis_local[side], self.hand_semantic_basis_local[side], self.palm_proxy_local[side]) for side in ('l', 'r')} if self.source_dataset in {'HUMOTO', 'GRAB'} else {}
        if self.source_dataset in {'HUMOTO', 'GRAB'}:
            self.wrist_axis_map = {side: _project_so3(self.source_hand_semantic_basis_local[side] @ self.hand_semantic_basis_local[side].T) for side in ('l', 'r')}
        def get_frame_dist(frame_name_a: str, frame_name_b: str) -> float:
            id_a, id_b = self.model.getFrameId(str(frame_name_a)), self.model.getFrameId(str(frame_name_b))
            if id_a == self.model.nframes or id_b == self.model.nframes:
                raise ValueError(f"BodyScaler: cannot find frames in URDF: {frame_name_a}, {frame_name_b}")
            return float(np.linalg.norm(self.data.oMf[id_a].translation - self.data.oMf[id_b].translation))

        robot_leg_length = robot_anatomical_leg_length(
            self.model,
            self.data,
            self.semantics,
        )
        self.robot_arm_segment_lengths = {
            side: {
                'upper': get_frame_dist(self.semantics.require_frame(f'{side}_shoulder'), self.semantics.require_frame(f'{side}_elbow')),
                'forearm': get_frame_dist(self.semantics.require_frame(f'{side}_elbow'), self.arm_scale_endpoint_frame[side]),
            }
            for side in ('l', 'r')
        }


        def _extract_positions(seq_value) -> np.ndarray | None:
            if seq_value is None:
                return None
            arr = np.asarray(seq_value, dtype=float)
            if arr.ndim == 3 and arr.shape[1:] == (4, 4):
                return np.asarray(arr[:, :3, 3], dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 3:
                return np.asarray(arr, dtype=float)
            return None

        def _median_position_track_length(start: np.ndarray, end: np.ndarray, label: str) -> float:
            T = min(start.shape[0], end.shape[0])
            if T <= 0:
                raise ValueError(f"BodyScaler received an empty arm segment track for {label}")
            lengths = np.linalg.norm(end[:T] - start[:T], axis=1)
            valid = np.isfinite(lengths) & (lengths > 1e-8)
            if not np.any(valid):
                raise ValueError(f"BodyScaler received no finite arm segment length for {label}")
            return float(np.median(lengths[valid]))

        def _median_segment_length(start_key: str, end_key: str) -> float:
            if sequence_ref is None:
                raise ValueError("BodyScaler articulated arm scaling requires sequence_data or reference_sequence_data")
            start = _extract_positions(sequence_ref.get(start_key, None))
            end = _extract_positions(sequence_ref.get(end_key, None))
            if start is None or end is None:
                raise ValueError(f"BodyScaler requires sequence positions {start_key} and {end_key} for articulated arm scaling")
            return _median_position_track_length(start, end, f"{start_key} -> {end_key}")

        def _source_forearm_length(side: str) -> float:
            if self.source_dataset not in {'HUMOTO', 'GRAB'}:
                return _median_segment_length(f'{side}_elbow_T', f'{side}_wrist_T')
            elbow = _extract_positions(sequence_ref.get(f'{side}_elbow_T', None))
            if elbow is None:
                raise ValueError(f"BodyScaler requires sequence positions {side}_elbow_T for articulated arm scaling")
            return _median_position_track_length(elbow, self.source_robot_hand_origin_trajectory[side], f"{side}_elbow_T -> semantic robot-hand origin")

        h_leg_length = sequence_median_anatomical_leg_length(sequence_ref)
        self.source_arm_segment_lengths = {
            'l': {
                'upper': _median_segment_length('l_shoulder_T', 'l_elbow_T'),
                'forearm': _source_forearm_length('l'),
            },
            'r': {
                'upper': _median_segment_length('r_shoulder_T', 'r_elbow_T'),
                'forearm': _source_forearm_length('r'),
            },
        }

        self.scales = {
            'root_trans': robot_leg_length / max(h_leg_length, 1e-9),
            **{
                f'{side}_{segment}_scale': self.robot_arm_segment_lengths[side][segment] / self.source_arm_segment_lengths[side][segment]
                for side in ('l', 'r')
                for segment in ('upper', 'forearm')
            },
        }
        scale_contract_raw = "world_anchored" if sequence_ref is None else sequence_ref.get("world_translation_scale_contract", "world_anchored")
        self.world_translation_scale_contract = str(np.asarray(scale_contract_raw, dtype=object).reshape(-1)[0])
        if self.world_translation_scale_contract not in _WORLD_TRANSLATION_SCALE_CONTRACTS:
            raise ValueError(f"Unsupported world translation scale contract {self.world_translation_scale_contract!r}")
        self.world_translation_scale = float(self.scales['root_trans']) if self.world_translation_scale_contract == "robot_only_global_anatomical" else 1.0
        self.adapt_foot_heading_to_robot_leg = self.world_translation_scale_contract == "robot_only_global_anatomical"
        self.preserve_source_leg_geometry = self.source_dataset == 'LAFAN1'

        self.upper_body_robot_local_refs = {
            'torso_rel_pos': None,
            'l_shoulder_rel_pos': None,
            'r_shoulder_rel_pos': None,
        }
        self.robot_leg_geometry = {
            'l': None,
            'r': None,
        }
        self.sequence_foot_support = None
        self.sequence_body_object_contact_pairs = None
        raw_low_posture_weight = _infer_low_posture_weight(
            sequence_ref,
        )
        self.sequence_pose_low_posture_mask = raw_low_posture_weight
        self.sequence_toe_support_weight = _infer_toe_support_weight_sequence(
            sequence_ref,
            self.foot_geometries,
        )
        sequence_dt = float(
            1.0 / 50.0
            if sequence_ref is None
            else sequence_ref.get("dt", 1.0 / 50.0)
        )
        toe_supported_low_posture_weight = _supported_low_posture_weight(
            raw_low_posture_weight,
            None,
            self.sequence_toe_support_weight,
            sequence_dt,
        )
        self.sequence_supported_low_posture_mask = (
            toe_supported_low_posture_weight
        )
        self.sequence_pelvis_low_posture_mask = (
            _support_validated_low_posture_weight(
                raw_low_posture_weight,
                toe_supported_low_posture_weight,
            )
        )
        self.sequence_low_pose_foot_clearance_baseline = (
            _infer_low_pose_foot_clearance_baselines(
                sequence_ref,
                self.sequence_toe_support_weight,
            )
        )
        self.sequence_toe_pivot_weight = _infer_toe_pivot_weight_sequence(
            sequence_ref,
            toe_supported_low_posture_weight,
            self.sequence_low_pose_foot_clearance_baseline,
            self.foot_geometries,
            float(self.scales['root_trans']),
        )
        self.sequence_pelvis_ground_support_mask = None
        self.sequence_pelvis_ground_episode_mask = None
        self.sequence_pelvis_ground_geometry_mask = None
        self.sequence_target_ground_floor_z = None
        self.sequence_pelvis_target_world = None

        pelvis_fid = self.model.getFrameId(self.semantics.require_frame('pelvis'))
        torso_fid = self.model.getFrameId(self.semantics.require_frame('torso'))
        l_shoulder_fid = self.model.getFrameId(self.semantics.require_frame('l_shoulder'))
        r_shoulder_fid = self.model.getFrameId(self.semantics.require_frame('r_shoulder'))
        if (
            pelvis_fid != self.model.nframes
            and torso_fid != self.model.nframes
            and l_shoulder_fid != self.model.nframes
            and r_shoulder_fid != self.model.nframes
        ):
            robot_pelvis_p = self.data.oMf[pelvis_fid].translation.copy()
            robot_pelvis_R = self.data.oMf[pelvis_fid].rotation.copy()
            robot_torso_p = self.data.oMf[torso_fid].translation.copy()
            robot_torso_R = self.data.oMf[torso_fid].rotation.copy()
            robot_l_shoulder_p = self.data.oMf[l_shoulder_fid].translation.copy()
            robot_r_shoulder_p = self.data.oMf[r_shoulder_fid].translation.copy()

            self.upper_body_robot_local_refs['torso_rel_pos'] = (
                robot_pelvis_R.T @ (robot_torso_p - robot_pelvis_p)
            ).astype(float)
            self.upper_body_robot_local_refs['l_shoulder_rel_pos'] = (
                robot_torso_R.T @ (robot_l_shoulder_p - robot_torso_p)
            ).astype(float)
            self.upper_body_robot_local_refs['r_shoulder_rel_pos'] = (
                robot_torso_R.T @ (robot_r_shoulder_p - robot_torso_p)
            ).astype(float)


        for side in ('l', 'r'):
            hip_name = self.semantics.optional_frame(f'{side}_hip')
            knee_name = self.semantics.optional_frame(f'{side}_knee')
            foot_name = self.semantics.optional_frame(f'{side}_foot')
            if hip_name is None or knee_name is None or foot_name is None:
                continue
            hip_fid = self.model.getFrameId(hip_name)
            knee_fid = self.model.getFrameId(knee_name)
            foot_fid = self.model.getFrameId(foot_name)
            if hip_fid == self.model.nframes or knee_fid == self.model.nframes or foot_fid == self.model.nframes:
                continue
            robot_hip_p = self.data.oMf[hip_fid].translation.copy()
            robot_knee_p = self.data.oMf[knee_fid].translation.copy()
            robot_foot_p = self.data.oMf[foot_fid].translation.copy()
            robot_foot_R = self.data.oMf[foot_fid].rotation.copy()
            hip_local = robot_pelvis_R.T @ (robot_hip_p - robot_pelvis_p)
            foot_local = robot_pelvis_R.T @ (robot_foot_p - robot_pelvis_p)
            sole_center = np.asarray(self.foot_geometries[side].sole_center, dtype=float)
            sole_world = robot_foot_p + robot_foot_R @ sole_center
            sole_local = robot_pelvis_R.T @ (sole_world - robot_pelvis_p)
            thigh_len = float(np.linalg.norm(robot_knee_p - robot_hip_p))
            shank_len = float(np.linalg.norm(robot_foot_p - robot_knee_p))
            if thigh_len <= 1e-6 or shank_len <= 1e-6:
                continue
            knee_lateral_rel = float(np.dot(robot_knee_p - robot_hip_p, robot_pelvis_R[:, 1]))
            knee_joint_name = self.semantics.require_joint(f'{side}_knee')
            knee_joint_id = self.model.getJointId(knee_joint_name)
            knee_joint = self.model.joints[knee_joint_id]
            knee_flex_lower = max(
                0.0,
                float(self.model.lowerPositionLimit[knee_joint.idx_q]),
            )
            knee_flex_upper = min(
                np.pi,
                float(self.model.upperPositionLimit[knee_joint.idx_q]),
            )
            self.robot_leg_geometry[side] = {
                'hip_local': np.asarray(hip_local, dtype=float),
                'foot_local': np.asarray(foot_local, dtype=float),
                'sole_local': np.asarray(sole_local, dtype=float),
                'sole_center_local': np.asarray(sole_center, dtype=float),
                'knee_lateral_rel': knee_lateral_rel,
                'knee_flex_lower': knee_flex_lower,
                'knee_flex_upper': knee_flex_upper,
                'thigh_len': thigh_len,
                'shank_len': shank_len,
            }

        support_seq = sequence_ref if sequence_ref is not None else sequence_data
        if support_seq is not None:
            pelvis_seq = support_seq.get('pelvis_T', None)
            l_foot_seq = support_seq.get('l_foot_T', None)
            r_foot_seq = support_seq.get('r_foot_T', None)
            l_toe_base_seq = support_seq.get('l_toe_base_T', None)
            r_toe_base_seq = support_seq.get('r_toe_base_T', None)
            l_toe_tip_seq = support_seq.get('l_toe_tip_T', None)
            r_toe_tip_seq = support_seq.get('r_toe_tip_T', None)
            if pelvis_seq is not None and l_foot_seq is not None and r_foot_seq is not None:
                pelvis_arr = np.asarray(pelvis_seq, dtype=float)
                l_foot_arr = np.asarray(l_foot_seq, dtype=float)
                r_foot_arr = np.asarray(r_foot_seq, dtype=float)
                l_toe_base_arr = None if l_toe_base_seq is None else np.asarray(l_toe_base_seq, dtype=float)
                r_toe_base_arr = None if r_toe_base_seq is None else np.asarray(r_toe_base_seq, dtype=float)
                l_toe_tip_arr = None if l_toe_tip_seq is None else np.asarray(l_toe_tip_seq, dtype=float)
                r_toe_tip_arr = None if r_toe_tip_seq is None else np.asarray(r_toe_tip_seq, dtype=float)
                l_heading_seq = support_seq.get('l_foot_heading_rad', None)
                r_heading_seq = support_seq.get('r_foot_heading_rad', None)
                l_heading_arr = None if l_heading_seq is None else np.asarray(l_heading_seq, dtype=float).reshape(-1)
                r_heading_arr = None if r_heading_seq is None else np.asarray(r_heading_seq, dtype=float).reshape(-1)
                torso_seq = support_seq.get('torso_T', None)
                torso_arr = None if torso_seq is None else np.asarray(torso_seq, dtype=float)
                if (
                    pelvis_arr.ndim == 3 and pelvis_arr.shape[1:] == (4, 4)
                    and l_foot_arr.ndim == 3 and l_foot_arr.shape[1:] == (4, 4)
                    and r_foot_arr.ndim == 3 and r_foot_arr.shape[1:] == (4, 4)
                ):
                    T_support = min(len(pelvis_arr), len(l_foot_arr), len(r_foot_arr))
                    if torso_arr is not None and torso_arr.ndim == 3 and torso_arr.shape[1:] == (4, 4):
                        T_support = min(T_support, len(torso_arr))
                    if T_support > 0:
                        foot_state_targets = []
                        for t_idx in range(T_support):
                            pelvis_ref = _scale_pose_world_translation(_remap_body_transform(np.asarray(pelvis_arr[t_idx], dtype=float), self.body_axis_map), self.world_translation_scale)
                            torso_ref = (
                                pelvis_ref
                                if torso_arr is None
                                else _scale_pose_world_translation(_remap_body_transform(np.asarray(torso_arr[t_idx], dtype=float), self.body_axis_map), self.world_translation_scale)
                            )
                            l_foot_contact = _foot_contact_transform_from_markers(
                                np.asarray(l_foot_arr[t_idx], dtype=float),
                                None if l_toe_base_arr is None or t_idx >= len(l_toe_base_arr) else l_toe_base_arr[t_idx],
                                None if l_toe_tip_arr is None or t_idx >= len(l_toe_tip_arr) else l_toe_tip_arr[t_idx],
                                self.foot_geometries['l'],
                                heading_rad=_closest_planar_heading_rad(pelvis_ref[:3, :3]) if self.adapt_foot_heading_to_robot_leg else _sequence_baseline_value(l_heading_arr, t_idx),
                                world_translation_scale=self.world_translation_scale,
                            )
                            r_foot_contact = _foot_contact_transform_from_markers(
                                np.asarray(r_foot_arr[t_idx], dtype=float),
                                None if r_toe_base_arr is None or t_idx >= len(r_toe_base_arr) else r_toe_base_arr[t_idx],
                                None if r_toe_tip_arr is None or t_idx >= len(r_toe_tip_arr) else r_toe_tip_arr[t_idx],
                                self.foot_geometries['r'],
                                heading_rad=_closest_planar_heading_rad(pelvis_ref[:3, :3]) if self.adapt_foot_heading_to_robot_leg else _sequence_baseline_value(r_heading_arr, t_idx),
                                world_translation_scale=self.world_translation_scale,
                            )
                            l_foot_frame = _foot_target_transform(
                                np.asarray(l_foot_arr[t_idx], dtype=float),
                                None if l_toe_base_arr is None or t_idx >= len(l_toe_base_arr) else l_toe_base_arr[t_idx],
                                None if l_toe_tip_arr is None or t_idx >= len(l_toe_tip_arr) else l_toe_tip_arr[t_idx],
                                self.foot_geometries['l'],
                                float(self.scales['root_trans']),
                                heading_rad=_closest_planar_heading_rad(pelvis_ref[:3, :3]) if self.adapt_foot_heading_to_robot_leg else _sequence_baseline_value(l_heading_arr, t_idx),
                                toe_pivot_weight=(
                                    _sequence_baseline_value(
                                        self.sequence_toe_pivot_weight.get('l'),
                                        t_idx,
                                    )
                                    or 0.0
                                ),
                                source_clearance_baseline=(
                                    self.sequence_low_pose_foot_clearance_baseline.get('l')
                                ),
                                source_axis_map=_LAFAN1_FOOT_AXIS_MAP if self.adapt_foot_heading_to_robot_leg else _FOOT_AXIS_MAP,
                                world_translation_scale=self.world_translation_scale,
                            )
                            r_foot_frame = _foot_target_transform(
                                np.asarray(r_foot_arr[t_idx], dtype=float),
                                None if r_toe_base_arr is None or t_idx >= len(r_toe_base_arr) else r_toe_base_arr[t_idx],
                                None if r_toe_tip_arr is None or t_idx >= len(r_toe_tip_arr) else r_toe_tip_arr[t_idx],
                                self.foot_geometries['r'],
                                float(self.scales['root_trans']),
                                heading_rad=_closest_planar_heading_rad(pelvis_ref[:3, :3]) if self.adapt_foot_heading_to_robot_leg else _sequence_baseline_value(r_heading_arr, t_idx),
                                toe_pivot_weight=(
                                    _sequence_baseline_value(
                                        self.sequence_toe_pivot_weight.get('r'),
                                        t_idx,
                                    )
                                    or 0.0
                                ),
                                source_clearance_baseline=(
                                    self.sequence_low_pose_foot_clearance_baseline.get('r')
                                ),
                                source_axis_map=_LAFAN1_FOOT_AXIS_MAP if self.adapt_foot_heading_to_robot_leg else _FOOT_AXIS_MAP,
                                world_translation_scale=self.world_translation_scale,
                            )
                            frame_target = {
                                'l_foot_contact_gt': l_foot_contact,
                                'r_foot_contact_gt': r_foot_contact,
                                'l_foot_gt': l_foot_frame,
                                'r_foot_gt': r_foot_frame,
                                'pelvis_gt': np.asarray(pelvis_ref, dtype=float),
                                'torso_gt': np.asarray(torso_ref, dtype=float),
                                'source_dataset': self.source_dataset,
                                'foot_optimization_contract': 'support_aware',
                            }
                            for side, foot_frame, knee_arr, source_foot_arr in (("l", l_foot_frame, np.asarray(support_seq['l_knee_T'], dtype=float), l_foot_arr), ("r", r_foot_frame, np.asarray(support_seq['r_knee_T'], dtype=float), r_foot_arr)):
                                geometry = self.foot_geometries[side]
                                frame_target[f'{side}_foot_tracking_points'] = np.asarray([foot_frame[:3, 3] + foot_frame[:3, :3] @ np.asarray(local_point, dtype=float) for local_point in (geometry.heel, geometry.sole_center, geometry.toe)], dtype=float)
                                frame_target[f'{side}_knee_data_observation'] = np.asarray(knee_arr[t_idx, :3, 3], dtype=float)
                                frame_target[f'{side}_foot_data_observation'] = np.asarray(source_foot_arr[t_idx, :3, 3], dtype=float)
                            foot_state_targets.append(frame_target)
                        self.sequence_target_ground_floor_z = float(_infer_floor_z_from_contact_tracks(np.asarray([target['l_foot_contact_gt'][:3, 3] for target in foot_state_targets], dtype=float), np.asarray([target['r_foot_contact_gt'][:3, 3] for target in foot_state_targets], dtype=float), dt=float(support_seq.get("dt", 1.0 / 50.0))))
                        self.source_foot_state_targets = map_source_support_floors_to_target(self.source_foot_state_targets, target_foot_floor_z=self.sequence_target_ground_floor_z, vertical_scale=self.world_translation_scale)
                        source_foot_state_targets = self.source_foot_state_targets[:T_support]
                        if len(source_foot_state_targets) != T_support:
                            raise ValueError("Source foot-state trajectory does not cover the BodyScaler support sequence")
                        self.sequence_foot_support = {
                            'l_support': np.asarray(
                                [targets['l_foot_state']['support_w'] for targets in source_foot_state_targets],
                                dtype=float,
                            ),
                            'r_support': np.asarray(
                                [targets['r_foot_state']['support_w'] for targets in source_foot_state_targets],
                                dtype=float,
                            ),
                            'l_settle': np.asarray(
                                [targets['l_foot_state']['settle_w'] for targets in source_foot_state_targets],
                                dtype=float,
                            ),
                            'r_settle': np.asarray(
                                [targets['r_foot_state']['settle_w'] for targets in source_foot_state_targets],
                                dtype=float,
                            ),
                            'l_motion': np.asarray(
                                [targets['l_foot_state']['motion_w'] for targets in source_foot_state_targets],
                                dtype=float,
                            ),
                            'r_motion': np.asarray(
                                [targets['r_foot_state']['motion_w'] for targets in source_foot_state_targets],
                                dtype=float,
                            ),
                            'l_sole_stick': np.asarray(
                                [targets['l_foot_state']['sole_stick'] for targets in source_foot_state_targets],
                                dtype=float,
                            ),
                            'r_sole_stick': np.asarray(
                                [targets['r_foot_state']['sole_stick'] for targets in source_foot_state_targets],
                                dtype=float,
                            ),
                        }
                        l_owner = np.asarray(self.sequence_foot_support['l_settle'], dtype=float).copy()
                        r_owner = np.asarray(self.sequence_foot_support['r_settle'], dtype=float).copy()
                        for t_idx in range(1, T_support):
                            l_owner[t_idx] = float(max(l_owner[t_idx], 0.78 * l_owner[t_idx - 1]))
                            r_owner[t_idx] = float(max(r_owner[t_idx], 0.78 * r_owner[t_idx - 1]))
                            owner_sum = float(l_owner[t_idx] + r_owner[t_idx])
                            if owner_sum > 1.0:
                                l_owner[t_idx] /= owner_sum
                                r_owner[t_idx] /= owner_sum
                        self.sequence_foot_support['l_owner'] = l_owner
                        self.sequence_foot_support['r_owner'] = r_owner

        self.sequence_supported_low_posture_mask = _supported_low_posture_weight(
            raw_low_posture_weight,
            self.sequence_foot_support,
            self.sequence_toe_support_weight,
            sequence_dt,
        )
        self.sequence_pelvis_low_posture_mask = (
            _support_validated_low_posture_weight(
                raw_low_posture_weight,
                self.sequence_supported_low_posture_mask,
            )
        )
        if support_seq is not None and self.robot_body_contact_geometry:
            body_object_state = _infer_body_object_contacts(support_seq, self.robot_body_contact_geometry)
            if body_object_state is not None:
                self.sequence_body_object_contact_pairs = tuple(body_object_state["contact_pairs"])
        if support_seq is not None and self.sequence_foot_support is not None:
            (
                self.sequence_pelvis_ground_support_mask,
                self.sequence_pelvis_ground_episode_mask,
            ) = _infer_pelvis_ground_support_mask(
                support_seq,
                self.sequence_foot_support,
            )
            if self.sequence_pelvis_ground_support_mask is not None and self.sequence_pelvis_ground_episode_mask is not None:
                ground_geometry_transition_frames = max(1, int(np.ceil(_GROUND_GEOMETRY_GAP_MAX_S / float(support_seq.get('dt', 1.0 / 50.0)))))
                self.sequence_pelvis_ground_geometry_mask = _slew_limited_unit_weight(_fill_short_internal_weight_gaps(self.sequence_pelvis_ground_support_mask, self.sequence_pelvis_ground_episode_mask, ground_geometry_transition_frames), ground_geometry_transition_frames)
            pelvis_seq = support_seq.get('pelvis_T', None)
            l_foot_seq = support_seq.get('l_foot_T', None)
            r_foot_seq = support_seq.get('r_foot_T', None)
            if pelvis_seq is not None and l_foot_seq is not None and r_foot_seq is not None:
                mapping_scale = float(self.world_translation_scale)
                pelvis_mapping = _scale_pose_track_world_translation(np.asarray(pelvis_seq, dtype=float), mapping_scale)
                l_hip_mapping = _scale_pose_track_world_translation(np.asarray(support_seq['l_hip_T'], dtype=float), mapping_scale)
                l_knee_mapping = _scale_pose_track_world_translation(np.asarray(support_seq['l_knee_T'], dtype=float), mapping_scale)
                l_foot_mapping = _scale_pose_track_world_translation(np.asarray(l_foot_seq, dtype=float), mapping_scale)
                r_hip_mapping = _scale_pose_track_world_translation(np.asarray(support_seq['r_hip_T'], dtype=float), mapping_scale)
                r_knee_mapping = _scale_pose_track_world_translation(np.asarray(support_seq['r_knee_T'], dtype=float), mapping_scale)
                r_foot_mapping = _scale_pose_track_world_translation(np.asarray(r_foot_seq, dtype=float), mapping_scale)
                pelvis_target, _ = _build_stable_pelvis_target_sequence(
                    pelvis_mapping,
                    np.asarray([targets['l_foot_contact_gt'] for targets in foot_state_targets], dtype=float),
                    np.asarray([targets['r_foot_contact_gt'] for targets in foot_state_targets], dtype=float),
                    l_hip_arr=l_hip_mapping,
                    l_knee_arr=l_knee_mapping,
                    l_source_foot_arr=l_foot_mapping,
                    r_hip_arr=r_hip_mapping,
                    r_knee_arr=r_knee_mapping,
                    r_source_foot_arr=r_foot_mapping,
                    body_axis_map=self.body_axis_map,
                    root_trans=float(self.scales['root_trans']) / mapping_scale,
                    robot_leg_geometry=self.robot_leg_geometry,
                    foot_support=self.sequence_foot_support,
                    pelvis_low_posture_mask=self.sequence_pelvis_low_posture_mask,
                    pelvis_ground_support_mask=self.sequence_pelvis_ground_support_mask,
                    pelvis_ground_episode_mask=self.sequence_pelvis_ground_episode_mask,
                    pelvis_ground_geometry_mask=self.sequence_pelvis_ground_geometry_mask,
                    preserve_source_pelvis_rotation=self.source_dataset == 'LAFAN1',
                )
                if self.world_translation_scale_contract == "robot_only_global_anatomical" and self.preserve_source_leg_geometry:
                    pelvis_target, _ = _build_bilateral_reachable_pelvis_sequence(pelvis_target, np.asarray(pelvis_seq, dtype=float), np.asarray([targets['l_foot_gt'] for targets in foot_state_targets], dtype=float), np.asarray([targets['r_foot_gt'] for targets in foot_state_targets], dtype=float), body_axis_map=self.body_axis_map, robot_leg_geometry=self.robot_leg_geometry, foot_sole_stick={side: self.sequence_foot_support[f'{side}_sole_stick'] for side in ('l', 'r')})
                self.sequence_pelvis_target_world = pelvis_target

    def generate_target_frame(self, frame_data: dict) -> dict:
        d = frame_data
        s = self.scales
        targets = {}
        pelvis_data = np.asarray(d['Pelvis_p'], dtype=float)
        pelvis_world = self.world_translation_scale * pelvis_data
        pelvis_T_full = _remap_body_transform(np.asarray(d.get('Pelvis_T', np.eye(4)), dtype=float), self.body_axis_map)
        pelvis_T = np.asarray(pelvis_T_full, dtype=float).copy()
        pelvis_heading_R = _pelvis_heading_rotation_from_body_points(d, pelvis_T_full[:3, :3])
        if self.source_dataset != 'LAFAN1':
            pelvis_T[:3, :3] = pelvis_heading_R
        frame_idx_raw = d.get('frame_index', None)
        frame_idx = None
        if frame_idx_raw is not None:
            try:
                frame_idx = int(frame_idx_raw)
            except Exception:
                frame_idx = None
        retimed_frame_idx_raw = d.get('retimed_frame_index', None)
        retimed_frame_idx = None
        if retimed_frame_idx_raw is not None:
            try:
                retimed_frame_idx = int(retimed_frame_idx_raw)
            except Exception:
                retimed_frame_idx = None
        sequence_idx = (
            retimed_frame_idx
            if retimed_frame_idx is not None
            else frame_idx
        )
        if sequence_idx is not None:
            targets['body_object_contact_frame_index'] = int(sequence_idx)
        pelvis_target_world = pelvis_world.copy()
        if self.sequence_pelvis_target_world is not None and sequence_idx is not None:
            pelvis_target_arr = np.asarray(
                self.sequence_pelvis_target_world,
                dtype=float,
            )
            if 0 <= int(sequence_idx) < pelvis_target_arr.shape[0]:
                stable_target = np.asarray(
                    pelvis_target_arr[int(sequence_idx)],
                    dtype=float,
                )
                if self.preserve_source_leg_geometry:
                    pelvis_target_world = stable_target.copy()
                else:
                    pelvis_target_world[2] = float(stable_target[2])

        def _scale_about_pelvis(point_world: np.ndarray, scale: float) -> np.ndarray:
            point = np.asarray(point_world, dtype=float)
            return pelvis_target_world + (point - pelvis_data) * float(scale)

        targets['pelvis_data'] = pelvis_world.copy()
        targets['pelvis_gt'] = pelvis_T.copy()
        targets['pelvis_gt'][:3, 3] = pelvis_target_world
        if self.sequence_body_object_contact_pairs is not None and sequence_idx is not None and 0 <= int(sequence_idx) < len(self.sequence_body_object_contact_pairs):
            targets['body_object_contact_pairs'] = tuple(self.sequence_body_object_contact_pairs[int(sequence_idx)])
        pelvis_ground_support_w = 0.0
        if self.sequence_pelvis_ground_support_mask is not None and sequence_idx is not None:
            support_arr = np.asarray(self.sequence_pelvis_ground_support_mask, dtype=float)
            if 0 <= int(sequence_idx) < support_arr.shape[0]:
                pelvis_ground_support_w = float(np.clip(
                    support_arr[int(sequence_idx)],
                    0.0,
                    1.0,
                ))
        targets['pelvis_ground_support_w'] = np.array(
            pelvis_ground_support_w,
            dtype=float,
        )
        pelvis_ground_episode_w = 0.0
        if self.sequence_pelvis_ground_episode_mask is not None and sequence_idx is not None:
            episode_arr = np.asarray(self.sequence_pelvis_ground_episode_mask, dtype=float)
            if 0 <= int(sequence_idx) < episode_arr.shape[0]:
                pelvis_ground_episode_w = float(np.clip(
                    episode_arr[int(sequence_idx)],
                    0.0,
                    1.0,
                ))
        targets['pelvis_ground_episode_w'] = np.array(
            pelvis_ground_episode_w,
            dtype=float,
        )
        pelvis_ground_geometry_w = pelvis_ground_support_w
        if self.sequence_pelvis_ground_geometry_mask is not None and sequence_idx is not None:
            geometry_arr = np.asarray(self.sequence_pelvis_ground_geometry_mask, dtype=float)
            if 0 <= int(sequence_idx) < geometry_arr.shape[0]:
                pelvis_ground_geometry_w = float(np.clip(geometry_arr[int(sequence_idx)], 0.0, 1.0))
        targets['pelvis_ground_geometry_w'] = np.array(pelvis_ground_geometry_w, dtype=float)
        pelvis_low_posture_w = 0.0
        if self.sequence_pose_low_posture_mask is not None and sequence_idx is not None:
            low_arr = np.asarray(
                self.sequence_pose_low_posture_mask,
                dtype=float,
            ).reshape(-1)
            if 0 <= int(sequence_idx) < low_arr.shape[0]:
                pelvis_low_posture_w = float(np.clip(
                    low_arr[int(sequence_idx)],
                    0.0,
                    1.0,
                ))
        targets['pelvis_low_posture_w'] = np.array(
            pelvis_low_posture_w,
            dtype=float,
        )
        supported_low_posture_w = 0.0
        if (
            self.sequence_supported_low_posture_mask is not None
            and sequence_idx is not None
        ):
            supported_low_arr = np.asarray(
                self.sequence_supported_low_posture_mask,
                dtype=float,
            ).reshape(-1)
            if 0 <= int(sequence_idx) < supported_low_arr.shape[0]:
                supported_low_posture_w = float(np.clip(
                    supported_low_arr[int(sequence_idx)],
                    0.0,
                    1.0,
                ))
        if self.source_dataset != 'LAFAN1':
            source_pelvis_R = _interpolate_rotation(pelvis_heading_R, pelvis_T_full[:3, :3], max(pelvis_low_posture_w, pelvis_ground_support_w))
            pelvis_T[:3, :3] = _supported_noninverted_pelvis_rotation(pelvis_heading_R, source_pelvis_R, pelvis_ground_support_w)
        targets['pelvis_gt'][:3, :3] = pelvis_T[:3, :3]

        # Feet/contact anchors live in world/support semantics, not the pelvis-relative body-scaling chain. Robot-only anatomical mapping keeps real toe pitch but uses pelvis heading because this robot has no ankle-yaw DOF; otherwise source toe-out can only be reproduced by rotating the knee plane at the hip.
        l_foot_contact_T = _foot_contact_transform_from_markers(
            np.asarray(d.get('LeftFoot_T', np.eye(4)), dtype=float),
            d.get('LeftToeBase_T', None),
            d.get('L_ToeTip_T', None),
            self.foot_geometries['l'],
            heading_rad=_closest_planar_heading_rad(pelvis_T[:3, :3]) if self.adapt_foot_heading_to_robot_leg else d.get('LeftFootHeading_rad', None),
            world_translation_scale=self.world_translation_scale,
        )
        r_foot_contact_T = _foot_contact_transform_from_markers(
            np.asarray(d.get('RightFoot_T', np.eye(4)), dtype=float),
            d.get('RightToeBase_T', None),
            d.get('R_ToeTip_T', None),
            self.foot_geometries['r'],
            heading_rad=_closest_planar_heading_rad(pelvis_T[:3, :3]) if self.adapt_foot_heading_to_robot_leg else d.get('RightFootHeading_rad', None),
            world_translation_scale=self.world_translation_scale,
        )
        foot_baseline_idx = retimed_frame_idx if retimed_frame_idx is not None else frame_idx
        l_toe_pivot_w = (
            _sequence_baseline_value(
                self.sequence_toe_pivot_weight.get('l'),
                foot_baseline_idx,
            )
            or 0.0
        )
        r_toe_pivot_w = (
            _sequence_baseline_value(
                self.sequence_toe_pivot_weight.get('r'),
                foot_baseline_idx,
            )
            or 0.0
        )
        if self.source_dataset == 'LAFAN1':
            l_toe_pivot_w = 0.0
            r_toe_pivot_w = 0.0
        targets['l_toe_pivot_w'] = np.array(l_toe_pivot_w, dtype=float)
        targets['r_toe_pivot_w'] = np.array(r_toe_pivot_w, dtype=float)
        anatomical_ground_leg_active = pelvis_ground_episode_w > 0.5 and self.source_dataset in {"HUMOTO", "LAFAN1", "OMOMO"}
        # A seated leg ends at the source ankle; a flattened toe frame moves that endpoint.
        l_foot_frame_T = _remap_foot_transform(_scale_pose_world_translation(d["LeftFoot_T"], self.world_translation_scale), _LAFAN1_FOOT_AXIS_MAP if self.adapt_foot_heading_to_robot_leg else _FOOT_AXIS_MAP) if anatomical_ground_leg_active else _foot_target_transform(
            np.asarray(d.get('LeftFoot_T', np.eye(4)), dtype=float),
            d.get('LeftToeBase_T', None),
            d.get('L_ToeTip_T', None),
            self.foot_geometries['l'],
            float(s['root_trans']),
            heading_rad=_closest_planar_heading_rad(pelvis_T[:3, :3]) if self.adapt_foot_heading_to_robot_leg else d.get('LeftFootHeading_rad', None),
            toe_pivot_weight=l_toe_pivot_w,
            source_clearance_baseline=(
                self.sequence_low_pose_foot_clearance_baseline.get('l')
            ),
            source_axis_map=_LAFAN1_FOOT_AXIS_MAP if self.adapt_foot_heading_to_robot_leg else _FOOT_AXIS_MAP,
            world_translation_scale=self.world_translation_scale,
        )
        r_foot_frame_T = _remap_foot_transform(_scale_pose_world_translation(d["RightFoot_T"], self.world_translation_scale), _LAFAN1_FOOT_AXIS_MAP if self.adapt_foot_heading_to_robot_leg else _FOOT_AXIS_MAP) if anatomical_ground_leg_active else _foot_target_transform(
            np.asarray(d.get('RightFoot_T', np.eye(4)), dtype=float),
            d.get('RightToeBase_T', None),
            d.get('R_ToeTip_T', None),
            self.foot_geometries['r'],
            float(s['root_trans']),
            heading_rad=_closest_planar_heading_rad(pelvis_T[:3, :3]) if self.adapt_foot_heading_to_robot_leg else d.get('RightFootHeading_rad', None),
            toe_pivot_weight=r_toe_pivot_w,
            source_clearance_baseline=(
                self.sequence_low_pose_foot_clearance_baseline.get('r')
            ),
            source_axis_map=_LAFAN1_FOOT_AXIS_MAP if self.adapt_foot_heading_to_robot_leg else _FOOT_AXIS_MAP,
            world_translation_scale=self.world_translation_scale,
        )
        targets['l_foot_contact_gt'] = l_foot_contact_T.copy()
        targets['r_foot_contact_gt'] = r_foot_contact_T.copy()
        targets['l_foot_contact_ref'] = l_foot_contact_T.copy()
        targets['r_foot_contact_ref'] = r_foot_contact_T.copy()
        targets['l_foot_gt'] = l_foot_frame_T.copy()
        targets['r_foot_gt'] = r_foot_frame_T.copy()
        targets['l_foot_ref'] = l_foot_frame_T.copy()
        targets['r_foot_ref'] = r_foot_frame_T.copy()
        if self.source_dataset == 'LAFAN1':
            targets['l_foot_hard_contact_point'] = _lafan1_official_toe_contact_point(d['LeftToeBase_T'], d['LeftFootHeading_rad'], self.foot_geometries['l'], self.world_translation_scale)
            targets['r_foot_hard_contact_point'] = _lafan1_official_toe_contact_point(d['RightToeBase_T'], d['RightFootHeading_rad'], self.foot_geometries['r'], self.world_translation_scale)
        for side, foot_frame in (("l", l_foot_frame_T), ("r", r_foot_frame_T)):
            geometry = self.foot_geometries[side]
            targets[f"{side}_foot_tracking_points"] = np.asarray([np.asarray(foot_frame[:3, 3], dtype=float) + np.asarray(foot_frame[:3, :3], dtype=float) @ np.asarray(local_point, dtype=float) for local_point in (geometry.heel, geometry.sole_center, geometry.toe)], dtype=float)
        targets['pelvis_ref'] = pelvis_T.copy()
        targets['pelvis_ref'][:3, 3] = pelvis_target_world

        targets['l_shoulder_data'] = np.asarray(d['L_Shoulder_p'], dtype=float) if d.get('L_Shoulder_p') is not None else None
        targets['r_shoulder_data'] = np.asarray(d['R_Shoulder_p'], dtype=float) if d.get('R_Shoulder_p') is not None else None
        targets['l_wrist_data'] = np.asarray(d['LeftHand_p'], dtype=float).copy()
        targets['r_wrist_data'] = np.asarray(d['RightHand_p'], dtype=float).copy()
        targets['l_elbow_data'] = np.asarray(d['L_Elbow_p'], dtype=float).copy()
        targets['r_elbow_data'] = np.asarray(d['R_Elbow_p'], dtype=float).copy()
        pelvis_ref_R = np.asarray(targets['pelvis_ref'][:3, :3], dtype=float)
        pelvis_ref_p = np.asarray(targets['pelvis_ref'][:3, 3], dtype=float)

        def maybe_scaled(key, out_key):
            if key in d and d[key] is not None:
                targets[out_key] = _scale_about_pelvis(np.asarray(d[key], dtype=float), s['root_trans'])

        def maybe_arm_scaled(key, shoulder_key, out_key, arm_scale_key):
            if key not in d or d[key] is None:
                raise ValueError(f"BodyScaler articulated arm scaling requires {key}")
            point = np.asarray(d[key], dtype=float)
            shoulder_data = d.get(shoulder_key, None)
            if shoulder_data is None:
                raise ValueError(f"BodyScaler articulated arm scaling requires {shoulder_key}")
            sh_pos_data = np.asarray(shoulder_data, dtype=float)
            sh_pos_scaled = targets.get(f'{arm_scale_key}_shoulder_pos')
            if sh_pos_scaled is None:
                raise ValueError(f"BodyScaler articulated arm scaling requires {arm_scale_key}_shoulder_pos")
            arm_sc = float(s[f'{arm_scale_key}_upper_scale'])
            targets[out_key] = sh_pos_scaled + (point - sh_pos_data) * arm_sc

        maybe_scaled('L_Shoulder_p', 'l_shoulder_pos')
        maybe_scaled('R_Shoulder_p', 'r_shoulder_pos')
        if targets.get('l_shoulder_pos', None) is not None:
            targets['l_arm_scale_anchor_pos'] = np.asarray(targets['l_shoulder_pos'], dtype=float).copy()
        if targets.get('r_shoulder_pos', None) is not None:
            targets['r_arm_scale_anchor_pos'] = np.asarray(targets['r_shoulder_pos'], dtype=float).copy()
        maybe_arm_scaled('L_Elbow_p', 'L_Shoulder_p', 'l_elbow_pos', 'l')
        maybe_arm_scaled('R_Elbow_p', 'R_Shoulder_p', 'r_elbow_pos', 'r')

        def _reconstruct_leg_targets(side: str, hip_key: str, knee_key: str):
            leg_geom = self.robot_leg_geometry.get(side, None)
            raw_hip = d.get(hip_key, None)
            raw_knee = d.get(knee_key, None)
            raw_foot = d.get('LeftFoot_p' if side == 'l' else 'RightFoot_p', None)
            if raw_hip is None:
                return
            if raw_knee is not None and raw_foot is not None:
                targets[f'{side}_leg_branch_hip_pos'] = _scale_about_pelvis(np.asarray(raw_hip, dtype=float), s['root_trans'])
                targets[f'{side}_leg_branch_knee_pos'] = _scale_about_pelvis(np.asarray(raw_knee, dtype=float), s['root_trans'])
                targets[f'{side}_leg_branch_foot_pos'] = _scale_about_pelvis(np.asarray(raw_foot, dtype=float), s['root_trans'])
            semantic_knee_flex_ref = None
            if raw_knee is not None and raw_foot is not None:
                semantic_knee_flex_ref = _knee_flexion_from_points(raw_hip, raw_knee, raw_foot)

            def _foot_world_for_flex() -> np.ndarray | None:
                foot_pose = targets.get(f'{side}_foot_gt', None)
                if foot_pose is not None:
                    foot_pose = np.asarray(foot_pose, dtype=float)
                    if foot_pose.shape == (4, 4):
                        return np.asarray(foot_pose[:3, 3], dtype=float)
                if raw_foot is None:
                    return None
                return _scale_about_pelvis(np.asarray(raw_foot, dtype=float), s['root_trans'])

            def _set_knee_flex_ref_from_targets(
                hip_world_ref,
                knee_world_ref,
            ):
                foot_world_ref = _foot_world_for_flex()
                geometric_knee_flex = (
                    None
                    if foot_world_ref is None
                    else _knee_flexion_from_points(
                        hip_world_ref,
                        knee_world_ref,
                        foot_world_ref,
                    )
                )
                knee_flex = geometric_knee_flex if geometric_knee_flex is not None and pelvis_ground_episode_w > 0.5 else geometric_knee_flex if semantic_knee_flex_ref is None else semantic_knee_flex_ref
                if knee_flex is not None:
                    if leg_geom is not None:
                        knee_flex = float(np.clip(
                            knee_flex,
                            float(leg_geom.get('knee_flex_lower', 0.0)),
                            float(leg_geom.get('knee_flex_upper', np.pi)),
                        ))
                    targets[f'{side}_knee_flex_ref'] = float(knee_flex)

            if leg_geom is None:
                hip_target = _scale_about_pelvis(np.asarray(raw_hip, dtype=float), s['root_trans'])
                targets[f'{side}_hip_pos'] = hip_target
                if raw_knee is not None:
                    knee_target = _scale_about_pelvis(np.asarray(raw_knee, dtype=float), s['root_trans'])
                    targets[f'{side}_knee_pos'] = knee_target
                    _set_knee_flex_ref_from_targets(hip_target, knee_target)
                return

            hip_world = pelvis_ref_p + pelvis_ref_R @ np.asarray(leg_geom['hip_local'], dtype=float)
            targets[f'{side}_hip_pos'] = np.asarray(hip_world, dtype=float)
            if raw_knee is None:
                return

            neutral_lateral = float(leg_geom.get('knee_lateral_rel', 0.0))
            source_knee_delta = (
                np.asarray(raw_knee, dtype=float)
                - np.asarray(raw_hip, dtype=float)
            )
            standing_knee_delta = _remove_knee_abduction_component(
                source_knee_delta,
                pelvis_ref_R,
                neutral_lateral=neutral_lateral,
            )
            low_geometry_w = max(
                pelvis_ground_geometry_w,
                pelvis_low_posture_w,
            )
            foot_gt = targets.get(f'{side}_foot_gt', None)
            fallback_hint = pelvis_ref_R @ np.array([0.85, neutral_lateral, 0.10], dtype=float)
            ground_episode_active = pelvis_ground_episode_w > 0.5
            if (self.adapt_foot_heading_to_robot_leg or anatomical_ground_leg_active) and foot_gt is not None and raw_foot is not None:
                foot_world = np.asarray(foot_gt[:3, 3], dtype=float)
                source_hip_T = d.get('L_Hip_T' if side == 'l' else 'R_Hip_T', None)
                # Source bone-local axes do not define a dataset-independent knee hinge.
                preferred_direction = _mapped_leg_bend_plane_direction(source_hip_T, raw_hip, raw_knee, raw_foot, hip_world, foot_world)
            else:
                preferred_delta = (1.0 - low_geometry_w) * standing_knee_delta + low_geometry_w * source_knee_delta
                preferred_direction = _unit_or_none(preferred_delta)
                if preferred_direction is None:
                    preferred_direction = _unit_or_none(fallback_hint)
            preferred_knee = np.asarray(hip_world, dtype=float) + float(leg_geom['thigh_len']) * np.asarray(preferred_direction, dtype=float)
            if foot_gt is None:
                targets[f'{side}_knee_pos'] = preferred_knee
                _set_knee_flex_ref_from_targets(hip_world, preferred_knee)
                return

            foot_world = np.asarray(foot_gt[:3, 3], dtype=float)
            if semantic_knee_flex_ref is not None and supported_low_posture_w > 1e-9 and not ground_episode_active:
                targets[f'{side}_knee_pos'] = np.asarray(preferred_knee, dtype=float)
                _set_knee_flex_ref_from_targets(hip_world, preferred_knee)
                return
            reachable_knee = _closest_point_on_leg_knee_circle(
                hip_world=hip_world,
                foot_world=foot_world,
                thigh_len=float(leg_geom['thigh_len']),
                shank_len=float(leg_geom['shank_len']),
                preferred_knee_world=preferred_knee,
                fallback_hint_world=fallback_hint,
            )
            low_knee_w = pelvis_ground_geometry_w if ground_episode_active else supported_low_posture_w
            if self.preserve_source_leg_geometry or semantic_knee_flex_ref is None:
                knee_target = np.asarray(reachable_knee, dtype=float)
            else:
                knee_target = (
                    (1.0 - low_knee_w) * np.asarray(preferred_knee, dtype=float)
                    + low_knee_w * np.asarray(reachable_knee, dtype=float)
                )

            knee_target = np.asarray(knee_target, dtype=float)
            targets[f'{side}_knee_pos'] = knee_target
            _set_knee_flex_ref_from_targets(
                hip_world,
                knee_target,
            )

        _reconstruct_leg_targets('l', 'L_Hip_p', 'L_Knee_p')
        _reconstruct_leg_targets('r', 'R_Hip_p', 'R_Knee_p')
        if anatomical_ground_leg_active:
            for side, foot_key in (('l', 'LeftFoot_p'), ('r', 'RightFoot_p')):
                source_hip_T = d.get('L_Hip_T' if side == 'l' else 'R_Hip_T', None)
                foot_pose = np.asarray(targets[f'{side}_foot_gt'], dtype=float).copy()
                ankle_pitch_joint = self.model.joints[self.model.getJointId(self.semantics.require_joint(f'{side}_ankle_pitch'))]
                ankle_roll_joint = self.model.joints[self.model.getJointId(self.semantics.require_joint(f'{side}_ankle_roll'))]
                desired_rotation, source_height = foot_pose[:3, :3].copy(), float(foot_pose[2, 3])
                state_target = self.source_foot_state_targets[sequence_idx]
                state = state_target[f'{side}_foot_state']
                floor = float(state_target[f'{side}_target_support_floor_z']); world_floor = float(state_target['target_foot_floor_z'])
                release = float(np.clip(max(float(state.get('motion_w', 0.)), float(state.get('swing_w', 0.)), float(state.get('liftoff_w', 0.))), 0., 1.))
                ground_weight = (1. - release) * float(np.clip(max(float(state.get('stance_w', state.get('support_w', state.get('contact_w', 0.)))), float(state.get('support_w', 0.)), float(state.get('settle_w', 0.)), float(state.get('landing_w', 0.))), 0., 1.))
                corners = np.asarray(self.foot_geometries[side].sole_corners, dtype=float)
                def ground_leg_height_residual(height):
                    foot_pose[2, 3] = height; targets[f'{side}_foot_gt'] = foot_pose
                    _reconstruct_leg_targets(side, 'L_Hip_p' if side == 'l' else 'R_Hip_p', 'L_Knee_p' if side == 'l' else 'R_Knee_p')
                    bend = _mapped_leg_bend_plane_direction(source_hip_T, d['L_Hip_p' if side == 'l' else 'R_Hip_p'], d['L_Knee_p' if side == 'l' else 'R_Knee_p'], d[foot_key], targets[f'{side}_hip_pos'], foot_pose[:3, 3])
                    foot_pose[:3, :3] = _ground_anatomical_foot_rotation(desired_rotation, targets[f'{side}_hip_pos'], targets[f'{side}_knee_pos'], foot_pose[:3, 3], bend, self.model.lowerPositionLimit[ankle_pitch_joint.idx_q], self.model.upperPositionLimit[ankle_pitch_joint.idx_q], self.model.lowerPositionLimit[ankle_roll_joint.idx_q], self.model.upperPositionLimit[ankle_roll_joint.idx_q])
                    source_minimum = source_height + float(np.min(corners @ foot_pose[2, :3]))
                    shift = ground_weight * (floor - source_minimum)
                    if floor > source_minimum and world_floor > source_minimum: shift = max(shift, world_floor - source_minimum)
                    return height - (source_height + shift)
                radius = float(np.max(np.linalg.norm(corners, axis=1)))
                height = brentq(ground_leg_height_residual, min(source_height, floor - radius, world_floor - radius), max(source_height, floor + radius, world_floor + radius), xtol=1e-12)
                ground_leg_height_residual(height)
                targets[f'{side}_foot_gt'] = foot_pose
                targets[f'{side}_foot_ref'] = foot_pose.copy()
                geometry = self.foot_geometries[side]
                targets[f'{side}_foot_tracking_points'] = np.asarray([foot_pose[:3, 3] + foot_pose[:3, :3] @ np.asarray(local_point, dtype=float) for local_point in (geometry.heel, geometry.sole_center, geometry.toe)], dtype=float)
        maybe_scaled('Torso_p', 'torso_pos')

        if targets.get('torso_pos', None) is None and d.get('L_Shoulder_p') is not None and d.get('R_Shoulder_p') is not None:
            torso = 0.5 * (np.asarray(d['L_Shoulder_p'], dtype=float) + np.asarray(d['R_Shoulder_p'], dtype=float))
            targets['torso_pos'] = _scale_about_pelvis(torso, s['root_trans'])
            pelvis = pelvis_data
            waist = pelvis + 0.45 * (torso - pelvis)
            targets['waist_pos'] = _scale_about_pelvis(waist, s['root_trans'])
        elif targets.get('torso_pos', None) is not None:
            pelvis = pelvis_data
            torso = np.asarray(d.get('Torso_p', targets['torso_pos']), dtype=float)
            waist = pelvis + 0.45 * (torso - pelvis)
            targets['waist_pos'] = _scale_about_pelvis(waist, s['root_trans'])

        torso_T_raw = d.get('Torso_T', None)
        if torso_T_raw is not None:
            torso_ref = _remap_body_transform(np.asarray(torso_T_raw, dtype=float), self.body_axis_map)
            torso_ref[:3, 3] = _scale_about_pelvis(np.asarray(d.get('Torso_p', torso_ref[:3, 3]), dtype=float), s['root_trans'])
            targets['torso_ref'] = torso_ref

        def _local_pos(parent_R: np.ndarray | None, parent_p: np.ndarray | None, child_p) -> np.ndarray | None:
            if parent_R is None or parent_p is None or child_p is None:
                return None
            return np.asarray(parent_R, dtype=float).T @ (
                np.asarray(child_p, dtype=float) - np.asarray(parent_p, dtype=float)
            )

        def _torso_rotation_from_body_points(R_hint: np.ndarray) -> np.ndarray:
            l_sh = targets.get('l_shoulder_pos', None)
            r_sh = targets.get('r_shoulder_pos', None)
            if l_sh is None or r_sh is None:
                return _project_so3(R_hint)
            l_sh = np.asarray(l_sh, dtype=float)
            r_sh = np.asarray(r_sh, dtype=float)
            shoulder_mid = 0.5 * (l_sh + r_sh)
            spine = shoulder_mid - pelvis_ref_p
            spine_norm = float(np.linalg.norm(spine))
            if spine_norm < 1e-6:
                return _project_so3(R_hint)
            z_axis = spine / spine_norm
            y_axis = l_sh - r_sh
            y_axis = y_axis - z_axis * float(np.dot(y_axis, z_axis))
            y_norm = float(np.linalg.norm(y_axis))
            if y_norm < 1e-6:
                y_axis = np.asarray(R_hint[:, 1], dtype=float)
                y_axis = y_axis - z_axis * float(np.dot(y_axis, z_axis))
                y_norm = float(np.linalg.norm(y_axis))
            if y_norm < 1e-6:
                return _project_so3(R_hint)
            y_axis /= y_norm
            x_axis = np.cross(y_axis, z_axis)
            x_norm = float(np.linalg.norm(x_axis))
            if x_norm < 1e-6:
                return _project_so3(R_hint)
            x_axis /= x_norm
            z_axis = np.cross(x_axis, y_axis)
            return _project_so3(np.column_stack([x_axis, y_axis, z_axis]))

        torso_ref_T = targets.get('torso_ref', None)
        torso_ref_R = pelvis_ref_R if torso_ref_T is None else np.asarray(torso_ref_T[:3, :3], dtype=float)
        torso_ref_p = (
            np.asarray(targets.get('torso_pos', pelvis_ref_p), dtype=float)
            if torso_ref_T is None else
            np.asarray(torso_ref_T[:3, 3], dtype=float)
        )
        torso_ref_R = _torso_rotation_from_body_points(torso_ref_R)
        if torso_ref_T is not None:
            targets['torso_ref'][:3, :3] = np.asarray(torso_ref_R, dtype=float)
        if torso_ref_T is not None:
            targets['torso_rel_rot_ref'] = pelvis_ref_R.T @ torso_ref_R
        else:
            targets['torso_rel_rot_ref'] = np.eye(3, dtype=float)
        torso_robot_rel = self.upper_body_robot_local_refs.get('torso_rel_pos', None)
        l_shoulder_robot_rel = self.upper_body_robot_local_refs.get('l_shoulder_rel_pos', None)
        r_shoulder_robot_rel = self.upper_body_robot_local_refs.get('r_shoulder_rel_pos', None)
        if torso_robot_rel is None or l_shoulder_robot_rel is None or r_shoulder_robot_rel is None:
            raise ValueError("BodyScaler requires robot-owned torso/shoulder local references")
        l_shoulder_rel_pos_ref = np.asarray(l_shoulder_robot_rel, dtype=float)
        r_shoulder_rel_pos_ref = np.asarray(r_shoulder_robot_rel, dtype=float)
        shoulder_mid_rel_ref = 0.5 * (l_shoulder_rel_pos_ref + r_shoulder_rel_pos_ref)
        pelvis_to_shoulder_ref = np.asarray(torso_robot_rel, dtype=float) + shoulder_mid_rel_ref
        pelvis_to_shoulder_len = float(np.linalg.norm(pelvis_to_shoulder_ref))
        data_l_shoulder = targets.get('l_arm_scale_anchor_pos', targets.get('l_shoulder_pos', None))
        data_r_shoulder = targets.get('r_arm_scale_anchor_pos', targets.get('r_shoulder_pos', None))
        if data_l_shoulder is not None and data_r_shoulder is not None and pelvis_to_shoulder_len > 1e-6:
            data_shoulder_mid = 0.5 * (
                np.asarray(data_l_shoulder, dtype=float) + np.asarray(data_r_shoulder, dtype=float)
            )
            data_spine = data_shoulder_mid - pelvis_ref_p
            data_spine_norm = float(np.linalg.norm(data_spine))
        else:
            data_spine = None
            data_spine_norm = 0.0
        if data_spine is not None and data_spine_norm > 1e-6:
            shoulder_mid_ref = pelvis_ref_p + data_spine * (pelvis_to_shoulder_len / data_spine_norm)
            torso_ref_p = shoulder_mid_ref - torso_ref_R @ shoulder_mid_rel_ref
        else:
            torso_ref_p = pelvis_ref_p + pelvis_ref_R @ np.asarray(torso_robot_rel, dtype=float)
        torso_rel_pos_ref = pelvis_ref_R.T @ (torso_ref_p - pelvis_ref_p)
        targets['torso_rel_pos_ref'] = np.asarray(torso_rel_pos_ref, dtype=float)
        targets['torso_pos'] = np.asarray(torso_ref_p, dtype=float)
        if torso_ref_T is not None:
            targets['torso_ref'][:3, 3] = np.asarray(torso_ref_p, dtype=float)

        targets['l_shoulder_pos'] = torso_ref_p + torso_ref_R @ l_shoulder_rel_pos_ref
        targets['r_shoulder_pos'] = torso_ref_p + torso_ref_R @ r_shoulder_rel_pos_ref
        targets['l_shoulder_rel_pos_ref'] = l_shoulder_rel_pos_ref
        targets['r_shoulder_rel_pos_ref'] = r_shoulder_rel_pos_ref
        # Reattach the scaled elbow target to the robot-owned shoulder so elbow and wrist targets share the robot arm-length contract.
        for side in ('l', 'r'):
            elbow_key = f'{side}_elbow_pos'
            anchor_key = f'{side}_arm_scale_anchor_pos'
            shoulder_key = f'{side}_shoulder_pos'
            elbow = targets.get(elbow_key, None)
            data_anchor = targets.get(anchor_key, None)
            robot_shoulder = targets.get(shoulder_key, None)
            if (
                elbow is None
                or data_anchor is None
                or robot_shoulder is None
            ):
                continue
            targets[elbow_key] = (
                np.asarray(robot_shoulder, dtype=float)
                + np.asarray(elbow, dtype=float)
                - np.asarray(data_anchor, dtype=float)
            )
        targets['l_elbow_rel_pos_ref'] = _local_pos(torso_ref_R, torso_ref_p, targets.get('l_elbow_pos', None))
        targets['r_elbow_rel_pos_ref'] = _local_pos(torso_ref_R, torso_ref_p, targets.get('r_elbow_pos', None))

        def _wrist_ref_from_data(wrist_T_raw, arm_scale_key):
            if wrist_T_raw is None:
                return None
            if self.source_dataset in {'HUMOTO', 'GRAB'}:
                m = _map_articulated_source_hand_pose(wrist_T_raw, d.get(f'{arm_scale_key}_fingers_chain', None), arm_scale_key, self.source_hand_semantic_basis_local[arm_scale_key], self.hand_semantic_basis_local[arm_scale_key], self.palm_proxy_local[arm_scale_key])
            else:
                m = np.array(wrist_T_raw, dtype=float, copy=True)
                m[:3, :3] = m[:3, :3] @ self.wrist_axis_map[arm_scale_key]
            return m @ self.arm_endpoint_to_hand[arm_scale_key]

        if self.source_dataset == 'OMOMO':
            l_wrist_ref, l_palm_ref = _map_omomo_wrist_and_palm_targets(d.get('LeftHand_T', None), d.get('LeftPalm_T', None), self.wrist_axis_map['l'], self.hand_semantic_basis_local['l'])
            r_wrist_ref, r_palm_ref = _map_omomo_wrist_and_palm_targets(d.get('RightHand_T', None), d.get('RightPalm_T', None), self.wrist_axis_map['r'], self.hand_semantic_basis_local['r'])
        else:
            l_wrist_ref, r_wrist_ref = _wrist_ref_from_data(d.get('LeftHand_T', None), 'l'), _wrist_ref_from_data(d.get('RightHand_T', None), 'r')
            l_palm_ref = r_palm_ref = None
        targets['l_wrist_ref'] = (
            None if l_wrist_ref is None else np.asarray(l_wrist_ref, dtype=float).copy()
        )
        targets['r_wrist_ref'] = (
            None if r_wrist_ref is None else np.asarray(r_wrist_ref, dtype=float).copy()
        )
        targets['l_palm_proxy_local'] = np.array(self.palm_proxy_local['l'], dtype=float)
        targets['r_palm_proxy_local'] = np.array(self.palm_proxy_local['r'], dtype=float)
        if self.source_dataset == 'OMOMO':
            targets['l_hand_semantic_basis_local'] = np.asarray(self.hand_semantic_basis_local['l'], dtype=float).copy()
            targets['r_hand_semantic_basis_local'] = np.asarray(self.hand_semantic_basis_local['r'], dtype=float).copy()
            targets['l_palm_ref'] = np.asarray(l_palm_ref, dtype=float).copy()
            targets['r_palm_ref'] = np.asarray(r_palm_ref, dtype=float).copy()

        def _build_palm_proxy_ref(wrist_ref_mat, side):
            if wrist_ref_mat is None:
                return None
            return (
                np.asarray(wrist_ref_mat[:3, 3], dtype=float) +
                np.asarray(wrist_ref_mat[:3, :3], dtype=float) @ np.asarray(self.palm_proxy_local[side], dtype=float)
            )

        obj_raw = d.get('obj_pose', None)
        if obj_raw is not None:
            targets['obj_pose'] = np.array(obj_raw, dtype=float, copy=True)
        else:
            targets['obj_pose'] = None

        def _copy_tip_targets(tips_raw):
            if tips_raw is None:
                return None
            out = {}
            for finger, mat in tips_raw.items():
                out[finger] = None if mat is None else np.array(mat, dtype=float, copy=True)
            return out

        def _copy_chain_targets(chain_raw):
            if chain_raw is None:
                return None
            out = {}
            for finger, chain in chain_raw.items():
                if not chain:
                    continue
                chain_out = {}
                for label, mat in chain.items():
                    chain_out[label] = None if mat is None else np.array(mat, dtype=float, copy=True)
                if chain_out:
                    out[finger] = chain_out
            return out


        wrist_only = self.source_dataset in ('OMOMO', 'LAFAN1')
        l_tips_true_raw = None if wrist_only else _copy_tip_targets(d.get('l_fingers_tips', None))
        r_tips_true_raw = None if wrist_only else _copy_tip_targets(d.get('r_fingers_tips', None))
        l_chain_true_raw = None if wrist_only else _copy_chain_targets(d.get('l_fingers_chain', None))
        r_chain_true_raw = None if wrist_only else _copy_chain_targets(d.get('r_fingers_chain', None))
        l_hand_shape_joints = None if wrist_only else _copy_chain_targets(d.get('l_hand_shape_joints', None))
        r_hand_shape_joints = None if wrist_only else _copy_chain_targets(d.get('r_hand_shape_joints', None))

        def _palm_proxy_from_chain_or_wrist(wrist_ref_mat, chain_world, side):
            if wrist_ref_mat is None:
                return None
            palm = _semantic_palm_center_world(
                np.asarray(wrist_ref_mat[:3, 3], dtype=float),
                chain_world,
                side=side,
            )
            if palm is not None:
                return np.asarray(palm, dtype=float)
            return _build_palm_proxy_ref(wrist_ref_mat, side)

        if self.source_dataset == 'OMOMO':
            targets['l_palm_proxy_ref'] = np.asarray(l_palm_ref, dtype=float)[:3, 3].copy()
            targets['r_palm_proxy_ref'] = np.asarray(r_palm_ref, dtype=float)[:3, 3].copy()
        elif self.source_dataset in {'HUMOTO', 'GRAB'}:
            targets['l_palm_proxy_ref'] = _build_palm_proxy_ref(l_wrist_ref, 'l')
            targets['r_palm_proxy_ref'] = _build_palm_proxy_ref(r_wrist_ref, 'r')
        else:
            targets['l_palm_proxy_ref'] = _palm_proxy_from_chain_or_wrist(l_wrist_ref, l_chain_true_raw or l_hand_shape_joints, 'l')
            targets['r_palm_proxy_ref'] = _palm_proxy_from_chain_or_wrist(r_wrist_ref, r_chain_true_raw or r_hand_shape_joints, 'r')

        targets['l_fingers_tips_true'] = l_tips_true_raw
        targets['r_fingers_tips_true'] = r_tips_true_raw
        targets['l_fingers_chain_true'] = l_chain_true_raw
        targets['r_fingers_chain_true'] = r_chain_true_raw
        targets['l_hand_shape_joints'] = l_hand_shape_joints
        targets['r_hand_shape_joints'] = r_hand_shape_joints

        def _arm_scaled_endpoint_pos(elbow_data_key, wrist_data_key, side):
            elbow_data = d.get(elbow_data_key, None)
            wrist_data = np.asarray(targets[f'{side}_wrist_ref'][:3, 3], dtype=float) if self.source_dataset in {'HUMOTO', 'GRAB'} else d.get(wrist_data_key, None)
            elbow_scaled = targets.get(f'{side}_elbow_pos', None)
            if elbow_data is None or wrist_data is None or elbow_scaled is None:
                raise ValueError(f"BodyScaler articulated {side} arm geometry requires elbow data, wrist data, and the scaled elbow target")
            return np.asarray(elbow_scaled, dtype=float).reshape(3) + (np.asarray(wrist_data, dtype=float).reshape(3) - np.asarray(elbow_data, dtype=float).reshape(3)) * float(s[f'{side}_forearm_scale'])

        for side, elbow_data_key, wrist_data_key in (('l', 'L_Elbow_p', 'LeftHand_p'), ('r', 'R_Elbow_p', 'RightHand_p')):
            endpoint_world = _arm_scaled_endpoint_pos(elbow_data_key, wrist_data_key, side)
            targets[f'{side}_arm_endpoint_scaled_pos'] = endpoint_world.copy()
            targets[f'{side}_arm_endpoint_rel_pos_ref'] = _local_pos(torso_ref_R, torso_ref_p, endpoint_world)
            targets[f'{side}_arm_endpoint_frame'] = str(self.arm_scale_endpoint_frame[side])

        if self.source_dataset in ('HUMOTO', 'GRAB', 'LAFAN1', 'OMOMO'):
            def _arm_scaled_wrist_ref(wrist_ref_mat, side):
                if wrist_ref_mat is None:
                    raise ValueError(f"BodyScaler articulated {side} wrist scaling requires the mapped wrist pose")
                out = np.asarray(wrist_ref_mat, dtype=float).copy()
                endpoint_to_hand = self.arm_endpoint_to_hand[side]
                endpoint_target = out @ self.arm_hand_to_endpoint[side]
                endpoint_target[:3, 3] = np.asarray(targets[f'{side}_arm_endpoint_scaled_pos'], dtype=float)
                return endpoint_target @ endpoint_to_hand

            def _translate_tip_targets(tips, delta):
                if tips is None:
                    return None
                out = _copy_tip_targets(tips)
                for pose in out.values():
                    if pose is not None:
                        pose[:3, 3] += delta
                return out

            def _translate_chain_targets(chain, delta):
                if chain is None:
                    return None
                out = _copy_chain_targets(chain)
                for finger_chain in out.values():
                    for pose in finger_chain.values():
                        if pose is not None:
                            pose[:3, 3] += delta
                return out

            l_wrist_scaled_ref = _arm_scaled_wrist_ref(l_wrist_ref, 'l')
            r_wrist_scaled_ref = _arm_scaled_wrist_ref(r_wrist_ref, 'r')
            l_delta = np.zeros(3, dtype=float) if l_wrist_ref is None or l_wrist_scaled_ref is None else np.asarray(l_wrist_scaled_ref[:3, 3] - l_wrist_ref[:3, 3], dtype=float)
            r_delta = np.zeros(3, dtype=float) if r_wrist_ref is None or r_wrist_scaled_ref is None else np.asarray(r_wrist_scaled_ref[:3, 3] - r_wrist_ref[:3, 3], dtype=float)
            l_tips_scaled = _translate_tip_targets(l_tips_true_raw, l_delta)
            r_tips_scaled = _translate_tip_targets(r_tips_true_raw, r_delta)
            l_chain_scaled = _translate_chain_targets(l_chain_true_raw, l_delta)
            r_chain_scaled = _translate_chain_targets(r_chain_true_raw, r_delta)
            targets['l_wrist_scaled_ref'] = l_wrist_scaled_ref
            targets['r_wrist_scaled_ref'] = r_wrist_scaled_ref
            if self.source_dataset == 'LAFAN1':
                torso_ref = np.asarray(targets['torso_ref'], dtype=float)
                torso_ref_inv = np.linalg.inv(torso_ref)
                for side, wrist_scaled_ref in (('l', l_wrist_scaled_ref), ('r', r_wrist_scaled_ref)):
                    targets[f'{side}_wrist_torso_ref'] = torso_ref_inv @ np.asarray(wrist_scaled_ref, dtype=float)
            targets['l_palm_proxy_scaled_ref'] = _build_palm_proxy_ref(l_wrist_scaled_ref, 'l') if self.source_dataset in {'HUMOTO', 'GRAB'} else _palm_proxy_from_chain_or_wrist(l_wrist_scaled_ref, l_chain_scaled, 'l')
            targets['r_palm_proxy_scaled_ref'] = _build_palm_proxy_ref(r_wrist_scaled_ref, 'r') if self.source_dataset in {'HUMOTO', 'GRAB'} else _palm_proxy_from_chain_or_wrist(r_wrist_scaled_ref, r_chain_scaled, 'r')
            targets['l_fingers_tips_scaled'] = l_tips_scaled
            targets['r_fingers_tips_scaled'] = r_tips_scaled
            targets['l_fingers_chain_scaled'] = l_chain_scaled
            targets['r_fingers_chain_scaled'] = r_chain_scaled

        targets['foot_optimization_contract'] = 'support_aware'
        targets['final_arm_tracking_frame'] = 'world'
        targets['final_finger_optimization_contract'] = 'neutral' if self.source_dataset == 'LAFAN1' else 'articulated'
        targets['final_self_collision_geometry'] = 'exact_arm_wrist' if self.source_dataset == 'LAFAN1' else 'primitive_arm_hand'
        targets['final_ground_clearance_contract'] = 'preserve_macro_arm_wrist' if self.source_dataset == 'LAFAN1' else 'none'
        return targets
