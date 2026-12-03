#!/usr/bin/env python3
"""Export HUMOTO motion in the generalized training format.

This module consumes the current decouple/refine trajectory contract. It does
not rerun retargeting or recompute object/contact semantics.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]

import numpy as np
import pinocchio as pin

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF, dexterous_finger_identity, load_inspire_mimic_rules, load_robot_semantics

from motion.foot_state_utils import SOURCE_FOOT_STATE_CONTRACT, SOURCE_SOLE_STICK_SCHEDULE_CONTRACT, validate_sole_stick_episode_tracks
from geometry.humoto_object_sdf import resolve_object_mesh_path
from utils.trajectory_io import _extract_joint_names, build_trajectory_payload, decouple_trajectory_npz_path, trajectory_npz_path


FINGERTIP_NAMES = ("thumb", "index", "middle", "ring", "pinky")

def robot_training_schema(urdf_path: str):
    model = pin.buildModelFromUrdf(str(urdf_path), pin.JointModelFreeFlyer())
    semantics = load_robot_semantics(str(urdf_path), model=model)
    upper = set(semantics.require_joint_group('l_arm') + semantics.require_joint_group('r_arm') + semantics.require_joint_group('fingers'))
    names = [str(name) for name in model.names[2:] if name not in upper]
    finger_order = ('index', 'middle', 'pinky', 'ring', 'thumb')
    for side in ('l', 'r'):
        names.extend(semantics.require_joint_group(f'{side}_arm'))
        names.extend(sorted(semantics.require_joint_group(f'{side}_fingers'), key=lambda name: (finger_order.index(dexterous_finger_identity(name)[1]), int(model.joints[model.getJointId(name)].idx_q))))
    if len(names) != 53 or set(names) != set(model.names[2:]):
        raise ValueError('G1 training output requires 29 body and 24 articulated hand coordinates')
    mimics = load_inspire_mimic_rules(urdf_path)
    return tuple(names), mimics, semantics.contact_target_link_names('l'), semantics.contact_target_link_names('r')


GENERALIZED_JOINT_NAMES, MIMIC_JOINT_RULES, LEFT_TARGET_LINK_NAMES, RIGHT_TARGET_LINK_NAMES = robot_training_schema(DEFAULT_G1_DEXTEROUS_URDF)
TRAINING_SAVE_FPS = 50.0
WORLD_FRAME_CONTRACT = "solver_world_v1"
CONTACT_THRESHOLD_M = np.float32(0.03)
CONTACT_MIN_DURATION_SEC = 3.0 / 30.0


def contact_min_run(fps: float) -> int:
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps}")
    return max(1, int(np.ceil(CONTACT_MIN_DURATION_SEC * fps - 1e-12)))


GENERALIZED_MOTION_KEYS = (
    "contact_activity_left",
    "contact_activity_right",
    "contact_distance_left",
    "contact_distance_right",
    "contact_object_index_left",
    "contact_object_index_right",
    "contact_representation",
    "contact_role_mask_left",
    "contact_role_mask_right",
    "contact_schedule",
    "contact_source",
    "contact_target_frame",
    "contact_target_link_names_left",
    "contact_target_link_names_right",
    "contact_target_local_pos_left",
    "contact_target_local_pos_left_tip",
    "contact_target_local_pos_right",
    "contact_target_local_pos_right_tip",
    "contact_target_mask_left",
    "contact_target_mask_right",
    "contact_target_pos_left",
    "contact_target_pos_left_obj",
    "contact_target_pos_left_tip",
    "contact_target_pos_left_world",
    "contact_target_pos_right",
    "contact_target_pos_right_obj",
    "contact_target_pos_right_tip",
    "contact_target_pos_right_world",
    "contact_target_source",
    "contact_target_valid_left",
    "contact_target_valid_right",
    "contact_truth_left",
    "contact_truth_right",
    "difficulty_level",
    "dt",
    "fingertip_frame",
    "fingertip_names",
    "fingertip_pos_left_obj",
    "fingertip_pos_left_world",
    "fingertip_pos_right_obj",
    "fingertip_pos_right_world",
    "fingertip_source",
    "fps",
    "frame_cap",
    "frame_start",
    "full_frame_count",
    "grasp_mode",
    "ground_zero_applied",
    "hand_role",
    "is_bimanual",
    "joint_names",
    "joint_pos",
    "joint_vel",
    "object_ang_vel",
    "object_contact_mask",
    "object_demo_scale",
    "object_is_manipulated",
    "object_lin_vel",
    "object_manipulation_source",
    "object_mass",
    "object_mass_source",
    "object_mesh_extents",
    "object_mesh_paths",
    "object_motion_mask",
    "object_names",
    "object_active",
    "object_pos",
    "object_quat",
    "object_rotation_range_deg",
    "object_scale",
    "object_size",
    "object_size_frame",
    "object_translation_range_m",
    "quaternion_order",
    "resample_ratio",
    "retime_source_indices",
    "retimed_frame_count",
    "retimed_window_end",
    "retimed_window_start",
    "root_ang_vel",
    "root_lin_vel",
    "root_pos",
    "root_quat",
    "sample_quality",
    "solver_world_from_source",
    "source_foot_state_contract",
    "source_foot_sole_stick_contract",
    "source_l_foot_sole_stick_active",
    "source_l_foot_sole_stick_episode_id",
    "source_r_foot_sole_stick_active",
    "source_r_foot_sole_stick_episode_id",
    "source_fps",
    "source_frame_count",
    "task_family",
    "world_canonical_heading_applied",
    "world_canonical_heading_pivot",
    "world_canonical_heading_transform",
    "world_canonical_heading_yaw_deg",
    "world_frame_contract",
    "world_z_shift_applied",
)

GENERALIZED_PROVENANCE_KEYS = {
    "object_collision_enabled",
    "motion_source",
    "source_dataset",
    "source_seq_name",
    "hand_source",
    "intermimic_hand_shape_contract",
    "intermimic_fingertip_contract",
    "omomo_split",
    "source_motion_sha256",
    "robot_key",
    "robot_model_sha256",
    "robot_model_path",
    "grab_smplx_model_path",
    "grab_smplx_model_sha256",
    "grab_subject_template_path",
    "grab_subject_template_sha256",
    "grab_scene_object_mesh_paths",
    "grab_scene_object_mesh_sha256",
    "scene_scaled_requested",
    "scene_scaled_effective",
    "scene_scaling_policy",
    "scene_reachability_report",
    "body_scaler_applied",
    "hand_position_track_policy",
    "l_position_track_mode",
    "l_position_track_alpha",
    "r_position_track_mode",
    "r_position_track_alpha",
    "foot_optimization_contract",
    "foot_lock_point_mode",
    "intermimic_joint_names",
    "intermimic_alignment_transform",
    "intermimic_alignment_max_rotation_error_deg",
    "intermimic_alignment_max_object_error_m",
    "intermimic_alignment_max_body_error_m",
    "intermimic_alignment_mean_body_error_m",
    "intermimic_palm_frame_source",
    "intermimic_palm_frame_axes",
    "intermimic_l_palm_min_forward_span_m",
    "intermimic_l_palm_min_lateral_span_m",
    "intermimic_l_palm_max_step_deg",
    "intermimic_r_palm_min_forward_span_m",
    "intermimic_r_palm_min_lateral_span_m",
    "intermimic_r_palm_max_step_deg",
    "scene_reconstruction_applied",
    "scene_reconstruction_contract",
    "scene_scale",
    "scene_ground_z",
    "scene_xy_scale_origin",
    "scene_physical_object_scale_unchanged",
    "scene_demo_object_scale_factor",
    "scene_human_scaling",
    "scene_object_translation_scaling",
    "omomo_source_subject",
    "omomo_source_height_m",
    "omomo_target_robot_height_m",
    "omomo_scene_scale_source",
    "grab_source_subject",
    "grab_source_height_m",
    "grab_target_robot_height_m",
    "grab_scene_scale_source",
    "grab_scene_scale_anchor",
    "humoto_source_height_m",
    "humoto_target_robot_height_m",
    "humoto_scene_scale_source",
    "humoto_scene_scale_anchor",
    "omomo_micro_applied",
    "omomo_prefinal_hand_pose",
    "omomo_prefinal_finger_max_neutral_deviation",
    "intermimic_body_contact_source",
    "omomo_object_sdf_source",
    "omomo_macro_body_object_collision_mode",
    "omomo_solver_object_geometry_scale",
    "omomo_final_arm_wrist_object_soft_clearance_m",
    "omomo_final_arm_wrist_object_hard_boundary_enabled",
    "omomo_final_object_collision_mode",
    "omomo_final_hand_collision_geometry",
    "omomo_final_wrist_arm_collision_geometry",
    "stage12_l_foot_xy_lock_active",
    "stage12_l_foot_xy_lock_episode_id",
    "stage12_l_foot_xy_lock_point_mode",
    "stage12_r_foot_xy_lock_active",
    "stage12_r_foot_xy_lock_episode_id",
    "stage12_r_foot_xy_lock_point_mode",
}


def _as_float32(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _scalar_f32(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _scalar_f64(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def _scalar_i32(value) -> np.ndarray:
    return np.asarray(value, dtype=np.int32)


def _string_scalar(value: object) -> np.ndarray:
    return np.asarray(str(value))


def _quat_order_value(value, default: str = "xyzw") -> str:
    if value is None:
        return default
    try:
        arr = np.asarray(value)
        if arr.size <= 0:
            return default
        order = str(arr.reshape(-1)[0]).strip().lower()
    except Exception:
        return default
    return order if order in {"xyzw", "wxyz"} else default


def _quat_to_xyzw(quat: np.ndarray, order: str = "xyzw") -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Quaternion last dim must be 4, got {q.shape}")
    if _quat_order_value(order) == "wxyz":
        return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)
    return q.copy()


def _enforce_generalized_joint_schema(joint_names: np.ndarray, joint_pos: np.ndarray, *, urdf_path: str = DEFAULT_G1_DEXTEROUS_URDF) -> tuple[np.ndarray, np.ndarray]:
    expected, mimics, _, _ = robot_training_schema(urdf_path)
    names = [str(x) for x in np.asarray(joint_names, dtype=str).reshape(-1).tolist()]
    pos = np.asarray(joint_pos, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != len(names) or len(set(names)) != len(names) or set(names) != set(expected) or not np.all(np.isfinite(pos)):
        raise ValueError(f'joint_pos must contain exactly the finite coordinates of {urdf_path}')
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    for child, parent, scale, offset in mimics:
        if not np.allclose(pos[:, name_to_idx[child]], scale * pos[:, name_to_idx[parent]] + offset, rtol=0.0, atol=1e-10):
            raise ValueError(f'Saved trajectory violates the URDF mimic relation for {child}')
    return np.asarray(expected, dtype=str), pos[:, [name_to_idx[name] for name in expected]].copy()


def _finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    vel = np.zeros_like(arr, dtype=np.float64)
    if arr.shape[0] <= 1 or dt <= 0.0:
        return vel.astype(np.float32)
    vel[0] = (arr[1] - arr[0]) / dt
    vel[-1] = (arr[-1] - arr[-2]) / dt
    if arr.shape[0] > 2:
        vel[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * dt)
    return vel.astype(np.float32)


def _finite_difference64(values: np.ndarray, dt: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    vel = np.zeros_like(arr, dtype=np.float64)
    if arr.shape[0] <= 1 or dt <= 0.0:
        return vel
    vel[0] = (arr[1] - arr[0]) / dt
    vel[-1] = (arr[-1] - arr[-2]) / dt
    if arr.shape[0] > 2:
        vel[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * dt)
    return vel


def _normalize_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(4).copy()
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


def _align_quat_xyzw(quats: np.ndarray) -> np.ndarray:
    out = np.asarray(quats, dtype=np.float64).copy()
    if out.shape[0] == 0:
        return out
    out[0] = _normalize_quat_xyzw(out[0])
    for idx in range(1, out.shape[0]):
        out[idx] = _normalize_quat_xyzw(out[idx])
        if float(np.dot(out[idx - 1], out[idx])) < 0.0:
            out[idx] *= -1.0
    return out


def _quat_conjugate_xyzw(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_multiply_xyzw(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.asarray(q_a, dtype=np.float64).reshape(4)
    bx, by, bz, bw = np.asarray(q_b, dtype=np.float64).reshape(4)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _quat_delta_to_omega_xyzw(quat_a: np.ndarray, quat_b: np.ndarray, dt: float) -> np.ndarray:
    if dt <= 0.0:
        return np.zeros(3, dtype=np.float64)
    q_rel = _quat_multiply_xyzw(_quat_conjugate_xyzw(quat_a), quat_b)
    q_rel = _normalize_quat_xyzw(q_rel)
    vec = q_rel[:3]
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * float(np.arctan2(vec_norm, q_rel[3]))
    if angle > np.pi:
        angle -= 2.0 * np.pi
    return (vec / vec_norm) * (angle / dt)


def _angular_velocity_from_quats_xyzw(quats_xyzw: np.ndarray, dt: float) -> np.ndarray:
    quats = _align_quat_xyzw(quats_xyzw)
    omega = np.zeros((quats.shape[0], 3), dtype=np.float64)
    if quats.shape[0] <= 1 or dt <= 0.0:
        return omega.astype(np.float32)
    omega[0] = _quat_delta_to_omega_xyzw(quats[0], quats[1], dt)
    omega[-1] = _quat_delta_to_omega_xyzw(quats[-2], quats[-1], dt)
    for idx in range(1, quats.shape[0] - 1):
        omega[idx] = _quat_delta_to_omega_xyzw(quats[idx - 1], quats[idx + 1], 2.0 * dt)
    return omega.astype(np.float32)


def _xyzw_to_wxyz(quats_xyzw: np.ndarray) -> np.ndarray:
    q = _align_quat_xyzw(quats_xyzw)
    return np.concatenate([q[:, 3:4], q[:, :3]], axis=1).astype(np.float32)


def _wxyz_to_xyzw_quat_array(quats_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quats_wxyz, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Quaternion last dim must be 4, got {q.shape}")
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def _scale_vertices_meters(vertices: np.ndarray) -> np.ndarray:
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] <= 0:
        raise ValueError(f"mesh vertices must have shape (N, 3), got {verts.shape}")
    extents = verts.max(axis=0) - verts.min(axis=0)
    if float(np.linalg.norm(extents)) > 5.0:
        verts = verts * 0.001
    return verts.astype(np.float32)


def _load_ply_vertices(mesh_path: str) -> np.ndarray:
    with open(mesh_path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {mesh_path}")
            text = line.decode("ascii", errors="strict").strip()
            header.append(text)
            if text == "end_header":
                break

        fmt = None
        vertex_count = None
        vertex_props = []
        section = None
        for text in header:
            parts = text.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                section = parts[1]
                if section == "vertex":
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and section == "vertex":
                vertex_props.append((parts[1], parts[2]))

        if vertex_count is None:
            raise ValueError(f"PLY file has no vertices: {mesh_path}")
        prop_names = [name for _, name in vertex_props]
        x_idx, y_idx, z_idx = (prop_names.index(name) for name in ("x", "y", "z"))

        if fmt == "ascii":
            rows = []
            for _ in range(vertex_count):
                rows.append([float(x) for x in f.readline().decode("ascii").split()])
            return np.asarray([[r[x_idx], r[y_idx], r[z_idx]] for r in rows], dtype=np.float64)

        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format {fmt!r}: {mesh_path}")

        dtype_map = {
            "float": "<f4",
            "float32": "<f4",
            "double": "<f8",
            "float64": "<f8",
            "uchar": "u1",
            "uint8": "u1",
            "char": "i1",
            "int8": "i1",
            "short": "<i2",
            "int16": "<i2",
            "ushort": "<u2",
            "uint16": "<u2",
            "int": "<i4",
            "int32": "<i4",
            "uint": "<u4",
            "uint32": "<u4",
        }
        dtype = np.dtype([(name, dtype_map[prop_type]) for prop_type, name in vertex_props])
        raw = f.read(vertex_count * dtype.itemsize)
        data = np.frombuffer(raw, dtype=dtype, count=vertex_count)
        return np.stack([data[prop_names[x_idx]], data[prop_names[y_idx]], data[prop_names[z_idx]]], axis=1).astype(np.float64)


def _load_obj_vertices(mesh_path: str) -> np.ndarray:
    vertices = []
    with open(mesh_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("v "):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not vertices:
        raise ValueError(f"No OBJ vertices found in {mesh_path}")
    return np.asarray(vertices, dtype=np.float64)


def _load_obj_vertices_meters(mesh_path: str) -> np.ndarray:
    ext = Path(mesh_path).suffix.lower()
    if ext == ".obj":
        return _scale_vertices_meters(_load_obj_vertices(mesh_path))
    if ext == ".ply":
        return _scale_vertices_meters(_load_ply_vertices(mesh_path))
    raise ValueError(f"Unsupported mesh vertex format {ext!r}: {mesh_path}")


def _read_object_mass(root: Path, object_name: str, default: float) -> float:
    yaml_path = root / "objects" / object_name / f"{object_name}.yaml"
    if not yaml_path.exists():
        return float(default)
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("weight:"):
            continue
        try:
            return float(stripped.split(":", 1)[1].strip())
        except ValueError:
            return float(default)
    return float(default)


def _remove_short_runs(mask: np.ndarray, min_run: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    if min_run <= 1 or out.shape[0] == 0:
        return out
    if out.ndim != 2:
        raise ValueError(f"mask must have shape (T, K), got {out.shape}")
    for col in range(out.shape[1]):
        values = out[:, col]
        start = 0
        while start < values.shape[0]:
            end = start + 1
            while end < values.shape[0] and values[end] == values[start]:
                end += 1
            if values[start] and end - start < min_run:
                values[start:end] = False
            start = end
        out[:, col] = values
    return out


def _value_string(value: object, default: str = "") -> str:
    if value is None:
        return default
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    if arr.size <= 0:
        return default
    return str(arr.reshape(-1)[0])


def _mapping_string(mapping: dict, key: str, default: str = "") -> str:
    if mapping is None or key not in mapping:
        return default
    return _value_string(mapping[key], default=default)


def _mapping_float(mapping: dict, key: str, default: float = 0.0) -> float:
    if mapping is None or key not in mapping:
        return float(default)
    arr = np.asarray(mapping[key], dtype=np.float64)
    if arr.size <= 0:
        return float(default)
    return float(arr.reshape(-1)[0])


def _mapping_bool(mapping: dict, key: str, default: bool = False) -> bool:
    if mapping is None or key not in mapping:
        return bool(default)
    arr = np.asarray(mapping[key])
    if arr.size <= 0:
        return bool(default)
    return bool(arr.reshape(-1)[0])


def _mapping_value(mapping, key: str, default=None):
    if mapping is None or key not in mapping:
        return default
    return mapping[key]


def _align_time_object_quats_xyzw(quats_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(quats_xyzw, dtype=np.float64)
    if q.ndim != 3 or q.shape[-1] != 4:
        raise ValueError(f"object quaternions must have shape (T, N, 4), got {q.shape}")
    out = np.zeros_like(q, dtype=np.float64)
    for object_idx in range(q.shape[1]):
        out[:, object_idx] = _align_quat_xyzw(q[:, object_idx])
    return out


def _time_object_xyzw_to_wxyz(quats_xyzw: np.ndarray) -> np.ndarray:
    q = _align_time_object_quats_xyzw(quats_xyzw)
    return np.concatenate([q[..., 3:4], q[..., :3]], axis=-1).astype(np.float32)


def _time_object_angular_velocity(quats_xyzw: np.ndarray, dt: float) -> np.ndarray:
    q = _align_time_object_quats_xyzw(quats_xyzw)
    out = np.zeros(q.shape[:2] + (3,), dtype=np.float32)
    for object_idx in range(q.shape[1]):
        out[:, object_idx] = _angular_velocity_from_quats_xyzw(q[:, object_idx], dt)
    return out


def _multi_object_motion_metrics(
    object_pos: np.ndarray,
    object_quat_xyzw: np.ndarray,
    object_lin_vel: np.ndarray,
    object_ang_vel: np.ndarray,
) -> dict:
    pos = np.asarray(object_pos, dtype=np.float64)
    quat = _align_time_object_quats_xyzw(object_quat_xyzw)
    lin_vel = np.asarray(object_lin_vel, dtype=np.float64)
    ang_vel = np.asarray(object_ang_vel, dtype=np.float64)
    translation_range = np.linalg.norm(np.ptp(pos, axis=0), axis=1)
    reference = quat[0]
    dots = np.abs(np.einsum("tni,ni->tn", quat, reference))
    rotation_from_start = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
    rotation_range_deg = np.degrees(np.max(rotation_from_start, axis=0))
    manipulated = (translation_range > 0.02) | (rotation_range_deg > 5.0)
    moving = (np.linalg.norm(lin_vel, axis=2) > 0.01) | (
        np.linalg.norm(ang_vel, axis=2) > np.deg2rad(2.0)
    )
    min_run = contact_min_run(TRAINING_SAVE_FPS)
    moving = _remove_short_runs(moving, min_run=min_run)
    return {
        "object_translation_range_m": translation_range.astype(np.float32),
        "object_rotation_range_deg": rotation_range_deg.astype(np.float32),
        "object_is_manipulated": manipulated.astype(np.bool_),
        "object_motion_mask": moving.astype(np.float32),
        "object_manipulation_source": _string_scalar(
            "sequence_pose_motion_translation_gt_0.02m_or_rotation_gt_5deg"
        ),
    }


def _multi_object_payload_from_mapping(
    mapping,
    *,
    root: Path,
    seq: str,
    target_count: int,
    dt: float,
) -> dict:
    names = np.asarray(_mapping_value(mapping, "scene_object_names", []), dtype=str).reshape(-1)
    mesh_paths = np.asarray(_mapping_value(mapping, "scene_object_mesh_paths", []), dtype=object).reshape(-1)
    pos_object_major = np.asarray(_mapping_value(mapping, "scene_object_pos", None), dtype=np.float64)
    quat_object_major = np.asarray(_mapping_value(mapping, "scene_object_quat", None), dtype=np.float64)
    object_count = int(names.shape[0])
    if object_count <= 0:
        raise ValueError("scene_object_names must contain every object in the sequence")
    if mesh_paths.shape != (object_count,):
        raise ValueError(f"scene_object_mesh_paths shape {mesh_paths.shape} != {(object_count,)}")
    if pos_object_major.shape != (object_count, target_count, 3):
        raise ValueError(
            f"scene_object_pos shape {pos_object_major.shape} != {(object_count, target_count, 3)}"
        )
    if quat_object_major.shape != (object_count, target_count, 4):
        raise ValueError(
            f"scene_object_quat shape {quat_object_major.shape} != {(object_count, target_count, 4)}"
        )
    quat_order = _mapping_string(mapping, "scene_object_quat_order", "")
    if quat_order not in {"xyzw", "wxyz"}:
        raise ValueError("scene_object_quat_order must explicitly be xyzw or wxyz")
    quat_object_major_xyzw = _quat_to_xyzw(quat_object_major, order=quat_order)
    object_pos = np.swapaxes(pos_object_major, 0, 1).copy()
    scale_object_major = np.asarray(
        _mapping_value(
            mapping,
            "scene_object_scale",
            np.ones((object_count, target_count), dtype=np.float64),
        ),
        dtype=np.float64,
    )
    demo_scale_object_major = np.asarray(
        _mapping_value(
            mapping,
            "scene_object_demo_scale",
            scale_object_major,
        ),
        dtype=np.float64,
    )
    active_object_major = np.asarray(
        _mapping_value(
            mapping,
            "scene_object_active",
            np.ones((object_count, target_count), dtype=bool),
        ),
        dtype=bool,
    )
    if scale_object_major.shape != (object_count, target_count):
        raise ValueError(
            "scene_object_scale must have shape "
            f"{(object_count, target_count)}, got {scale_object_major.shape}"
        )
    if demo_scale_object_major.shape != (object_count, target_count):
        raise ValueError(
            "scene_object_demo_scale must have shape "
            f"{(object_count, target_count)}, got "
            f"{demo_scale_object_major.shape}"
        )
    if active_object_major.shape != (object_count, target_count):
        raise ValueError(
            "scene_object_active must have shape "
            f"{(object_count, target_count)}, got {active_object_major.shape}"
        )
    if (
        not np.all(np.isfinite(scale_object_major))
        or not np.all(np.isfinite(demo_scale_object_major))
        or np.any(scale_object_major < 0.0)
        or np.any(demo_scale_object_major < 0.0)
        or np.any(active_object_major & (scale_object_major <= 0.0))
        or np.any(
            active_object_major
            & (demo_scale_object_major <= 0.0)
        )
    ):
        raise ValueError(
            "physical/demo scene object scale must be non-negative and "
            "positive while active"
        )
    object_scale = np.swapaxes(scale_object_major, 0, 1).copy()
    object_demo_scale = np.swapaxes(
        demo_scale_object_major,
        0,
        1,
    ).copy()
    object_active = np.swapaxes(active_object_major, 0, 1).copy()
    collision_enabled = np.asarray(_mapping_value(mapping, "scene_object_collision_enabled", np.ones_like(active_object_major, dtype=bool)))
    if collision_enabled.dtype.kind != "b" or collision_enabled.shape != active_object_major.shape:
        raise ValueError("scene_object_collision_enabled must be boolean and match scene_object_active")
    object_quat_xyzw = _align_time_object_quats_xyzw(
        np.swapaxes(quat_object_major_xyzw, 0, 1)
    )
    object_lin_vel = _finite_difference(object_pos, dt)
    object_ang_vel = _time_object_angular_velocity(object_quat_xyzw, dt)

    resolved_paths = []
    extents = np.zeros((object_count, 3), dtype=np.float32)
    masses = np.zeros((object_count,), dtype=np.float32)
    mass_sources = np.asarray(["object_yaml_weight"] * object_count, dtype=str)
    for object_idx, (name, path_value) in enumerate(zip(names.tolist(), mesh_paths.tolist())):
        mesh_path = str(path_value).strip()
        if not mesh_path:
            mesh_path = resolve_object_mesh_path(str(root), str(name), seq_name=seq) or ""
        if not mesh_path:
            raise ValueError(f"Could not resolve mesh path for object {str(name)!r}")
        mesh_path_obj = Path(mesh_path)
        if not mesh_path_obj.is_absolute():
            mesh_path_obj = Path.cwd() / mesh_path_obj
        if not mesh_path_obj.is_file():
            raise FileNotFoundError(mesh_path_obj)
        vertices = _load_obj_vertices_meters(str(mesh_path_obj))
        extents[object_idx] = (vertices.max(axis=0) - vertices.min(axis=0)).astype(np.float32)
        masses[object_idx] = np.float32(_read_object_mass(root, str(name), 0.3))
        resolved_paths.append(os.path.relpath(mesh_path_obj, Path.cwd()))

    payload = {
        "object_names": names,
        "object_mesh_paths": np.asarray(resolved_paths, dtype=str),
        "object_scale": object_scale.astype(np.float32),
        "object_demo_scale": object_demo_scale.astype(np.float32),
        "object_active": object_active.astype(np.bool_),
        "object_collision_enabled": np.swapaxes(collision_enabled, 0, 1).copy(),
        "object_pos": object_pos.astype(np.float64),
        "object_quat": _time_object_xyzw_to_wxyz(object_quat_xyzw),
        "object_lin_vel": object_lin_vel.astype(np.float32),
        "object_ang_vel": object_ang_vel.astype(np.float32),
        "object_mass": masses,
        "object_mass_source": mass_sources,
        "object_mesh_extents": extents,
        "object_size": extents.copy(),
        "object_size_frame": _string_scalar("object_local_xyz"),
    }
    payload.update(
        _multi_object_motion_metrics(
            object_pos,
            object_quat_xyzw,
            object_lin_vel,
            object_ang_vel,
        )
    )
    return payload


def _append_multi_object_contact_payload_from_mapping(payload: dict, mapping) -> None:
    array_keys = (
        "contact_truth_left",
        "contact_truth_right",
        "contact_distance_left",
        "contact_distance_right",
        "contact_target_pos_left_obj",
        "contact_target_pos_left_world",
        "contact_target_valid_left",
        "contact_target_pos_right_obj",
        "contact_target_pos_right_world",
        "contact_target_valid_right",
        "contact_activity_left",
        "contact_activity_right",
        "contact_role_mask_left",
        "contact_role_mask_right",
        "contact_target_mask_left",
        "contact_target_mask_right",
        "contact_target_local_pos_left",
        "contact_target_local_pos_right",
        "contact_target_local_pos_left_tip",
        "contact_target_local_pos_right_tip",
        "contact_target_pos_left",
        "contact_target_pos_right",
        "contact_target_pos_left_tip",
        "contact_target_pos_right_tip",
        "contact_object_index_left",
        "contact_object_index_right",
        "fingertip_pos_left_obj",
        "fingertip_pos_right_obj",
        "fingertip_pos_left_world",
        "fingertip_pos_right_world",
    )
    missing = [key for key in array_keys if _mapping_value(mapping, key, None) is None]
    if missing:
        raise ValueError(f"multi-object contact payload is missing fields: {missing}")
    for key in array_keys:
        dtype = np.int32 if key.startswith("contact_object_index_") else np.float32
        payload[key] = np.asarray(_mapping_value(mapping, key), dtype=dtype)
    payload.update(
        {
            "contact_representation": _string_scalar(_mapping_string(mapping, "contact_representation")),
            "contact_schedule": _string_scalar(_mapping_string(mapping, "contact_schedule")),
            "contact_source": _string_scalar(_mapping_string(mapping, "contact_source")),
            "contact_target_link_names_left": np.asarray(
                _mapping_value(mapping, "contact_target_link_names_left"), dtype=str
            ).reshape(-1),
            "contact_target_link_names_right": np.asarray(
                _mapping_value(mapping, "contact_target_link_names_right"), dtype=str
            ).reshape(-1),
            "contact_target_frame": _string_scalar(_mapping_string(mapping, "contact_target_frame")),
            "contact_target_source": _string_scalar(_mapping_string(mapping, "contact_target_source")),
            "fingertip_names": np.asarray(_mapping_value(mapping, "fingertip_names"), dtype=str).reshape(-1),
            "fingertip_frame": _string_scalar(_mapping_string(mapping, "fingertip_frame")),
            "fingertip_source": _string_scalar(_mapping_string(mapping, "fingertip_source")),
        }
    )
    payload["object_contact_mask"] = np.maximum(
        np.asarray(payload["contact_activity_left"], dtype=np.float32),
        np.asarray(payload["contact_activity_right"], dtype=np.float32),
    )


def _temporal_payload_from_mapping(mapping, *, target_count: int) -> dict:
    source_fps = _mapping_float(mapping, "source_fps", np.nan)
    resample_ratio = _mapping_float(mapping, "resample_ratio", np.nan)
    if not np.isfinite(source_fps) or source_fps <= 0.0:
        raise ValueError("source_fps must be present and positive")
    expected_ratio = TRAINING_SAVE_FPS / source_fps
    if not np.isclose(resample_ratio, expected_ratio, rtol=0.0, atol=1e-12):
        raise ValueError(f"resample_ratio {resample_ratio} != {expected_ratio}")
    retime_source_indices = np.asarray(
        _mapping_value(mapping, "retime_source_indices", None),
        dtype=np.float64,
    ).reshape(-1)
    if retime_source_indices.shape != (target_count,):
        raise ValueError(
            f"retime_source_indices shape {retime_source_indices.shape} != {(target_count,)}"
        )
    state_contract = _mapping_string(mapping, "source_foot_state_contract")
    if state_contract != SOURCE_FOOT_STATE_CONTRACT:
        raise ValueError(f"source_foot_state_contract must be {SOURCE_FOOT_STATE_CONTRACT!r}, got {state_contract!r}")
    sole_stick_contract = _mapping_string(mapping, "source_foot_sole_stick_contract")
    if sole_stick_contract != SOURCE_SOLE_STICK_SCHEDULE_CONTRACT:
        raise ValueError(f"source_foot_sole_stick_contract must be {SOURCE_SOLE_STICK_SCHEDULE_CONTRACT!r}, got {sole_stick_contract!r}")
    schedule = {}
    for side in ("l", "r"):
        active, episode = validate_sole_stick_episode_tracks(_mapping_value(mapping, f"source_{side}_foot_sole_stick_active", None), _mapping_value(mapping, f"source_{side}_foot_sole_stick_episode_id", None), target_count, side=side)
        schedule[f"source_{side}_foot_sole_stick_active"] = active
        schedule[f"source_{side}_foot_sole_stick_episode_id"] = episode
    return {
        "fps": _scalar_f64(TRAINING_SAVE_FPS),
        "dt": _scalar_f64(1.0 / TRAINING_SAVE_FPS),
        "source_fps": _scalar_f64(source_fps),
        "resample_ratio": _scalar_f64(resample_ratio),
        "source_frame_count": _scalar_i32(_mapping_float(mapping, "source_frame_count")),
        "full_frame_count": _scalar_i32(_mapping_float(mapping, "full_frame_count")),
        "retimed_frame_count": _scalar_i32(target_count),
        "retimed_window_start": _scalar_i32(_mapping_float(mapping, "retimed_window_start")),
        "retimed_window_end": _scalar_i32(_mapping_float(mapping, "retimed_window_end")),
        "retime_source_indices": retime_source_indices,
        "frame_start": _scalar_i32(_mapping_float(mapping, "frame_start")),
        "frame_cap": _scalar_i32(_mapping_float(mapping, "frame_cap", -1)),
        "source_foot_state_contract": _string_scalar(state_contract),
        "source_foot_sole_stick_contract": _string_scalar(sole_stick_contract),
        **schedule,
    }


def _multi_object_points_to_world(
    points_obj: np.ndarray,
    object_pos: np.ndarray,
    object_quat_wxyz: np.ndarray,
) -> np.ndarray:
    points = np.asarray(points_obj, dtype=np.float64)
    pos = np.asarray(object_pos, dtype=np.float64)
    quat_xyzw = _wxyz_to_xyzw_quat_array(object_quat_wxyz)
    squeeze_point_axis = points.ndim == 3
    if squeeze_point_axis:
        points = points[:, :, None, :]
    if points.ndim != 4 or points.shape[:2] != pos.shape[:2] or points.shape[-1] != 3:
        raise ValueError(
            f"object-local points shape {points.shape} is not aligned with object_pos {pos.shape}"
        )
    q_vec = quat_xyzw[:, :, None, :3]
    q_w = quat_xyzw[:, :, None, 3:4]
    cross = 2.0 * np.cross(q_vec, points)
    rotated = points + q_w * cross + np.cross(q_vec, cross)
    world = pos[:, :, None, :] + rotated
    return world[:, :, 0] if squeeze_point_axis else world


def validate_generalized_payload(payload: dict) -> None:
    required = set(GENERALIZED_MOTION_KEYS)
    missing = sorted(required.difference(payload))
    extra = sorted(
        set(payload).difference(required | GENERALIZED_PROVENANCE_KEYS)
    )
    if missing or extra:
        raise ValueError(f"generalized payload schema mismatch: missing={missing}, extra={extra}")

    fps = float(np.asarray(payload["fps"], dtype=np.float64).reshape(-1)[0])
    dt = float(np.asarray(payload["dt"], dtype=np.float64).reshape(-1)[0])
    source_fps = float(np.asarray(payload["source_fps"], dtype=np.float64).reshape(-1)[0])
    resample_ratio = float(np.asarray(payload["resample_ratio"], dtype=np.float64).reshape(-1)[0])
    if not np.isclose(fps, TRAINING_SAVE_FPS, rtol=0.0, atol=1e-12):
        raise ValueError(f"fps must be {TRAINING_SAVE_FPS}, got {fps}")
    if not np.isclose(dt, 1.0 / fps, rtol=0.0, atol=1e-12):
        raise ValueError(f"dt {dt} is not 1/fps")
    if not np.isfinite(source_fps) or source_fps <= 0.0:
        raise ValueError(f"source_fps must be positive, got {source_fps}")
    if not np.isclose(resample_ratio, fps / source_fps, rtol=0.0, atol=1e-12):
        raise ValueError("resample_ratio is not fps/source_fps")
    if _value_string(payload["quaternion_order"]) != "wxyz":
        raise ValueError("quaternion_order must be wxyz")
    if _value_string(payload["world_frame_contract"]) != WORLD_FRAME_CONTRACT:
        raise ValueError(f"world_frame_contract must be {WORLD_FRAME_CONTRACT}")
    if not bool(np.asarray(payload["ground_zero_applied"]).reshape(-1)[0]):
        raise ValueError("ground_zero_applied must be true for the training payload")
    world_z_shift = float(np.asarray(payload["world_z_shift_applied"], dtype=np.float64).reshape(-1)[0])
    if not np.isfinite(world_z_shift):
        raise ValueError("world_z_shift_applied must be finite")
    solver_world_from_source = np.asarray(payload["solver_world_from_source"], dtype=np.float64)
    saved_world_from_source = np.asarray(payload["world_canonical_heading_transform"], dtype=np.float64)
    if solver_world_from_source.shape != (4, 4) or saved_world_from_source.shape != (4, 4):
        raise ValueError("world transforms must have shape (4, 4)")
    expected_saved_world = solver_world_from_source.copy()
    expected_saved_world[2, 3] += world_z_shift
    if not np.allclose(saved_world_from_source, expected_saved_world, rtol=0.0, atol=1e-6):
        raise ValueError(
            "world_canonical_heading_transform must equal solver_world_from_source plus world_z_shift_applied"
        )

    joint_names = np.asarray(payload["joint_names"], dtype=str).reshape(-1)
    urdf_path = _mapping_string(payload, "robot_model_path")
    if not urdf_path:
        raise ValueError("Training output requires the actual robot_model_path")
    expected_names, _ = _enforce_generalized_joint_schema(joint_names, payload["joint_pos"], urdf_path=urdf_path)
    if not np.array_equal(joint_names, expected_names):
        raise ValueError("joint_names do not match the selected URDF training order")
    joint_pos = np.asarray(payload["joint_pos"], dtype=np.float64)
    if joint_pos.ndim != 2 or joint_pos.shape[1] != 53:
        raise ValueError(f"joint_pos must have shape (T, 53), got {joint_pos.shape}")
    T = int(joint_pos.shape[0])
    if _value_string(payload["source_foot_state_contract"]) != SOURCE_FOOT_STATE_CONTRACT:
        raise ValueError(f"source_foot_state_contract must be {SOURCE_FOOT_STATE_CONTRACT!r}")
    if _value_string(payload["source_foot_sole_stick_contract"]) != SOURCE_SOLE_STICK_SCHEDULE_CONTRACT:
        raise ValueError(f"source_foot_sole_stick_contract must be {SOURCE_SOLE_STICK_SCHEDULE_CONTRACT!r}")
    for side in ("l", "r"):
        validate_sole_stick_episode_tracks(payload[f"source_{side}_foot_sole_stick_active"], payload[f"source_{side}_foot_sole_stick_episode_id"], T, side=side)
    object_names = np.asarray(payload["object_names"], dtype=str).reshape(-1)
    N = int(object_names.shape[0])
    if T <= 0 or N <= 0:
        raise ValueError(f"payload must contain frames and objects, got T={T}, N={N}")

    expected_shapes = {
        "joint_vel": (T, 53),
        "root_pos": (T, 3),
        "root_quat": (T, 4),
        "root_lin_vel": (T, 3),
        "root_ang_vel": (T, 3),
        "object_mesh_paths": (N,),
        "object_scale": (T, N),
        "object_demo_scale": (T, N),
        "object_active": (T, N),
        "object_pos": (T, N, 3),
        "object_quat": (T, N, 4),
        "object_lin_vel": (T, N, 3),
        "object_ang_vel": (T, N, 3),
        "object_mass": (N,),
        "object_mass_source": (N,),
        "object_mesh_extents": (N, 3),
        "object_size": (N, 3),
        "object_translation_range_m": (N,),
        "object_rotation_range_deg": (N,),
        "object_is_manipulated": (N,),
        "object_motion_mask": (T, N),
        "object_contact_mask": (T, N),
        "contact_truth_left": (T, N, 5),
        "contact_truth_right": (T, N, 5),
        "contact_distance_left": (T, N, 5),
        "contact_distance_right": (T, N, 5),
        "contact_activity_left": (T, N),
        "contact_activity_right": (T, N),
        "contact_role_mask_left": (T, N),
        "contact_role_mask_right": (T, N),
        "contact_target_mask_left": (T, N),
        "contact_target_mask_right": (T, N),
        "contact_target_pos_left_obj": (T, N, 6, 3),
        "contact_target_pos_right_obj": (T, N, 6, 3),
        "contact_target_pos_left_world": (T, N, 6, 3),
        "contact_target_pos_right_world": (T, N, 6, 3),
        "contact_target_valid_left": (T, N, 6),
        "contact_target_valid_right": (T, N, 6),
        "contact_target_local_pos_left": (T, N, 3),
        "contact_target_local_pos_right": (T, N, 3),
        "contact_target_local_pos_left_tip": (T, N, 3),
        "contact_target_local_pos_right_tip": (T, N, 3),
        "contact_target_pos_left": (T, N, 3),
        "contact_target_pos_right": (T, N, 3),
        "contact_target_pos_left_tip": (T, N, 3),
        "contact_target_pos_right_tip": (T, N, 3),
        "contact_object_index_left": (T, 5),
        "contact_object_index_right": (T, 5),
        "fingertip_pos_left_obj": (T, N, 5, 3),
        "fingertip_pos_right_obj": (T, N, 5, 3),
        "fingertip_pos_left_world": (T, 5, 3),
        "fingertip_pos_right_world": (T, 5, 3),
        "fingertip_names": (5,),
        "contact_target_link_names_left": (6,),
        "contact_target_link_names_right": (6,),
        "retime_source_indices": (T,),
    }
    for key, expected in expected_shapes.items():
        got = np.asarray(payload[key]).shape
        if got != expected:
            raise ValueError(f"{key} shape {got} != {expected}")

    object_scale = np.asarray(payload["object_scale"], dtype=np.float64)
    object_demo_scale = np.asarray(
        payload["object_demo_scale"],
        dtype=np.float64,
    )
    object_active = np.asarray(payload["object_active"], dtype=bool)
    if (
        not np.all(np.isfinite(object_scale))
        or not np.all(np.isfinite(object_demo_scale))
        or np.any(object_scale < 0.0)
        or np.any(object_demo_scale < 0.0)
        or np.any(object_active & (object_scale <= 0.0))
        or np.any(object_active & (object_demo_scale <= 0.0))
    ):
        raise ValueError(
            "object_scale/object_demo_scale must be non-negative and "
            "positive while object_active"
        )

    retime = np.asarray(payload["retime_source_indices"], dtype=np.float64)
    expected_retime = np.arange(T, dtype=np.float64) * (source_fps / fps)
    if not np.allclose(retime, expected_retime, rtol=0.0, atol=1e-6):
        raise ValueError("retime_source_indices do not lie on the 50 Hz time grid")
    source_count = int(np.asarray(payload["source_frame_count"], dtype=np.int64).reshape(-1)[0])
    if retime[-1] > float(source_count - 1) + 1e-6:
        raise ValueError("retime_source_indices extrapolate beyond the source sequence")

    object_quat_wxyz = np.asarray(payload["object_quat"], dtype=np.float64)
    root_quat_wxyz = np.asarray(payload["root_quat"], dtype=np.float64)
    if not np.allclose(np.linalg.norm(object_quat_wxyz, axis=2), 1.0, atol=1e-5):
        raise ValueError("object_quat contains non-unit wxyz quaternions")
    if not np.allclose(np.linalg.norm(root_quat_wxyz, axis=1), 1.0, atol=1e-5):
        raise ValueError("root_quat contains non-unit wxyz quaternions")

    object_quat_xyzw = _wxyz_to_xyzw_quat_array(object_quat_wxyz)
    velocity_checks = {
        "joint_vel": _finite_difference64(joint_pos, dt),
        "root_lin_vel": _finite_difference(payload["root_pos"], dt),
        "root_ang_vel": _angular_velocity_from_quats_xyzw(
            _quat_to_xyzw(root_quat_wxyz, order="wxyz"), dt
        ),
        "object_lin_vel": _finite_difference(payload["object_pos"], dt),
        "object_ang_vel": _time_object_angular_velocity(object_quat_xyzw, dt),
    }
    for key, expected in velocity_checks.items():
        if not np.allclose(np.asarray(payload[key]), expected, rtol=1e-5, atol=1e-5):
            raise ValueError(f"{key} is inconsistent with dt={dt}")

    motion_metrics = _multi_object_motion_metrics(
        payload["object_pos"],
        object_quat_xyzw,
        payload["object_lin_vel"],
        payload["object_ang_vel"],
    )
    for key in (
        "object_translation_range_m",
        "object_rotation_range_deg",
        "object_is_manipulated",
        "object_motion_mask",
    ):
        if not np.allclose(np.asarray(payload[key]), np.asarray(motion_metrics[key]), rtol=1e-5, atol=1e-5):
            raise ValueError(f"{key} is inconsistent with the complete object trajectory")

    object_pos = np.asarray(payload["object_pos"], dtype=np.float64)
    for side in ("left", "right"):
        truth = np.asarray(payload[f"contact_truth_{side}"], dtype=bool)
        valid = np.asarray(payload[f"contact_target_valid_{side}"], dtype=bool)
        activity = np.asarray(payload[f"contact_activity_{side}"], dtype=bool)
        target_mask = np.asarray(payload[f"contact_target_mask_{side}"], dtype=bool)
        if not np.array_equal(activity, np.any(truth, axis=2)):
            raise ValueError(f"contact_activity_{side} does not match contact truth")
        if not np.array_equal(target_mask, np.any(valid, axis=2)):
            raise ValueError(f"contact_target_mask_{side} does not match target validity")
        expected_world = _multi_object_points_to_world(
            payload[f"contact_target_pos_{side}_obj"], object_pos, object_quat_wxyz
        )
        if not np.allclose(
            expected_world,
            payload[f"contact_target_pos_{side}_world"],
            rtol=1e-5,
            atol=1e-5,
            equal_nan=True,
        ):
            raise ValueError(f"contact_target_pos_{side}_world is not object-local target transformed to world")
        expected_tip_world = _multi_object_points_to_world(
            payload[f"fingertip_pos_{side}_obj"], object_pos, object_quat_wxyz
        )
        actual_tip_world = np.repeat(
            np.asarray(payload[f"fingertip_pos_{side}_world"], dtype=np.float64)[:, None],
            N,
            axis=1,
        )
        if not np.allclose(expected_tip_world, actual_tip_world, rtol=1e-5, atol=1e-5, equal_nan=True):
            raise ValueError(f"fingertip_pos_{side}_obj/world frames are inconsistent")
        for local_key, world_key, mask in (
            (
                f"contact_target_local_pos_{side}",
                f"contact_target_pos_{side}",
                target_mask,
            ),
            (
                f"contact_target_local_pos_{side}_tip",
                f"contact_target_pos_{side}_tip",
                activity,
            ),
        ):
            expected_centroid_world = _multi_object_points_to_world(
                payload[local_key], object_pos, object_quat_wxyz
            )
            actual_centroid_world = np.asarray(payload[world_key], dtype=np.float64)
            if np.any(mask) and not np.allclose(
                expected_centroid_world[mask],
                actual_centroid_world[mask],
                rtol=1e-5,
                atol=1e-5,
            ):
                raise ValueError(f"{world_key} is not {local_key} transformed to world")
            if np.any(~mask) and not np.all(np.isnan(actual_centroid_world[~mask])):
                raise ValueError(f"{world_key} must be NaN when its mask is false")

        selected = np.asarray(payload[f"contact_object_index_{side}"], dtype=np.int32)
        has_contact_by_finger = np.any(truth, axis=1)
        if not np.array_equal(selected < 0, ~has_contact_by_finger):
            raise ValueError(f"contact_object_index_{side} does not match contact truth")
        selected_valid = selected >= 0
        if np.any(selected_valid):
            frame_idx, finger_idx = np.nonzero(selected_valid)
            if not np.all(
                truth[frame_idx, selected[frame_idx, finger_idx], finger_idx]
            ):
                raise ValueError(f"contact_object_index_{side} selects a non-contact object")

    expected_contact_mask = np.maximum(
        payload["contact_activity_left"], payload["contact_activity_right"]
    )
    if not np.array_equal(
        np.asarray(payload["object_contact_mask"], dtype=bool),
        np.asarray(expected_contact_mask, dtype=bool),
    ):
        raise ValueError("object_contact_mask does not match left/right contact activity")
    left_active = bool(np.any(np.asarray(payload["contact_truth_left"], dtype=bool)))
    right_active = bool(np.any(np.asarray(payload["contact_truth_right"], dtype=bool)))
    expected_role = "both" if left_active and right_active else "left" if left_active else "right" if right_active else "none"
    if _value_string(payload["hand_role"]) != expected_role:
        raise ValueError("hand_role is inconsistent with contact truth")
    if int(np.asarray(payload["is_bimanual"], dtype=np.int32).reshape(-1)[0]) != int(left_active and right_active):
        raise ValueError("is_bimanual is inconsistent with contact truth")

    intermimic_keys = {
        "intermimic_joint_names",
        "intermimic_alignment_transform",
        "intermimic_alignment_max_rotation_error_deg",
        "intermimic_alignment_max_object_error_m",
        "intermimic_alignment_max_body_error_m",
        "intermimic_alignment_mean_body_error_m",
        "intermimic_hand_shape_contract",
        "intermimic_fingertip_contract",
        "intermimic_palm_frame_source",
        "intermimic_palm_frame_axes",
        "intermimic_l_palm_min_forward_span_m",
        "intermimic_l_palm_min_lateral_span_m",
        "intermimic_l_palm_max_step_deg",
        "intermimic_r_palm_min_forward_span_m",
        "intermimic_r_palm_min_lateral_span_m",
        "intermimic_r_palm_max_step_deg",
    }
    present_intermimic = intermimic_keys.intersection(payload)
    if present_intermimic and present_intermimic != intermimic_keys:
        raise ValueError(
            "InterMimic provenance must be complete; missing "
            f"{sorted(intermimic_keys - present_intermimic)}"
        )
    if present_intermimic:
        source_joint_names = np.asarray(
            payload["intermimic_joint_names"],
            dtype=str,
        ).reshape(-1)
        if source_joint_names.shape != (52,) or len(set(source_joint_names)) != 52:
            raise ValueError("InterMimic provenance must declare 52 unique joints")
        alignment_transform = np.asarray(
            payload["intermimic_alignment_transform"],
            dtype=np.float64,
        )
        if alignment_transform.shape != (4, 4) or not np.all(
            np.isfinite(alignment_transform)
        ):
            raise ValueError(
                "intermimic_alignment_transform must be a finite 4x4 matrix"
            )
        if not _value_string(payload["intermimic_palm_frame_source"]):
            raise ValueError("intermimic_palm_frame_source must be non-empty")
        if not _value_string(payload["intermimic_palm_frame_axes"]):
            raise ValueError("intermimic_palm_frame_axes must be non-empty")
        if not _value_string(
            payload["intermimic_hand_shape_contract"]
        ):
            raise ValueError(
                "intermimic_hand_shape_contract must be non-empty"
            )
        if not _value_string(
            payload["intermimic_fingertip_contract"]
        ):
            raise ValueError(
                "intermimic_fingertip_contract must be non-empty"
            )
        for key in intermimic_keys - {
            "intermimic_joint_names",
            "intermimic_alignment_transform",
            "intermimic_hand_shape_contract",
            "intermimic_fingertip_contract",
            "intermimic_palm_frame_source",
            "intermimic_palm_frame_axes",
        }:
            value = float(
                np.asarray(payload[key], dtype=np.float64).reshape(-1)[0]
            )
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{key} must be finite and non-negative")

    grab_asset_keys = {
        "grab_smplx_model_path",
        "grab_smplx_model_sha256",
        "grab_subject_template_path",
        "grab_subject_template_sha256",
        "grab_scene_object_mesh_paths",
        "grab_scene_object_mesh_sha256",
    }
    source_dataset = _value_string(payload.get("source_dataset", "")).upper()
    if source_dataset == "GRAB":
        enabled = np.asarray(payload["object_collision_enabled"])
        if enabled.dtype.kind != "b" or enabled.shape != (T, 2) or not np.all(enabled[:, 0]) or np.any(enabled[:, 1]):
            raise ValueError("GRAB artifacts must disable collision for the native table plane")
    present_grab_assets = grab_asset_keys.intersection(payload)
    if present_grab_assets and present_grab_assets != grab_asset_keys:
        raise ValueError(
            "GRAB decoder provenance must be complete; missing "
            f"{sorted(grab_asset_keys - present_grab_assets)}"
        )
    if source_dataset == "GRAB" and present_grab_assets != grab_asset_keys:
        raise ValueError("GRAB training artifacts require the complete decoder asset contract")
    if present_grab_assets:
        mesh_paths = np.asarray(payload["grab_scene_object_mesh_paths"], dtype=str).reshape(-1)
        mesh_hashes = np.asarray(payload["grab_scene_object_mesh_sha256"], dtype=str).reshape(-1)
        if mesh_paths.shape != mesh_hashes.shape or mesh_paths.shape != np.asarray(payload["object_names"]).reshape(-1).shape:
            raise ValueError("GRAB scene mesh paths and hashes must match every saved scene object")
        hashes = [
            _value_string(payload["grab_smplx_model_sha256"]),
            _value_string(payload["grab_subject_template_sha256"]),
            *mesh_hashes.tolist(),
        ]
        if any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value.lower()) for value in hashes):
            raise ValueError("GRAB decoder asset hashes must be lowercase SHA-256 values")


def _common_training_payload(
    *,
    root: Path,
    seq: str,
    mapping,
    joint_names: np.ndarray,
    joint_pos: np.ndarray,
    root_pos: np.ndarray,
    root_quat_xyzw: np.ndarray,
) -> dict:
    urdf_path = _mapping_string(mapping, "robot_model_path")
    if not urdf_path:
        raise ValueError("Training output requires the actual robot_model_path")
    joint_names, joint_pos = _enforce_generalized_joint_schema(joint_names, joint_pos, urdf_path=urdf_path)
    root_pos = np.asarray(root_pos, dtype=np.float64)
    root_quat_xyzw = _align_quat_xyzw(root_quat_xyzw)
    T = int(joint_pos.shape[0])
    if root_pos.shape != (T, 3) or root_quat_xyzw.shape != (T, 4):
        raise ValueError("root fields are not aligned with joint_pos")
    dt = 1.0 / TRAINING_SAVE_FPS

    payload = {
        "quaternion_order": _string_scalar("wxyz"),
        "joint_names": joint_names,
        "joint_pos": joint_pos,
        "joint_vel": _finite_difference64(joint_pos, dt),
        "root_pos": root_pos,
        "root_quat": _xyzw_to_wxyz(root_quat_xyzw),
        "root_lin_vel": _finite_difference64(root_pos, dt),
        "root_ang_vel": _angular_velocity_from_quats_xyzw(root_quat_xyzw, dt),
        "world_canonical_heading_applied": np.asarray(
            _mapping_bool(mapping, "world_canonical_heading_applied", False)
        ),
        "world_canonical_heading_yaw_deg": _scalar_f32(
            _mapping_float(mapping, "world_canonical_heading_yaw_deg", 0.0)
        ),
        "world_canonical_heading_pivot": _as_float32(
            _mapping_value(mapping, "world_canonical_heading_pivot", np.zeros(3))
        ),
        "world_canonical_heading_transform": _as_float32(
            _mapping_value(mapping, "world_canonical_heading_transform", np.eye(4))
        ),
        "world_frame_contract": _string_scalar(
            _mapping_string(mapping, "world_frame_contract")
        ),
        "solver_world_from_source": _as_float32(
            _mapping_value(mapping, "solver_world_from_source", np.eye(4))
        ),
        "world_z_shift_applied": _scalar_f64(
            _mapping_float(mapping, "world_z_shift_applied", np.nan)
        ),
        "ground_zero_applied": np.asarray(
            _mapping_bool(mapping, "ground_zero_applied", False)
        ),
        "task_family": _string_scalar("whole_body_manipulation"),
        "difficulty_level": _scalar_i32(0),
        "sample_quality": _string_scalar("measured"),
    }
    payload.update(_temporal_payload_from_mapping(mapping, target_count=T))
    payload.update(
        _multi_object_payload_from_mapping(
            mapping,
            root=root,
            seq=seq,
            target_count=T,
            dt=dt,
        )
    )
    _append_multi_object_contact_payload_from_mapping(payload, mapping)
    left_active = bool(np.any(np.asarray(payload["contact_truth_left"], dtype=bool)))
    right_active = bool(np.any(np.asarray(payload["contact_truth_right"], dtype=bool)))
    if left_active and right_active:
        hand_role = "both"
        grasp_mode = "bimanual_contact"
    elif left_active:
        hand_role = "left"
        grasp_mode = "left_hand_contact"
    elif right_active:
        hand_role = "right"
        grasp_mode = "right_hand_contact"
    else:
        hand_role = "none"
        grasp_mode = "no_fingertip_contact"
    payload["hand_role"] = _string_scalar(hand_role)
    payload["grasp_mode"] = _string_scalar(grasp_mode)
    payload["is_bimanual"] = _scalar_i32(left_active and right_active)
    for key in sorted(GENERALIZED_PROVENANCE_KEYS):
        value = _mapping_value(mapping, key, None)
        if value is not None:
            payload[key] = np.asarray(value).copy()
    return payload


def build_training_payload_from_traj(
    root: Path,
    seq: str,
    traj: np.ndarray,
    model,
    fps: float,
    extras: dict,
    motion_source: str,
) -> dict:
    if not np.isclose(float(fps), TRAINING_SAVE_FPS, rtol=0.0, atol=1e-12):
        raise ValueError(f"trajectory fps must be {TRAINING_SAVE_FPS}, got {fps}")
    q_traj = np.asarray(traj, dtype=np.float64)
    if q_traj.ndim != 2 or q_traj.shape[1] < 8:
        raise ValueError(f"traj must have shape (T, nq>=8), got {q_traj.shape}")
    mapping = dict(extras)
    mapping["motion_source"] = np.asarray(str(motion_source))
    return _common_training_payload(
        root=root,
        seq=seq,
        mapping=mapping,
        joint_names=_extract_joint_names(model),
        joint_pos=q_traj[:, 7:],
        root_pos=q_traj[:, :3],
        root_quat_xyzw=q_traj[:, 3:7],
    )


def save_interaction_trajectory(root: str | Path, seq: str, robot_key: str, traj: np.ndarray, model, fps: float, extras: dict, debug: dict, *, stage: str, motion_source: str) -> str:
    if stage not in {"decouple", "refine"}:
        raise ValueError(f"Unknown trajectory stage: {stage}")
    raw = build_trajectory_payload(traj, model, fps, extras=extras)
    training = build_training_payload_from_traj(Path(root), seq, traj, model, fps, extras, motion_source)
    # Preserve each stage's existing quaternion and world-transform precision.
    payload = training | raw if stage == "decouple" else raw | training
    validate_generalized_payload({key: payload[key] for key in training})
    payload.update(artifact_stage=np.asarray(stage), **{f"debug__{key}": value for key, value in debug.items()})
    path = Path((decouple_trajectory_npz_path if stage == "decouple" else trajectory_npz_path)(str(root), seq, robot_key))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    return str(path)
