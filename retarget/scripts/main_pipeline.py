import copy
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import argparse
from tqdm import tqdm
import pinocchio as pin
from scipy.spatial.transform import Rotation as SciRot
import yaml

from motion.foot_state_utils import SOURCE_FOOT_STATE_CONTRACT, SOURCE_SOLE_STICK_SCHEDULE_CONTRACT, annotate_targets_with_foot_states, apply_source_foot_state_semantics, extract_source_foot_trajectory, sole_stick_schedule_payload, stabilize_foot_contact_targets_from_states, validate_sole_stick_episode_tracks
from geometry.foot_geometry import G1_OFFICIAL_TOE_POINT_LOCAL_M, LAFAN1_HARD_CONTACT_POINT_CONTRACT
from retargeting.upper_body_refinement import (
    FINAL_ARM_WRIST_OBJECT_MARGIN,
    FINAL_SOURCE_TARGET_METRIC_STEMS,
    SOURCE_INTERACTION_HAND_METRIC_CONTRACT,
    refinement_metric_report,
    refine_upper_body_trajectory,
    source_interaction_hand_diagnostics,
)
from geometry.humoto_object_sdf import OMOMO_MATERIAL_SDF_CONTRACT
from utils.generate_humoto_training_opt_npz import (
    CONTACT_THRESHOLD_M,
    FINGERTIP_NAMES,
    TRAINING_SAVE_FPS,
    WORLD_FRAME_CONTRACT,
    _remove_short_runs,
    contact_min_run,
    save_interaction_trajectory,
)
from retargeting.body_retargeting import BodyRetargeter
from retargeting.hand_retargeting import HandRetargeter
from motion.reference_targets import ReferenceTargetBuilder
from motion.object_contact_semantics import (
    CONTACT_MODE_WINDOW_SEC,
    infer_sequence_contact_side_mode_tracks,
)
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF, detect_robot_key, load_robot_semantics
from motion.trajectory_retime import (
    retime_sequence_data,
    retimed_window_bounds,
    slice_sequence_data,
    source_fps_from_sequence,
)
from dataset_loader.humoto_loader import HUMOTO_G1_TARGET_HEIGHT_M, HumotoDataLoader, measure_humoto_subject_height, reconstruct_scene_for_robot as reconstruct_humoto_scene_for_robot
from dataset_loader.common_loader import build_environment_pipeline_frame
from dataset_loader.grab_loader import DEFAULT_GRAB_SMPLX_ROOT, GRAB_G1_TARGET_HEIGHT_M, load_sequence as load_grab_sequence, reconstruct_scene_for_robot as reconstruct_grab_scene_for_robot
from dataset_loader.lafan1_loader import build_macro_frame as build_lafan1_macro_frame, load_sequence as load_lafan1_sequence
from utils.macro_artifact import LAFAN1_ARM_TRACKING_CONTRACT, macro_config_sha256
from dataset_loader.omomo_loader import DEFAULT_INTERMIMIC_ROOT, INTERMIMIC_FINGERTIP_CONTRACT, INTERMIMIC_HAND_SOURCE, INTERMIMIC_HAND_SHAPE_CONTRACT, INTERMIMIC_FINGER_JOINTS, INTERMIMIC_WRIST_JOINTS, OMOMO_G1_TARGET_HEIGHT_M, build_pipeline_frame as build_omomo_pipeline_frame, load_sequence as load_omomo_sequence, load_sequence_npz as load_omomo_sequence_npz, reconstruct_shared_scene_for_robot as reconstruct_omomo_scene_for_robot
from motion.scene_reconstruction import (
    SCENE_RECONSTRUCTION_METADATA_KEYS,
)
from motion.scene_reachability import SCENE_SCALING_POLICY, SOURCE_FINGERTIP_CONTACT_CONTRACT, SOURCE_INTERMIMIC_CONTACT_CONTRACT, scene_reachability_report, validate_scene_scaling_decision
from utils.dataset_paths import SOURCE_ROOTS, OUTPUT_ROOTS
from utils.trajectory_io import decouple_trajectory_npz_path, load_trajectory_for_model, trajectory_npz_path, resolve_decouple_trajectory_path, save_trajectory_npz

GLTF_TO_EXTRACT = np.eye(4, dtype=float)
GLTF_TO_EXTRACT[:3, :3] = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=float,
)
EXTRACT_TO_GLTF = GLTF_TO_EXTRACT.T

STAGE12_WORLD_FRAME_CONTRACT = WORLD_FRAME_CONTRACT
FINGER_JOINT_TOKENS = ("thumb", "index", "middle", "ring", "pinky", "little")
OMOMO_MACRO_OBJECT_COLLISION_MODE = "contact_aware_hard_material_sdf_shared_macro_demo_scale"
OMOMO_FINAL_OBJECT_COLLISION_MODE = "soft_urdf_arm_hand_material_sdf_contact_patch_self10mm_ground"


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _grab_decoder_asset_contract(sequence_data: dict) -> dict[str, np.ndarray]:
    smplx_path = os.path.abspath(str(sequence_data["smplx_model_path"]))
    template_path = os.path.abspath(str(sequence_data["subject_template_path"]))
    scene_mesh_paths = np.asarray(
        sequence_data["scene_object_mesh_paths"],
        dtype=object,
    ).reshape(-1)
    paths = (smplx_path, template_path, *(os.path.abspath(str(path)) for path in scene_mesh_paths))
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"GRAB decoder assets do not exist: {missing}")
    return {
        "grab_smplx_model_path": np.asarray(smplx_path),
        "grab_smplx_model_sha256": np.asarray(_sha256_file(smplx_path)),
        "grab_subject_template_path": np.asarray(template_path),
        "grab_subject_template_sha256": np.asarray(_sha256_file(template_path)),
        "grab_scene_object_mesh_paths": np.asarray(paths[2:], dtype=str),
        "grab_scene_object_mesh_sha256": np.asarray(
            [_sha256_file(path) for path in paths[2:]],
            dtype=str,
        ),
    }


def _finger_joint_q_contract(model, semantics=None) -> tuple[np.ndarray, np.ndarray]:
    q_indices: list[int] = []
    names: list[str] = []
    semantic_joint_names = None if semantics is None else set(semantics.require_joint_group("fingers"))
    for joint_id in range(1, model.njoints):
        joint = model.joints[joint_id]
        joint_name = str(model.names[joint_id])
        if (semantic_joint_names is not None and joint_name not in semantic_joint_names) or (semantic_joint_names is None and not any(token in joint_name.lower() for token in FINGER_JOINT_TOKENS)):
            continue
        for local_idx in range(int(joint.nq)):
            q_idx = int(joint.idx_q + local_idx)
            if q_idx < 7:
                continue
            q_indices.append(q_idx)
            names.append(joint_name if int(joint.nq) == 1 else f"{joint_name}[{local_idx}]")
    if not q_indices:
        raise ValueError("Dexterous robot has no identifiable finger joints")
    return np.asarray(q_indices, dtype=np.int64), np.asarray(names, dtype=str)


def _require_neutral_finger_trajectory(traj: np.ndarray, model, *, label: str, neutral_configuration: np.ndarray, semantics=None) -> float:
    trajectory = np.asarray(traj, dtype=float)
    finger_q_indices, _ = _finger_joint_q_contract(model, semantics=semantics)
    if trajectory.ndim != 2 or trajectory.shape[1] != model.nq or not np.all(np.isfinite(trajectory)):
        raise ValueError(f"{label} trajectory must be a finite (T, {model.nq}) array")
    neutral = np.asarray(neutral_configuration, dtype=float).reshape(model.nq)[finger_q_indices]
    max_deviation = float(np.max(np.abs(trajectory[:, finger_q_indices] - neutral[None]))) if trajectory.shape[0] else 0.0
    if max_deviation > 1e-12:
        raise RuntimeError(f"{label} changed neutral finger joints: max_deviation={max_deviation:.3e}")
    return max_deviation


def _ensure_trajectory_matches_model(traj: np.ndarray, model) -> np.ndarray:
    q_traj = np.asarray(traj, dtype=float)
    if q_traj.ndim != 2:
        raise ValueError(f"Unsupported trajectory ndim: {q_traj.ndim}")
    if q_traj.shape[1] == model.nq:
        return q_traj
    if q_traj.shape[1] == model.nq - 7:
        ff = np.zeros((q_traj.shape[0], 7), dtype=float)
        ff[:, 6] = 1.0
        return np.hstack([ff, q_traj])
    raise ValueError(f"Trajectory shape {q_traj.shape} does not match model.nq={model.nq}")


def _body_contact_geometry(macro: BodyRetargeter) -> tuple[dict, ...]:
    """Derive source anatomical-envelope radii from every robot collision group."""
    radii_by_group: dict[str, list[float]] = {}
    for primitive in tuple(getattr(macro, "collision_primitives", ())):
        radius = float(primitive.radius)
        if np.isfinite(radius) and radius > 0.0:
            radii_by_group.setdefault(str(primitive.group), []).append(radius)
    return tuple({"group": group, "radius": float(np.max(radii)), "detail_radius": float(np.median(radii))} for group, radii in sorted(radii_by_group.items()))


def _refresh_decouple_hand_debug(traj: np.ndarray, macro: BodyRetargeter, micro_L, micro_R, debug: dict) -> None:
    for t, q in enumerate(np.asarray(traj, dtype=float)):
        pin.forwardKinematics(macro.model, macro.data, q)
        pin.updateFramePlacements(macro.model, macro.data)
        if 'thumb' in micro_L.tip_ids and 'thumb_act_L' in debug:
            debug['thumb_act_L'][t] = macro.data.oMf[micro_L.tip_ids['thumb']].translation
        if 'index' in micro_L.tip_ids and 'index_act_L' in debug:
            debug['index_act_L'][t] = macro.data.oMf[micro_L.tip_ids['index']].translation
        if 'thumb' in micro_R.tip_ids and 'thumb_act_R' in debug:
            debug['thumb_act_R'][t] = macro.data.oMf[micro_R.tip_ids['thumb']].translation
        if 'index' in micro_R.tip_ids and 'index_act_R' in debug:
            debug['index_act_R'][t] = macro.data.oMf[micro_R.tip_ids['index']].translation


def _project_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=float))
    Ri = U @ Vt
    if np.linalg.det(Ri) < 0.0:
        U[:, -1] *= -1.0
        Ri = U @ Vt
    return Ri


def _poses_to_pos_quat(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mats = np.asarray(poses, dtype=float)
    pos = mats[..., :3, 3].copy()
    rot = mats[..., :3, :3].copy()
    quat = SciRot.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(*rot.shape[:-2], 4)
    return pos, quat


def _transform_pose_value(value, transform: np.ndarray):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (4, 4):
        return value
    return np.asarray(transform, dtype=float) @ arr


def _transform_pose_array_value(value, transform: np.ndarray):
    arr = np.asarray(value, dtype=float)
    if arr.shape[-2:] != (4, 4):
        return value
    return np.einsum("ij,...jk->...ik", np.asarray(transform, dtype=float), arr)


def _transform_vec3_value(value, transform: np.ndarray):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,):
        return value
    T = np.asarray(transform, dtype=float)
    return T[:3, :3] @ arr + T[:3, 3]


def _transform_nested_pose_dict(value, transform: np.ndarray):
    if not isinstance(value, dict):
        return value
    out = {}
    for key, child in value.items():
        if isinstance(child, dict):
            out[key] = _transform_nested_pose_dict(child, transform)
        elif child is None:
            out[key] = None
        else:
            out[key] = _transform_pose_value(child, transform)
    return out


def _initial_heading_canonical_transform(targets_seq: list[dict]) -> tuple[np.ndarray, dict]:
    if not targets_seq:
        return np.eye(4, dtype=float), {"applied": False, "reason": "empty_targets"}
    pelvis = targets_seq[0].get("pelvis_gt", targets_seq[0].get("pelvis_ref", None))
    if pelvis is None:
        return np.eye(4, dtype=float), {"applied": False, "reason": "missing_pelvis"}
    pelvis = np.asarray(pelvis, dtype=float)
    if pelvis.shape != (4, 4):
        return np.eye(4, dtype=float), {"applied": False, "reason": "invalid_pelvis"}
    fwd = np.asarray(pelvis[:3, :3], dtype=float)[:, 0].copy()
    fwd[2] = 0.0
    norm = float(np.linalg.norm(fwd))
    if norm <= 1e-9:
        return np.eye(4, dtype=float), {"applied": False, "reason": "invalid_heading"}
    fwd /= norm
    yaw = float(np.arctan2(fwd[1], fwd[0]))
    return _heading_canonical_transform(
        yaw,
        np.asarray(pelvis[:3, 3], dtype=float),
        source="pelvis_x_axis",
    )


def _heading_canonical_transform(
    yaw_rad: float,
    pivot: np.ndarray,
    *,
    source: str,
) -> tuple[np.ndarray, dict]:
    yaw = float(yaw_rad)
    pivot = np.asarray(pivot, dtype=float).reshape(3)
    if not np.isfinite(yaw) or not np.all(np.isfinite(pivot)):
        raise ValueError("heading yaw and pivot must be finite")
    c, s = np.cos(-yaw), np.sin(-yaw)
    Rz = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = Rz
    transform[:3, 3] = pivot - Rz @ pivot
    return transform, {
        "applied": True,
        "source": str(source),
        "yaw_rad": yaw,
        "yaw_deg": float(np.degrees(yaw)),
        "pivot": pivot.copy(),
    }


def _apply_world_transform_to_targets(targets_seq: list[dict], transform: np.ndarray) -> None:
    T = np.asarray(transform, dtype=float)
    if T.shape != (4, 4):
        raise ValueError("world transform must have shape (4, 4)")
    pose_keys = (
        "pelvis_gt",
        "pelvis_ref",
        "torso_gt",
        "torso_ref",
        "l_foot_contact_gt",
        "l_foot_contact_ref",
        "l_foot_gt",
        "l_foot_ref",
        "r_foot_contact_gt",
        "r_foot_contact_ref",
        "r_foot_gt",
        "r_foot_ref",
        "l_wrist_ref",
        "l_wrist_scaled_ref",
        "l_palm_ref",
        "r_wrist_ref",
        "r_wrist_scaled_ref",
        "r_palm_ref",
        "obj_pose",
    )
    point_keys = (
        "pelvis_data",
        "torso_pos",
        "waist_pos",
        "l_shoulder_data",
        "r_shoulder_data",
        "l_wrist_data",
        "r_wrist_data",
        "l_elbow_data",
        "r_elbow_data",
        "l_arm_scale_anchor_pos",
        "r_arm_scale_anchor_pos",
        "l_shoulder_pos",
        "r_shoulder_pos",
        "l_elbow_pos",
        "r_elbow_pos",
        "l_arm_endpoint_scaled_pos",
        "r_arm_endpoint_scaled_pos",
        "l_hip_pos",
        "r_hip_pos",
        "l_knee_pos",
        "r_knee_pos",
        "l_leg_branch_hip_pos",
        "l_leg_branch_knee_pos",
        "l_leg_branch_foot_pos",
        "r_leg_branch_hip_pos",
        "r_leg_branch_knee_pos",
        "r_leg_branch_foot_pos",
        "l_foot_hard_contact_point",
        "r_foot_hard_contact_point",
        "l_palm_proxy_ref",
        "l_palm_proxy_scaled_ref",
        "r_palm_proxy_ref",
        "r_palm_proxy_scaled_ref",
    )
    nested_pose_keys = (
        "l_fingers_tips_scaled",
        "l_fingers_tips_true",
        "l_fingers_chain_scaled",
        "l_fingers_chain_true",
        "r_fingers_tips_scaled",
        "r_fingers_tips_true",
        "r_fingers_chain_scaled",
        "r_fingers_chain_true",
        "l_hand_shape_joints",
        "r_hand_shape_joints",
    )
    for targets in targets_seq:
        for key in pose_keys:
            if targets.get(key, None) is not None:
                targets[key] = _transform_pose_value(targets[key], T)
        for key in point_keys:
            if targets.get(key, None) is not None:
                targets[key] = _transform_vec3_value(targets[key], T)
        for key in nested_pose_keys:
            if targets.get(key, None) is not None:
                targets[key] = _transform_nested_pose_dict(targets[key], T)
        if targets.get("body_object_contact_pairs", None) is not None:
            transformed_pairs = []
            for pair_raw in tuple(targets["body_object_contact_pairs"]):
                pair = dict(pair_raw)
                if pair.get("side_reference_point", None) is not None:
                    pair["side_reference_point"] = _transform_vec3_value(pair["side_reference_point"], T)
                if pair.get("side_reference_normal", None) is not None:
                    normal = T[:3, :3] @ np.asarray(pair["side_reference_normal"], dtype=float).reshape(3)
                    normal_norm = float(np.linalg.norm(normal))
                    if not np.isfinite(normal_norm) or normal_norm <= 1e-12:
                        raise ValueError("Body-object contact side reference normal is undefined")
                    pair["side_reference_normal"] = normal / normal_norm
                transformed_pairs.append(pair)
            targets["body_object_contact_pairs"] = tuple(transformed_pairs)
        if targets.get("scene_object_poses", None) is not None:
            targets["scene_object_poses"] = _transform_pose_array_value(
                targets["scene_object_poses"],
                T,
            )


def _apply_world_transform_to_object_payload(payload: dict, transform: np.ndarray, report: dict) -> None:
    T = np.asarray(transform, dtype=float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("world transform must be a finite 4x4 matrix")
    R = T[:3, :3]

    def _transform_pos_array(value, *, key: str):
        arr = np.asarray(value, dtype=float)
        if arr.shape[-1:] != (3,):
            return value
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{key} must be finite before applying the world transform")
        return np.einsum("...j,ij->...i", arr, R, optimize=False) + T[:3, 3]

    def _transform_quat_array(value):
        arr = np.asarray(value, dtype=float)
        if arr.shape[-1:] != (4,):
            return value
        flat = arr.reshape(-1, 4)
        if flat.shape[0] == 0:
            return arr.copy()
        rotated = (SciRot.from_matrix(R) * SciRot.from_quat(flat)).as_quat()
        return rotated.reshape(arr.shape)

    if payload.get("reference_object_pos", None) is not None:
        payload["reference_object_pos"] = _transform_pos_array(
            payload["reference_object_pos"],
            key="reference_object_pos",
        )
    if payload.get("reference_object_quat", None) is not None:
        payload["reference_object_quat"] = _transform_quat_array(payload["reference_object_quat"])
    if payload.get("scene_object_pos", None) is not None:
        payload["scene_object_pos"] = _transform_pos_array(
            payload["scene_object_pos"],
            key="scene_object_pos",
        )
    if payload.get("scene_object_quat", None) is not None:
        payload["scene_object_quat"] = _transform_quat_array(payload["scene_object_quat"])
    payload["world_canonical_heading_applied"] = np.array(bool(report.get("applied", False)))
    payload["world_canonical_heading_yaw_deg"] = np.array(float(report.get("yaw_deg", 0.0)), dtype=float)
    payload["world_canonical_heading_transform"] = np.asarray(T, dtype=float)
    payload["world_canonical_heading_pivot"] = np.asarray(report.get("pivot", np.zeros(3)), dtype=float)
    payload["world_frame_contract"] = np.array(STAGE12_WORLD_FRAME_CONTRACT)
    payload["solver_world_from_source"] = np.asarray(T, dtype=float)


def _sequence_foot_floor_z(targets_seq: list[dict]) -> float:
    vals = []
    for targets in targets_seq:
        value = targets.get("foot_floor_z", None)
        if value is None:
            continue
        floor_z = float(value)
        if np.isfinite(floor_z):
            vals.append(floor_z)
    if not vals:
        return 0.0
    vals_arr = np.asarray(vals, dtype=float)
    if float(np.max(vals_arr) - np.min(vals_arr)) > 1e-6:
        raise ValueError("foot_floor_z must be a sequence-level constant before saving")
    return float(vals_arr[0])


def _copy_payload_for_ground_zero(payload: dict, floor_z: float) -> dict:
    floor_z = float(floor_z)
    out = {}
    for key, value in payload.items():
        if isinstance(value, np.ndarray):
            out[key] = np.array(value, copy=True)
        else:
            out[key] = copy.deepcopy(value)

    for key in (
        "reference_object_pos",
        "scene_object_pos",
        "contact_target_pos_left_world",
        "contact_target_pos_right_world",
        "fingertip_pos_left_world",
        "fingertip_pos_right_world",
        "contact_target_pos_left",
        "contact_target_pos_right",
        "contact_target_pos_left_tip",
        "contact_target_pos_right_tip",
        "target_l_foot_heel_pos",
        "target_r_foot_heel_pos",
        "target_l_foot_toe_pos",
        "target_r_foot_toe_pos",
        "target_l_foot_hard_contact_point",
        "target_r_foot_hard_contact_point",
    ):
        value = out.get(key, None)
        if value is None:
            continue
        arr = np.asarray(value, dtype=float).copy()
        if arr.shape[-1:] == (3,):
            arr[..., 2] -= floor_z
            out[key] = arr

    for key in (
        "target_pelvis_T",
        "target_torso_T",
        "target_l_foot_sole_T",
        "target_r_foot_sole_T",
        "target_l_wrist_T",
        "target_r_wrist_T",
    ):
        value = out.get(key, None)
        if value is None:
            continue
        poses = np.asarray(value, dtype=float).copy()
        if poses.shape[-2:] != (4, 4):
            raise ValueError(f"{key} must contain 4x4 poses")
        poses[..., 2, 3] -= floor_z
        out[key] = poses

    # This transform is consumed by saved-artifact visualization, so it maps
    # source world directly into the serialized ground-zero world.
    # solver_world_from_source remains untouched for refine_only.
    transform = out.get("world_canonical_heading_transform", None)
    if transform is not None:
        transform_arr = np.asarray(transform, dtype=float).copy()
        if transform_arr.shape == (4, 4):
            transform_arr[2, 3] -= floor_z
            out["world_canonical_heading_transform"] = transform_arr

    out["foot_floor_z"] = np.array(0.0, dtype=float)
    out["source_foot_floor_z"] = np.array(floor_z, dtype=float)
    out["world_z_shift_applied"] = np.array(-floor_z, dtype=float)
    out["ground_zero_applied"] = np.array(True)
    return out


def _trajectory_for_ground_zero(traj: np.ndarray, floor_z: float) -> np.ndarray:
    out = np.asarray(traj, dtype=float).copy()
    if out.ndim != 2 or out.shape[1] < 3:
        raise ValueError(f"trajectory must have shape (T, nq>=3), got {out.shape}")
    out[:, 2] -= float(floor_z)
    return out


def _debug_for_ground_zero(debug: dict, saved_payload: dict, floor_z: float) -> dict:
    out = {}
    for key, value in debug.items():
        if isinstance(value, np.ndarray):
            out[key] = np.array(value, copy=True)
        else:
            out[key] = copy.deepcopy(value)

    point_keys = (
        "pelvis_tgt",
        "l_foot_tgt",
        "r_foot_tgt",
        "thumb_tgt_L",
        "index_tgt_L",
        "thumb_tgt_R",
        "index_tgt_R",
        "thumb_act_L",
        "index_act_L",
        "thumb_act_R",
        "index_act_R",
        "thumb_local_tgt_L",
        "index_local_tgt_L",
        "thumb_local_tgt_R",
        "index_local_tgt_R",
    )
    for key in point_keys:
        value = out.get(key, None)
        if value is None:
            continue
        arr = np.asarray(value, dtype=float).copy()
        if arr.ndim >= 2 and arr.shape[-1] == 3:
            arr[..., 2] -= float(floor_z)
            out[key] = arr

    obj_pose = out.get("obj_pose", None)
    if obj_pose is not None:
        arr = np.asarray(obj_pose, dtype=float).copy()
        if arr.ndim == 2 and arr.shape[1] == 16:
            mats = arr.reshape(-1, 4, 4)
            mats[:, 2, 3] -= float(floor_z)
            out["obj_pose"] = mats.reshape(arr.shape)

    out.update(saved_payload)
    return out


def _required_npz_scalar(data: np.lib.npyio.NpzFile, key: str, dtype):
    value = np.asarray(data[key], dtype=dtype).reshape(-1)
    if value.size != 1:
        raise ValueError(f"metadata {key!r} must be scalar, got shape {np.asarray(data[key]).shape}")
    return value[0]


def _validate_saved_scene_reconstruction(
    data: np.lib.npyio.NpzFile,
    expected: dict,
) -> None:
    text_keys = (
        "scene_reconstruction_contract",
        "scene_human_scaling",
        "scene_object_translation_scaling",
        "omomo_source_subject",
        "omomo_scene_scale_source",
        "grab_source_subject",
        "grab_scene_scale_source",
        "humoto_scene_scale_source",
    )
    scalar_float_keys = (
        "scene_scale",
        "scene_ground_z",
        "scene_demo_object_scale_factor",
        "omomo_source_height_m",
        "omomo_target_robot_height_m",
        "grab_source_height_m",
        "grab_target_robot_height_m",
        "humoto_source_height_m",
        "humoto_target_robot_height_m",
    )
    scalar_bool_keys = (
        "scene_reconstruction_applied",
        "scene_physical_object_scale_unchanged",
    )
    for key in text_keys:
        if key not in expected:
            continue
        actual = _npz_text_value(data, key)
        expected_value = str(
            np.asarray(expected[key], dtype=object).reshape(-1)[0]
        )
        if actual != expected_value:
            raise ValueError(
                f"Saved decouple {key} mismatch: got {actual!r}, "
                f"expected {expected_value!r}. Regenerate decouple."
            )
    for key in scalar_float_keys:
        if key not in expected:
            continue
        actual = float(_required_npz_scalar(data, key, float))
        expected_value = float(
            np.asarray(expected[key], dtype=float).reshape(-1)[0]
        )
        if not np.isclose(
            actual,
            expected_value,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                f"Saved decouple {key} mismatch: got {actual}, "
                f"expected {expected_value}. Regenerate decouple."
            )
    for key in scalar_bool_keys:
        actual = bool(_required_npz_scalar(data, key, bool))
        expected_value = bool(expected[key])
        if actual != expected_value or not expected_value:
            raise ValueError(
                f"Saved decouple {key} must be true for the current "
                "scene reconstruction contract."
            )
    saved_origin = np.asarray(
        data["scene_xy_scale_origin"],
        dtype=float,
    ).reshape(-1)
    expected_origin = np.asarray(
        expected["scene_xy_scale_origin"],
        dtype=float,
    ).reshape(-1)
    if (
        saved_origin.shape != (2,)
        or expected_origin.shape != (2,)
        or not np.allclose(
            saved_origin,
            expected_origin,
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise ValueError(
            "Saved decouple scene_xy_scale_origin does not match the "
            "current scene reconstruction."
        )
    if "omomo_scene_scale_anchor" in expected:
        actual_anchor = np.asarray(data["omomo_scene_scale_anchor"], dtype=float).reshape(-1)
        if actual_anchor.shape != (3,) or not np.allclose(actual_anchor, expected["omomo_scene_scale_anchor"], rtol=0.0, atol=1e-12):
            raise ValueError("Saved decouple OMOMO scene scale anchor does not match the current reconstruction")
    if "grab_scene_scale_anchor" in expected:
        actual_anchor = np.asarray(data["grab_scene_scale_anchor"], dtype=float).reshape(-1)
        expected_anchor = np.asarray(expected["grab_scene_scale_anchor"], dtype=float).reshape(-1)
        if actual_anchor.shape != (3,) or expected_anchor.shape != (3,) or not np.allclose(actual_anchor, expected_anchor, rtol=0.0, atol=1e-12):
            raise ValueError("Saved decouple GRAB scene scale anchor does not match the current reconstruction")
    if "humoto_scene_scale_anchor" in expected:
        actual_anchor = np.asarray(data["humoto_scene_scale_anchor"], dtype=float).reshape(-1)
        expected_anchor = np.asarray(expected["humoto_scene_scale_anchor"], dtype=float).reshape(-1)
        if actual_anchor.shape != (3,) or expected_anchor.shape != (3,) or not np.allclose(actual_anchor, expected_anchor, rtol=0.0, atol=1e-12):
            raise ValueError("Saved decouple HUMOTO scene scale anchor does not match the current reconstruction")


def _load_decouple_world_contract(
    path: str,
    *,
    source_seq_name: str,
    source_motion_sha256: str,
    robot_key: str,
    robot_model_sha256: str,
    source_fps: float,
    full_retimed_frame_count: int,
    retime_source_indices_full: np.ndarray,
    source_dataset: str,
    scene_scaled_effective: bool,
    scene_scaled_requested: bool,
    scene_reconstruction: dict | None = None,
    omomo_split: str | None = None,
    source_asset_contract: dict[str, np.ndarray] | None = None,
) -> dict:
    if not str(path).endswith(".npz"):
        raise ValueError(
            "--refine_only requires a metadata-bearing decouple .npz; "
            f"got {path!r}. Regenerate the full decouple artifact."
        )
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    required = {
        "artifact_stage",
        "world_frame_contract",
        "source_seq_name",
        "source_motion_sha256",
        "robot_key",
        "robot_model_sha256",
        "source_fps",
        "resample_ratio",
        "retimed_frame_count",
        "retimed_window_start",
        "retimed_window_end",
        "retime_source_indices",
        "solver_world_from_source",
        "world_canonical_heading_applied",
        "world_canonical_heading_yaw_deg",
        "world_canonical_heading_transform",
        "world_canonical_heading_pivot",
        "world_z_shift_applied",
        "fps",
        "dt",
        "source_dataset",
        "scene_scaled_requested",
        "scene_scaled_effective",
        "hand_position_track_policy",
        "body_scaler_applied",
        "source_foot_state_contract",
        "source_foot_sole_stick_contract",
        "source_l_foot_sole_stick_active",
        "source_l_foot_sole_stick_episode_id",
        "source_r_foot_sole_stick_active",
        "source_r_foot_sole_stick_episode_id",
    }
    source_dataset = str(source_dataset).strip().upper()
    if source_dataset == "GRAB":
        required.add("scene_object_collision_enabled")
    if scene_reconstruction is not None:
        required.update(SCENE_RECONSTRUCTION_METADATA_KEYS)
        required.update(key for key in ("grab_source_subject", "grab_source_height_m", "grab_target_robot_height_m", "grab_scene_scale_source", "grab_scene_scale_anchor") if key in scene_reconstruction)
        required.update(key for key in ("humoto_source_height_m", "humoto_target_robot_height_m", "humoto_scene_scale_source", "humoto_scene_scale_anchor") if key in scene_reconstruction)
    if source_dataset == "OMOMO":
        if omomo_split is None:
            raise ValueError("OMOMO decouple validation requires omomo_split")
        required.update(
            {
                "hand_source",
                "intermimic_hand_shape_contract",
                "intermimic_fingertip_contract",
                "omomo_split",
                "source_dataset",
                "omomo_micro_applied",
                "omomo_prefinal_hand_pose",
                "omomo_macro_body_object_collision_mode",
                "intermimic_body_contact_source",
                "omomo_object_sdf_source",
                "omomo_solver_object_geometry_scale",
                "stage12_l_foot_xy_lock_active",
                "stage12_l_foot_xy_lock_episode_id",
                "stage12_l_foot_xy_lock_point_mode",
                "stage12_r_foot_xy_lock_active",
                "stage12_r_foot_xy_lock_episode_id",
                "stage12_r_foot_xy_lock_point_mode",
            }
        )
        if scene_reconstruction is not None:
            required.update(key for key in ("omomo_source_subject", "omomo_source_height_m", "omomo_target_robot_height_m", "omomo_scene_scale_source", "omomo_scene_scale_anchor") if key in scene_reconstruction)
    if source_asset_contract is not None:
        required.update(source_asset_contract)
    stage12_foot_lock_payload = {}
    with np.load(path, allow_pickle=True) as data:
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(
                "Saved decouple is missing the strict world-frame contract fields "
                f"{missing}. Regenerate the full decouple artifact with the current pipeline."
            )
        if _npz_text_value(data, "artifact_stage") != "decouple":
            raise ValueError("Saved decouple artifact_stage must be 'decouple'; Refine output cannot be reused as Decouple input")
        if source_dataset == "GRAB":
            enabled = np.asarray(data["scene_object_collision_enabled"])
            if enabled.dtype.kind != "b" or enabled.shape != (2, full_retimed_frame_count) or not np.all(enabled[0]) or np.any(enabled[1]):
                raise ValueError("Saved GRAB decouple must disable collision for the native table plane; regenerate decouple")

        expected_text = {
            "world_frame_contract": STAGE12_WORLD_FRAME_CONTRACT,
            "source_seq_name": str(source_seq_name),
            "source_motion_sha256": str(source_motion_sha256),
            "robot_key": str(robot_key),
            "robot_model_sha256": str(robot_model_sha256),
            "source_dataset": source_dataset,
            "hand_position_track_policy": "contact_aware",
        }
        if source_dataset == "OMOMO":
            expected_text.update(
                {
                    "hand_source": INTERMIMIC_HAND_SOURCE,
                    "intermimic_hand_shape_contract": INTERMIMIC_HAND_SHAPE_CONTRACT,
                    "intermimic_fingertip_contract": INTERMIMIC_FINGERTIP_CONTRACT,
                    "omomo_split": str(omomo_split),
                    "source_dataset": "OMOMO",
                    "omomo_prefinal_hand_pose": "neutral",
                    "omomo_macro_body_object_collision_mode": OMOMO_MACRO_OBJECT_COLLISION_MODE,
                    "intermimic_body_contact_source": str(scene_reconstruction["intermimic_body_contact_source"]),
                    "omomo_object_sdf_source": OMOMO_MATERIAL_SDF_CONTRACT,
                    "omomo_solver_object_geometry_scale": "demo_scale",
                }
            )
        for key, expected in expected_text.items():
            actual = _npz_text_value(data, key)
            if actual != expected:
                raise ValueError(
                    f"Saved decouple {key} mismatch: got {actual!r}, expected {expected!r}. "
                    "Regenerate decouple for this exact source and robot."
                )
        if source_asset_contract is not None:
            for key, expected in source_asset_contract.items():
                actual = np.asarray(data[key]).astype(str)
                expected_array = np.asarray(expected).astype(str)
                if actual.shape != expected_array.shape or not np.array_equal(actual, expected_array):
                    raise ValueError(
                        f"Saved decouple {key} does not match the current GRAB decoder asset contract. "
                        "Regenerate decouple from the current source assets."
                    )
        _required_npz_scalar(data, "scene_scaled_requested", bool)
        saved_scene_scaled_effective = bool(_required_npz_scalar(data, "scene_scaled_effective", bool))
        if saved_scene_scaled_effective != bool(scene_scaled_effective):
            raise ValueError("Saved decouple scene_scaled contract does not match the current request; regenerate decouple")
        if source_dataset in {"HUMOTO", "GRAB", "OMOMO"}:
            validate_scene_scaling_decision(data, requested=scene_scaled_requested)
        if not bool(_required_npz_scalar(data, "body_scaler_applied", bool)):
            raise ValueError("Saved decouple did not pass through BodyScaler; regenerate decouple")
        if source_dataset == "OMOMO" and bool(_required_npz_scalar(data, "omomo_micro_applied", bool)):
            raise ValueError(
                "Saved OMOMO decouple must have omomo_micro_applied=false. "
                "Regenerate decouple with the current body-only decouple pipeline."
            )
        if scene_reconstruction is not None:
            _validate_saved_scene_reconstruction(
                data,
                scene_reconstruction,
            )

        saved_source_fps = float(_required_npz_scalar(data, "source_fps", float))
        if not np.isfinite(saved_source_fps) or not np.isclose(
            saved_source_fps,
            float(source_fps),
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                "Saved decouple source_fps mismatch: "
                f"got {saved_source_fps}, expected {float(source_fps)}."
            )
        saved_resample_ratio = float(_required_npz_scalar(data, "resample_ratio", float))
        expected_resample_ratio = float(TRAINING_SAVE_FPS) / float(source_fps)
        if not np.isfinite(saved_resample_ratio) or not np.isclose(
            saved_resample_ratio,
            expected_resample_ratio,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                "Saved decouple resample_ratio mismatch: "
                f"got {saved_resample_ratio}, expected {expected_resample_ratio}."
            )

        saved_count = int(_required_npz_scalar(data, "retimed_frame_count", int))
        saved_start = int(_required_npz_scalar(data, "retimed_window_start", int))
        saved_end = int(_required_npz_scalar(data, "retimed_window_end", int))
        expected_count = int(full_retimed_frame_count)
        if saved_count != expected_count or saved_start != 0 or saved_end != expected_count:
            raise ValueError(
                "Saved decouple must be the canonical full retimed sequence: "
                f"count/window={saved_count}/[{saved_start}, {saved_end}), "
                f"expected {expected_count}/[0, {expected_count})."
            )
        if str(_required_npz_scalar(data, "source_foot_sole_stick_contract", str)) != SOURCE_SOLE_STICK_SCHEDULE_CONTRACT:
            raise ValueError(f"Saved decouple source_foot_sole_stick_contract must be {SOURCE_SOLE_STICK_SCHEDULE_CONTRACT!r}")
        if str(_required_npz_scalar(data, "source_foot_state_contract", str)) != SOURCE_FOOT_STATE_CONTRACT:
            raise ValueError(f"Saved decouple source_foot_state_contract must be {SOURCE_FOOT_STATE_CONTRACT!r}")
        for side_key in ("l", "r"):
            validate_sole_stick_episode_tracks(data[f"source_{side_key}_foot_sole_stick_active"], data[f"source_{side_key}_foot_sole_stick_episode_id"], saved_count, side=side_key)
        if source_dataset == "OMOMO":
            for side_key in ("l", "r"):
                prefix = f"stage12_{side_key}_foot_xy_lock"
                active = np.asarray(data[f"{prefix}_active"], dtype=bool).reshape(-1)
                episode_id = np.asarray(data[f"{prefix}_episode_id"], dtype=int).reshape(-1)
                point_mode = np.asarray(data[f"{prefix}_point_mode"], dtype=str).reshape(-1)
                if active.shape != (saved_count,) or episode_id.shape != (saved_count,) or point_mode.shape != (saved_count,):
                    raise ValueError(f"Saved decouple {prefix} fields must all have shape {(saved_count,)}")
                if np.any(active & (episode_id < 0)) or np.any(active & (point_mode != "official_toe")):
                    raise ValueError(f"Saved decouple {prefix} has an active frame without a valid episode and point mode")
                stage12_foot_lock_payload[f"{prefix}_active"] = active.copy()
                stage12_foot_lock_payload[f"{prefix}_episode_id"] = episode_id.copy()
                stage12_foot_lock_payload[f"{prefix}_point_mode"] = point_mode.copy()

        saved_retime = np.asarray(data["retime_source_indices"], dtype=float).reshape(-1)
        expected_retime = np.asarray(retime_source_indices_full, dtype=float).reshape(-1)
        if saved_retime.shape != expected_retime.shape or not np.allclose(
            saved_retime,
            expected_retime,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "Saved decouple retime_source_indices do not match the current full retime map. "
                "Regenerate decouple with the current source and 50 Hz time grid."
            )

        solver_world_from_source = np.asarray(data["solver_world_from_source"], dtype=float)
        if solver_world_from_source.shape != (4, 4) or not np.all(np.isfinite(solver_world_from_source)):
            raise ValueError("solver_world_from_source must be a finite 4x4 transform")
        if not np.allclose(solver_world_from_source[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-10):
            raise ValueError("solver_world_from_source has an invalid homogeneous bottom row")
        rotation = solver_world_from_source[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or not np.isclose(
            np.linalg.det(rotation),
            1.0,
            atol=1e-8,
        ):
            raise ValueError("solver_world_from_source rotation is not a valid SO(3) rotation")
        if not np.allclose(rotation[2], np.array([0.0, 0.0, 1.0]), atol=1e-10) or not np.allclose(
            rotation[:, 2],
            np.array([0.0, 0.0, 1.0]),
            atol=1e-10,
        ):
            raise ValueError("solver_world_from_source must be a heading-only world transform")
        if abs(float(solver_world_from_source[2, 3])) > 1e-10:
            raise ValueError(
                "solver_world_from_source contains a z translation; "
                "ground-zero must be stored only in world_z_shift_applied."
            )

        world_z_shift_applied = float(_required_npz_scalar(data, "world_z_shift_applied", float))
        fps = float(_required_npz_scalar(data, "fps", float))
        dt = float(_required_npz_scalar(data, "dt", float))
        if not np.isfinite(world_z_shift_applied):
            raise ValueError("world_z_shift_applied must be finite")
        if not np.isclose(fps, TRAINING_SAVE_FPS, rtol=0.0, atol=1e-12):
            raise ValueError(f"Saved decouple fps must be {TRAINING_SAVE_FPS}, got {fps}")
        if not np.isclose(dt, 1.0 / TRAINING_SAVE_FPS, rtol=0.0, atol=1e-12):
            raise ValueError(f"Saved decouple dt must be {1.0 / TRAINING_SAVE_FPS}, got {dt}")

        saved_world_from_source = np.asarray(data["world_canonical_heading_transform"], dtype=float)
        expected_saved_world = solver_world_from_source.copy()
        expected_saved_world[2, 3] += world_z_shift_applied
        if saved_world_from_source.shape != (4, 4) or not np.allclose(
            saved_world_from_source,
            expected_saved_world,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "world_canonical_heading_transform is not solver_world_from_source plus "
                "world_z_shift_applied."
            )

        applied = bool(_required_npz_scalar(data, "world_canonical_heading_applied", bool))
        yaw_deg = float(_required_npz_scalar(data, "world_canonical_heading_yaw_deg", float))
        pivot = np.asarray(data["world_canonical_heading_pivot"], dtype=float).reshape(-1)
        if pivot.shape != (3,) or not np.all(np.isfinite(pivot)):
            raise ValueError("world_canonical_heading_pivot must be a finite vec3")

    return {
        "solver_world_from_source": solver_world_from_source.copy(),
        "world_z_shift_applied": world_z_shift_applied,
        "fps": fps,
        "stage12_foot_lock_payload": stage12_foot_lock_payload,
        "heading_report": {
            "applied": applied,
            "yaw_deg": yaw_deg,
            "pivot": pivot.copy(),
        },
    }


def _load_reference_object_geometry(root: str, seq: str, object_name: str | None):
    if object_name is None or not str(object_name).strip():
        return None
    try:
        from geometry.humoto_object_sdf import resolve_object_mesh_path
    except Exception:
        return None

    object_name = str(object_name)
    mesh_path = resolve_object_mesh_path(root, object_name, seq_name=seq)
    if mesh_path is None or not os.path.exists(mesh_path):
        return None
    yaml_path = os.path.join(root, "objects", object_name, f"{object_name}.yaml")
    object_mass = 0.3
    if os.path.exists(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                meta = yaml.safe_load(f) or {}
            if "weight" in meta:
                object_mass = float(meta["weight"])
        except Exception:
            object_mass = 0.3
    return _load_object_geometry_from_mesh_path(
        mesh_path,
        object_mass=object_mass,
        object_mass_source="object_yaml_weight",
        strict=False,
    )


def _load_object_geometry_from_mesh_path(
    mesh_path: str | os.PathLike | None,
    *,
    object_mass: float = 0.3,
    object_mass_source: str = "object_default",
    strict: bool = False,
):
    if mesh_path is None or not str(mesh_path).strip():
        if strict:
            raise FileNotFoundError("object mesh path is empty")
        return None
    try:
        import trimesh
    except Exception as exc:
        if strict:
            raise RuntimeError("trimesh is required to load object geometry") from exc
        return None

    mesh_path = str(Path(mesh_path).expanduser())
    if not os.path.exists(mesh_path):
        if strict:
            raise FileNotFoundError(f"object mesh not found: {mesh_path}")
        return None
    try:
        mesh = trimesh.load(mesh_path, force='mesh')
        if hasattr(mesh, "geometry"):
            dumped = mesh.dump(concatenate=True)
            mesh = dumped if not isinstance(dumped, list) else trimesh.util.concatenate(
                [g for g in dumped if isinstance(g, trimesh.Trimesh) and g.faces is not None and len(g.faces) > 0]
            )
        if not isinstance(mesh, trimesh.Trimesh) or mesh.faces is None or len(mesh.faces) == 0:
            if strict:
                raise ValueError(f"object mesh has no faces: {mesh_path}")
            return None
        if np.linalg.norm(np.asarray(mesh.extents, dtype=float)) > 5.0:
            mesh.apply_scale(0.001)
        obb_ext = np.asarray(mesh.bounding_box_oriented.primitive.extents, dtype=float).reshape(3)
        ext_sorted = np.sort(obb_ext)
        a, b, c = ext_sorted[0], ext_sorted[1], ext_sorted[2]
        tall_sym = abs(a - b) / max(b, 1e-8)
        flat_sym = abs(b - c) / max(c, 1e-8)
        fit_score = min(tall_sym, flat_sym)
        is_cylinder = fit_score < 0.08
        if is_cylinder and tall_sym <= flat_sym:
            object_type = "cylinder"
            object_size = np.asarray([0.25 * (a + b), c], dtype=float)
        elif is_cylinder:
            object_type = "cylinder"
            object_size = np.asarray([0.25 * (b + c), a], dtype=float)
        else:
            object_type = "box"
            object_size = obb_ext.astype(float)
        return {
            "object_type": np.array(object_type, dtype=object),
            "object_size": object_size,
            "object_mass": np.array(object_mass, dtype=float),
            "object_mesh_path": np.array(mesh_path, dtype=object),
            "object_obb_size": obb_ext.astype(float),
            "object_type_source": np.array("mesh_primitive_fit", dtype=object),
            "object_mass_source": np.array(object_mass_source, dtype=object),
            "object_fit_score": np.array(float(fit_score), dtype=float),
        }
    except Exception as exc:
        if strict:
            raise RuntimeError(f"failed to load object geometry from {mesh_path}") from exc
        return None


def _resolve_scene_object_mesh_paths(root: str, seq: str, scene_names: list[str]) -> np.ndarray:
    try:
        from geometry.humoto_object_sdf import resolve_object_mesh_path
    except Exception:
        return np.asarray(["" for _ in scene_names], dtype=object)
    paths = []
    for name in scene_names:
        mesh_path = resolve_object_mesh_path(root, name, seq_name=seq)
        paths.append("" if mesh_path is None else str(mesh_path))
    return np.asarray(paths, dtype=object)


def _load_static_scene_object_poses(root: str, seq: str, unit_scale: float, world_offset: np.ndarray):
    try:
        import trimesh
    except Exception:
        return [], None
    glb_path = os.path.join(root, "sequence", seq, f"{seq}.glb")
    if not os.path.isfile(glb_path):
        return [], None
    try:
        scene = trimesh.load(glb_path, force="scene")
    except Exception:
        return [], None
    if not isinstance(scene, trimesh.Scene):
        return [], None
    out = []
    for node_name in scene.graph.nodes_geometry:
        geom_name = scene.graph[node_name][1]
        key = str(node_name or geom_name).strip()
        if not key:
            continue
        joined = key.lower()
        if any(tag in joined for tag in ("mixamorig", "mesh_template", "mesh_eyes")):
            continue
        T_scene, _ = scene.graph.get(node_name)
        T_scene = np.asarray(T_scene, dtype=float)
        T_extract = GLTF_TO_EXTRACT @ T_scene @ EXTRACT_TO_GLTF
        T_extract = np.array(T_extract, dtype=float, copy=True)
        T_extract[:3, 3] = T_extract[:3, 3] * float(unit_scale) + np.asarray(world_offset, dtype=float).reshape(3)
        out.append((key, T_extract))
    return out, glb_path


def _sanitize_object_name(value) -> str | None:
    if value is None:
        return None
    name = str(value).strip()
    return name or None


def _scene_object_candidates(root: str, seq: str, sequence_data: dict, T: int):
    scene_names = [_sanitize_object_name(x) for x in sequence_data.get("scene_object_names", [])]
    scene_names = [x for x in scene_names if x is not None]
    scene_T = sequence_data.get("scene_object_T", None)
    scene_T_arr = np.asarray(scene_T, dtype=float) if scene_T is not None else None
    if (
        scene_T_arr is not None
        and scene_T_arr.ndim == 4
        and len(scene_names) == scene_T_arr.shape[0]
        and scene_T_arr.shape[-2:] == (4, 4)
    ):
        return scene_names, scene_T_arr

    static_scene, _ = _load_static_scene_object_poses(
        root,
        seq,
        float(sequence_data.get("unit_scale", 1.0)),
        np.asarray(sequence_data.get("world_offset", np.zeros(3)), dtype=float),
    )
    if not static_scene:
        return scene_names, None
    static_names = [_sanitize_object_name(name) for name, _ in static_scene]
    static_names = [x for x in static_names if x is not None]
    static_mats = np.asarray([mat for _, mat in static_scene], dtype=float)
    static_mats = np.repeat(static_mats[:, None, :, :], T, axis=1)
    return static_names, static_mats


def _match_scene_object_name_from_pose(
    obj_T: np.ndarray | None,
    scene_names: list[str],
    scene_T: np.ndarray | None,
) -> str | None:
    if obj_T is None or scene_T is None or not scene_names:
        return None
    obj_arr = np.asarray(obj_T, dtype=float)
    scene_arr = np.asarray(scene_T, dtype=float)
    if obj_arr.ndim != 3 or obj_arr.shape[-2:] != (4, 4):
        return None
    if scene_arr.ndim != 4 or scene_arr.shape[-2:] != (4, 4):
        return None
    if scene_arr.shape[0] != len(scene_names):
        return None
    frames = min(obj_arr.shape[0], scene_arr.shape[1])
    if frames <= 0:
        return None
    obj_pos = obj_arr[:frames, :3, 3]
    scene_pos = scene_arr[:, :frames, :3, 3]
    dists = np.linalg.norm(scene_pos - obj_pos[None, :, :], axis=2)
    scores = np.median(dists, axis=1)
    best = int(np.argmin(scores))
    return scene_names[best]


def _resolve_reference_object(root: str, seq: str, sequence_data: dict, T: int):
    raw_obj_name = _sanitize_object_name(sequence_data.get("obj_name", None))
    scene_names, scene_T = _scene_object_candidates(root, seq, sequence_data, T)
    if raw_obj_name is not None:
        return raw_obj_name, scene_names, scene_T
    matched_name = _match_scene_object_name_from_pose(sequence_data.get("obj_T", None), scene_names, scene_T)
    return matched_name, scene_names, scene_T


def _build_object_metadata(root: str, seq: str, sequence_data: dict, T: int) -> dict:
    payload = {}
    source_dataset = str(sequence_data.get("source_dataset", "")).strip().upper()
    is_grab = source_dataset == "GRAB"
    obj_T = sequence_data.get('obj_T', None)
    if obj_T is not None and len(obj_T) > 0:
        object_pos, object_quat = _poses_to_pos_quat(obj_T)
        payload["reference_object_pos"] = np.asarray(object_pos, dtype=float)
        payload["reference_object_quat"] = np.asarray(object_quat, dtype=float)
    else:
        payload["reference_object_pos"] = np.zeros((T, 3), dtype=float)
        payload["reference_object_quat"] = np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=float), (T, 1))
    payload["reference_object_quat_order"] = np.array("xyzw")

    obj_name, scene_names, scene_T = _resolve_reference_object(root, seq, sequence_data, T)
    payload["reference_object_name"] = np.array("" if obj_name is None else str(obj_name), dtype=object)

    provided_object_mesh = _payload_text_value(sequence_data.get("object_mesh_path", None))
    if provided_object_mesh is not None:
        geom = _load_object_geometry_from_mesh_path(
            provided_object_mesh,
            object_mass=0.3,
            object_mass_source="grab_default" if is_grab else "sequence_object_mesh",
            strict=is_grab,
        )
    else:
        geom = _load_reference_object_geometry(root, seq, obj_name)
    if geom is None:
        if is_grab:
            raise FileNotFoundError(
                "GRAB sequence is missing a usable object mesh path. "
                "Download/extract tools/object_meshes/contact_meshes before running --grab."
            )
        payload["reference_object_type"] = np.array("box", dtype=object)
        payload["reference_object_size"] = np.asarray([0.1, 0.1, 0.1], dtype=float)
        payload["reference_object_mass"] = np.array(0.3, dtype=float)
        payload["reference_object_obb_size"] = np.asarray([0.1, 0.1, 0.1], dtype=float)
        payload["reference_object_type_source"] = np.array("fallback_default", dtype=object)
        payload["reference_object_mass_source"] = np.array("fallback_default", dtype=object)
        payload["reference_object_fit_score"] = np.array(np.nan, dtype=float)
    else:
        payload.update({f"reference_{key}": value for key, value in geom.items()})

    payload["scene_object_names"] = np.asarray(scene_names, dtype=object)
    provided_scene_mesh_paths = sequence_data.get("scene_object_mesh_paths", None)
    if provided_scene_mesh_paths is not None:
        provided_scene_mesh_paths = np.asarray(provided_scene_mesh_paths, dtype=object).reshape(-1)
    if provided_scene_mesh_paths is not None and provided_scene_mesh_paths.shape[0] == len(scene_names):
        payload["scene_object_mesh_paths"] = provided_scene_mesh_paths.copy()
    elif is_grab and scene_names:
        raise FileNotFoundError(
            "GRAB sequence is missing scene object mesh paths. "
            "Download/extract tools/object_meshes/contact_meshes before running --grab."
        )
    else:
        payload["scene_object_mesh_paths"] = _resolve_scene_object_mesh_paths(root, seq, scene_names)
    if scene_T is not None and np.asarray(scene_T).ndim == 4 and len(scene_names) == np.asarray(scene_T).shape[0]:
        scene_pos, scene_quat = _poses_to_pos_quat(scene_T)
        payload["scene_object_pos"] = np.asarray(scene_pos, dtype=float)
        payload["scene_object_quat"] = np.asarray(scene_quat, dtype=float)
    else:
        payload["scene_object_pos"] = np.zeros((0, T, 3), dtype=float)
        payload["scene_object_quat"] = np.zeros((0, T, 4), dtype=float)
    if np.asarray(payload["scene_object_names"], dtype=object).size == 0:
        if obj_name is None or not str(obj_name).strip():
            raise ValueError("sequence has neither scene objects nor a reference object")
        payload["scene_object_names"] = np.asarray([str(obj_name)], dtype=object)
        reference_mesh_path = _payload_text_value(payload.get("reference_object_mesh_path", None))
        payload["scene_object_mesh_paths"] = np.asarray(
            ["" if reference_mesh_path is None else reference_mesh_path],
            dtype=object,
        )
        payload["scene_object_pos"] = np.asarray(payload["reference_object_pos"], dtype=float)[None]
        payload["scene_object_quat"] = np.asarray(payload["reference_object_quat"], dtype=float)[None]
    object_count = int(
        np.asarray(payload["scene_object_names"], dtype=object).size
    )
    scene_scale = np.asarray(
        sequence_data.get(
            "scene_object_scale",
            np.ones((object_count, T), dtype=float),
        ),
        dtype=float,
    )
    if scene_scale.shape != (object_count, T):
        raise ValueError(
            "scene_object_scale must have shape "
            f"({object_count}, {T}), got {scene_scale.shape}"
        )
    scene_active = np.asarray(
        sequence_data.get(
            "scene_object_active",
            np.ones((object_count, T), dtype=bool),
        ),
        dtype=bool,
    )
    if scene_active.shape != (object_count, T):
        raise ValueError(
            "scene_object_active must have shape "
            f"({object_count}, {T}), got {scene_active.shape}"
        )
    if (
        not np.all(np.isfinite(scene_scale))
        or np.any(scene_scale < 0.0)
        or np.any(scene_active & (scene_scale <= 0.0))
    ):
        raise ValueError(
            "scene_object_scale must be non-negative and positive while active"
        )
    scene_auto_unit_scale = np.asarray(
        sequence_data.get(
            "scene_object_auto_unit_scale",
            np.ones((object_count,), dtype=bool),
        ),
        dtype=bool,
    ).reshape(-1)
    if scene_auto_unit_scale.shape != (object_count,):
        raise ValueError(
            "scene_object_auto_unit_scale must have shape "
            f"({object_count},), got {scene_auto_unit_scale.shape}"
        )
    payload["scene_object_scale"] = scene_scale.copy()
    scene_demo_scale = np.asarray(
        sequence_data.get("scene_object_demo_scale", scene_scale),
        dtype=float,
    )
    if (
        scene_demo_scale.shape != (object_count, T)
        or not np.all(np.isfinite(scene_demo_scale))
        or np.any(scene_demo_scale < 0.0)
        or np.any(scene_active & (scene_demo_scale <= 0.0))
    ):
        raise ValueError(
            "scene_object_demo_scale must be non-negative, positive while "
            f"active, and have shape ({object_count}, {T})"
        )
    payload["scene_object_demo_scale"] = scene_demo_scale.copy()
    payload["scene_object_active"] = scene_active.copy()
    scene_collision_enabled = np.asarray(sequence_data.get("scene_object_collision_enabled", np.ones_like(scene_active, dtype=bool)))
    if scene_collision_enabled.dtype.kind != "b" or scene_collision_enabled.shape != scene_active.shape:
        raise ValueError("scene_object_collision_enabled must be boolean and match scene_object_active")
    payload["scene_object_collision_enabled"] = scene_collision_enabled.copy()
    payload["scene_object_auto_unit_scale"] = (
        scene_auto_unit_scale.copy()
    )
    reference_scale = np.asarray(
        sequence_data.get("obj_scale", np.ones((T,), dtype=float)),
        dtype=float,
    ).reshape(-1)
    if reference_scale.shape != (T,):
        raise ValueError(
            f"obj_scale must have shape ({T},), got {reference_scale.shape}"
        )
    payload["reference_object_scale"] = reference_scale.copy()
    reference_demo_scale = np.asarray(
        sequence_data.get("obj_demo_scale", reference_scale),
        dtype=float,
    ).reshape(-1)
    if (
        reference_demo_scale.shape != (T,)
        or not np.all(np.isfinite(reference_demo_scale))
        or np.any(reference_demo_scale < 0.0)
    ):
        raise ValueError(
            f"obj_demo_scale must have shape ({T},) and be non-negative"
        )
    payload["reference_object_demo_scale"] = (
        reference_demo_scale.copy()
    )
    payload["reference_object_auto_unit_scale"] = np.asarray(
        bool(sequence_data.get("object_mesh_auto_unit_scale", True))
    )
    payload["scene_object_quat_order"] = np.array("xyzw")
    return payload


def _payload_text_value(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0] if value.size > 0 else None
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _npz_text_value(data: np.lib.npyio.NpzFile, key: str) -> str | None:
    if key not in data:
        return None
    try:
        arr = np.asarray(data[key], dtype=object).reshape(-1)
    except Exception:
        return None
    if arr.size <= 0 or arr[0] is None:
        return None
    text = str(arr[0]).strip()
    return text or None


def _point_from_pose_entry(entry, *, label: str) -> np.ndarray:
    arr = np.asarray(entry, dtype=float)
    if arr.shape != (4, 4):
        raise ValueError(f"{label} must be a 4x4 pose, got {arr.shape}")
    return np.asarray(arr[:3, 3], dtype=float)


def _target_fingertip_points(targets: dict, prefix: str) -> np.ndarray:
    tips = targets.get(f"{prefix}_fingers_tips_true", None)
    if not isinstance(tips, dict):
        raise ValueError(f"missing {prefix}_fingers_tips_true for contact payload")
    return np.asarray(
        [_point_from_pose_entry(tips[finger], label=f"{prefix}_tip_{finger}") for finger in FINGERTIP_NAMES],
        dtype=float,
    )


def _target_contact_marker_points(targets: dict, prefix: str) -> np.ndarray:
    is_omomo = (
        str(targets.get("source_dataset", "")).strip().upper()
        == "OMOMO"
    )
    chain_key = (
        f"{prefix}_hand_shape_joints"
        if is_omomo
        else f"{prefix}_fingers_chain_true"
    )
    chain = targets.get(chain_key, None)
    if not isinstance(chain, dict):
        raise ValueError(f"missing {chain_key} for contact payload")
    specs = (
        ("thumb", "j1"),
        ("thumb", "j3"),
        ("index", "j2"),
        ("middle", "j2"),
        ("ring", "j2"),
        ("pinky", "j2"),
    )
    points = []
    for finger, joint_label in specs:
        finger_chain = chain.get(finger, None)
        if not isinstance(finger_chain, dict) or joint_label not in finger_chain:
            raise ValueError(
                f"missing {chain_key}[{finger!r}]"
                f"[{joint_label!r}]"
            )
        points.append(_point_from_pose_entry(finger_chain[joint_label], label=f"{prefix}_{finger}_{joint_label}"))
    return np.asarray(points, dtype=float)


def _surface_query_object_points(points_obj: np.ndarray, object_sdf, *, need_nearest: bool):
    points = np.asarray(points_obj, dtype=np.float64)
    flat = points.reshape(-1, 3)
    finite = np.isfinite(flat).all(axis=1)
    distances = np.full((flat.shape[0],), np.inf, dtype=np.float32)
    nearest = np.zeros((flat.shape[0], 3), dtype=np.float32)
    valid = np.zeros((flat.shape[0],), dtype=bool)
    if np.any(finite):
        object_sdf.update_pose(np.eye(4, dtype=np.float64))
        surface_d, nearest_obj, _ = object_sdf.unsigned_surface_query_world(
            flat[finite],
            need_nearest=need_nearest,
        )
        distances[finite] = np.asarray(surface_d, dtype=np.float32).reshape(-1)
        valid[finite] = np.isfinite(distances[finite])
        if need_nearest and nearest_obj is not None:
            nearest[finite] = np.asarray(nearest_obj, dtype=np.float32).reshape(-1, 3)
    return (
        nearest.reshape(points.shape).astype(np.float32),
        distances.reshape(points.shape[:-1]).astype(np.float32),
        valid.reshape(points.shape[:-1]),
    )


def _masked_point_centroid(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool)
    if pts.ndim != 4 or pts.shape[-1] != 3:
        raise ValueError(f"points must have shape (T, N, P, 3), got {pts.shape}")
    if valid.shape != pts.shape[:-1]:
        raise ValueError(f"mask shape {valid.shape} does not match points {pts.shape[:-1]}")
    finite = np.isfinite(pts).all(axis=-1)
    weights = (valid & finite).astype(np.float64)
    denom = weights.sum(axis=2)
    out = np.full(pts.shape[:2] + (3,), np.nan, dtype=np.float32)
    active = denom > 0.0
    if np.any(active):
        summed = np.sum(np.where(weights[..., None] > 0.0, pts, 0.0), axis=2)
        out[active] = (summed[active] / denom[active, None]).astype(np.float32)
    return out


def _scene_object_contact_inputs(object_payload: dict, target_count: int):
    names = np.asarray(object_payload.get("scene_object_names", []), dtype=object).reshape(-1)
    mesh_paths = np.asarray(object_payload.get("scene_object_mesh_paths", []), dtype=object).reshape(-1)
    pos = np.asarray(object_payload.get("scene_object_pos", np.zeros((0, target_count, 3))), dtype=float)
    quat = np.asarray(object_payload.get("scene_object_quat", np.zeros((0, target_count, 4))), dtype=float)
    scale = np.asarray(
        object_payload.get(
            "scene_object_scale",
            np.ones((names.shape[0], target_count), dtype=float),
        ),
        dtype=float,
    )
    demo_scale = np.asarray(
        object_payload.get("scene_object_demo_scale", scale),
        dtype=float,
    )
    active = np.asarray(
        object_payload.get(
            "scene_object_active",
            np.ones((names.shape[0], target_count), dtype=bool),
        ),
        dtype=bool,
    )
    auto_unit_scale = np.asarray(
        object_payload.get(
            "scene_object_auto_unit_scale",
            np.ones((names.shape[0],), dtype=bool),
        ),
        dtype=bool,
    ).reshape(-1)
    object_count = int(names.shape[0])
    if object_count <= 0:
        raise ValueError("scene object payload must contain every sequence object")
    if mesh_paths.shape != (object_count,):
        raise ValueError(f"scene_object_mesh_paths shape {mesh_paths.shape} != {(object_count,)}")
    if pos.shape != (object_count, target_count, 3):
        raise ValueError(f"scene_object_pos shape {pos.shape} != {(object_count, target_count, 3)}")
    if quat.shape != (object_count, target_count, 4):
        raise ValueError(f"scene_object_quat shape {quat.shape} != {(object_count, target_count, 4)}")
    if scale.shape != (object_count, target_count):
        raise ValueError(
            f"scene_object_scale shape {scale.shape} != "
            f"{(object_count, target_count)}"
        )
    if demo_scale.shape != (object_count, target_count):
        raise ValueError(
            f"scene_object_demo_scale shape {demo_scale.shape} != "
            f"{(object_count, target_count)}"
        )
    if active.shape != (object_count, target_count):
        raise ValueError(
            f"scene_object_active shape {active.shape} != "
            f"{(object_count, target_count)}"
        )
    if auto_unit_scale.shape != (object_count,):
        raise ValueError(
            "scene_object_auto_unit_scale shape "
            f"{auto_unit_scale.shape} != {(object_count,)}"
        )
    if (
        not np.all(np.isfinite(scale))
        or not np.all(np.isfinite(demo_scale))
        or np.any(scale < 0.0)
        or np.any(demo_scale < 0.0)
        or np.any(active & (scale <= 0.0))
        or np.any(active & (demo_scale <= 0.0))
    ):
        raise ValueError(
            "physical/demo scene object scales must be non-negative and "
            "positive while active"
        )
    poses = np.broadcast_to(
        np.eye(4, dtype=float),
        (object_count, target_count, 4, 4),
    ).copy()
    poses[..., :3, :3] = SciRot.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(object_count, target_count, 3, 3)
    poses[..., :3, 3] = pos
    return (
        names,
        mesh_paths,
        poses,
        scale,
        demo_scale,
        active,
        auto_unit_scale,
    )


def _attach_multi_object_contact_payload(
    object_payload: dict,
    targets_seq: list[dict],
    *, fps: float = TRAINING_SAVE_FPS, urdf: str = DEFAULT_G1_DEXTEROUS_URDF,
) -> None:
    from geometry.humoto_object_sdf import ApproxMeshSDF, HumotoMeshSDF

    target_count = int(len(targets_seq))
    if target_count <= 0:
        raise ValueError("contact payload requires at least one target frame")
    source_datasets = {
        str(targets.get("source_dataset", "")).strip().upper()
        for targets in targets_seq
    }
    if len(source_datasets) != 1:
        raise ValueError("contact payload targets must use one source dataset")
    source_dataset = next(iter(source_datasets))
    object_sdf_type = HumotoMeshSDF if source_dataset == "HUMOTO" else ApproxMeshSDF
    (
        names,
        mesh_paths,
        object_poses,
        _physical_object_scales,
        demo_object_scales,
        object_active,
        object_auto_unit_scale,
    ) = _scene_object_contact_inputs(object_payload, target_count)
    object_count = int(names.shape[0])
    finger_count = len(FINGERTIP_NAMES)
    semantics = load_robot_semantics(urdf)
    left_target_links, right_target_links = semantics.contact_target_link_names("l"), semantics.contact_target_link_names("r")
    marker_count = len(left_target_links)
    if source_dataset == "OMOMO":
        empty_truth = np.zeros((target_count, object_count, finger_count), dtype=np.float32)
        empty_distance = np.full_like(empty_truth, np.inf)
        empty_tip = np.full((target_count, object_count, finger_count, 3), np.nan, dtype=np.float32)
        empty_target = np.full((target_count, object_count, marker_count, 3), np.nan, dtype=np.float32)
        empty_valid = np.zeros((target_count, object_count, marker_count), dtype=np.float32)
        object_payload.update({
            "contact_representation": np.asarray("robot_surface_material_sdf_in_final", dtype=object),
            "contact_schedule": np.asarray("wrist_object_motion_coherence", dtype=object),
            "contact_source": np.asarray("omomo_wrist_only", dtype=object),
            "contact_truth_left": empty_truth.copy(),
            "contact_truth_right": empty_truth.copy(),
            "contact_distance_left": empty_distance.copy(),
            "contact_distance_right": empty_distance.copy(),
            "contact_target_pos_left_obj": empty_target.copy(),
            "contact_target_pos_left_world": empty_target.copy(),
            "contact_target_valid_left": empty_valid.copy(),
            "contact_target_pos_right_obj": empty_target.copy(),
            "contact_target_pos_right_world": empty_target.copy(),
            "contact_target_valid_right": empty_valid.copy(),
            "contact_target_link_names_left": np.asarray(left_target_links, dtype=str),
            "contact_target_link_names_right": np.asarray(right_target_links, dtype=str),
            "contact_target_frame": np.asarray("material_sdf_runtime", dtype=object),
            "contact_target_source": np.asarray("robot_urdf_surface", dtype=object),
            "fingertip_pos_left_obj": empty_tip.copy(),
            "fingertip_pos_right_obj": empty_tip.copy(),
            "fingertip_pos_left_world": np.full((target_count, finger_count, 3), np.nan, dtype=np.float32),
            "fingertip_pos_right_world": np.full((target_count, finger_count, 3), np.nan, dtype=np.float32),
            "fingertip_material_signed_distance_left": empty_distance.copy(),
            "fingertip_material_signed_distance_right": empty_distance.copy(),
            "fingertip_names": np.asarray(FINGERTIP_NAMES, dtype=str),
            "fingertip_frame": np.asarray("not_applicable", dtype=object),
            "fingertip_source": np.asarray("not_used_omomo_wrist_only", dtype=object),
        })
        for side_name, prefix in (("left", "l"), ("right", "r")):
            object_payload[f"contact_activity_{side_name}"] = np.zeros((target_count, object_count), dtype=np.float32)
            object_payload[f"contact_target_mask_{side_name}"] = np.zeros((target_count, object_count), dtype=np.float32)
            object_payload[f"contact_role_mask_{side_name}"] = np.zeros((target_count, object_count), dtype=np.float32)
            object_payload[f"contact_target_local_pos_{side_name}"] = np.full((target_count, object_count, 3), np.nan, dtype=np.float32)
            object_payload[f"contact_target_pos_{side_name}"] = np.full((target_count, object_count, 3), np.nan, dtype=np.float32)
            object_payload[f"contact_target_local_pos_{side_name}_tip"] = np.full((target_count, object_count, 3), np.nan, dtype=np.float32)
            object_payload[f"contact_target_pos_{side_name}_tip"] = np.full((target_count, object_count, 3), np.nan, dtype=np.float32)
            object_payload[f"contact_object_index_{side_name}"] = np.full((target_count, finger_count), -1, dtype=np.int32)
            for targets in targets_seq:
                targets[f"{prefix}_contact_truth"] = np.zeros((finger_count,), dtype=np.float32)
                targets[f"{prefix}_contact_distance"] = np.full((finger_count,), np.inf, dtype=np.float32)
                targets[f"{prefix}_contact_fingertip_names"] = np.asarray(FINGERTIP_NAMES, dtype=object)
                targets[f"{prefix}_contact_object_names_by_finger"] = tuple(() for _ in range(finger_count))
                targets[f"{prefix}_contact_object_names"] = np.asarray([], dtype=object)
                targets[f"{prefix}_contact_source"] = np.asarray("robot_surface_material_sdf_in_final", dtype=object)
        return
    min_run = contact_min_run(fps)

    tip_world = {
        side_name: np.asarray(
            [_target_fingertip_points(targets, prefix) for targets in targets_seq],
            dtype=np.float64,
        )
        for side_name, prefix in (("left", "l"), ("right", "r"))
    }
    marker_world = {
        side_name: np.asarray(
            [_target_contact_marker_points(targets, prefix) for targets in targets_seq],
            dtype=np.float64,
        )
        for side_name, prefix in (("left", "l"), ("right", "r"))
    }
    truth = {
        side: np.zeros((target_count, object_count, finger_count), dtype=np.float32)
        for side in ("left", "right")
    }
    distance = {
        side: np.full((target_count, object_count, finger_count), np.inf, dtype=np.float32)
        for side in ("left", "right")
    }
    tip_obj = {
        side: np.zeros((target_count, object_count, finger_count, 3), dtype=np.float32)
        for side in ("left", "right")
    }
    tip_material_signed_distance = {
        side: np.full((target_count, object_count, finger_count), np.inf, dtype=np.float32)
        for side in ("left", "right")
    }
    target_obj = {
        side: np.zeros((target_count, object_count, marker_count, 3), dtype=np.float32)
        for side in ("left", "right")
    }
    target_world = {
        side: np.zeros((target_count, object_count, marker_count, 3), dtype=np.float32)
        for side in ("left", "right")
    }
    target_valid = {
        side: np.zeros((target_count, object_count, marker_count), dtype=np.float32)
        for side in ("left", "right")
    }

    for object_idx, mesh_path_value in enumerate(mesh_paths.tolist()):
        mesh_path = str(mesh_path_value).strip()
        if not mesh_path:
            raise ValueError(f"missing mesh path for scene object {str(names[object_idx])!r}")
        mesh_path_abs = mesh_path if os.path.isabs(mesh_path) else os.path.join(os.getcwd(), mesh_path)
        if not os.path.isfile(mesh_path_abs):
            raise FileNotFoundError(mesh_path_abs)
        object_sdf = object_sdf_type(
            mesh_path_abs,
            auto_unit_scale=bool(object_auto_unit_scale[object_idx]),
        )
        if source_dataset == "OMOMO":
            object_sdf.prepare_omomo_signed_sdf()
        poses = object_poses[object_idx]
        rotations = poses[:, :3, :3]
        translations = poses[:, :3, 3]
        demo_scales = np.asarray(
            demo_object_scales[object_idx],
            dtype=float,
        )
        active_frames = np.asarray(object_active[object_idx], dtype=bool)
        query_demo_scales = np.where(
            active_frames,
            demo_scales,
            1.0,
        )
        for side_name in ("left", "right"):
            tips_local = np.einsum(
                "tpi,tij->tpj",
                tip_world[side_name] - translations[:, None, :],
                rotations,
            ) / query_demo_scales[:, None, None]
            markers_local = np.einsum(
                "tpi,tij->tpj",
                marker_world[side_name] - translations[:, None, :],
                rotations,
            ) / query_demo_scales[:, None, None]
            nearest_local, marker_dist, marker_finite = _surface_query_object_points(
                markers_local,
                object_sdf,
                need_nearest=True,
            )
            _, tip_dist, tip_finite = _surface_query_object_points(
                tips_local,
                object_sdf,
                need_nearest=False,
            )
            if source_dataset == "OMOMO":
                object_sdf.update_pose(np.eye(4, dtype=np.float64))
                tip_material_distance = np.asarray(
                    object_sdf.omomo_signed_distance_world(
                        tips_local.reshape(-1, 3)
                    ),
                    dtype=float,
                ).reshape(target_count, finger_count) * query_demo_scales[:, None]
                tip_material_distance[~active_frames] = np.inf
            else:
                tip_material_distance = np.full(
                    (target_count, finger_count),
                    np.inf,
                    dtype=float,
                )
            marker_dist = marker_dist * query_demo_scales[:, None]
            tip_dist = tip_dist * query_demo_scales[:, None]
            marker_finite &= active_frames[:, None]
            tip_finite &= active_frames[:, None]
            truth_raw = (tip_dist <= float(CONTACT_THRESHOLD_M)) & tip_finite
            valid_raw = (marker_dist <= float(CONTACT_THRESHOLD_M)) & marker_finite
            truth[side_name][:, object_idx] = _remove_short_runs(
                truth_raw,
                min_run=min_run,
            ).astype(np.float32)
            target_valid[side_name][:, object_idx] = _remove_short_runs(
                valid_raw,
                min_run=min_run,
            ).astype(np.float32)
            distance[side_name][:, object_idx] = tip_dist.astype(np.float32)
            tip_material_signed_distance[side_name][:, object_idx] = tip_material_distance.astype(np.float32)
            tip_obj[side_name][:, object_idx] = (
                tips_local * query_demo_scales[:, None, None]
            ).astype(np.float32)
            target_obj[side_name][:, object_idx] = (
                nearest_local * query_demo_scales[:, None, None]
            ).astype(np.float32)
            target_world[side_name][:, object_idx] = (
                np.einsum(
                    "tpi,tji->tpj",
                    nearest_local * query_demo_scales[:, None, None],
                    rotations,
                )
                + translations[:, None, :]
            ).astype(np.float32)
    object_payload.update(
        {
            "contact_representation": np.asarray(
                "demo_scaled_source_to_demo_surface",
                dtype=object,
            ),
            "contact_schedule": np.asarray("per_object_dynamic_activity", dtype=object),
            "contact_source": np.asarray(
                "solver_world_targets_to_demo_scaled_scene_meshes",
                dtype=object,
            ),
            "contact_truth_left": truth["left"],
            "contact_truth_right": truth["right"],
            "contact_distance_left": distance["left"],
            "contact_distance_right": distance["right"],
            "contact_target_pos_left_obj": target_obj["left"],
            "contact_target_pos_left_world": target_world["left"],
            "contact_target_valid_left": target_valid["left"],
            "contact_target_pos_right_obj": target_obj["right"],
            "contact_target_pos_right_world": target_world["right"],
            "contact_target_valid_right": target_valid["right"],
            "contact_target_link_names_left": np.asarray(left_target_links, dtype=str),
            "contact_target_link_names_right": np.asarray(right_target_links, dtype=str),
            "contact_target_frame": np.asarray("object_local_and_world", dtype=object),
            "contact_target_source": np.asarray(
                "matched_demo_surface_coordinate_on_physical_objects",
                dtype=object,
            ),
            "fingertip_pos_left_obj": tip_obj["left"],
            "fingertip_pos_right_obj": tip_obj["right"],
            "fingertip_pos_left_world": tip_world["left"].astype(np.float32),
            "fingertip_pos_right_world": tip_world["right"].astype(np.float32),
            "fingertip_material_signed_distance_left": tip_material_signed_distance["left"],
            "fingertip_material_signed_distance_right": tip_material_signed_distance["right"],
            "fingertip_names": np.asarray(FINGERTIP_NAMES, dtype=str),
            "fingertip_frame": np.asarray("object_local_and_world", dtype=object),
            "fingertip_source": np.asarray(
                (
                    "retimed_intermimic_distal_capsule_surface_fingertips"
                    if source_dataset == "OMOMO"
                    else "retimed_true_human_fingertips"
                ),
                dtype=object,
            ),
        }
    )
    for side_name, prefix in (("left", "l"), ("right", "r")):
        valid = target_valid[side_name] > 0.0
        contact = truth[side_name] > 0.0
        object_payload[f"contact_activity_{side_name}"] = np.any(contact, axis=2).astype(np.float32)
        object_payload[f"contact_target_mask_{side_name}"] = np.any(valid, axis=2).astype(np.float32)
        object_payload[f"contact_role_mask_{side_name}"] = np.ones((target_count, object_count), dtype=np.float32)
        object_payload[f"contact_target_local_pos_{side_name}"] = _masked_point_centroid(
            target_obj[side_name],
            valid,
        )
        object_payload[f"contact_target_pos_{side_name}"] = _masked_point_centroid(
            target_world[side_name],
            valid,
        )
        object_payload[f"contact_target_local_pos_{side_name}_tip"] = _masked_point_centroid(
            tip_obj[side_name],
            contact,
        )
        tip_world_per_object = np.repeat(tip_world[side_name][:, None], object_count, axis=1)
        object_payload[f"contact_target_pos_{side_name}_tip"] = _masked_point_centroid(
            tip_world_per_object,
            contact,
        )

        contact_dist = np.where(contact, distance[side_name], np.inf)
        has_contact = np.any(contact, axis=1)
        selected_index = np.argmin(contact_dist, axis=1).astype(np.int32)
        selected_index[~has_contact] = -1
        object_payload[f"contact_object_index_{side_name}"] = selected_index
        union_truth = has_contact.astype(np.float32)
        union_distance = np.min(distance[side_name], axis=1).astype(np.float32)
        for t, targets in enumerate(targets_seq):
            names_by_finger = tuple(
                tuple(
                    str(names[object_idx])
                    for object_idx in np.flatnonzero(contact[t, :, finger_idx])
                )
                for finger_idx in range(finger_count)
            )
            targets[f"{prefix}_contact_truth"] = union_truth[t].copy()
            targets[f"{prefix}_contact_distance"] = union_distance[t].copy()
            targets[f"{prefix}_contact_fingertip_names"] = np.asarray(FINGERTIP_NAMES, dtype=object)
            targets[f"{prefix}_contact_object_names_by_finger"] = names_by_finger
            targets[f"{prefix}_contact_object_names"] = np.asarray(
                sorted({name for finger_objects in names_by_finger for name in finger_objects}),
                dtype=object,
            )
            targets[f"{prefix}_contact_source"] = np.asarray("all_scene_objects", dtype=object)


def _attach_robot_contact_points(
    targets_seq: list[dict],
    side_solvers: dict[str, HandRetargeter],
) -> None:
    for targets in targets_seq:
        for prefix, solver in side_solvers.items():
            truth = np.asarray(
                targets.get(f"{prefix}_contact_truth", np.zeros((len(FINGERTIP_NAMES),), dtype=float)),
                dtype=bool,
            ).reshape(-1)
            finger_names = np.asarray(
                targets.get(f"{prefix}_contact_fingertip_names", FINGERTIP_NAMES),
                dtype=object,
            ).reshape(-1)
            object_names_by_finger = tuple(
                targets.get(
                    f"{prefix}_contact_object_names_by_finger",
                    tuple(() for _ in range(finger_names.size)),
                )
            )
            if truth.shape != finger_names.shape or len(object_names_by_finger) != finger_names.size:
                raise ValueError(
                    f"{prefix} contact truth/finger/object arrays must have the same shape, got "
                    f"{truth.shape}, {finger_names.shape}, ({len(object_names_by_finger)},)"
                )
            specs = []
            for active, finger_raw, object_names_raw in zip(
                truth.tolist(),
                finger_names.tolist(),
                object_names_by_finger,
            ):
                finger = str(finger_raw).strip().lower()
                object_names = tuple(
                    str(object_name).strip()
                    for object_name in tuple(object_names_raw)
                    if str(object_name).strip()
                )
                frame_id = solver.tip_ids.get(finger, None)
                if not bool(active) or not object_names or frame_id is None:
                    continue
                specs.append(
                    {
                        "side": prefix.upper(),
                        "finger": finger,
                        "frame_id": int(frame_id),
                        "frame_name": str(solver.model.frames[int(frame_id)].name),
                        "local_point": np.asarray(
                            solver.tip_local_offsets.get(finger, np.zeros(3, dtype=float)),
                            dtype=float,
                        ).reshape(3),
                        "object_names": object_names,
                        "alpha": 1.0,
                    }
                )
            targets[f"{prefix}_object_contact_points"] = tuple(specs)


def _solve_macro_only_targets(
    urdf: str,
    targets_seq: list[dict],
    *,
    dataset_label: str,
) -> tuple[BodyRetargeter, np.ndarray, np.ndarray]:
    if not targets_seq:
        raise ValueError(f"{dataset_label} macro target sequence is empty")
    macro = BodyRetargeter(
        urdf,
        use_omomo_material_sdf=(str(dataset_label).strip().upper() == "OMOMO"),
        use_body_object_surface_mesh=(str(dataset_label).strip().upper() in {"HUMOTO", "GRAB", "OMOMO"}),
        include_macro_arm_wrist_clearance=(str(dataset_label).strip().upper() == "LAFAN1"),
        include_full_ground_collision=(str(dataset_label).strip().upper() in {"HUMOTO", "LAFAN1", "OMOMO"}),
    )
    macro.reset_foot_xy_lock_state()
    has_dexterous_hands = all(bool(macro.semantics.optional_joint_group(f"{side}_fingers")) for side in ("l", "r"))
    if not has_dexterous_hands:
        raise ValueError(
            f"{dataset_label} Macro requires the paired dexterous-hand G1 model"
        )

    q_curr = pin.neutral(macro.model)
    q_curr[:3] = np.asarray(
        targets_seq[0]["pelvis_gt"][:3, 3],
        dtype=float,
    )
    q_curr[3:7] = SciRot.from_matrix(
        _project_so3(targets_seq[0]["pelvis_gt"][:3, :3])
    ).as_quat()
    q_initial_macro = macro.solve_frame(q_curr, targets_seq[0], [])
    q_initial_macro = macro.solve_frame(
        q_initial_macro,
        targets_seq[0],
        [],
        prepare_data_pose=(str(dataset_label).strip().upper() == "LAFAN1"),
    )
    q_curr = np.asarray(q_initial_macro, dtype=float).copy()
    q_hist: list[np.ndarray] = []
    trajectory: list[np.ndarray] = []
    frame_debug: list[dict] = []
    for frame_idx in tqdm(
        range(len(targets_seq)),
        ncols=100,
        desc=f"{dataset_label} Macro",
    ):
        if frame_idx == 0:
            q_macro = np.asarray(q_initial_macro, dtype=float).copy()
        else:
            q_macro = macro.solve_frame(
                q_curr,
                targets_seq[frame_idx],
                q_hist,
            )
        if not np.all(np.isfinite(q_macro)):
            raise RuntimeError(
                f"{dataset_label} Macro produced non-finite q at frame {frame_idx}"
            )
        q_hist.append(q_macro.copy())
        if len(q_hist) > 2:
            q_hist.pop(0)
        trajectory.append(q_macro)
        frame_debug.append(copy.deepcopy(getattr(macro, "last_debug", {})))
        q_curr = q_macro
    trajectory_array = np.asarray(trajectory, dtype=float)
    return (
        macro,
        trajectory_array,
        np.asarray(frame_debug, dtype=object),
    )


def _run_lafan1_stage1(
    seq: str,
    root: str,
    urdf: str,
    output_root: str = str(OUTPUT_ROOTS["lafan1"]),
    max_frames: int | None = None,
    start_frame: int = 0,
    no_save: bool = False,
):
    robot_key = detect_robot_key(urdf)
    print(f"🤖 Robot key: {robot_key}")
    raw_sequence_data = load_lafan1_sequence(root, seq)
    seq_name = str(raw_sequence_data["source_seq_name"])
    if seq_name != str(seq):
        raise ValueError(
            "Loaded LAFAN1 sequence does not match --seq: "
            f"record={seq_name!r}, requested={seq!r}"
        )
    source_path = os.path.abspath(str(raw_sequence_data["source_path"]))
    source_fps = source_fps_from_sequence(raw_sequence_data)
    source_foot_state_native_sequence = extract_source_foot_trajectory(raw_sequence_data)
    full_frame_count = int(len(raw_sequence_data["pelvis_T"]))
    if full_frame_count <= 0:
        raise ValueError("LAFAN1 sequence is empty")
    print(
        "📂 Loading LAFAN1: "
        f"seq={seq_name} subject={raw_sequence_data['source_subject']} "
        f"theme={raw_sequence_data['source_theme']} "
        f"frames={full_frame_count} source_fps={source_fps:.6f}"
    )
    print("ℹ️  LAFAN1: Macro whole-body configuration followed by shared Refine arm/wrist clearance; body stays fixed, fingers stay neutral; no object or Micro stage")

    retimed_full_sequence, retime_source_indices_full = retime_sequence_data(
        raw_sequence_data,
        target_fps=TRAINING_SAVE_FPS,
    )
    source_foot_state_full_sequence, source_foot_state_retime_indices = retime_sequence_data(
        source_foot_state_native_sequence,
        target_fps=TRAINING_SAVE_FPS,
        source_indices=retime_source_indices_full,
    )
    if not np.array_equal(source_foot_state_retime_indices, retime_source_indices_full) or len(source_foot_state_full_sequence["pelvis_T"]) != len(retimed_full_sequence["pelvis_T"]):
        raise ValueError("Source foot-state trajectory must share the exact optimization time grid")
    full_retimed_frame_count = int(
        len(retimed_full_sequence["pelvis_T"])
    )
    source_start = max(0, int(start_frame))
    source_start = min(source_start, full_frame_count - 1)
    if max_frames is None:
        source_end = full_frame_count
    else:
        source_end = min(
            full_frame_count,
            source_start + max(1, int(max_frames)),
        )
    retimed_slice_start, retimed_slice_end = retimed_window_bounds(
        retime_source_indices_full,
        source_start,
        source_end,
    )
    sequence_data = slice_sequence_data(
        retimed_full_sequence,
        retimed_slice_start,
        retimed_slice_end,
    )
    target_count = int(len(sequence_data["pelvis_T"]))
    print(
        f"🦴 LAFAN1 macro targets: raw_frames={full_frame_count} "
        f"retimed_window={target_count}/{full_retimed_frame_count} "
        f"fps={TRAINING_SAVE_FPS:.1f}"
    )

    wrist_axis_map = ReferenceTargetBuilder.dedicated_wrist_axis_map("lafan1")
    body_axis_map = ReferenceTargetBuilder.dedicated_body_axis_map("lafan1")
    wrist_map_mode = "lafan1_body_scaler_wrist_yaw_rx90_plus_urdf_fixed_hand_mount"
    body_map_mode = "lafan1_dataset_fixed"
    body_scaler = ReferenceTargetBuilder(
        urdf,
        wrist_axis_map=wrist_axis_map,
        body_axis_map=body_axis_map,
        sequence_data=retimed_full_sequence,
        reference_sequence_data=retimed_full_sequence,
        source_foot_state_sequence_data=source_foot_state_full_sequence,
    )
    frames = [
        build_lafan1_macro_frame(retimed_full_sequence, frame_idx)
        for frame_idx in range(full_retimed_frame_count)
    ]
    full_targets_seq = [
        body_scaler.generate_target_frame(frame)
        for frame in frames
    ]
    for targets in full_targets_seq:
        targets["source_dataset"] = "LAFAN1"
        for side in ("l", "r"):
            if targets.get(f"{side}_wrist_scaled_ref", None) is None:
                raise ValueError(f"LAFAN1 scale mode requires {side}_wrist_scaled_ref")
            targets[f"{side}_configuration_track_state"] = "scale"
            targets[f"{side}_configuration_track_alpha"] = 0.0
            targets[f"{side}_position_track_mode"] = "scaled"
            targets[f"{side}_position_track_alpha"] = 0.0

    initial_heading_rad = float(
        raw_sequence_data["initial_heading_rad"]
    )
    initial_pivot = np.asarray(full_targets_seq[0]["pelvis_gt"][:3, 3], dtype=float)
    world_heading_transform, world_heading_report = (
        _heading_canonical_transform(
            initial_heading_rad,
            initial_pivot,
            source="lafan1_initial_hip_lateral_axis",
        )
    )
    _apply_world_transform_to_targets(
        full_targets_seq,
        world_heading_transform,
    )
    print(
        "[WorldHeading] LAFAN1 initial hip heading canonicalized to +X: "
        f"yaw0={float(world_heading_report['yaw_deg']):.2f}deg"
    )
    annotate_targets_with_foot_states(
        full_targets_seq,
        dt=float(retimed_full_sequence["dt"]),
        stabilize_contact_targets=False,
    )
    apply_source_foot_state_semantics(full_targets_seq, body_scaler.source_foot_state_targets, np.arange(full_retimed_frame_count, dtype=int))
    stabilize_foot_contact_targets_from_states(full_targets_seq, float(retimed_full_sequence["dt"]))
    targets_seq = full_targets_seq[retimed_slice_start:retimed_slice_end]
    source_sole_stick_payload = sole_stick_schedule_payload(targets_seq)

    macro, traj, macro_frame_debug = _solve_macro_only_targets(
        urdf,
        targets_seq,
        dataset_label="LAFAN1",
    )
    for frame_idx, (targets, frame_debug_raw) in enumerate(zip(targets_seq, macro_frame_debug)):
        direct_debug = frame_debug_raw.get("data_driven_macro") if isinstance(frame_debug_raw, dict) else None
        if not isinstance(direct_debug, dict) or "active_self_collision_mode" not in direct_debug:
            raise KeyError(f"LAFAN1 Macro debug frame {frame_idx} is missing active_self_collision_mode")
        targets["self_collision_mode"] = str(direct_debug["active_self_collision_mode"])
    traj_macro_body = np.asarray(traj, dtype=float).copy()
    hand_solvers = {side: HandRetargeter(urdf, side) for side in ("L", "R")}
    traj, final_target_diagnostics = refine_upper_body_trajectory(traj=traj, targets_seq=targets_seq, macro=macro, urdf=urdf, hand_solvers=hand_solvers, object_mesh_path=None, verbose=True)
    robot_model_path = os.path.abspath(urdf)
    robot_neutral = macro._project_finger_mimics(pin.neutral(macro.model))
    finger_joint_indices: list[int] = []
    finger_joint_names: list[str] = []
    for joint_name in macro.semantics.require_joint_group("fingers"):
        joint = macro.model.joints[macro.model.getJointId(joint_name)]
        for local_idx in range(int(joint.nq)):
            q_idx = int(joint.idx_q + local_idx)
            if q_idx < 7:
                continue
            finger_joint_indices.append(q_idx - 7)
            finger_joint_names.append(
                joint_name
                if int(joint.nq) == 1
                else f"{joint_name}[{local_idx}]"
            )
    if not finger_joint_indices:
        raise ValueError(
            "LAFAN1 paired dexterous robot has no identifiable finger joints"
        )
    finger_joint_indices_array = np.asarray(
        finger_joint_indices,
        dtype=np.int64,
    )
    finger_neutral = np.asarray(
        robot_neutral[7:][finger_joint_indices_array],
        dtype=float,
    )
    finger_deviation = np.asarray(
        traj[:, 7:][:, finger_joint_indices_array]
        - finger_neutral[None, :],
        dtype=float,
    )
    finger_max_neutral_deviation = float(
        np.max(np.abs(finger_deviation))
    )
    if finger_max_neutral_deviation > 1e-12:
        raise RuntimeError(
            "LAFAN1 Macro changed finger joints despite finger_source=none: "
            f"max_deviation={finger_max_neutral_deviation:.3e}"
        )
    stage1_self_collision_modes: list[str] = []
    stage1_ground_collision_enforced: list[bool] = []
    effective_foot_targets = {
        "l": {
            "sole_pose": [],
            "heel_pos": [],
            "toe_pos": [],
            "detail_active": [],
            "detail_weight": [],
            "orientation_active": [],
            "orientation_scale": [],
        },
        "r": {
            "sole_pose": [],
            "heel_pos": [],
            "toe_pos": [],
            "detail_active": [],
            "detail_weight": [],
            "orientation_active": [],
            "orientation_scale": [],
        },
    }
    stage1_foot_lock = {side: {key: [] for key in ("requested", "active", "episode_id", "point_mode", "target_xy", "continuity_offset_xy", "target_motion_m", "target_relative_error_m")} for side in ("l", "r")}
    stage1_solver_primary_success = []
    stage1_solver_success = []
    stage1_lafan_contact_closure_xy = []
    for frame_idx, frame_debug_raw in enumerate(macro_frame_debug):
        if not isinstance(frame_debug_raw, dict):
            raise TypeError(
                f"LAFAN1 Macro debug frame {frame_idx} must be a dict"
            )
        direct_debug = frame_debug_raw.get("data_driven_macro")
        if not isinstance(direct_debug, dict):
            raise KeyError(
                f"LAFAN1 Macro debug frame {frame_idx} is missing "
                "data_driven_macro"
            )
        if (
            "active_self_collision_mode" not in direct_debug
            or "ground_collision_enforced" not in direct_debug
        ):
            raise KeyError(
                f"LAFAN1 Macro debug frame {frame_idx} is missing its "
                "collision contract"
            )
        stage1_self_collision_modes.append(
            str(direct_debug["active_self_collision_mode"])
        )
        stage1_ground_collision_enforced.append(
            bool(direct_debug["ground_collision_enforced"])
        )
        stage1_solver_primary_success.append(bool(direct_debug["solver_primary_success"]))
        stage1_solver_success.append(bool(direct_debug["solver_success"]))
        stage1_lafan_contact_closure_xy.append(np.asarray(direct_debug["lafan_contact_closure"]["root_xy_m"], dtype=float))
        foot_target_debug = direct_debug.get("foot_target")
        if not isinstance(foot_target_debug, dict):
            raise KeyError(
                f"LAFAN1 Macro debug frame {frame_idx} is missing "
                "foot_target"
            )
        for side in ("l", "r"):
            lock_debug = dict(direct_debug["foot_xy_lock"][side])
            for key in stage1_foot_lock[side]:
                stage1_foot_lock[side][key].append(copy.deepcopy(lock_debug[key]))
            side_target = foot_target_debug.get(side)
            if not isinstance(side_target, dict):
                raise KeyError(
                    f"LAFAN1 Macro debug frame {frame_idx} is missing "
                    f"the {side} effective foot target"
                )
            for key in (
                "sole_pose",
                "heel_pos",
                "toe_pos",
                "detail_active",
                "detail_weight",
                "orientation_active",
                "orientation_scale",
            ):
                if key not in side_target:
                    raise KeyError(
                        f"LAFAN1 Macro debug frame {frame_idx} "
                        f"{side} foot target is missing {key}"
                    )
                effective_foot_targets[side][key].append(
                    copy.deepcopy(side_target[key])
                )

    retarget_config_sha256 = macro_config_sha256(
        dataset="LAFAN1",
        wrist_axis_map=wrist_axis_map,
        body_axis_map=body_axis_map,
    )
    payload = {
        "schema": np.asarray("macro_trajectory_v1"),
        "artifact_kind": np.asarray("macro"),
        "motion_source": np.asarray("lafan1_bvh_macro_only"),
        "source_dataset": np.asarray("LAFAN1"),
        "source_seq_name": np.asarray(seq_name),
        "source_subject": np.asarray(
            str(raw_sequence_data["source_subject"])
        ),
        "source_theme": np.asarray(
            str(raw_sequence_data["source_theme"])
        ),
        "source_take_number": np.asarray(
            int(raw_sequence_data["source_take_number"]),
            dtype=np.int64,
        ),
        "source_path": np.asarray(source_path),
        "source_sha256": np.asarray(_sha256_file(source_path)),
        "source_license": np.asarray("CC-BY-NC-ND-4.0"),
        "source_frame_time": np.asarray(
            float(raw_sequence_data["dt"]),
            dtype=float,
        ),
        "source_fps": np.asarray(source_fps, dtype=float),
        "source_frame_count": np.asarray(
            full_frame_count,
            dtype=np.int64,
        ),
        "source_axis_rotation": np.asarray(
            raw_sequence_data["source_axis_rotation"],
            dtype=float,
        ),
        "source_unit": np.asarray(
            str(raw_sequence_data["source_unit"])
        ),
        "project_unit": np.asarray(
            str(raw_sequence_data["project_unit"])
        ),
        "source_unit_scale": np.asarray(
            float(raw_sequence_data["unit_scale"]),
            dtype=float,
        ),
        "source_floor_offset": np.asarray(
            raw_sequence_data["world_offset"],
            dtype=float,
        ),
        "source_joint_names": np.asarray(
            raw_sequence_data["source_joint_names"],
            dtype=str,
        ),
        "source_parents": np.asarray(
            raw_sequence_data["source_parents"],
            dtype=np.int64,
        ),
        "source_offsets_m": np.asarray(
            raw_sequence_data["source_offsets_m"],
            dtype=float,
        ),
        "retime_source_indices": np.asarray(
            retime_source_indices_full,
            dtype=float,
        ),
        "retimed_frame_count": np.asarray(
            full_retimed_frame_count,
            dtype=np.int64,
        ),
        "retimed_window_start": np.asarray(
            retimed_slice_start,
            dtype=np.int64,
        ),
        "retimed_window_end": np.asarray(
            retimed_slice_end,
            dtype=np.int64,
        ),
        "frame_start": np.asarray(source_start, dtype=np.int64),
        "frame_cap": np.asarray(
            -1 if max_frames is None else source_end - source_start,
            dtype=np.int64,
        ),
        "full_frame_count": np.asarray(
            full_frame_count,
            dtype=np.int64,
        ),
        "resample_ratio": np.asarray(
            float(TRAINING_SAVE_FPS / source_fps),
            dtype=float,
        ),
        "dt": np.asarray(
            1.0 / float(TRAINING_SAVE_FPS),
            dtype=float,
        ),
        "robot_model_path": np.asarray(robot_model_path),
        "robot_model_sha256": np.asarray(
            _sha256_file(robot_model_path)
        ),
        "robot_key": np.asarray(robot_key),
        "robot_nq": np.asarray(int(macro.model.nq), dtype=np.int64),
        "robot_hand_model": np.asarray("dexterous"),
        "robot_neutral_joint_pos": np.asarray(
            robot_neutral[7:],
            dtype=float,
        ),
        "retarget_config_sha256": np.asarray(
            retarget_config_sha256
        ),
        "wrist_source": np.asarray(
            "bvh_LeftHand_RightHand_rigid_pose"
        ),
        "lafan1_arm_tracking_contract": np.asarray(
            LAFAN1_ARM_TRACKING_CONTRACT
        ),
        "finger_source": np.asarray("none"),
        "macro_only": np.asarray(True),
        "lafan1_wrist_only_final_clearance": np.asarray(True),
        "lafan1_final_solver_unsuccessful_count": np.asarray(int(np.count_nonzero(~np.asarray(final_target_diagnostics["frame_solver_success"], dtype=bool))), dtype=np.int64),
        "lafan1_final_self_collision_violation_count": np.asarray(int(np.count_nonzero(np.asarray(final_target_diagnostics["frame_arm_hand_body_hard_violation"], dtype=bool))), dtype=np.int64),
        "wrist_configuration_track": np.asarray(
            "scale_constant"
        ),
        "wrist_configuration_track_state_L": np.full(
            (target_count,), "scale", dtype="<U5",
        ),
        "wrist_configuration_track_state_R": np.full(
            (target_count,), "scale", dtype="<U5",
        ),
        "wrist_configuration_track_alpha_L": np.zeros(
            (target_count,),
            dtype=float,
        ),
        "wrist_configuration_track_alpha_R": np.zeros(
            (target_count,),
            dtype=float,
        ),
        "wrist_axis_map_L": np.asarray(
            wrist_axis_map["l"],
            dtype=float,
        ),
        "wrist_axis_map_R": np.asarray(
            wrist_axis_map["r"],
            dtype=float,
        ),
        "wrist_axis_map_mode_L": np.asarray(wrist_map_mode),
        "wrist_axis_map_mode_R": np.asarray(wrist_map_mode),
        "wrist_mount_parent_frame_L": np.asarray(body_scaler.arm_scale_endpoint_frame["l"]),
        "wrist_mount_parent_frame_R": np.asarray(body_scaler.arm_scale_endpoint_frame["r"]),
        "wrist_parent_to_hand_mount_L": np.asarray(body_scaler.arm_endpoint_to_hand["l"], dtype=float),
        "wrist_parent_to_hand_mount_R": np.asarray(body_scaler.arm_endpoint_to_hand["r"], dtype=float),
        "body_axis_map": np.asarray(body_axis_map, dtype=float),
        "body_axis_map_mode": np.asarray(body_map_mode),
        "initial_heading_source": np.asarray(
            "initial_hip_lateral_axis"
        ),
        "initial_heading_forward_source": np.asarray(
            raw_sequence_data["initial_heading_forward"],
            dtype=float,
        ),
        "scene_mode": np.asarray("robot_only"),
        "world_translation_scale_contract": np.asarray(body_scaler.world_translation_scale_contract),
        "world_translation_scale": np.asarray(body_scaler.world_translation_scale, dtype=float),
        "scene_object_count": np.asarray(0, dtype=np.int64),
        "source_scene_geometry_available": np.asarray(False),
        "contact_preservation_applicability": np.asarray(
            "not_applicable"
        ),
        "finger_joint_names": np.asarray(
            finger_joint_names,
            dtype=str,
        ),
        "finger_joint_indices": finger_joint_indices_array,
        "finger_neutral_joint_pos": finger_neutral,
        "finger_max_neutral_deviation": np.asarray(
            finger_max_neutral_deviation,
            dtype=float,
        ),
        "upper_body_collision_enforced": np.asarray(True),
        "dynamics_enforced": np.asarray(False),
        "stage1_self_collision_mode": np.asarray(
            stage1_self_collision_modes,
            dtype=str,
        ),
        "stage1_ground_collision_enforced": np.asarray(
            stage1_ground_collision_enforced,
            dtype=bool,
        ),
        "lafan1_hard_contact_point_contract": np.asarray(LAFAN1_HARD_CONTACT_POINT_CONTRACT),
        "g1_official_toe_point_local_m": np.asarray(G1_OFFICIAL_TOE_POINT_LOCAL_M, dtype=float),
        "target_l_foot_hard_contact_point": np.asarray([target["l_foot_hard_contact_point"] for target in targets_seq], dtype=float),
        "target_r_foot_hard_contact_point": np.asarray([target["r_foot_hard_contact_point"] for target in targets_seq], dtype=float),
        "stage1_solver_primary_success": np.asarray(stage1_solver_primary_success, dtype=bool),
        "stage1_solver_success": np.asarray(stage1_solver_success, dtype=bool),
        "stage1_lafan_contact_closure_xy": np.asarray(stage1_lafan_contact_closure_xy, dtype=float),
        "target_pelvis_T": np.asarray(
            [target["pelvis_gt"] for target in targets_seq],
            dtype=float,
        ),
        "target_torso_T": np.asarray(
            [target["torso_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_l_foot_sole_T": np.asarray(
            effective_foot_targets["l"]["sole_pose"],
            dtype=float,
        ),
        "target_r_foot_sole_T": np.asarray(
            effective_foot_targets["r"]["sole_pose"],
            dtype=float,
        ),
        "target_l_foot_heel_pos": np.asarray(
            effective_foot_targets["l"]["heel_pos"],
            dtype=float,
        ),
        "target_r_foot_heel_pos": np.asarray(
            effective_foot_targets["r"]["heel_pos"],
            dtype=float,
        ),
        "target_l_foot_toe_pos": np.asarray(
            effective_foot_targets["l"]["toe_pos"],
            dtype=float,
        ),
        "target_r_foot_toe_pos": np.asarray(
            effective_foot_targets["r"]["toe_pos"],
            dtype=float,
        ),
        "target_l_foot_detail_active": np.asarray(
            effective_foot_targets["l"]["detail_active"],
            dtype=bool,
        ),
        "target_r_foot_detail_active": np.asarray(
            effective_foot_targets["r"]["detail_active"],
            dtype=bool,
        ),
        "target_l_foot_detail_weight": np.asarray(
            effective_foot_targets["l"]["detail_weight"],
            dtype=float,
        ),
        "target_r_foot_detail_weight": np.asarray(
            effective_foot_targets["r"]["detail_weight"],
            dtype=float,
        ),
        "target_l_foot_orientation_active": np.asarray(
            effective_foot_targets["l"]["orientation_active"],
            dtype=bool,
        ),
        "target_r_foot_orientation_active": np.asarray(
            effective_foot_targets["r"]["orientation_active"],
            dtype=bool,
        ),
        "target_l_foot_orientation_scale": np.asarray(
            effective_foot_targets["l"]["orientation_scale"],
            dtype=float,
        ),
        "target_r_foot_orientation_scale": np.asarray(
            effective_foot_targets["r"]["orientation_scale"],
            dtype=float,
        ),
        "target_l_wrist_T": np.asarray(
            [target["l_wrist_scaled_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_r_wrist_T": np.asarray(
            [target["r_wrist_scaled_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_l_arm_shoulder_torso_pos": np.asarray(
            [target["l_shoulder_rel_pos_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_r_arm_shoulder_torso_pos": np.asarray(
            [target["r_shoulder_rel_pos_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_l_arm_elbow_torso_pos": np.asarray(
            [target["l_elbow_rel_pos_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_r_arm_elbow_torso_pos": np.asarray(
            [target["r_elbow_rel_pos_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_l_arm_endpoint_torso_pos": np.asarray(
            [target["l_arm_endpoint_rel_pos_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_r_arm_endpoint_torso_pos": np.asarray(
            [target["r_arm_endpoint_rel_pos_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_l_wrist_torso_T": np.asarray(
            [target["l_wrist_torso_ref"] for target in targets_seq],
            dtype=float,
        ),
        "target_r_wrist_torso_T": np.asarray(
            [target["r_wrist_torso_ref"] for target in targets_seq],
            dtype=float,
        ),
    }
    for side in ("l", "r"):
        for key, dtype in (("requested", bool), ("active", bool), ("episode_id", np.int64), ("point_mode", str), ("target_xy", float), ("continuity_offset_xy", float), ("target_motion_m", float), ("target_relative_error_m", float)):
            values = ["none" if value is None else value for value in stage1_foot_lock[side][key]] if key == "point_mode" else stage1_foot_lock[side][key]
            payload[f"stage1_{side}_foot_xy_lock_{key}"] = np.asarray(values, dtype=dtype)
    payload.update(source_sole_stick_payload)
    _apply_world_transform_to_object_payload(
        payload,
        world_heading_transform,
        world_heading_report,
    )

    save_floor_z = _sequence_foot_floor_z(targets_seq)
    saved_payload = _copy_payload_for_ground_zero(
        payload,
        save_floor_z,
    )
    traj_save = _trajectory_for_ground_zero(traj, save_floor_z)
    out_npz = Path(trajectory_npz_path(output_root, seq_name, robot_key))
    decouple_npz = decouple_trajectory_npz_path(output_root, seq_name, robot_key)

    def _ground_zero_points(points: np.ndarray) -> np.ndarray:
        out = np.asarray(points, dtype=float).copy()
        out[:, 2] -= float(save_floor_z)
        return out

    def _ground_zero_poses(poses: np.ndarray) -> np.ndarray:
        out = np.asarray(poses, dtype=float).copy()
        out[:, 2, 3] -= float(save_floor_z)
        return out

    debug = {
        **saved_payload,
        "quaternion_order": np.asarray("wxyz"),
        "pelvis_tgt": _ground_zero_points(
            np.asarray(
                [target["pelvis_gt"][:3, 3] for target in targets_seq],
                dtype=float,
            )
        ),
        "l_foot_tgt": np.asarray(
            saved_payload["target_l_foot_sole_T"],
            dtype=float,
        )[:, :3, 3],
        "r_foot_tgt": np.asarray(
            saved_payload["target_r_foot_sole_T"],
            dtype=float,
        )[:, :3, 3],
        "l_wrist_tgt": _ground_zero_points(
            np.asarray(
                [
                    target["l_wrist_scaled_ref"][:3, 3]
                    for target in targets_seq
                ],
                dtype=float,
            )
        ),
        "r_wrist_tgt": _ground_zero_points(
            np.asarray(
                [
                    target["r_wrist_scaled_ref"][:3, 3]
                    for target in targets_seq
                ],
                dtype=float,
            )
        ),
        "l_wrist_tgt_T": _ground_zero_poses(
            np.asarray(
                [
                    target["l_wrist_scaled_ref"]
                    for target in targets_seq
                ],
                dtype=float,
            )
        ),
        "r_wrist_tgt_T": _ground_zero_poses(
            np.asarray(
                [
                    target["r_wrist_scaled_ref"]
                    for target in targets_seq
                ],
                dtype=float,
            )
        ),
        "macro_frame_debug": macro_frame_debug,
    }

    if no_save:
        print("ℹ️  Skipped saving diagnostic outputs (no_save=True)")
    else:
        decouple_payload = {key: value for key, value in saved_payload.items() if not key.startswith("lafan1_final_") and key != "lafan1_wrist_only_final_clearance"}
        decouple_debug = {key: value for key, value in debug.items() if not key.startswith("lafan1_final_") and key != "lafan1_wrist_only_final_clearance"}
        save_trajectory_npz(decouple_npz, _trajectory_for_ground_zero(traj_macro_body, save_floor_z), macro.model, float(TRAINING_SAVE_FPS), extras=decouple_payload | {"artifact_stage": np.asarray("decouple")}, debug=decouple_debug)
        save_trajectory_npz(str(out_npz), traj_save, macro.model, float(TRAINING_SAVE_FPS), extras=saved_payload | {"artifact_stage": np.asarray("refine")}, debug=debug)
        print(f"✅ Saved LAFAN1 decouple traj: {decouple_npz}")
        print(f"✅ Saved LAFAN1 refine traj: {out_npz}")

    return {
        "traj": traj,
        "traj_macro": traj_macro_body,
        "debug": debug,
        "final_target_diagnostics": final_target_diagnostics,
        "dataset": "lafan1",
        "robot_key": robot_key,
        "targets_seq": targets_seq,
        "out_npz": str(out_npz),
        "decouple_npz": str(decouple_npz),
    }


def _scene_scaling_requested(dataset: str, scene_scaled: bool | None) -> bool:
    dataset_key = str(dataset).strip().lower()
    return dataset_key in {"humoto", "omomo", "grab"} if scene_scaled is None else bool(scene_scaled)


def _scene_scaling_effective(dataset: str, scene_scaled: bool | None) -> bool:
    return bool(_scene_scaling_requested(dataset, scene_scaled) and str(dataset).strip().lower() in {"humoto", "omomo", "grab"})


def _position_track_contract(configuration_mode: str, configuration_alpha: float) -> tuple[str, float]:
    mode = str(configuration_mode).strip().lower()
    return ("true" if mode == "world_contact" else "scaled"), float(np.clip(configuration_alpha, 0.0, 1.0))


def _preflight_scene_scaling(sequence_data, source_foot_sequence, *, urdf, root, seq):
    """Use original source contact truth before scaling, slicing, or optimization mode selection."""
    full, indices = retime_sequence_data(sequence_data, target_fps=TRAINING_SAVE_FPS)
    source_feet, _ = retime_sequence_data(source_foot_sequence, target_fps=TRAINING_SAVE_FPS, source_indices=indices)
    dataset = str(full["source_dataset"]).lower()
    if dataset == "humoto":
        full["scene_object_mesh_paths"] = _resolve_scene_object_mesh_paths(root, seq, full["scene_object_names"])
    scaler = ReferenceTargetBuilder(urdf, wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map(dataset), sequence_data=full, reference_sequence_data=full, source_foot_state_sequence_data=source_feet)
    targets = [scaler.generate_target_frame(build_omomo_pipeline_frame(full, t) if dataset == "omomo" else build_environment_pipeline_frame(full, t, frame_index=int(round(float(indices[t]))), retimed_frame_index=t)) for t in range(len(indices))]
    if dataset == "omomo":
        labels = np.asarray(full["intermimic_contact_labels_52"])
        if labels.dtype.kind != "b" or labels.shape != (len(targets), 52): raise ValueError("OMOMO source contact requires retimed positive InterMimic joint labels")
        contacts = {side.upper(): np.any(labels[:, [INTERMIMIC_WRIST_JOINTS[side], *(index for finger in INTERMIMIC_FINGER_JOINTS[side].values() for index in finger)]], axis=1) for side in ("l", "r")}
        contact_contract = SOURCE_INTERMIMIC_CONTACT_CONTRACT
    else:
        for target in targets: target["source_dataset"] = dataset.upper()
        _attach_multi_object_contact_payload(_build_object_metadata(root, seq, full, len(targets)), targets, urdf=urdf)
        contacts = {side.upper(): np.asarray([np.any(target[f"{side}_contact_truth"] > 0.0) for target in targets], dtype=bool) for side in ("l", "r")}
        contact_contract = SOURCE_FINGERTIP_CONTACT_CONTRACT
    report = scene_reachability_report(targets, scaler.model, scaler.semantics, contacts, source_contact_contract=contact_contract, dt=1.0 / TRAINING_SAVE_FPS, min_duration_s=CONTACT_MODE_WINDOW_SEC)
    print("[SceneReachability] " + json.dumps(report, sort_keys=True), flush=True)
    return report


def run(
    seq: str,
    root: str,
    urdf: str,
    max_frames: int | None = None,
    start_frame: int = 0,
    refine_only: bool = False,
    decouple_in: str | None = None,
    decouple_only: bool = False,
    no_save: bool = False,
    dataset: str = "humoto",
    omomo_split: str = "train",
    omomo_record_npz: str | None = None,
    omomo_intermimic_root: str = str(DEFAULT_INTERMIMIC_ROOT),
    grab_model_path: str | None = None,
    scene_scaled: bool | None = None,
    output_root: str | None = None,
):
    dataset = str(dataset).strip().lower()
    if dataset not in ("humoto", "omomo", "grab", "lafan1"):
        raise ValueError(
            f"Unsupported dataset={dataset!r}; "
            "expected humoto, omomo, grab, or lafan1"
        )
    artifact_root = os.path.abspath(OUTPUT_ROOTS[dataset] if output_root is None else output_root)
    if dataset == "lafan1":
        if refine_only or decouple_only or decouple_in is not None:
            raise ValueError(
                "LAFAN1 runs body retargeting and arm refinement together; "
                "--decouple_only, --refine_only, and --decouple_in are invalid"
            )
        return _run_lafan1_stage1(
            seq,
            root,
            urdf,
            output_root=artifact_root,
            max_frames=max_frames,
            start_frame=start_frame,
            no_save=no_save,
        )
    if refine_only and decouple_only:
        raise ValueError("--refine_only and --decouple_only are mutually exclusive")
    if decouple_in is not None and not refine_only:
        raise ValueError("--decouple_in requires --refine_only")

    dataset_label = dataset.upper()
    scene_scaled_requested = _scene_scaling_requested(dataset, scene_scaled)
    scene_scaled_effective = _scene_scaling_effective(dataset, scene_scaled_requested)
    scene_reachability = None
    robot_key = detect_robot_key(urdf)
    print(f"🤖 Robot key: {robot_key}")
    macro = BodyRetargeter(urdf, use_omomo_material_sdf=(dataset == "omomo"), use_body_object_surface_mesh=True, include_full_ground_collision=(dataset in {"humoto", "omomo"}))
    if dataset == "omomo":
        if omomo_record_npz is None:
            record_idx, raw_sequence_data = load_omomo_sequence(
                root,
                omomo_split,
                seq,
                intermimic_root=omomo_intermimic_root,
                source_fps=30.0,
            )
        else:
            record_idx, raw_sequence_data = load_omomo_sequence_npz(
                omomo_record_npz,
                data_root=root,
                intermimic_root=omomo_intermimic_root,
                source_fps=30.0,
            )
        loaded_seq = str(raw_sequence_data["source_seq_name"])
        if loaded_seq != str(seq):
            raise ValueError(
                "Loaded OMOMO record does not match --seq: "
                f"record={loaded_seq!r}, requested={seq!r}"
            )
        source_foot_state_native_sequence = extract_source_foot_trajectory(raw_sequence_data)
        if scene_scaled_requested:
            scene_reachability = _preflight_scene_scaling(raw_sequence_data, source_foot_state_native_sequence, urdf=urdf, root=root, seq=seq)
            scene_scaled_effective = bool(scene_reachability["resize_required"])
        if scene_scaled_effective:
            raw_sequence_data = reconstruct_omomo_scene_for_robot(raw_sequence_data, target_robot_height_m=OMOMO_G1_TARGET_HEIGHT_M)
        source_motion_path = os.path.abspath(
            str(raw_sequence_data["source_path"])
        )
        print(
            f"📂 Loading OMOMO: split={omomo_split} "
            f"index={record_idx} seq={loaded_seq}"
        )
        print(
            "🖐️ InterMimic SMPL-H: 52 joints; "
            "Macro wrist tracking → neutral-hand Final; Micro skipped"
        )
        if scene_scaled_effective:
            print(
                "📐 OMOMO scene reconstruction: "
                f"subject={raw_sequence_data['omomo_source_subject']} "
                f"scale={float(raw_sequence_data['scene_scale']):.6f}; "
                "shared ground-anchor similarity; demo geometry scaled with scene"
            )
        else:
            print("📐 OMOMO original scene retained by the sequence-level scaling decision")
    elif dataset == "grab":
        source_seq_name, raw_sequence_data = load_grab_sequence(
            root,
            seq,
            model_path=grab_model_path,
        )
        seq = source_seq_name
        source_foot_state_native_sequence = extract_source_foot_trajectory(raw_sequence_data)
        if scene_scaled_requested:
            scene_reachability = _preflight_scene_scaling(raw_sequence_data, source_foot_state_native_sequence, urdf=urdf, root=root, seq=seq)
            scene_scaled_effective = bool(scene_reachability["resize_required"])
        if scene_scaled_effective:
            raw_sequence_data = reconstruct_grab_scene_for_robot(raw_sequence_data, target_robot_height_m=GRAB_G1_TARGET_HEIGHT_M)
        source_motion_path = os.path.abspath(str(raw_sequence_data["source_path"]))
        print(
            f"📂 Loading GRAB: {raw_sequence_data['source_path']}  "
            f"native_frames={len(raw_sequence_data['pelvis_T'])}  "
            f"source_fps={raw_sequence_data['source_fps']:.3f}"
        )
        if scene_scaled_effective:
            print(
                "📐 GRAB shared-anchor scene reconstruction: "
                f"subject={raw_sequence_data['grab_source_subject']} "
                f"scale={float(raw_sequence_data['scene_scale']):.6f}; "
                f"objects={len(raw_sequence_data['scene_object_names'])}; "
                f"demo geometry scaled with scene; original mesh scale preserved in metadata; hand position policy=contact_aware"
            )
        else:
            print(f"📐 GRAB scene reconstruction disabled; physical object size unchanged; hand position policy=contact_aware")
    else:
        loader = HumotoDataLoader(root)
        raw_sequence_data = loader.load_sequence(seq)
        source_foot_state_native_sequence = extract_source_foot_trajectory(raw_sequence_data)
        if scene_scaled_requested:
            scene_reachability = _preflight_scene_scaling(raw_sequence_data, source_foot_state_native_sequence, urdf=urdf, root=root, seq=seq)
            scene_scaled_effective = bool(scene_reachability["resize_required"])
        if scene_scaled_effective:
            source_height_m = measure_humoto_subject_height(str(raw_sequence_data["source_path"]), float(raw_sequence_data["unit_scale"]))
            raw_sequence_data = reconstruct_humoto_scene_for_robot(raw_sequence_data, source_height_m=source_height_m, target_robot_height_m=HUMOTO_G1_TARGET_HEIGHT_M)
        source_motion_path = os.path.abspath(raw_sequence_data["source_path"])
        if scene_scaled_effective:
            print("📐 HUMOTO shared-anchor scene reconstruction: " f"scale={float(raw_sequence_data['scene_scale']):.6f}; " f"objects={len(raw_sequence_data['scene_object_names'])}; demo geometry scaled with scene; " f"hand position policy=contact_aware")
        else:
            print(f"📐 HUMOTO scene reconstruction disabled; physical object size unchanged; hand position policy=contact_aware")
    if not os.path.isfile(source_motion_path):
        raise FileNotFoundError(f"Source motion file does not exist: {source_motion_path}")
    robot_model_path = os.path.abspath(urdf)
    if not os.path.isfile(robot_model_path):
        raise FileNotFoundError(f"Robot model file does not exist: {robot_model_path}")
    needs_artifact_contract = bool(refine_only or not no_save)
    source_motion_sha256 = _sha256_file(source_motion_path) if needs_artifact_contract else None
    robot_model_sha256 = _sha256_file(robot_model_path) if needs_artifact_contract else None
    source_asset_contract = (
        _grab_decoder_asset_contract(raw_sequence_data)
        if dataset == "grab" and needs_artifact_contract
        else None
    )
    wrist_axis_map = ReferenceTargetBuilder.dedicated_wrist_axis_map(dataset)
    wrist_map_mode = f"{dataset}_dedicated"
    source_fps = source_fps_from_sequence(raw_sequence_data)
    start_frame = max(0, int(start_frame))
    applied_frame_cap = None
    full_frame_count = int(len(raw_sequence_data['pelvis_T']))
    if full_frame_count <= 0:
        raise ValueError("Sequence is empty")
    retimed_full_sequence, retime_source_indices_full = retime_sequence_data(
        raw_sequence_data,
        target_fps=TRAINING_SAVE_FPS,
    )
    source_foot_state_full_sequence, source_foot_state_retime_indices = retime_sequence_data(source_foot_state_native_sequence, target_fps=TRAINING_SAVE_FPS, source_indices=retime_source_indices_full)
    if not np.array_equal(source_foot_state_retime_indices, retime_source_indices_full) or len(source_foot_state_full_sequence["pelvis_T"]) != len(retimed_full_sequence["pelvis_T"]):
        raise ValueError("Source foot-state trajectory must share the exact optimization time grid")
    if dataset == "humoto":
        scene_names = [
            str(name).strip()
            for name in retimed_full_sequence.get(
                "scene_object_names",
                (),
            )
        ]
        retimed_full_sequence["scene_object_mesh_paths"] = (
            _resolve_scene_object_mesh_paths(
                root,
                seq,
                scene_names,
            )
        )
    body_scaler_reference_sequence = copy.deepcopy(retimed_full_sequence)
    full_retimed_frame_count = int(len(retimed_full_sequence['pelvis_T']))
    start_frame = min(start_frame, full_frame_count - 1)
    if max_frames is None:
        end_frame = full_frame_count
    else:
        max_frames = max(1, int(max_frames))
        end_frame = min(full_frame_count, start_frame + max_frames)
    retimed_slice_start, retimed_slice_end = retimed_window_bounds(
        retime_source_indices_full,
        start_frame,
        end_frame,
    )
    window_is_full_retime = bool(
        retimed_slice_start == 0 and retimed_slice_end == full_retimed_frame_count
    )
    if not no_save and not window_is_full_retime:
        raise ValueError(
            "Canonical decouple/refine artifacts must cover the full retimed sequence. "
            "Internal partial-window diagnostics require no_save=True."
        )

    decouple_path = None
    decouple_contract = None
    if refine_only:
        decouple_path = resolve_decouple_trajectory_path(
            artifact_root,
            seq,
            override=decouple_in,
            robot_key=robot_key,
        )
        print(f"📥 Loading saved decouple contract: {decouple_path}")
        decouple_contract = _load_decouple_world_contract(
            decouple_path,
            source_seq_name=seq,
            source_motion_sha256=str(source_motion_sha256),
            robot_key=robot_key,
            robot_model_sha256=str(robot_model_sha256),
            source_fps=source_fps,
            full_retimed_frame_count=full_retimed_frame_count,
            retime_source_indices_full=retime_source_indices_full,
            source_dataset=dataset_label,
            scene_scaled_effective=scene_scaled_effective,
            scene_scaled_requested=scene_scaled_requested,
            scene_reconstruction=(
                raw_sequence_data
                if scene_scaled_effective
                else None
            ),
            omomo_split=(
                omomo_split
                if dataset == "omomo"
                else None
            ),
            source_asset_contract=source_asset_contract,
        )

    d = slice_sequence_data(retimed_full_sequence, retimed_slice_start, retimed_slice_end)
    retime_source_indices = np.asarray(d.get("retime_source_indices", np.zeros((len(d['pelvis_T']),), dtype=float)), dtype=float)
    applied_frame_cap = None if max_frames is None else int(end_frame - start_frame)
    T = len(d['pelvis_T'])
    object_payload = _build_object_metadata(root, seq, d, T)
    object_payload["frame_start"] = np.array(int(start_frame), dtype=int)
    object_payload["frame_cap"] = np.array(-1 if applied_frame_cap is None else applied_frame_cap, dtype=int)
    object_payload["full_frame_count"] = np.array(full_frame_count, dtype=int)
    object_payload["source_fps"] = np.array(float(source_fps), dtype=float)
    object_payload["resample_ratio"] = np.array(float(TRAINING_SAVE_FPS / source_fps), dtype=float)
    object_payload["dt"] = np.array(1.0 / float(TRAINING_SAVE_FPS), dtype=float)
    object_payload["source_frame_count"] = np.array(full_frame_count, dtype=int)
    object_payload["retimed_frame_count"] = np.array(full_retimed_frame_count, dtype=int)
    object_payload["retimed_window_start"] = np.array(int(retimed_slice_start), dtype=int)
    object_payload["retimed_window_end"] = np.array(int(retimed_slice_end), dtype=int)
    object_payload["retime_source_indices"] = np.asarray(retime_source_indices, dtype=float)
    object_payload["source_dataset"] = np.asarray(dataset_label)
    object_payload["scene_scaled_requested"] = np.asarray(scene_scaled_requested)
    object_payload["scene_scaled_effective"] = np.asarray(scene_scaled_effective)
    if dataset in {"humoto", "grab", "omomo"}:
        object_payload["scene_scaling_policy"] = np.asarray(SCENE_SCALING_POLICY if scene_scaled_requested else "disabled")
        if scene_reachability is not None:
            object_payload["scene_reachability_report"] = np.asarray(json.dumps(scene_reachability, sort_keys=True))
    object_payload["hand_position_track_policy"] = np.asarray("contact_aware")
    object_payload["body_scaler_applied"] = np.asarray(True)
    object_payload["foot_optimization_contract"] = np.asarray("support_aware")
    object_payload["foot_lock_point_mode"] = np.asarray("official_toe" if dataset in {"humoto", "grab", "lafan1", "omomo"} else "sole")
    if source_asset_contract is not None:
        object_payload.update(
            {key: np.asarray(value).copy() for key, value in source_asset_contract.items()}
        )
    if dataset == "omomo" and refine_only:
        foot_lock_payload = dict(decouple_contract["stage12_foot_lock_payload"])
        for key, value in foot_lock_payload.items():
            object_payload[key] = np.asarray(value)[retimed_slice_start:retimed_slice_end].copy()
    object_payload["hand_source"] = np.asarray(
        str(raw_sequence_data.get("hand_source", "dataset_hand_targets"))
    )
    if scene_scaled_effective:
        for key in SCENE_RECONSTRUCTION_METADATA_KEYS:
            object_payload[key] = np.asarray(raw_sequence_data[key])
    if dataset == "omomo":
        object_payload["omomo_split"] = np.asarray(
            str(omomo_split)
        )
        object_payload["omomo_micro_applied"] = np.asarray(False)
        object_payload["omomo_prefinal_hand_pose"] = np.asarray("neutral")
        object_payload["omomo_macro_body_object_collision_mode"] = np.asarray(
            OMOMO_MACRO_OBJECT_COLLISION_MODE
        )
        object_payload["intermimic_body_contact_source"] = np.asarray(
            str(raw_sequence_data["intermimic_body_contact_source"])
        )
        object_payload["omomo_object_sdf_source"] = np.asarray(
            OMOMO_MATERIAL_SDF_CONTRACT
        )
        object_payload["omomo_solver_object_geometry_scale"] = np.asarray(
            "demo_scale"
        )
        object_payload["omomo_final_arm_wrist_object_soft_clearance_m"] = np.asarray(
            FINAL_ARM_WRIST_OBJECT_MARGIN,
            dtype=float,
        )
        object_payload["omomo_final_arm_wrist_object_hard_boundary_enabled"] = np.asarray(False, dtype=bool)
        object_payload["omomo_final_object_collision_mode"] = np.asarray(
            OMOMO_FINAL_OBJECT_COLLISION_MODE
        )
        object_payload["omomo_final_hand_collision_geometry"] = np.asarray(
            "urdf_surface"
        )
        object_payload[
            "omomo_final_wrist_arm_collision_geometry"
        ] = np.asarray("urdf_material_sdf_surface")
        if scene_scaled_effective:
            for key in ("omomo_source_subject", "omomo_source_height_m", "omomo_target_robot_height_m", "omomo_scene_scale_source", "omomo_scene_scale_anchor"):
                object_payload[key] = np.asarray(raw_sequence_data[key])
    if dataset == "grab" and scene_scaled_effective:
        for key in ("grab_source_subject", "grab_source_height_m", "grab_target_robot_height_m", "grab_scene_scale_source", "grab_scene_scale_anchor"):
            object_payload[key] = np.asarray(raw_sequence_data[key])
    if dataset == "humoto" and scene_scaled_effective:
        for key in ("humoto_source_height_m", "humoto_target_robot_height_m", "humoto_scene_scale_source", "humoto_scene_scale_anchor"):
            object_payload[key] = np.asarray(raw_sequence_data[key])
    if dataset == "omomo":
        object_payload["intermimic_joint_names"] = np.asarray(
            raw_sequence_data["intermimic_joint_names"],
            dtype=str,
        )
        object_payload["intermimic_alignment_transform"] = np.asarray(
            raw_sequence_data["intermimic_alignment_transform"],
            dtype=float,
        )
        for key in (
            "intermimic_alignment_max_rotation_error_deg",
            "intermimic_alignment_max_object_error_m",
            "intermimic_alignment_max_body_error_m",
            "intermimic_alignment_mean_body_error_m",
        ):
            object_payload[key] = np.asarray(
                float(raw_sequence_data[key]),
                dtype=float,
            )
        for key in (
            "intermimic_hand_shape_contract",
            "intermimic_fingertip_contract",
            "intermimic_palm_frame_source",
            "intermimic_palm_frame_axes",
        ):
            object_payload[key] = np.asarray(str(raw_sequence_data[key]))
        for side in ("l", "r"):
            for metric_name in (
                "min_forward_span_m",
                "min_lateral_span_m",
                "max_step_deg",
            ):
                key = f"intermimic_{side}_palm_{metric_name}"
                object_payload[key] = np.asarray(
                    float(raw_sequence_data[key]),
                    dtype=float,
                )
    if source_motion_sha256 is not None and robot_model_sha256 is not None:
        object_payload["source_seq_name"] = np.array(str(seq))
        object_payload["source_motion_sha256"] = np.array(str(source_motion_sha256))
        object_payload["robot_key"] = np.array(str(robot_key))
        object_payload["robot_model_sha256"] = np.array(str(robot_model_sha256))
        object_payload["robot_model_path"] = np.array(robot_model_path)
    if applied_frame_cap is None and start_frame == 0:
        print(
            f"🦶 Raw locomotion targets: frames={full_frame_count}  "
            f"retimed={full_retimed_frame_count}  fps={TRAINING_SAVE_FPS:.1f} "
            f"source_fps={source_fps:.3f}"
        )
    else:
        slice_desc = f"(start={start_frame}"
        if applied_frame_cap is not None:
            slice_desc += f", capped to {applied_frame_cap}"
        slice_desc += ")"
        print(
            f"🦶 Raw locomotion targets: frames={full_frame_count}  {slice_desc}  "
            f"retimed_window={T}/{full_retimed_frame_count}  fps={TRAINING_SAVE_FPS:.1f} "
            f"source_fps={source_fps:.3f}"
        )

    target_generation_sequence = retimed_full_sequence if refine_only else d
    scene_support_mesh_paths = np.asarray(
        object_payload.get("scene_object_mesh_paths", []),
        dtype=object,
    ).reshape(-1)
    target_generation_sequence["scene_object_mesh_paths"] = (
        scene_support_mesh_paths.copy()
    )
    body_scaler_reference_sequence["scene_object_mesh_paths"] = (
        scene_support_mesh_paths.copy()
    )

    macro.reset_foot_xy_lock_state()
    body_scaler = ReferenceTargetBuilder(
        urdf,
        wrist_axis_map=wrist_axis_map,
        sequence_data=target_generation_sequence,
        reference_sequence_data=body_scaler_reference_sequence,
        source_foot_state_sequence_data=source_foot_state_full_sequence,
        robot_body_contact_geometry=(
            _body_contact_geometry(macro)
        ),
    )
    if dataset in {"humoto", "grab"}:
        wrist_axis_map = {side: np.asarray(body_scaler.wrist_axis_map[side], dtype=float).copy() for side in ('l', 'r')}
        wrist_map_mode = f"{dataset}_articulated_palm_semantics_to_robot_hand"
    print(f"🧭 {dataset.upper()} wrist axis maps:")
    for side in ['l', 'r']:
        print(f"  {side.upper()}: chosen={wrist_map_mode}")
        print(np.array2string(wrist_axis_map[side], precision=3, suppress_small=True))

    micro_L = HandRetargeter(urdf, 'L', ik_backend=macro.stage12_ik)
    micro_R = HandRetargeter(urdf, 'R', ik_backend=macro.stage12_ik)
    traj_decouple_full = None
    if refine_only:
        if decouple_path is None or decouple_contract is None:
            raise RuntimeError("refine_only decouple contract was not initialized")
        traj_decouple_full = _ensure_trajectory_matches_model(
            load_trajectory_for_model(decouple_path, macro.model),
            macro.model,
        )
        if traj_decouple_full.shape[0] != full_retimed_frame_count:
            raise ValueError(
                "Saved decouple trajectory length does not match its canonical full-sequence contract: "
                f"got {traj_decouple_full.shape[0]}, expected {full_retimed_frame_count}."
            )
        saved_z_shift = float(decouple_contract["world_z_shift_applied"])
        traj_decouple_full = np.asarray(traj_decouple_full, dtype=float).copy()
        traj_decouple_full[:, 2] -= saved_z_shift
        if abs(saved_z_shift) > 1e-12:
            print(f"↕️  Restored decouple to solver world by {-saved_z_shift:.6f} m in z")
    object_name_target = None
    object_name_raw = object_payload.get("reference_object_name", None)
    if object_name_raw is not None:
        object_name_arr = np.asarray(object_name_raw, dtype=object).reshape(-1)
        if object_name_arr.size > 0 and object_name_arr[0] is not None:
            object_name_target = str(object_name_arr[0]).strip() or None
    object_size_target = np.asarray(
        object_payload.get("reference_object_size", np.asarray([0.1, 0.1, 0.1], dtype=float)),
        dtype=float,
    ).reshape(-1).copy()
    if object_size_target.size < 3:
        object_size_target = np.asarray([0.1, 0.1, 0.1], dtype=float)
    object_obb_size_target = np.asarray(
        object_payload.get("reference_object_obb_size", object_size_target),
        dtype=float,
    ).reshape(-1).copy()
    if object_obb_size_target.size < 3:
        object_obb_size_target = np.asarray(object_size_target[:3], dtype=float)
    def _payload_text(key: str) -> str | None:
        value = object_payload.get(key, None)
        if isinstance(value, np.ndarray):
            value = value.reshape(-1)[0] if value.size > 0 else None
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    object_mesh_path_target = _payload_text("reference_object_mesh_path")
    scene_object_names_target = np.asarray(object_payload.get("scene_object_names", []), dtype=object).reshape(-1)
    scene_object_mesh_paths_target = np.asarray(object_payload.get("scene_object_mesh_paths", []), dtype=object).reshape(-1)

    def _scene_object_frame_poses(seq_data, t: int):
        scene_T = seq_data.get("scene_object_T", None)
        if scene_T is None:
            return None
        try:
            scene_arr = np.asarray(scene_T, dtype=float)
        except Exception:
            return None
        if scene_arr.ndim != 4 or scene_arr.shape[-2:] != (4, 4):
            return None
        count = int(scene_object_names_target.shape[0])
        if count > 0 and scene_arr.shape[0] == count and 0 <= int(t) < scene_arr.shape[1]:
            return np.asarray(scene_arr[:, int(t)], dtype=float).copy()
        if count > 0 and scene_arr.shape[1] == count and 0 <= int(t) < scene_arr.shape[0]:
            return np.asarray(scene_arr[int(t)], dtype=float).copy()
        return None

    def make_frame(seq_data, t, frame_index=None, retimed_frame_index=None):
        if dataset == "omomo":
            frame = build_omomo_pipeline_frame(seq_data, t)
            frame["frame_index"] = (
                t if frame_index is None else int(frame_index)
            )
            frame["retimed_frame_index"] = (
                t
                if retimed_frame_index is None
                else int(retimed_frame_index)
            )
            frame["object_name"] = object_name_target
            frame["object_size"] = np.asarray(
                object_size_target,
                dtype=float,
            ).copy()
            frame["object_obb_size"] = np.asarray(
                object_obb_size_target,
                dtype=float,
            ).copy()
            frame["object_mesh_path"] = object_mesh_path_target
            return frame
        return build_environment_pipeline_frame(
            seq_data,
            t,
            frame_index=t if frame_index is None else frame_index,
            retimed_frame_index=t if retimed_frame_index is None else retimed_frame_index,
            object_name=object_name_target,
            object_size=object_size_target,
            object_obb_size=object_obb_size_target,
            object_mesh_path=object_mesh_path_target,
        )

    def _decorate_targets_seq(targets_local, seq_data, source_state_indices):
        scene_scale = np.asarray(
            seq_data.get(
                "scene_object_scale",
                np.ones(
                    (scene_object_names_target.size, len(targets_local)),
                    dtype=float,
                ),
            ),
            dtype=float,
        )
        scene_demo_scale = np.asarray(seq_data.get("scene_object_demo_scale", scene_scale), dtype=float)
        if scene_demo_scale.shape != scene_scale.shape or not np.all(np.isfinite(scene_demo_scale)) or np.any(scene_demo_scale <= 0.0):
            raise ValueError("scene_object_demo_scale must match scene_object_scale and remain positive")
        scene_active = np.asarray(
            seq_data.get(
                "scene_object_active",
                np.ones_like(scene_scale, dtype=bool),
            ),
            dtype=bool,
        )
        scene_auto_unit_scale = np.asarray(
            seq_data.get(
                "scene_object_auto_unit_scale",
                np.ones(
                    (scene_object_names_target.size,),
                    dtype=bool,
                ),
            ),
            dtype=bool,
        ).reshape(-1)
        scene_collision_enabled = np.asarray(seq_data.get("scene_object_collision_enabled", np.ones_like(scene_active, dtype=bool)))
        if scene_collision_enabled.dtype.kind != "b" or scene_collision_enabled.shape != scene_active.shape:
            raise ValueError("scene_object_collision_enabled must be boolean and match scene_object_active")
        reference_scale = np.asarray(
            seq_data.get(
                "obj_scale",
                np.ones((len(targets_local),), dtype=float),
            ),
            dtype=float,
        ).reshape(-1)
        reference_demo_scale = np.asarray(
            seq_data.get("obj_demo_scale", reference_scale),
            dtype=float,
        ).reshape(-1)
        body_contact_tracks = (
            dict(seq_data.get("intermimic_body_contact_group_weights", {}))
            if dataset_label == "OMOMO"
            else {}
        )
        if dataset_label == "OMOMO":
            if not body_contact_tracks:
                raise ValueError("OMOMO target construction requires InterMimic body contact labels")
        for t, targets in enumerate(targets_local):
            targets["source_dataset"] = dataset_label
            targets["scene_scaled_effective"] = scene_scaled_effective
            targets["object_name"] = object_name_target
            targets["object_size"] = np.asarray(object_size_target, dtype=float).copy()
            targets["object_obb_size"] = np.asarray(object_obb_size_target, dtype=float).copy()
            targets["object_mesh_path"] = object_mesh_path_target
            if scene_object_names_target.size:
                targets["scene_object_names"] = scene_object_names_target.copy()
                targets["scene_object_mesh_paths"] = scene_object_mesh_paths_target.copy()
                scene_poses = _scene_object_frame_poses(seq_data, t)
                if scene_poses is not None:
                    targets["scene_object_poses"] = _transform_pose_array_value(scene_poses, world_heading_transform)
                    targets["scene_object_scales"] = np.asarray(
                        scene_scale[:, t],
                        dtype=float,
                    ).copy()
                    targets["scene_object_demo_scales"] = np.asarray(
                        scene_demo_scale[:, t],
                        dtype=float,
                    ).copy()
                    targets["scene_object_active"] = np.asarray(
                        scene_active[:, t],
                        dtype=bool,
                    ).copy()
                    targets["scene_object_collision_enabled"] = scene_collision_enabled[:, t].copy()
                    targets["scene_object_auto_unit_scale"] = (
                        scene_auto_unit_scale.copy()
                    )
            targets["object_mesh_scale"] = float(reference_scale[t])
            targets["object_demo_mesh_scale"] = float(
                reference_demo_scale[t]
            )
            targets["object_mesh_auto_unit_scale"] = bool(
                seq_data.get("object_mesh_auto_unit_scale", True)
            )
            if dataset_label == "OMOMO":
                if "body_object_contact_pairs" not in targets:
                    raise ValueError("OMOMO target construction requires InterMimic body contact pairs")
                targets["body_object_contact_source"] = str(
                    seq_data["intermimic_body_contact_source"]
                )
        annotate_targets_with_foot_states(targets_local, dt=float(seq_data.get("dt", 1.0)), stabilize_contact_targets=False)
        apply_source_foot_state_semantics(targets_local, body_scaler.source_foot_state_targets, np.asarray(source_state_indices, dtype=int))
        stabilize_foot_contact_targets_from_states(targets_local, float(seq_data.get("dt", 1.0)))
        return targets_local

    generation_sequence = target_generation_sequence
    generation_retime_indices = (
        np.asarray(retime_source_indices_full, dtype=float)
        if refine_only
        else np.asarray(retime_source_indices, dtype=float)
    )
    generation_retimed_start = 0 if refine_only else int(retimed_slice_start)
    generation_T = int(len(generation_sequence['pelvis_T']))
    raw_frames = [
        make_frame(
            generation_sequence,
            t,
            frame_index=int(round(float(generation_retime_indices[t]))),
            retimed_frame_index=generation_retimed_start + t,
        )
        for t in range(generation_T)
    ]
    generated_targets_seq = [body_scaler.generate_target_frame(frame) for frame in raw_frames]
    full_reference_targets_seq = None
    if refine_only:
        world_heading_transform = np.asarray(
            decouple_contract["solver_world_from_source"],
            dtype=float,
        ).copy()
        world_heading_report = copy.deepcopy(decouple_contract["heading_report"])
    else:
        world_heading_transform, world_heading_report = _initial_heading_canonical_transform(
            generated_targets_seq
        )
    _apply_world_transform_to_targets(generated_targets_seq, world_heading_transform)
    _apply_world_transform_to_object_payload(object_payload, world_heading_transform, world_heading_report)
    if bool(world_heading_report.get("applied", False)):
        print(
            "[WorldHeading] Canonicalized initial facing to +X: "
            f"yaw0={float(world_heading_report.get('yaw_deg', 0.0)):.2f}deg"
        )
    generated_targets_seq = _decorate_targets_seq(generated_targets_seq, generation_sequence, np.arange(generation_retimed_start, generation_retimed_start + generation_T, dtype=int))
    if not refine_only and not window_is_full_retime:
        reference_T = int(len(body_scaler_reference_sequence["pelvis_T"]))
        reference_source_indices = np.asarray(body_scaler_reference_sequence.get("retime_source_indices", retime_source_indices_full), dtype=float)
        reference_raw_frames = [make_frame(body_scaler_reference_sequence, t, frame_index=int(round(float(reference_source_indices[t]))), retimed_frame_index=t) for t in range(reference_T)]
        reference_targets_seq = [body_scaler.generate_target_frame(frame) for frame in reference_raw_frames]
        _apply_world_transform_to_targets(reference_targets_seq, world_heading_transform)
        reference_targets_seq = _decorate_targets_seq(reference_targets_seq, body_scaler_reference_sequence, np.arange(reference_T, dtype=int))
        full_reference_targets_seq = reference_targets_seq
        generated_targets_seq = reference_targets_seq[retimed_slice_start:retimed_slice_end]

    if refine_only:
        hint_targets_seq = generated_targets_seq
        targets_seq = generated_targets_seq[retimed_slice_start:retimed_slice_end]
    else:
        targets_seq = generated_targets_seq
        hint_targets_seq = targets_seq
    if len(targets_seq) != T:
        raise RuntimeError(f"Target window length mismatch: got {len(targets_seq)}, expected {T}")
    object_payload.update(sole_stick_schedule_payload(targets_seq))
    if not refine_only and not window_is_full_retime:
        if full_reference_targets_seq is None:
            raise RuntimeError("Partial-window target construction did not retain its full-sequence reference targets")
        hint_targets_seq = full_reference_targets_seq

    obj_target_poses = [
        np.asarray(targets.get('obj_pose', np.eye(4)), dtype=float)
        if targets.get('obj_pose', None) is not None else None
        for targets in targets_seq
    ]
    if obj_target_poses and all(pose is not None for pose in obj_target_poses):
        obj_target_arr = np.stack(obj_target_poses, axis=0)
        object_pos, object_quat = _poses_to_pos_quat(obj_target_arr)
        object_payload['reference_object_pos'] = np.asarray(object_pos, dtype=float)
        object_payload['reference_object_quat'] = np.asarray(object_quat, dtype=float)
    slice_start = int(retimed_slice_start)
    slice_end = int(retimed_slice_end)
    if len(hint_targets_seq) == len(targets_seq):
        _attach_multi_object_contact_payload(object_payload, targets_seq, urdf=urdf)
    else:
        full_contact_payload = _build_object_metadata(
            root,
            seq,
            body_scaler_reference_sequence,
            len(hint_targets_seq),
        )
        _apply_world_transform_to_object_payload(
            full_contact_payload,
            world_heading_transform,
            world_heading_report,
        )
        base_keys = set(full_contact_payload)
        _attach_multi_object_contact_payload(full_contact_payload, hint_targets_seq, urdf=urdf)
        static_contact_keys = {
            "contact_representation",
            "contact_schedule",
            "contact_source",
            "contact_target_link_names_left",
            "contact_target_link_names_right",
            "contact_target_frame",
            "contact_target_source",
            "fingertip_names",
            "fingertip_frame",
            "fingertip_source",
        }
        for key in set(full_contact_payload) - base_keys:
            value = full_contact_payload[key]
            arr = np.asarray(value)
            if key not in static_contact_keys and arr.ndim > 0 and arr.shape[0] == len(hint_targets_seq):
                object_payload[key] = arr[slice_start:slice_end].copy()
            else:
                object_payload[key] = copy.deepcopy(value)
        target_contact_suffixes = (
            "contact_truth",
            "contact_distance",
            "contact_fingertip_names",
            "contact_object_names_by_finger",
            "contact_object_names",
            "contact_source",
        )
        full_window_targets = hint_targets_seq[slice_start:slice_end]
        if len(full_window_targets) != len(targets_seq):
            raise RuntimeError("Full-sequence contact window does not match target window")
        for targets, full_targets in zip(targets_seq, full_window_targets):
            for prefix in ("l", "r"):
                for suffix in target_contact_suffixes:
                    key = f"{prefix}_{suffix}"
                    targets[key] = copy.deepcopy(full_targets[key])
    _attach_robot_contact_points(
        targets_seq,
        {"l": micro_L, "r": micro_R},
    )

    contact_window = max(1, int(np.ceil(float(CONTACT_MODE_WINDOW_SEC) * TRAINING_SAVE_FPS - 1e-12)))
    inferred_configuration_tracks, _ = infer_sequence_contact_side_mode_tracks(seq, root, body_scaler_reference_sequence, window=contact_window, transition_frames=contact_window)
    if dataset in {"humoto", "grab"}:
        from motion.object_contact_semantics import _build_contact_mode_track
        from utils.generate_humoto_training_opt_npz import CONTACT_THRESHOLD_M
        for side, prefix in (("L", "l"), ("R", "r")):
            track = inferred_configuration_tracks[side]
            approach = np.clip((0.05-np.asarray(track["min_distance"], dtype=float))/(0.05-float(CONTACT_THRESHOLD_M)), 0.0, 1.0)
            alpha = np.asarray(track["alpha"], dtype=float)*approach*approach*(3.0-2.0*approach)
            step = 1.0/(contact_window+1)
            for index in range(1, len(alpha)): alpha[index] = np.clip(alpha[index], alpha[index-1]-step, alpha[index-1]+step)
            contact = np.asarray([np.any(np.asarray(target[f"{prefix}_contact_truth"])>0.0) for target in hint_targets_seq], dtype=bool)
            _, contact_alpha, _ = _build_contact_mode_track(contact, window=1, transition=contact_window)
            track["alpha"] = np.maximum(alpha, contact_alpha)
            track["mode"] = np.where(track["alpha"] >= 1.0-1e-12, "world_contact", "local_shape").astype(object)
    sequence_side_configuration_tracks = {
        side: {
            "alpha": np.asarray(
                inferred_configuration_tracks[side]["alpha"],
                dtype=float,
            ),
            "mode": np.asarray(
                inferred_configuration_tracks[side]["mode"],
                dtype=object,
            ),
        }
        for side in ("L", "R")
    }
    def _nan_float(x):
        try:
            if x is None:
                return np.nan
            return float(x)
        except Exception:
            return np.nan

    def _track_value(side: str, key: str, local_index: int, default):
        track = sequence_side_configuration_tracks.get(side, {})
        values = track.get(key, None) if isinstance(track, dict) else None
        if values is None:
            return default
        arr = np.asarray(values, dtype=object if key == "mode" else float).reshape(-1)
        full_index = int(slice_start + local_index)
        if 0 <= full_index < arr.shape[0]:
            return arr[full_index]
        return default

    for local_index, targets in enumerate(targets_seq):
        for side, prefix in (("L", "l"), ("R", "r")):
            mode = str(
                _track_value(
                    side,
                    "mode",
                    local_index,
                    "local_shape",
                )
            ).strip().lower()
            if mode not in ("world_contact", "local_shape"):
                mode = "local_shape"
            targets[f"{prefix}_configuration_track_state"] = mode
            alpha_default = (
                1.0
                if mode == "world_contact"
                else 0.0
            )
            alpha = _nan_float(_track_value(side, "alpha", local_index, alpha_default))
            if not np.isfinite(alpha):
                alpha = alpha_default
            targets[f"{prefix}_configuration_track_alpha"] = float(
                np.clip(alpha, 0.0, 1.0)
            )
            if dataset in {"humoto", "grab", "omomo"}:
                position_mode, position_alpha = _position_track_contract(mode, alpha)
                targets[f"{prefix}_position_track_mode"] = position_mode
                targets[f"{prefix}_position_track_alpha"] = position_alpha

    for prefix in ("l", "r"):
        object_payload[f"{prefix}_position_track_mode"] = np.asarray([target[f"{prefix}_position_track_mode"] for target in targets_seq], dtype=str)
        object_payload[f"{prefix}_position_track_alpha"] = np.asarray([target[f"{prefix}_position_track_alpha"] for target in targets_seq], dtype=float)

    def _select_stage2_tip_targets(targets: dict, side: str):
        side_key = side.lower()
        return targets.get(f"{side_key}_fingers_tips_true", None) or {}


    q_curr = pin.neutral(macro.model)
    t0 = targets_seq[0]['pelvis_gt'][:3, 3]
    q_curr[:3] = t0
    try:
        from scipy.spatial.transform import Rotation as SciRot
        q_curr[3:7] = SciRot.from_matrix(targets_seq[0]['pelvis_gt'][:3, :3]).as_quat()
    except Exception:
        pass

    q_hist = []
    traj = []
    debug = {
        'pelvis_tgt': np.zeros((T, 3)),
        'l_foot_tgt': np.zeros((T, 3)),
        'r_foot_tgt': np.zeros((T, 3)),
        'l_support_w': np.zeros((T,), dtype=float),
        'r_support_w': np.zeros((T,), dtype=float),
        'l_motion_w': np.zeros((T,), dtype=float),
        'r_motion_w': np.zeros((T,), dtype=float),
        'l_settle_w': np.zeros((T,), dtype=float),
        'r_settle_w': np.zeros((T,), dtype=float),
        'l_foot_lift_alpha': np.zeros((T,), dtype=float),
        'r_foot_lift_alpha': np.zeros((T,), dtype=float),
        'l_foot_xy_lock_active': np.zeros((T,), dtype=bool),
        'r_foot_xy_lock_active': np.zeros((T,), dtype=bool),
        'l_foot_xy_lock_episode_id': np.full((T,), -1, dtype=int),
        'r_foot_xy_lock_episode_id': np.full((T,), -1, dtype=int),
        'l_foot_xy_lock_point_mode': np.full((T,), "none", dtype="<U12"),
        'r_foot_xy_lock_point_mode': np.full((T,), "none", dtype="<U12"),
        'l_foot_xy_lock_speed_mps': np.zeros((T,), dtype=float),
        'r_foot_xy_lock_speed_mps': np.zeros((T,), dtype=float),
        'l_foot_xy_lock_target_motion_m': np.zeros((T,), dtype=float),
        'r_foot_xy_lock_target_motion_m': np.zeros((T,), dtype=float),
        'l_foot_xy_lock_target_relative_error_m': np.zeros((T,), dtype=float),
        'r_foot_xy_lock_target_relative_error_m': np.zeros((T,), dtype=float),
        'l_foot_support_ground_gap_m': np.full((T,), np.nan, dtype=float),
        'r_foot_support_ground_gap_m': np.full((T,), np.nan, dtype=float),
        'macro_solver_success': np.zeros((T,), dtype=bool),
        'macro_solver_message': np.full((T,), "", dtype="<U512"),
        'macro_quality_violation_count': np.zeros((T,), dtype=int),
        'macro_quality_violation_kinds': np.full((T,), "", dtype="<U160"),
        'macro_body_object_margin_mm': np.full((T,), np.nan, dtype=float),
        'macro_body_object_min_signed_distance_mm': np.full((T,), np.nan, dtype=float),
        'macro_body_object_closest_primitive': np.full((T,), "", dtype="<U96"),
        'macro_body_object_closest_object': np.full((T,), "", dtype="<U96"),
        'macro_object_phase_one_active': np.zeros((T,), dtype=bool),
        'macro_object_phase_one_initial_margin_mm': np.full((T,), np.nan, dtype=float),
        'macro_object_phase_one_final_margin_mm': np.full((T,), np.nan, dtype=float),
        'macro_object_phase_one_solver_success': np.ones((T,), dtype=bool),
        'macro_object_phase_one_solver_message': np.full((T,), '', dtype=object),
        'macro_object_phase_one_iteration_count': np.zeros((T,), dtype=int),
        'macro_object_exact_validation_active': np.zeros((T,), dtype=bool),
        'macro_object_exact_margin_mm': np.full((T,), np.nan, dtype=float),
        'macro_object_exact_near_row_count': np.zeros((T,), dtype=int),
        'macro_object_exact_near_rows': np.full((T,), '', dtype=object),
        'macro_object_exact_penetrating_row_count': np.zeros((T,), dtype=int),
        'macro_object_exact_penetrating_rows': np.full((T,), '', dtype=object),
        'macro_object_soft_clearance_active': np.zeros((T,), dtype=bool),
        'macro_object_hard_collision_active': np.zeros((T,), dtype=bool),
        'macro_object_contact_releasing_pair_count': np.zeros((T,), dtype=int),
        'macro_object_contact_releasing_pairs': np.full((T,), '', dtype=object),
        'macro_joint_max_step_deg': np.zeros((T,), dtype=float),
        'macro_joint_max_step_name': np.full((T,), '', dtype=object),
        'macro_root_translation_step_mm': np.zeros((T,), dtype=float),
        'macro_root_transport_correction_mm': np.zeros((T,), dtype=float),
        'macro_root_rotation_step_deg': np.zeros((T,), dtype=float),
        'macro_body_self_margin_mm': np.full((T,), np.nan, dtype=float),
        'macro_body_self_closest_pair': np.full((T,), "", dtype="<U256"),
        'macro_ground_clearance_mm': np.full((T,), np.nan, dtype=float),
        'heading_change_w': np.zeros((T,), dtype=float),
        'progress_w': np.zeros((T,), dtype=float),
        'thumb_tgt_L': np.zeros((T, 3)),
        'index_tgt_L': np.zeros((T, 3)),
        'thumb_tgt_R': np.zeros((T, 3)),
        'index_tgt_R': np.zeros((T, 3)),
        'thumb_act_L': np.zeros((T, 3)),
        'index_act_L': np.zeros((T, 3)),
        'thumb_act_R': np.zeros((T, 3)),
        'index_act_R': np.zeros((T, 3)),
        'stage2_theta_L': np.zeros((T, 6)),
        'stage2_theta_R': np.zeros((T, 6)),
        'traj_theta_L': np.zeros((T, 6)),
        'traj_theta_R': np.zeros((T, 6)),
        'obj_pose': np.zeros((T, 16)),
        'wrist_axis_map_L': np.asarray(wrist_axis_map['l'], dtype=float),
        'wrist_axis_map_R': np.asarray(wrist_axis_map['r'], dtype=float),
        'wrist_axis_map_mode_L': np.array(wrist_map_mode),
        'wrist_axis_map_mode_R': np.array(wrist_map_mode),
    }
    debug.update(object_payload)

    def _theta6_from_q(solver, q):
        vals = np.asarray(solver.extract_theta_from_q(q), dtype=float).reshape(-1)
        out = np.zeros((6,), dtype=float)
        n = min(6, vals.shape[0])
        if n > 0:
            out[:n] = vals[:n]
        return out

    def _theta6_sequence(solver, traj_eval):
        traj_eval = np.asarray(traj_eval, dtype=float)
        out = np.zeros((traj_eval.shape[0], 6), dtype=float)
        idx = np.asarray(getattr(solver, "primary_idx", []), dtype=int)
        if idx.size <= 0:
            return out
        vals = traj_eval[:, idx]
        n = min(6, vals.shape[1])
        out[:, :n] = vals[:, :n]
        return out

    for t, targets in enumerate(targets_seq):
        debug['pelvis_tgt'][t] = targets['pelvis_gt'][:3, 3]
        debug['l_foot_tgt'][t] = targets['l_foot_contact_gt'][:3, 3]
        debug['r_foot_tgt'][t] = targets['r_foot_contact_gt'][:3, 3]
        debug['obj_pose'][t] = (targets.get('obj_pose', np.eye(4))).reshape(-1)
        l_state = dict(targets.get('l_foot_state', {}))
        r_state = dict(targets.get('r_foot_state', {}))
        debug['l_support_w'][t] = float(l_state.get('support_w', 0.0))
        debug['r_support_w'][t] = float(r_state.get('support_w', 0.0))
        debug['l_motion_w'][t] = float(l_state.get('motion_w', 0.0))
        debug['r_motion_w'][t] = float(r_state.get('motion_w', 0.0))
        debug['l_settle_w'][t] = float(l_state.get('settle_w', 0.0))
        debug['r_settle_w'][t] = float(r_state.get('settle_w', 0.0))
        debug['heading_change_w'][t] = float(targets.get('heading_change_w', 0.0))
        debug['progress_w'][t] = float(targets.get('progress_w', 0.0))
        tipsL = _select_stage2_tip_targets(targets, 'L')
        tipsR = _select_stage2_tip_targets(targets, 'R')
        if tipsL and tipsL.get('thumb') is not None:
            debug['thumb_tgt_L'][t] = tipsL['thumb'][:3, 3]
        if tipsL and tipsL.get('index') is not None:
            debug['index_tgt_L'][t] = tipsL['index'][:3, 3]
        if tipsR and tipsR.get('thumb') is not None:
            debug['thumb_tgt_R'][t] = tipsR['thumb'][:3, 3]
        if tipsR and tipsR.get('index') is not None:
            debug['index_tgt_R'][t] = tipsR['index'][:3, 3]

    if refine_only:
        if traj_decouple_full is None:
            raise RuntimeError("refine_only decouple trajectory was not loaded")
        traj_decouple = np.asarray(
            traj_decouple_full[retimed_slice_start:retimed_slice_end],
            dtype=float,
        ).copy()
        if traj_decouple.shape[0] != T:
            raise RuntimeError(
                f"Internal refine_only slice mismatch: got {traj_decouple.shape[0]}, expected {T}"
            )
        traj = np.asarray(traj_decouple, dtype=float).copy()
        debug['stage2_theta_L'][:] = _theta6_sequence(micro_L, traj_decouple)
        debug['stage2_theta_R'][:] = _theta6_sequence(micro_R, traj_decouple)
        debug['traj_theta_L'][:] = _theta6_sequence(micro_L, traj_decouple)
        debug['traj_theta_R'][:] = _theta6_sequence(micro_R, traj_decouple)
        for t in range(T):
            q_decouple = np.asarray(traj_decouple[t], dtype=float)
            pin.forwardKinematics(macro.model, macro.data, q_decouple)
            pin.updateFramePlacements(macro.model, macro.data)
            if 'thumb' in micro_L.tip_ids:
                debug['thumb_act_L'][t] = macro.data.oMf[micro_L.tip_ids['thumb']].translation
            if 'index' in micro_L.tip_ids:
                debug['index_act_L'][t] = macro.data.oMf[micro_L.tip_ids['index']].translation
            if 'thumb' in micro_R.tip_ids:
                debug['thumb_act_R'][t] = macro.data.oMf[micro_R.tip_ids['thumb']].translation
            if 'index' in micro_R.tip_ids:
                debug['index_act_R'][t] = macro.data.oMf[micro_R.tip_ids['index']].translation
    else:
        q_initial_macro = None
        if T > 0:
            q_initial_macro = macro.solve_frame(
                q_curr,
                targets_seq[0],
                [],
            )
            # Both calls refine the same first frame.  A stationary-contact
            # episode must start from the fully initialized pose, not from the
            # intermediate pose produced by the first refinement pass.
            macro.reset_foot_xy_lock_state()
            q_initial_macro = macro.solve_frame(
                q_initial_macro,
                targets_seq[0],
                [],
                prepare_data_pose=False,
            )
            q_curr = np.asarray(q_initial_macro, dtype=float).copy()
        for t in tqdm(range(T), ncols=100):
            targets = targets_seq[t]
            if t == 0 and q_initial_macro is not None:
                q_macro = np.asarray(q_initial_macro, dtype=float).copy()
            else:
                try:
                    q_macro = macro.solve_frame(
                        q_curr,
                        targets,
                        q_hist,
                    )
                except RuntimeError as exc:
                    source_frame = float(retime_source_indices[t])
                    raise RuntimeError(
                        "Stage12 failed at "
                        f"retimed_frame={retimed_slice_start + t}, "
                        f"window_frame={t}, "
                        f"source_frame={source_frame:.6f}: {exc}"
                    ) from exc
            macro_debug = dict(
                getattr(macro, "last_debug", {})
                .get("data_driven_macro", {})
            )
            debug["macro_solver_success"][t] = bool(
                macro_debug.get("solver_success", False)
            )
            debug["macro_solver_message"][t] = str(
                macro_debug.get("solver_message", "")
            )
            debug["macro_quality_violation_count"][t] = len(
                tuple(macro_debug.get("quality_violations", ()))
            )
            debug["macro_quality_violation_kinds"][t] = ",".join(
                str(entry.get("kind", ""))
                for entry in tuple(
                    macro_debug.get("quality_violations", ())
                )
            )
            exact_object_margin = float(macro_debug.get("object_exact_urdf_margin_m", np.nan))
            material_object_margin = float(macro_debug.get("object_material_sdf_margin_m", np.nan))
            object_margin = exact_object_margin if np.isfinite(exact_object_margin) else material_object_margin
            if np.isfinite(object_margin):
                debug["macro_body_object_margin_mm"][t] = 1000.0 * object_margin
            object_collision = dict(
                macro_debug.get("object_collision", {})
            )
            object_distance = float(
                object_collision.get("min_distance_m", np.nan)
            )
            if np.isfinite(object_distance):
                debug[
                    "macro_body_object_min_signed_distance_mm"
                ][t] = 1000.0 * object_distance
            closest_pair = tuple(object_collision.get("closest_pair", ()) or ())
            debug["macro_body_object_closest_primitive"][t] = str(closest_pair[0] if len(closest_pair) == 2 else object_collision.get("closest_primitive", "") or "")
            debug["macro_body_object_closest_object"][t] = str(closest_pair[1] if len(closest_pair) == 2 else object_collision.get("closest_object_name", "") or "")
            object_phase_one = dict(dict(macro_debug.get("object_recovery", {})).get("feasibility_phase_one", {}))
            debug["macro_object_phase_one_active"][t] = bool(object_phase_one.get("active", False))
            debug["macro_object_phase_one_solver_success"][t] = bool(object_phase_one.get("solver_success", True))
            debug["macro_object_phase_one_solver_message"][t] = str(object_phase_one.get("solver_message", ""))
            debug["macro_object_phase_one_iteration_count"][t] = int(object_phase_one.get("solver_iteration_count", 0))
            for source_key, debug_key in (("initial_min_margin_m", "macro_object_phase_one_initial_margin_mm"), ("final_min_margin_m", "macro_object_phase_one_final_margin_mm")):
                margin = float(object_phase_one.get(source_key, np.nan))
                if np.isfinite(margin):
                    debug[debug_key][t] = 1000.0 * margin
            exact_validation = dict(macro_debug.get("object_exact_validation", {}))
            debug["macro_object_exact_validation_active"][t] = bool(exact_validation.get("active", False))
            near_rows = tuple(exact_validation.get("near_row_indices", ()))
            penetrating_rows = tuple(exact_validation.get("penetrating_row_indices", ()))
            debug["macro_object_exact_near_row_count"][t] = len(near_rows)
            debug["macro_object_exact_near_rows"][t] = ",".join(str(label) for label in tuple(exact_validation.get("near_row_labels", ())))
            debug["macro_object_exact_penetrating_row_count"][t] = len(penetrating_rows)
            debug["macro_object_exact_penetrating_rows"][t] = ",".join(str(label) for label in tuple(exact_validation.get("penetrating_row_labels", ())))
            exact_margin = float(exact_validation.get("min_margin_m", np.nan))
            if np.isfinite(exact_margin):
                debug["macro_object_exact_margin_mm"][t] = 1000.0 * exact_margin
            debug["macro_object_soft_clearance_active"][t] = bool(macro_debug.get("object_soft_clearance_active", False))
            debug["macro_object_hard_collision_active"][t] = bool(macro_debug.get("object_hard_collision_active", False))
            releasing_pairs = tuple(macro_debug.get("object_contact_releasing_pairs", ()))
            debug["macro_object_contact_releasing_pair_count"][t] = len(releasing_pairs)
            debug["macro_object_contact_releasing_pairs"][t] = ",".join(f"{group}:{object_name}" for group, object_name in releasing_pairs)
            temporal_continuity = dict(macro_debug.get("temporal_continuity", {}))
            if t > 0:
                debug["macro_joint_max_step_deg"][t] = float(temporal_continuity.get("joint_max_step_deg", 0.0))
                debug["macro_joint_max_step_name"][t] = str(temporal_continuity.get("joint_max_step_name", "") or "")
                debug["macro_root_translation_step_mm"][t] = float(temporal_continuity.get("root_translation_step_mm", 0.0))
                debug["macro_root_transport_correction_mm"][t] = float(temporal_continuity.get("root_transport_correction_mm", 0.0))
                debug["macro_root_rotation_step_deg"][t] = float(temporal_continuity.get("root_step_deg", 0.0))
            self_margin = float(
                dict(macro_debug.get("self_collision", {})).get(
                    "min_margin_m", np.nan
                )
            )
            if np.isfinite(self_margin):
                debug["macro_body_self_margin_mm"][t] = 1000.0 * self_margin
            self_pair = dict(macro_debug.get("self_collision", {})).get("closest_pair", None)
            debug["macro_body_self_closest_pair"][t] = "" if self_pair is None else " | ".join(str(value) for value in tuple(self_pair))
            ground_clearance = float(
                dict(macro_debug.get("ground_collision", {})).get(
                    "min_clearance_m", np.nan
                )
            )
            if np.isfinite(ground_clearance):
                debug["macro_ground_clearance_mm"][t] = (
                    1000.0 * ground_clearance
                )
            foot_lock_debug = dict(macro_debug.get("foot_xy_lock", {}))
            foot_lift_debug = dict(macro_debug.get("foot_lift_alpha", {}))
            for side_key in ("l", "r"):
                side_lock = dict(foot_lock_debug.get(side_key, {}))
                debug[f"{side_key}_foot_lift_alpha"][t] = float(
                    foot_lift_debug.get(side_key, 0.0)
                )
                debug[f"{side_key}_foot_xy_lock_active"][t] = bool(
                    side_lock.get("active", False)
                )
                debug[f"{side_key}_foot_xy_lock_episode_id"][t] = int(
                    side_lock.get("episode_id", -1)
                )
                debug[f"{side_key}_foot_xy_lock_point_mode"][t] = str(
                    side_lock.get("point_mode", "none") or "none"
                )
                debug[f"{side_key}_foot_xy_lock_speed_mps"][t] = float(
                    side_lock.get("max_speed_mps", 0.0)
                )
                debug[f"{side_key}_foot_xy_lock_target_motion_m"][t] = float(
                    side_lock.get("target_motion_m", 0.0)
                )
                debug[
                    f"{side_key}_foot_xy_lock_target_relative_error_m"
                ][t] = float(
                    side_lock.get("target_relative_error_m", 0.0)
                )
                debug[f"{side_key}_foot_support_ground_gap_m"][t] = float(
                    side_lock.get("support_ground_gap_m", np.nan)
                )
            q_micro = np.array(q_macro, copy=True)
            if dataset != "omomo":
                q_micro = micro_L.retarget_frame(q_micro, targets)
                q_micro = micro_R.retarget_frame(q_micro, targets)
            debug['stage2_theta_L'][t] = _theta6_from_q(micro_L, q_micro)
            debug['stage2_theta_R'][t] = _theta6_from_q(micro_R, q_micro)

            pin.forwardKinematics(macro.model, macro.data, q_micro)
            pin.updateFramePlacements(macro.model, macro.data)
            if 'thumb' in micro_L.tip_ids:
                debug['thumb_act_L'][t] = macro.data.oMf[micro_L.tip_ids['thumb']].translation
            if 'index' in micro_L.tip_ids:
                debug['index_act_L'][t] = macro.data.oMf[micro_L.tip_ids['index']].translation
            if 'thumb' in micro_R.tip_ids:
                debug['thumb_act_R'][t] = macro.data.oMf[micro_R.tip_ids['thumb']].translation
            if 'index' in micro_R.tip_ids:
                debug['index_act_R'][t] = macro.data.oMf[micro_R.tip_ids['index']].translation

            q_hist.append(q_micro.copy())
            if len(q_hist) > 2:
                q_hist.pop(0)
            traj.append(q_micro)
            q_curr = q_micro

        traj = np.asarray(traj, dtype=float)
        _refresh_decouple_hand_debug(traj, macro, micro_L, micro_R, debug)
        traj_decouple = np.copy(traj)
        debug['traj_theta_L'][:] = _theta6_sequence(micro_L, traj)
        debug['traj_theta_R'][:] = _theta6_sequence(micro_R, traj)

    if dataset == "omomo" and not refine_only:
        macro_violation_count = np.asarray(
            debug["macro_quality_violation_count"],
            dtype=int,
        )
        body_object_margins = np.asarray(
            debug["macro_body_object_margin_mm"],
            dtype=float,
        )
        finite_body_object_margins = body_object_margins[
            np.isfinite(body_object_margins)
        ]
        print(
            "🛡️ OMOMO Macro quality report: "
            f"violating_frames={int(np.count_nonzero(macro_violation_count))}/{T}, "
            f"min_body_object_margin="
            f"{float(np.min(finite_body_object_margins)) if finite_body_object_margins.size else np.nan:.3f} mm "
            "(report-only; finite optimization continues)"
        )
        for side_key in ("l", "r"):
            object_payload[f"stage12_{side_key}_foot_xy_lock_active"] = np.asarray(
                debug[f"{side_key}_foot_xy_lock_active"],
                dtype=bool,
            ).copy()
            object_payload[f"stage12_{side_key}_foot_xy_lock_episode_id"] = np.asarray(
                debug[f"{side_key}_foot_xy_lock_episode_id"],
                dtype=int,
            ).copy()
            object_payload[f"stage12_{side_key}_foot_xy_lock_point_mode"] = np.asarray(
                debug[f"{side_key}_foot_xy_lock_point_mode"],
                dtype="<U16",
            ).copy()

    if dataset == "omomo":
        neutral_deviation = _require_neutral_finger_trajectory(
            traj_decouple,
            macro.model,
            label="OMOMO pre-Final",
            neutral_configuration=macro._project_finger_mimics(pin.neutral(macro.model)),
            semantics=macro.semantics,
        )
        object_payload["omomo_prefinal_finger_max_neutral_deviation"] = np.asarray(
            neutral_deviation,
            dtype=float,
        )
        debug["omomo_micro_applied"] = np.asarray(False)
        debug["omomo_prefinal_hand_pose"] = np.asarray("neutral")
        debug["omomo_prefinal_finger_max_neutral_deviation"] = np.asarray(
            neutral_deviation,
            dtype=float,
        )
        print(
            "🖐️ OMOMO decouple hand contract: "
            f"Micro skipped, max neutral deviation={neutral_deviation:.3e}"
        )

    fps = float(TRAINING_SAVE_FPS)
    save_floor_z = _sequence_foot_floor_z(targets_seq)
    if not refine_only and not no_save:
        decouple_save_payload = _copy_payload_for_ground_zero(object_payload, save_floor_z)
        decouple_debug = _debug_for_ground_zero(debug, decouple_save_payload, save_floor_z)
        if dataset in {"humoto", "grab"}:
            metric_robot = copy.copy(macro)
            metric_robot.data = macro.model.createData()
            diagnostics = source_interaction_hand_diagnostics(traj_decouple, targets_seq, metric_robot, urdf)
            decouple_debug["stage12_target_hand_metric_contract"] = np.asarray(SOURCE_INTERACTION_HAND_METRIC_CONTRACT)
            decouple_debug.update({f"stage12_target_{key}": value for key, value in diagnostics.items()})
        decouple_npz = save_interaction_trajectory(root=artifact_root, seq=seq, robot_key=robot_key, traj=_trajectory_for_ground_zero(traj_decouple, save_floor_z), model=macro.model, fps=fps, extras=decouple_save_payload, debug=decouple_debug, stage="decouple", motion_source="omomo_macro_neutral_prefinal_output" if dataset == "omomo" else "stage12_pipeline_output")
        print(f"✅ Saved decouple traj: {decouple_npz}")

    if decouple_only:
        return {
            "traj": traj_decouple,
            "traj_decouple": traj_decouple,
            "debug": debug,
            "final_target_report": None,
            "dataset": dataset,
            "robot_key": robot_key,
            "start_frame": int(start_frame),
            "source_fps": float(source_fps),
            "fps": float(TRAINING_SAVE_FPS),
            "retime_source_indices": np.asarray(retime_source_indices, dtype=float).copy(),
            "targets_seq": targets_seq,
        }

    print("\n[Refine] object-centric interaction closure")
    object_mesh_path = object_payload.get('reference_object_mesh_path', None)
    if isinstance(object_mesh_path, np.ndarray):
        object_mesh_path = object_mesh_path.reshape(-1)[0] if object_mesh_path.size > 0 else None
    if object_mesh_path is not None:
        object_mesh_path = str(object_mesh_path)
    traj, final_target_diagnostics = refine_upper_body_trajectory(
        traj=traj,
        targets_seq=targets_seq,
        macro=macro,
        urdf=urdf,
        hand_solvers={"L": micro_L, "R": micro_R},
        object_mesh_path=object_mesh_path,
        verbose=True,
    )
    final_target_report = refinement_metric_report(final_target_diagnostics)
    debug['traj_theta_L'][:] = _theta6_sequence(micro_L, traj)
    debug['traj_theta_R'][:] = _theta6_sequence(micro_R, traj)
    for key, value in final_target_report.items():
        debug[f'final_target_{key}'] = np.array(float(value))
    if dataset in {"humoto", "grab"}:
        debug["final_target_hand_metric_contract"] = np.asarray(SOURCE_INTERACTION_HAND_METRIC_CONTRACT)
        for side in ("L", "R"):
            for stem in ("hand_interaction_active", "primary_tip_mean_mm_source_target", "secondary_tip_mean_mm_source_target", "palm_normal_deg_source_target"):
                key = f"frame_{stem}_{side}"
                debug[f"final_target_{key}"] = np.asarray(final_target_diagnostics[key]).copy()
            for stem in FINAL_SOURCE_TARGET_METRIC_STEMS:
                value = float(final_target_diagnostics[f"{stem}_{side}"])
                debug[f"final_target_{stem}_{side}"] = np.asarray(value)
    for key in (
        "frame_solver_success",
        "frame_solver_message",
        "frame_target_basin_nfev",
        "frame_target_basin_self_margin_mm_before",
        "frame_target_basin_self_margin_mm_after",
        "frame_collision_recovery_nfev",
        "frame_collision_recovery_min_margin_mm_before",
        "frame_collision_recovery_min_margin_mm_after",
        "frame_constraint_generation_nfev",
        "frame_post_solve_hard_violation_count",
        "frame_arm_hand_body_min_signed_distance_mm_before",
        "frame_arm_hand_body_min_signed_distance_mm_after",
        "frame_arm_hand_body_closest_pair_before",
        "frame_arm_hand_body_closest_pair_after",
        "frame_arm_hand_body_hard_violation",
        "frame_nonhand_object_min_signed_distance_mm_before",
        "frame_nonhand_object_closest_primitive_before",
        "frame_nonhand_object_min_signed_distance_mm_after",
        "frame_nonhand_object_max_penetration_mm_after",
        "frame_nonhand_object_closest_primitive_after",
        "frame_nonhand_object_clearance_violation",
    ):
        debug[f"final_target_{key}"] = np.asarray(
            final_target_diagnostics[key]
        ).copy()

    def _refresh_refine_tip_debug(traj_eval, solver_L, solver_R):
        target_world = {
            (side, finger): np.asarray(
                final_target_diagnostics.get(
                    f'frame_{finger}_target_world_{side}',
                    np.full((T, 3), np.nan),
                ),
                dtype=float,
            )
            for side in ('L', 'R')
            for finger in ('thumb', 'index')
        }
        for side in ('L', 'R'):
            for finger in ('thumb', 'index'):
                target_key = f'{finger}_tgt_{side}'
                debug[target_key].fill(np.nan)
                target_arr = target_world[(side, finger)]
                if target_arr.shape != (T, 3):
                    continue
                valid = np.all(np.isfinite(target_arr), axis=1)
                debug[target_key][valid] = target_arr[valid]

        for t in range(T):
            q_eval = np.asarray(traj_eval[t], dtype=float)
            pin.forwardKinematics(macro.model, macro.data, q_eval)
            pin.updateFramePlacements(macro.model, macro.data)
            for side, solver in [('L', solver_L), ('R', solver_R)]:
                for finger in ['thumb', 'index']:
                    fid = solver.tip_ids.get(finger, None)
                    if fid is None:
                        continue
                    p_act = macro.data.oMf[fid].translation.copy()
                    p_act = p_act + macro.data.oMf[fid].rotation @ solver.tip_local_offsets.get(finger, np.zeros(3, dtype=float))
                    debug[f'{finger}_act_{side}'][t] = p_act

    _refresh_refine_tip_debug(traj, micro_L, micro_R)
    debug["finger_tracking_stage"] = np.asarray("Final")
    for side in ("L", "R"):
        debug[f"finger_target_alpha_{side}"] = np.asarray(final_target_diagnostics[f"frame_target_alpha_{side}"]).copy()
        for finger in ("thumb", "index"):
            debug[f"{finger}_local_tgt_{side}"] = np.asarray(final_target_diagnostics[f"frame_{finger}_local_target_world_{side}"]).copy()

    result_payload = {
        "traj": traj,
        "traj_decouple": traj_decouple,
        "debug": debug,
        "final_target_report": final_target_report,
        "final_target_diagnostics": final_target_diagnostics,
        "dataset": dataset,
        "robot_key": robot_key,
        "start_frame": int(start_frame),
        "source_fps": float(source_fps),
        "fps": float(TRAINING_SAVE_FPS),
        "retime_source_indices": np.asarray(retime_source_indices, dtype=float).copy(),
        "targets_seq": targets_seq,
    }
    if no_save:
        print("ℹ️  Skipped saving diagnostic outputs (no_save=True)")
        return result_payload

    refine_save_payload = _copy_payload_for_ground_zero(object_payload, save_floor_z)
    traj_save = _trajectory_for_ground_zero(traj, save_floor_z)
    out_traj_npz = save_interaction_trajectory(root=artifact_root, seq=seq, robot_key=robot_key, traj=traj_save, model=macro.model, fps=fps, extras=refine_save_payload, debug=_debug_for_ground_zero(debug, refine_save_payload, save_floor_z), stage="refine", motion_source="final_pipeline_output")
    print(f"✅ Saved {dataset_label} refine traj: {out_traj_npz}")
    return result_payload

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Retarget a complete motion sequence to G1 Inspire and save its 50 Hz trajectory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        epilog="""Automatic behavior:
  HUMOTO/GRAB/OMOMO: check full-sequence interaction reachability, resize the
  scene only when needed, and select hand targets continuously from contact.
  LAFAN1: body retargeting and arm refinement with neutral fingers.
  Every command processes and saves the complete sequence.

Examples:
  --dataset humoto --seq carry_laptop_in_left_hand_while_walking-244
  --dataset grab --seq s1/mug_drink_1
  --dataset omomo --seq sub3_largebox_003 --omomo_split train
  --dataset lafan1 --seq walk1_subject1""",
    )
    inputs = ap.add_argument_group("Required inputs")
    inputs.add_argument('--dataset', required=True, choices=('humoto', 'grab', 'omomo', 'lafan1'), help='Source dataset')
    inputs.add_argument('--seq', required=True, metavar='SEQUENCE', help='Sequence name; GRAB requires subject/name, OMOMO uses seq_name')
    paths = ap.add_argument_group("Paths (default dataset paths are under retarget/)")
    paths.add_argument('--root', metavar='DIR', help='Input root: data/<DATASET>; LAFAN1 uses data/LAFAN1/lafan1')
    paths.add_argument('--output_root', metavar='DIR', help='Output root: data/<DATASET>/optimized_result; independent of --root')
    paths.add_argument('--urdf', metavar='FILE', help='Robot URDF (default: bundled G1 Inspire model)')
    stages = ap.add_argument_group("Stages (HUMOTO, GRAB, OMOMO; default: complete pipeline)")
    mode = stages.add_mutually_exclusive_group()
    mode.add_argument('--decouple_only', action='store_true', help='Save only decouple.npz, including its metadata and diagnostics')
    mode.add_argument('--refine_only', action='store_true', help='Refine a saved complete decouple NPZ; unscaled OMOMO requires a complete run')
    stages.add_argument('--decouple_in', metavar='FILE', help='Decouple NPZ override for --refine_only; default: current output root')
    grab = ap.add_argument_group("GRAB inputs")
    grab.add_argument('--grab_model_path', default=DEFAULT_GRAB_SMPLX_ROOT, metavar='DIR', help='SMPL-X model root (default: data/GRAB/smplx_models)')
    omomo = ap.add_argument_group("OMOMO inputs")
    omomo.add_argument('--omomo_split', choices=('train', 'test'), default='train', help='Source split (default: train)')
    omomo.add_argument('--omomo_intermimic_root', default=str(DEFAULT_INTERMIMIC_ROOT), metavar='DIR', help='Matching InterMimic tracks (default: data/OMOMO/intermimic)')
    omomo.add_argument('--omomo_record_npz', metavar='FILE', help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.decouple_in is not None and not args.refine_only:
        ap.error('--decouple_in requires --refine_only')
    if args.dataset == 'lafan1' and (args.decouple_only or args.refine_only or args.decouple_in is not None):
        ap.error('LAFAN1 requires the complete pipeline; stage options are not supported')
    if args.omomo_record_npz is not None and args.dataset != 'omomo':
        ap.error('--omomo_record_npz requires --dataset omomo')
    run(
        args.seq,
        str(SOURCE_ROOTS[args.dataset]) if args.root is None else args.root,
        DEFAULT_G1_DEXTEROUS_URDF if args.urdf is None else args.urdf,
        dataset=args.dataset,
        output_root=args.output_root,
        refine_only=args.refine_only,
        decouple_in=args.decouple_in,
        decouple_only=args.decouple_only,
        omomo_split=args.omomo_split,
        omomo_record_npz=args.omomo_record_npz,
        omomo_intermimic_root=args.omomo_intermimic_root,
        grab_model_path=args.grab_model_path,
    )


if __name__ == '__main__':
    main()
