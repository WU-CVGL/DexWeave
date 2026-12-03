"""OMOMO source-data loading and InterMimic scene reconstruction."""

import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as SciRot

from motion.scene_reconstruction import (
    OMNIRETARGET_DIRECT_SCALING_CONTRACT,
    reconstruct_scene_with_omniretarget_scaling,
    reconstruct_scene_with_group_similarity_scaling,
)
from motion.source_motion import continuous_single_toe_heading_rad
from utils.dataset_paths import SOURCE_ROOTS


DEFAULT_OMOMO_ROOT = SOURCE_ROOTS["omomo"]
DEFAULT_INTERMIMIC_ROOT = DEFAULT_OMOMO_ROOT / "intermimic"
OMOMO_G1_TARGET_HEIGHT_M = 1.32
OMOMO_SCENE_RECONSTRUCTION_CONTRACT = (
    OMNIRETARGET_DIRECT_SCALING_CONTRACT
)
INTERMIMIC_TENSOR_DIM = 591
INTERMIMIC_UNSUPPORTED_OBJECTS = frozenset(("mop", "vacuum"))
INTERMIMIC_BODY_POSITION_SLICE = slice(162, 318)
INTERMIMIC_OBJECT_POSITION_SLICE = slice(318, 321)
INTERMIMIC_OBJECT_QUATERNION_SLICE = slice(321, 325)
INTERMIMIC_BODY_CONTACT_SLICE = slice(331, 383)
INTERMIMIC_BODY_QUATERNION_SLICE = slice(383, 591)
OMOMO_SUBJECT_HEIGHT_M = {
    "sub1": 1.6637051,
    "sub2": 1.8438001,
    "sub3": 1.9411048,
    "sub4": 1.7904495,
    "sub5": 1.8171062,
    "sub6": 1.7621962,
    "sub7": 1.8078182,
    "sub8": 1.8449197,
    "sub9": 1.7532310,
    "sub10": 1.6509807,
    "sub11": 1.7666422,
    "sub12": 1.8030452,
    "sub13": 1.8110343,
    "sub14": 1.8263087,
    "sub15": 1.6846002,
    "sub16": 1.7229546,
    "sub17": 1.7366357,
}


def omniretarget_height_scale(
    sequence_name: str,
    *,
    target_robot_height_m: float = OMOMO_G1_TARGET_HEIGHT_M,
) -> float:
    """Return the exact scale produced by OmniRetarget's float32 height table."""
    subject = str(sequence_name).strip().split("_", 1)[0]
    if subject not in OMOMO_SUBJECT_HEIGHT_M:
        raise KeyError(f"Missing official OMOMO subject height for {subject!r}")
    target_height = float(target_robot_height_m)
    source_height = float(OMOMO_SUBJECT_HEIGHT_M[subject])
    if not np.isfinite(target_height) or target_height <= 0.0 or not np.isfinite(source_height) or source_height <= 0.0:
        raise ValueError("OMOMO source and target heights must be positive")
    return float(target_height / np.float32(source_height))

INTERMIMIC_SMPLH_JOINT_NAMES = (
    "Pelvis",
    "L_Hip",
    "L_Knee",
    "L_Ankle",
    "L_Toe",
    "R_Hip",
    "R_Knee",
    "R_Ankle",
    "R_Toe",
    "Torso",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "L_Thorax",
    "L_Shoulder",
    "L_Elbow",
    "L_Wrist",
    "L_Index1",
    "L_Index2",
    "L_Index3",
    "L_Middle1",
    "L_Middle2",
    "L_Middle3",
    "L_Pinky1",
    "L_Pinky2",
    "L_Pinky3",
    "L_Ring1",
    "L_Ring2",
    "L_Ring3",
    "L_Thumb1",
    "L_Thumb2",
    "L_Thumb3",
    "R_Thorax",
    "R_Shoulder",
    "R_Elbow",
    "R_Wrist",
    "R_Index1",
    "R_Index2",
    "R_Index3",
    "R_Middle1",
    "R_Middle2",
    "R_Middle3",
    "R_Pinky1",
    "R_Pinky2",
    "R_Pinky3",
    "R_Ring1",
    "R_Ring2",
    "R_Ring3",
    "R_Thumb1",
    "R_Thumb2",
    "R_Thumb3",
)
INTERMIMIC_BODY_TO_OMOMO_24 = {
    0: 0,
    1: 1,
    2: 4,
    3: 7,
    4: 10,
    5: 2,
    6: 5,
    7: 8,
    8: 11,
    9: 3,
    10: 6,
    11: 9,
    12: 12,
    13: 15,
    14: 13,
    15: 16,
    16: 18,
    17: 20,
    33: 14,
    34: 17,
    35: 19,
    36: 21,
}

INTERMIMIC_BODY_CONTACT_GROUP_JOINTS = {
    "pelvis": (0,),
    "l_thigh": (1,),
    "l_shank": (2,),
    "l_foot": (3, 4),
    "r_thigh": (5,),
    "r_shank": (6,),
    "r_foot": (7, 8),
    "torso": (9, 10, 11),
    "head": (12, 13),
}
INTERMIMIC_BODY_CONTACT_SOURCE = (
    "intermimic_positive_joint_contact_labels_331_383"
)

INTERMIMIC_FINGER_JOINTS = {
    "l": {
        "thumb": (30, 31, 32),
        "index": (18, 19, 20),
        "middle": (21, 22, 23),
        "ring": (27, 28, 29),
        "pinky": (24, 25, 26),
    },
    "r": {
        "thumb": (49, 50, 51),
        "index": (37, 38, 39),
        "middle": (40, 41, 42),
        "ring": (46, 47, 48),
        "pinky": (43, 44, 45),
    },
}

INTERMIMIC_HAND_SOURCE = (
    "intermimic_smplh_joint_centers_body_rotations_and_distal_capsule_fingertips"
)
INTERMIMIC_HAND_SHAPE_CONTRACT = (
    "smplh_j1_j2_j3_joint_centers_are_wrist_local_shape_observations_not_robot_chain"
)
INTERMIMIC_FINGERTIP_CONTRACT = (
    "j3_body_pose_times_official_intermimic_smplx_distal_capsule_surface_offset"
)
INTERMIMIC_PALM_FRAME_SOURCE = (
    "wrist_and_thumb_index_middle_ring_pinky_proximal_joints"
)
INTERMIMIC_PALM_FRAME_AXES = (
    "x=palm_normal,y=wrist_to_mcp_centroid,z=across_hand"
)
INTERMIMIC_WRIST_JOINTS = {
    "l": 17,
    "r": 36,
}
INTERMIMIC_FINGERTIP_OFFSETS_M = {
    "l": {
        "thumb": np.asarray([0.008378003, 0.028890900, -0.007666625], dtype=float),
        "index": np.asarray([-0.000152379, 0.010433220, -0.021423577], dtype=float),
        "middle": np.asarray([-0.000147211, 0.009060547, -0.022748579], dtype=float),
        "ring": np.asarray([0.002534756, 0.006968248, -0.022903480], dtype=float),
        "pinky": np.asarray([0.001481575, 0.006664785, -0.018069689], dtype=float),
    },
    "r": {
        "thumb": np.asarray([0.008834810, -0.025752446, -0.008082827], dtype=float),
        "index": np.asarray([-0.000156964, -0.006122852, -0.021950875], dtype=float),
        "middle": np.asarray([-0.000149744, -0.004793347, -0.023067757], dtype=float),
        "ring": np.asarray([0.002558777, -0.002705833, -0.023123107], dtype=float),
        "pinky": np.asarray([0.001511237, -0.002368260, -0.018440458], dtype=float),
    },
}

INTERMIMIC_ALIGNMENT_MAX_ROTATION_ERROR_DEG = 0.05
INTERMIMIC_ALIGNMENT_MAX_BODY_ERROR_M = 0.03


SMPLH_24_PARENTS = np.asarray(
    [
        -1,
        0,
        0,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        9,
        9,
        12,
        13,
        14,
        16,
        17,
        18,
        19,
        20,
        21,
    ],
    dtype=np.int64,
)

OMOMO_BODY_JOINTS = {
    "pelvis": 0,
    "l_hip": 1,
    "r_hip": 2,
    "spine1": 3,
    "l_knee": 4,
    "r_knee": 5,
    "spine2": 6,
    "l_ankle": 7,
    "r_ankle": 8,
    "spine3": 9,
    "l_toe": 10,
    "r_toe": 11,
    "head": 15,
    "l_shoulder": 16,
    "r_shoulder": 17,
    "l_elbow": 18,
    "r_elbow": 19,
    "l_wrist": 20,
    "r_wrist": 21,
}


def intermimic_body_contact_group_weights(
    contact_labels_52: np.ndarray,
) -> dict[str, np.ndarray]:
    labels = np.asarray(contact_labels_52)
    if labels.ndim != 2 or labels.shape[1] != len(INTERMIMIC_SMPLH_JOINT_NAMES):
        raise ValueError(
            "InterMimic contact labels must have shape (T, 52), "
            f"got {labels.shape}"
        )
    positive = labels > 0
    return {
        group: np.max(
            positive[:, np.asarray(joint_indices, dtype=int)],
            axis=1,
        ).astype(float)
        for group, joint_indices in INTERMIMIC_BODY_CONTACT_GROUP_JOINTS.items()
    }


def _pose_sequence(positions: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    positions = np.asarray(positions, dtype=float)
    rotations = np.asarray(rotations, dtype=float)
    out = np.repeat(np.eye(4, dtype=float)[None], positions.shape[0], axis=0)
    out[:, :3, :3] = rotations
    out[:, :3, 3] = positions
    return out


def _axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    arr = np.asarray(axis_angle, dtype=float)
    return SciRot.from_rotvec(arr.reshape(-1, 3)).as_matrix().reshape(*arr.shape[:-1], 3, 3)


def _fk_24(record: dict) -> tuple[np.ndarray, np.ndarray]:
    trans = np.asarray(record["trans"], dtype=float)
    root_orient = np.asarray(record["root_orient"], dtype=float)
    pose_body = np.asarray(record["pose_body"], dtype=float).reshape(trans.shape[0], 21, 3)
    rest_offsets = np.asarray(record["rest_offsets"], dtype=float)
    trans2joint = np.asarray(record["trans2joint"], dtype=float).reshape(3)
    if rest_offsets.shape != (24, 3):
        raise ValueError(f"OMOMO rest_offsets must have shape (24, 3), got {rest_offsets.shape}")

    local_rot = np.concatenate(
        [_axis_angle_to_matrix(root_orient)[:, None], _axis_angle_to_matrix(pose_body)],
        axis=1,
    )
    local_pos = np.repeat(rest_offsets[None], trans.shape[0], axis=0)
    local_pos[:, 0, :] = trans - trans2joint[None]

    global_pos = np.zeros((trans.shape[0], 24, 3), dtype=float)
    global_rot = np.zeros((trans.shape[0], 22, 3, 3), dtype=float)
    global_pos[:, 0, :] = local_pos[:, 0, :]
    global_rot[:, 0, :, :] = local_rot[:, 0, :, :]
    for joint_idx in range(1, len(SMPLH_24_PARENTS)):
        parent_idx = int(SMPLH_24_PARENTS[joint_idx])
        parent_rot = global_rot[:, parent_idx, :, :]
        global_pos[:, joint_idx, :] = (
            np.einsum("tij,tj->ti", parent_rot, local_pos[:, joint_idx, :])
            + global_pos[:, parent_idx, :]
        )
        if joint_idx < global_rot.shape[1]:
            global_rot[:, joint_idx, :, :] = np.einsum(
                "tij,tjk->tik",
                parent_rot,
                local_rot[:, joint_idx, :, :],
            )
    return global_pos, global_rot


def load_intermimic_tensor(path: str | os.PathLike[str]) -> np.ndarray:
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"InterMimic OMOMO tensor not found: {source_path}")
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PyTorch is required to read InterMimic OMOMO .pt tensors"
        ) from exc
    try:
        value = torch.load(
            source_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        value = torch.load(source_path, map_location="cpu")
    if not torch.is_tensor(value):
        raise TypeError(
            f"InterMimic OMOMO file must contain one tensor, got {type(value).__name__}"
        )
    array = value.detach().cpu().numpy()
    if array.ndim != 2 or array.shape[1] != INTERMIMIC_TENSOR_DIM:
        raise ValueError(
            "InterMimic OMOMO tensor must have the official shape "
            f"(T, {INTERMIMIC_TENSOR_DIM}), "
            f"got {array.shape}"
        )
    if array.shape[0] <= 0 or not np.all(np.isfinite(array)):
        raise ValueError("InterMimic OMOMO tensor is empty or non-finite")
    return np.asarray(array, dtype=float)


def resolve_intermimic_path(
    intermimic_root: str | os.PathLike[str],
    seq: str,
) -> Path:
    path = Path(intermimic_root) / f"{seq}.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"InterMimic 52-joint source is required for OMOMO: {path}"
        )
    return path


def _mean_rotation(rotations: np.ndarray) -> np.ndarray:
    rotations = np.asarray(rotations, dtype=float)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"rotation sequence must have shape (T, 3, 3), got {rotations.shape}")
    return SciRot.from_matrix(rotations).mean().as_matrix()


def _align_intermimic_to_record(
    record: dict,
    intermimic_data: np.ndarray,
    record_body_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    frame_count = int(record_body_pos.shape[0])
    if intermimic_data.shape[0] != frame_count:
        raise ValueError(
            "OMOMO .p and InterMimic .pt frame counts differ: "
            f"p={frame_count}, pt={intermimic_data.shape[0]}"
        )

    joints_pt = np.asarray(
        intermimic_data[:, INTERMIMIC_BODY_POSITION_SLICE],
        dtype=float,
    ).reshape(frame_count, 52, 3)
    object_pos_pt = np.asarray(
        intermimic_data[:, INTERMIMIC_OBJECT_POSITION_SLICE],
        dtype=float,
    )
    object_quat_pt = np.asarray(
        intermimic_data[:, INTERMIMIC_OBJECT_QUATERNION_SLICE],
        dtype=float,
    )
    quat_norm = np.linalg.norm(object_quat_pt, axis=1)
    if np.any(quat_norm <= 1e-8):
        raise ValueError("InterMimic object quaternion contains a zero norm")
    object_quat_pt = object_quat_pt / quat_norm[:, None]
    object_rot_pt = SciRot.from_quat(object_quat_pt).as_matrix()

    object_rot_record = np.asarray(record["obj_rot"], dtype=float)
    object_com_record = np.asarray(record["obj_com_pos"], dtype=float).reshape(
        frame_count,
        3,
    )
    if object_rot_record.shape != (frame_count, 3, 3):
        raise ValueError(
            "OMOMO obj_rot must have shape "
            f"({frame_count}, 3, 3), got {object_rot_record.shape}"
        )
    world_rotations = np.einsum(
        "tij,tkj->tik",
        object_rot_record,
        object_rot_pt,
    )
    rotation = _mean_rotation(world_rotations)
    rotation_residual_deg = np.degrees(
        SciRot.from_matrix(
            np.einsum("ij,tjk->tik", rotation.T, world_rotations)
        ).magnitude()
    )
    max_rotation_error_deg = float(np.max(rotation_residual_deg))
    if max_rotation_error_deg > INTERMIMIC_ALIGNMENT_MAX_ROTATION_ERROR_DEG:
        raise ValueError(
            "InterMimic/p object rotations do not define one sequence-level "
            f"world transform: max_error={max_rotation_error_deg:.6f} deg"
        )

    rotated_object_pos = np.einsum(
        "ij,tj->ti",
        rotation,
        object_pos_pt,
    )
    translation = np.mean(
        object_com_record - rotated_object_pos,
        axis=0,
    )
    aligned_object_pos = rotated_object_pos + translation[None]
    object_error = np.linalg.norm(
        aligned_object_pos - object_com_record,
        axis=1,
    )
    max_object_error_m = float(np.max(object_error))

    joints_record = (
        np.einsum("ij,tkj->tki", rotation, joints_pt)
        + translation[None, None, :]
    )
    pt_indices = np.asarray(
        tuple(INTERMIMIC_BODY_TO_OMOMO_24),
        dtype=int,
    )
    record_indices = np.asarray(
        tuple(INTERMIMIC_BODY_TO_OMOMO_24.values()),
        dtype=int,
    )
    body_error = np.linalg.norm(
        joints_record[:, pt_indices]
        - np.asarray(record_body_pos, dtype=float)[:, record_indices],
        axis=2,
    )
    max_body_error_m = float(np.max(body_error))
    if max_body_error_m > INTERMIMIC_ALIGNMENT_MAX_BODY_ERROR_M:
        raise ValueError(
            "InterMimic 52-joint body does not match the OMOMO .p motion "
            f"after world alignment: max_error={max_body_error_m:.6f} m"
        )

    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    body_quat_pt = np.asarray(
        intermimic_data[:, INTERMIMIC_BODY_QUATERNION_SLICE],
        dtype=float,
    ).reshape(frame_count, 52, 4)
    body_quat_norm = np.linalg.norm(body_quat_pt, axis=2)
    if np.any(body_quat_norm <= 1e-8):
        raise ValueError("InterMimic body quaternion contains a zero norm")
    body_rot_pt = SciRot.from_quat(
        (body_quat_pt / body_quat_norm[:, :, None]).reshape(-1, 4)
    ).as_matrix().reshape(frame_count, 52, 3, 3)
    body_rot_record = np.einsum(
        "ij,tkjl->tkil",
        rotation,
        body_rot_pt,
    )
    return joints_record, body_rot_record, {
        "transform": transform,
        "max_rotation_error_deg": max_rotation_error_deg,
        "max_object_error_m": max_object_error_m,
        "max_body_error_m": max_body_error_m,
        "mean_body_error_m": float(np.mean(body_error)),
    }

def _point_pose_sequence(
    points: np.ndarray,
    reference_rotations: np.ndarray | None = None,
) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    frame_count = int(points.shape[0])
    rotations = (
        np.repeat(np.eye(3, dtype=float)[None], frame_count, axis=0)
        if reference_rotations is None
        else np.asarray(reference_rotations, dtype=float)
    )
    return _pose_sequence(points, rotations)


def _normalize_vector_sequence(
    vectors: np.ndarray,
    *,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(vectors, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"{label} must have shape (T, 3), got {values.shape}")
    norms = np.linalg.norm(values, axis=1)
    invalid = np.flatnonzero((~np.isfinite(norms)) | (norms <= 1e-8))
    if invalid.size:
        raise ValueError(
            f"Cannot infer InterMimic palm frame: degenerate {label} at "
            f"frame {int(invalid[0])}"
        )
    return values / norms[:, None], norms


def _infer_palm_pose_sequences(
    joints_52: np.ndarray,
    side: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    side_key = str(side).strip().lower()
    if side_key not in INTERMIMIC_WRIST_JOINTS:
        raise ValueError(f"Unknown hand side: {side!r}")
    joints = np.asarray(joints_52, dtype=float)
    if joints.ndim != 3 or joints.shape[1:] != (52, 3):
        raise ValueError(f"InterMimic joints must have shape (T, 52, 3), got {joints.shape}")

    finger_indices = INTERMIMIC_FINGER_JOINTS[side_key]
    wrist = joints[:, INTERMIMIC_WRIST_JOINTS[side_key]]
    proximal = {
        finger: joints[:, indices[0]]
        for finger, indices in finger_indices.items()
    }
    knuckle_centroid = np.mean(
        np.stack(
            [
                proximal["index"],
                proximal["middle"],
                proximal["ring"],
                proximal["pinky"],
            ],
            axis=1,
        ),
        axis=1,
    )
    forward, forward_span = _normalize_vector_sequence(
        knuckle_centroid - wrist,
        label=f"{side_key} palm forward span",
    )

    index_to_pinky = proximal["index"] - proximal["pinky"]
    thumb_side_score = np.einsum(
        "ti,ti->t",
        proximal["thumb"] - wrist,
        index_to_pinky,
    )
    invalid_thumb_side = np.flatnonzero(
        (~np.isfinite(thumb_side_score)) | (thumb_side_score <= 1e-10)
    )
    if invalid_thumb_side.size:
        raise ValueError(
            "Cannot infer InterMimic palm frame: proximal index/pinky order "
            f"does not identify the {side_key} thumb side at frame "
            f"{int(invalid_thumb_side[0])}"
        )

    lateral = index_to_pinky.copy()
    if side_key == "r":
        lateral = -lateral
    lateral = lateral - np.einsum("ti,ti->t", lateral, forward)[:, None] * forward
    lateral, lateral_span = _normalize_vector_sequence(
        lateral,
        label=f"{side_key} palm lateral span",
    )
    normal, _ = _normalize_vector_sequence(
        np.cross(forward, lateral),
        label=f"{side_key} palm normal",
    )
    rotations = np.stack([normal, forward, lateral], axis=2)
    determinants = np.linalg.det(rotations)
    if not np.allclose(determinants, 1.0, atol=1e-10, rtol=0.0):
        raise ValueError(
            f"Inferred InterMimic {side_key} palm frames are not proper rotations"
        )

    forward_depth = np.einsum(
        "ti,ti->t",
        knuckle_centroid - wrist,
        forward,
    )
    palm_plane_point = (
        knuckle_centroid
        - np.einsum(
            "ti,ti->t",
            knuckle_centroid - wrist,
            normal,
        )[:, None]
        * normal
    )
    palm_center = palm_plane_point - 0.5 * forward_depth[:, None] * forward

    if rotations.shape[0] > 1:
        relative = np.einsum(
            "tji,tjk->tik",
            rotations[:-1],
            rotations[1:],
        )
        max_step_deg = float(
            np.max(np.degrees(SciRot.from_matrix(relative).magnitude()))
        )
    else:
        max_step_deg = 0.0
    report = {
        "min_forward_span_m": float(np.min(forward_span)),
        "min_lateral_span_m": float(np.min(lateral_span)),
        "max_step_deg": max_step_deg,
    }
    return (
        _pose_sequence(wrist, rotations),
        _pose_sequence(palm_center, rotations),
        report,
    )


def _object_name(seq_name: str) -> str:
    parts = str(seq_name).split("_")
    if len(parts) >= 3 and parts[0].startswith("sub"):
        return "_".join(parts[1:-1])
    return ""


def omomo_sequence_object_name(seq_name: str) -> str:
    object_name = _object_name(seq_name)
    if not object_name:
        raise ValueError(f"Cannot parse object name from OMOMO sequence {seq_name!r}")
    return object_name


def resolve_object_mesh_path(
    data_root: str,
    object_name: str,
    override: str | None = None,
) -> str | None:
    if override:
        return os.path.abspath(override)
    name = str(object_name or "").strip()
    if not name:
        return None
    candidates = (
        os.path.join(data_root, "captured_objects", f"{name}_cleaned_simplified.obj"),
        os.path.join(data_root, "captured_objects", f"{name}.obj"),
        os.path.join(data_root, "rest_object_sdf_256_npy_files", f"{name}_cleaned_simplified.obj.obj"),
        os.path.join(data_root, "rest_object_sdf_256_npy_files", f"{name}.obj"),
    )
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    return None


def object_geometry_parts(
    data_root: str,
    sequence_data: dict,
    *,
    geometry_space: str = "physical",
) -> tuple[dict, ...]:
    object_name = str(sequence_data.get("object_name", "")).strip()
    if not object_name:
        raise ValueError("OMOMO sequence is missing object_name")
    scale_space = str(geometry_space).strip().lower()
    if scale_space not in ("physical", "demo"):
        raise ValueError(
            "OMOMO object geometry_space must be physical or demo"
        )

    articulated = sequence_data.get("obj_bottom_T", None) is not None
    if articulated:
        specs = (
            (f"{object_name}_top", "top", "obj_T", "obj_scale", "obj_demo_scale"),
            (f"{object_name}_bottom", "bottom", "obj_bottom_T", "obj_bottom_scale", "obj_bottom_demo_scale"),
        )
    else:
        specs = ((object_name, None, "obj_T", "obj_scale", "obj_demo_scale"),)

    frame_count = int(len(sequence_data.get("pelvis_T", [])))
    parts = []
    for part_name, suffix, pose_key, physical_scale_key, demo_scale_key in specs:
        scale_key = (
            physical_scale_key
            if scale_space == "physical"
            else demo_scale_key
        )
        filename = (
            f"{object_name}_cleaned_simplified.obj"
            if suffix is None
            else f"{object_name}_cleaned_simplified_{suffix}.obj"
        )
        mesh_path = os.path.abspath(os.path.join(data_root, "captured_objects", filename))
        if not os.path.isfile(mesh_path):
            raise FileNotFoundError(
                f"OMOMO object mesh part not found: object={object_name!r}, path={mesh_path}"
            )

        poses = np.asarray(sequence_data.get(pose_key, None), dtype=float)
        scales = np.asarray(sequence_data.get(scale_key, None), dtype=float).reshape(-1)
        if poses.shape != (frame_count, 4, 4):
            raise ValueError(
                f"OMOMO {pose_key} must have shape ({frame_count}, 4, 4), got {poses.shape}"
            )
        if scales.shape != (frame_count,):
            raise ValueError(
                f"OMOMO {scale_key} must have shape ({frame_count},), got {scales.shape}"
            )
        if not np.all(np.isfinite(poses)):
            raise ValueError(f"OMOMO {pose_key} contains non-finite values")
        if not np.all(np.isfinite(scales)) or np.any(scales < 0.0):
            raise ValueError(f"OMOMO {scale_key} must be finite and non-negative")
        valid = scales > 0.0
        if not np.any(valid):
            raise ValueError(f"OMOMO {scale_key} contains no valid object geometry frames")
        parts.append(
            {
                "name": part_name,
                "mesh_path": mesh_path,
                "poses": poses.copy(),
                "scales": scales.copy(),
                "valid": valid,
                "geometry_space": scale_space,
            }
        )
    return tuple(parts)


def sequence_data_from_record(
    record: dict,
    intermimic_path: str | os.PathLike[str],
    source_fps: float = 30.0,
) -> dict:
    record_global_pos, global_rot = _fk_24(record)
    intermimic_data = load_intermimic_tensor(intermimic_path)
    joints_52, body_rotations_52, alignment_report = _align_intermimic_to_record(
        record,
        intermimic_data,
        record_global_pos,
    )
    contact_labels_52 = np.asarray(
        intermimic_data[:, INTERMIMIC_BODY_CONTACT_SLICE] > 0.0,
        dtype=bool,
    )
    body_contact_group_weights = intermimic_body_contact_group_weights(
        contact_labels_52
    )
    aligned_body_pos = np.asarray(record_global_pos, dtype=float).copy()
    for intermimic_idx, record_idx in INTERMIMIC_BODY_TO_OMOMO_24.items():
        aligned_body_pos[:, record_idx] = joints_52[:, intermimic_idx]
    l_foot_heading_rad = continuous_single_toe_heading_rad(
        aligned_body_pos[:, OMOMO_BODY_JOINTS["l_ankle"], :],
        aligned_body_pos[:, OMOMO_BODY_JOINTS["l_toe"], :],
    )
    r_foot_heading_rad = continuous_single_toe_heading_rad(
        aligned_body_pos[:, OMOMO_BODY_JOINTS["r_ankle"], :],
        aligned_body_pos[:, OMOMO_BODY_JOINTS["r_toe"], :],
    )

    def mat(joint_key: str) -> np.ndarray:
        idx = OMOMO_BODY_JOINTS[joint_key]
        return _pose_sequence(
            aligned_body_pos[:, idx, :],
            global_rot[:, idx, :, :],
        )

    wrist_poses: dict[str, np.ndarray] = {}
    palm_poses: dict[str, np.ndarray] = {}
    palm_reports: dict[str, dict] = {}
    for side in ("l", "r"):
        wrist_poses[side], palm_poses[side], palm_reports[side] = _infer_palm_pose_sequences(joints_52, side)
    wrist_rotations = {
        side: wrist_poses[side][:, :3, :3]
        for side in ("l", "r")
    }
    hand_shape_joints: dict[
        str,
        dict[str, dict[str, np.ndarray]],
    ] = {
        "l": {},
        "r": {},
    }
    fingertip_poses: dict[str, dict[str, np.ndarray]] = {
        "l": {},
        "r": {},
    }
    for side in ("l", "r"):
        for finger, joint_indices in INTERMIMIC_FINGER_JOINTS[side].items():
            hand_shape_joints[side][finger] = {
                f"j{joint_offset + 1}": _point_pose_sequence(
                    joints_52[:, joint_idx],
                    wrist_rotations[side],
                )
                for joint_offset, joint_idx in enumerate(joint_indices)
            }
            distal_idx = int(joint_indices[-1])
            distal_rotation = body_rotations_52[:, distal_idx]
            fingertip_poses[side][finger] = _pose_sequence(
                joints_52[:, distal_idx]
                + np.einsum(
                    "tij,j->ti",
                    distal_rotation,
                    INTERMIMIC_FINGERTIP_OFFSETS_M[side][finger],
                ),
                distal_rotation,
            )

    obj_rot = np.asarray(record["obj_rot"], dtype=float)
    obj_trans = np.asarray(record["obj_trans"], dtype=float).reshape(obj_rot.shape[0], 3)
    obj_com_pos = np.asarray(record["obj_com_pos"], dtype=float).reshape(
        obj_rot.shape[0],
        3,
    )
    obj_T = _pose_sequence(obj_trans, obj_rot)

    out = {
        "dt": 1.0 / float(source_fps),
        "unit_scale": 1.0,
        "world_offset": np.zeros(3, dtype=float),
        "source_dataset": "OMOMO",
        "source_seq_name": str(record["seq_name"]),
        "source_path": os.path.abspath(str(intermimic_path)),
        "intermimic_joint_names": np.asarray(
            INTERMIMIC_SMPLH_JOINT_NAMES,
            dtype=str,
        ),
        "intermimic_joints_52": joints_52,
        "intermimic_contact_labels_52": contact_labels_52,
        "intermimic_body_contact_group_weights": body_contact_group_weights,
        "intermimic_body_contact_source": INTERMIMIC_BODY_CONTACT_SOURCE,
        "intermimic_alignment_transform": np.asarray(
            alignment_report["transform"],
            dtype=float,
        ),
        "intermimic_alignment_max_rotation_error_deg": float(
            alignment_report["max_rotation_error_deg"]
        ),
        "intermimic_alignment_max_object_error_m": float(
            alignment_report["max_object_error_m"]
        ),
        "intermimic_alignment_max_body_error_m": float(
            alignment_report["max_body_error_m"]
        ),
        "intermimic_alignment_mean_body_error_m": float(
            alignment_report["mean_body_error_m"]
        ),
        "object_name": _object_name(str(record["seq_name"])),
        "obj_name": _object_name(str(record["seq_name"])),
        "obj_scale": np.asarray(record["obj_scale"], dtype=float).copy(),
        "obj_com_pos": obj_com_pos.copy(),
        "pelvis_T": mat("pelvis"),
        "torso_T": mat("spine3"),
        "head_T": mat("head"),
        "l_foot_T": mat("l_ankle"),
        "r_foot_T": mat("r_ankle"),
        "l_toe_base_T": mat("l_toe"),
        "r_toe_base_T": mat("r_toe"),
        "l_toe_tip_T": None,
        "r_toe_tip_T": None,
        "l_foot_heading_rad": l_foot_heading_rad,
        "r_foot_heading_rad": r_foot_heading_rad,
        "l_wrist_T": wrist_poses["l"],
        "r_wrist_T": wrist_poses["r"],
        "l_palm_T": palm_poses["l"],
        "r_palm_T": palm_poses["r"],
        "l_shoulder_T": mat("l_shoulder"),
        "r_shoulder_T": mat("r_shoulder"),
        "l_elbow_T": mat("l_elbow"),
        "r_elbow_T": mat("r_elbow"),
        "l_hip_T": mat("l_hip"),
        "r_hip_T": mat("r_hip"),
        "l_knee_T": mat("l_knee"),
        "r_knee_T": mat("r_knee"),
        "obj_T": obj_T,
        "l_tips": fingertip_poses["l"],
        "r_tips": fingertip_poses["r"],
        "l_hand_shape_joints": hand_shape_joints["l"],
        "r_hand_shape_joints": hand_shape_joints["r"],
        "hand_source": INTERMIMIC_HAND_SOURCE,
        "intermimic_hand_shape_contract": (
            INTERMIMIC_HAND_SHAPE_CONTRACT
        ),
        "intermimic_fingertip_contract": (
            INTERMIMIC_FINGERTIP_CONTRACT
        ),
        "intermimic_palm_frame_source": INTERMIMIC_PALM_FRAME_SOURCE,
        "intermimic_palm_frame_axes": INTERMIMIC_PALM_FRAME_AXES,
    }
    for side in ("l", "r"):
        for metric_name, metric_value in palm_reports[side].items():
            out[f"intermimic_{side}_palm_{metric_name}"] = float(metric_value)
    bottom_keys = (
        "obj_bottom_scale",
        "obj_bottom_trans",
        "obj_bottom_rot",
    )
    present_bottom_keys = tuple(key for key in bottom_keys if key in record)
    if present_bottom_keys:
        if len(present_bottom_keys) != len(bottom_keys):
            missing = sorted(set(bottom_keys) - set(present_bottom_keys))
            raise ValueError(f"OMOMO articulated object record is missing fields: {missing}")
        obj_bottom_rot = np.asarray(record["obj_bottom_rot"], dtype=float)
        obj_bottom_trans = np.asarray(record["obj_bottom_trans"], dtype=float).reshape(
            obj_bottom_rot.shape[0],
            3,
        )
        if obj_bottom_rot.shape[0] != aligned_body_pos.shape[0]:
            raise ValueError(
                "OMOMO articulated object frame count does not match the human sequence"
            )
        out["obj_bottom_T"] = _pose_sequence(
            obj_bottom_trans,
            obj_bottom_rot,
        )
        out["obj_bottom_scale"] = np.asarray(
            record["obj_bottom_scale"],
            dtype=float,
        ).copy()
    return out


def attach_object_scene_metadata(data_root: str, sequence_data: dict) -> dict:
    parts = object_geometry_parts(data_root, sequence_data)
    sequence_data["scene_object_names"] = [
        str(part["name"])
        for part in parts
    ]
    sequence_data["scene_object_mesh_paths"] = np.asarray(
        [str(part["mesh_path"]) for part in parts],
        dtype=object,
    )
    sequence_data["scene_object_T"] = np.stack(
        [np.asarray(part["poses"], dtype=float) for part in parts],
        axis=0,
    )
    sequence_data["scene_object_scale"] = np.stack(
        [np.asarray(part["scales"], dtype=float) for part in parts],
        axis=0,
    )
    sequence_data["scene_object_demo_scale"] = np.asarray(sequence_data["scene_object_scale"], dtype=float).copy()
    sequence_data["scene_object_active"] = np.stack(
        [np.asarray(part["valid"], dtype=bool) for part in parts],
        axis=0,
    )
    sequence_data["scene_object_auto_unit_scale"] = np.zeros(
        (len(parts),),
        dtype=bool,
    )
    sequence_data["object_mesh_path"] = str(parts[0]["mesh_path"])
    sequence_data["object_mesh_auto_unit_scale"] = False
    sequence_data["obj_demo_scale"] = np.asarray(sequence_data["obj_scale"], dtype=float).copy()
    return sequence_data


def reconstruct_scene_for_robot(
    sequence_data: dict,
    *,
    target_robot_height_m: float,
) -> dict:
    """Apply the shared OmniRetarget direct-scaling reconstruction to OMOMO."""
    if str(sequence_data.get("source_dataset", "")).strip().upper() != "OMOMO":
        raise ValueError("OMOMO scene reconstruction only accepts OMOMO data")
    sequence_name = str(sequence_data.get("source_seq_name", "")).strip()
    subject = sequence_name.split("_", 1)[0]
    target_height = float(target_robot_height_m)
    scale = omniretarget_height_scale(sequence_name, target_robot_height_m=target_height)
    source_height = float(OMOMO_SUBJECT_HEIGHT_M[subject])
    result = reconstruct_scene_with_omniretarget_scaling(
        sequence_data,
        scene_scale=scale,
    )
    result["omomo_source_subject"] = subject
    result["omomo_source_height_m"] = float(source_height)
    result["omomo_target_robot_height_m"] = float(target_height)
    result["omomo_scene_scale_source"] = np.asarray(
        "official_subject_height_ratio",
    )
    return result


def reconstruct_shared_scene_for_robot(sequence_data: dict, *, target_robot_height_m: float) -> dict:
    """Use the same ground-anchor similarity as HUMOTO for DexWeave OMOMO."""
    if str(sequence_data["source_dataset"]).upper() != "OMOMO":
        raise ValueError("OMOMO scene reconstruction only accepts OMOMO data")
    subject = str(sequence_data["source_seq_name"]).split("_", 1)[0]
    scale = omniretarget_height_scale(str(sequence_data["source_seq_name"]), target_robot_height_m=target_robot_height_m)
    support_z = np.concatenate([np.asarray(sequence_data[key], dtype=float)[:, 2, 3] for key in ("l_toe_base_T", "r_toe_base_T", "l_toe_tip_T", "r_toe_tip_T") if sequence_data.get(key) is not None])
    if not support_z.size or not np.all(np.isfinite(support_z)):
        raise ValueError("OMOMO scene reconstruction requires finite toe tracks")
    anchor = np.array([0.0, 0.0, float(support_z.min())])
    result = reconstruct_scene_with_group_similarity_scaling(sequence_data, scene_scale=scale, scene_anchor=anchor)
    result.update(omomo_source_subject=subject, omomo_source_height_m=float(OMOMO_SUBJECT_HEIGHT_M[subject]), omomo_target_robot_height_m=float(target_robot_height_m), omomo_scene_scale_source=np.asarray("official_subject_height_ratio"), omomo_scene_scale_anchor=anchor)
    return result


def load_record(data_root: str, split: str, seq: str) -> tuple[int, dict]:
    path = Path(data_root) / f"{split}_diffusion_manip_seq_joints24.p"
    if not path.exists():
        raise FileNotFoundError(f"OMOMO sequence file not found: {path}")
    import joblib

    records = joblib.load(path)
    if str(seq).isdigit() and int(seq) in records:
        idx = int(seq)
        return idx, records[idx]
    for idx, record in records.items():
        if str(record.get("seq_name", "")) == str(seq):
            return int(idx), record
    raise KeyError(f"OMOMO sequence not found in {path}: {seq}")


def load_record_npz(path: str | os.PathLike[str]) -> tuple[int, dict]:
    record_path = Path(path)
    if not record_path.is_file():
        raise FileNotFoundError(f"OMOMO extracted record not found: {record_path}")
    with np.load(record_path, allow_pickle=True) as data:
        if "__record_idx__" not in data:
            raise KeyError(
                f"OMOMO extracted record is missing __record_idx__: {record_path}"
            )
        record = {
            key: data[key].copy()
            for key in data.files
            if key != "__record_idx__"
        }
        record_idx = int(np.asarray(data["__record_idx__"]).reshape(-1)[0])
    if "seq_name" in record:
        record["seq_name"] = str(
            np.asarray(record["seq_name"], dtype=object).reshape(-1)[0]
        )
    if "gender" in record:
        record["gender"] = np.asarray(record["gender"]).reshape(())
    return record_idx, record


def load_sequence(
    data_root: str,
    split: str,
    seq: str,
    intermimic_root: str | os.PathLike[str],
    source_fps: float = 30.0,
) -> tuple[int, dict]:
    record_idx, record = load_record(data_root, split, seq)
    intermimic_path = resolve_intermimic_path(intermimic_root, str(seq))
    sequence_data = sequence_data_from_record(
        record,
        intermimic_path=intermimic_path,
        source_fps=source_fps,
    )
    return record_idx, attach_object_scene_metadata(data_root, sequence_data)


def load_sequence_npz(
    path: str | os.PathLike[str],
    data_root: str,
    intermimic_root: str | os.PathLike[str],
    source_fps: float = 30.0,
) -> tuple[int, dict]:
    record_idx, record = load_record_npz(path)
    sequence_name = str(record.get("seq_name", "")).strip()
    if not sequence_name:
        raise ValueError("Extracted OMOMO record is missing seq_name")
    intermimic_path = resolve_intermimic_path(
        intermimic_root,
        sequence_name,
    )
    sequence_data = sequence_data_from_record(
        record,
        intermimic_path=intermimic_path,
        source_fps=source_fps,
    )
    return record_idx, attach_object_scene_metadata(data_root, sequence_data)


def build_pipeline_frame(sequence_data: dict, frame_idx: int) -> dict:
    def hand_shape_joints(
        side: str,
    ) -> dict[str, dict[str, np.ndarray]] | None:
        values = sequence_data.get(
            f"{side}_hand_shape_joints",
            None,
        )
        if not values:
            return None
        return {
            finger: {
                label: np.asarray(poses[frame_idx], dtype=float)
                for label, poses in observations.items()
            }
            for finger, observations in values.items()
        }

    return {
        "frame_index": int(frame_idx),
        "Pelvis_p": sequence_data["pelvis_T"][frame_idx, :3, 3],
        "Pelvis_T": sequence_data["pelvis_T"][frame_idx],
        "Torso_p": sequence_data["torso_T"][frame_idx, :3, 3],
        "Torso_T": sequence_data["torso_T"][frame_idx],
        "LeftFoot_p": sequence_data["l_foot_T"][frame_idx, :3, 3],
        "RightFoot_p": sequence_data["r_foot_T"][frame_idx, :3, 3],
        "LeftFoot_T": sequence_data["l_foot_T"][frame_idx],
        "RightFoot_T": sequence_data["r_foot_T"][frame_idx],
        "LeftToeBase_T": sequence_data["l_toe_base_T"][frame_idx],
        "RightToeBase_T": sequence_data["r_toe_base_T"][frame_idx],
        "L_ToeTip_T": None,
        "R_ToeTip_T": None,
        "LeftFootHeading_rad": float(
            sequence_data["l_foot_heading_rad"][frame_idx]
        ),
        "RightFootHeading_rad": float(
            sequence_data["r_foot_heading_rad"][frame_idx]
        ),
        "L_Shoulder_p": sequence_data["l_shoulder_T"][frame_idx, :3, 3],
        "R_Shoulder_p": sequence_data["r_shoulder_T"][frame_idx, :3, 3],
        "L_Elbow_p": sequence_data["l_elbow_T"][frame_idx, :3, 3],
        "R_Elbow_p": sequence_data["r_elbow_T"][frame_idx, :3, 3],
        "LeftHand_p": sequence_data["l_wrist_T"][frame_idx, :3, 3],
        "RightHand_p": sequence_data["r_wrist_T"][frame_idx, :3, 3],
        "LeftHand_T": sequence_data["l_wrist_T"][frame_idx],
        "RightHand_T": sequence_data["r_wrist_T"][frame_idx],
        "LeftPalm_T": sequence_data["l_palm_T"][frame_idx],
        "RightPalm_T": sequence_data["r_palm_T"][frame_idx],
        "L_Hip_p": sequence_data["l_hip_T"][frame_idx, :3, 3],
        "R_Hip_p": sequence_data["r_hip_T"][frame_idx, :3, 3],
        "L_Knee_p": sequence_data["l_knee_T"][frame_idx, :3, 3],
        "R_Knee_p": sequence_data["r_knee_T"][frame_idx, :3, 3],
        "l_hand_shape_joints": hand_shape_joints("l"),
        "r_hand_shape_joints": hand_shape_joints("r"),
        "l_fingers_tips": {
            finger: np.asarray(poses[frame_idx], dtype=float)
            for finger, poses in sequence_data["l_tips"].items()
        },
        "r_fingers_tips": {
            finger: np.asarray(poses[frame_idx], dtype=float)
            for finger, poses in sequence_data["r_tips"].items()
        },
        "obj_pose": sequence_data["obj_T"][frame_idx],
    }
