from __future__ import annotations

import copy

import numpy as np


OMNIRETARGET_DIRECT_SCALING_CONTRACT = "omniretarget_preprocess_motion_data"
GROUP_SIMILARITY_SCALING_CONTRACT = "omniretarget_shared_scene_similarity"
SCENE_RECONSTRUCTION_METADATA_KEYS = (
    "scene_reconstruction_applied",
    "scene_reconstruction_contract",
    "scene_scale",
    "scene_ground_z",
    "scene_xy_scale_origin",
    "scene_physical_object_scale_unchanged",
    "scene_demo_object_scale_factor",
    "scene_human_scaling",
    "scene_object_translation_scaling",
)

_HUMAN_POSE_KEYS = (
    "pelvis_T",
    "torso_T",
    "head_T",
    "l_foot_T",
    "r_foot_T",
    "l_toe_base_T",
    "r_toe_base_T",
    "l_toe_tip_T",
    "r_toe_tip_T",
    "l_shoulder_T",
    "r_shoulder_T",
    "l_elbow_T",
    "r_elbow_T",
    "l_wrist_T",
    "r_wrist_T",
    "l_palm_T",
    "r_palm_T",
    "l_hip_T",
    "r_hip_T",
    "l_knee_T",
    "r_knee_T",
)


def _pose_track(value, *, key: str, frame_count: int) -> np.ndarray:
    poses = np.asarray(value, dtype=float)
    if poses.shape != (frame_count, 4, 4):
        raise ValueError(
            f"{key} must have shape ({frame_count}, 4, 4), got {poses.shape}"
        )
    if not np.all(np.isfinite(poses)):
        raise ValueError(f"{key} contains non-finite values")
    return poses


def _sequence_ground_z(sequence_data: dict, frame_count: int) -> float:
    toe_tracks = []
    for key in ("l_toe_base_T", "r_toe_base_T"):
        value = sequence_data.get(key, None)
        if value is None:
            continue
        poses = _pose_track(value, key=key, frame_count=frame_count)
        toe_tracks.append(np.asarray(poses[:, 2, 3], dtype=float))
    if not toe_tracks:
        for key in ("l_foot_T", "r_foot_T"):
            value = sequence_data.get(key, None)
            if value is None:
                continue
            poses = _pose_track(value, key=key, frame_count=frame_count)
            toe_tracks.append(np.asarray(poses[:, 2, 3], dtype=float))
    if not toe_tracks:
        raise ValueError(
            "OmniRetarget scene reconstruction requires left/right toe or foot tracks"
        )
    ground_z = float(np.min(np.concatenate(toe_tracks, axis=0)))
    if not np.isfinite(ground_z):
        raise ValueError("OmniRetarget scene ground height is not finite")
    if ground_z >= 0.1:
        ground_z -= 0.1
    return ground_z


def _scaled_human_points(
    points: np.ndarray,
    *,
    scale: float,
    ground_z: float,
) -> np.ndarray:
    """Apply OmniRetarget's exact ground-normalize then global-scale transform."""
    source = np.asarray(points, dtype=float)
    if source.shape[-1] != 3:
        raise ValueError(
            f"human points must end in dimension 3, got {source.shape}"
        )
    if not np.all(np.isfinite(source)):
        raise ValueError("human points contain non-finite values")
    normalized = source.copy()
    normalized[..., 2] -= float(ground_z)
    return float(scale) * normalized


def _scaled_object_pose_track(
    poses: np.ndarray,
    *,
    scale: float,
    key: str,
    frame_count: int,
) -> np.ndarray:
    """Apply OmniRetarget's released object translation preprocessing."""
    source = _pose_track(poses, key=key, frame_count=frame_count)
    reconstructed = source.copy()
    reconstructed[:, :2, 3] = float(scale) * source[:, :2, 3]
    z0 = float(source[0, 2, 3])
    reconstructed[:, 2, 3] = (
        z0 + float(scale) * (source[:, 2, 3] - z0)
    )
    return reconstructed


def _scaled_group_points(points: np.ndarray, *, scale: float, anchor: np.ndarray) -> np.ndarray:
    source = np.asarray(points, dtype=float)
    anchor = np.asarray(anchor, dtype=float).reshape(3)
    if source.shape[-1] != 3 or not np.all(np.isfinite(source)) or not np.all(np.isfinite(anchor)):
        raise ValueError("group-similarity points and anchor must be finite 3D values")
    return anchor + float(scale) * (source - anchor)


def _scaled_group_pose_track(poses: np.ndarray, *, scale: float, anchor: np.ndarray, key: str, frame_count: int) -> np.ndarray:
    source = _pose_track(poses, key=key, frame_count=frame_count)
    reconstructed = source.copy()
    reconstructed[:, :3, 3] = _scaled_group_points(source[:, :3, 3], scale=scale, anchor=anchor)
    return reconstructed


def _scaled_nested_pose_tracks(value: dict, *, scale: float, anchor: np.ndarray, key: str, frame_count: int) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a nested pose dictionary")
    return {
        name: (
            _scaled_nested_pose_tracks(child, scale=scale, anchor=anchor, key=f"{key}[{name}]", frame_count=frame_count)
            if isinstance(child, dict)
            else _scaled_group_pose_track(child, scale=scale, anchor=anchor, key=f"{key}[{name}]", frame_count=frame_count)
        )
        for name, child in value.items()
    }


def _median_scaled_arm_length(
    sequence_data: dict,
    *,
    side: str,
    scale: float,
    frame_count: int,
) -> float:
    shoulder = _pose_track(
        sequence_data[f"{side}_shoulder_T"],
        key=f"{side}_shoulder_T",
        frame_count=frame_count,
    )
    elbow = _pose_track(
        sequence_data[f"{side}_elbow_T"],
        key=f"{side}_elbow_T",
        frame_count=frame_count,
    )
    wrist = _pose_track(
        sequence_data[f"{side}_wrist_T"],
        key=f"{side}_wrist_T",
        frame_count=frame_count,
    )
    lengths = (
        np.linalg.norm(
            shoulder[:, :3, 3] - elbow[:, :3, 3],
            axis=1,
        )
        + np.linalg.norm(
            elbow[:, :3, 3] - wrist[:, :3, 3],
            axis=1,
        )
    )
    valid = np.isfinite(lengths) & (lengths > 1e-8)
    if not np.any(valid):
        raise ValueError(f"{side} arm has no finite anatomical length")
    return float(scale) * float(np.median(lengths[valid]))


def reconstruct_scene_with_omniretarget_scaling(
    sequence_data: dict,
    *,
    scene_scale: float,
) -> dict:
    """Apply the released OmniRetarget direct-scaling preprocessing.

    Human joints are height-normalized and uniformly scaled. Object XY and
    vertical motion are scaled, while the initial object height and physical
    object mesh stay unchanged. The source interaction mesh uses a separately
    scaled copy of the object geometry.
    """
    scale = float(scene_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"OmniRetarget scene scale must be positive, got {scene_scale}"
        )
    pelvis = np.asarray(sequence_data.get("pelvis_T", None), dtype=float)
    if pelvis.ndim != 3 or pelvis.shape[1:] != (4, 4):
        raise ValueError("pelvis_T must have shape (T, 4, 4)")
    frame_count = int(pelvis.shape[0])
    if frame_count <= 0:
        raise ValueError("scene reconstruction requires at least one frame")
    _pose_track(pelvis, key="pelvis_T", frame_count=frame_count)
    ground_z = _sequence_ground_z(sequence_data, frame_count)

    result = copy.deepcopy(sequence_data)

    def _scale_pose_positions(value, *, key: str) -> np.ndarray:
        poses = _pose_track(value, key=key, frame_count=frame_count)
        reconstructed = poses.copy()
        reconstructed[:, :3, 3] = _scaled_human_points(
            poses[:, :3, 3],
            scale=scale,
            ground_z=ground_z,
        )
        return reconstructed

    for key in _HUMAN_POSE_KEYS:
        if sequence_data.get(key, None) is not None:
            result[key] = _scale_pose_positions(
                sequence_data[key],
                key=key,
            )

    for side in ("l", "r"):
        fingertips = sequence_data.get(
            f"{side}_tips",
            None,
        )
        if fingertips is not None:
            result[f"{side}_tips"] = {
                finger: _scale_pose_positions(
                    poses,
                    key=f"{side}_tips[{finger}]",
                )
                for finger, poses in fingertips.items()
            }
        shape_joints = sequence_data.get(
            f"{side}_hand_shape_joints",
            None,
        )
        if shape_joints is not None:
            result[f"{side}_hand_shape_joints"] = {
                finger: {
                    joint_name: _scale_pose_positions(
                        poses,
                        key=(
                            f"{side}_hand_shape_joints[{finger}]"
                            f"[{joint_name}]"
                        ),
                    )
                    for joint_name, poses in observations.items()
                }
                for finger, observations in shape_joints.items()
            }

    intermimic_joints = sequence_data.get("intermimic_joints_52", None)
    if intermimic_joints is not None:
        joints = np.asarray(intermimic_joints, dtype=float)
        if joints.shape != (frame_count, 52, 3):
            raise ValueError(
                "intermimic_joints_52 must have shape "
                f"({frame_count}, 52, 3), got {joints.shape}"
            )
        result["intermimic_joints_52"] = _scaled_human_points(
            joints,
            scale=scale,
            ground_z=ground_z,
        )

    scene_poses = np.asarray(
        sequence_data.get("scene_object_T", None),
        dtype=float,
    )
    if (
        scene_poses.ndim != 4
        or scene_poses.shape[1:] != (frame_count, 4, 4)
    ):
        raise ValueError(
            "scene_object_T must have shape "
            f"(N, {frame_count}, 4, 4), got {scene_poses.shape}"
        )
    object_count = int(scene_poses.shape[0])
    if object_count <= 0:
        raise ValueError("scene reconstruction requires at least one object")
    reconstructed_scene = np.empty_like(scene_poses, dtype=float)
    for object_index in range(object_count):
        reconstructed_scene[object_index] = _scaled_object_pose_track(
            scene_poses[object_index],
            scale=scale,
            key=f"scene_object_T[{object_index}]",
            frame_count=frame_count,
        )
    result["scene_object_T"] = reconstructed_scene

    physical_scales = np.asarray(
        sequence_data.get(
            "scene_object_scale",
            np.ones((object_count, frame_count), dtype=float),
        ),
        dtype=float,
    )
    if (
        physical_scales.shape != (object_count, frame_count)
        or not np.all(np.isfinite(physical_scales))
        or np.any(physical_scales < 0.0)
    ):
        raise ValueError(
            "scene_object_scale must be finite, non-negative, and have "
            f"shape ({object_count}, {frame_count})"
        )
    result["scene_object_scale"] = physical_scales.copy()
    result["scene_object_demo_scale"] = physical_scales.copy()

    reference_object_delta = None
    for key in ("obj_T", "obj_bottom_T"):
        value = sequence_data.get(key, None)
        if value is None:
            continue
        reconstructed = _scaled_object_pose_track(
            value,
            scale=scale,
            key=key,
            frame_count=frame_count,
        )
        result[key] = reconstructed
        if key == "obj_T":
            reference_object_delta = (
                reconstructed[:, :3, 3]
                - np.asarray(value, dtype=float)[:, :3, 3]
            )

    if sequence_data.get("obj_T", None) is not None:
        reference_physical_scale = np.asarray(
            sequence_data.get(
                "obj_scale",
                np.ones((frame_count,), dtype=float),
            ),
            dtype=float,
        )
        if (
            reference_physical_scale.shape != (frame_count,)
            or not np.all(np.isfinite(reference_physical_scale))
            or np.any(reference_physical_scale < 0.0)
        ):
            raise ValueError(
                f"obj_scale must have shape ({frame_count},) and be non-negative"
            )
        result["obj_scale"] = reference_physical_scale.copy()
        result["obj_demo_scale"] = reference_physical_scale.copy()

    if sequence_data.get("obj_bottom_T", None) is not None:
        bottom_physical_scale = np.asarray(
            sequence_data.get(
                "obj_bottom_scale",
                np.ones((frame_count,), dtype=float),
            ),
            dtype=float,
        )
        if (
            bottom_physical_scale.shape != (frame_count,)
            or not np.all(np.isfinite(bottom_physical_scale))
            or np.any(bottom_physical_scale < 0.0)
        ):
            raise ValueError(
                "obj_bottom_scale must have shape "
                f"({frame_count},) and be non-negative"
            )
        result["obj_bottom_scale"] = bottom_physical_scale.copy()
        result["obj_bottom_demo_scale"] = bottom_physical_scale.copy()

    object_com = sequence_data.get("obj_com_pos", None)
    if object_com is not None:
        object_com_arr = np.asarray(object_com, dtype=float)
        if object_com_arr.shape != (frame_count, 3):
            raise ValueError(
                "obj_com_pos must have shape "
                f"({frame_count}, 3), got {object_com_arr.shape}"
            )
        if reference_object_delta is None:
            raise ValueError("obj_com_pos requires obj_T")
        result["obj_com_pos"] = (
            object_com_arr + reference_object_delta
        )

    result["scene_reconstruction_applied"] = True
    result["scene_reconstruction_contract"] = (
        OMNIRETARGET_DIRECT_SCALING_CONTRACT
    )
    result["scene_scale"] = float(scale)
    result["scene_ground_z"] = float(ground_z)
    result["scene_xy_scale_origin"] = np.zeros((2,), dtype=float)
    result["scene_physical_object_scale_unchanged"] = True
    result["scene_demo_object_scale_factor"] = 1.0
    result["scene_human_scaling"] = np.asarray(
        "height_normalize_then_global_xyz_scale",
    )
    result["scene_object_translation_scaling"] = np.asarray(
        "global_xy_and_frame0_relative_z",
    )
    for side in ("l", "r"):
        result[f"{side}_arm_scale_reference_length_m"] = (
            _median_scaled_arm_length(
                sequence_data,
                side=side,
                scale=scale,
                frame_count=frame_count,
            )
        )
    return result


def reconstruct_scene_with_group_similarity_scaling(sequence_data: dict, *, scene_scale: float, scene_anchor: np.ndarray) -> dict:
    """Apply one shared similarity to human points and demo object geometry."""
    scale = float(scene_scale)
    anchor = np.asarray(scene_anchor, dtype=float).reshape(3)
    if not np.isfinite(scale) or scale <= 0.0 or not np.all(np.isfinite(anchor)):
        raise ValueError("group-similarity scene scale must be positive and its anchor finite")
    pelvis = np.asarray(sequence_data.get("pelvis_T", None), dtype=float)
    if pelvis.ndim != 3 or pelvis.shape[1:] != (4, 4) or pelvis.shape[0] <= 0:
        raise ValueError("pelvis_T must have non-empty shape (T, 4, 4)")
    frame_count = int(pelvis.shape[0])
    result = copy.deepcopy(sequence_data)

    for key in _HUMAN_POSE_KEYS:
        if sequence_data.get(key, None) is not None:
            result[key] = _scaled_group_pose_track(sequence_data[key], scale=scale, anchor=anchor, key=key, frame_count=frame_count)
    for key in ("l_tips", "r_tips", "l_chain", "r_chain", "l_hand_shape_joints", "r_hand_shape_joints"):
        if sequence_data.get(key, None) is not None:
            result[key] = _scaled_nested_pose_tracks(sequence_data[key], scale=scale, anchor=anchor, key=key, frame_count=frame_count)

    scene_poses = np.asarray(sequence_data.get("scene_object_T", None), dtype=float)
    if scene_poses.ndim != 4 or scene_poses.shape[1:] != (frame_count, 4, 4) or scene_poses.shape[0] <= 0:
        raise ValueError(f"scene_object_T must have shape (N, {frame_count}, 4, 4)")
    object_count = int(scene_poses.shape[0])
    if sequence_data.get("intermimic_joints_52") is not None:
        joints = np.asarray(sequence_data["intermimic_joints_52"], dtype=float)
        if joints.shape != (frame_count, 52, 3):
            raise ValueError(f"intermimic_joints_52 must have shape ({frame_count}, 52, 3)")
        result["intermimic_joints_52"] = _scaled_group_points(joints, scale=scale, anchor=anchor)
    result["scene_object_T"] = np.stack([
        _scaled_group_pose_track(scene_poses[index], scale=scale, anchor=anchor, key=f"scene_object_T[{index}]", frame_count=frame_count)
        for index in range(object_count)
    ], axis=0)

    physical_scales = np.asarray(sequence_data.get("scene_object_scale", np.ones((object_count, frame_count), dtype=float)), dtype=float)
    if physical_scales.shape != (object_count, frame_count) or not np.all(np.isfinite(physical_scales)) or np.any(physical_scales < 0.0):
        raise ValueError(f"scene_object_scale must be finite, non-negative, and have shape ({object_count}, {frame_count})")
    result["scene_object_scale"] = physical_scales.copy()
    result["scene_object_demo_scale"] = scale * physical_scales
    active = np.asarray(sequence_data.get("scene_object_active", np.ones((object_count, frame_count), dtype=bool)), dtype=bool)
    if active.shape != (object_count, frame_count):
        raise ValueError(f"scene_object_active must have shape ({object_count}, {frame_count})")
    result["scene_object_active"] = active.copy()

    for key in ("obj_T", "obj_bottom_T"):
        if sequence_data.get(key, None) is not None:
            result[key] = _scaled_group_pose_track(sequence_data[key], scale=scale, anchor=anchor, key=key, frame_count=frame_count)
    for physical_key, demo_key in (("obj_scale", "obj_demo_scale"), ("obj_bottom_scale", "obj_bottom_demo_scale")):
        if sequence_data.get(physical_key, None) is not None:
            physical = np.asarray(sequence_data[physical_key], dtype=float).reshape(-1)
            if physical.shape != (frame_count,) or not np.all(np.isfinite(physical)) or np.any(physical < 0.0):
                raise ValueError(f"{physical_key} must be finite, non-negative, and have shape ({frame_count},)")
            result[physical_key] = physical.copy()
            result[demo_key] = scale * physical
    if sequence_data.get("obj_com_pos", None) is not None:
        object_com = np.asarray(sequence_data["obj_com_pos"], dtype=float)
        if object_com.shape != (frame_count, 3):
            raise ValueError(f"obj_com_pos must have shape ({frame_count}, 3)")
        result["obj_com_pos"] = _scaled_group_points(object_com, scale=scale, anchor=anchor)

    result["scene_reconstruction_applied"] = True
    result["scene_reconstruction_contract"] = GROUP_SIMILARITY_SCALING_CONTRACT
    result["scene_scale"] = scale
    result["scene_ground_z"] = float(anchor[2])
    result["scene_xy_scale_origin"] = anchor[:2].copy()
    result["scene_physical_object_scale_unchanged"] = True
    result["scene_demo_object_scale_factor"] = scale
    result["scene_human_scaling"] = np.asarray("shared_anchor_global_xyz_scale")
    result["scene_object_translation_scaling"] = np.asarray("shared_anchor_global_xyz_scale")
    return result
