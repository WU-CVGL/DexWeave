import os
import sys
import argparse
import datetime
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pinocchio as pin
import trimesh
from scipy.spatial.transform import Rotation as SciRot

try:
    import rerun as rr
except ModuleNotFoundError as exc:
    if exc.name != "rerun":
        raise
    rr = None

current_dir = str(Path(__file__).resolve().parents[1])
if current_dir not in sys.path:
    sys.path.append(current_dir)
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from dataset_loader.common_loader import build_environment_pipeline_frame
from dataset_loader.humoto_loader import HumotoDataLoader, reconstruct_scene_for_robot as reconstruct_humoto_scene_for_robot
from dataset_loader.omomo_loader import INTERMIMIC_FINGERTIP_CONTRACT, INTERMIMIC_HAND_SHAPE_CONTRACT, INTERMIMIC_HAND_SOURCE, build_pipeline_frame as build_omomo_pipeline_frame, load_sequence as load_omomo_sequence, object_geometry_parts as omomo_object_geometry_parts, reconstruct_shared_scene_for_robot as reconstruct_omomo_scene_for_robot
from dataset_loader.grab_loader import load_sequence as load_grab_sequence, reconstruct_scene_for_robot as reconstruct_grab_scene_for_robot
from dataset_loader.lafan1_loader import build_macro_frame as build_lafan1_macro_frame, load_bvh_file as load_lafan1_bvh_file
from utils.dataset_paths import OUTPUT_ROOTS, PROJECT_ROOT, SOURCE_ROOTS
from utils.macro_artifact import sha256_file, validate_macro_artifact
from motion.scene_reconstruction import GROUP_SIMILARITY_SCALING_CONTRACT, SCENE_RECONSTRUCTION_METADATA_KEYS
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF, detect_robot_key, load_robot_semantics
from motion.trajectory_retime import retime_sequence_data, slice_sequence_data
from utils.trajectory_io import (
    _quat_order_scalar,
    _quat_to_xyzw,
    load_trajectory_debug,
    load_trajectory_for_model,
    resolve_decouple_trajectory_path,
    resolve_trajectory_path,
)

from retargeting.body_retargeting import BodyRetargeter

from geometry.humoto_object_sdf import omomo_material_sdf_grid_contract


# `extract_humoto.py` 保存的是 Blender/FBX 世界坐标，interaction `.glb`
# 读取出来是 glTF 的本地基；两者之间是固定的轴变换。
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


def _smart_load_mesh(path: str, *, auto_unit_scale: bool = True):
    """
    加载 Mesh 并进行单位标准化 (mm -> m)。
    不做 Centering（保持原始坐标系），以匹配 obj_traj。
    """
    try:
        tm = trimesh.load(path, force='mesh')
        if isinstance(tm, trimesh.Scene):
            # IMPORTANT: apply per-node transforms from the scene graph.
            # trimesh.Scene geometry are often stored with local transforms; ignoring them will shift the object

            try:
                dumped = tm.dump(concatenate=True)
                if isinstance(dumped, list):
                    geoms = [g for g in dumped if isinstance(g, trimesh.Trimesh) and g.faces is not None and len(g.faces) > 0]
                    if not geoms:
                        return None
                    tm = trimesh.util.concatenate(geoms)
                else:
                    tm = dumped
            except Exception:
                # Fallback: old behavior (may lose transforms)
                geoms = []
                for g in tm.geometry.values():
                    if isinstance(g, trimesh.Trimesh) and g.faces is not None and len(g.faces) > 0:
                        geoms.append(g)
                if not geoms:
                    return None
                tm = trimesh.util.concatenate(geoms)

        if not isinstance(tm, trimesh.Trimesh) or tm.faces is None or len(tm.faces) == 0:
            return None

        # 启用 auto_unit_scale 时，将大于 5 m 的网格按毫米输入转换。
        if auto_unit_scale and np.linalg.norm(tm.extents) > 5.0:
            tm.apply_scale(0.001)

        return tm
    except Exception:
        return None


def _load_omomo_material_sdf_zero_surface(mesh_path: str) -> trimesh.Trimesh:
    source_path = Path(mesh_path).resolve()
    sdf_root = source_path.parent.parent / "rest_object_sdf_256_npy_files"
    grid_path = sdf_root / f"{source_path.name}.npy"
    metadata_path = sdf_root / f"{source_path.name}.json"
    missing = [str(path) for path in (grid_path, metadata_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"OMOMO material SDF assets are missing: {missing}")
    grid = np.load(grid_path, mmap_mode="r")
    if grid.shape != (256, 256, 256):
        raise ValueError(f"OMOMO material SDF grid must have shape (256, 256, 256): {grid_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    contract = omomo_material_sdf_grid_contract(metadata, grid.shape, str(metadata_path))
    surface_paths = [path for path in (sdf_root / f"{source_path.name}.ply", sdf_root / f"{source_path.name}.obj") if path.is_file()]
    if len(surface_paths) != 1:
        raise FileNotFoundError(f"OMOMO material SDF requires exactly one official zero surface: {surface_paths}")
    surface_path = surface_paths[0]
    surface = trimesh.load(surface_path, force="mesh", process=False)
    if not isinstance(surface, trimesh.Trimesh) or surface.faces is None or len(surface.faces) == 0:
        raise ValueError(f"OMOMO material SDF zero surface is invalid: {surface_path}")
    vertices = np.asarray(surface.vertices, dtype=float)
    if not np.all(np.isfinite(vertices)):
        raise ValueError(f"OMOMO material SDF zero surface coordinates are invalid: {surface_path}")
    if surface_path.suffix == ".ply":
        if np.any(vertices < -1.000001) or np.any(vertices > 1.000001):
            raise ValueError(f"OMOMO material SDF normalized zero surface is invalid: {surface_path}")
        surface.vertices = contract["grid_min"][None, :] + 0.5 * (vertices + 1.0) * (contract["grid_max"] - contract["grid_min"])[None, :]
    else:
        if np.any(vertices < -0.000001) or np.any(vertices > (contract["dims"] - 1)[None, :] + 0.000001):
            raise ValueError(f"OMOMO material SDF index zero surface is invalid: {surface_path}")
        surface.vertices = contract["grid_min"][None, :] + vertices * contract["spacing"][None, :]
    return surface


def _pick(gt: dict, *keys):
    for k in keys:
        if k in gt and gt[k] is not None:
            return gt[k]
    return None


def _quat_to_mat3(quat: np.ndarray, order: str = "xyzw") -> np.ndarray:
    quat = _quat_to_xyzw(np.asarray(quat, dtype=float).reshape(4), order=order)
    return SciRot.from_quat(quat).as_matrix()


def _quat_order_from_container(container, primary_key: str, default: str = "xyzw") -> str:
    order = _quat_order_scalar(_container_get(container, primary_key), default="")
    if order:
        return order
    return _quat_order_scalar(_container_get(container, "quaternion_order"), default=default)


def _load_rerun_trajectory_array(path: str, model) -> np.ndarray:
    if not path.endswith(".npz"):
        raise ValueError(f"Rerun trajectory must be a structured .npz: {path}")
    with np.load(path, allow_pickle=True) as data:
        missing_fields = sorted({"root_pos", "root_quat", "joint_pos", "joint_names"}.difference(data.files))
        if missing_fields:
            raise KeyError(f"Rerun trajectory is missing structured configuration fields: {missing_fields}")
    trajectory = load_trajectory_for_model(path, model)
    if trajectory.ndim != 2 or trajectory.shape[1] != model.nq:
        raise ValueError(f"Rerun trajectory shape {trajectory.shape} does not match robot model nq={model.nq}")
    if not np.all(np.isfinite(trajectory)):
        raise ValueError("Rerun trajectory contains non-finite configurations")
    return trajectory


def _validated_finger_tracking(debug_data):
    if debug_data is None or _meta_text(debug_data, "finger_tracking_stage") != "Final":
        return None
    required = [f"finger_target_alpha_{side}" for side in ("L", "R")] + [f"{finger}_{kind}_{side}" for side in ("L", "R") for finger in ("thumb", "index") for kind in ("tgt", "local_tgt", "act")]
    if any(key not in debug_data for key in required):
        return None
    return {key: np.asarray(debug_data[key], dtype=float) for key in required}


def _finger_tracking_points(tracking: dict, frame_idx: int):
    for side in ("L", "R"):
        alpha = float(tracking[f"finger_target_alpha_{side}"][frame_idx])
        for finger in ("thumb", "index"):
            actual = tracking[f"{finger}_act_{side}"][frame_idx]
            for space, kind, weight in (("world", "tgt", alpha ** 2), ("local", "local_tgt", (1.0 - alpha) ** 2)):
                target = tracking[f"{finger}_{kind}_{side}"][frame_idx]
                yield side, finger, space, target, actual, weight if np.isfinite(alpha) and np.all(np.isfinite(target)) else 0.0


def _load_saved_object_meta(npz_path: str | None) -> dict:
    wanted_keys = [
        "schema",
        "artifact_kind",
        "artifact_stage",
        "authored_frame_mask",
        "authored_phase",
        "object_names",
        "object_mesh_paths",
        "object_mesh_path",
        "object_scale",
        "object_demo_scale",
        "object_active",
        "object_is_manipulated",
        "object_name",
        "motion_source",
        "source_dataset",
        "source_seq_name",
        "omomo_split",
        "source_path",
        "source_sha256",
        "hand_source",
        "intermimic_hand_shape_contract",
        "intermimic_fingertip_contract",
        "wrist_source",
        "finger_source",
        "macro_only",
        "robot_model_path",
        "robot_model_sha256",
        "robot_hand_model",
        "robot_nq",
        "quaternion_order",
        "object_pos",
        "object_quat",
        "object_quat_order",
        "object_type",
        "object_size",
        "object_mass",
        "scene_object_names",
        "scene_object_mesh_paths",
        "scene_object_pos",
        "scene_object_quat",
        "scene_object_quat_order",
        "scene_object_scale",
        "scene_object_demo_scale",
        "scene_object_active",
        "scene_object_auto_unit_scale",
        "grab_scene_object_mesh_paths",
        "grab_scene_object_mesh_sha256",
        "scene_scaled_requested",
        "scene_scaled_effective",
        "frame_start",
        "frame_cap",
        "full_frame_count",
        "fps",
        "dt",
        "source_fps",
        "resample_ratio",
        "source_frame_count",
        "retimed_frame_count",
        "retimed_window_start",
        "retimed_window_end",
        "retime_source_indices",
        "world_canonical_heading_applied",
        "world_canonical_heading_yaw_deg",
        "world_canonical_heading_transform",
        "world_canonical_heading_pivot",
        "target_pelvis_T",
        "target_torso_T",
        "target_l_foot_sole_T",
        "target_r_foot_sole_T",
        "target_l_foot_heel_pos",
        "target_r_foot_heel_pos",
        "target_l_foot_toe_pos",
        "target_r_foot_toe_pos",
        "target_l_foot_detail_active",
        "target_r_foot_detail_active",
        "target_l_foot_detail_weight",
        "target_r_foot_detail_weight",
        "target_l_foot_orientation_active",
        "target_r_foot_orientation_active",
        "target_l_foot_orientation_scale",
        "target_r_foot_orientation_scale",
        "target_l_wrist_T",
        "target_r_wrist_T",
    ]
    wanted_keys.extend(SCENE_RECONSTRUCTION_METADATA_KEYS)
    wanted_keys.extend(("omomo_source_subject", "omomo_source_height_m", "omomo_target_robot_height_m", "omomo_scene_scale_source", "omomo_scene_scale_anchor", "grab_source_subject", "grab_source_height_m", "grab_target_robot_height_m", "grab_scene_scale_source", "grab_scene_scale_anchor", "humoto_source_height_m", "humoto_target_robot_height_m", "humoto_scene_scale_source", "humoto_scene_scale_anchor"))
    if npz_path is None:
        return {}
    with np.load(npz_path, allow_pickle=True) as data:
        return {key: np.array(data[key], copy=True) for key in wanted_keys if key in data}


def _meta_scalar_int(meta: dict | None, key: str) -> int | None:
    if not isinstance(meta, dict) or key not in meta:
        return None
    try:
        arr = np.asarray(meta[key]).reshape(-1)
    except Exception:
        return None
    if arr.size <= 0:
        return None
    try:
        return int(arr[0])
    except Exception:
        return None


def _meta_scalar_float(meta: dict | None, key: str) -> float | None:
    if not isinstance(meta, dict) or key not in meta:
        return None
    try:
        arr = np.asarray(meta[key], dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size <= 0 or not np.isfinite(arr[0]):
        return None
    return float(arr[0])


def _meta_text(meta: dict | None, key: str) -> str | None:
    if not isinstance(meta, dict) or key not in meta:
        return None
    try:
        arr = np.asarray(meta[key], dtype=object).reshape(-1)
    except Exception:
        return None
    if arr.size <= 0 or arr[0] is None:
        return None
    text = str(arr[0]).strip()
    return text or None


def _rerun_scene_scaled_contract(meta: dict | None, *, dataset: str) -> bool:
    dataset_key = str(dataset).strip().upper()
    if dataset_key not in {"HUMOTO", "OMOMO", "GRAB"}:
        return False
    if not isinstance(meta, dict) or "scene_scaled_effective" not in meta:
        raise ValueError(f"{dataset_key} trajectory is missing a valid scene_scaled_effective contract; regenerate it with the current pipeline")
    scene_scaled_effective = np.asarray(meta["scene_scaled_effective"])
    if scene_scaled_effective.size != 1 or scene_scaled_effective.dtype.kind != "b":
        raise ValueError(f"{dataset_key} trajectory is missing a valid scene_scaled_effective contract; regenerate it with the current pipeline")
    scene_scaled = bool(scene_scaled_effective.reshape(-1)[0])
    return scene_scaled


def _require_current_scene_reconstruction_contract(meta: dict | None, *, dataset: str) -> None:
    contract = _meta_text(meta, "scene_reconstruction_contract")
    expected = GROUP_SIMILARITY_SCALING_CONTRACT
    if contract != expected:
        raise ValueError(f"{dataset} trajectory uses scene reconstruction contract {contract!r}; expected {expected!r}. Regenerate the trajectory with the current pipeline.")


def _require_current_omomo_hand_contract(meta: dict | None) -> None:
    hand_source = _meta_text(meta, "hand_source")
    if hand_source != INTERMIMIC_HAND_SOURCE:
        raise ValueError(
            "OMOMO trajectory uses hand source "
            f"{hand_source!r}; expected {INTERMIMIC_HAND_SOURCE!r}. "
            "Regenerate the trajectory with the current pipeline."
        )
    hand_shape_contract = _meta_text(
        meta,
        "intermimic_hand_shape_contract",
    )
    if hand_shape_contract != INTERMIMIC_HAND_SHAPE_CONTRACT:
        raise ValueError(
            "OMOMO trajectory uses hand-shape contract "
            f"{hand_shape_contract!r}; expected "
            f"{INTERMIMIC_HAND_SHAPE_CONTRACT!r}. "
            "Regenerate the trajectory with the current pipeline."
        )
    fingertip_contract = _meta_text(
        meta,
        "intermimic_fingertip_contract",
    )
    if fingertip_contract != INTERMIMIC_FINGERTIP_CONTRACT:
        raise ValueError(
            "OMOMO trajectory uses fingertip contract "
            f"{fingertip_contract!r}; expected "
            f"{INTERMIMIC_FINGERTIP_CONTRACT!r}. "
            "Regenerate the trajectory with the current pipeline."
        )


def _resolve_rerun_trajectory_path(
    data_root: str,
    seq_name: str,
    traj_override: str | None,
    *,
    robot_key: str,
    trajectory_kind: str,
) -> str:
    kind = str(trajectory_kind).strip().lower()
    if kind == "stage12":
        return resolve_decouple_trajectory_path(
            data_root,
            seq_name,
            traj_override,
            robot_key=robot_key,
        )
    if kind in {"opt", "macro"}:
        return resolve_trajectory_path(
            data_root,
            seq_name,
            traj_override,
            robot_key=robot_key,
        )
    raise ValueError(
        "trajectory_kind must be one of: opt, stage12, macro"
    )


def _resolve_rerun_cli_contract(
    dataset: str,
    seq_name: str,
    root_override: str | None = None,
) -> tuple[str, str, str]:
    dataset_key = str(dataset).strip().lower()
    if dataset_key not in OUTPUT_ROOTS:
        raise ValueError(
            "Rerun CLI dataset must be humoto, omomo, grab, or lafan1, "
            f"got {dataset!r}"
        )
    data_root = str(OUTPUT_ROOTS[dataset_key]) if root_override is None else os.path.abspath(os.path.expanduser(root_override))
    trajectory_kind = "macro" if dataset_key == "lafan1" else "opt"
    trajectory_path = _resolve_rerun_trajectory_path(
        data_root,
        seq_name,
        None,
        robot_key="g1",
        trajectory_kind=trajectory_kind,
    )
    return data_root, trajectory_kind, trajectory_path


def _resolve_rerun_robot_urdf(
    cli_urdf: str | None,
    *,
    data_root: str,
    seq_name: str,
    traj_override: str | None,
    trajectory_kind: str,
) -> str:
    traj_path = _resolve_rerun_trajectory_path(
        data_root,
        seq_name,
        traj_override,
        robot_key="g1",
        trajectory_kind=trajectory_kind,
    )
    saved_meta = _load_saved_object_meta(traj_path)
    source_dataset = (_meta_text(saved_meta, "source_dataset") or "").upper()
    saved_hand_model = (_meta_text(saved_meta, "robot_hand_model") or "").lower()
    if source_dataset == "OMOMO" and saved_hand_model == "rubber":
        raise ValueError(
            "This OMOMO trajectory was generated with the removed rubber-hand model. "
            "Regenerate it with main_pipeline.py so the saved trajectory and Rerun both "
            "use the dexterous-hand G1 model."
        )
    local_model_path = DEFAULT_G1_DEXTEROUS_URDF
    saved_model_path = _meta_text(saved_meta, "robot_model_path")
    if cli_urdf is not None:
        resolved = os.path.abspath(cli_urdf)
    elif saved_model_path is not None:
        resolved = (
            saved_model_path
            if os.path.isabs(saved_model_path)
            else os.path.join(project_root, saved_model_path)
        )
        resolved = os.path.abspath(resolved)
        if not os.path.isfile(resolved):
            resolved = local_model_path
    else:
        resolved = local_model_path
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"Rerun robot model does not exist: {resolved}")
    saved_model_sha256 = _meta_text(saved_meta, "robot_model_sha256")
    if saved_model_sha256 is None:
        raise KeyError("Trajectory is missing robot_model_sha256; regenerate it with the current pipeline")
    resolved_model_sha256 = sha256_file(resolved)
    if resolved_model_sha256 != saved_model_sha256:
        raise ValueError(f"Rerun robot model does not match the trajectory: saved_sha256={saved_model_sha256}, resolved_sha256={resolved_model_sha256}, path={resolved}")
    return resolved


def _container_get(container, key: str):
    if container is None:
        return None
    if isinstance(container, dict):
        return container.get(key, None)
    try:
        if key in container:
            return container[key]
    except Exception:
        return None
    return None


def _saved_meta_time_length(saved_meta: dict | None) -> int | None:
    if not isinstance(saved_meta, dict):
        return None
    for key in ("object_pos", "object_quat"):
        value = saved_meta.get(key, None)
        if value is None:
            continue
        arr = np.asarray(value)
        if arr.ndim >= 1 and arr.shape[0] > 0:
            return int(arr.shape[0])
    for key in ("scene_object_pos", "scene_object_quat"):
        value = saved_meta.get(key, None)
        if value is None:
            continue
        arr = np.asarray(value)
        if arr.ndim >= 2 and arr.shape[1] > 0:
            return int(arr.shape[1])
    return None


def _normalize_scene_object_meta(
    saved_meta: dict,
    *,
    label: str,
    dataset: str,
) -> dict:
    """Normalize decouple and refine artifacts to object-major Rerun scene tracks."""
    out = dict(saved_meta)
    dataset_key = str(dataset).strip().upper()
    if dataset_key not in {"HUMOTO", "OMOMO", "GRAB"}:
        raise ValueError(f"Unsupported scene metadata dataset: {dataset!r}")
    scene_keys = {
        "scene_object_names",
        "scene_object_mesh_paths",
        "scene_object_pos",
        "scene_object_quat",
        "scene_object_scale",
        "scene_object_demo_scale",
        "scene_object_active",
    }
    generalized_keys = {
        "object_names",
        "object_mesh_paths",
        "object_pos",
        "object_quat",
        "object_scale",
        "object_demo_scale",
        "object_active",
    }
    present_scene = scene_keys.intersection(out)
    present_generalized = generalized_keys.intersection(out)
    stage = _meta_text(out, "artifact_stage")
    required = generalized_keys if stage == "refine" else scene_keys if stage == "decouple" else set()
    if missing := required.difference(out):
        raise ValueError(f"{label} has incomplete {stage} object metadata; missing {sorted(missing)}")

    if present_scene == scene_keys and stage != "refine":
        names = np.asarray(out["scene_object_names"], dtype=object).reshape(-1)
        mesh_paths = np.asarray(
            out["scene_object_mesh_paths"],
            dtype=object,
        ).reshape(-1)
        positions = np.asarray(out["scene_object_pos"], dtype=float)
        quaternions = np.asarray(out["scene_object_quat"], dtype=float)
        scales = np.asarray(out["scene_object_scale"], dtype=float)
        demo_scales = np.asarray(out["scene_object_demo_scale"], dtype=float)
        active = np.asarray(out["scene_object_active"], dtype=bool)
    elif present_generalized == generalized_keys:
        names = np.asarray(out["object_names"], dtype=object).reshape(-1)
        mesh_paths = np.asarray(out["object_mesh_paths"], dtype=object).reshape(-1)
        positions_tn = np.asarray(out["object_pos"], dtype=float)
        quaternions_tn = np.asarray(out["object_quat"], dtype=float)
        scales_tn = np.asarray(out["object_scale"], dtype=float)
        demo_scales_tn = np.asarray(out["object_demo_scale"], dtype=float)
        active_tn = np.asarray(out["object_active"], dtype=bool)
        if positions_tn.ndim != 3 or positions_tn.shape[2] != 3:
            raise ValueError(
                f"{label} object_pos must have shape (T, N, 3), "
                f"got {positions_tn.shape}"
            )
        frame_count, object_count = positions_tn.shape[:2]
        if (
            quaternions_tn.shape != (frame_count, object_count, 4)
            or scales_tn.shape != (frame_count, object_count)
            or demo_scales_tn.shape != (frame_count, object_count)
            or active_tn.shape != (frame_count, object_count)
        ):
            raise ValueError(
                f"{label} generalized object tracks are inconsistent"
            )
        positions = np.swapaxes(positions_tn, 0, 1).copy()
        quaternions = np.swapaxes(quaternions_tn, 0, 1).copy()
        scales = np.swapaxes(scales_tn, 0, 1).copy()
        demo_scales = np.swapaxes(demo_scales_tn, 0, 1).copy()
        active = np.swapaxes(active_tn, 0, 1).copy()
        out["scene_object_pos"] = positions
        out["scene_object_quat"] = quaternions
        out["scene_object_scale"] = scales
        out["scene_object_demo_scale"] = demo_scales
        out["scene_object_active"] = active
        out["scene_object_auto_unit_scale"] = np.zeros(
            (object_count,),
            dtype=bool,
        )
        out["scene_object_quat_order"] = np.asarray(
            _quat_order_from_container(out, "object_quat_order")
        )
    else:
        if present_scene:
            raise ValueError(
                f"{label} has incomplete decouple scene-object metadata; "
                f"missing {sorted(scene_keys - present_scene)}"
            )
        if present_generalized:
            raise ValueError(
                f"{label} has incomplete refine object metadata; "
                f"missing {sorted(generalized_keys - present_generalized)}"
            )
        raise ValueError(f"{label} has no {dataset_key} object tracks")

    if dataset_key == "GRAB":
        grab_mesh_paths = np.asarray(
            out.get("grab_scene_object_mesh_paths", ()),
            dtype=object,
        ).reshape(-1)
        if grab_mesh_paths.shape != names.shape:
            raise ValueError(
                f"{label} GRAB decoder mesh paths must match every scene object"
            )
        mesh_paths = grab_mesh_paths
    out["scene_object_names"] = names.copy()
    out["scene_object_mesh_paths"] = mesh_paths.copy()

    object_count = int(names.size)
    if object_count <= 0 or mesh_paths.shape != (object_count,):
        raise ValueError(
            f"{label} has inconsistent {dataset_key} object names/meshes"
        )
    if (
        positions.ndim != 3
        or positions.shape[0] != object_count
        or positions.shape[2] != 3
    ):
        raise ValueError(
            f"{label} scene_object_pos must have shape (N, T, 3), "
            f"got {positions.shape}"
        )
    frame_count = int(positions.shape[1])
    if (
        quaternions.shape != (object_count, frame_count, 4)
        or scales.shape != (object_count, frame_count)
        or demo_scales.shape != (object_count, frame_count)
        or active.shape != (object_count, frame_count)
    ):
        raise ValueError(f"{label} object-major scene tracks are inconsistent")
    if (
        not np.all(np.isfinite(positions))
        or not np.all(np.isfinite(quaternions))
        or not np.all(np.isfinite(scales))
        or not np.all(np.isfinite(demo_scales))
        or np.any(scales < 0.0)
        or np.any(demo_scales < 0.0)
        or np.any(active & (scales <= 0.0))
        or np.any(active & (demo_scales <= 0.0))
    ):
        raise ValueError(
            f"{label} {dataset_key} object tracks contain invalid values"
        )
    auto_unit_scale = np.asarray(
        out.get(
            "scene_object_auto_unit_scale",
            np.zeros((object_count,), dtype=bool),
        ),
        dtype=bool,
    ).reshape(-1)
    if auto_unit_scale.shape != (object_count,):
        raise ValueError(
            f"{label} scene_object_auto_unit_scale must have shape {(object_count,)}"
        )
    if dataset_key == "GRAB" and np.any(auto_unit_scale):
        raise ValueError("GRAB Rerun must not apply automatic mesh unit scaling")
    out["scene_object_auto_unit_scale"] = auto_unit_scale
    return out


def _validate_authored_trajectory_meta(meta: dict, frame_count: int) -> None:
    """Require a complete saved scene and authored timeline, without invented source time."""
    if frame_count <= 0 or _meta_scalar_int(meta, "full_frame_count") != frame_count:
        raise ValueError("Authored full_frame_count must match the complete robot trajectory")
    fps, dt = _meta_scalar_float(meta, "fps"), _meta_scalar_float(meta, "dt")
    if fps is None or dt is None or not np.isfinite(fps) or not np.isfinite(dt) or fps <= 0 or dt <= 0 or not np.isclose(fps * dt, 1.0):
        raise ValueError("Authored fps and dt must be finite, positive and reciprocal")
    mask, phases = np.asarray(meta.get("authored_frame_mask")), np.asarray(meta.get("authored_phase"))
    if mask.shape != (frame_count,) or mask.dtype.kind != "b" or phases.shape != (frame_count,) or phases.dtype.kind not in "US" or np.any(phases == ""):
        raise ValueError("Authored frame mask and phase must describe every robot frame")
    if np.asarray(meta["scene_object_pos"]).shape[1] != frame_count:
        raise ValueError("Authored scene tracks must match the robot trajectory length")
    if any(key in meta for key in ("retime_source_indices", "retimed_window_start", "retimed_window_end")):
        raise ValueError("Authored frames cannot claim a recorded-human retime mapping")


def _drop_saved_meta_time_tracks(saved_meta: dict | None) -> dict:
    if not isinstance(saved_meta, dict):
        return {}
    drop_keys = {
        "object_pos",
        "object_quat",
        "object_scale",
        "object_demo_scale",
        "object_active",
        "scene_object_pos",
        "scene_object_quat",
        "scene_object_scale",
        "scene_object_demo_scale",
        "scene_object_active",
        "frame_start",
        "frame_cap",
    }
    return {k: v for k, v in saved_meta.items() if k not in drop_keys}


def _align_saved_meta_to_view(
    saved_meta: dict | None,
    source_total_frames: int,
    source_frame_start: int,
    view_start: int,
    view_end: int,
    label: str,
) -> dict:
    if not isinstance(saved_meta, dict) or not saved_meta:
        return {}
    out = dict(saved_meta)
    meta_len = _saved_meta_time_length(out)
    if meta_len is None:
        return out

    meta_start = _meta_scalar_int(out, "frame_start")
    if meta_start is None:
        meta_start = int(source_frame_start) if int(meta_len) == int(source_total_frames) else 0

    view_len = int(max(0, view_end - view_start))
    view_global_start = int(source_frame_start + view_start)
    if int(meta_len) == int(source_total_frames) and int(meta_start) == int(source_frame_start):
        for key in (
            "object_pos",
            "object_quat",
            "object_scale",
            "object_demo_scale",
            "object_active",
            "authored_frame_mask",
            "authored_phase",
        ):
            value = out.get(key, None)
            if value is None:
                continue
            arr = np.asarray(value)
            if arr.ndim >= 1 and arr.shape[0] == int(source_total_frames):
                out[key] = np.array(arr[view_start:view_end], copy=True)
        for key in (
            "scene_object_pos",
            "scene_object_quat",
            "scene_object_scale",
            "scene_object_demo_scale",
            "scene_object_active",
        ):
            value = out.get(key, None)
            if value is None:
                continue
            arr = np.asarray(value)
            if arr.ndim >= 2 and arr.shape[1] == int(source_total_frames):
                out[key] = np.array(arr[:, view_start:view_end], copy=True)
        out["frame_start"] = np.array(int(view_global_start), dtype=int)
        out["frame_cap"] = np.array(int(view_len), dtype=int)
        return out

    if int(meta_len) == int(view_len) and int(meta_start) == int(view_global_start):
        return out

    print(
        f"⚠️ {label} metadata 帧区间与当前轨迹不一致，忽略其时序 object tracks: "
        f"meta_start={meta_start}, meta_len={meta_len}, view_start={view_global_start}, view_len={view_len}"
    )
    return _drop_saved_meta_time_tracks(out)


def _debug_data_time_length(debug_data) -> int | None:
    for key in ("obj_pose", "pelvis_tgt", "thumb_tgt_L", "thumb_tgt_R", "l_support_w"):
        value = _container_get(debug_data, key)
        if value is None:
            continue
        arr = np.asarray(value)
        if arr.ndim >= 1 and arr.shape[0] > 0:
            return int(arr.shape[0])
    return None


def _trim_debug_data_to_view(debug_data, source_total_frames: int, view_start: int, view_end: int) -> dict:
    trimmed = {}
    for key, data in debug_data.items():
        value = np.array(data, copy=True)
        if value.ndim >= 1 and value.shape[0] == int(source_total_frames):
            trimmed[key] = value[view_start:view_end]
        elif value.ndim >= 2 and value.shape[1] == int(source_total_frames):
            trimmed[key] = value[:, view_start:view_end]
        else:
            trimmed[key] = value
    return trimmed


def _interaction_glb_path(data_root: str, seq_name: str) -> str | None:
    path = os.path.join(data_root, "sequence", seq_name, f"{seq_name}.glb")
    return path if os.path.isfile(path) else None


def _sanitize_name(name: str) -> str:
    name = str(name or "").strip().lower()
    if not name:
        return ""
    if "." in name:
        head, tail = name.rsplit(".", 1)
        if tail.isdigit():
            name = head
    name = name.replace(" ", "_")
    return name


def _set_frame_time(t: int):
    """
    Compatibility wrapper for different rerun Python API versions.
    """
    if hasattr(rr, "set_time_sequence"):
        rr.set_time_sequence("frame", int(t))
        return

    if hasattr(rr, "set_time"):
        # Newer rerun versions use a generic set_time API.
        for kwargs in ({"sequence": int(t)}, {"seq": int(t)}, {"value": int(t)}):
            try:
                rr.set_time("frame", **kwargs)
                return
            except TypeError:
                pass
        try:
            rr.set_time("frame", int(t))
            return
        except TypeError:
            pass

    # Last-resort fallback: no-op instead of hard crash.
    # The viewer will still receive transforms, just without an explicit sequence timeline.
    return


def _resolve_display_frame_idx(
    local_idx: int,
    source_total_frames: int,
    frame_start: int = 0,
    timing_map: np.ndarray | None = None,
) -> int:
    if source_total_frames <= 0:
        return 0
    if timing_map is not None and local_idx < len(timing_map):
        try:
            return int(np.clip(round(float(timing_map[local_idx])), 0, source_total_frames - 1))
        except Exception:
            pass
    return int(np.clip(int(frame_start) + int(local_idx), 0, source_total_frames - 1))


def _log_hand_semantic_arrows(
    path: str,
    origin: np.ndarray,
    R_hand: np.ndarray,
    scale: float = 0.09,
    palm_origin: np.ndarray | None = None,
):
    p = np.asarray(origin if palm_origin is None else palm_origin, dtype=float).reshape(3)
    R = np.asarray(R_hand, dtype=float).reshape(3, 3)
    palm_normal = -R[:, 0]
    finger_forward = -R[:, 1]
    rr.log(
        path,
        rr.Arrows3D(
            origins=[p, p],
            vectors=[scale * palm_normal, scale * finger_forward],
            colors=[[255, 128, 0], [0, 255, 255]],
        ),
    )
    rr.log(
        f"{path}/origin",
        rr.Points3D([p], radii=[0.008], colors=[[255, 255, 255]]),
    )


def _fmt_mtime(path: str) -> str:
    try:
        ts = os.path.getmtime(path)
    except OSError:
        return "missing"
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


class RerunVisualizer:
    def __init__(self, urdf_path: str, mesh_root: str):
        self.urdf_path = urdf_path
        self.mesh_root = mesh_root
        self.scene_object_entries = []
        self.robot_semantics = None


        self.model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())
        self.data = self.model.createData()

        # Visual model：只用于拿 meshPath/placement/parentFrame
        try:
            self.visual_model = pin.buildGeomFromUrdf(
                self.model, urdf_path, pin.GeometryType.VISUAL,
                package_dirs=[mesh_root, os.path.dirname(mesh_root)]
            )
        except Exception:
            self.visual_model = pin.buildGeomFromUrdf(
                self.model, urdf_path, pin.GeometryType.VISUAL
            )
        try:
            self.robot_semantics = load_robot_semantics(urdf_path, model=self.model)
        except Exception:
            self.robot_semantics = None

    @staticmethod
    def _canonical_object_keys(name: str) -> list[str]:
        raw = (name or "").strip()
        if not raw:
            return []
        out = []
        for cand in [raw, raw.split(".", 1)[0]]:
            if cand and cand not in out:
                out.append(cand)
        return out

    @staticmethod
    def _is_scene_object_node(node_name: str, geom_name: str) -> bool:
        joined = f"{_sanitize_name(node_name)} {_sanitize_name(geom_name)}".strip()
        banned = ("mixamorig", "mesh_template", "mesh_eyes")
        return not any(tag in joined for tag in banned)

    @staticmethod
    def _map_interaction_pose_to_extract_frame(T_scene: np.ndarray,
                                               unit_scale: float = 1.0,
                                               world_offset: np.ndarray | None = None) -> np.ndarray:
        T_out = GLTF_TO_EXTRACT @ np.asarray(T_scene, dtype=float) @ EXTRACT_TO_GLTF
        T_out = np.array(T_out, dtype=float, copy=True)
        offset = np.zeros(3, dtype=float) if world_offset is None else np.asarray(world_offset, dtype=float).reshape(3)
        T_out[:3, 3] = T_out[:3, 3] * float(unit_scale) + offset
        return T_out

    @staticmethod
    def _convert_interaction_mesh_to_extract_frame(mesh: trimesh.Trimesh,
                                                   unit_scale: float = 1.0) -> trimesh.Trimesh:
        tm = mesh.copy()
        tm.apply_transform(GLTF_TO_EXTRACT)
        if abs(float(unit_scale) - 1.0) > 1e-12:
            tm.apply_scale(float(unit_scale))
        return tm

    @staticmethod
    def _pose_residual(T_ref: np.ndarray, T_candidate: np.ndarray) -> tuple[float, float]:
        T_ref = np.asarray(T_ref, dtype=float).reshape(4, 4)
        T_candidate = np.asarray(T_candidate, dtype=float).reshape(4, 4)
        terr = float(np.linalg.norm(T_ref[:3, 3] - T_candidate[:3, 3]))
        rerr = float(np.linalg.norm(T_ref[:3, :3] - T_candidate[:3, :3]))
        return terr, rerr

    def _iter_interaction_object_nodes(self, seq_name: str, data_root: str,
                                       unit_scale: float = 1.0,
                                       world_offset: np.ndarray | None = None):
        seq_glb = _interaction_glb_path(data_root, seq_name)
        if seq_glb is None:
            return [], None

        try:
            scene = trimesh.load(seq_glb, force="scene")
        except Exception:
            return [], seq_glb
        if not isinstance(scene, trimesh.Scene):
            return [], seq_glb

        out = []
        for node_name in scene.graph.nodes_geometry:
            geom_name = scene.graph[node_name][1]
            if not self._is_scene_object_node(node_name, geom_name):
                continue
            geom = scene.geometry.get(geom_name, None)
            if not isinstance(geom, trimesh.Trimesh) or geom.faces is None or len(geom.faces) == 0:
                continue
            T_scene, _ = scene.graph.get(node_name)
            out.append({
                "node_name": node_name,
                "geom_name": geom_name,
                "node_key": _sanitize_name(node_name),
                "geom_key": _sanitize_name(geom_name),
                "scene_pose": np.asarray(T_scene, dtype=float),
                "extract_pose": self._map_interaction_pose_to_extract_frame(
                    T_scene,
                    unit_scale=unit_scale,
                    world_offset=world_offset,
                ),
                "mesh": geom.copy(),
            })
        return out, seq_glb

    def _resolve_exact_interaction_object(self, candidates, obj_name_hint: str | None,
                                          obj_pose_ref: np.ndarray | None):
        wanted = [_sanitize_name(x) for x in self._canonical_object_keys(obj_name_hint) if _sanitize_name(x)]
        named = []
        for cand in candidates:
            joined = f"{cand['node_key']} {cand['geom_key']}".strip()
            if any((key == cand['node_key']) or (key == cand['geom_key']) or (key in joined) for key in wanted):
                named.append(cand)

        if obj_pose_ref is not None:
            for cand in candidates:
                terr, rerr = self._pose_residual(obj_pose_ref, cand["extract_pose"])
                cand["pose_translation_error_m"] = terr
                cand["pose_rotation_error_fro"] = rerr

        exact_pool = named if named else candidates
        if obj_pose_ref is not None:
            exact = [
                cand for cand in exact_pool
                if cand.get("pose_translation_error_m", np.inf) <= 1e-5
                and cand.get("pose_rotation_error_fro", np.inf) <= 1e-4
            ]
            if len(exact) == 1:
                return exact[0], None
            if len(exact) > 1:
                names = ", ".join(cand["node_name"] for cand in exact)
                return None, f"multiple exact object nodes matched the saved object pose: {names}"

        if len(named) == 1:
            cand = named[0]
            if obj_pose_ref is not None:
                terr = cand.get("pose_translation_error_m", np.inf)
                rerr = cand.get("pose_rotation_error_fro", np.inf)
                if terr > 1e-3 or rerr > 5e-2:
                    return None, (
                        f"object_name '{obj_name_hint}' matched scene node '{cand['node_name']}', "
                        f"but pose mismatch is too large (terr={terr * 1000.0:.2f} mm, rerr={rerr:.4f})."
                    )
            return cand, None

        if obj_pose_ref is not None and candidates:
            ranked = sorted(
                candidates,
                key=lambda cand: (
                    cand.get("pose_translation_error_m", np.inf),
                    cand.get("pose_rotation_error_fro", np.inf),
                    cand["node_name"],
                ),
            )
            best = ranked[0]
            terr = best.get("pose_translation_error_m", np.inf)
            rerr = best.get("pose_rotation_error_fro", np.inf)
            if terr <= 1e-5 and rerr <= 1e-4:
                return best, None
            return None, (
                "could not find an exact scene object whose initial pose matches the saved object pose; "
                f"best candidate was '{best['node_name']}' (terr={terr * 1000.0:.2f} mm, rerr={rerr:.4f})."
            )

        if len(named) > 1:
            names = ", ".join(cand["node_name"] for cand in named)
            return None, f"object_name '{obj_name_hint}' is ambiguous across scene nodes: {names}"

        if len(candidates) == 1:
            return candidates[0], None

        if not candidates:
            return None, "no object nodes were found in the interaction scene"

        names = ", ".join(cand["node_name"] for cand in candidates[:8])
        return None, f"multiple scene objects are available and no exact match was found: {names}"


    def log_scene_objects_static(
        self,
        seq_name: str,
        data_root: str,
        gt_data: dict | None = None,
        saved_meta: dict | None = None,
        obj_mesh_override: str | None = None,
    ):
        self.scene_object_entries = []
        if obj_mesh_override and os.path.exists(obj_mesh_override):
            tm = _smart_load_mesh(obj_mesh_override)
            if tm is None:
                return
            path = "world/objects/override"
            rr.log(
                f"{path}/mesh",
                rr.Mesh3D(
                    vertex_positions=tm.vertices,
                    vertex_normals=tm.vertex_normals,
                    triangle_indices=tm.faces.astype(np.uint32),
                    albedo_factor=[255, 160, 0],
                ),
                static=True,
            )
            self.scene_object_entries.append({
                "name": "override",
                "node_name": "override",
                "path": path,
                "static_pose": np.eye(4, dtype=float),
                "uses_raw_world_pose": False,
            })
            return

        unit_scale = 1.0
        world_offset = np.zeros(3, dtype=float)
        if gt_data is not None:
            unit_scale = float(gt_data.get("unit_scale", 1.0))
            world_offset = np.asarray(gt_data.get("world_offset", np.zeros(3, dtype=float)), dtype=float).reshape(3)

        candidates, seq_glb = self._iter_interaction_object_nodes(
            seq_name,
            data_root,
            unit_scale=unit_scale,
            world_offset=world_offset,
        )
        if not candidates:
            print("⚠️ 未找到 interaction scene 中的物体节点。")
            return

        saved_names = set()
        saved_name_key = None
        if saved_meta is not None:
            if "object_names" in saved_meta:
                saved_name_key = "object_names"
            elif "scene_object_names" in saved_meta:
                saved_name_key = "scene_object_names"
        if saved_name_key is not None:
            try:
                saved_names = {
                    _sanitize_name(x)
                    for x in np.asarray(saved_meta[saved_name_key], dtype=object).reshape(-1).tolist()
                    if str(x)
                }
            except Exception:
                saved_names = set()
        reference_name = None
        if saved_meta is not None and saved_meta.get("object_name", None) is not None:
            try:
                reference_name = _sanitize_name(str(np.asarray(saved_meta["object_name"], dtype=object).reshape(-1)[0]))
            except Exception:
                reference_name = None
        raw_reference_name = None
        if gt_data is not None and gt_data.get("obj_name", None) is not None:
            try:
                raw_reference_name = _sanitize_name(str(np.asarray(gt_data["obj_name"], dtype=object).reshape(-1)[0]))
            except Exception:
                raw_reference_name = None
        if reference_name is None and gt_data is not None and gt_data.get("obj_name", None) is not None:
            reference_name = raw_reference_name

        obj_pose_ref = None
        raw_pose_matches_reference = (
            reference_name is None
            or raw_reference_name is None
            or raw_reference_name == reference_name
        )
        if (
            raw_pose_matches_reference
            and gt_data is not None
            and gt_data.get("obj_T", None) is not None
            and len(gt_data["obj_T"]) > 0
        ):
            try:
                obj_pose_ref = np.asarray(gt_data["obj_T"][0], dtype=float).reshape(4, 4)
            except Exception:
                obj_pose_ref = None

        reference_exact = None
        reference_error = None
        if candidates:
            reference_exact, reference_error = self._resolve_exact_interaction_object(
                candidates,
                reference_name,
                obj_pose_ref,
            )
            if reference_exact is None and reference_error:
                print(f"⚠️ Reference object exact-match unavailable: {reference_error}")

        for idx, cand in enumerate(candidates):
            tm = self._convert_interaction_mesh_to_extract_frame(cand["mesh"], unit_scale=unit_scale)
            if tm is None:
                continue
            node_key = cand["node_key"] or f"object_{idx}"
            path = f"world/objects/{node_key}"
            color = [255, 160, 0]
            if node_key in saved_names:
                color = [255, 180, 80]
            if reference_name is not None and reference_name and reference_name in f"{cand['node_key']} {cand['geom_key']}":
                color = [255, 140, 0]
            is_reference_exact = bool(
                reference_exact is not None
                and cand["node_name"] == reference_exact["node_name"]
                and cand["geom_name"] == reference_exact["geom_name"]
            )
            if is_reference_exact:
                color = [255, 96, 0]
            rr.log(
                f"{path}/mesh",
                rr.Mesh3D(
                    vertex_positions=tm.vertices,
                    vertex_normals=tm.vertex_normals,
                    triangle_indices=tm.faces.astype(np.uint32),
                    albedo_factor=color,
                ),
                static=True,
            )
            self.scene_object_entries.append({
                "name": cand["node_key"],
                "node_name": cand["node_name"],
                "geom_name": cand["geom_name"],
                "path": path,
                "static_pose": np.asarray(cand["extract_pose"], dtype=float),
                "is_reference_exact": is_reference_exact,
                "uses_raw_world_pose": True,
            })
        print(f"✅ Scene objects uploaded: {len(self.scene_object_entries)} from {seq_glb}")

    def log_saved_scene_objects_static(
        self,
        saved_meta: dict,
        obj_mesh_override: str | None = None,
    ) -> None:
        self.scene_object_entries = []
        if obj_mesh_override is not None:
            raise ValueError(
                "Saved-scene Rerun reconstructs the complete saved scene; --obj_mesh is invalid"
            )
        names = np.asarray(
            saved_meta["scene_object_names"],
            dtype=object,
        ).reshape(-1)
        mesh_paths = np.asarray(
            saved_meta["scene_object_mesh_paths"],
            dtype=object,
        ).reshape(-1)
        auto_unit_scale = np.asarray(
            saved_meta["scene_object_auto_unit_scale"],
            dtype=bool,
        ).reshape(-1)
        if names.size <= 0 or mesh_paths.shape != names.shape or auto_unit_scale.shape != names.shape:
            raise ValueError(
                "Saved-scene Rerun requires one mesh and unit-scale flag for every scene object"
            )
        sanitized_names = [
            _sanitize_name(str(raw_name)) or f"object_{object_idx}"
            for object_idx, raw_name in enumerate(names)
        ]
        if len(set(sanitized_names)) != len(sanitized_names):
            raise ValueError("Saved scene object names must be unique after sanitization")

        for object_idx, (name, raw_path) in enumerate(
            zip(sanitized_names, mesh_paths)
        ):
            mesh_path = Path(str(raw_path)).expanduser()
            if not mesh_path.is_absolute():
                raise ValueError(
                    f"Saved mesh path must be absolute, got {raw_path!r}"
                )
            mesh_path = mesh_path.resolve()
            if not mesh_path.is_file():
                raise FileNotFoundError(
                    f"Saved scene object mesh does not exist: {mesh_path}"
                )
            tm = _smart_load_mesh(
                str(mesh_path),
                auto_unit_scale=bool(auto_unit_scale[object_idx]),
            )
            if tm is None:
                raise ValueError(f"Invalid saved scene object mesh: {mesh_path}")
            path = f"world/objects/{name}"
            color = [150, 150, 150] if name == "table" else [255, 140, 0]
            rr.log(
                f"{path}/mesh",
                rr.Mesh3D(
                    vertex_positions=np.asarray(tm.vertices, dtype=float),
                    vertex_normals=np.asarray(tm.vertex_normals, dtype=float),
                    triangle_indices=np.asarray(tm.faces, dtype=np.uint32),
                    albedo_factor=color,
                ),
                static=True,
            )
            self.scene_object_entries.append(
                {
                    "name": name,
                    "node_name": name,
                    "path": path,
                    "static_pose": np.eye(4, dtype=float),
                    "uses_raw_world_pose": False,
                    "scene_object_index": int(object_idx),
                }
            )
        print(
            f"✅ Saved scene meshes uploaded: {len(self.scene_object_entries)}"
        )

    def log_omomo_object_parts_static(
        self,
        saved_meta: dict,
        scale_reference_meta: dict,
        obj_mesh_override: str | None = None,
    ) -> None:
        self.scene_object_entries = []
        names = np.asarray(
            saved_meta.get("scene_object_names", ()),
            dtype=object,
        ).reshape(-1)
        mesh_paths = np.asarray(
            saved_meta.get("scene_object_mesh_paths", ()),
            dtype=object,
        ).reshape(-1)
        demo_scales = np.asarray(
            saved_meta.get("scene_object_demo_scale", ()),
            dtype=float,
        )
        active = np.asarray(
            saved_meta.get("scene_object_active", ()),
            dtype=bool,
        )
        reference_demo_scales = np.asarray(
            scale_reference_meta.get("scene_object_demo_scale", ()),
            dtype=float,
        )
        reference_active = np.asarray(
            scale_reference_meta.get("scene_object_active", ()),
            dtype=bool,
        )
        if names.size <= 0 or mesh_paths.shape != names.shape:
            raise ValueError(
                "OMOMO trajectory is missing per-part object names or mesh paths; "
                "regenerate it with main_pipeline.py"
            )
        if demo_scales.ndim != 2 or active.shape != demo_scales.shape or demo_scales.shape[0] != names.size:
            raise ValueError(
                "OMOMO trajectory has inconsistent per-frame object demo-scale/active metadata"
            )
        if (
            reference_demo_scales.ndim != 2
            or reference_active.shape != reference_demo_scales.shape
            or reference_demo_scales.shape[0] != names.size
        ):
            raise ValueError(
                "OMOMO full trajectory has inconsistent object demo-scale/active metadata"
            )
        if obj_mesh_override is not None and names.size != 1:
            raise ValueError(
                "--obj_mesh cannot replace an articulated OMOMO object with multiple parts"
            )

        for object_idx, (raw_name, raw_path) in enumerate(zip(names, mesh_paths)):
            name = _sanitize_name(str(raw_name)) or f"object_{object_idx}"
            mesh_path = (
                str(obj_mesh_override)
                if obj_mesh_override is not None
                else str(raw_path)
            )
            if not os.path.isabs(mesh_path):
                mesh_path = str(PROJECT_ROOT / mesh_path)
            mesh_path = os.path.abspath(mesh_path)
            if not os.path.isfile(mesh_path):
                raise FileNotFoundError(
                    f"OMOMO object mesh part does not exist: {mesh_path}"
                )
            tm = _load_omomo_material_sdf_zero_surface(mesh_path)

            part_scales = np.asarray(reference_demo_scales[object_idx], dtype=float)
            part_active = np.asarray(reference_active[object_idx], dtype=bool)
            valid_scale_indices = np.flatnonzero(
                part_active & np.isfinite(part_scales) & (part_scales > 0.0)
            )
            if valid_scale_indices.size <= 0:
                raise ValueError(
                    f"OMOMO object part {name!r} has no active positive scale"
                )
            reference_scale = float(part_scales[int(valid_scale_indices[0])])
            material_vertices = np.asarray(tm.vertices, dtype=float)
            material_mesh_center = np.mean(material_vertices, axis=0)
            baked_vertices = (
                material_vertices - material_mesh_center[None, :]
            ) * reference_scale

            path = f"world/objects/{name}"
            rr.log(
                f"{path}/mesh",
                rr.Mesh3D(
                    vertex_positions=baked_vertices,
                    vertex_normals=tm.vertex_normals,
                    triangle_indices=tm.faces.astype(np.uint32),
                    albedo_factor=[255, 160, 0],
                ),
                static=True,
            )
            self.scene_object_entries.append(
                {
                    "name": name,
                    "node_name": name,
                    "path": path,
                    "static_pose": np.eye(4, dtype=float),
                    "uses_raw_world_pose": False,
                    "omomo_material_mesh_center": material_mesh_center,
                    "omomo_reference_demo_scale": reference_scale,
                }
            )
        print(
            f"✅ OMOMO material-SDF zero surfaces uploaded: {len(self.scene_object_entries)}"
        )

    def _resolve_robot_mesh(self, mesh_path: str):
        """Resolve the exact mesh path produced by Pinocchio's URDF loader."""
        if not mesh_path:
            return None
        resolved = os.path.abspath(mesh_path.replace("file://", ""))
        return resolved if os.path.isfile(resolved) else None

    def log_robot_static(self):
        """
        [Static] 按 URDF 原生材质上传机器人所有 Link Mesh 到 Rerun。
        注意：Mesh3D 是 static，只上传一次；
             每帧只更新 Transform3D。
        """
        print("🛠️  Loading Robot Meshes...")
        self.robot_visual_colors = {geom.name: np.asarray(geom.meshColor, dtype=float) for geom in self.visual_model.geometryObjects}
        # Inline visual colors take precedence over a reused global material name.
        for link in ET.parse(self.urdf_path).getroot().findall("link"):
            for index, visual in enumerate(link.findall("visual")):
                color = visual.find("material/color")
                if color is not None:
                    name = f"{link.attrib['name']}_{index}"
                    if name not in self.robot_visual_colors:
                        raise ValueError(f"URDF visual material has no matching geometry: {name}")
                    self.robot_visual_colors[name] = np.fromstring(color.attrib["rgba"], sep=" ")

        ok = 0
        for geom in self.visual_model.geometryObjects:
            mesh_path = getattr(geom, "meshPath", None)
            real_path = self._resolve_robot_mesh(mesh_path)
            if real_path is None:
                continue

            tm = _smart_load_mesh(real_path)
            if tm is None:
                continue

            # 应用 URDF Visual Origin offset
            tm.apply_transform(geom.placement.homogeneous)

            # 基于 Joint 名字记录几何，使其使用对应关节的世界变换。
            joint_name = self.model.names[geom.parentJoint]
            rr.log(
                f"world/robot/{joint_name}/geometry_{geom.name}",
                rr.Mesh3D(
                    vertex_positions=tm.vertices,
                    vertex_normals=tm.vertex_normals,
                    triangle_indices=tm.faces.astype(np.uint32),
                    albedo_factor=self.robot_visual_colors[geom.name],
                ),
                static=True
            )
            ok += 1

        print(f"✅ Robot geometry uploaded: {ok} meshes")


    def run(self, seq_name: str, data_root: str, obj_mesh_override: str | None,
            traj_override: str | None = None,
            max_frames: int | None = None, start_frame: int = 0,
            presentation_mode: bool = False,
            source_root: str | None = None,
            omomo_split: str | None = None,
            omomo_intermimic_root: str | None = None,
            grab: bool = False,
            grab_model_path: str | None = None,
            trajectory_kind: str = "opt",
            save_rrd: str | None = None):
        robot_key = detect_robot_key(self.urdf_path)
        traj_root = data_root
        opt_path = _resolve_rerun_trajectory_path(
            traj_root,
            seq_name,
            traj_override,
            robot_key=robot_key,
            trajectory_kind=trajectory_kind,
        )
        if not os.path.exists(opt_path):
            print(f"❌ 找不到优化结果: {opt_path}")
            return
        saved_traj_meta = _load_saved_object_meta(opt_path)
        source_traj_meta = dict(saved_traj_meta)
        source_dataset = (_meta_text(saved_traj_meta, "source_dataset") or "").upper()
        is_authored = _meta_text(saved_traj_meta, "artifact_kind") == "authored_pickup_prefix_opt_v1"
        if is_authored and source_dataset != "HUMOTO":
            raise ValueError("Authored pickup artifacts require source_dataset=HUMOTO")
        is_humoto = source_dataset == "HUMOTO"
        is_omomo = source_dataset == "OMOMO"
        is_lafan1 = source_dataset == "LAFAN1"
        is_grab = bool(grab) or source_dataset == "GRAB"
        gt_root = str(SOURCE_ROOTS[source_dataset.lower()]) if source_root is None else os.path.abspath(os.path.expanduser(source_root))
        scene_scaled_effective = False
        if is_humoto or is_omomo or is_grab:
            scene_scaled_effective = _rerun_scene_scaled_contract(saved_traj_meta, dataset="GRAB" if is_grab else source_dataset)
        is_macro_only = bool(
            _meta_scalar_int(saved_traj_meta, "macro_only") or False
        )
        if is_humoto or is_omomo or is_grab:
            source_traj_meta = _normalize_scene_object_meta(
                source_traj_meta,
                label=f"{source_dataset} full trajectory",
                dataset=source_dataset,
            )
            saved_traj_meta = dict(source_traj_meta)
        if is_lafan1:
            validate_macro_artifact(
                opt_path,
                expected_dataset="LAFAN1",
                expected_sequence=(
                    _meta_text(saved_traj_meta, "source_seq_name")
                    or seq_name
                ),
                expected_robot_sha256=sha256_file(self.urdf_path),
                verify_source_and_robot_files=False,
                require_source_sole_stick_schedule=False,
                allow_partial_window=True,
            )

        # Authored trajectories carry their complete scene; no source-human targets exist.
        if is_authored:
            gt_data = {}
        elif is_lafan1:
            if _meta_text(saved_traj_meta, "source_path") is None:
                raise KeyError(
                    "LAFAN1 Macro artifact is missing source_path"
                )
            source_seq_name = _meta_text(saved_traj_meta, "source_seq_name") or seq_name
            source_path = str(Path(gt_root) / "bvh" / f"{source_seq_name}.bvh")
            if not Path(source_path).is_file():
                raise FileNotFoundError(f"LAFAN1 source does not exist: {source_path}")
            saved_source_sha256 = _meta_text(saved_traj_meta, "source_sha256")
            if saved_source_sha256 is None:
                raise KeyError("LAFAN1 artifact is missing source_sha256")
            if sha256_file(source_path) != saved_source_sha256:
                raise ValueError(f"LAFAN1 source does not match the trajectory: {source_path}")
            gt_data = load_lafan1_bvh_file(source_path)
            source_seq_name = str(gt_data["source_seq_name"])
            if source_seq_name != (
                _meta_text(saved_traj_meta, "source_seq_name") or seq_name
            ):
                raise ValueError(
                    "LAFAN1 source sequence does not match the trajectory"
                )
            print(
                "ℹ️ LAFAN1 source loaded: "
                f"path={Path(source_path).resolve()} seq={source_seq_name}"
            )
        elif is_omomo:
            if scene_scaled_effective:
                _require_current_scene_reconstruction_contract(source_traj_meta, dataset="OMOMO")
            _require_current_omomo_hand_contract(source_traj_meta)
            source_seq_name = _meta_text(saved_traj_meta, "source_seq_name") or seq_name
            source_split = (
                str(omomo_split)
                if omomo_split is not None
                else _meta_text(saved_traj_meta, "omomo_split")
            )
            if source_split not in ("train", "test"):
                raise ValueError(
                    "OMOMO trajectory is missing omomo_split; "
                    "regenerate it with the current main pipeline"
                )
            try:
                record_idx, gt_data = load_omomo_sequence(
                    gt_root,
                    source_split,
                    source_seq_name,
                    intermimic_root=str(Path(gt_root) / "intermimic") if omomo_intermimic_root is None else omomo_intermimic_root,
                    source_fps=30.0,
                )
            except Exception as e:
                print(f"❌ OMOMO source load failed: root={gt_root} split={omomo_split} seq={source_seq_name} ({e})")
                return
            if scene_scaled_effective:
                target_height_m = _meta_scalar_float(source_traj_meta, "omomo_target_robot_height_m")
                if target_height_m is None:
                    raise ValueError("OMOMO trajectory is missing its scene reconstruction height contract; regenerate it")
                gt_data = reconstruct_omomo_scene_for_robot(gt_data, target_robot_height_m=float(target_height_m))
            print(f"ℹ️ OMOMO source loaded: root={gt_root} split={source_split} index={record_idx} seq={source_seq_name}")
            if os.path.abspath(gt_root) != os.path.abspath(traj_root):
                print(f"ℹ️ OMOMO source root: {gt_root}")
                print(f"ℹ️ Traj root kept at: {traj_root}")
        elif is_grab:
            source_seq_name = _meta_text(saved_traj_meta, "source_seq_name") or seq_name
            try:
                resolved_seq_name, gt_data = load_grab_sequence(
                    gt_root,
                    source_seq_name,
                    model_path=str(Path(gt_root) / "smplx_models") if grab_model_path is None else grab_model_path,
                )
            except Exception as e:
                print(f"❌ GRAB source load failed: root={gt_root} seq={source_seq_name} ({e})")
                return
            if scene_scaled_effective:
                _require_current_scene_reconstruction_contract(source_traj_meta, dataset="GRAB")
                target_height_m = _meta_scalar_float(source_traj_meta, "grab_target_robot_height_m")
                if target_height_m is None:
                    raise ValueError("GRAB trajectory is missing its shared-anchor scene height contract; regenerate it")
                gt_data = reconstruct_grab_scene_for_robot(gt_data, target_robot_height_m=float(target_height_m))
            print(f"ℹ️ GRAB source loaded: root={gt_root} seq={resolved_seq_name}")
        elif is_humoto:
            if os.path.abspath(gt_root) != os.path.abspath(traj_root):
                print(f"ℹ️ GT root resolved to: {gt_root}")
                print(f"ℹ️ Traj root kept at: {traj_root}")
            loader = HumotoDataLoader(gt_root)
            gt_data = loader.load_sequence(seq_name)
            if scene_scaled_effective:
                _require_current_scene_reconstruction_contract(source_traj_meta, dataset="HUMOTO")
                source_height_m = _meta_scalar_float(source_traj_meta, "humoto_source_height_m")
                target_height_m = _meta_scalar_float(source_traj_meta, "humoto_target_robot_height_m")
                if source_height_m is None or target_height_m is None:
                    raise ValueError("HUMOTO trajectory is missing its shared-anchor scene height contract; regenerate it")
                gt_data = reconstruct_humoto_scene_for_robot(gt_data, source_height_m=float(source_height_m), target_robot_height_m=float(target_height_m))
        else:
            raise ValueError(f"Unsupported trajectory source_dataset={source_dataset!r}")

        # 1b) Wrist axes follow the same dataset contract as main_pipeline.
        body_scaler_viz = None
        wrist_axis_map = None
        ReferenceTargetBuilder = None
        if not is_authored:
            try:
                from motion.reference_targets import ReferenceTargetBuilder
            except Exception as e:
                print(f"⚠️ BodyScaler 导入失败: {e}，target 球将不显示")
        if ReferenceTargetBuilder is not None:
            if is_lafan1:
                wrist_axis_map = ReferenceTargetBuilder.dedicated_wrist_axis_map(
                    "lafan1"
                )
            elif is_omomo:
                wrist_axis_map = ReferenceTargetBuilder.dedicated_wrist_axis_map("omomo")
            elif is_grab:
                wrist_axis_map = ReferenceTargetBuilder.dedicated_wrist_axis_map("grab")
            else:
                wrist_axis_map = ReferenceTargetBuilder.dedicated_wrist_axis_map("humoto")


        robot_traj = _load_rerun_trajectory_array(opt_path, self.model)
        if robot_traj.ndim != 2 or robot_traj.shape[1] != self.model.nq:
            detail = ""
            if is_omomo:
                detail = (
                    " OMOMO trajectories must be regenerated with the dexterous-hand "
                    "Stage1 model; Rerun does not discard or remap joints."
                )
            raise ValueError(
                f"Trajectory configuration width {robot_traj.shape} does not match "
                f"Rerun robot model nq={self.model.nq} ({self.urdf_path}).{detail}"
            )
        total_frames = len(robot_traj)
        if is_authored:
            _validate_authored_trajectory_meta(source_traj_meta, total_frames)
        if total_frames <= 0:
            print("❌ 轨迹为空")
            return
        traj_frame_start = _meta_scalar_int(saved_traj_meta, "frame_start")
        if traj_frame_start is None:
            traj_frame_start = 0
        start_frame = max(0, min(int(start_frame), total_frames - 1))
        end_frame = total_frames if max_frames is None else min(total_frames, start_frame + max(1, int(max_frames)))
        saved_traj_meta = _align_saved_meta_to_view(
            saved_traj_meta,
            source_total_frames=total_frames,
            source_frame_start=int(traj_frame_start),
            view_start=int(start_frame),
            view_end=int(end_frame),
            label="trajectory",
        )
        robot_traj = robot_traj[start_frame:end_frame]
        num_frames = len(robot_traj)
        view_frame_start = int(traj_frame_start + start_frame)

        viz_target_sequence = gt_data
        viz_target_view_start = int(view_frame_start)
        viz_retimed_window_start = 0
        viz_retime_source_indices = None
        viz_timing_map = None
        viz_world_transform = np.eye(4, dtype=float)
        viz_reference_sequence = gt_data
        retimed_window_start = _meta_scalar_int(source_traj_meta, "retimed_window_start")
        retimed_window_end = _meta_scalar_int(source_traj_meta, "retimed_window_end")
        target_fps_meta = _meta_scalar_float(source_traj_meta, "fps")
        if target_fps_meta is not None and retimed_window_start is not None and retimed_window_end is not None:
            retimed_full, retime_source_indices_full = retime_sequence_data(
                gt_data,
                target_fps=float(target_fps_meta),
            )
            retimed_window_start = max(0, min(int(retimed_window_start), len(retimed_full["pelvis_T"])))
            retimed_window_end = max(retimed_window_start, min(int(retimed_window_end), len(retimed_full["pelvis_T"])))
            if int(retimed_window_end - retimed_window_start) == int(total_frames):
                viz_target_sequence = slice_sequence_data(retimed_full, retimed_window_start, retimed_window_end)
                viz_target_view_start = int(start_frame)
                viz_retimed_window_start = int(retimed_window_start)
                viz_retime_source_indices = np.asarray(retime_source_indices_full, dtype=float)
                viz_reference_sequence = retimed_full
                timing_start = int(retimed_window_start + start_frame)
                timing_end = int(retimed_window_start + end_frame)
                viz_timing_map = viz_retime_source_indices[timing_start:timing_end]
            else:
                print(
                    "⚠️ retime metadata 与轨迹长度不一致，隐藏 BodyScaler target: "
                    f"retimed_window=({retimed_window_start},{retimed_window_end}), traj_len={total_frames}"
                )
                ReferenceTargetBuilder = None
        world_T_meta = source_traj_meta.get("world_canonical_heading_transform", None)
        if world_T_meta is not None:
            try:
                world_T_arr = np.asarray(world_T_meta, dtype=float)
                if world_T_arr.shape == (4, 4):
                    viz_world_transform = world_T_arr
            except Exception:
                pass
        apply_world_transform_to_targets = None
        if not is_authored:
            try:
                from main_pipeline import _apply_world_transform_to_targets
                apply_world_transform_to_targets = _apply_world_transform_to_targets
            except Exception as e:
                print(f"⚠️ world transform helper 导入失败: {e}，target 球将不显示")
                ReferenceTargetBuilder = None
                apply_world_transform_to_targets = None

        omomo_object_parts = ()
        if ReferenceTargetBuilder is not None:
            try:
                if is_omomo:
                    omomo_object_parts = omomo_object_geometry_parts(gt_root, viz_target_sequence)
                body_scaler_kwargs = {
                    "wrist_axis_map": wrist_axis_map,
                    "sequence_data": viz_target_sequence,
                    "reference_sequence_data": viz_reference_sequence,
                    "source_foot_state_sequence_data": viz_reference_sequence,
                }
                if is_lafan1:
                    body_scaler_kwargs["body_axis_map"] = (
                        ReferenceTargetBuilder.dedicated_body_axis_map("lafan1")
                    )
                body_scaler_viz = ReferenceTargetBuilder(self.urdf_path, **body_scaler_kwargs)
            except Exception as e:
                print(f"⚠️ BodyScaler 初始化失败: {e}，target 球将不显示")
                body_scaler_viz = None

        def _make_viz_targets(saved_local_idx: int):
            if body_scaler_viz is None:
                return None
            target_len = int(len(viz_target_sequence.get("pelvis_T", [])))
            if target_len <= 0:
                return None
            local_idx = int(np.clip(int(saved_local_idx), 0, target_len - 1))
            if is_lafan1:
                frame = build_lafan1_macro_frame(
                    viz_target_sequence,
                    local_idx,
                )
            elif is_omomo:
                frame = build_omomo_pipeline_frame(
                    viz_target_sequence,
                    local_idx,
                )
            else:
                frame = build_environment_pipeline_frame(
                    viz_target_sequence,
                    local_idx,
                )
            if viz_retime_source_indices is not None:
                retimed_frame_idx = int(viz_retimed_window_start + local_idx)
                frame["retimed_frame_index"] = retimed_frame_idx
                if 0 <= retimed_frame_idx < len(viz_retime_source_indices):
                    frame["frame_index"] = int(round(float(viz_retime_source_indices[retimed_frame_idx])))
            targets = body_scaler_viz.generate_target_frame(frame)
            if is_lafan1:
                for side in ("l", "r"):
                    if targets.get(f"{side}_wrist_scaled_ref", None) is None:
                        raise ValueError(f"LAFAN1 scale mode requires {side}_wrist_scaled_ref")
                    targets[f"{side}_configuration_track_state"] = "scale"
                    targets[f"{side}_configuration_track_alpha"] = 0.0
            if is_omomo:
                targets["object_name"] = str(viz_target_sequence.get("object_name", ""))
                targets["scene_object_names"] = np.asarray(
                    [part["name"] for part in omomo_object_parts],
                    dtype=str,
                )
                targets["scene_object_mesh_paths"] = np.asarray(
                    [part["mesh_path"] for part in omomo_object_parts],
                    dtype=str,
                )
                targets["scene_object_poses"] = np.stack(
                    [
                        np.asarray(part["poses"][local_idx], dtype=float)
                        for part in omomo_object_parts
                    ],
                    axis=0,
                )
                targets["scene_object_scales"] = np.asarray(
                    [
                        float(part["scales"][local_idx])
                        for part in omomo_object_parts
                    ],
                    dtype=float,
                )
                targets["scene_object_active"] = np.asarray(
                    [
                        bool(part["valid"][local_idx])
                        for part in omomo_object_parts
                    ],
                    dtype=bool,
                )
                targets["scene_object_auto_unit_scale"] = np.zeros(
                    (len(omomo_object_parts),),
                    dtype=bool,
                )
            if apply_world_transform_to_targets is not None:
                apply_world_transform_to_targets([targets], viz_world_transform)
            return targets

        debug_data_raw = load_trajectory_debug(opt_path)
        debug_len = _debug_data_time_length(debug_data_raw)
        if debug_len is not None and debug_len != total_frames:
            raise ValueError(f"Embedded diagnostics do not match the trajectory: {debug_len} != {total_frames}")
        debug_data = _trim_debug_data_to_view(debug_data_raw, total_frames, start_frame, end_frame) if debug_data_raw else None
        finger_tracking = _validated_finger_tracking(debug_data)
        if not presentation_mode and finger_tracking is None and not is_macro_only:
            print("ℹ️ 此轨迹没有完整的内嵌 refine 指尖任务记录；不把其他阶段或重建的点标为跟踪目标。")
        merged_object_meta = dict(saved_traj_meta)
        saved_scene_names = []
        saved_name_value = merged_object_meta.get("object_names", None)
        if saved_name_value is None:
            saved_name_value = merged_object_meta.get("scene_object_names", None)
        if saved_name_value is not None:
            try:
                saved_scene_names = [
                    _sanitize_name(str(x))
                    for x in np.asarray(saved_name_value, dtype=object).reshape(-1).tolist()
                ]
            except Exception:
                saved_scene_names = []
        timing_map = viz_timing_map

        stage12_traj = None
        stage12_macro = None
        stage12_label = "OMOMO decouple (neutral hand)" if is_omomo else "decouple"
        main_trajectory_kind = str(
            trajectory_kind
        ).strip().lower()
        if is_macro_only or main_trajectory_kind in ("macro", "stage12"):
            stage12_path = ""
        elif traj_override is not None and os.path.basename(traj_override) == "decouple.npz":
            stage12_path = traj_override
        else:
            stage12_path = str(Path(opt_path).with_name(Path(resolve_decouple_trajectory_path(traj_root, seq_name, robot_key=robot_key)).name))
        if os.path.exists(stage12_path):
            try:
                stage12_traj = _load_rerun_trajectory_array(stage12_path, self.model)
                stage12_traj = stage12_traj[start_frame:end_frame]
                stage12_macro = BodyRetargeter(self.urdf_path)
                print(f"ℹ️ Loaded {stage12_label} trajectory: {stage12_path}")
                opt_mtime = _fmt_mtime(opt_path)
                stage12_mtime = _fmt_mtime(stage12_path)
                if os.path.getmtime(stage12_path) - os.path.getmtime(opt_path) > 1.0:
                    print(
                        f"⚠️ {stage12_label} 与 refine 不是同一轮产物: "
                        f"refine={opt_mtime}, decouple={stage12_mtime}. "
                        "橙线和当前手模型可能不会一致。"
                    )
            except Exception as e:
                print(f"⚠️ {stage12_label} 轨迹加载失败: {stage12_path} ({e})")
                stage12_traj = None
                stage12_macro = None

        if rr is None:
            raise ModuleNotFoundError("Install rerun-sdk to visualize a trajectory")
        rr.init("G1_Retargeting_World", spawn=save_rrd is None)
        if save_rrd is not None:
            os.makedirs(os.path.dirname(os.path.abspath(save_rrd)), exist_ok=True)
            rr.save(save_rrd)

        # ✅ 使用 Z-up 世界（Rerun 的默认可视化坐标）。我们明确规定：+X 向前。
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP)

        # 明确画出全局坐标轴：X红（forward），Y绿（left），Z蓝（up）
        rr.log(
            "world/origin",
            rr.Arrows3D(
                vectors=[[0.6, 0, 0], [0, 0.6, 0], [0, 0, 0.6]],
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]
            ),
            static=True
        )
        rr.log("world/label", rr.TextDocument("World axes: +X forward (red), +Y left (green), +Z up (blue)"), static=True)

        if is_lafan1:
            self.scene_object_entries = []
        elif is_omomo:
            self.log_omomo_object_parts_static(
                merged_object_meta,
                scale_reference_meta=source_traj_meta,
                obj_mesh_override=obj_mesh_override,
            )
        elif is_grab or is_authored:
            self.log_saved_scene_objects_static(
                merged_object_meta,
                obj_mesh_override=obj_mesh_override,
            )
        else:
            self.log_scene_objects_static(
                seq_name,
                gt_root,
                gt_data=gt_data,
                saved_meta=merged_object_meta,
                obj_mesh_override=obj_mesh_override,
            )

        self.log_robot_static()
        if not is_lafan1:
            rr.log(
                "world/object_origin/axes",
                rr.Arrows3D(
                    vectors=[
                        [0.08, 0, 0],
                        [0, 0.08, 0],
                        [0, 0, 0.08],
                    ],
                    colors=[
                        [255, 0, 0],
                        [0, 255, 0],
                        [0, 0, 255],
                    ],
                ),
                static=True,
            )
            rr.log(
                "world/object_origin/point",
                rr.Points3D(
                    [[0.0, 0.0, 0.0]],
                    radii=[0.012],
                    colors=[[255, 255, 255]],
                ),
                static=True,
            )
        if not presentation_mode and not is_authored:
            rr.log(
                "world/target_legend",
                rr.TextDocument(
                    "Refine fingertip tasks: magenta=thumb world target, yellow=index world target, cyan=wrist-local shape target in the current robot hand frame; only enabled task components are shown. White lines are actual fingertip residuals. Targets unavailable when this trajectory has no embedded task diagnostics."
                ),
                static=True,
            )
            if not is_macro_only:
                rr.log(
                    "world/decouple_hand_legend",
                    rr.TextDocument(
                        f"{stage12_label} hand debug: orange=palm normal (-x), cyan=finger forward (-y), white=decouple wrist origin"
                    ),
                    static=True,
                )

        # foot seq for status
        l_foot_seq = _pick(gt_data, "l_foot_gt", "l_foot_T")
        r_foot_seq = _pick(gt_data, "r_foot_gt", "r_foot_T")

        print(f"▶️  Playing {num_frames} frames...")


        for t in range(num_frames):
            _set_frame_time(t)
            obj_mat = None
            frame_idx = None if is_authored else _resolve_display_frame_idx(
                t,
                len(gt_data['pelvis_T']),
                frame_start=view_frame_start,
                timing_map=timing_map,
            )


            q = robot_traj[t]
            pin.forwardKinematics(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)

            for i in range(1, self.model.njoints):
                joint_name = self.model.names[i]
                M = self.data.oMi[i]  # 获取 Joint 在世界中的位姿
                rr.log(
                    f"world/robot/{joint_name}",
                    rr.Transform3D(translation=M.translation, mat3x3=M.rotation)
                )


            viz_targets = _make_viz_targets(viz_target_view_start + t)

            if (not presentation_mode) and is_macro_only:
                target_specs = (
                    (
                        "pelvis",
                        "pelvis_tgt",
                        "target_pelvis_T",
                        [255, 255, 255],
                    ),
                    (
                        "left_foot",
                        "l_foot_tgt",
                        "target_l_foot_sole_T",
                        [0, 220, 255],
                    ),
                    (
                        "right_foot",
                        "r_foot_tgt",
                        "target_r_foot_sole_T",
                        [0, 255, 120],
                    ),
                    (
                        "left_wrist",
                        "l_wrist_tgt",
                        "target_l_wrist_T",
                        [255, 0, 255],
                    ),
                    (
                        "right_wrist",
                        "r_wrist_tgt",
                        "target_r_wrist_T",
                        [255, 215, 0],
                    ),
                )
                for (
                    label,
                    debug_key,
                    pose_key,
                    color,
                ) in target_specs:
                    target_point = None
                    target_pose = None
                    debug_value = _container_get(debug_data, debug_key)
                    if debug_value is not None:
                        debug_array = np.asarray(debug_value, dtype=float)
                        if (
                            debug_array.ndim == 2
                            and t < debug_array.shape[0]
                        ):
                            target_point = debug_array[t]
                    pose_value = source_traj_meta.get(pose_key, None)
                    pose_idx = int(start_frame + t)
                    if pose_value is not None:
                        pose_array = np.asarray(pose_value, dtype=float)
                        if (
                            pose_array.ndim == 3
                            and pose_idx < pose_array.shape[0]
                        ):
                            target_pose = pose_array[pose_idx]
                            if target_point is None:
                                target_point = target_pose[:3, 3]
                    if (
                        target_point is not None
                        and np.all(np.isfinite(target_point))
                    ):
                        rr.log(
                            f"world/macro_targets/{label}",
                            rr.Points3D(
                                [target_point],
                                radii=[0.012],
                                colors=[color],
                            ),
                        )
                    orientation_active = True
                    if label in ("left_foot", "right_foot"):
                        side_key = "l" if label == "left_foot" else "r"
                        active_value = source_traj_meta.get(
                            f"target_{side_key}_foot_orientation_active",
                            None,
                        )
                        if active_value is not None:
                            active_array = np.asarray(
                                active_value,
                                dtype=bool,
                            ).reshape(-1)
                            orientation_active = bool(
                                pose_idx < active_array.size
                                and active_array[pose_idx]
                            )
                    if (
                        target_pose is not None
                        and orientation_active
                        and label
                        in (
                            "left_foot",
                            "right_foot",
                            "left_wrist",
                            "right_wrist",
                        )
                    ):
                        rr.log(
                            f"world/macro_targets/{label}_frame",
                            rr.Transform3D(
                                translation=target_pose[:3, 3],
                                mat3x3=target_pose[:3, :3],
                            ),
                        )
                for (
                    label,
                    point_key,
                    active_key,
                    color,
                ) in (
                    (
                        "left_heel",
                        "target_l_foot_heel_pos",
                        "target_l_foot_detail_active",
                        [0, 170, 220],
                    ),
                    (
                        "left_toe",
                        "target_l_foot_toe_pos",
                        "target_l_foot_detail_active",
                        [80, 230, 255],
                    ),
                    (
                        "right_heel",
                        "target_r_foot_heel_pos",
                        "target_r_foot_detail_active",
                        [0, 210, 90],
                    ),
                    (
                        "right_toe",
                        "target_r_foot_toe_pos",
                        "target_r_foot_detail_active",
                        [90, 255, 160],
                    ),
                ):
                    point_value = source_traj_meta.get(point_key, None)
                    active_value = source_traj_meta.get(active_key, None)
                    if point_value is None or active_value is None:
                        continue
                    point_array = np.asarray(point_value, dtype=float)
                    active_array = np.asarray(
                        active_value,
                        dtype=bool,
                    ).reshape(-1)
                    point_idx = int(start_frame + t)
                    if (
                        point_array.ndim != 2
                        or point_array.shape[1] != 3
                        or point_idx >= point_array.shape[0]
                        or point_idx >= active_array.size
                        or not active_array[point_idx]
                        or not np.all(np.isfinite(point_array[point_idx]))
                    ):
                        continue
                    rr.log(
                        f"world/macro_targets/{label}",
                        rr.Points3D(
                            [point_array[point_idx]],
                            radii=[0.009],
                            colors=[color],
                        ),
                    )

            if (not presentation_mode) and stage12_traj is not None and stage12_macro is not None and t < len(stage12_traj):
                pin.forwardKinematics(stage12_macro.model, stage12_macro.data, stage12_traj[t])
                pin.updateFramePlacements(stage12_macro.model, stage12_macro.data)
                for side, hand_key in [("l", "l_hand"), ("r", "r_hand")]:
                    hand_id = stage12_macro.ids.get(hand_key, None)
                    if hand_id is None:
                        continue
                    M_stage12 = stage12_macro.data.oMf[hand_id]
                    palm_origin = None
                    if viz_targets is not None:
                        palm_local = viz_targets.get(f"{side}_palm_proxy_local", None)
                        if palm_local is not None:
                            palm_origin = (
                                np.asarray(M_stage12.translation, dtype=float) +
                                np.asarray(M_stage12.rotation, dtype=float) @ np.asarray(palm_local, dtype=float)
                            )
                    _log_hand_semantic_arrows(
                        f"world/decouple_hands/{side}",
                        M_stage12.translation,
                        M_stage12.rotation,
                        scale=0.09,
                        palm_origin=palm_origin,
                    )

            # --- B) 物体 transform：优先使用保存下来的 object metadata ---
            object_quat_order = _quat_order_from_container(merged_object_meta, "object_quat_order")
            scene_object_quat_order = _quat_order_from_container(merged_object_meta, "scene_object_quat_order")
            object_pos_all = merged_object_meta.get("object_pos", None)
            object_quat_all = merged_object_meta.get("object_quat", None)
            for entry in self.scene_object_entries:
                T_world = np.asarray(entry["static_pose"], dtype=float)
                matched = False
                scene_object_idx = entry.get("scene_object_index", None)

                if (
                    object_pos_all is not None
                    and object_quat_all is not None
                    and entry["name"] in saved_scene_names
                ):
                    object_idx = saved_scene_names.index(entry["name"])
                    pos_arr = np.asarray(object_pos_all)
                    quat_arr = np.asarray(object_quat_all)
                    if (
                        pos_arr.ndim == 3
                        and quat_arr.ndim == 3
                        and t < pos_arr.shape[0]
                        and object_idx < pos_arr.shape[1]
                    ):
                        T_world = np.eye(4, dtype=float)
                        T_world[:3, :3] = _quat_to_mat3(
                            np.asarray(quat_arr[t, object_idx], dtype=float),
                            order=object_quat_order,
                        )
                        T_world[:3, 3] = np.asarray(pos_arr[t, object_idx], dtype=float)
                        matched = True
                        if is_humoto or is_omomo or is_grab:
                            scene_object_idx = int(object_idx)

                scene_pos = merged_object_meta.get("scene_object_pos", None)
                scene_quat = merged_object_meta.get("scene_object_quat", None)
                if (not matched) and scene_pos is not None and scene_quat is not None and len(saved_scene_names) > 0:
                    if entry["name"] in saved_scene_names:
                        idx_scene = saved_scene_names.index(entry["name"])
                        if idx_scene < np.asarray(scene_pos).shape[0] and t < np.asarray(scene_pos).shape[1]:
                            T_world = np.eye(4, dtype=float)
                            T_world[:3, :3] = _quat_to_mat3(
                                np.asarray(scene_quat[idx_scene, t], dtype=float),
                                order=scene_object_quat_order,
                            )
                            T_world[:3, 3] = np.asarray(scene_pos[idx_scene, t], dtype=float)
                            matched = True
                            scene_object_idx = int(idx_scene)

                if not matched and bool(entry.get("uses_raw_world_pose", False)):
                    T_world = np.asarray(viz_world_transform, dtype=float) @ T_world

                transform_scale = None
                if is_omomo:
                    if scene_object_idx is None:
                        raise ValueError(
                            f"OMOMO object part {entry['name']!r} has no saved pose track"
                        )
                    scale_arr = np.asarray(
                        merged_object_meta["scene_object_demo_scale"],
                        dtype=float,
                    )
                    active_arr = np.asarray(
                        merged_object_meta["scene_object_active"],
                        dtype=bool,
                    )
                    scale = float(scale_arr[scene_object_idx, t])
                    is_active = bool(active_arr[scene_object_idx, t])
                    if is_active and (not np.isfinite(scale) or scale <= 0.0):
                        raise ValueError(
                            f"OMOMO object part {entry['name']!r} has invalid active demo scale={scale}"
                        )
                    reference_scale = float(entry["omomo_reference_demo_scale"])
                    material_mesh_center = np.asarray(
                        entry["omomo_material_mesh_center"],
                        dtype=float,
                    )
                    T_world[:3, 3] += (
                        T_world[:3, :3] @ (scale * material_mesh_center)
                    )
                    transform_scale = (
                        scale / reference_scale
                        if is_active
                        else 0.0
                    )
                elif is_humoto or is_grab:
                    if not matched or scene_object_idx is None:
                        raise ValueError(
                            f"{source_dataset} object {entry['name']!r} has no saved pose track"
                        )
                    scale_arr = np.asarray(
                        merged_object_meta["scene_object_demo_scale"],
                        dtype=float,
                    )
                    active_arr = np.asarray(
                        merged_object_meta["scene_object_active"],
                        dtype=bool,
                    )
                    scale = float(scale_arr[int(scene_object_idx), t])
                    is_active = bool(active_arr[int(scene_object_idx), t])
                    if is_active and (not np.isfinite(scale) or scale <= 0.0):
                        raise ValueError(
                            f"{source_dataset} object {entry['name']!r} has invalid active scale={scale}"
                        )
                    transform_scale = scale if is_active else 0.0

                rr.log(
                    entry["path"],
                    rr.Transform3D(
                        translation=T_world[:3, 3],
                        mat3x3=T_world[:3, :3],
                        scale=transform_scale,
                    )
                )

            saved_omomo_object_pose = None
            if is_omomo and object_pos_all is not None and object_quat_all is not None:
                pos_arr = np.asarray(object_pos_all, dtype=float)
                quat_arr = np.asarray(object_quat_all, dtype=float)
                if (
                    pos_arr.ndim == 2
                    and quat_arr.ndim == 2
                    and t < pos_arr.shape[0]
                    and t < quat_arr.shape[0]
                ):
                    saved_omomo_object_pose = np.eye(4, dtype=float)
                    saved_omomo_object_pose[:3, :3] = _quat_to_mat3(
                        quat_arr[t],
                        order=object_quat_order,
                    )
                    saved_omomo_object_pose[:3, 3] = pos_arr[t]

            if saved_omomo_object_pose is not None:
                obj_mat = saved_omomo_object_pose
                rr.log(
                    "world/object_origin",
                    rr.Transform3D(translation=obj_mat[:3, 3], mat3x3=obj_mat[:3, :3]),
                )
            elif (
                debug_data is not None
                and _container_get(debug_data, 'obj_pose') is not None
                and t < len(np.asarray(_container_get(debug_data, 'obj_pose')))
            ):
                obj_flat = np.asarray(_container_get(debug_data, 'obj_pose')[t], dtype=float).reshape(-1)
                obj_mat = obj_flat.reshape(4, 4)
                rr.log(
                    "world/object_origin" if is_omomo else "world/reference_object_origin",
                    rr.Transform3D(translation=obj_mat[:3, 3], mat3x3=obj_mat[:3, :3])
                )
            elif viz_targets is not None and viz_targets.get('obj_pose') is not None:
                obj_mat = viz_targets['obj_pose']
                rr.log(
                    "world/object_origin",
                    rr.Transform3D(translation=obj_mat[:3, 3], mat3x3=obj_mat[:3, :3])
                )
            else:
                obj_seq = _pick(gt_data, "obj_traj", "obj_T")
                if obj_seq is not None:
                    idx = min(frame_idx, len(obj_seq) - 1)
                    obj_mat = obj_seq[idx]
                    rr.log(
                        "world/object_origin",
                        rr.Transform3D(translation=obj_mat[:3, 3], mat3x3=obj_mat[:3, :3])
                    )
                
            # Each displayed component is the actual world or wrist-local task at this frame.
            if not presentation_mode and finger_tracking is not None:
                for side, finger, space, target, actual, weight in _finger_tracking_points(finger_tracking, t):
                    path = f"world/targets/{side.lower()}_{finger}_{space}"
                    color = [0, 220, 255] if space == "local" else [255, 0, 255] if finger == "thumb" else [255, 255, 0]
                    if weight > 0.0:
                        rr.log(path, rr.Points3D([target], radii=[0.010], colors=[color], labels=[f"{side} {finger} {space}"]))
                        rr.log(path + "/residual", rr.LineStrips3D([np.vstack([actual, target])], colors=[[255, 255, 255]]))
                    else:
                        rr.log(path, rr.Clear(recursive=True))


            contact_str = "Unknown"
            if l_foot_seq is not None and r_foot_seq is not None:
                li = min(frame_idx, len(l_foot_seq) - 1)
                ri = min(frame_idx, len(r_foot_seq) - 1)
                l_h = float(l_foot_seq[li][2, 3])
                r_h = float(r_foot_seq[ri][2, 3])

                contact_str = "Double Support"
                if l_h < 0.05 and r_h > 0.05:
                    contact_str = "Left Stance"
                elif r_h < 0.05 and l_h > 0.05:
                    contact_str = "Right Stance"

            if not presentation_mode:
                status = f"Phase: {saved_traj_meta['authored_phase'][t]}" if is_authored else f"State: {contact_str}"
                rr.log("world/status", rr.TextDocument(f"Frame: {view_frame_start + t if is_authored else t}\n{status}"))

        try:
            rr.disconnect()
        except Exception:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Visualize the complete refined DexWeave trajectory and its source scene in Rerun.",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples (run from the repository root):
  python scripts/utils/rerun_visualizer.py --dataset humoto --seq carry_laptop_in_left_hand_while_walking-244
  python scripts/utils/rerun_visualizer.py --dataset grab --seq s1/mug_drink_1
  python scripts/utils/rerun_visualizer.py --dataset omomo --seq sub3_largebox_003 --presentation_mode
  python scripts/utils/rerun_visualizer.py --dataset lafan1 --seq walk1_subject1

Paths are resolved from the repository by default. --root selects saved outputs;
--source_root selects source data. The full refined trajectory is always displayed.""",
    )
    sequence = parser.add_argument_group("Sequence")
    sequence.add_argument("--dataset", required=True, choices=("humoto", "grab", "omomo", "lafan1"), help="Source dataset (required)")
    sequence.add_argument("--seq", required=True, metavar="SEQUENCE", help="Sequence name; GRAB uses subject/sequence, e.g. s1/mug_drink_1 (required)")

    paths = parser.add_argument_group("Paths")
    paths.add_argument("--root", metavar="OUTPUT_ROOT", help="Saved output root (default: data/<DATASET>/optimized_result)")
    paths.add_argument("--source_root", metavar="DATASET_ROOT", help="Source data root (default: data/<DATASET>, or data/LAFAN1/lafan1 for LAFAN1)")
    paths.add_argument("--urdf", metavar="URDF_PATH", help="Robot URDF (default: the model recorded in the saved trajectory)")

    playback = parser.add_argument_group("Display")
    playback.add_argument("--presentation_mode", action="store_true", help="Hide debug overlays (default: off)")
    args = parser.parse_args(argv)

    data_root, trajectory_kind, trajectory_path = _resolve_rerun_cli_contract(args.dataset, args.seq, root_override=args.root)
    if not os.path.isfile(trajectory_path):
        raise FileNotFoundError(
            f"Rerun artifact does not exist: {trajectory_path}"
        )
    artifact_meta = _load_saved_object_meta(trajectory_path)
    artifact_dataset = (
        _meta_text(artifact_meta, "source_dataset")
        or ""
    ).strip().upper()
    if artifact_dataset != str(args.dataset).upper():
        raise ValueError(
            "Rerun dataset selector does not match the saved artifact: "
            f"selector={str(args.dataset).upper()}, "
            f"artifact={artifact_dataset!r}"
        )
    resolved_urdf = _resolve_rerun_robot_urdf(
        args.urdf,
        data_root=data_root,
        seq_name=args.seq,
        traj_override=None,
        trajectory_kind=trajectory_kind,
    )
    print(f"🤖 Rerun robot model: {resolved_urdf}")
    viz = RerunVisualizer(
        resolved_urdf,
        str(Path(resolved_urdf).parent / "meshes"),
    )
    viz.run(
        args.seq,
        data_root,
        None,
        traj_override=None,
        max_frames=None,
        start_frame=0,
        presentation_mode=bool(args.presentation_mode),
        source_root=args.source_root,
        omomo_split=None,
        grab=bool(args.dataset == "grab"),
        trajectory_kind=trajectory_kind,
        save_rrd=None,
    )


if __name__ == "__main__":
    main()
