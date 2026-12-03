"""GRAB source-data loading in the native 120 Hz time domain."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from motion.scene_reconstruction import reconstruct_scene_with_group_similarity_scaling
from motion.source_motion import continuous_foot_heading_from_lateral_axis_rad
from utils.dataset_paths import DATASET_ROOTS, SOURCE_ROOTS


DEFAULT_GRAB_ROOT = str(SOURCE_ROOTS["grab"])
DEFAULT_GRAB_SMPLX_ROOT = str(DATASET_ROOTS["grab"] / "smplx_models")
GRAB_SOURCE_FPS = 120.0
GRAB_G1_TARGET_HEIGHT_M = 1.32


BODY_JOINTS = {
    "pelvis_T": "pelvis",
    "torso_T": "spine3",
    "head_T": "head",
    "l_foot_T": "left_ankle",
    "r_foot_T": "right_ankle",
    "l_toe_base_T": "left_foot",
    "r_toe_base_T": "right_foot",
    "l_toe_tip_T": "left_big_toe",
    "r_toe_tip_T": "right_big_toe",
    "l_wrist_T": "left_wrist",
    "r_wrist_T": "right_wrist",
    "l_shoulder_T": "left_shoulder",
    "r_shoulder_T": "right_shoulder",
    "l_elbow_T": "left_elbow",
    "r_elbow_T": "right_elbow",
    "l_hip_T": "left_hip",
    "r_hip_T": "right_hip",
    "l_knee_T": "left_knee",
    "r_knee_T": "right_knee",
}

FINGER_CHAIN_JOINTS = {
    "thumb": ("thumb1", "thumb2", "thumb3"),
    "index": ("index1", "index2", "index3"),
    "middle": ("middle1", "middle2", "middle3"),
    "ring": ("ring1", "ring2", "ring3"),
    "pinky": ("pinky1", "pinky2", "pinky3"),
}

FINGER_TIP_JOINTS = {
    "thumb": ("thumb", "thumb3"),
    "index": ("index", "index3"),
    "middle": ("middle", "middle3"),
    "ring": ("ring", "ring3"),
    "pinky": ("pinky", "pinky3"),
}

ROTATION_FALLBACK = {
    "left_big_toe": "left_foot",
    "right_big_toe": "right_foot",
    "left_small_toe": "left_foot",
    "right_small_toe": "right_foot",
    "left_heel": "left_foot",
    "right_heel": "right_foot",
}


def _text_scalar(value) -> str:
    arr = np.asarray(value, dtype=object).reshape(-1)
    return "" if arr.size == 0 or arr[0] is None else str(arr[0])


def _read_ply_vertices(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {path}")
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
            raise ValueError(f"PLY file has no vertices: {path}")
        prop_names = [name for _, name in vertex_props]
        x_idx, y_idx, z_idx = (prop_names.index(name) for name in ("x", "y", "z"))

        if fmt == "ascii":
            rows = []
            for _ in range(vertex_count):
                rows.append([float(x) for x in f.readline().decode("ascii").split()])
            return np.asarray([[r[x_idx], r[y_idx], r[z_idx]] for r in rows], dtype=np.float32)

        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format {fmt!r}: {path}")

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
        return np.stack([data[prop_names[x_idx]], data[prop_names[y_idx]], data[prop_names[z_idx]]], axis=1).astype(np.float32)


def _axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(axis_angle, dtype=np.float64).reshape(-1, 3)
    angle = np.linalg.norm(rotvec, axis=1)
    axis = np.zeros_like(rotvec)
    valid = angle > 1e-12
    axis[valid] = rotvec[valid] / angle[valid, None]
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = np.zeros_like(x)
    k_mat = np.stack(
        [zero, -z, y, z, zero, -x, -y, x, zero],
        axis=1,
    ).reshape(-1, 3, 3)
    eye = np.eye(3, dtype=np.float64)[None]
    sin = np.sin(angle)[:, None, None]
    cos = np.cos(angle)[:, None, None]
    return eye + sin * k_mat + (1.0 - cos) * np.matmul(k_mat, k_mat)


def _pose_sequence(positions: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.float64)
    rotations = np.asarray(rotations, dtype=np.float64)
    out = np.repeat(np.eye(4, dtype=np.float64)[None], positions.shape[0], axis=0)
    out[:, :3, :3] = rotations
    out[:, :3, 3] = positions
    return out


def _resolve_sequence_path(data_root: str | Path, seq: str) -> Path:
    root = Path(data_root).expanduser()
    seq_path = Path(str(seq).strip())
    if seq_path.suffix == ".npz":
        seq_path = seq_path.with_suffix("")
    if seq_path.is_absolute() or len(seq_path.parts) != 2:
        raise ValueError(
            "GRAB sequence must use the canonical subject/name identity, "
            f"for example 's1/mug_drink_1'; got {seq!r}"
        )
    subject, stem = seq_path.parts
    if not (subject.startswith("s") and subject[1:].isdigit()) or not stem or stem.startswith("._"):
        raise ValueError(f"Invalid GRAB sequence identity: {seq!r}")
    path = root / "sequence_npz" / subject / f"{stem}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"GRAB sequence not found: {path}")
    return path


def _resolve_model_path(model_path: str | Path | None) -> Path:
    path = Path(DEFAULT_GRAB_SMPLX_ROOT if model_path is None else model_path).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"GRAB SMPL-X model root does not exist: {path}")
    return path


def _resolve_smplx_gender_model(model_path: Path, gender: str) -> Path:
    gender = str(gender).upper()
    candidates = [
        model_path / "smplx" / f"SMPLX_{gender}.npz",
        model_path / "smplx" / f"SMPLX_{gender}.pkl",
        model_path / f"SMPLX_{gender}.npz",
        model_path / f"SMPLX_{gender}.pkl",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Missing GRAB SMPL-X model for gender={gender!r} under {model_path}"
    )


def _resolve_contact_mesh(data_root: str | Path, rel_or_name: str) -> str:
    root = Path(data_root).expanduser()
    rel = str(rel_or_name)
    candidates = [root / rel]
    if not rel.endswith(".ply"):
        candidates.append(root / "tools" / "object_meshes" / "contact_meshes" / f"{rel}.ply")
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError(
        f"Missing GRAB contact mesh for {rel_or_name!r}; searched "
        f"{[str(path) for path in candidates]}"
    )


def _joint_index_map() -> dict[str, int]:
    from smplx.joint_names import JOINT_NAMES

    return {name: idx for idx, name in enumerate(JOINT_NAMES)}


def _load_smplx_joints(data_root: Path, seq_data, frame_idx: np.ndarray, model_path: Path):
    import smplx
    import torch

    gender = _text_scalar(seq_data["gender"])
    gender_model_path = _resolve_smplx_gender_model(model_path, gender)

    body = seq_data["body"].item()
    vtemp_path = data_root / str(body["vtemp"])
    if not vtemp_path.exists():
        raise FileNotFoundError(f"Missing GRAB subject template: {vtemp_path}")
    v_template = _read_ply_vertices(vtemp_path)
    subject_height_m = float(np.max(v_template[:, 1]) - np.min(v_template[:, 1]))
    if not np.isfinite(subject_height_m) or subject_height_m <= 0.0:
        raise ValueError(f"Invalid GRAB neutral-template height: {subject_height_m}")

    model = smplx.create(
        model_path=str(model_path),
        model_type="smplx",
        gender=gender,
        num_pca_comps=int(seq_data["n_comps"].item()),
        v_template=v_template,
        batch_size=int(frame_idx.shape[0]),
    )
    params = body["params"]
    tensors = {}
    for key in (
        "transl",
        "global_orient",
        "body_pose",
        "jaw_pose",
        "leye_pose",
        "reye_pose",
        "left_hand_pose",
        "right_hand_pose",
        "expression",
    ):
        tensors[key] = torch.as_tensor(np.asarray(params[key][frame_idx]), dtype=torch.float32)
    with torch.no_grad():
        output = model(return_verts=False, return_full_pose=True, **tensors)
    joints = output.joints.detach().cpu().numpy().astype(np.float64)
    full_pose = output.full_pose.detach().cpu().numpy().astype(np.float64).reshape(frame_idx.shape[0], -1, 3)
    parents = model.parents.detach().cpu().numpy().astype(np.int64)
    return joints, full_pose, parents, vtemp_path, gender_model_path, subject_height_m


def _global_rotations(full_pose: np.ndarray, parents: np.ndarray) -> np.ndarray:
    local = _axis_angle_to_matrix(full_pose.reshape(-1, 3)).reshape(full_pose.shape[0], full_pose.shape[1], 3, 3)
    out = np.zeros_like(local)
    out[:, 0] = local[:, 0]
    count = min(local.shape[1], parents.shape[0])
    for joint_idx in range(1, count):
        out[:, joint_idx] = np.einsum("tij,tjk->tik", out[:, int(parents[joint_idx])], local[:, joint_idx])
    return out


def _joint_pose(joints: np.ndarray, rotations: np.ndarray, name_to_idx: dict[str, int], joint_name: str, rot_name: str | None = None):
    pos_name = joint_name if joint_name in name_to_idx else (rot_name or joint_name)
    pos_idx = name_to_idx[pos_name]
    rot_key = ROTATION_FALLBACK.get(rot_name or joint_name, rot_name or joint_name)
    rot_idx = name_to_idx.get(rot_key, pos_idx)
    if rot_idx >= rotations.shape[1]:
        rot_idx = pos_idx if pos_idx < rotations.shape[1] else 0
    return _pose_sequence(joints[:, pos_idx], rotations[:, rot_idx])


def _object_pose(params: dict, frame_idx: np.ndarray) -> np.ndarray:
    transl = np.asarray(params["transl"][frame_idx], dtype=np.float64)
    rot = _axis_angle_to_matrix(np.asarray(params["global_orient"][frame_idx], dtype=np.float64))
    # GRAB's ObjectModel applies row vectors as v_world = v_obj @ R + t.
    # The pipeline uses column-convention transforms, i.e. row p_world = p_obj @ T.R.T + t.
    return _pose_sequence(transl, np.swapaxes(rot, -1, -2))


def _floor_offset(sequence_data: dict) -> np.ndarray:
    samples = []
    for key in ("l_foot_T", "r_foot_T", "l_toe_base_T", "r_toe_base_T", "l_toe_tip_T", "r_toe_tip_T"):
        value = sequence_data.get(key, None)
        if value is not None:
            samples.append(np.asarray(value, dtype=float)[:, 2, 3])
    if not samples:
        return np.zeros(3, dtype=float)
    min_z = float(np.min(np.concatenate(samples, axis=0)))
    return np.asarray([0.0, 0.0, 0.02 - min_z], dtype=float)


def _apply_translation_offset(sequence_data: dict, offset: np.ndarray) -> None:
    offset = np.asarray(offset, dtype=float).reshape(3)
    for key, value in list(sequence_data.items()):
        if value is None:
            continue
        if isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[-2:] == (4, 4):
            sequence_data[key] = np.array(value, dtype=float, copy=True)
            sequence_data[key][:, :3, 3] += offset[None]
        elif isinstance(value, np.ndarray) and value.ndim == 4 and value.shape[-2:] == (4, 4):
            sequence_data[key] = np.array(value, dtype=float, copy=True)
            sequence_data[key][..., :3, 3] += offset
    for side_key in ("l_tips", "r_tips", "l_chain", "r_chain"):
        targets = sequence_data.get(side_key, None)
        if not isinstance(targets, dict):
            continue
        for finger, val in targets.items():
            if side_key.endswith("_tips"):
                arr = np.array(val, dtype=float, copy=True)
                arr[:, :3, 3] += offset[None]
                targets[finger] = arr
            else:
                for label, mats in val.items():
                    arr = np.array(mats, dtype=float, copy=True)
                    arr[:, :3, 3] += offset[None]
                    val[label] = arr


def load_sequence(
    data_root: str,
    seq: str,
    *,
    model_path: str | None = None,
) -> tuple[str, dict]:
    root = Path(data_root).expanduser()
    seq_path = _resolve_sequence_path(root, seq)

    with np.load(seq_path, allow_pickle=True) as data:
        source_fps = float(data["framerate"].item())
        raw_count = int(data["n_frames"].item())
        if not np.isclose(source_fps, GRAB_SOURCE_FPS, rtol=0.0, atol=1e-12):
            raise ValueError(
                f"GRAB source must be {GRAB_SOURCE_FPS:.1f} Hz, got {source_fps}"
            )
        if raw_count <= 0:
            raise ValueError(f"GRAB sequence is empty: {seq_path}")
        frame_idx = np.arange(raw_count, dtype=np.int64)
        obj_params = data["object"].item()["params"]
        table_params = data["table"].item()["params"]
        obj_mesh_rel = str(data["object"].item()["object_mesh"])
        table_mesh_rel = str(data["table"].item()["table_mesh"])
        obj_mesh = _resolve_contact_mesh(root, obj_mesh_rel)
        table_mesh = _resolve_contact_mesh(root, table_mesh_rel)

        model_root = _resolve_model_path(model_path)
        joints, full_pose, parents, vtemp_path, gender_model_path, subject_height_m = _load_smplx_joints(
            root,
            data,
            frame_idx,
            model_root,
        )
        rotations = _global_rotations(full_pose, parents)
        name_to_idx = _joint_index_map()

        sequence_data = {
            "dt": 1.0 / source_fps,
            "fps": source_fps,
            "unit_scale": 1.0,
            "world_offset": np.zeros(3, dtype=float),
            "source_dataset": "GRAB",
            "source_seq_name": f"{seq_path.parent.name}/{seq_path.stem}",
            "source_path": str(seq_path),
            "source_frame_count": raw_count,
            "source_fps": source_fps,
            "obj_name": _text_scalar(data["obj_name"]),
            "object_name": _text_scalar(data["obj_name"]),
            "motion_intent": _text_scalar(data["motion_intent"]),
            "subject_id": _text_scalar(data["sbj_id"]),
            "gender": _text_scalar(data["gender"]),
            "smplx_model_path": str(gender_model_path),
            "subject_template_path": str(vtemp_path),
            "grab_subject_template_height_m": subject_height_m,
        }

        for out_key, joint_name in BODY_JOINTS.items():
            sequence_data[out_key] = _joint_pose(joints, rotations, name_to_idx, joint_name)

        # SMPL-X uses +X as the left lateral axis; its big-toe landmark lies medially.
        for side in ("l", "r"):
            sequence_data[f"{side}_foot_heading_rad"] = continuous_foot_heading_from_lateral_axis_rad(sequence_data[f"{side}_foot_T"][:, :3, :3], np.asarray([1.0, 0.0, 0.0], dtype=float))

        tips = {"L": {}, "R": {}}
        chains = {"L": {}, "R": {}}
        for side, prefix in (("L", "left"), ("R", "right")):
            side_key = "l" if side == "L" else "r"
            for finger, (tip_name, rot_name) in FINGER_TIP_JOINTS.items():
                tips[side][finger] = _joint_pose(
                    joints,
                    rotations,
                    name_to_idx,
                    f"{prefix}_{tip_name}",
                    rot_name=f"{prefix}_{rot_name}",
                )
            for finger, chain_names in FINGER_CHAIN_JOINTS.items():
                chains[side][finger] = {
                    f"j{idx + 1}": _joint_pose(joints, rotations, name_to_idx, f"{prefix}_{name}")
                    for idx, name in enumerate(chain_names)
                }
            sequence_data[f"{side_key}_tips"] = tips[side]
            sequence_data[f"{side_key}_chain"] = chains[side]

        obj_pose = _object_pose(obj_params, frame_idx)
        table_pose = _object_pose(table_params, frame_idx)
        sequence_data["obj_T"] = obj_pose
        sequence_data["object_mesh_path"] = obj_mesh
        sequence_data["scene_object_names"] = [sequence_data["obj_name"], "table"]
        sequence_data["scene_object_T"] = np.stack([obj_pose, table_pose], axis=0)
        sequence_data["scene_object_mesh_paths"] = np.asarray([obj_mesh, table_mesh], dtype=object)
        sequence_data["obj_scale"] = np.ones((raw_count,), dtype=float)
        sequence_data["obj_demo_scale"] = np.ones((raw_count,), dtype=float)
        sequence_data["object_mesh_auto_unit_scale"] = False
        sequence_data["scene_object_scale"] = np.ones((2, raw_count), dtype=float)
        sequence_data["scene_object_demo_scale"] = np.ones((2, raw_count), dtype=float)
        sequence_data["scene_object_active"] = np.ones((2, raw_count), dtype=bool)
        sequence_data["scene_object_collision_enabled"] = np.repeat(np.asarray([[True], [False]], dtype=bool), raw_count, axis=1)
        sequence_data["scene_object_auto_unit_scale"] = np.zeros((2,), dtype=bool)

    offset = _floor_offset(sequence_data)
    _apply_translation_offset(sequence_data, offset)
    sequence_data["world_offset"] = offset
    return sequence_data["source_seq_name"], sequence_data


def reconstruct_scene_for_robot(sequence_data: dict, *, target_robot_height_m: float) -> dict:
    """Apply one shared-anchor similarity transform to the complete GRAB scene."""
    if str(sequence_data.get("source_dataset", "")).strip().upper() != "GRAB":
        raise ValueError("GRAB scene reconstruction only accepts GRAB data")
    source_height = float(sequence_data["grab_subject_template_height_m"])
    target_height = float(target_robot_height_m)
    if not np.isfinite(source_height) or source_height <= 0.0 or not np.isfinite(target_height) or target_height <= 0.0:
        raise ValueError("GRAB source and target heights must be positive")
    support_z = np.concatenate([
        np.asarray(sequence_data[key], dtype=float)[:, 2, 3]
        for key in ("l_toe_base_T", "r_toe_base_T", "l_toe_tip_T", "r_toe_tip_T")
        if sequence_data.get(key, None) is not None
    ])
    if support_z.size <= 0 or not np.all(np.isfinite(support_z)):
        raise ValueError("GRAB scene reconstruction requires finite toe tracks")
    anchor = np.asarray([0.0, 0.0, float(np.min(support_z))], dtype=float)
    result = reconstruct_scene_with_group_similarity_scaling(sequence_data, scene_scale=target_height / source_height, scene_anchor=anchor)
    result["grab_source_subject"] = np.asarray(str(sequence_data["subject_id"]))
    result["grab_source_height_m"] = source_height
    result["grab_target_robot_height_m"] = target_height
    result["grab_scene_scale_source"] = np.asarray("personalized_smplx_neutral_template_height_ratio")
    result["grab_scene_scale_anchor"] = anchor.copy()
    return result
