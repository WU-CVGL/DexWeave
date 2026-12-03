"""HUMOTO source-data loading and canonical target construction."""

import os

import numpy as np

from motion.scene_reconstruction import reconstruct_scene_with_group_similarity_scaling
from motion.source_motion import continuous_foot_heading_from_lateral_axis_rad


HUMOTO_G1_TARGET_HEIGHT_M = 1.32
HUMOTO_STATURE_JOINTS = ("Pelvis_matrix", "LeftUpLeg_matrix", "LeftLeg_matrix", "LeftFoot_matrix", "RightUpLeg_matrix", "RightLeg_matrix", "RightFoot_matrix", "Spine_matrix", "Spine1_matrix", "Spine2_matrix", "Neck_matrix", "Head_matrix", "HeadTop_End_matrix")


def measure_humoto_subject_height(source_path: str, unit_scale: float) -> float:
    """Measure a posture-independent HUMOTO stature from its anatomical chains."""
    scale = float(unit_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"HUMOTO unit scale must be positive, got {unit_scale!r}")
    with np.load(source_path, allow_pickle=False) as data:
        missing = [key for key in HUMOTO_STATURE_JOINTS if key not in data]
        if missing:
            raise KeyError(f"HUMOTO stature chain is missing joints: {missing}")
        positions = {key: np.asarray(data[key], dtype=float)[:, :3, 3] * scale for key in HUMOTO_STATURE_JOINTS}
    shapes = {value.shape for value in positions.values()}
    if len(shapes) != 1 or next(iter(shapes))[0] <= 0 or next(iter(shapes))[1:] != (3,) or any(not np.all(np.isfinite(value)) for value in positions.values()):
        raise ValueError("HUMOTO stature joints must share one finite (T, 3) track")
    segment = lambda first, second: np.linalg.norm(positions[first] - positions[second], axis=1)
    left_leg = segment("LeftFoot_matrix", "LeftLeg_matrix") + segment("LeftLeg_matrix", "LeftUpLeg_matrix") + segment("LeftUpLeg_matrix", "Pelvis_matrix")
    right_leg = segment("RightFoot_matrix", "RightLeg_matrix") + segment("RightLeg_matrix", "RightUpLeg_matrix") + segment("RightUpLeg_matrix", "Pelvis_matrix")
    axial = segment("Pelvis_matrix", "Spine_matrix") + segment("Spine_matrix", "Spine1_matrix") + segment("Spine1_matrix", "Spine2_matrix") + segment("Spine2_matrix", "Neck_matrix") + segment("Neck_matrix", "Head_matrix") + segment("Head_matrix", "HeadTop_End_matrix")
    height = float(np.median(0.5 * (left_leg + right_leg) + axial))
    if not np.isfinite(height) or height <= 0.0:
        raise ValueError(f"HUMOTO stature estimate is invalid: {height}")
    return height


def _project_so3_batch(rotations: np.ndarray) -> np.ndarray:
    """Project a batch of 3x3 matrices to SO(3) via SVD."""
    out = np.asarray(rotations, dtype=float).copy()
    for i in range(out.shape[0]):
        u_mat, _, v_t = np.linalg.svd(out[i])
        rot = u_mat @ v_t
        if np.linalg.det(rot) < 0.0:
            u_mat[:, -1] *= -1.0
            rot = u_mat @ v_t
        out[i] = rot
    return out


class HumotoDataLoader:
    def __init__(self, data_root: str):
        self.data_root = data_root

    def load_sequence(self, seq_name: str) -> dict:
        path = os.path.join(self.data_root, "sequence_npz", seq_name, f"{seq_name}.npz")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"HUMOTO sequence not found: {path}")

        print(f"📂 Loading: {path}")
        with np.load(path, allow_pickle=True) as data:
            dt = 1.0
            if "dt" in data:
                try:
                    dt = float(np.asarray(data["dt"]).reshape(-1)[0])
                except Exception:
                    dt = 1.0
            elif "fps" in data:
                try:
                    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
                    dt = 1.0 / fps if fps > 0.0 else 1.0
                except Exception:
                    dt = 1.0
            elif "time" in data:
                try:
                    time_arr = np.asarray(data["time"]).reshape(-1)
                    if time_arr.size >= 2:
                        dt = float(np.median(np.diff(time_arr)))
                except Exception:
                    dt = 1.0

            sample_z = 0.0
            if "RightHand_matrix" in data:
                sample_z = float(data["RightHand_matrix"][0, 2, 3])
            elif "LeftHand_matrix" in data:
                sample_z = float(data["LeftHand_matrix"][0, 2, 3])

            scale = 1.0
            if sample_z > 500.0:
                scale = 0.001
            elif sample_z > 5.0:
                scale = 0.01

            offset = np.zeros(3, dtype=float)
            floor_keys = [
                "LeftFoot_matrix",
                "RightFoot_matrix",
                "LeftToeBase_matrix",
                "RightToeBase_matrix",
                "L_ToeTip_matrix",
                "R_ToeTip_matrix",
            ]
            floor_vals = [
                float(np.min(data[key][:, 2, 3])) * scale
                for key in floor_keys
                if key in data
            ]
            if floor_vals:
                offset[2] = 0.02 - float(np.min(floor_vals))

            def process(key_name: str):
                if key_name not in data:
                    return None
                mats = data[key_name].copy()
                rot = mats[:, :3, :3].astype(float, copy=False)
                if "object" in key_name.lower():
                    mats[:, :3, :3] = _project_so3_batch(rot)
                else:
                    if float(np.max(np.abs(rot))) < 0.2:
                        mats[:, :3, :3] = _project_so3_batch(rot * 100.0)
                mats[:, :3, 3] *= scale
                mats[:, :3, 3] += offset
                return mats

            def process_first(*key_names: str):
                for key_name in key_names:
                    value = process(key_name)
                    if value is not None:
                        return value
                return None

            def process_scene_mats(key_name: str):
                if key_name not in data:
                    return None
                mats = np.asarray(data[key_name], dtype=float).copy()
                if mats.ndim != 4 or mats.shape[-2:] != (4, 4):
                    return None
                rotations = mats[..., :3, :3]
                mats[..., :3, :3] = _project_so3_batch(rotations.reshape(-1, 3, 3)).reshape(rotations.shape)
                mats[..., :3, 3] *= scale
                mats[..., :3, 3] += offset
                return mats

            def load_yaml_object_names() -> list[str]:
                yaml_path = os.path.join(self.data_root, "sequence", seq_name, f"{seq_name}.yaml")
                if not os.path.isfile(yaml_path):
                    return []
                out = []
                in_objects = False
                try:
                    with open(yaml_path, "r", encoding="utf-8") as f:
                        for raw_line in f:
                            line = raw_line.rstrip("\n")
                            stripped = line.strip()
                            if not stripped:
                                continue
                            if stripped.startswith("objects:"):
                                in_objects = True
                                continue
                            if in_objects:
                                if stripped.startswith("- "):
                                    name = stripped[2:].strip().strip("'\"")
                                    if name:
                                        out.append(name)
                                    continue
                                if not raw_line.startswith((" ", "\t")):
                                    break
                except Exception:
                    return []
                return out

            tips_only = {"L": {}, "R": {}}
            finger_chains = {"L": {}, "R": {}}
            finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
            for side in ["L", "R"]:
                side_prefix = "Left" if side == "L" else "Right"
                for finger_name in finger_names:
                    tip_key = f"{side}_{finger_name}_matrix"
                    if tip_key in data:
                        tips_only[side][finger_name.lower()] = process(tip_key)
                    chain = {}
                    for idx in [1, 2, 3]:
                        chain_key = f"{side_prefix}Hand{finger_name}{idx}_matrix"
                        if chain_key in data:
                            chain[f"j{idx}"] = process(chain_key)
                    if chain:
                        finger_chains[side][finger_name.lower()] = chain

            obj_key = "Object_matrix" if "Object_matrix" in data else "object_matrix"

            out = {
                "source_dataset": "HUMOTO",
                "source_seq_name": str(seq_name),
                "source_path": str(os.path.abspath(path)),
                "dt": dt,
                "unit_scale": float(scale),
                "world_offset": offset.copy(),
                "pelvis_T": process("Pelvis_matrix"),
                "torso_T": process("Spine2_matrix") if "Spine2_matrix" in data else (
                    process("Spine1_matrix") if "Spine1_matrix" in data else (
                        process("Spine_matrix") if "Spine_matrix" in data else None
                    )
                ),
                "head_T": process("Head_matrix"),
                "l_foot_T": process("LeftFoot_matrix"),
                "r_foot_T": process("RightFoot_matrix"),
                "l_toe_base_T": process("LeftToeBase_matrix"),
                "r_toe_base_T": process("RightToeBase_matrix"),
                "l_toe_tip_T": process("L_ToeTip_matrix"),
                "r_toe_tip_T": process("R_ToeTip_matrix"),
                "l_wrist_T": process("LeftHand_matrix"),
                "r_wrist_T": process("RightHand_matrix"),
                "l_shoulder_T": process_first("L_Shoulder_matrix", "LeftArm_matrix"),
                "l_elbow_T": process_first("L_Elbow_matrix", "LeftForeArm_matrix"),
                "r_shoulder_T": process_first("R_Shoulder_matrix", "RightArm_matrix"),
                "r_elbow_T": process_first("R_Elbow_matrix", "RightForeArm_matrix"),
                "l_hip_T": process_first("L_Hip_matrix", "LeftUpLeg_matrix"),
                "l_knee_T": process_first("L_Knee_matrix", "LeftLeg_matrix"),
                "r_hip_T": process_first("R_Hip_matrix", "RightUpLeg_matrix"),
                "r_knee_T": process_first("R_Knee_matrix", "RightLeg_matrix"),
                "obj_T": process(obj_key),
                "scene_object_T": process_scene_mats("scene_object_matrices"),
                "l_tips": tips_only["L"],
                "r_tips": tips_only["R"],
                "l_chain": finger_chains["L"],
                "r_chain": finger_chains["R"],
            }
            source_lateral_axis = np.asarray([-1.0, 0.0, 0.0], dtype=float)
            out["l_foot_heading_rad"] = continuous_foot_heading_from_lateral_axis_rad(np.asarray(out["l_foot_T"], dtype=float)[:, :3, :3], source_lateral_axis)
            out["r_foot_heading_rad"] = continuous_foot_heading_from_lateral_axis_rad(np.asarray(out["r_foot_T"], dtype=float)[:, :3, :3], source_lateral_axis)

            if "object_name" in data:
                try:
                    out["obj_name"] = str(np.asarray(data["object_name"]).reshape(-1)[0])
                except Exception:
                    out["obj_name"] = None
            else:
                out["obj_name"] = None

            if "scene_object_names" in data:
                try:
                    out["scene_object_names"] = [str(x) for x in np.asarray(data["scene_object_names"], dtype=object).reshape(-1).tolist() if str(x)]
                except Exception:
                    out["scene_object_names"] = []
            else:
                out["scene_object_names"] = load_yaml_object_names()

        print(f"ℹ️  SCALE={scale}  OFFSETz={offset[2]:.4f}  dt={dt}")
        return out


def reconstruct_scene_for_robot(sequence_data: dict, *, source_height_m: float, target_robot_height_m: float) -> dict:
    """Apply the shared ground-anchor similarity to HUMOTO human and demo scene."""
    if str(sequence_data.get("source_dataset", "")).strip().upper() != "HUMOTO":
        raise ValueError("HUMOTO scene reconstruction only accepts HUMOTO data")
    source_height = float(source_height_m)
    target_height = float(target_robot_height_m)
    if not np.isfinite(source_height) or source_height <= 0.0 or not np.isfinite(target_height) or target_height <= 0.0:
        raise ValueError("HUMOTO source and target heights must be positive")
    support_z = np.concatenate([np.asarray(sequence_data[key], dtype=float)[:, 2, 3] for key in ("l_toe_base_T", "r_toe_base_T", "l_toe_tip_T", "r_toe_tip_T") if sequence_data.get(key, None) is not None])
    if support_z.size <= 0 or not np.all(np.isfinite(support_z)):
        raise ValueError("HUMOTO scene reconstruction requires finite toe tracks")
    anchor = np.asarray([0.0, 0.0, float(np.min(support_z))], dtype=float)
    result = reconstruct_scene_with_group_similarity_scaling(sequence_data, scene_scale=target_height / source_height, scene_anchor=anchor)
    result["humoto_source_height_m"] = source_height
    result["humoto_target_robot_height_m"] = target_height
    result["humoto_scene_scale_source"] = np.asarray("anatomical_stature_chain_height_ratio")
    result["humoto_scene_scale_anchor"] = anchor.copy()
    return result


def build_input_frame(sequence_data: dict, frame_idx: int) -> dict:
    return {
        "frame_index": int(frame_idx),
        "Pelvis_p": sequence_data["pelvis_T"][frame_idx][:3, 3],
        "Pelvis_T": sequence_data["pelvis_T"][frame_idx],
        "Torso_p": sequence_data["torso_T"][frame_idx][:3, 3] if sequence_data.get("torso_T") is not None else None,
        "Torso_T": sequence_data["torso_T"][frame_idx] if sequence_data.get("torso_T") is not None else None,
        "LeftFoot_p": sequence_data["l_foot_T"][frame_idx][:3, 3],
        "RightFoot_p": sequence_data["r_foot_T"][frame_idx][:3, 3],
        "L_Shoulder_p": sequence_data["l_shoulder_T"][frame_idx][:3, 3] if sequence_data["l_shoulder_T"] is not None else None,
        "L_Elbow_p": sequence_data["l_elbow_T"][frame_idx][:3, 3] if sequence_data["l_elbow_T"] is not None else None,
        "LeftHand_p": sequence_data["l_wrist_T"][frame_idx][:3, 3],
        "R_Shoulder_p": sequence_data["r_shoulder_T"][frame_idx][:3, 3] if sequence_data["r_shoulder_T"] is not None else None,
        "R_Elbow_p": sequence_data["r_elbow_T"][frame_idx][:3, 3] if sequence_data["r_elbow_T"] is not None else None,
        "RightHand_p": sequence_data["r_wrist_T"][frame_idx][:3, 3],
        "LeftHand_T": sequence_data["l_wrist_T"][frame_idx],
        "RightHand_T": sequence_data["r_wrist_T"][frame_idx],
        "L_Hip_p": sequence_data["l_hip_T"][frame_idx][:3, 3] if sequence_data["l_hip_T"] is not None else None,
        "L_Hip_T": sequence_data["l_hip_T"][frame_idx] if sequence_data["l_hip_T"] is not None else None,
        "L_Knee_p": sequence_data["l_knee_T"][frame_idx][:3, 3] if sequence_data["l_knee_T"] is not None else None,
        "R_Hip_p": sequence_data["r_hip_T"][frame_idx][:3, 3] if sequence_data["r_hip_T"] is not None else None,
        "R_Hip_T": sequence_data["r_hip_T"][frame_idx] if sequence_data["r_hip_T"] is not None else None,
        "R_Knee_p": sequence_data["r_knee_T"][frame_idx][:3, 3] if sequence_data["r_knee_T"] is not None else None,
        "LeftFoot_T": sequence_data["l_foot_T"][frame_idx],
        "RightFoot_T": sequence_data["r_foot_T"][frame_idx],
        "LeftFootHeading_rad": float(sequence_data["l_foot_heading_rad"][frame_idx]),
        "RightFootHeading_rad": float(sequence_data["r_foot_heading_rad"][frame_idx]),
        "LeftToeBase_T": sequence_data["l_toe_base_T"][frame_idx] if sequence_data.get("l_toe_base_T") is not None else None,
        "RightToeBase_T": sequence_data["r_toe_base_T"][frame_idx] if sequence_data.get("r_toe_base_T") is not None else None,
        "L_ToeTip_T": sequence_data["l_toe_tip_T"][frame_idx] if sequence_data.get("l_toe_tip_T") is not None else None,
        "R_ToeTip_T": sequence_data["r_toe_tip_T"][frame_idx] if sequence_data.get("r_toe_tip_T") is not None else None,
        "l_fingers_tips": {key: mats[frame_idx] for key, mats in sequence_data["l_tips"].items()} if sequence_data.get("l_tips") else None,
        "r_fingers_tips": {key: mats[frame_idx] for key, mats in sequence_data["r_tips"].items()} if sequence_data.get("r_tips") else None,
        "l_fingers_chain": {
            finger: {label: mats[frame_idx] for label, mats in chain.items()}
            for finger, chain in sequence_data["l_chain"].items()
        } if sequence_data.get("l_chain") else None,
        "r_fingers_chain": {
            finger: {label: mats[frame_idx] for label, mats in chain.items()}
            for finger, chain in sequence_data["r_chain"].items()
        } if sequence_data.get("r_chain") else None,
        "obj_pose": sequence_data["obj_T"][frame_idx] if sequence_data.get("obj_T") is not None else None,
        "scene_object_poses": sequence_data.get("scene_object_T", None),
    }
