from __future__ import annotations
import copy

from pathlib import Path
from solvers.nonlinear_feasible_step import NonlinearFeasibleStep

import numpy as np
import pinocchio as pin
from tqdm import tqdm

from retargeting.body_retargeting import _ArmJointMarginTask, _build_canonical_hand_frame, mujoco_collision_group
from geometry.mesh_collision import mujoco_emittable_self_collision_pairs, mujoco_self_collision_pairs
from solvers.mimic_constraints import mimic_feasible_position_bounds
from retargeting.hand_retargeting import HandRetargeter
from solvers.mujoco_mink_ik_solver import (
    COLLISION_FEASIBILITY_COMPARISON_EPSILON_M,
    nonlinear_feasibility_tolerance,
    ObjectCollisionEnvelopeTask,
    JointMimicCouplingLimit,
    MujocoGeomGroundCollisionLimit,
    MujocoGeomObjectCollisionLimit,
    MujocoGeomSelfCollisionLimit,
    MujocoGeomSelfCollisionTask,
    OMOMO_MATERIAL_SDF_NUMERICAL_TOLERANCE_M,
    OBJECT_SDF_QUERY_DISTANCE_M,
    PrimitiveCollisionShape,
    PrimitiveGroundCollisionLimit,
    PrimitiveGroundCollisionTask,
    PrimitiveSelfCollisionLimit,
    PrimitiveSelfCollisionTask,
    SDFObjectCollisionLimit,
    SDFObjectCollisionTask,
)
from motion.object_contact_semantics import _robot_hand_contact_dir_local
from robot.robot_semantics import dexterous_finger_identity
from solvers.task_ik_solver import (
    FrameAxisTask,
    FramePointTask,
    FramePositionTask,
    FrameRelativePointTask,
    JointCouplingTask,
    JointPostureTask,
)

try:
    from geometry.humoto_object_sdf import ApproxMeshSDF, HumotoMeshSDF
except Exception:
    ApproxMeshSDF = None
    HumotoMeshSDF = None

try:
    from geometry.hand_object_clearance import HandObjectClearanceSDF
except Exception:
    HandObjectClearanceSDF = None

ALL_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PRIMARY_FINGERS = ("thumb", "index")
SECONDARY_FINGERS = ("middle", "ring", "pinky")
FOUR_FINGER_SURFACE_GROUP = ("index", "middle", "ring", "pinky")

# These coefficients are dimensionless priorities inside one normalized
# objective. Position residuals are divided by each frame's target hand scale;
# posture residuals are divided by joint range, so no millimeter/degree gates
# or hand-authored hard thresholds enter the optimization.
PRIMARY_TIP_PRIORITY = {"thumb": 2.0, "index": 2.0}
SECONDARY_TIP_PRIORITY = 0.20
PALM_NORMAL_PRIORITY = 0.55
WRIST_FORWARD_PRIORITY = 0.42
HAND_LATERAL_PRIORITY = 0.12
WRIST_POSITION_PRIORITY = 0.08
PALM_POSITION_PRIORITY = 0.06
ARM_STAGE12_ANCHOR_PRIORITY = 0.60
PRIMARY_SHAPE_ANCHOR_PRIORITY = 0.035
SECONDARY_SHAPE_ANCHOR_PRIORITY = 0.035
ARM_CORRECTION_TEMPORAL_PRIORITY = 80.0
ELBOW_POSITION_PRIORITY = 0.0125
FINGER_TEMPORAL_PRIORITY = 0.4
HAND_OBJECT_PRIORITY = 1.8
HAND_OBJECT_SURFACE_SAMPLES_PER_LINK = 20
HAND_OBJECT_VERTEX_SAMPLES_PER_LINK = 0
ARM_WRIST_OBJECT_SURFACE_SAMPLES_PER_LINK = 256
FINAL_ARM_WRIST_OBJECT_MARGIN = 0.003
HAND_OBJECT_MARGIN = 0.003
HAND_OBJECT_SURFACE_GAP = 0.00005
FINAL_SELF_COLLISION_SOLVER_DISTANCE_M = 0.0
FINAL_SELF_COLLISION_DETECTION_DISTANCE_M = 0.035
FINAL_SELF_COLLISION_NUMERICAL_TOLERANCE_M = 1e-5
OMOMO_HAND_OBJECT_CONTACT_BAND_M = 0.010
ACTIVE_STEP_FRACTION = 0.10
SOLVE_ITERS = 40
FINAL_COLLISION_RECOVERY_MAX_ITERS = 4 * SOLVE_ITERS
FINAL_COLLISION_MOVING_GROUPS = (
    "l_upper_arm",
    "l_forearm",
    "l_wrist",
    "l_hand",
    "r_upper_arm",
    "r_forearm",
    "r_wrist",
    "r_hand",
)
FINAL_COLLISION_BODY_GROUPS = (
    "pelvis",
    "torso",
    "head",
    "l_thigh",
    "l_shank",
    "l_foot",
    "r_thigh",
    "r_shank",
    "r_foot",
)


FINAL_METRIC_FIELDS = (
    ("thumb", "mm"),
    ("index", "mm"),
    ("primary_tip", "mm"),
    ("secondary_tip", "mm"),
    ("palm_dir", "deg"),
    ("palm_angle", "deg"),
    ("palm_normal", "deg"),
    ("forward", "deg"),
)
FINAL_TRACKING_METRIC_STEMS = tuple(
    f"{name}_{summary}_{unit}"
    for name, unit in FINAL_METRIC_FIELDS
    for summary in ("mean", "max")
)
FINAL_SOURCE_TARGET_METRIC_STEMS = (
    "source_target_primary_tip_mean_mm",
    "source_target_secondary_tip_mean_mm",
    "source_target_palm_normal_mean_deg",
)
FINAL_METRIC_STEMS = FINAL_TRACKING_METRIC_STEMS


def _as_pose(value) -> np.ndarray | None:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=float)
    except Exception:
        return None
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        return None
    return arr


def _first_pose(targets: dict, *keys: str) -> np.ndarray | None:
    for key in keys:
        pose = _as_pose(targets.get(key, None))
        if pose is not None:
            return pose
    return None


def _as_point(value) -> np.ndarray | None:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=float).reshape(3)
    except Exception:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def _target_dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _safe_unit(value) -> np.ndarray | None:
    if value is None:
        return None
    vec = np.asarray(value, dtype=float).reshape(3)
    n = float(np.linalg.norm(vec))
    if n <= 1e-12 or not np.isfinite(n):
        return None
    return vec / n


def _angle_deg(vec_a, vec_b) -> float:
    a = _safe_unit(vec_a)
    b = _safe_unit(vec_b)
    if a is None or b is None:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0))))


def _rotation_angle_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    relative = np.asarray(rotation_a, dtype=float).reshape(3, 3).T @ np.asarray(
        rotation_b,
        dtype=float,
    ).reshape(3, 3)
    cosine = 0.5 * (float(np.trace(relative)) - 1.0)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _orthonormal_semantic_basis(
    normal: np.ndarray | None,
    forward: np.ndarray | None,
    lateral: np.ndarray | None,
) -> np.ndarray:
    x_col = _safe_unit(normal)
    if x_col is None:
        x_col = np.array([1.0, 0.0, 0.0], dtype=float)

    y_col = None
    if forward is not None:
        y_col = _safe_unit(np.asarray(forward, dtype=float) - float(np.dot(forward, x_col)) * x_col)
    if y_col is None and lateral is not None:
        y_col = _safe_unit(np.cross(np.asarray(lateral, dtype=float), x_col))
    if y_col is None:
        y_col = _safe_unit(np.array([0.0, 1.0, 0.0], dtype=float) - float(x_col[1]) * x_col)
    if y_col is None:
        y_col = _safe_unit(np.array([0.0, 0.0, 1.0], dtype=float) - float(x_col[2]) * x_col)
    if y_col is None:
        return np.eye(3, dtype=float)

    z_col = _safe_unit(np.cross(x_col, y_col))
    if z_col is None:
        return np.eye(3, dtype=float)
    if lateral is not None and float(np.dot(z_col, np.asarray(lateral, dtype=float))) < 0.0:
        z_col = -z_col
        y_col = -y_col
    y_col = _safe_unit(np.cross(z_col, x_col))
    if y_col is None:
        return np.eye(3, dtype=float)
    return np.column_stack([x_col, y_col, z_col])


def _frame_point_world(data, frame_id: int, local_offset) -> np.ndarray:
    M = data.oMf[int(frame_id)]
    local = np.zeros(3, dtype=float) if local_offset is None else np.asarray(local_offset, dtype=float).reshape(3)
    return np.asarray(M.translation, dtype=float) + np.asarray(M.rotation, dtype=float) @ local


def _safe_mean(values) -> float:
    arr = np.asarray([float(v) for v in values if np.isfinite(v)], dtype=float)
    return float(np.mean(arr)) if arr.size else np.nan


def _safe_max(values) -> float:
    arr = np.asarray([float(v) for v in values if np.isfinite(v)], dtype=float)
    return float(np.max(arr)) if arr.size else np.nan


def _range_normalized_weights(q_indices: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, priority: float) -> np.ndarray:
    q_indices = np.asarray(q_indices, dtype=int).reshape(-1)
    weights = np.zeros((q_indices.size,), dtype=float)
    if q_indices.size == 0 or priority <= 0.0:
        return weights
    lo = np.asarray(q_lo[q_indices], dtype=float)
    hi = np.asarray(q_hi[q_indices], dtype=float)
    span = hi - lo
    finite = np.isfinite(span) & (span > 1e-12)
    weights[finite] = float(priority) / (span[finite] * span[finite])
    return weights


def _position_weight(priority: float, length_scale: float) -> float:
    scale = float(length_scale)
    if not np.isfinite(scale) or scale <= 1e-12 or priority <= 0.0:
        return 0.0
    return float(priority) / (scale * scale)


def _first_target_dict(targets: dict, *keys: str) -> dict:
    for key in keys:
        value = _target_dict(targets.get(key, None))
        if value:
            return value
    return {}


def _first_point(targets: dict, *keys: str) -> np.ndarray | None:
    for key in keys:
        point = _as_point(targets.get(key, None))
        if point is not None:
            return point
    return None


def _side_position_track_mode(targets: dict, side: str) -> str:
    side_key = str(side).lower()
    raw = targets.get(f"{side_key}_position_track_mode", "true")
    try:
        raw = str(np.asarray(raw, dtype=object).reshape(-1)[0]).strip().lower()
    except Exception:
        raw = str(raw).strip().lower()
    return "scaled" if raw == "scaled" else "true"


def _side_position_track_alpha(targets: dict, side: str) -> float:
    side_key = str(side).lower()
    default = 0.0 if _side_position_track_mode(targets, side) == "scaled" else 1.0
    raw = targets.get(f"{side_key}_position_track_alpha", default)
    try:
        alpha = float(np.asarray(raw, dtype=float).reshape(-1)[0])
    except Exception:
        alpha = float(default)
    if not np.isfinite(alpha):
        alpha = float(default)
    return float(np.clip(alpha, 0.0, 1.0))


def _project_rotation(rotation: np.ndarray) -> np.ndarray:
    try:
        U, _, Vt = np.linalg.svd(np.asarray(rotation, dtype=float))
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=float)
    out = U @ Vt
    if np.linalg.det(out) < 0.0:
        U[:, -1] *= -1.0
        out = U @ Vt
    return out


def _blend_pose(scaled_pose, true_pose, alpha: float):
    scaled = _as_pose(scaled_pose)
    true = _as_pose(true_pose)
    if scaled is None:
        return None if true is None else np.asarray(true, dtype=float).copy()
    if true is None:
        return np.asarray(scaled, dtype=float).copy()
    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = np.eye(4, dtype=float)
    out[:3, 3] = (1.0 - alpha) * scaled[:3, 3] + alpha * true[:3, 3]
    out[:3, :3] = _project_rotation((1.0 - alpha) * scaled[:3, :3] + alpha * true[:3, :3])
    return out


def _blend_point(scaled_point, true_point, alpha: float) -> np.ndarray | None:
    scaled = _as_point(scaled_point)
    true = _as_point(true_point)
    if scaled is None:
        return None if true is None else np.asarray(true, dtype=float).copy()
    if true is None:
        return np.asarray(scaled, dtype=float).copy()
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return (1.0 - alpha) * scaled + alpha * true


def _blend_target_dict(scaled: dict, true: dict, alpha: float) -> dict:
    scaled = _target_dict(scaled)
    true = _target_dict(true)
    out = {}
    for key in tuple(dict.fromkeys((*scaled.keys(), *true.keys()))):
        pose = _blend_pose(scaled.get(key, None), true.get(key, None), alpha)
        if pose is not None:
            out[key] = pose
    return out


def _select_blended_target_dict(scaled: dict, true: dict, alpha: float) -> dict:
    if alpha <= 1e-9:
        return scaled
    if alpha >= 1.0 - 1e-9:
        return true
    return _blend_target_dict(scaled, true, alpha)


def _select_blended_chain_dict(scaled: dict, true: dict, alpha: float) -> dict:
    scaled = _target_dict(scaled)
    true = _target_dict(true)
    if alpha <= 1e-9:
        return scaled
    if alpha >= 1.0 - 1e-9:
        return true
    out = {}
    for finger in tuple(dict.fromkeys((*scaled.keys(), *true.keys()))):
        chain = _blend_target_dict(_target_dict(scaled.get(finger, None)), _target_dict(true.get(finger, None)), alpha)
        if chain:
            out[finger] = chain
    return out


def _select_environment_final_target_package(targets: dict, side: str) -> dict:
    side_key = str(side).lower()
    target_mode = _side_position_track_mode(targets, side)
    alpha = _side_position_track_alpha(targets, side)
    tips_true = _first_target_dict(targets, f"{side_key}_fingers_tips_true")
    chain_true = _first_target_dict(targets, f"{side_key}_fingers_chain_true")
    tips_scaled = _first_target_dict(targets, f"{side_key}_fingers_tips_scaled", f"{side_key}_fingers_tips_true")
    chain_scaled = _first_target_dict(targets, f"{side_key}_fingers_chain_scaled", f"{side_key}_fingers_chain_true")
    wrist_true = _first_pose(targets, f"{side_key}_wrist_ref")
    wrist_scaled = _first_pose(targets, f"{side_key}_wrist_scaled_ref", f"{side_key}_wrist_ref")
    palm_true = _first_point(targets, f"{side_key}_palm_proxy_ref")
    palm_scaled = _first_point(targets, f"{side_key}_palm_proxy_scaled_ref", f"{side_key}_palm_proxy_ref")
    if alpha >= 1.0 - 1e-9:
        return {"target_mode": target_mode, "target_alpha": alpha, "tips": tips_true, "chain": chain_true, "wrist_ref": wrist_true, "palm_ref": palm_true}
    return {
        "target_mode": target_mode,
        "target_alpha": alpha,
        "tips": _select_blended_target_dict(tips_scaled, tips_true, alpha),
        "chain": _select_blended_chain_dict(chain_scaled, chain_true, alpha),
        "wrist_ref": _blend_pose(wrist_scaled, wrist_true, alpha),
        "palm_ref": _blend_point(palm_scaled, palm_true, alpha),
    }


def _select_final_target_package(targets: dict, side: str) -> dict:
    side_key = str(side).lower()
    source_dataset = targets.get("source_dataset", "")
    source_dataset = str(np.asarray(source_dataset, dtype=object).reshape(-1)[0]).strip().upper() if np.asarray(source_dataset, dtype=object).size else ""
    if source_dataset in {"HUMOTO", "GRAB", "LAFAN1"}:
        return _select_environment_final_target_package(targets, side)
    if source_dataset == "OMOMO":
        target_mode = "palm_surface"
        configuration_alpha = 0.0
        tips = {}
        chain = {}
        wrist_ref = _select_environment_final_target_package(targets, side)["wrist_ref"]
        if wrist_ref is None:
            raise ValueError(f"OMOMO Refine requires {side_key}_wrist_ref")
        palm_pose = None
    else:
        target_mode = str(
            targets.get(
                f"{side_key}_configuration_track_state",
                "world_contact",
            )
        )
        raw_configuration_alpha = targets.get(
            f"{side_key}_configuration_track_alpha",
            1.0,
        )
        try:
            configuration_alpha = float(
                np.asarray(
                    raw_configuration_alpha,
                    dtype=float,
                ).reshape(-1)[0]
            )
        except Exception:
            configuration_alpha = 1.0
        if not np.isfinite(configuration_alpha):
            configuration_alpha = 1.0
        configuration_alpha = float(
            np.clip(configuration_alpha, 0.0, 1.0)
        )
        tips = _first_target_dict(
            targets,
            f"{side_key}_fingers_tips_true",
        )
        chain = _first_target_dict(
            targets,
            f"{side_key}_fingers_chain_true",
        )
        palm_pose = None
        wrist_ref = _first_pose(targets, f"{side_key}_wrist_ref")
    return {
        "target_mode": target_mode,
        # OMOMO has no observed fingertip or palm-pose target.  The wrist
        # position is the only InterMimic hand observation used by Refine.
        "target_alpha": configuration_alpha,
        "tips": tips,
        "chain": chain,
        "wrist_ref": wrist_ref,
        "palm_ref": None if source_dataset == "OMOMO" else np.asarray(palm_pose[:3, 3], dtype=float).copy() if palm_pose is not None else _first_point(targets, f"{side_key}_palm_proxy_ref"),
        "palm_pose": palm_pose,
    }


def _build_chain_macro_ids(model, solver: HandRetargeter) -> dict:
    out = {}
    for finger, frames in solver.chain_frame_ids.items():
        mapped = {}
        for label, solver_fid in frames.items():
            frame_name = solver.model.frames[int(solver_fid)].name
            fid = model.getFrameId(frame_name)
            if fid != model.nframes:
                mapped[label] = fid
        if mapped:
            out[finger] = mapped
    return out


def _model_hand_scale(model, data, hand_id: int, solver: HandRetargeter) -> float:
    q_neutral = pin.neutral(model)
    pin.forwardKinematics(model, data, q_neutral)
    pin.updateFramePlacements(model, data)
    p_hand = data.oMf[int(hand_id)].translation.copy()
    lengths = []
    for finger in ALL_FINGERS:
        fid = solver.tip_ids.get(finger, None)
        if fid is None:
            continue
        p_tip = _frame_point_world(data, int(fid), solver.tip_local_offsets.get(finger, None))
        length = float(np.linalg.norm(p_tip - p_hand))
        if np.isfinite(length) and length > 1e-12:
            lengths.append(length)
    return _safe_mean(lengths) if lengths else 1.0


def _neutral_semantic_basis_local(model, data, macro, cfg: dict, side: str) -> np.ndarray:
    side_key = side.lower()
    q_neutral = pin.neutral(model)
    pin.forwardKinematics(model, data, q_neutral)
    pin.updateFramePlacements(model, data)

    hand_id = int(cfg["hand_id"])
    p_hand = data.oMf[hand_id].translation.copy()
    R_hand = data.oMf[hand_id].rotation.copy()
    idx_id = macro.ids.get(f"{side_key}_index_knuckle", None)
    mid_id = macro.ids.get(f"{side_key}_middle_knuckle", None)
    pky_id = macro.ids.get(f"{side_key}_pinky_knuckle", None)
    ring_id = macro.ids.get(f"{side_key}_ring_knuckle", None)
    thumb_id = macro.ids.get(f"{side_key}_thumb_base", None)

    if idx_id is not None and mid_id is not None and pky_id is not None:
        canon = _build_canonical_hand_frame(
            p_hand,
            data.oMf[int(idx_id)].translation,
            data.oMf[int(mid_id)].translation,
            data.oMf[int(pky_id)].translation,
            side=side_key,
            p_thumb=None if thumb_id is None else data.oMf[int(thumb_id)].translation,
            p_ring=None if ring_id is None else data.oMf[int(ring_id)].translation,
        )
        if canon is not None:
            forward, lateral, normal = canon
            return _orthonormal_semantic_basis(
                R_hand.T @ np.asarray(normal, dtype=float),
                R_hand.T @ np.asarray(forward, dtype=float),
                R_hand.T @ np.asarray(lateral, dtype=float),
            )

    contact_dir_local = _robot_hand_contact_dir_local(
        macro=macro,
        solver=cfg["solver"],
        data=data,
        side=side,
        R_hand=R_hand,
        p_hand=p_hand,
    )
    return _orthonormal_semantic_basis(
        np.asarray(contact_dir_local, dtype=float),
        np.array([0.0, -1.0, 0.0], dtype=float),
        np.array([0.0, 0.0, 1.0], dtype=float),
    )


def _contact_fingers_from_targets(targets: dict, side_key: str) -> tuple[str, ...]:
    truth = targets.get(f"{side_key}_contact_truth", None)
    if truth is None:
        return ()
    try:
        truth_arr = np.asarray(truth, dtype=float).reshape(-1)
    except Exception:
        return ()
    if truth_arr.size == 0:
        return ()
    names_raw = targets.get(f"{side_key}_contact_fingertip_names", ALL_FINGERS)
    try:
        names = [str(v).strip().lower() for v in np.asarray(names_raw, dtype=object).reshape(-1).tolist()]
    except Exception:
        names = list(ALL_FINGERS)
    if len(names) < truth_arr.size:
        names = list(names) + list(ALL_FINGERS)[len(names):truth_arr.size]
    fingers = []
    for idx, active in enumerate(truth_arr):
        if not np.isfinite(active) or float(active) <= 0.5:
            continue
        finger = names[idx] if idx < len(names) else ""
        if finger in ALL_FINGERS:
            fingers.append(finger)
    return tuple(dict.fromkeys(fingers))


def _omomo_contact_surface_finger(primitive_name: str) -> str:
    identity = dexterous_finger_identity(primitive_name)
    return "" if identity is None else identity[1]


def _contact_object_names_by_finger(
    targets: dict,
    side_key: str,
) -> dict[str, tuple[str, ...]]:
    finger_names = tuple(
        str(value).strip().lower()
        for value in np.asarray(
            targets.get(
                f"{side_key}_contact_fingertip_names",
                ALL_FINGERS,
            ),
            dtype=object,
        ).reshape(-1).tolist()
    )
    object_names = tuple(
        targets.get(
            f"{side_key}_contact_object_names_by_finger",
            tuple(() for _ in finger_names),
        )
    )
    if len(object_names) != len(finger_names):
        raise ValueError(
            f"{side_key} contact finger/object arrays have different lengths"
        )
    return {
        finger: tuple(
            dict.fromkeys(
                str(name).strip()
                for name in np.asarray(names, dtype=object).reshape(-1).tolist()
                if str(name).strip()
            )
        )
        for finger, names in zip(finger_names, object_names)
        if finger in ALL_FINGERS
    }


def _annotate_omomo_surface_contact_transitions(
    side_targets_seq: list[dict[str, dict | None]],
) -> None:
    transition_frames = int(np.ceil(1.0 / ACTIVE_STEP_FRACTION))
    for side in ("L", "R"):
        for frame_index, side_targets in enumerate(side_targets_seq):
            target = side_targets.get(side, None)
            if target is None:
                continue
            transition_objects = {}
            transition_alpha = {}
            end = min(len(side_targets_seq), frame_index + transition_frames + 1)
            for contact_index in range(frame_index, end):
                contact_target = side_targets_seq[contact_index].get(side, None)
                if contact_target is None:
                    continue
                contact_objects = contact_target.get("contact_object_names_by_finger", {})
                for finger in contact_target.get("contact_fingers", ()):
                    object_names = tuple(contact_objects.get(str(finger), ()))
                    if object_names and str(finger) not in transition_objects:
                        transition_objects[str(finger)] = object_names
                        transition_alpha[str(finger)] = 1.0 - float(contact_index - frame_index) / float(transition_frames)
            target["surface_contact_fingers"] = tuple(finger for finger in ALL_FINGERS if finger in transition_objects)
            target["surface_contact_object_names_by_finger"] = transition_objects
            target["surface_contact_alpha_by_finger"] = transition_alpha


def _keep_persistent_omomo_contact(mask: np.ndarray, minimum_frames: int) -> np.ndarray:
    values = np.asarray(mask, dtype=bool).reshape(-1)
    kept = np.zeros_like(values)
    edges = np.flatnonzero(np.diff(np.r_[False, values, False].astype(np.int8)))
    for start, end in edges.reshape(-1, 2):
        if int(end - start) >= max(1, int(minimum_frames)):
            kept[int(start):int(end)] = True
    return kept


def _omomo_distal_surface_workspaces(surface_limit, macro, side_cfg):
    """Sample physical fingertip reach at a spacing fixed by the contact band."""
    from itertools import product
    model, data = macro.model, macro.model.createData()
    neutral = macro._project_finger_mimics(pin.neutral(model))
    pin.forwardKinematics(model, data, neutral); pin.updateFramePlacements(model, data)
    macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(neutral))
    samples_world = surface_limit._sample_points_world(macro.stage12_ik.configuration.data)
    result = {side: {} for side in side_cfg}
    for side, cfg in side_cfg.items():
        solver = cfg['solver']
        for finger in ALL_FINGERS:
            fid = int(solver.tip_ids[finger])
            body_id, tip_body = macro.stage12_ik._body_local_point(fid, solver.tip_local_offsets[finger])
            sample_ids = np.flatnonzero(surface_limit._sample_body_ids == body_id)
            if not sample_ids.size:
                raise ValueError(f'OMOMO {side}:{finger} has no terminal collision surface')
            sample = int(sample_ids[np.argmin(np.linalg.norm(surface_limit._sample_local_points[sample_ids]-tip_body, axis=1))])
            pin.forwardKinematics(model, data, neutral); pin.updateFramePlacements(model, data)
            local = data.oMf[fid].inverse().act(samples_world[sample])
            drivers = _final_driver_indices(solver, (finger,))
            couplings = _reachable_mimic_couplings(cfg['mimic_couplings'], drivers)
            radii = {}
            joint = int(model.frames[fid].parentJoint)
            radius = float(np.linalg.norm(model.frames[fid].placement.act(local)))
            while joint != int(model.frames[int(cfg['hand_id'])].parentJoint):
                radii[int(model.joints[joint].idx_q)] = radius
                radius += float(np.linalg.norm(model.jointPlacements[joint].translation))
                joint = int(model.parents[joint])
                if joint == 0:
                    raise ValueError('OMOMO fingertip is not a descendant of its hand frame')
            grids = []
            for driver in drivers:
                factors = {int(driver): 1.0}
                for source, target, multiplier, _ in couplings:
                    if source in factors: factors[int(target)] = factors[int(source)]*float(multiplier)
                motion_bound = sum(abs(factor)*radii.get(joint_q,0.0) for joint_q,factor in factors.items())
                lower, upper = macro.mimic_feasible_lower[driver], macro.mimic_feasible_upper[driver]
                count = max(1, int(np.ceil((upper-lower)*motion_bound*len(drivers)/OMOMO_HAND_OBJECT_CONTACT_BAND_M)))
                grids.append(np.linspace(lower,upper,count+1))
            points = []
            for values in product(*grids):
                q = neutral.copy(); q[drivers] = values
                for source, target, multiplier, offset in couplings: q[target] = multiplier*q[source]+offset
                pin.forwardKinematics(model,data,q); pin.updateFramePlacements(model,data)
                points.append(data.oMf[int(cfg['hand_id'])].inverse().act(data.oMf[fid].act(local)))
            result[side][finger] = dict(points_local=np.asarray(points), sample_index=sample, primitive_index=int(surface_limit._sample_prim_idx[sample]))
    return result


def _annotate_omomo_robot_surface_contacts(side_targets_seq, surface_limit, macro, trajectory, side_cfg):
    """Find contact episodes from robot finger reach, independent of source fingers."""
    frame_count = len(side_targets_seq)
    if np.asarray(trajectory).shape[0] != frame_count:
        raise ValueError('OMOMO contact trajectory length does not match targets')
    workspaces = _omomo_distal_surface_workspaces(surface_limit,macro,side_cfg)
    scores = {side:{} for side in side_cfg}
    for frame_index, side_targets in enumerate(side_targets_seq):
        target = next(value for value in side_targets.values() if value is not None)
        surface_limit.set_objects(tuple(target['collision_objects']))
        pin.forwardKinematics(macro.model,macro.data,trajectory[frame_index]); pin.updateFramePlacements(macro.model,macro.data)
        for side, cfg in side_cfg.items():
            frame_target = side_targets[side]
            frame_target.update(contact_fingers=(),contact_object_names_by_finger={},surface_witness_primitive_by_finger={},surface_witness_sample_by_finger={},robot_surface_contact_points=(),contact_source='omomo_robot_distal_surface_reach',contact_frame_index=frame_index)
            hand = macro.data.oMf[int(cfg['hand_id'])]
            for finger, workspace in workspaces[side].items():
                world = hand.translation+np.einsum('ij,nj->ni',hand.rotation,workspace['points_local'])
                for obj in surface_limit._objects:
                    distance = np.asarray(obj['sdf'].omomo_signed_distance_world(world),dtype=float)
                    if not np.isfinite(distance).all(): raise FloatingPointError('OMOMO finger reach has non-finite material distance')
                    track = scores[side].setdefault((finger,str(obj['name'])),np.full(frame_count,np.inf))
                    track[frame_index] = float(np.min(np.abs(distance)))
    minimum_frames = int(np.ceil(1.0/ACTIVE_STEP_FRACTION))
    for side, tracks in scores.items():
        active = {key:_keep_persistent_omomo_contact(values<=OMOMO_HAND_OBJECT_CONTACT_BAND_M,minimum_frames) for key,values in tracks.items()}
        for finger in ALL_FINGERS:
            names = [name for f,name in tracks if f==finger]
            assignment = [min((name for name in names if active[(finger,name)][t]),key=lambda name:tracks[(finger,name)][t],default=None) for t in range(frame_count)]
            start = 0
            while start < frame_count:
                name = assignment[start]
                if name is None: start += 1; continue
                end = start+1
                while end<frame_count and assignment[end]==name: end += 1
                workspace = workspaces[side][finger]; sample = workspace['sample_index']; primitive = workspace['primitive_index']
                point = dict(finger=finger,frame_name=str(surface_limit.model.body(int(surface_limit._sample_body_ids[sample])).name),local_point=surface_limit._sample_local_points[sample].copy(),object_names=(name,))
                for t in range(start,end):
                    target = side_targets_seq[t][side]
                    target['contact_fingers'] += (finger,)
                    target['contact_object_names_by_finger'][finger] = (name,)
                    target['surface_witness_primitive_by_finger'][finger] = primitive
                    target['surface_witness_sample_by_finger'][finger] = sample
                    target['robot_surface_contact_points'] += (point,)
                start = end
    _annotate_omomo_surface_contact_transitions(side_targets_seq)
    for side in side_cfg:
        for frame in side_targets_seq:
            target = frame[side]
            for finger in target['surface_contact_fingers']:
                workspace = workspaces[side][finger]
                target['surface_witness_primitive_by_finger'][finger] = workspace['primitive_index']
                target['surface_witness_sample_by_finger'][finger] = workspace['sample_index']

def _final_driver_indices(solver: HandRetargeter, fingers: tuple[str, ...]) -> np.ndarray:
    indices = []
    finger_names = {str(finger).lower() for finger in fingers}
    for q_idx, semantic_finger in zip(solver.primary_idx, solver.primary_finger_names):
        if str(semantic_finger).lower() in finger_names:
            indices.append(int(q_idx))
    return np.asarray(indices, dtype=int)


def _reachable_mimic_couplings(couplings, driver_indices) -> tuple[tuple[int, int, float, float], ...]:
    active = {int(value) for value in np.asarray(driver_indices, dtype=int).reshape(-1).tolist()}
    selected = []
    while True:
        newly_selected = [tuple(coupling) for coupling in couplings if int(coupling[0]) in active and int(coupling[1]) not in active]
        if not newly_selected:
            return tuple(selected)
        selected.extend(newly_selected)
        active.update(int(coupling[1]) for coupling in newly_selected)


def _build_side_configs_from_solvers(model, data, macro, hand_solvers: dict[str, HandRetargeter], *, optimize_fingers: bool = True) -> dict:
    configs = {
        "L": {
            "solver": hand_solvers["L"],
            "arm_idx": np.asarray(macro.arm_q_indices_l, dtype=int),
            "shoulder_id": macro.ids["l_shoulder"],
            "elbow_id": macro.ids["l_elbow"],
            "hand_id": macro.ids["l_hand"],
            "palm_local_key": "l_palm_proxy_local",
        },
        "R": {
            "solver": hand_solvers["R"],
            "arm_idx": np.asarray(macro.arm_q_indices_r, dtype=int),
            "shoulder_id": macro.ids["r_shoulder"],
            "elbow_id": macro.ids["r_elbow"],
            "hand_id": macro.ids["r_hand"],
            "palm_local_key": "r_palm_proxy_local",
        },
    }
    for side, cfg in configs.items():
        cfg["torso_id"] = int(macro.ids["torso"])
        solver = cfg["solver"]
        cfg["optimize_fingers"] = bool(optimize_fingers)
        cfg["primary_driver_idx"] = _final_driver_indices(solver, PRIMARY_FINGERS)
        cfg["secondary_driver_idx"] = _final_driver_indices(solver, SECONDARY_FINGERS)
        cfg["primary_idx"] = np.asarray(
            sorted(
                set(int(v) for v in cfg["primary_driver_idx"].tolist())
                | set(int(v) for v in cfg["secondary_driver_idx"].tolist())
            ),
            dtype=int,
        )
        if not optimize_fingers:
            cfg["primary_driver_idx"] = np.zeros((0,), dtype=int)
            cfg["secondary_driver_idx"] = np.zeros((0,), dtype=int)
            cfg["primary_idx"] = np.zeros((0,), dtype=int)
        cfg["mimic_couplings"] = _reachable_mimic_couplings(tuple(getattr(solver, "mimic_couplings", ())), cfg["primary_idx"])
        cfg["mimic_q_indices"] = np.asarray(
            sorted({int(c[1]) for c in cfg["mimic_couplings"]}),
            dtype=int,
        )
        cfg["chain_macro_ids"] = _build_chain_macro_ids(model, solver)
        cfg["model_hand_scale"] = _model_hand_scale(model, data, int(cfg["hand_id"]), solver)
    for side, cfg in configs.items():
        cfg["semantic_basis_local"] = _neutral_semantic_basis_local(model, data, macro, cfg, side)
    return configs


def _build_side_configs(model, data, macro, urdf: str, *, optimize_fingers: bool = True) -> dict:
    return _build_side_configs_from_solvers(model, data, macro, {side: HandRetargeter(urdf, side) for side in ("L", "R")}, optimize_fingers=optimize_fingers)


def _build_side_target(q_frame: np.ndarray, targets: dict, side: str, cfg: dict, model, data) -> dict | None:
    side_key = side.lower()
    target_pkg = _select_final_target_package(targets, side)
    if str(targets.get("source_dataset", "")).upper() in {"HUMOTO", "GRAB", "LAFAN1"}:
        pin.framesForwardKinematics(model, data, q_frame)
        torso = data.oMf[int(cfg["torso_id"])]
        reference = np.asarray(targets["torso_ref"]); scaled = np.asarray(targets[f"{side_key}_wrist_scaled_ref"])
        delta = (1.0-_side_position_track_alpha(targets,side))*(torso.translation+torso.rotation@reference[:3,:3].T@(scaled[:3,3]-reference[:3,3])-scaled[:3,3])
        target_pkg = copy.deepcopy(target_pkg)
        target_pkg["wrist_ref"][:3,3] += delta
        if str(targets.get("source_dataset", "")).upper() == "LAFAN1":
            target_pkg["wrist_ref"][:3,:3] = torso.rotation @ np.asarray(targets[f"{side_key}_wrist_torso_ref"])[:3,:3]
            target_pkg["palm_ref"] = target_pkg["wrist_ref"][:3,3] + target_pkg["wrist_ref"][:3,:3] @ np.asarray(targets[cfg["palm_local_key"]], dtype=float)
        elif target_pkg["palm_ref"] is not None: target_pkg["palm_ref"] += delta
        for pose in target_pkg["tips"].values(): pose[:3,3] += delta
        for chain in target_pkg["chain"].values():
            for pose in chain.values(): pose[:3,3] += delta
    tips_target = {
        str(finger): np.asarray(pose, dtype=float).copy()
        for finger, value in _target_dict(target_pkg["tips"]).items()
        if (pose := _as_pose(value)) is not None
    }
    chain_target = target_pkg["chain"]
    wrist_ref = target_pkg["wrist_ref"]
    palm_local = np.asarray(targets.get(cfg["palm_local_key"], np.zeros(3)), dtype=float).reshape(3)
    palm_ref = target_pkg["palm_ref"]

    pin.forwardKinematics(model, data, q_frame)
    pin.updateFramePlacements(model, data)
    elbow_id = int(cfg["elbow_id"])
    hand_id = int(cfg["hand_id"])
    p_hand = data.oMf[hand_id].translation.copy()
    R_hand = data.oMf[hand_id].rotation.copy()
    source_dataset = str(targets.get("source_dataset", "")).strip().upper()
    arm_tracking_frame = str(targets.get("final_arm_tracking_frame", "")).strip().lower()
    if arm_tracking_frame != "world":
        raise ValueError(f"Refine {side} arm tracking frame must be 'world', got {arm_tracking_frame!r}")
    elbow_ref_world = _as_point(targets.get(f"{side_key}_elbow_pos", None))
    if source_dataset in {"HUMOTO", "GRAB", "LAFAN1"}:
        torso = data.oMf[int(cfg["torso_id"])]; reference = np.asarray(targets["torso_ref"])
        elbow_ref_world = torso.act(reference[:3,:3].T @ (elbow_ref_world-reference[:3,3]))
    if elbow_ref_world is None:
        raise ValueError(f"Refine {side} world-frame arm tracking requires a finite elbow target")

    if wrist_ref is None:
        p_wrist_ref = p_hand.copy()
        R_wrist_ref = R_hand.copy()
    else:
        p_wrist_ref = np.asarray(wrist_ref[:3, 3], dtype=float)
        R_wrist_ref = np.asarray(wrist_ref[:3, :3], dtype=float)
    if source_dataset != "OMOMO" and palm_ref is None and wrist_ref is not None:
        palm_ref = p_wrist_ref + R_wrist_ref @ palm_local

    if source_dataset == "OMOMO":
        semantic_basis_local = np.asarray(cfg["semantic_basis_local"], dtype=float)
        R_sem_world = R_hand @ semantic_basis_local
        palm_ref = p_hand + R_hand @ palm_local
    else:
        semantic_basis_local = np.asarray(cfg["semantic_basis_local"], dtype=float)
        R_sem_world = R_wrist_ref @ semantic_basis_local
    if semantic_basis_local.shape != (3, 3) or R_sem_world.shape != (3, 3) or not np.all(np.isfinite(semantic_basis_local)) or not np.all(np.isfinite(R_sem_world)):
        raise ValueError(f"Refine {side} palm orientation target is invalid")

    solver = cfg["solver"]
    primary_idx = np.asarray(cfg["primary_idx"], dtype=int)
    hand_shape_anchor_q = (
        {}
        if source_dataset == "OMOMO"
        else {
            int(q_idx): float(q_frame[int(q_idx)])
            for q_idx in primary_idx.tolist()
        }
    )
    tip_entries = []
    scale_values = []
    primary_points = []
    for finger in ALL_FINGERS:
        mat = tips_target.get(finger, None)
        pose = _as_pose(mat)
        fid = solver.tip_ids.get(finger, None)
        if pose is None or fid is None:
            continue
        target = np.asarray(pose[:3, 3], dtype=float)
        primary_points.append(target)
        dist = float(np.linalg.norm(target - p_wrist_ref))
        if np.isfinite(dist) and dist > 1e-12:
            scale_values.append(dist)
        local_offset = solver.tip_local_offsets.get(finger, np.zeros(3, dtype=float))
        target_local = R_wrist_ref.T @ (target - p_wrist_ref)
        entry = {
            "name": finger,
            "finger": finger,
            "fid": int(fid),
            "frame_name": str(solver.model.frames[int(fid)].name),
            "local_offset": local_offset,
            "target_world": target,
            "target_local": target_local,
        }
        tip_entries.append(entry)

    if len(primary_points) >= 2:
        pair_dist = float(np.linalg.norm(primary_points[0] - primary_points[1]))
        if np.isfinite(pair_dist) and pair_dist > 1e-12:
            scale_values.append(pair_dist)

    contact_fingers = _contact_fingers_from_targets(targets, side_key)
    contact_object_names_by_finger = _contact_object_names_by_finger(targets, side_key)
    tip_contact_points = () if source_dataset == "OMOMO" else tuple(dict(spec) for spec in targets.get(f"{side_key}_object_contact_points", ()))

    for finger in PRIMARY_FINGERS:
        chain = _target_dict(chain_target.get(finger, None))
        frame_ids = cfg["chain_macro_ids"].get(finger, {})
        for label, mat in chain.items():
            if label == "tip":
                continue
            pose = _as_pose(mat)
            fid = frame_ids.get(label, None)
            if pose is None or fid is None:
                continue
            target = np.asarray(pose[:3, 3], dtype=float)
            dist = float(np.linalg.norm(target - p_wrist_ref))
            if np.isfinite(dist) and dist > 1e-12:
                scale_values.append(dist)

    has_position_target = bool(tip_entries) or wrist_ref is not None or palm_ref is not None
    has_orientation_target = wrist_ref is not None or bool(chain_target) or bool(tips_target)
    if not (has_position_target or has_orientation_target):
        return None

    length_scale = _safe_mean(scale_values)
    if not np.isfinite(length_scale) or length_scale <= 1e-12:
        length_scale = float(cfg.get("model_hand_scale", 1.0))
    if not np.isfinite(length_scale) or length_scale <= 1e-12:
        length_scale = 1.0


    return {
        "source_dataset": source_dataset,
        "arm_tracking_frame": arm_tracking_frame,
        "target_mode": str(target_pkg.get("target_mode", "world_contact")),
        "target_alpha": float(target_pkg.get("target_alpha", 1.0)),
        "tips_target": tips_target,
        "hand_shape_anchor_q": hand_shape_anchor_q,
        "tip_entries": tip_entries,
        "elbow_id": elbow_id,
        "hand_id": hand_id,
        "palm_local": palm_local,
        "wrist_ref_world": p_wrist_ref,
        "wrist_ref_rotation": R_wrist_ref,
        "elbow_ref_world": elbow_ref_world,
        "palm_ref_world": palm_ref,
        "collision_objects": _target_collision_objects(targets),
        "contact_fingers": contact_fingers,
        "contact_object_names_by_finger": contact_object_names_by_finger,
        "tip_contact_points": tip_contact_points,
        "R_sem_world": R_sem_world,
        "semantic_basis_local": semantic_basis_local,
        "length_scale": float(length_scale),
        "finger_temporal_priority": FINGER_TEMPORAL_PRIORITY,
        "position_track_active": bool(has_position_target),
    }


def _build_hand_object_sdf(
    object_mesh_path: str | None,
    *,
    auto_unit_scale: bool = True,
    use_humoto_object_sdf: bool = False,
):
    if not object_mesh_path or ApproxMeshSDF is None:
        return None
    sdf_type = HumotoMeshSDF if use_humoto_object_sdf else ApproxMeshSDF
    return sdf_type(
        str(object_mesh_path),
        auto_unit_scale=bool(auto_unit_scale),
    )


def _build_hand_object_clearance(urdf: str, model, object_sdf, *, precomputed_link_samples=None):
    if object_sdf is None or HandObjectClearanceSDF is None:
        return None
    return HandObjectClearanceSDF(
        urdf,
        model,
        object_sdf,
        margin_m=HAND_OBJECT_MARGIN,
        surface_gap_m=HAND_OBJECT_SURFACE_GAP,
        contact_epsilon_m=0.00025,
        samples_per_link=HAND_OBJECT_SURFACE_SAMPLES_PER_LINK,
        vertex_samples_per_link=HAND_OBJECT_VERTEX_SAMPLES_PER_LINK,
        collision_sample_spacing_m=0.00125,
        surface_barrier_link_tokens=(),
        ignored_link_tokens=(),
        precomputed_link_samples=precomputed_link_samples,
    )


class _HandObjectClearanceSet:
    def __init__(
        self,
        urdf: str,
        model,
        initial_mesh_path: str | None = None,
        initial_object_sdf=None,
        initial_auto_unit_scale: bool = True,
        use_humoto_object_sdf: bool = False,
    ):
        self.urdf = str(urdf)
        self.model = model
        self.use_humoto_object_sdf = bool(use_humoto_object_sdf)
        self._clearance_by_mesh_path: dict[tuple[str, bool], object] = {}
        self._hand_link_samples: dict[str, tuple] | None = None
        if initial_mesh_path:
            mesh_key = str(initial_mesh_path)
            if initial_object_sdf is not None:
                clearance = _build_hand_object_clearance(self.urdf, self.model, initial_object_sdf, precomputed_link_samples=self._hand_link_samples)
                if clearance is not None:
                    self._hand_link_samples = {side: tuple(clearance._samples_by_side[side]) for side in ("L", "R")}
                    self._clearance_by_mesh_path[
                        (mesh_key, bool(initial_auto_unit_scale))
                    ] = clearance
            else:
                self._clearance_for_mesh(
                    mesh_key,
                    auto_unit_scale=bool(initial_auto_unit_scale),
                )

    def _clearance_for_mesh(
        self,
        mesh_path: str,
        *,
        auto_unit_scale: bool,
    ):
        mesh_key = str(mesh_path or "").strip()
        if not mesh_key:
            return None
        cache_key = (mesh_key, bool(auto_unit_scale))
        cached = self._clearance_by_mesh_path.get(cache_key, None)
        if cached is not None:
            return cached
        object_sdf = _build_hand_object_sdf(
            mesh_key,
            auto_unit_scale=bool(auto_unit_scale),
            use_humoto_object_sdf=self.use_humoto_object_sdf,
        )
        clearance = _build_hand_object_clearance(self.urdf, self.model, object_sdf, precomputed_link_samples=self._hand_link_samples)
        if clearance is not None:
            self._hand_link_samples = {side: tuple(clearance._samples_by_side[side]) for side in ("L", "R")}
            self._clearance_by_mesh_path[cache_key] = clearance
        return clearance

    def sample_count(self, side: str | None = None, *, hard_only: bool = False) -> int:
        counts = [
            int(clearance.sample_count(side, hard_only=hard_only))
            for clearance in self._clearance_by_mesh_path.values()
            if clearance is not None
        ]
        return int(sum(counts))

    def prime_objects(self, objects: tuple[dict, ...]) -> None:
        for obj in tuple(objects or ()):
            mesh_path = str(obj.get("mesh_path", "")).strip()
            if mesh_path:
                self._clearance_for_mesh(
                    mesh_path,
                    auto_unit_scale=bool(
                        obj.get("auto_unit_scale", True)
                    ),
                )

    def link_samples(self, side: str) -> tuple:
        for clearance in self._clearance_by_mesh_path.values():
            if clearance is None:
                continue
            return tuple(
                clearance._samples_by_side.get(str(side).upper(), ())
            )
        return ()

    def link_samples_by_name(
        self,
        link_names,
        *,
        samples_per_link: int,
    ) -> tuple:
        for clearance in self._clearance_by_mesh_path.values():
            if clearance is not None:
                return clearance.link_samples_by_name(
                    link_names,
                    samples_per_link=int(samples_per_link),
                )
        return ()


def _build_hand_object_clearance_set(
    urdf: str,
    model,
    initial_mesh_path: str | None,
    initial_object_sdf=None,
    initial_auto_unit_scale: bool = True,
    use_humoto_object_sdf: bool = False,
):
    if ApproxMeshSDF is None or HandObjectClearanceSDF is None:
        return None
    return _HandObjectClearanceSet(
        urdf,
        model,
        initial_mesh_path,
        initial_object_sdf=initial_object_sdf,
        initial_auto_unit_scale=initial_auto_unit_scale,
        use_humoto_object_sdf=use_humoto_object_sdf,
    )


def _configure_mode_contact_clearance(side_targets: dict[str, dict | None]) -> None:
    for target in side_targets.values():
        if target is None:
            continue
        actual_contact = set(str(v) for v in target.get("contact_fingers", ()))
        surface_contact_points = []
        seen = set()
        for spec in tuple(target.get("tip_contact_points", ())) + tuple(target.get("robot_surface_contact_points", ())):
            finger = str(spec.get("finger", ""))
            object_names = tuple(
                str(name).strip()
                for name in spec.get("object_names", ())
                if str(name).strip()
            )
            if finger not in actual_contact or not object_names:
                continue
            point_spec = dict(spec)
            point_spec["object_names"] = object_names
            point_spec["alpha"] = 1.0
            key = (
                point_spec.get("frame_id", point_spec.get("frame_name")),
                tuple(np.round(np.asarray(point_spec["local_point"], dtype=float).reshape(3), decimals=9)),
                object_names,
            )
            if key in seen:
                continue
            seen.add(key)
            surface_contact_points.append(point_spec)
        target["object_contact_points"] = tuple(surface_contact_points)


def _build_fingertip_collision_primitives(
    macro,
    side_cfg: dict,
    sides: tuple[str, ...],
) -> tuple[PrimitiveCollisionShape, ...]:
    primitives = []
    for side in sides:
        cfg = side_cfg[side]
        solver = cfg["solver"]
        group = f"{side.lower()}_hand"
        for finger in ALL_FINGERS:
            fid = solver.tip_ids.get(finger, None)
            if fid is None:
                continue
            body_id, local_point = macro.stage12_ik._body_local_point(
                int(fid),
                solver.tip_local_offsets.get(finger, None),
            )
            local_point = np.asarray(local_point, dtype=float).reshape(3)
            primitives.append(PrimitiveCollisionShape(
                name=f"{side}_{finger}_fingertip_point",
                group=group,
                body_id=int(body_id),
                local_a=local_point.copy(),
                local_b=local_point.copy(),
                radius=0.0,
            ))
    return tuple(primitives)


def _build_final_self_collision_limit(
    macro,
    side_cfg: dict,
    sides: tuple[str, ...] = ("L", "R"),
    *,
    minimum_distance: float = FINAL_SELF_COLLISION_SOLVER_DISTANCE_M,
    include_hand_geometry: bool = True,
):
    side_prefixes = tuple(f"{side.lower()}_" for side in sides)
    moving_groups = {str(group) for group in FINAL_COLLISION_MOVING_GROUPS if str(group).startswith(side_prefixes)}
    if not include_hand_geometry:
        moving_groups -= {"l_hand", "r_hand"}
    body_groups = {str(v) for v in FINAL_COLLISION_BODY_GROUPS}
    groups = moving_groups | body_groups

    primitives = tuple(
        p for p in tuple(getattr(macro, "collision_primitives", ()))
        if str(getattr(p, "group", "")) in groups
    )
    if include_hand_geometry:
        primitives += _build_fingertip_collision_primitives(macro, side_cfg, sides)
    if len(primitives) < 2:
        return None
    model = macro.stage12_ik.model
    geom_groups = {}
    for geom_id in range(int(model.ngeom)):
        if int(model.geom_contype[geom_id]) == 0 and int(model.geom_conaffinity[geom_id]) == 0:
            continue
        group = mujoco_collision_group(model, geom_id)
        if group in groups:
            geom_groups[int(geom_id)] = group
    # Refine must use the same contact-pair policy already selected by Macro.
    pair_selector = mujoco_emittable_self_collision_pairs if macro.include_macro_arm_wrist_clearance else mujoco_self_collision_pairs
    eligible_geom_pairs = frozenset(pair for pair in pair_selector(model, geom_groups) if geom_groups[pair[0]] in moving_groups or geom_groups[pair[1]] in moving_groups)
    eligible_group_pairs = {tuple(sorted((geom_groups[left], geom_groups[right]))) for left, right in eligible_geom_pairs}
    broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=eligible_group_pairs, minimum_distance=float(minimum_distance), detection_distance=FINAL_SELF_COLLISION_DETECTION_DISTANCE_M, gain=0.85, allow_same_group_pairs=True)
    limit = MujocoGeomSelfCollisionLimit(model, geom_groups, broadphase=broadphase, minimum_distance=float(minimum_distance), detection_distance=FINAL_SELF_COLLISION_DETECTION_DISTANCE_M, gain=0.85,  eligible_geom_pairs=eligible_geom_pairs, margin_specific_backtracking=True, constrain_all_near_pairs=True)
    limit.allow_initial_infeasibility = True
    return limit if limit.geom_id_pairs else None


def _build_final_ground_collision_limit(macro, *, ground_groups: set[str]):
    macro_limit = macro.stage1_ground_collision_limit
    if macro_limit is None:
        raise ValueError("Refine body-ground clearance requires the Macro ground collision geometry")
    if not isinstance(macro_limit, MujocoGeomGroundCollisionLimit):
        raise TypeError("Refine requires the Macro exact URDF ground collision geometry")
    body_primitives = tuple(primitive for primitive in macro.collision_primitives if str(primitive.group) in ground_groups)
    body_geom_groups = {geom_id: group for geom_id in range(macro.stage12_ik.model.ngeom) if (macro.stage12_ik.model.geom_contype[geom_id] or macro.stage12_ik.model.geom_conaffinity[geom_id]) and (group := mujoco_collision_group(macro.stage12_ik.model, geom_id)) in ground_groups}
    broadphase = PrimitiveGroundCollisionLimit(macro.stage12_ik.model, body_primitives, detection_distance=macro_limit.detection_distance, gain=macro_limit.gain, max_recovery_step=macro_limit.max_recovery_step, project_shared_free_root=False)
    limit = MujocoGeomGroundCollisionLimit(macro.stage12_ik.model, body_geom_groups, broadphase=broadphase, detection_distance=macro_limit.detection_distance, gain=macro_limit.gain, max_recovery_step=macro_limit.max_recovery_step, project_shared_free_root=False)
    limit.allow_initial_infeasibility = True
    return limit


def _build_final_mimic_coupling_limit(
    macro,
    side_cfg: dict,
    sides: tuple[str, ...] = ("L", "R"),
):
    q_to_v = np.asarray(macro.q_to_v, dtype=int)
    pin_q_to_mj_q = np.asarray(macro.stage12_ik.pin_q_to_mj_q, dtype=int)
    pin_v_to_mj_v = np.asarray(macro.stage12_ik.pin_v_to_mj_v, dtype=int)
    couplings = []
    seen = set()
    for side in sides:
        cfg = side_cfg[side]
        for source_q, target_q, multiplier, offset in cfg.get("mimic_couplings", ()):
            key = (int(source_q), int(target_q))
            if key in seen:
                continue
            seen.add(key)
            source_pin_v = int(q_to_v[int(source_q)])
            target_pin_v = int(q_to_v[int(target_q)])
            if source_pin_v < 0 or target_pin_v < 0:
                raise RuntimeError(
                    f"Refine mimic coupling has no velocity coordinate: {key}"
                )
            couplings.append((
                int(pin_q_to_mj_q[int(source_q)]),
                int(pin_q_to_mj_q[int(target_q)]),
                int(pin_v_to_mj_v[source_pin_v]),
                int(pin_v_to_mj_v[target_pin_v]),
                float(multiplier),
                float(offset),
            ))
    if not couplings:
        return None
    return JointMimicCouplingLimit(
        macro.stage12_ik.model,
        couplings,
    )


def _apply_final_mimic_feasible_bounds(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    side_cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(q_lo, dtype=float).copy()
    upper = np.asarray(q_hi, dtype=float).copy()
    for side in ("L", "R"):
        cfg = side_cfg[side]
        couplings = tuple(cfg.get("mimic_couplings", ()))
        try:
            lower, upper = mimic_feasible_position_bounds(lower, upper, couplings)
        except ValueError as exc:
            raise RuntimeError(f"Refine {side} mimic graph is incompatible with joint limits: {exc}") from exc
        source_indices = {int(source_q) for source_q, _, _, _ in couplings}
        cfg["mimic_source_bounds"] = tuple(
            (int(source_q), float(lower[source_q]), float(upper[source_q]))
            for source_q in sorted(source_indices)
        )
    return lower, upper


def _fixed_descendant_body_names(model, root_body_name: str) -> tuple[str, ...]:
    root_id = int(model.body(str(root_body_name)).id)
    fixed_body_ids = {root_id}
    changed = True
    while changed:
        changed = False
        for body_id in range(1, int(model.nbody)):
            if body_id not in fixed_body_ids and int(model.body_parentid[body_id]) in fixed_body_ids and int(model.body_jntnum[body_id]) == 0:
                fixed_body_ids.add(body_id)
                changed = True
    return tuple(str(model.body(body_id).name) for body_id in sorted(fixed_body_ids))


def _build_final_object_collision_limits(
    macro,
    hand_object_clearance,
    *,
    use_omomo_signed_sdf: bool,
    use_humoto_object_sdf: bool,
) -> dict[str, SDFObjectCollisionLimit]:
    mesh_query_parallel_threshold = 2048 if use_omomo_signed_sdf else 512
    moving_groups = {str(v) for v in FINAL_COLLISION_MOVING_GROUPS}
    capsule_primitives = tuple(
        p for p in tuple(getattr(macro, "collision_primitives", ()))
        if str(getattr(p, "group", "")) in moving_groups
        and (
            not str(getattr(p, "group", "")).endswith("_hand")
            or "wrist" in str(getattr(p, "name", "")).lower()
        )
    )
    limits: dict[str, SDFObjectCollisionLimit] = {}
    if capsule_primitives and not use_omomo_signed_sdf:
        limits["arm_wrist_capsules"] = SDFObjectCollisionLimit(
            macro.stage12_ik.model,
            capsule_primitives,
            ignored_groups=(),
            minimum_distance=FINAL_ARM_WRIST_OBJECT_MARGIN,
            detection_distance=OBJECT_SDF_QUERY_DISTANCE_M,
            gain=0.85,
            sample_count=7,
            mesh_query_parallel_threshold=mesh_query_parallel_threshold,
            blocked_v_indices=macro.stage12_ik.pin_v_to_mj_v[:6],
            group_minimum_distances={
                "l_hand": HAND_OBJECT_MARGIN,
                "r_hand": HAND_OBJECT_MARGIN,
            },
            use_omomo_signed_sdf=bool(use_omomo_signed_sdf),
            use_humoto_object_sdf=bool(use_humoto_object_sdf),
            contact_target_is_clearance=bool(use_omomo_signed_sdf),
            nonlinear_feasibility_tolerance=OMOMO_MATERIAL_SDF_NUMERICAL_TOLERANCE_M if use_omomo_signed_sdf else None,
            soft_feasibility_recovery=bool(use_omomo_signed_sdf),
            enforce_penetration_recovery=bool(use_omomo_signed_sdf),
            closest_sample_constraint_per_primitive=bool(use_omomo_signed_sdf),
        )

    if capsule_primitives and use_omomo_signed_sdf:
        if hand_object_clearance is None:
            raise RuntimeError(
                "OMOMO Refine arm/wrist surface geometry requires URDF mesh samples"
            )
        link_specs = tuple(dict.fromkeys(
            (
                str(primitive.group),
                str(
                    macro.stage12_ik.model.body(
                        int(primitive.body_id)
                    ).name
                ),
            )
            for primitive in capsule_primitives
        ))
        link_samples = {
            str(samples.link_name): samples
            for samples in hand_object_clearance.link_samples_by_name(
                (link_name for _, link_name in link_specs),
                samples_per_link=ARM_WRIST_OBJECT_SURFACE_SAMPLES_PER_LINK,
            )
        }
        arm_wrist_surface_primitives = []
        for group, link_name in link_specs:
            samples = link_samples.get(link_name, None)
            if samples is None:
                raise RuntimeError(
                    f"OMOMO Refine is missing arm/wrist URDF surface samples for {link_name!r}"
                )
            body_points = []
            body_ids = []
            for local_point in np.asarray(
                samples.points_local,
                dtype=float,
            ):
                body_id, body_local = macro.stage12_ik._body_local_point(
                    int(samples.frame_id),
                    np.asarray(local_point, dtype=float),
                )
                body_ids.append(int(body_id))
                body_points.append(
                    np.asarray(body_local, dtype=float).copy()
                )
            if len(set(body_ids)) != 1 or not body_points:
                raise RuntimeError(
                    f"Arm/wrist surface link {link_name!r} does not map to one MuJoCo body"
                )
            points_local = np.asarray(body_points, dtype=float)
            representative = np.mean(points_local, axis=0)
            arm_wrist_surface_primitives.append(
                PrimitiveCollisionShape(
                    name=f"arm_wrist_surface:{group}:{link_name}",
                    group=group,
                    body_id=int(body_ids[0]),
                    local_a=representative.copy(),
                    local_b=representative.copy(),
                    radius=0.0,
                    sample_points_local=points_local.copy(),
                )
            )
        limits["arm_wrist_surface"] = SDFObjectCollisionLimit(
            macro.stage12_ik.model,
            tuple(arm_wrist_surface_primitives),
            ignored_groups=(),
            minimum_distance=FINAL_ARM_WRIST_OBJECT_MARGIN,
            detection_distance=OBJECT_SDF_QUERY_DISTANCE_M,
            gain=0.85,
            sample_count=1,
            mesh_query_parallel_threshold=mesh_query_parallel_threshold,
            blocked_v_indices=macro.stage12_ik.pin_v_to_mj_v[:6],
            use_omomo_signed_sdf=True,
            contact_target_is_clearance=True,
            nonlinear_feasibility_tolerance=OMOMO_MATERIAL_SDF_NUMERICAL_TOLERANCE_M,
            soft_feasibility_recovery=False,
            enforce_penetration_recovery=False,
            closest_sample_constraint_per_primitive=True,
        )

    surface_primitives = []
    if hand_object_clearance is not None:
        for side in ("L", "R"):
            group = f"{side.lower()}_hand"
            for link_samples in hand_object_clearance.link_samples(side):
                frame_id = int(link_samples.frame_id)
                body_points = []
                body_ids = []
                for local_point in np.asarray(link_samples.points_local, dtype=float):
                    body_id, body_local = macro.stage12_ik._body_local_point(
                        frame_id,
                        np.asarray(local_point, dtype=float),
                    )
                    body_ids.append(int(body_id))
                    body_points.append(np.asarray(body_local, dtype=float).copy())
                if len(set(body_ids)) != 1 or not body_points:
                    raise RuntimeError(
                        f"Hand surface link {link_samples.link_name!r} does not map to one MuJoCo body"
                    )
                points_local = np.asarray(body_points, dtype=float)
                representative = np.mean(points_local, axis=0)
                surface_primitives.append(PrimitiveCollisionShape(
                    name=f"hand_surface:{side}:{link_samples.link_name}",
                    group=group,
                    body_id=int(body_ids[0]),
                    local_a=representative.copy(),
                    local_b=representative.copy(),
                    radius=0.0,
                    sample_points_local=points_local.copy(),
                ))
        if use_omomo_signed_sdf:
            existing_body_ids = {int(primitive.body_id) for primitive in surface_primitives}
            semantic_root_ids = set()
            for side in ("L", "R"):
                group = f"{side.lower()}_hand"
                root_name = macro.semantics.require_frame(f"{side.lower()}_hand")
                semantic_root_ids.add(int(macro.stage12_ik.model.body(root_name).id))
                missing_link_names = tuple(name for name in _fixed_descendant_body_names(macro.stage12_ik.model, root_name) if int(macro.stage12_ik.model.body(name).id) not in existing_body_ids)
                for link_samples in hand_object_clearance.link_samples_by_name(missing_link_names, samples_per_link=ARM_WRIST_OBJECT_SURFACE_SAMPLES_PER_LINK):
                    body_points = []
                    body_ids = []
                    for local_point in np.asarray(link_samples.points_local, dtype=float):
                        body_id, body_local = macro.stage12_ik._body_local_point(int(link_samples.frame_id), np.asarray(local_point, dtype=float))
                        body_ids.append(int(body_id))
                        body_points.append(np.asarray(body_local, dtype=float).copy())
                    if len(set(body_ids)) != 1 or not body_points:
                        raise RuntimeError(f"OMOMO hand surface link {link_samples.link_name!r} does not map to one MuJoCo body")
                    points_local = np.asarray(body_points, dtype=float)
                    representative = np.mean(points_local, axis=0)
                    surface_primitives.append(PrimitiveCollisionShape(name=f"hand_surface:{side}:{link_samples.link_name}", group=group, body_id=int(body_ids[0]), local_a=representative.copy(), local_b=representative.copy(), radius=0.0, sample_points_local=points_local.copy()))
                    existing_body_ids.add(int(body_ids[0]))
            if not semantic_root_ids.issubset(existing_body_ids):
                raise RuntimeError("OMOMO hand material surface is missing a semantic palm root")
    if surface_primitives:
        hand_minimum_distance = HAND_OBJECT_MARGIN
        limits["hand_surface"] = SDFObjectCollisionLimit(
            macro.stage12_ik.model,
            tuple(surface_primitives),
            ignored_groups=(),
            minimum_distance=hand_minimum_distance,
            detection_distance=OBJECT_SDF_QUERY_DISTANCE_M,
            gain=0.85,
            sample_count=1,
            mesh_query_parallel_threshold=mesh_query_parallel_threshold,
            blocked_v_indices=macro.stage12_ik.pin_v_to_mj_v[:6],
            group_minimum_distances={
                "l_hand": hand_minimum_distance,
                "r_hand": hand_minimum_distance,
            },
            use_signed_distance_for_open_meshes=False,
            preserve_open_mesh_side=not bool(use_omomo_signed_sdf),
            use_omomo_signed_sdf=bool(use_omomo_signed_sdf),
            use_humoto_object_sdf=bool(use_humoto_object_sdf),
            contact_target_is_clearance=bool(use_omomo_signed_sdf),
            nonlinear_feasibility_tolerance=OMOMO_MATERIAL_SDF_NUMERICAL_TOLERANCE_M if use_omomo_signed_sdf else None,
            soft_feasibility_recovery=bool(use_omomo_signed_sdf),
            closest_sample_constraint_per_primitive=bool(use_omomo_signed_sdf),
        )
    if "hand_surface" in limits and not use_omomo_signed_sdf:
        hand_groups = {geom_id: mujoco_collision_group(macro.stage12_ik.model, geom_id) for geom_id in range(macro.stage12_ik.model.ngeom) if (macro.stage12_ik.model.geom_contype[geom_id] or macro.stage12_ik.model.geom_conaffinity[geom_id]) and mujoco_collision_group(macro.stage12_ik.model, geom_id) in {"l_hand", "r_hand"}}
        limits["hand_surface"].complete_collision_geometry = MujocoGeomObjectCollisionLimit(macro.stage12_ik.model, hand_groups, limits["hand_surface"], detection_distance=limits["hand_surface"].detection_distance)
    if limits:
        shared_object_cache = next(iter(limits.values()))._object_cache
        for limit in limits.values():
            limit._object_cache = shared_object_cache
    return limits


def _text_value(value) -> str:
    try:
        arr = np.asarray(value, dtype=object).reshape(-1)
        if arr.size == 0 or arr[0] is None:
            return ""
        return str(arr[0]).strip()
    except Exception:
        return str(value or "").strip()


def _target_collision_objects(targets: dict) -> tuple[dict, ...]:
    objects = []
    scene_poses = targets.get("scene_object_poses", None)
    scene_mesh_paths = targets.get("scene_object_mesh_paths", None)
    scene_names = targets.get("scene_object_names", None)
    scene_scales = targets.get("scene_object_scales", None)
    scene_demo_scales = targets.get("scene_object_demo_scales", None)
    scene_active = targets.get("scene_object_active", None)
    scene_auto_unit_scale = targets.get(
        "scene_object_auto_unit_scale",
        None,
    )
    if scene_poses is not None and scene_mesh_paths is not None:
        poses_arr = np.asarray(scene_poses, dtype=float)
        paths_arr = np.asarray(scene_mesh_paths, dtype=object).reshape(-1)
        names_arr = np.asarray(scene_names if scene_names is not None else [], dtype=object).reshape(-1)
        scales_arr = np.asarray(
            scene_scales if scene_scales is not None else [],
            dtype=float,
        ).reshape(-1)
        demo_scales_arr = np.asarray(
            scene_demo_scales if scene_demo_scales is not None else [],
            dtype=float,
        ).reshape(-1)
        active_arr = np.asarray(
            scene_active if scene_active is not None else [],
            dtype=bool,
        ).reshape(-1)
        auto_arr = np.asarray(
            (
                scene_auto_unit_scale
                if scene_auto_unit_scale is not None
                else []
            ),
            dtype=bool,
        ).reshape(-1)
        if poses_arr.ndim == 3 and poses_arr.shape[-2:] == (4, 4):
            count = min(int(poses_arr.shape[0]), int(paths_arr.shape[0]))
            collision_enabled = np.asarray(targets.get("scene_object_collision_enabled", np.ones(count, dtype=bool)))
            if collision_enabled.dtype.kind != "b" or collision_enabled.shape != (count,):
                raise ValueError("scene_object_collision_enabled must be a boolean per-object mask")
            for obj_idx in range(count):
                if (
                    not collision_enabled[obj_idx]
                    or (obj_idx < active_arr.shape[0] and not bool(active_arr[obj_idx]))
                ):
                    continue
                mesh_path = _text_value(paths_arr[obj_idx])
                pose = np.asarray(poses_arr[obj_idx], dtype=float)
                if (
                    not mesh_path
                    or not SDFObjectCollisionLimit.is_rigid_object_pose(pose)
                ):
                    continue
                name = _text_value(names_arr[obj_idx]) if obj_idx < names_arr.shape[0] else f"scene_object_{obj_idx}"
                scale = (
                    float(scales_arr[obj_idx])
                    if obj_idx < scales_arr.shape[0]
                    else 1.0
                )
                if not np.isfinite(scale) or scale <= 0.0:
                    raise ValueError(
                        f"scene object {obj_idx} has invalid scale {scale}"
                    )
                if obj_idx >= demo_scales_arr.shape[0]:
                    raise ValueError(f"Scene object {obj_idx} is missing its demo scale")
                demo_scale = float(demo_scales_arr[obj_idx])
                if not np.isfinite(demo_scale) or demo_scale <= 0.0:
                    raise ValueError(
                        f"scene object {obj_idx} has invalid demo scale {demo_scale}"
                    )
                objects.append(
                    {
                        "pose": pose,
                        "mesh_path": mesh_path,
                        "name": name or f"scene_object_{obj_idx}",
                        "scale": demo_scale,
                        "physical_scale": scale,
                        "demo_scale": demo_scale,
                        "auto_unit_scale": (
                            bool(auto_arr[obj_idx])
                            if obj_idx < auto_arr.shape[0]
                            else True
                        ),
                    }
                )

    obj_pose = targets.get("obj_pose", None)
    object_mesh_path = _text_value(targets.get("object_mesh_path", None))
    object_name = _text_value(targets.get("object_name", None)) or "reference_object"
    existing_names = {str(obj.get("name", "")).strip() for obj in objects}
    disabled_object_names = {str(name).strip() for name, enabled in zip(targets.get("scene_object_names", ()), targets.get("scene_object_collision_enabled", ())) if not enabled}
    if object_mesh_path and object_name not in existing_names and object_name not in disabled_object_names:
        pose = np.asarray(obj_pose, dtype=float) if obj_pose is not None else None
        if (
            pose is not None
            and SDFObjectCollisionLimit.is_rigid_object_pose(pose)
        ):
            scale = float(targets.get("object_mesh_scale", 1.0))
            if "object_demo_mesh_scale" not in targets:
                raise ValueError("Reference object is missing its demo scale")
            demo_scale = float(targets["object_demo_mesh_scale"])
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError(
                    f"reference object has invalid scale {scale}"
                )
            if not np.isfinite(demo_scale) or demo_scale <= 0.0:
                raise ValueError(
                    f"reference object has invalid demo scale {demo_scale}"
                )
            objects.append(
                {
                    "pose": pose,
                    "mesh_path": object_mesh_path,
                    "name": object_name,
                    "scale": demo_scale,
                    "physical_scale": scale,
                    "demo_scale": demo_scale,
                    "auto_unit_scale": bool(
                        targets.get(
                            "object_mesh_auto_unit_scale",
                            True,
                        )
                    ),
                }
            )
    return tuple(objects)


def _configure_final_collision_terms(
    self_limit,
    ground_limit,
    object_limits: dict[str, SDFObjectCollisionLimit],
    targets: dict,
    side_targets: dict[str, dict | None],
    macro,
    q_geometry_seed: np.ndarray,
    q_prev: np.ndarray | None,
    previous_targets: dict | None,
):
    limits = []
    object_tasks = []
    if self_limit is not None:
        limits.append(self_limit)
    if ground_limit is not None:
        ground_limit.set_floor_z(float(targets["foot_floor_z"]))
        limits.append(ground_limit)
        object_tasks.append(PrimitiveGroundCollisionTask(ground_limit))
    objects = _target_collision_objects(targets)
    if object_limits and objects:
        previous_objects = (
            ()
            if previous_targets is None
            else _target_collision_objects(previous_targets)
        )
        open_mesh_reference_limits = {
            name: limit
            for name, limit in object_limits.items()
            if bool(getattr(limit, "preserve_open_mesh_side", False))
        }
        previous_sample_points: dict[str, np.ndarray | None] = {
            name: None
            for name in open_mesh_reference_limits
        }
        if open_mesh_reference_limits:
            configuration = macro.stage12_ik.configuration
            if q_prev is not None and previous_objects:
                configuration.update(
                    macro.stage12_ik.pin_to_mj_q(np.asarray(q_prev, dtype=float))
                )
                for name, limit in open_mesh_reference_limits.items():
                    previous_sample_points[name] = limit._sample_points_world(
                        configuration.data
                    ).copy()

        contact_points = []
        for target in side_targets.values():
            if target is not None:
                contact_points.extend(tuple(
                    target.get("object_contact_points", ())
                ))
        valid_body_groups = {str(primitive.group) for primitive in macro.collision_primitives}
        disabled_object_names = {str(name).strip() for name, enabled in zip(targets.get("scene_object_names", ()), targets.get("scene_object_collision_enabled", ())) if not enabled}
        body_contact_pairs = []
        seen_body_contact_pairs = set()
        for spec in tuple(targets.get("body_object_contact_pairs", ()) or ()):
            group = str(spec.get("group", "")).strip()
            if group not in valid_body_groups:
                raise ValueError(f"Unknown full-body object contact group: {group!r}")
            object_name = str(spec.get("object_name", "")).strip()
            if object_name in disabled_object_names:
                continue
            alpha = float(np.clip(spec.get("alpha", 1.0), 0.0, 1.0))
            if not object_name or alpha <= 0.0:
                continue
            pair_key = (group, object_name)
            if pair_key in seen_body_contact_pairs:
                raise ValueError(f"Duplicate full-body object contact pair: {pair_key}")
            seen_body_contact_pairs.add(pair_key)
            localized_pair = {"group": group, "object_name": object_name, "alpha": alpha}
            for reference_key in ("side_reference_point", "side_reference_normal"):
                if spec.get(reference_key, None) is not None:
                    localized_pair[reference_key] = np.asarray(spec[reference_key], dtype=float).reshape(3).copy()
            body_contact_pairs.append(localized_pair)
        inactive_groups = {
            group
            for side, groups in (
                ("L", ("l_upper_arm", "l_forearm", "l_wrist", "l_hand")),
                ("R", ("r_upper_arm", "r_forearm", "r_wrist", "r_hand")),
            )
            if side_targets.get(side, None) is None
            for group in groups
        }
        contact_frame_index = int(targets.get("body_object_contact_frame_index", -1))
        if contact_frame_index < 0:
            raise ValueError("Full-body object contact localization requires a non-negative frame index")
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(np.asarray(q_geometry_seed, dtype=float)))
        for limit_name, object_limit in object_limits.items():
            object_limit.set_objects(objects)
            object_limit.set_disabled_groups(inactive_groups)
            owned_groups = {str(primitive.group) for primitive in object_limit.primitives} - inactive_groups
            object_limit.set_localized_group_object_contacts(tuple(spec for spec in body_contact_pairs if str(spec["group"]) in owned_groups), macro.stage12_ik.configuration, contact_frame_index)
            object_limit.set_contact_points(
                tuple(contact_points),
                target_distance=0.0,
                reset=False,
            )
            surface_targets = []
            if (
                bool(object_limit.use_omomo_signed_sdf)
                and limit_name == "hand_surface"
            ):
                for side, target in side_targets.items():
                    if target is None:
                        continue
                    witnesses = target.get("surface_witness_primitive_by_finger", {})
                    for finger in target.get("surface_contact_fingers", ()):
                        if finger not in witnesses:
                            raise ValueError(f"OMOMO contact finger {side}:{finger} has no stable robot-surface witness")
                        primitive_index = int(witnesses[finger])
                        if primitive_index < 0 or primitive_index >= len(object_limit.primitives):
                            raise ValueError(f"OMOMO contact finger {side}:{finger} has an invalid surface witness")
                        primitive = object_limit.primitives[primitive_index]
                        if str(primitive.group) != f"{side.lower()}_hand" or dexterous_finger_identity(str(primitive.name)) != (side, finger):
                            raise ValueError(f"OMOMO contact finger {side}:{finger} has a surface witness owned by another finger")
                        object_names = tuple(target.get("surface_contact_object_names_by_finger", {}).get(finger, ()))
                        if not object_names:
                            raise ValueError(f"OMOMO contact finger {side}:{finger} has no contact object")
                        surface_targets.append({
                            "primitive_index": primitive_index,
                            "object_names": object_names,
                            "target_distance": 0.0,
                            "activation": float(target.get("surface_contact_alpha_by_finger", {}).get(finger, 1.0)),
                            "sample_index": int(target["surface_witness_sample_by_finger"][finger]),
                        })
            object_limit.set_surface_targets(surface_targets)
            if limit_name in open_mesh_reference_limits:
                object_limit.set_open_mesh_side_reference(
                    previous_sample_points[limit_name],
                    previous_objects,
                    contact_references=tuple(spec for spec in body_contact_pairs if str(spec["group"]) in owned_groups),
                    orient_by_group=True,
                )

        for limit_name, object_limit in object_limits.items():
            primitive_sides = [
                (
                    "L"
                    if str(getattr(primitive, "group", "")).startswith("l_")
                    else "R"
                    if str(getattr(primitive, "group", "")).startswith("r_")
                    else ""
                )
                for primitive in object_limit.primitives
            ]
            primitive_weights = []
            for side in primitive_sides:
                target = side_targets.get(side, None)
                weight = 0.0 if target is None else _position_weight(HAND_OBJECT_PRIORITY, float(target["length_scale"]))
                primitive_weights.append(weight)
            weights = np.asarray(primitive_weights, dtype=float)
            omomo_hand_surface = bool(object_limit.use_omomo_signed_sdf) and limit_name == "hand_surface"
            if np.any(weights > 0.0):
                object_tasks.append(
                    SDFObjectCollisionTask(
                        object_limit,
                        weights,
                        aggregate_per_primitive=bool(object_limit.use_omomo_signed_sdf) and limit_name == "arm_wrist_surface",
                        normalize_groups=limit_name == "hand_surface" and not bool(object_limit.use_omomo_signed_sdf),
                        penalize_surface_crossing=(
                            limit_name
                            in {
                                "arm_wrist_capsules",
                                "arm_wrist_surface",
                                "hand_surface",
                            }
                        ),
                        objective_mode="clearance",
                    )
                )
            if omomo_hand_surface:
                surface_weights = weights * np.square(np.asarray(object_limit._surface_target_activations, dtype=float))
                if np.any(surface_weights > 0.0):
                    object_tasks.append(SDFObjectCollisionTask(object_limit, surface_weights, aggregate_per_primitive=True, objective_mode="surface"))
            if limit_name == "hand_surface" and np.any(weights > 0.0):
                geometry = object_limit if omomo_hand_surface else object_limit.complete_collision_geometry
                if not omomo_hand_surface:
                    geometry.sync_objects(); geometry.set_enabled_groups(set(geometry.groups) - inactive_groups)
                clearance_index = next(index for index, task in enumerate(object_tasks) if isinstance(task, SDFObjectCollisionTask) and task.collision is object_limit and task.objective_mode == "clearance")
                object_tasks[clearance_index] = ObjectCollisionEnvelopeTask(object_tasks[clearance_index], geometry)
    return tuple(limits), tuple(object_tasks)


def _minimum_active_object_collision(
    object_limits: dict[str, SDFObjectCollisionLimit],
    limit_names: tuple[str, ...],
    data,
) -> tuple[float, float, str]:
    best_distance = np.inf
    best_margin = np.inf
    best_primitive = ""
    for limit_name in limit_names:
        limit = object_limits.get(limit_name, None)
        if limit is None:
            continue
        distances, _, _ = limit._sdf_distances_and_normals(data)
        distances = np.asarray(distances, dtype=float).reshape(-1)
        margins = distances - np.asarray(
            limit._last_allowed_distances,
            dtype=float,
        ).reshape(-1)
        if limit._disabled_primitives.size:
            margins[limit._disabled_primitives] = np.inf
        finite = np.isfinite(margins)
        if not np.any(finite):
            continue
        indices = np.flatnonzero(finite)
        primitive_index = int(
            indices[int(np.argmin(margins[finite]))]
        )
        if float(margins[primitive_index]) < best_margin:
            best_distance = float(distances[primitive_index])
            best_margin = float(margins[primitive_index])
            best_primitive = str(
                limit.primitives[primitive_index].name
            )
    return best_distance, best_margin, best_primitive


def _final_object_collision_metrics_by_side(
    object_limits: dict[str, SDFObjectCollisionLimit],
    configuration,
    side_targets: dict[str, dict | None] | None = None,
) -> dict[str, dict[str, float]]:
    kinds = ("hand_surface", "wrist_capsule", "arm")
    metrics = {
        side: {
            f"{kind}_{metric}": (
                np.inf
                if metric in (
                    "min_signed_distance_m",
                    "min_constraint_margin_m",
                )
                else 0.0
            )
            for kind in kinds
            for metric in (
                "min_signed_distance_m",
                "max_penetration_m",
                "min_constraint_margin_m",
                "inside_sample_count",
            )
        }
        for side in ("L", "R")
    }
    for side in ("L", "R"):
        for kind in kinds:
            metrics[side][f"{kind}_closest_primitive"] = ""
        for statistic in ("min", "median", "max"):
            metrics[side][
                f"hand_surface_contact_abs_distance_{statistic}_m"
            ] = np.nan
        metrics[side]["hand_surface_contact_sample_count"] = 0.0
    for limit_name, limit in object_limits.items():
        optimization_distances, actual_distances = (
            limit.clearances_with_material_sdf(configuration)
        )
        optimization_distances = np.asarray(
            optimization_distances,
            dtype=float,
        )
        actual_distances = np.asarray(actual_distances, dtype=float)
        if actual_distances.size == 0:
            continue
        allowed = np.asarray(limit._sample_allowed_distances, dtype=float)
        sample_groups = np.asarray(
            [
                str(limit.primitives[int(primitive_idx)].group)
                for primitive_idx in limit._sample_prim_idx
            ],
            dtype=object,
        )
        disabled = limit._disabled_primitives[limit._sample_prim_idx]
        for side, prefix in (("L", "l_"), ("R", "r_")):
            side_mask = np.asarray([str(group).startswith(prefix) for group in sample_groups], dtype=bool)
            if limit_name == "hand_surface":
                surface_target_objects = np.asarray(
                    getattr(
                        limit,
                        "_surface_target_objects",
                        np.zeros(
                            (0, len(limit.primitives)),
                            dtype=bool,
                        ),
                    ),
                    dtype=bool,
                )
                contact_values = []
                if surface_target_objects.shape == (
                    actual_distances.shape[0],
                    len(limit.primitives),
                ):
                    for primitive_index in np.flatnonzero(
                        np.any(surface_target_objects, axis=0)
                    ).tolist():
                        actual_contact = set(() if side_targets is None or side_targets.get(side, None) is None else side_targets[side].get("contact_fingers", ()))
                        if side_targets is not None and _omomo_contact_surface_finger(str(limit.primitives[int(primitive_index)].name)) not in actual_contact:
                            continue
                        primitive_samples = (
                            limit._sample_prim_idx == int(primitive_index)
                        )
                        if not np.any(primitive_samples & side_mask):
                            continue
                        object_indices = np.flatnonzero(
                            surface_target_objects[:, int(primitive_index)]
                        )
                        sample_indices = np.flatnonzero(
                            primitive_samples
                        )
                        values = actual_distances[
                            np.ix_(object_indices, sample_indices)
                        ]
                        finite_values = np.abs(values[np.isfinite(values)])
                        if finite_values.size:
                            contact_values.append(
                                float(np.min(finite_values))
                            )
                if (
                    not contact_values
                    and limit._contact_samples.shape
                    == actual_distances.shape
                ):
                    contact_mask = (
                        limit._contact_samples[:, side_mask]
                        & np.isfinite(actual_distances[:, side_mask])
                    )
                    contact_values = np.abs(
                        actual_distances[:, side_mask][contact_mask]
                    ).tolist()
                contact_values = np.asarray(
                    contact_values,
                    dtype=float,
                )
                if contact_values.size:
                    for statistic, function in (
                        ("min", np.min),
                        ("median", np.median),
                        ("max", np.max),
                    ):
                        metrics[side][
                            f"hand_surface_contact_abs_distance_{statistic}_m"
                        ] = float(function(contact_values))
                    metrics[side][
                        "hand_surface_contact_sample_count"
                    ] = float(contact_values.size)
            kind_masks = (
                {"hand_surface": side_mask}
                if limit_name == "hand_surface"
                else {
                    "wrist_capsule": side_mask & (sample_groups == f"{prefix}hand"),
                    "arm": side_mask & (sample_groups != f"{prefix}hand"),
                }
            )
            for kind, kind_mask in kind_masks.items():
                sample_mask = kind_mask & ~disabled
                if not np.any(sample_mask):
                    continue
                side_distances = actual_distances[:, sample_mask]
                side_optimization_distances = optimization_distances[:, sample_mask]
                side_allowed = allowed[:, sample_mask]
                finite = np.isfinite(side_distances)
                if not np.any(finite):
                    continue
                values = side_distances[finite]
                current_min = float(metrics[side][f"{kind}_min_signed_distance_m"])
                observed_min = float(np.min(values))
                if observed_min < current_min:
                    local_object_index, local_sample_index = np.unravel_index(
                        int(np.nanargmin(side_distances)),
                        side_distances.shape,
                    )
                    del local_object_index
                    sample_index = int(np.flatnonzero(sample_mask)[local_sample_index])
                    primitive_index = int(limit._sample_prim_idx[sample_index])
                    metrics[side][f"{kind}_min_signed_distance_m"] = observed_min
                    metrics[side][f"{kind}_closest_primitive"] = str(
                        limit.primitives[primitive_index].name
                    )
                metrics[side][f"{kind}_max_penetration_m"] = max(float(metrics[side][f"{kind}_max_penetration_m"]), float(np.max(np.maximum(-values, 0.0))))
                metrics[side][f"{kind}_inside_sample_count"] += float(np.count_nonzero(values < 0.0))
                finite_margin = np.isfinite(side_optimization_distances) & np.isfinite(side_allowed)
                if np.any(finite_margin):
                    margins = (
                        side_optimization_distances - side_allowed
                    )[finite_margin]
                    metrics[side][f"{kind}_min_constraint_margin_m"] = min(
                        float(metrics[side][f"{kind}_min_constraint_margin_m"]),
                        float(np.min(margins)),
                    )
    for side_metrics in metrics.values():
        for kind in kinds:
            for metric in ("min_signed_distance_m", "min_constraint_margin_m"):
                key = f"{kind}_{metric}"
                if not np.isfinite(side_metrics[key]):
                    side_metrics[key] = np.nan
    return metrics


def _prepare_hand_object_grid(
    object_sdf,
    side_cfg: dict,
    T: int,
    hand_object_clearance=None,
) -> dict:
    info = {
        "sdf_grid_enabled": 0.0,
        "sdf_grid_voxel_m": np.nan,
        "sdf_grid_build_s": 0.0,
        "sdf_grid_expected_points": 0.0,
        "hand_object_surface_samples_L": 0.0,
        "hand_object_surface_samples_R": 0.0,
    }
    if object_sdf is None and hand_object_clearance is None:
        return info
    sample_count = 0
    for cfg in side_cfg.values():
        sample_count += 1
        solver = cfg["solver"]
        sample_count += len(getattr(solver, "tip_ids", {}))
        sample_count += sum(len(frames) for frames in cfg.get("chain_macro_ids", {}).values())
    if hand_object_clearance is not None:
        for side in ("L", "R"):
            count = int(hand_object_clearance.sample_count(side))
            info[f"hand_object_surface_samples_{side}"] = float(count)
            sample_count += count
    expected = int(max(0, int(T)) * max(0, sample_count))
    info["sdf_grid_expected_points"] = float(expected)
    return info


def _hand_anchor_values(target: dict, q_indices: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
    q_indices = np.asarray(q_indices, dtype=int).reshape(-1)
    anchor = target.get("hand_shape_anchor_q", {})
    if not isinstance(anchor, dict):
        anchor = {}
    return np.asarray(
        [float(anchor.get(int(q_idx), q_seed[int(q_idx)])) for q_idx in q_indices],
        dtype=float,
    )


def _omomo_four_finger_driver_indices(cfg: dict) -> np.ndarray:
    solver = cfg["solver"]
    drivers = {finger: [int(q_index) for observed_finger, q_index in zip(solver.primary_finger_names, solver.primary_idx) if str(observed_finger) == finger] for finger in FOUR_FINGER_SURFACE_GROUP}
    if any(len(indices) != 1 for indices in drivers.values()):
        raise RuntimeError("OMOMO soft four-finger cohesion requires one independent driver per finger")
    return np.asarray([drivers[finger][0] for finger in FOUR_FINGER_SURFACE_GROUP], dtype=int)


def _build_ik_tasks(
    q_anchor: np.ndarray,
    q_anchor_prev: np.ndarray | None,
    side_targets: dict[str, dict | None],
    side_cfg: dict,
    q_prev: np.ndarray | None,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    q_to_v: np.ndarray,
) -> tuple[list, np.ndarray]:
    tasks = []
    active_q: set[int] = set()

    for side in ("L", "R"):
        target = side_targets.get(side, None)
        if target is None:
            continue
        cfg = side_cfg[side]
        length_scale = float(target["length_scale"])
        hand_id = int(target["hand_id"])
        arm_tracking_frame = str(target.get("arm_tracking_frame", "")).strip().lower()
        if arm_tracking_frame != "world":
            raise ValueError(f"Refine {side} arm tracking frame must be 'world', got {arm_tracking_frame!r}")
        omomo_surface_optimization = str(
            target.get("source_dataset", "")
        ).strip().upper() == "OMOMO"

        for entry in target["tip_entries"]:
            default_priority = PRIMARY_TIP_PRIORITY.get(
                entry["finger"],
                SECONDARY_TIP_PRIORITY,
            )
            position_priority = default_priority
            target_alpha = float(np.clip(
                target.get("target_alpha", 1.0),
                0.0,
                1.0,
            ))
            world_alpha = target_alpha
            world_weight = _position_weight(
                position_priority * world_alpha * world_alpha,
                length_scale,
            )
            if world_weight > 0.0:
                tasks.append(FramePointTask(entry["fid"], entry["local_offset"], entry["target_world"], world_weight))
            local_weight = _position_weight(
                position_priority
                * (1.0 - target_alpha)
                * (1.0 - target_alpha),
                length_scale,
            )
            if local_weight > 0.0:
                tasks.append(FrameRelativePointTask(
                    entry["fid"],
                    hand_id,
                    entry["local_offset"],
                    np.zeros(3, dtype=float),
                    entry["target_local"],
                    local_weight,
                ))

        placement_confidence = 1.0 - float(target.get("target_alpha", 1.0))
        placement_scale = placement_confidence * placement_confidence
        # With no finger observations, the complete wrist pose is the primary measured target.
        wrist_pose_scale = (sum(PRIMARY_TIP_PRIORITY.values()) + len(SECONDARY_FINGERS) * SECONDARY_TIP_PRIORITY) / (WRIST_POSITION_PRIORITY + PALM_POSITION_PRIORITY) if str(target.get("source_dataset", "")).upper() == "LAFAN1" else 1.0
        wrist_weight = _position_weight(WRIST_POSITION_PRIORITY * placement_scale * wrist_pose_scale, length_scale)
        palm_weight = _position_weight(PALM_POSITION_PRIORITY * placement_scale * wrist_pose_scale, length_scale)
        if wrist_weight > 0.0 and target.get("wrist_ref_world", None) is not None:
            tasks.append(FramePositionTask(hand_id, target["wrist_ref_world"], wrist_weight))
        if not omomo_surface_optimization and palm_weight > 0.0 and target.get("palm_ref_world", None) is not None:
            tasks.append(FramePointTask(hand_id, target["palm_local"], target["palm_ref_world"], palm_weight))
        semantic_basis_local = np.asarray(target["semantic_basis_local"], dtype=float)
        R_sem_target = np.asarray(target["R_sem_world"], dtype=float)
        hand_axis_scale = wrist_pose_scale
        tasks.append(FrameAxisTask(hand_id, semantic_basis_local[:, 0], R_sem_target[:, 0], PALM_NORMAL_PRIORITY * hand_axis_scale))
        tasks.append(FrameAxisTask(hand_id, semantic_basis_local[:, 1], R_sem_target[:, 1], WRIST_FORWARD_PRIORITY * hand_axis_scale))
        tasks.append(FrameAxisTask(hand_id, semantic_basis_local[:, 2], R_sem_target[:, 2], HAND_LATERAL_PRIORITY * hand_axis_scale))
        elbow_weight = _position_weight(ELBOW_POSITION_PRIORITY, length_scale)
        if elbow_weight > 0.0 and target.get("elbow_ref_world") is not None:
            tasks.append(FramePositionTask(int(target["elbow_id"]), target["elbow_ref_world"], elbow_weight))

        arm_idx = np.asarray(cfg["arm_idx"], dtype=int)
        primary_idx = np.asarray(cfg["primary_idx"], dtype=int)
        if not omomo_surface_optimization:
            for driver_idx, anchor_priority in (
                (np.asarray(cfg.get("primary_driver_idx", np.zeros((0,), dtype=int)), dtype=int), PRIMARY_SHAPE_ANCHOR_PRIORITY),
                (np.asarray(cfg.get("secondary_driver_idx", np.zeros((0,), dtype=int)), dtype=int), SECONDARY_SHAPE_ANCHOR_PRIORITY),
            ):
                if driver_idx.size == 0:
                    continue
                hand_anchor = _hand_anchor_values(target, driver_idx, q_anchor)
                hand_w = _range_normalized_weights(driver_idx, q_lo, q_hi, anchor_priority)
                if np.any(hand_w > 0.0):
                    tasks.append(JointPostureTask(
                        driver_idx,
                        hand_anchor,
                        hand_w,
                        q_to_v,
                        wrap=False,
                    ))
        if q_prev is not None:
            arm_temporal_idx, arm_temporal_ref = _joint_anchor_correction_reference(q_prev, q_anchor, q_anchor_prev, arm_idx)
            arm_temporal_ref = np.clip(
                arm_temporal_ref,
                np.asarray(q_lo, dtype=float)[arm_temporal_idx],
                np.asarray(q_hi, dtype=float)[arm_temporal_idx],
            )
            arm_temporal_w = _range_normalized_weights(
                arm_temporal_idx,
                q_lo,
                q_hi,
                float(target.get("arm_temporal_priority", ARM_CORRECTION_TEMPORAL_PRIORITY)),
            )
            if np.any(arm_temporal_w > 0.0):
                tasks.append(JointPostureTask(
                    arm_temporal_idx,
                    arm_temporal_ref,
                    arm_temporal_w,
                    q_to_v,
                    wrap=False,
                ))

            if q_anchor_prev is not None:
                finger_temporal_idx, finger_temporal_ref = _joint_temporal_reference(
                    q_prev,
                    primary_idx,
                    q_lo,
                    q_hi,
                )
                finger_temporal_w = _range_normalized_weights(
                    finger_temporal_idx,
                    q_lo,
                    q_hi,
                    float(target.get(
                        "finger_temporal_priority",
                        FINGER_TEMPORAL_PRIORITY,
                    )),
                )
                if np.any(finger_temporal_w > 0.0):
                    tasks.append(JointPostureTask(
                        finger_temporal_idx,
                        finger_temporal_ref,
                        finger_temporal_w,
                        q_to_v,
                        wrap=False,
                    ))

        if omomo_surface_optimization and primary_idx.size:
            four_finger_drivers = _omomo_four_finger_driver_indices(cfg)
            cohesion_weight = float(target.get("finger_temporal_priority", FINGER_TEMPORAL_PRIORITY)) / float(four_finger_drivers.size)
            tasks.extend(JointCouplingTask(int(four_finger_drivers[first]), int(four_finger_drivers[second]), 1.0, 0.0, cohesion_weight, q_to_v) for first in range(four_finger_drivers.size) for second in range(first + 1, four_finger_drivers.size))

        active_q.update(int(v) for v in arm_idx.tolist())
        active_q.update(int(v) for v in primary_idx.tolist())
        active_q.update(int(v) for v in np.asarray(cfg.get("mimic_q_indices", []), dtype=int).tolist())

    active_q_arr = np.asarray(sorted(active_q), dtype=int)
    return tasks, active_q_arr


def _apply_hand_mimics(q_eval: np.ndarray, side_cfg: dict) -> np.ndarray:
    out = np.asarray(q_eval, dtype=float).copy()
    for cfg in side_cfg.values():
        solver = cfg["solver"]
        if not bool(cfg.get("optimize_fingers", True)) or len(solver.primary_idx) == 0:
            continue
        for source_q, lower, upper in cfg.get("mimic_source_bounds", ()):
            out[int(source_q)] = np.clip(
                out[int(source_q)],
                float(lower),
                float(upper),
            )
        theta = solver.extract_theta_from_q(out)
        solver._apply_theta(out, theta)
    return out


def _active_max_step(active_v: np.ndarray, v_to_q: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    active_v = np.asarray(active_v, dtype=int).reshape(-1)
    out = np.ones((active_v.size,), dtype=float)
    finite_steps = []
    for i, v_idx in enumerate(active_v):
        q_idx = int(v_to_q[int(v_idx)]) if int(v_idx) < len(v_to_q) else -1
        if q_idx < 0:
            continue
        span = float(q_hi[q_idx] - q_lo[q_idx])
        if np.isfinite(span) and span > 1e-12:
            out[i] = ACTIVE_STEP_FRACTION * span
            finite_steps.append(out[i])
    if finite_steps:
        fallback = float(np.median(np.asarray(finite_steps, dtype=float)))
        for i, val in enumerate(out):
            if not np.isfinite(val) or val <= 0.0 or val == 1.0:
                out[i] = fallback
    return out


def _bounded_joint_delta(q_curr: np.ndarray, q_prev: np.ndarray) -> np.ndarray:
    return np.asarray(q_curr, dtype=float) - np.asarray(q_prev, dtype=float)


def _joint_temporal_reference(
    q_prev: np.ndarray | None,
    q_indices: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    temporal_idx = np.asarray(q_indices, dtype=int).reshape(-1)
    if q_prev is None or temporal_idx.size == 0:
        return temporal_idx, np.zeros((temporal_idx.size,), dtype=float)
    reference = np.clip(
        np.asarray(q_prev, dtype=float)[temporal_idx],
        np.asarray(q_lo, dtype=float)[temporal_idx],
        np.asarray(q_hi, dtype=float)[temporal_idx],
    )
    return temporal_idx, reference


def _joint_anchor_correction_reference(
    q_prev: np.ndarray | None,
    q_anchor: np.ndarray | None,
    q_anchor_prev: np.ndarray | None,
    q_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transport the previous Refine correction onto the current Decouple pose."""
    indices = np.asarray(q_indices, dtype=int).reshape(-1)
    if q_prev is None or indices.size == 0:
        return indices, np.zeros((indices.size,), dtype=float)
    reference = np.asarray(q_prev, dtype=float)[indices].copy()
    if q_anchor is not None and q_anchor_prev is not None:
        previous_correction = _bounded_joint_delta(
            np.asarray(q_prev, dtype=float)[indices],
            np.asarray(q_anchor_prev, dtype=float)[indices],
        )
        reference = (
            np.asarray(q_anchor, dtype=float)[indices]
            + previous_correction
        )
    return indices, reference


def _initial_solve_configuration(
    q_anchor: np.ndarray,
    q_anchor_prev: np.ndarray | None,
    side_targets: dict[str, dict | None],
    side_cfg: dict,
    q_prev: np.ndarray | None,
    q_lower: np.ndarray,
    q_upper: np.ndarray,
) -> np.ndarray:
    seed = np.asarray(q_anchor, dtype=float).copy()
    if q_prev is None:
        return seed
    if q_anchor_prev is None:
        raise ValueError("Refine continuation requires the matching previous Decouple anchor")
    for side, cfg in side_cfg.items():
        if side_targets.get(side) is None:
            continue
        arm = np.asarray(cfg["arm_idx"], dtype=int)
        _, arm_reference = _joint_anchor_correction_reference(q_prev, q_anchor, q_anchor_prev, arm)
        anchor_step = np.asarray(q_anchor)[arm] - np.asarray(q_anchor_prev)[arm]
        max_step = ACTIVE_STEP_FRACTION * (q_upper[arm] - q_lower[arm])
        scale = max(1.0, float(np.max(np.abs(anchor_step) / max_step, initial=0.0)))
        arm_reference = arm_reference - (1.0 - 1.0 / scale) * anchor_step
        seed[arm] = np.clip(arm_reference, q_lower[arm], q_upper[arm])
        fingers, finger_reference = _joint_temporal_reference(q_prev, np.asarray(cfg["primary_idx"], dtype=int), q_lower, q_upper)
        seed[fingers] = finger_reference
    return _apply_hand_mimics(seed, side_cfg)


def _collision_feasibility_phase_terms(tasks, solve_limits, strict_limits):
    recoverable_object_limits = tuple(
        limit
        for limit in strict_limits
        if isinstance(limit, SDFObjectCollisionLimit)
        and bool(getattr(limit, "soft_feasibility_recovery", False))
    )
    recoverable_self_limits = tuple(
        limit
        for limit in strict_limits
        if isinstance(limit, (PrimitiveSelfCollisionLimit, MujocoGeomSelfCollisionLimit))
        and bool(getattr(limit, "allow_initial_infeasibility", False))
        and any(
            isinstance(task, (PrimitiveSelfCollisionTask, MujocoGeomSelfCollisionTask))
            and task.collision is limit
            for task in tasks
        )
    )
    recoverable_ground_limits = tuple(limit for limit in strict_limits if isinstance(limit, (PrimitiveGroundCollisionLimit, MujocoGeomGroundCollisionLimit)) and bool(getattr(limit, "allow_initial_infeasibility", False)) and any(isinstance(task, PrimitiveGroundCollisionTask) and task.collision is limit for task in tasks))
    recovery_limits = recoverable_self_limits + recoverable_ground_limits + recoverable_object_limits
    recovery_tasks = tuple(
        task
        for task in tasks
        if (
            isinstance(task, (PrimitiveSelfCollisionTask, MujocoGeomSelfCollisionTask))
            and any(task.collision is limit for limit in recovery_limits)
        )
        or (
            isinstance(task, PrimitiveGroundCollisionTask)
            and any(task.collision is limit for limit in recovery_limits)
        )
        or (
            isinstance(task, SDFObjectCollisionTask)
            and any(task.collision is limit for limit in recovery_limits)
            and bool(task.feasibility_recovery)
        )
    )
    if recoverable_object_limits and {
        id(task.collision) for task in recovery_tasks
        if isinstance(task, SDFObjectCollisionTask)
        and any(task.collision is limit for limit in recoverable_object_limits)
    } != {id(limit) for limit in recoverable_object_limits}:
        raise RuntimeError(
            "Every recoverable hard object limit requires one matching "
            "Phase-I collision task"
        )
    return (
        recovery_limits,
        recovery_tasks,
        tuple(limit for limit in solve_limits if not isinstance(limit, (PrimitiveSelfCollisionLimit, MujocoGeomSelfCollisionLimit, PrimitiveGroundCollisionLimit, MujocoGeomGroundCollisionLimit, SDFObjectCollisionLimit))),
        tuple(limit for limit in strict_limits if not any(limit is recovery for recovery in recovery_limits)),
    )


def _first_frame_target_basin_terms(tasks, solve_limits, strict_limits, collision_recovery_limits, side_targets, q_prev):
    """Use the current target objective to choose a basin before exact self-collision recovery."""
    if q_prev is not None or not any(str(target.get("source_dataset", "")).strip().upper() in {"HUMOTO", "GRAB", "LAFAN1", "OMOMO"} for target in side_targets.values() if target is not None):
        return None
    self_limits = tuple(limit for limit in collision_recovery_limits if isinstance(limit, (PrimitiveSelfCollisionLimit, MujocoGeomSelfCollisionLimit)))
    if not self_limits:
        return None
    self_tasks = tuple(task for task in tasks if isinstance(task, (PrimitiveSelfCollisionTask, MujocoGeomSelfCollisionTask)) and any(task.collision is limit for limit in self_limits))
    if not self_tasks:
        raise RuntimeError("First-frame target basin requires the matching self-collision recovery task")
    # Select the initial configuration with the same tracking and soft clearance objective.
    return tuple(tasks), tuple(limit for limit in solve_limits if not any(limit is removed for removed in self_limits)), tuple(limit for limit in strict_limits if not any(limit is removed for removed in self_limits)), self_limits


def _solve_frame(
    q_anchor: np.ndarray,
    q_anchor_prev: np.ndarray | None,
    side_targets: dict[str, dict | None],
    side_cfg: dict,
    macro,
    q_prev: np.ndarray | None,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    *,
    frame_idx: int,
    max_iters: int = SOLVE_ITERS,
    ftol: float = 1e-6,
    extra_tasks=(),
    extra_limits=(),
    feasibility_limits=(),
    solve_report: dict | None = None,
    reuse_converted_tasks: bool = False,
) -> tuple[np.ndarray, float]:
    macro.stage12_ik.use_world_position_tasks = any(str(target.get("source_dataset", "")).strip().upper() in {"HUMOTO", "GRAB", "LAFAN1", "OMOMO"} for target in side_targets.values() if target is not None)
    q_lower_solve = np.asarray(q_lo, dtype=float).copy()
    q_upper_solve = np.asarray(q_hi, dtype=float).copy()
    tasks, active_q = _build_ik_tasks(
        q_anchor,
        q_anchor_prev,
        side_targets,
        side_cfg,
        q_prev,
        q_lo,
        q_hi,
        macro.q_to_v,
    )
    # Keep the Decouple posture reference in the same regular arm coordinates used by Macro.
    for side, target in side_targets.items():
        if target is None: continue
        indices = np.asarray(side_cfg[side]["arm_idx"], dtype=int)
        if indices.size:
            weights = _range_normalized_weights(indices, q_lo, q_hi, ARM_STAGE12_ANCHOR_PRIORITY)
            tasks.append(_ArmJointMarginTask(macro.stage12_ik, indices, q_anchor[indices], weights, macro.arm_comfort_lower[indices], macro.arm_comfort_upper[indices]))
    tasks.extend(tuple(extra_tasks or ()))
    if not tasks or active_q.size == 0:
        return np.asarray(q_anchor, dtype=float).copy(), 0.0

    active_v = macro._qidx_to_vidx(active_q)
    if active_v.size == 0:
        return np.asarray(q_anchor, dtype=float).copy(), 0.0
    strict_limits = tuple(feasibility_limits or ()) + (macro.arm_bend_domain,)
    solve_limits = tuple(extra_limits or ()) + (macro.arm_bend_domain,)
    configuration_manifolds = tuple(limit for limit in solve_limits if isinstance(limit, JointMimicCouplingLimit))
    joint_tracking_limits = tuple(limit for limit in strict_limits if isinstance(limit, (PrimitiveSelfCollisionLimit, MujocoGeomSelfCollisionLimit))) if macro.stage12_ik.use_world_position_tasks and q_prev is not None else ()
    collision_recovery_limits, collision_recovery_tasks, recovery_solve_limits, recovery_strict_limits = _collision_feasibility_phase_terms(tasks, solve_limits, tuple(limit for limit in strict_limits if limit not in joint_tracking_limits))
    strict_feasibility_tolerance = FINAL_SELF_COLLISION_NUMERICAL_TOLERANCE_M
    def _run_solve(q_initial: np.ndarray) -> tuple[np.ndarray, float]:
        corrector = NonlinearFeasibleStep(macro.stage12_ik, dict(active_v_indices=active_v, q_lower=q_lower_solve, q_upper=q_upper_solve, max_step=_active_max_step(active_v, macro.v_to_q, q_lower_solve, q_upper_solve), feasibility_limits=strict_limits, configuration_manifolds=configuration_manifolds))
        result = macro.stage12_ik.solve(
            q_initial,
            tasks,
            active_v_indices=active_v,
            q_lower=q_lower_solve,
            q_upper=q_upper_solve,
            max_iters=int(max_iters),
            damping=5e-1,
            max_step=_active_max_step(active_v, macro.v_to_q, q_lower_solve, q_upper_solve),
            ftol=float(ftol),
            solver="daqp",
            extra_limits=solve_limits,
            feasibility_limits=strict_limits,
            feasibility_tolerance=strict_feasibility_tolerance,
            configuration_manifolds=configuration_manifolds,
            reuse_converted_tasks=bool(reuse_converted_tasks),
            require_cost_decrease=True,
            trial_configuration_retraction=corrector,
            project_initial_configuration=True,
        )
        if solve_report is not None:
            solve_report.update({
                "success": bool(result.success),
                "message": str(result.message),
                "nfev": float(result.nfev),
                "linear_recovery_lp_count": sum(int(getattr(limit, "linear_recovery_lp_count", 0)) for limit in solve_limits),
                "strict_min_margin_history_m": tuple(
                    (
                        float(entry["strict_min_margin_before"]),
                        float(entry["strict_min_margin_after"]),
                    )
                    for entry in result.history[-5:]
                ),
            })
        q_result = np.asarray(result.x, dtype=float)
        if not np.all(np.isfinite(q_result)):
            raise RuntimeError(f"Refine IK produced non-finite joint state at frame {int(frame_idx)}")
        inactive_q = np.setdiff1d(np.arange(q_result.size, dtype=int), active_q, assume_unique=False)
        if inactive_q.size and not np.array_equal(q_result[inactive_q], np.asarray(q_initial, dtype=float)[inactive_q]):
            changed = inactive_q[np.flatnonzero(q_result[inactive_q] != np.asarray(q_initial, dtype=float)[inactive_q])]
            raise RuntimeError(f"Refine IK changed inactive configuration coordinates at frame {int(frame_idx)}: {changed.tolist()}")
        if strict_limits:
            macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(q_result))
            post_solve_violations = []
            for limit in strict_limits:
                margin_fn = getattr(limit, "nonlinear_feasibility_margins", limit.margins)
                margins = np.asarray(margin_fn(macro.stage12_ik.configuration), dtype=float)
                tolerance = nonlinear_feasibility_tolerance(limit, strict_feasibility_tolerance)
                finite = margins[np.isfinite(margins)]
                if finite.size and float(np.min(finite)) < -(tolerance + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
                    post_solve_violations.append((type(limit).__name__, float(np.min(finite)), tolerance))
            if solve_report is not None:
                solve_report["post_solve_hard_violations"] = tuple(
                    post_solve_violations
                )
        return q_result, float(result.nfev)

    q_initial = _initial_solve_configuration(
        q_anchor,
        q_anchor_prev,
        side_targets,
        side_cfg,
        q_prev,
        q_lower_solve,
        q_upper_solve,
    )

    def _initial_seed_on_manifold(seed: np.ndarray) -> np.ndarray:
        normalized = np.asarray(seed, dtype=float).copy()
        if np.any(normalized[active_q] < q_lower_solve[active_q]) or np.any(normalized[active_q] > q_upper_solve[active_q]):
            raise RuntimeError(f"Refine Decouple seed violates an active joint bound at frame {int(frame_idx)}")
        projected = _apply_hand_mimics(normalized, side_cfg)
        if not np.array_equal(projected, normalized):
            changed = np.flatnonzero(projected != normalized)
            raise RuntimeError(f"Refine Decouple seed is outside the exact mimic manifold at frame {int(frame_idx)}: q_indices={changed.tolist()}")
        return normalized

    q_initial = _initial_seed_on_manifold(q_initial)
    for limit in strict_limits:
        if isinstance(limit, MujocoGeomSelfCollisionLimit):
            limit.reset_physical_targets()

    def _recovery_state(q_eval, limits):
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(q_eval))
        minima, tolerances = [], []
        for limit in limits:
            margins = np.asarray(getattr(limit, "nonlinear_feasibility_margins", limit.margins)(macro.stage12_ik.configuration), dtype=float)
            finite = margins[np.isfinite(margins)]
            minima.append(float(np.min(finite)) if finite.size else np.inf)
            tolerances.append(nonlinear_feasibility_tolerance(limit, strict_feasibility_tolerance))
        return minima, tolerances

    def _recovery_required(minima, tolerances):
        return any(margin < -(tolerance + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M) for margin, tolerance in zip(minima, tolerances))

    target_basin_nfev = 0.0
    target_basin_terms = _first_frame_target_basin_terms(tasks, solve_limits, strict_limits, collision_recovery_limits, side_targets, q_prev)
    if target_basin_terms is not None:
        target_basin_tasks, target_basin_solve_limits, target_basin_strict_limits, target_basin_self_limits = target_basin_terms
        target_basin_before, target_basin_tolerances = _recovery_state(q_initial, target_basin_self_limits)
        if _recovery_required(target_basin_before, target_basin_tolerances):
            target_basin_result = macro.stage12_ik.solve(q_initial, target_basin_tasks, active_v_indices=active_v, q_lower=q_lower_solve, q_upper=q_upper_solve, max_iters=int(max_iters), damping=5e-1, max_step=_active_max_step(active_v, macro.v_to_q, q_lower_solve, q_upper_solve), ftol=float(ftol), solver="daqp", extra_limits=target_basin_solve_limits, feasibility_limits=target_basin_strict_limits, feasibility_tolerance=strict_feasibility_tolerance, configuration_manifolds=configuration_manifolds, reuse_converted_tasks=bool(reuse_converted_tasks), require_cost_decrease=True)
            target_basin_nfev = float(target_basin_result.nfev)
            q_initial = np.asarray(target_basin_result.x, dtype=float)
            if not np.all(np.isfinite(q_initial)):
                raise RuntimeError(f"Refine first-frame target basin produced non-finite joint state at frame {int(frame_idx)}")
            target_basin_after, _ = _recovery_state(q_initial, target_basin_self_limits)
            if solve_report is not None:
                solve_report.update({"target_basin_nfev": target_basin_nfev, "target_basin_success": bool(target_basin_result.success), "target_basin_message": str(target_basin_result.message), "target_basin_self_margin_before_m": float(np.min(target_basin_before)), "target_basin_self_margin_after_m": float(np.min(target_basin_after))})

    collision_recovery_nfev = 0.0
    if collision_recovery_limits:
        recovery_before, recovery_tolerances = _recovery_state(q_initial, collision_recovery_limits)
        hard_recovery_required = _recovery_required(recovery_before, recovery_tolerances)
        if hard_recovery_required:
            recovery_max_iters = FINAL_COLLISION_RECOVERY_MAX_ITERS if any(-margin > float(getattr(limit, "detection_distance", np.inf)) for limit, margin in zip(collision_recovery_limits, recovery_before)) else int(max_iters)
            recovery_result = macro.stage12_ik.solve(
                q_initial,
                collision_recovery_tasks,
                active_v_indices=active_v,
                q_lower=q_lower_solve,
                q_upper=q_upper_solve,
                max_iters=recovery_max_iters,
                damping=5e-1,
                max_step=_active_max_step(
                    active_v,
                    macro.v_to_q,
                    q_lower_solve,
                    q_upper_solve,
                ),
                ftol=1e-10,
                solver="daqp",
                extra_limits=recovery_solve_limits,
                feasibility_limits=recovery_strict_limits,
                termination_feasibility_limits=collision_recovery_limits,
                feasibility_tolerance=strict_feasibility_tolerance,
                configuration_manifolds=configuration_manifolds,
                reuse_converted_tasks=True,
            )
            collision_recovery_nfev = float(recovery_result.nfev)
            q_initial = np.asarray(recovery_result.x, dtype=float)
        recovery_after, _ = _recovery_state(q_initial, collision_recovery_limits)
        if solve_report is not None and _recovery_required(recovery_before, recovery_tolerances):
            solve_report.update({"collision_recovery_nfev": collision_recovery_nfev, "collision_recovery_min_margin_before_m": float(np.min(recovery_before)), "collision_recovery_min_margin_after_m": float(np.min(recovery_after))})

    q_result, solve_nfev = _run_solve(q_initial)
    total_nfev = target_basin_nfev + collision_recovery_nfev + solve_nfev
    if solve_report is not None:
        solve_report["nfev"] = float(total_nfev)
    return q_result, float(total_nfev)


FRAME_SIDE_METRIC_MAP = {
    "primary_tip_mean_mm": "primary_tip_mean_mm",
    "primary_tip_max_mm": "primary_tip_max_mm",
    "secondary_tip_mean_mm": "secondary_tip_mean_mm",
    "secondary_tip_max_mm": "secondary_tip_max_mm",
    "palm_angle_deg": "palm_angle_deg",
    "palm_dir_deg": "palm_dir_deg",
    "sem_normal_deg": "palm_normal_deg",
    "sem_forward_deg": "forward_deg",
}


def _eval_side_metrics(q_eval: np.ndarray, side: str, target: dict, side_cfg: dict, model, data) -> dict:
    solver = side_cfg[side]["solver"]
    hand_id = int(target["hand_id"])
    pin.forwardKinematics(model, data, q_eval)
    pin.updateFramePlacements(model, data)
    R_hand = data.oMf[hand_id].rotation.copy()
    tip_err_mm, primary_vals, secondary_vals = {}, [], []
    for finger in ALL_FINGERS:
        pose = _as_pose(target["tips_target"].get(finger, None))
        fid = solver.tip_ids.get(finger, None)
        if pose is None or fid is None:
            continue
        p_act = _frame_point_world(data, int(fid), solver.tip_local_offsets.get(finger, None))
        p_tgt = np.asarray(pose[:3, 3], dtype=float)
        err = 1000.0 * float(np.linalg.norm(p_act - p_tgt))
        tip_err_mm[finger] = err
        if finger in PRIMARY_FINGERS:
            primary_vals.append(err)
        elif finger in SECONDARY_FINGERS:
            secondary_vals.append(err)
    semantic_basis_local = np.asarray(target["semantic_basis_local"], dtype=float)
    R_sem_cur = R_hand @ semantic_basis_local
    R_sem_tgt = np.asarray(target["R_sem_world"], dtype=float)
    sem_normal_deg = _angle_deg(R_sem_cur[:, 0], R_sem_tgt[:, 0])
    sem_forward_deg = _angle_deg(R_sem_cur[:, 1], R_sem_tgt[:, 1])
    palm_dir_deg = _safe_mean((sem_normal_deg, sem_forward_deg))
    palm_angle_deg = _rotation_angle_deg(R_sem_cur, R_sem_tgt)
    return {
        "tip_err_mm": tip_err_mm,
        "primary_tip_mean_mm": _safe_mean(primary_vals),
        "primary_tip_max_mm": _safe_max(primary_vals),
        "secondary_tip_mean_mm": _safe_mean(secondary_vals),
        "secondary_tip_max_mm": _safe_max(secondary_vals),
        "palm_angle_deg": palm_angle_deg,
        "palm_dir_deg": palm_dir_deg,
        "sem_normal_deg": sem_normal_deg,
        "sem_forward_deg": sem_forward_deg,
    }


TRUE_SCENE_HAND_METRIC_CONTRACT = "source_true_fingertip_targets_v1"


def true_scene_hand_metric_target(target: dict) -> dict:
    """Select true source-scene hand observations for metric-only evaluation."""
    if not isinstance(target, dict):
        raise TypeError("Hand metric target must be a dictionary")
    output = dict(target)
    for side in ("l", "r"):
        tips = output.get(f"{side}_fingers_tips_true")
        chain = output.get(f"{side}_fingers_chain_true")
        if not isinstance(tips, dict) or not isinstance(chain, dict):
            raise ValueError(f"Hand metric requires complete true source-scene {side}-hand fingertip and chain targets")
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            tip = np.asarray(tips.get(finger), dtype=float)
            if tip.shape != (4, 4) or not np.all(np.isfinite(tip)):
                raise ValueError(f"Hand metric true {side}-{finger} fingertip target must be a finite 4x4 pose")
        output[f"{side}_position_track_mode"] = "true"
        output[f"{side}_position_track_alpha"] = 1.0
    output["hand_metric_target_contract"] = TRUE_SCENE_HAND_METRIC_CONTRACT
    return output


SOURCE_INTERACTION_HAND_METRIC_CONTRACT = "source_true_hand_interaction_frames_v1"


def source_hand_interaction_active(target: dict, side: str) -> bool:
    """A hand interacts when any of its five source contact-truth entries is active."""
    if side not in ("L", "R"):
        raise ValueError(f"Invalid hand side: {side}")
    truth = np.asarray(target[f"{side.lower()}_contact_truth"], dtype=float)
    if truth.shape != (5,) or not np.all(np.isfinite(truth)) or np.any((truth != 0.0) & (truth != 1.0)):
        raise ValueError(f"{side} hand interaction metric requires five binary source contact-truth entries")
    return bool(np.any(truth))


def source_interaction_hand_diagnostics(trajectory, targets, robot, urdf):
    """Record pose errors against the original targets on source contact frames."""
    frame_count = len(targets)
    qpos = np.asarray(trajectory, dtype=float)
    if frame_count <= 0 or qpos.shape != (frame_count, robot.model.nq) or not np.all(np.isfinite(qpos)):
        raise ValueError("Interaction hand metrics require a complete finite trajectory matching the targets")
    configs = _build_side_configs(robot.model, robot.data, robot, str(urdf))
    stems = {
        "primary_tip_mean_mm": "primary_tip_mean_mm",
        "secondary_tip_mean_mm": "secondary_tip_mean_mm",
        "palm_normal_deg": "sem_normal_deg",
    }
    masks = {side: np.asarray([source_hand_interaction_active(target, side) for target in targets], dtype=bool) for side in ("L", "R")}
    diagnostics = {f"frame_hand_interaction_active_{side}": mask for side, mask in masks.items()}
    values = {(stem, side): np.full(frame_count, np.nan) for stem in stems for side in masks}
    for index, (q, target) in enumerate(zip(qpos, targets)):
        if not any(mask[index] for mask in masks.values()):
            continue
        original = true_scene_hand_metric_target(target)
        selected = {side: _build_side_target(q, original, side, configs[side], robot.model, robot.data) if masks[side][index] else None for side in masks}
        metrics = _eval_frame_metrics(q, selected, configs, robot.model, robot.data)["sides"]
        for side, mask in masks.items():
            if mask[index]:
                for stem, metric in stems.items():
                    value = float(metrics[side][metric])
                    if not np.isfinite(value) or value < 0.0 or (stem == "palm_normal_deg" and value > 180.0):
                        raise ValueError(f"Invalid {side} {stem} on source interaction frame {index}")
                    values[stem, side][index] = value
    diagnostics.update({f"frame_{stem}_source_target_{side}": track for (stem, side), track in values.items()})
    return diagnostics


def _eval_frame_metrics(q_eval: np.ndarray, side_targets: dict[str, dict | None], side_cfg: dict, model, data) -> dict:
    return {"sides": {side: None if (target := side_targets.get(side)) is None else _eval_side_metrics(q_eval, side, target, side_cfg, model, data) for side in ("L", "R")}}

def _make_report(T: int) -> dict:
    report = {
        "frames": int(T),
        "sdf_grid_enabled": 0.0,
        "sdf_grid_voxel_m": np.nan,
        "sdf_grid_build_s": 0.0,
        "sdf_grid_expected_points": 0.0,
        "frame_solver_nfev": np.zeros(T, dtype=float),
        "frame_target_basin_nfev": np.zeros(T, dtype=float),
        "frame_target_basin_self_margin_mm_before": np.full(T, np.nan, dtype=float),
        "frame_target_basin_self_margin_mm_after": np.full(T, np.nan, dtype=float),
        "frame_collision_recovery_nfev": np.zeros(T, dtype=float),
        "frame_collision_recovery_min_margin_mm_before": np.full(T, np.nan, dtype=float),
        "frame_collision_recovery_min_margin_mm_after": np.full(T, np.nan, dtype=float),
        "frame_constraint_generation_nfev": np.zeros(T, dtype=float),
        "frame_solver_success": np.zeros(T, dtype=bool),
        "frame_solver_message": np.full(T, "", dtype=object),
        "frame_post_solve_hard_violation_count": np.zeros(T, dtype=int),
        "frame_arm_hand_body_min_signed_distance_mm_before": np.full(
            T,
            np.nan,
            dtype=float,
        ),
        "frame_arm_hand_body_min_signed_distance_mm_after": np.full(
            T,
            np.nan,
            dtype=float,
        ),
        "frame_arm_hand_body_closest_pair_before": np.full(
            T,
            "",
            dtype=object,
        ),
        "frame_arm_hand_body_closest_pair_after": np.full(
            T,
            "",
            dtype=object,
        ),
        "frame_arm_hand_body_hard_violation": np.zeros(T, dtype=bool),
        "frame_nonhand_object_clearance_violation": np.zeros(T, dtype=bool),
        "frame_nonhand_object_min_signed_distance_mm_before": np.full(
            T,
            np.nan,
            dtype=float,
        ),
        "frame_nonhand_object_closest_primitive_before": np.full(
            T,
            "",
            dtype=object,
        ),
        "frame_nonhand_object_min_signed_distance_mm_after": np.full(
            T,
            np.nan,
            dtype=float,
        ),
        "frame_nonhand_object_max_penetration_mm_after": np.full(
            T,
            np.nan,
            dtype=float,
        ),
        "frame_nonhand_object_closest_primitive_after": np.full(
            T,
            "",
            dtype=object,
        ),
    }
    for side in ("L", "R"):
        report[f"frame_hand_interaction_active_{side}"] = np.zeros(T, dtype=bool)
        report[f"frame_position_track_active_{side}"] = np.zeros(T, dtype=float)
        report[f"frame_task_active_{side}"] = np.zeros(T, dtype=float)
        report[f"frame_activity_level_{side}"] = np.zeros(T, dtype=float)
        report[f"frame_target_mode_{side}"] = np.array([""] * T, dtype=object)
        report[f"frame_target_alpha_{side}"] = np.full(T, np.nan, dtype=float)
        for kind in ("hand_surface", "wrist_capsule", "arm"):
            report[f"frame_{kind}_object_min_signed_distance_mm_after_{side}"] = np.full(T, np.nan, dtype=float)
            report[f"frame_{kind}_object_max_penetration_mm_after_{side}"] = np.full(T, np.nan, dtype=float)
            report[f"frame_{kind}_object_min_constraint_margin_mm_after_{side}"] = np.full(T, np.nan, dtype=float)
            report[f"frame_{kind}_object_inside_sample_count_after_{side}"] = np.zeros(T, dtype=float)
            report[f"frame_{kind}_object_closest_primitive_after_{side}"] = np.full(T, "", dtype=object)
        for statistic in ("min", "median", "max"):
            report[
                f"frame_hand_surface_contact_abs_distance_{statistic}_mm_after_{side}"
            ] = np.full(T, np.nan, dtype=float)
        report[
            f"frame_hand_surface_contact_sample_count_after_{side}"
        ] = np.zeros(T, dtype=float)
        for finger in PRIMARY_FINGERS:
            report[f"frame_{finger}_target_world_{side}"] = np.full((T, 3), np.nan, dtype=float)
            report[f"frame_{finger}_local_target_world_{side}"] = np.full((T, 3), np.nan, dtype=float)
    for stage in ("before", "candidate", "after", "source_target"):
        for side in ("L", "R"):
            for finger in PRIMARY_FINGERS:
                report[f"frame_{finger}_mm_{stage}_{side}"] = np.full(T, np.nan, dtype=float)
            for stem in FRAME_SIDE_METRIC_MAP.values():
                report[f"frame_{stem}_{stage}_{side}"] = np.full(T, np.nan, dtype=float)
    return report


def _record_finger_tracking_targets(report: dict, frame_idx: int, side_targets: dict, model, data, q) -> None:
    """Record both existing task coordinates; a local target moves with the solved hand."""
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    for side, target in side_targets.items():
        if target is None:
            continue
        report[f"frame_target_alpha_{side}"][frame_idx] = float(target["target_alpha"])
        for entry in target.get("tip_entries", ()):
            finger = str(entry["finger"])
            if finger in PRIMARY_FINGERS:
                report[f"frame_{finger}_target_world_{side}"][frame_idx] = entry["target_world"]
                report[f"frame_{finger}_local_target_world_{side}"][frame_idx] = data.oMf[int(target["hand_id"])].act(np.asarray(entry["target_local"], dtype=float))


def _record_frame_metrics(report: dict, stage: str, frame_idx: int, metrics: dict) -> None:
    for side in ("L", "R"):
        side_metric = metrics.get("sides", {}).get(side, None)
        if side_metric is None:
            continue
        for finger in PRIMARY_FINGERS:
            val = side_metric.get("tip_err_mm", {}).get(finger, np.nan)
            if np.isfinite(val):
                report[f"frame_{finger}_mm_{stage}_{side}"][frame_idx] = float(val)
        for src_key, stem in FRAME_SIDE_METRIC_MAP.items():
            val = side_metric.get(src_key, np.nan)
            if np.isfinite(val):
                report[f"frame_{stem}_{stage}_{side}"][frame_idx] = float(val)


def _finite_arr(report: dict, key: str) -> np.ndarray:
    arr = np.asarray(report.get(key, np.zeros((0,), dtype=float)), dtype=float)
    return arr[np.isfinite(arr)]


def _summarize_report(report: dict) -> None:
    for side in ("L", "R"):
        for finger in PRIMARY_FINGERS:
            arr = _finite_arr(report, f"frame_{finger}_mm_after_{side}")
            if arr.size:
                report[f"{finger}_mean_mm_{side}"] = float(np.mean(arr))
                report[f"{finger}_max_mm_{side}"] = float(np.max(arr))

        for frame_mean_stem, frame_max_stem, out_mean_stem, out_max_stem in (
            ("primary_tip_mean_mm", "primary_tip_max_mm", "primary_tip_mean_mm", "primary_tip_max_mm"),
            ("secondary_tip_mean_mm", "secondary_tip_max_mm", "secondary_tip_mean_mm", "secondary_tip_max_mm"),
            ("palm_angle_deg", "palm_angle_deg", "palm_angle_mean_deg", "palm_angle_max_deg"),
            ("palm_dir_deg", "palm_dir_deg", "palm_dir_mean_deg", "palm_dir_max_deg"),
            ("palm_normal_deg", "palm_normal_deg", "palm_normal_mean_deg", "palm_normal_max_deg"),
            ("forward_deg", "forward_deg", "forward_mean_deg", "forward_max_deg"),
        ):
            mean_arr = _finite_arr(report, f"frame_{frame_mean_stem}_after_{side}")
            max_arr = _finite_arr(report, f"frame_{frame_max_stem}_after_{side}")
            if mean_arr.size:
                report[f"{out_mean_stem}_{side}"] = float(np.mean(mean_arr))
            if max_arr.size:
                report[f"{out_max_stem}_{side}"] = float(np.max(max_arr))

        for frame_stem, output_stem in (
            ("primary_tip_mean_mm", "source_target_primary_tip_mean_mm"),
            ("secondary_tip_mean_mm", "source_target_secondary_tip_mean_mm"),
            ("palm_normal_deg", "source_target_palm_normal_mean_deg"),
        ):
            values = _finite_arr(report, f"frame_{frame_stem}_source_target_{side}")
            report[f"{output_stem}_{side}"] = float(np.mean(values)) if values.size else np.nan

        for kind in ("hand_surface", "wrist_capsule", "arm"):
            penetration = _finite_arr(report, f"frame_{kind}_object_max_penetration_mm_after_{side}")
            signed_distance = _finite_arr(report, f"frame_{kind}_object_min_signed_distance_mm_after_{side}")
            constraint_margin = _finite_arr(report, f"frame_{kind}_object_min_constraint_margin_mm_after_{side}")
            inside_count = np.asarray(report[f"frame_{kind}_object_inside_sample_count_after_{side}"], dtype=float)
            report[f"{kind}_object_max_penetration_mm_{side}"] = float(np.max(penetration)) if penetration.size else np.nan
            report[f"{kind}_object_min_signed_distance_mm_{side}"] = float(np.min(signed_distance)) if signed_distance.size else np.nan
            report[f"{kind}_object_min_constraint_margin_mm_{side}"] = float(np.min(constraint_margin)) if constraint_margin.size else np.nan
            report[f"{kind}_object_inside_sample_count_{side}"] = float(np.sum(inside_count))


def refinement_metric_report(report: dict) -> dict:
    return {
        f"{stem}_{side}": float(report.get(f"{stem}_{side}", np.nan))
        for side in ("L", "R")
        for stem in FINAL_METRIC_STEMS
    }


def refine_upper_body_trajectory(
    traj: np.ndarray,
    targets_seq,
    macro,
    urdf: str,
    hand_solvers: dict[str, HandRetargeter],
    object_mesh_path: str | None = None,
    verbose: bool = True,
):
    model = macro.model
    data = macro.data
    traj_in = np.asarray(traj, dtype=float)
    out = np.copy(traj_in)
    T = int(traj_in.shape[0])
    q_lo = np.asarray(model.lowerPositionLimit, dtype=float).copy()
    q_hi = np.asarray(model.upperPositionLimit, dtype=float).copy()
    source_datasets = {
        str(targets.get("source_dataset", "")).strip().upper()
        for targets in targets_seq
        if str(targets.get("source_dataset", "")).strip()
    }
    if len(source_datasets) > 1:
        raise ValueError(f"Refine target sequence mixes dataset contracts: {sorted(source_datasets)}")
    is_omomo = source_datasets == {"OMOMO"}
    is_humoto = source_datasets == {"HUMOTO"}
    is_lafan1 = source_datasets == {"LAFAN1"}
    uses_source_hand_metrics = source_datasets in ({"HUMOTO"}, {"GRAB"})
    finger_contracts = {str(targets.get("final_finger_optimization_contract", "")).strip().lower() for targets in targets_seq}
    if len(finger_contracts) != 1 or next(iter(finger_contracts), "") not in {"neutral", "articulated"}:
        raise ValueError(f"Refine target sequence has an invalid finger optimization contract: {sorted(finger_contracts)}")
    optimize_fingers = next(iter(finger_contracts)) == "articulated"
    if set(hand_solvers) != {"L", "R"} or any(str(hand_solvers[side].side) != side or Path(hand_solvers[side].urdf_path).resolve() != Path(urdf).resolve() for side in ("L", "R")):
        raise ValueError("Refine hand solvers must match the requested URDF and L/R sides")

    side_cfg = _build_side_configs_from_solvers(model, data, macro, hand_solvers, optimize_fingers=optimize_fingers)
    q_lo, q_hi = _apply_final_mimic_feasible_bounds(q_lo, q_hi, side_cfg)
    report = _make_report(T)
    initial_auto_unit_scale = bool(
        targets_seq[0].get("object_mesh_auto_unit_scale", True)
    ) if targets_seq else True
    initial_object_sdf = _build_hand_object_sdf(
        object_mesh_path,
        auto_unit_scale=initial_auto_unit_scale,
        use_humoto_object_sdf=is_humoto,
    )
    hand_object_clearance = _build_hand_object_clearance_set(
        urdf,
        model,
        object_mesh_path,
        initial_object_sdf=initial_object_sdf,
        initial_auto_unit_scale=initial_auto_unit_scale,
        use_humoto_object_sdf=is_humoto,
    )
    report.update(_prepare_hand_object_grid(
        initial_object_sdf,
        side_cfg,
        T,
        hand_object_clearance,
    ))
    if is_omomo and verbose:
        print(
            "[Refine] OMOMO robot-object geometry: "
            "hand=soft material clearance with robot finger reach and a shared stable distal 0mm surface witness, "
            f"(L={int(report['hand_object_surface_samples_L'])}, "
            f"R={int(report['hand_object_surface_samples_R'])} samples), "
            "arm/wrist=soft URDF-surface material SDF clearance"
        )
    final_self_collision_limit = _build_final_self_collision_limit(macro, side_cfg, include_hand_geometry=not is_lafan1, minimum_distance=FINAL_SELF_COLLISION_SOLVER_DISTANCE_M)
    final_ground_groups = set(FINAL_COLLISION_MOVING_GROUPS) if is_humoto or is_omomo else set(FINAL_COLLISION_MOVING_GROUPS) - {"l_hand", "r_hand"}
    final_ground_collision_limit = _build_final_ground_collision_limit(macro, ground_groups=final_ground_groups) if macro.include_full_ground_collision else None
    final_mimic_limit = _build_final_mimic_coupling_limit(macro, side_cfg)
    side_targets_seq = []
    for t in range(T):
        q_frame_in = np.asarray(traj_in[t], dtype=float)
        targets = targets_seq[t]
        side_targets = {
            side: _build_side_target(q_frame_in, targets, side, side_cfg[side], model, data)
            for side in ("L", "R")
        }
        side_targets_seq.append(side_targets)
    if hand_object_clearance is not None:
        for side_targets in side_targets_seq:
            for target in side_targets.values():
                if target is not None:
                    hand_object_clearance.prime_objects(
                        tuple(target.get("collision_objects", ()))
                    )
    final_object_collision_limits = _build_final_object_collision_limits(
        macro,
        hand_object_clearance,
        use_omomo_signed_sdf=is_omomo,
        use_humoto_object_sdf=is_humoto,
    )
    if is_omomo and set(final_object_collision_limits) != {
        "arm_wrist_surface",
        "hand_surface",
    }:
        raise RuntimeError(
            "OMOMO Refine requires material SDF soft URDF arm/wrist and hand surfaces"
        )
    if is_omomo:
        _annotate_omomo_robot_surface_contacts(side_targets_seq, final_object_collision_limits["hand_surface"], macro, traj_in, side_cfg)
    frame_iter = tqdm(range(T), desc="Refine", ncols=100) if verbose else range(T)
    for t in frame_iter:
        q_frame_in = np.asarray(traj_in[t], dtype=float).copy()
        q_anchor_prev = None if t == 0 else np.asarray(traj_in[t - 1], dtype=float)
        q_prev = None if t == 0 else np.asarray(out[t - 1], dtype=float)
        targets = targets_seq[t]
        side_targets = side_targets_seq[t]
        frame_self_collision_limit = final_self_collision_limit
        for side, target in side_targets.items():
            if uses_source_hand_metrics:
                report[f"frame_hand_interaction_active_{side}"][t] = source_hand_interaction_active(targets, side)
        _configure_mode_contact_clearance(side_targets)
        before_metrics = _eval_frame_metrics(q_frame_in, side_targets, side_cfg, model, data)
        _record_frame_metrics(report, "before", t, before_metrics)

        collision_limits, object_collision_tasks = _configure_final_collision_terms(
            frame_self_collision_limit,
            final_ground_collision_limit,
            final_object_collision_limits,
            targets,
            side_targets,
            macro,
            q_frame_in,
            q_prev,
            None if t == 0 else targets_seq[t - 1],
        )
        collision_feasibility_limits = collision_limits
        extra_limits = collision_limits
        if final_mimic_limit is not None:
            extra_limits += (final_mimic_limit,)
        collision_tasks = tuple(object_collision_tasks)
        if frame_self_collision_limit is not None:
            if not isinstance(frame_self_collision_limit, MujocoGeomSelfCollisionLimit):
                raise TypeError("Refine arm/hand-body self-collision requires the MuJoCo URDF surface limit")
            collision_tasks += (MujocoGeomSelfCollisionTask(frame_self_collision_limit, target_margin=FINAL_SELF_COLLISION_NUMERICAL_TOLERANCE_M - float(frame_self_collision_limit.minimum_distance), physical_clearance=True),)
        macro.stage12_ik.configuration.update(
            macro.stage12_ik.pin_to_mj_q(q_frame_in)
        )
        if frame_self_collision_limit is not None:
            frame_self_collision_limit.compute_qp_inequalities(
                macro.stage12_ik.configuration,
                macro.stage12_ik.dt,
            )
            before_self_stats = dict(
                frame_self_collision_limit.last_stats
            )
            before_self_distance = float(
                before_self_stats.get("min_distance_m", np.nan)
            )
            if np.isfinite(before_self_distance):
                report[
                    "frame_arm_hand_body_min_signed_distance_mm_before"
                ][t] = 1000.0 * before_self_distance
            report[
                "frame_arm_hand_body_closest_pair_before"
            ][t] = str(before_self_stats.get("closest_pair", "") or "")
        if is_omomo:
            before_nonhand_distance, _, before_nonhand_primitive = (
                _minimum_active_object_collision(
                    final_object_collision_limits,
                    (
                        "arm_wrist_surface",
                    ),
                    macro.stage12_ik.configuration.data,
                )
            )
            if np.isfinite(before_nonhand_distance):
                report[
                    "frame_nonhand_object_min_signed_distance_mm_before"
                ][t] = 1000.0 * before_nonhand_distance
                report[
                    "frame_nonhand_object_closest_primitive_before"
                ][t] = before_nonhand_primitive

        frame_solve_report = {}
        q_solved, nfev = _solve_frame(
            q_frame_in,
            q_anchor_prev,
            side_targets,
            side_cfg,
            macro,
            q_prev,
            q_lo,
            q_hi,
            frame_idx=t,
            extra_tasks=collision_tasks,
            extra_limits=extra_limits,
            feasibility_limits=collision_feasibility_limits,
            solve_report=frame_solve_report,
            max_iters=SOLVE_ITERS,
            reuse_converted_tasks=is_omomo or is_lafan1,
        )
        report["frame_solver_success"][t] = bool(
            frame_solve_report.get("success", False)
        )
        report["frame_solver_message"][t] = str(
            frame_solve_report.get("message", "")
        )
        report["frame_target_basin_nfev"][t] = float(frame_solve_report.get("target_basin_nfev", 0.0))
        report["frame_target_basin_self_margin_mm_before"][t] = 1000.0 * float(frame_solve_report.get("target_basin_self_margin_before_m", np.nan))
        report["frame_target_basin_self_margin_mm_after"][t] = 1000.0 * float(frame_solve_report.get("target_basin_self_margin_after_m", np.nan))
        report["frame_collision_recovery_nfev"][t] = float(frame_solve_report.get("collision_recovery_nfev", 0.0))
        report["frame_collision_recovery_min_margin_mm_before"][t] = 1000.0 * float(frame_solve_report.get("collision_recovery_min_margin_before_m", np.nan))
        report["frame_collision_recovery_min_margin_mm_after"][t] = 1000.0 * float(frame_solve_report.get("collision_recovery_min_margin_after_m", np.nan))
        report["frame_constraint_generation_nfev"][t] = float(frame_solve_report.get("constraint_generation_nfev", 0.0))
        report["frame_post_solve_hard_violation_count"][t] = len(
            tuple(
                frame_solve_report.get(
                    "post_solve_hard_violations",
                    (),
                )
            )
        )
        if frame_self_collision_limit is not None:
            macro.stage12_ik.configuration.update(
                macro.stage12_ik.pin_to_mj_q(np.asarray(q_solved, dtype=float))
            )
            frame_self_collision_limit.compute_qp_inequalities(
                macro.stage12_ik.configuration,
                macro.stage12_ik.dt,
            )
            self_collision_stats = dict(frame_self_collision_limit.last_stats)
            min_self_distance = float(
                self_collision_stats.get("min_distance_m", np.nan)
            )
            minimum_self_distance = float(
                self_collision_stats.get(
                    "minimum_distance_m",
                    FINAL_SELF_COLLISION_SOLVER_DISTANCE_M,
                )
            )
            self_collision_tolerance = nonlinear_feasibility_tolerance(frame_self_collision_limit, FINAL_SELF_COLLISION_NUMERICAL_TOLERANCE_M)
            if not np.isfinite(min_self_distance):
                raise RuntimeError(
                    "Refine arm/hand-body collision audit produced a "
                    f"non-finite distance at frame {int(t)}"
                )
            report[
                "frame_arm_hand_body_min_signed_distance_mm_after"
            ][t] = 1000.0 * min_self_distance
            report[
                "frame_arm_hand_body_closest_pair_after"
            ][t] = str(
                self_collision_stats.get("closest_pair", "") or ""
            )
            self_collision_violation = min_self_distance < minimum_self_distance - (self_collision_tolerance + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
            if self_collision_violation:
                report["frame_arm_hand_body_hard_violation"][t] = True
        if is_omomo:
            macro.stage12_ik.configuration.update(
                macro.stage12_ik.pin_to_mj_q(np.asarray(q_solved, dtype=float))
            )
            nonhand_distance, nonhand_margin, closest = (
                _minimum_active_object_collision(
                    final_object_collision_limits,
                    (
                        "arm_wrist_surface",
                    ),
                    macro.stage12_ik.configuration.data
                )
            )
            if np.isfinite(nonhand_margin):
                report[
                    "frame_nonhand_object_min_signed_distance_mm_after"
                ][t] = 1000.0 * nonhand_distance
                report[
                    "frame_nonhand_object_max_penetration_mm_after"
                ][t] = 1000.0 * max(
                    -nonhand_distance,
                    0.0,
                )
                report[
                    "frame_nonhand_object_closest_primitive_after"
                ][t] = closest
            else:
                nonhand_margin = np.inf
                closest = ""
            if np.isnan(nonhand_margin):
                raise RuntimeError(
                    "OMOMO Refine non-hand/object collision audit produced a "
                    f"non-finite margin at frame {int(t)}"
                )
            if (
                nonhand_margin
                < -OMOMO_MATERIAL_SDF_NUMERICAL_TOLERANCE_M
            ):
                report["frame_nonhand_object_clearance_violation"][t] = True
            object_metrics = _final_object_collision_metrics_by_side(
                final_object_collision_limits,
                macro.stage12_ik.configuration,
                side_targets,
            )
            for side in ("L", "R"):
                side_metrics = object_metrics[side]
                for kind in ("hand_surface", "wrist_capsule", "arm"):
                    for metric in (
                        "min_signed_distance_m",
                        "max_penetration_m",
                        "min_constraint_margin_m",
                        "inside_sample_count",
                    ):
                        value = float(side_metrics[f"{kind}_{metric}"])
                        report_stem = {
                            "min_signed_distance_m": "min_signed_distance_mm",
                            "max_penetration_m": "max_penetration_mm",
                            "min_constraint_margin_m": "min_constraint_margin_mm",
                            "inside_sample_count": "inside_sample_count",
                        }[metric]
                        report_key = f"frame_{kind}_object_{report_stem}_after_{side}"
                        report[report_key][t] = 1000.0 * value if metric.endswith("_m") else value
                    report[f"frame_{kind}_object_closest_primitive_after_{side}"][t] = str(
                        side_metrics[f"{kind}_closest_primitive"]
                    )
                for statistic in ("min", "median", "max"):
                    report[
                        f"frame_hand_surface_contact_abs_distance_{statistic}_mm_after_{side}"
                    ][t] = 1000.0 * float(
                        side_metrics[
                            f"hand_surface_contact_abs_distance_{statistic}_m"
                        ]
                    )
                report[
                    f"frame_hand_surface_contact_sample_count_after_{side}"
                ][t] = float(
                    side_metrics["hand_surface_contact_sample_count"]
                )
        after_metrics = _eval_frame_metrics(q_solved, side_targets, side_cfg, model, data)
        _record_frame_metrics(report, "candidate", t, after_metrics)
        _record_frame_metrics(report, "after", t, after_metrics)
        if uses_source_hand_metrics and any(report[f"frame_hand_interaction_active_{side}"][t] for side in ("L", "R")):
            source_metric_target = true_scene_hand_metric_target(targets)
            source_metric_side_targets = {side: _build_side_target(q_solved, source_metric_target, side, side_cfg[side], model, data) for side in ("L", "R") if report[f"frame_hand_interaction_active_{side}"][t]}
            after_metrics_source = _eval_frame_metrics(q_solved, source_metric_side_targets, side_cfg, model, data)
            _record_frame_metrics(report, "source_target", t, after_metrics_source)
        report["frame_solver_nfev"][t] = float(nfev)

        for side in ("L", "R"):
            target = side_targets.get(side, None)
            side_active = target is not None
            if side_active:
                report[f"frame_position_track_active_{side}"][t] = 1.0 if target.get("position_track_active", True) else 0.0
                report[f"frame_task_active_{side}"][t] = 1.0
                report[f"frame_activity_level_{side}"][t] = 1.0
                report[f"frame_target_mode_{side}"][t] = str(
                    target.get("target_mode", "world_contact")
                )

        out[t] = q_solved
        _record_finger_tracking_targets(report, t, side_targets, model, data, q_solved)

    permitted_q = np.asarray(sorted({
        int(q_idx)
        for cfg in side_cfg.values()
        for q_idx in (
            *np.asarray(cfg["arm_idx"], dtype=int).tolist(),
            *np.asarray(cfg["primary_idx"], dtype=int).tolist(),
            *np.asarray(cfg.get("mimic_q_indices", ()), dtype=int).tolist(),
        )
    }), dtype=int)
    fixed_q = np.setdiff1d(np.arange(traj_in.shape[1], dtype=int), permitted_q, assume_unique=False)
    fixed_deviation = np.abs(out[:, fixed_q] - traj_in[:, fixed_q]) if T > 0 and fixed_q.size else np.zeros((0,), dtype=float)
    report["non_arm_hand_joint_max_abs_deviation"] = float(np.max(fixed_deviation)) if fixed_deviation.size else 0.0
    report["non_arm_hand_joint_count"] = float(fixed_q.size)
    if fixed_deviation.size and not np.array_equal(out[:, fixed_q], traj_in[:, fixed_q]):
        frame_idx, fixed_slot = np.unravel_index(int(np.argmax(fixed_deviation)), fixed_deviation.shape)
        raise RuntimeError(f"Refine modified a non-arm/hand joint: frame={frame_idx}, q_idx={int(fixed_q[fixed_slot])}, max_deviation={float(fixed_deviation[frame_idx, fixed_slot]):.3e}")
    _summarize_report(report)

    if verbose:
        avg_nfev = float(np.nanmean(report["frame_solver_nfev"])) if T > 0 else 0.0
        print(f"[Refine] refine output  frames={T}  avg_nfev={avg_nfev:.1f}")
        solver_failures = int(np.count_nonzero(
            ~np.asarray(report["frame_solver_success"], dtype=bool)
        ))
        post_solve_violations = int(np.count_nonzero(
            np.asarray(
                report["frame_post_solve_hard_violation_count"],
                dtype=int,
            )
        ))
        body_violation_frames = int(np.count_nonzero(
            np.asarray(
                report["frame_arm_hand_body_hard_violation"],
                dtype=bool,
            )
        ))
        body_signed_distance = np.asarray(report["frame_arm_hand_body_min_signed_distance_mm_after"], dtype=float)
        finite_body_signed_distance = body_signed_distance[np.isfinite(body_signed_distance)]
        print(
            "[Refine] non-blocking quality report  "
            f"solver_unsuccessful={solver_failures}/{T}  "
            f"post_solve_hard_violation={post_solve_violations}/{T}  "
            f"arm_hand_body_violation={body_violation_frames}/{T}  "
            f"arm_hand_body_max_penetration={max(0.0, -float(np.min(finite_body_signed_distance))) if finite_body_signed_distance.size else 0.0:.6f}mm"
        )
        if is_omomo:
            nonhand_penetration = np.asarray(
                report[
                    "frame_nonhand_object_max_penetration_mm_after"
                ],
                dtype=float,
            )
            finite_nonhand = nonhand_penetration[
                np.isfinite(nonhand_penetration)
            ]
            worst_nonhand_frame = int(np.nanargmax(nonhand_penetration)) if finite_nonhand.size else -1
            worst_nonhand_primitive = str(report["frame_nonhand_object_closest_primitive_after"][worst_nonhand_frame]) if worst_nonhand_frame >= 0 else ""
            print(
                "[Refine] OMOMO arm/wrist-object soft clearance  "
                f"max_penetration={float(np.max(finite_nonhand)) if finite_nonhand.size else 0.0:.6f} mm  "
                f"violating_frames={int(np.count_nonzero(np.asarray(report['frame_nonhand_object_clearance_violation'], dtype=bool)))}/{T} "
                f"worst=frame {worst_nonhand_frame} {worst_nonhand_primitive} "
                "(report-only; finite optimization continues)"
            )
            for side in ("L", "R"):
                penetration_values = np.asarray(
                    report[
                        f"frame_hand_surface_object_max_penetration_mm_after_{side}"
                    ],
                    dtype=float,
                ).reshape(-1)
                finite_penetration = penetration_values[np.isfinite(penetration_values)]
                max_penetration = float(np.max(finite_penetration)) if finite_penetration.size else np.nan
                over_one_mm = int(np.count_nonzero(finite_penetration > 1.0))
                worst_frame = int(np.nanargmax(penetration_values)) if finite_penetration.size else -1
                worst_primitive = (
                    str(report[f"frame_hand_surface_object_closest_primitive_after_{side}"][worst_frame])
                    if worst_frame >= 0
                    else ""
                )
                contact_medians = np.asarray(
                    report[
                        f"frame_hand_surface_contact_abs_distance_median_mm_after_{side}"
                    ],
                    dtype=float,
                ).reshape(-1)
                contact_maxima = np.asarray(
                    report[
                        f"frame_hand_surface_contact_abs_distance_max_mm_after_{side}"
                    ],
                    dtype=float,
                ).reshape(-1)
                contact_sample_count = int(np.sum(np.asarray(
                    report[
                        f"frame_hand_surface_contact_sample_count_after_{side}"
                    ],
                    dtype=float,
                )))
                print(
                    f"[Refine] OMOMO {side} URDF-hand/object soft quality  "
                    f"max_penetration={max_penetration:.3f} mm  "
                    f">1mm_frames={over_one_mm}/{T}  "
                    f"worst=frame {worst_frame} {worst_primitive}  "
                    f"contact_patch_abs="
                    f"{float(np.nanmedian(contact_medians)) if np.any(np.isfinite(contact_medians)) else np.nan:.3f} mm median/"
                    f"{float(np.nanmax(contact_maxima)) if np.any(np.isfinite(contact_maxima)) else np.nan:.3f} mm max  "
                    f"samples={contact_sample_count}  "
                    "(report-only; optimization output is retained)"
                )

        def _metric(side: str, stem: str) -> float:
            return float(report.get(f"{stem}_{side}", np.nan))

        for side in ("L", "R"):
            print(
                f"[Refine] {side} selected-target tracking tips  "
                f"thumb={_metric(side, 'thumb_mean_mm'):.2f}/{_metric(side, 'thumb_max_mm'):.2f} mm  "
                f"index={_metric(side, 'index_mean_mm'):.2f}/{_metric(side, 'index_max_mm'):.2f} mm  "
                f"primary={_metric(side, 'primary_tip_mean_mm'):.2f}/{_metric(side, 'primary_tip_max_mm'):.2f} mm  "
                f"secondary={_metric(side, 'secondary_tip_mean_mm'):.2f}/{_metric(side, 'secondary_tip_max_mm'):.2f} mm"
            )
            print(
                f"[Refine] {side} selected-target tracking pose  "
                f"palm_dir={_metric(side, 'palm_dir_mean_deg'):.2f}/{_metric(side, 'palm_dir_max_deg'):.2f} deg  "
                f"palm_angle={_metric(side, 'palm_angle_mean_deg'):.2f}/{_metric(side, 'palm_angle_max_deg'):.2f} deg  "
                f"palm_normal={_metric(side, 'palm_normal_mean_deg'):.2f}/{_metric(side, 'palm_normal_max_deg'):.2f} deg  "
                f"forward={_metric(side, 'forward_mean_deg'):.2f}/{_metric(side, 'forward_max_deg'):.2f} deg"
            )

        if uses_source_hand_metrics:
            for side in ("L", "R"):
                count = int(np.count_nonzero(report[f"frame_hand_interaction_active_{side}"]))
                print(f"[Refine] {side} original-source interaction metrics: frames={count}/{T}, primary={_metric(side, 'source_target_primary_tip_mean_mm'):.2f} mm, secondary={_metric(side, 'source_target_secondary_tip_mean_mm'):.2f} mm, palm_normal={_metric(side, 'source_target_palm_normal_mean_deg'):.2f} deg")

    return out, report
