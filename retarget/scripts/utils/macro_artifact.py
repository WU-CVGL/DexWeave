from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from geometry.foot_geometry import G1_OFFICIAL_TOE_POINT_LOCAL_M, LAFAN1_HARD_CONTACT_POINT_CONTRACT
from motion.foot_state_utils import SOURCE_FOOT_STATE_CONTRACT, SOURCE_SOLE_STICK_SCHEDULE_CONTRACT, validate_sole_stick_episode_tracks
from motion.trajectory_retime import retimed_source_indices


MACRO_TRAJECTORY_SCHEMA = "macro_trajectory_v1"
MACRO_FPS = 50.0
MACRO_DT = 0.02
MACRO_WORLD_FRAME_CONTRACT = "solver_world_v1"
LAFAN1_ARM_TRACKING_CONTRACT = "torso_relative_wrist_pose_and_elbow_position_v1"

LAFAN1_REQUIRED_ARM_FIELDS = frozenset(
    {
        "lafan1_arm_tracking_contract",
        "target_l_arm_shoulder_torso_pos",
        "target_r_arm_shoulder_torso_pos",
        "target_l_arm_elbow_torso_pos",
        "target_r_arm_elbow_torso_pos",
        "target_l_arm_endpoint_torso_pos",
        "target_r_arm_endpoint_torso_pos",
        "target_l_wrist_torso_T",
        "target_r_wrist_torso_T",
        "wrist_parent_to_hand_mount_L",
        "wrist_parent_to_hand_mount_R",
    }
)

LAFAN1_REQUIRED_FOOT_CONTACT_FIELDS = frozenset(
    {
        "lafan1_hard_contact_point_contract",
        "g1_official_toe_point_local_m",
        "target_l_foot_hard_contact_point",
        "target_r_foot_hard_contact_point",
        "stage1_solver_primary_success",
        "stage1_solver_success",
        "stage1_lafan_contact_closure_xy",
        *(f"stage1_{side}_foot_xy_lock_{key}" for side in ("l", "r") for key in ("requested", "active", "episode_id", "point_mode", "target_xy", "continuity_offset_xy", "target_motion_m", "target_relative_error_m")),
    }
)

REQUIRED_MACRO_FIELDS = frozenset(
    {
        "schema",
        "artifact_kind",
        "fps",
        "dt",
        "root_pos",
        "root_quat",
        "root_quat_order",
        "quaternion_order",
        "joint_names",
        "joint_pos",
        "joint_vel",
        "source_dataset",
        "source_seq_name",
        "source_path",
        "source_sha256",
        "source_frame_time",
        "source_fps",
        "source_frame_count",
        "source_foot_state_contract",
        "source_foot_sole_stick_contract",
        "source_l_foot_sole_stick_active",
        "source_l_foot_sole_stick_episode_id",
        "source_r_foot_sole_stick_active",
        "source_r_foot_sole_stick_episode_id",
        "retime_source_indices",
        "retimed_frame_count",
        "retimed_window_start",
        "retimed_window_end",
        "robot_model_path",
        "robot_model_sha256",
        "robot_key",
        "robot_nq",
        "retarget_config_sha256",
        "macro_only",
        "wrist_source",
        "finger_source",
        "wrist_configuration_track",
        "wrist_configuration_track_state_L",
        "wrist_configuration_track_state_R",
        "wrist_configuration_track_alpha_L",
        "wrist_configuration_track_alpha_R",
        "scene_mode",
        "scene_object_count",
        "contact_preservation_applicability",
        "upper_body_collision_enforced",
        "dynamics_enforced",
        "stage1_self_collision_mode",
        "stage1_ground_collision_enforced",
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
        "solver_world_from_source",
        "world_canonical_heading_transform",
        "world_frame_contract",
        "world_z_shift_applied",
        "ground_zero_applied",
        "finger_joint_names",
        "finger_joint_indices",
        "finger_neutral_joint_pos",
        "finger_max_neutral_deviation",
    }
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def macro_config_sha256(
    *,
    dataset: str,
    wrist_axis_map: dict[str, np.ndarray],
    body_axis_map: np.ndarray,
) -> str:
    project_root = Path(__file__).resolve().parents[2]
    code_paths = (
        project_root / "scripts" / "main_pipeline.py",
        project_root / "scripts" / "motion/reference_targets.py",
        project_root / "scripts" / "retargeting/body_retargeting.py",
        project_root / "scripts" / "solvers/body_object_motion.py",
        project_root / "scripts" / "solvers/nonlinear_feasible_step.py",
        project_root / "scripts" / "retargeting/upper_body_refinement.py",
        project_root / "scripts" / "solvers/task_ik_solver.py",
        project_root / "scripts" / "solvers/mujoco_mink_ik_solver.py",
        project_root / "scripts" / "motion/foot_state_utils.py",
        project_root / "scripts" / "motion/trajectory_retime.py",
        project_root / "scripts" / "motion" / "source_motion.py",
        project_root / "scripts" / "dataset_loader" / "common_loader.py",
        project_root / "scripts" / "dataset_loader" / "humoto_loader.py",
        project_root / "scripts" / "dataset_loader" / "grab_loader.py",
        project_root / "scripts" / "dataset_loader" / "omomo_loader.py",
        project_root / "scripts" / "dataset_loader" / "lafan1_loader.py",
        project_root / "scripts" / "utils" / "trajectory_io.py",
        project_root / "scripts" / "utils" / "dataset_paths.py",
    )
    payload = {
        "dataset": str(dataset).upper(),
        "target_fps": float(MACRO_FPS),
        "world_frame_contract": MACRO_WORLD_FRAME_CONTRACT,
        "wrist_axis_map": {
            side: np.asarray(wrist_axis_map[side], dtype=float).tolist()
            for side in ("l", "r")
        },
        "body_axis_map": np.asarray(body_axis_map, dtype=float).tolist(),
        "code_sha256": {
            str(path.relative_to(project_root)): sha256_file(path)
            for path in code_paths
        },
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def npz_scalar(data: np.lib.npyio.NpzFile, key: str):
    value = np.asarray(data[key])
    if value.size != 1:
        raise ValueError(f"{key} must be scalar, got shape {value.shape}")
    return value.reshape(-1)[0].item()


def _require_sha256(value: str, *, key: str) -> str:
    text = str(value)
    if len(text) != 64 or any(
        character not in "0123456789abcdef"
        for character in text.lower()
    ):
        raise ValueError(f"{key} must be a lowercase hexadecimal SHA-256")
    return text.lower()


def validate_macro_artifact(
    path: str | Path,
    *,
    expected_dataset: str | None = None,
    expected_sequence: str | None = None,
    expected_robot_sha256: str | None = None,
    expected_config_sha256: str | None = None,
    verify_source_and_robot_files: bool = True,
    require_source_sole_stick_schedule: bool = True,
    allow_partial_window: bool = False,
) -> dict:
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Macro artifact does not exist: {artifact_path}")
    with np.load(artifact_path, allow_pickle=True) as data:
        schedule_fields = {"source_foot_sole_stick_contract", "source_l_foot_sole_stick_active", "source_l_foot_sole_stick_episode_id", "source_r_foot_sole_stick_active", "source_r_foot_sole_stick_episode_id"}
        required_fields = REQUIRED_MACRO_FIELDS if require_source_sole_stick_schedule else REQUIRED_MACRO_FIELDS - schedule_fields
        missing = sorted(required_fields - set(data.files))
        if missing:
            raise KeyError(f"Macro artifact is missing fields: {missing}")

        schema = str(npz_scalar(data, "schema"))
        artifact_kind = str(npz_scalar(data, "artifact_kind"))
        dataset = str(npz_scalar(data, "source_dataset")).upper()
        sequence = str(npz_scalar(data, "source_seq_name"))
        if dataset == "LAFAN1":
            missing_lafan = sorted((LAFAN1_REQUIRED_ARM_FIELDS | LAFAN1_REQUIRED_FOOT_CONTACT_FIELDS) - set(data.files))
            if missing_lafan:
                raise KeyError(f"LAFAN1 Macro artifact is missing dataset-specific fields: {missing_lafan}")
        if schema != MACRO_TRAJECTORY_SCHEMA:
            raise ValueError(
                f"Expected schema={MACRO_TRAJECTORY_SCHEMA}, got {schema!r}"
            )
        if artifact_kind != "macro":
            raise ValueError(
                f"Expected artifact_kind='macro', got {artifact_kind!r}"
            )
        if expected_dataset is not None and dataset != str(
            expected_dataset
        ).upper():
            raise ValueError(
                f"Expected dataset={expected_dataset!r}, got {dataset!r}"
            )
        if expected_sequence is not None and sequence != str(
            expected_sequence
        ):
            raise ValueError(
                f"Expected sequence={expected_sequence!r}, got {sequence!r}"
            )
        if not bool(npz_scalar(data, "macro_only")):
            raise ValueError("Macro artifact must set macro_only=true")
        fps = float(npz_scalar(data, "fps"))
        dt = float(npz_scalar(data, "dt"))
        if not np.isclose(fps, MACRO_FPS, atol=1e-12, rtol=0.0):
            raise ValueError(f"Macro fps must be {MACRO_FPS}, got {fps}")
        if not np.isclose(dt, MACRO_DT, atol=1e-12, rtol=0.0):
            raise ValueError(f"Macro dt must be {MACRO_DT}, got {dt}")

        root_pos = np.asarray(data["root_pos"], dtype=float)
        root_quat = np.asarray(data["root_quat"], dtype=float)
        joint_pos = np.asarray(data["joint_pos"], dtype=float)
        joint_vel = np.asarray(data["joint_vel"], dtype=float)
        frame_count = int(root_pos.shape[0])
        if frame_count <= 0:
            raise ValueError("Macro artifact contains no frames")
        if str(npz_scalar(data, "source_foot_state_contract")) != SOURCE_FOOT_STATE_CONTRACT:
            raise ValueError(f"source_foot_state_contract must be {SOURCE_FOOT_STATE_CONTRACT!r}")
        if require_source_sole_stick_schedule:
            if str(npz_scalar(data, "source_foot_sole_stick_contract")) != SOURCE_SOLE_STICK_SCHEDULE_CONTRACT:
                raise ValueError(f"source_foot_sole_stick_contract must be {SOURCE_SOLE_STICK_SCHEDULE_CONTRACT!r}")
            for side in ("l", "r"):
                validate_sole_stick_episode_tracks(data[f"source_{side}_foot_sole_stick_active"], data[f"source_{side}_foot_sole_stick_episode_id"], frame_count, side=side)
        if dataset == "LAFAN1":
            if str(npz_scalar(data, "lafan1_arm_tracking_contract")) != LAFAN1_ARM_TRACKING_CONTRACT:
                raise ValueError(f"LAFAN1 arm tracking contract must be {LAFAN1_ARM_TRACKING_CONTRACT!r}")
            if str(npz_scalar(data, "lafan1_hard_contact_point_contract")) != LAFAN1_HARD_CONTACT_POINT_CONTRACT:
                raise ValueError(f"LAFAN1 hard-contact contract must be {LAFAN1_HARD_CONTACT_POINT_CONTRACT!r}")
            if not np.array_equal(np.asarray(data["g1_official_toe_point_local_m"], dtype=float), np.asarray(G1_OFFICIAL_TOE_POINT_LOCAL_M, dtype=float)):
                raise ValueError("LAFAN1 hard-contact and metric official-toe points must be identical")
            if str(npz_scalar(data, "wrist_configuration_track")) != "scale_constant":
                raise ValueError("LAFAN1 wrist configuration track must be scale_constant")
            for side in ("L", "R"):
                states = np.asarray(data[f"wrist_configuration_track_state_{side}"], dtype=str).reshape(-1)
                alpha = np.asarray(data[f"wrist_configuration_track_alpha_{side}"], dtype=float).reshape(-1)
                if states.shape != (frame_count,) or alpha.shape != (frame_count,) or np.any(states != "scale") or not np.all(alpha == 0.0):
                    raise ValueError(f"LAFAN1 {side} wrist mode track must be constant scale with zero alpha")
            primary_success_raw = np.asarray(data["stage1_solver_primary_success"])
            solver_success_raw = np.asarray(data["stage1_solver_success"])
            closure_xy = np.asarray(data["stage1_lafan_contact_closure_xy"], dtype=float)
            if primary_success_raw.dtype.kind != "b" or solver_success_raw.dtype.kind != "b" or primary_success_raw.shape != (frame_count,) or solver_success_raw.shape != (frame_count,) or closure_xy.shape != (frame_count, 2) or not np.all(np.isfinite(closure_xy)):
                raise ValueError("LAFAN1 Stage1 solver/analytic-contact-closure tracks are invalid")
            for side in ("l", "r"):
                hard_point = np.asarray(data[f"target_{side}_foot_hard_contact_point"], dtype=float)
                requested_raw = np.asarray(data[f"stage1_{side}_foot_xy_lock_requested"])
                active_raw = np.asarray(data[f"stage1_{side}_foot_xy_lock_active"])
                requested = np.asarray(requested_raw, dtype=bool).reshape(-1)
                active = np.asarray(active_raw, dtype=bool).reshape(-1)
                episode_id = np.asarray(data[f"stage1_{side}_foot_xy_lock_episode_id"], dtype=np.int64).reshape(-1)
                point_mode = np.asarray(data[f"stage1_{side}_foot_xy_lock_point_mode"], dtype=str).reshape(-1)
                target_xy = np.asarray(data[f"stage1_{side}_foot_xy_lock_target_xy"], dtype=float)
                continuity_offset_xy = np.asarray(data[f"stage1_{side}_foot_xy_lock_continuity_offset_xy"], dtype=float)
                target_motion = np.asarray(data[f"stage1_{side}_foot_xy_lock_target_motion_m"], dtype=float).reshape(-1)
                target_error = np.asarray(data[f"stage1_{side}_foot_xy_lock_target_relative_error_m"], dtype=float).reshape(-1)
                source_active = np.asarray(data[f"source_{side}_foot_sole_stick_active"], dtype=bool).reshape(-1)
                if hard_point.shape != (frame_count, 3) or not np.all(np.isfinite(hard_point)) or requested_raw.dtype.kind != "b" or active_raw.dtype.kind != "b" or any(values.shape != (frame_count,) for values in (requested, active, episode_id, point_mode, target_motion, target_error)) or target_xy.shape != (frame_count, 2) or continuity_offset_xy.shape != (frame_count, 2):
                    raise ValueError(f"LAFAN1 {side}-foot hard-contact tracks have invalid shapes or dtypes")
                if not np.array_equal(requested, source_active) or not np.array_equal(active, requested):
                    raise ValueError(f"LAFAN1 {side}-foot source sole-stick, optimizer request, and hard-lock active tracks must agree")
                if np.any(active & (episode_id < 0)) or np.any(~active & (episode_id != -1)) or np.any(active & (point_mode != "official_toe")):
                    raise ValueError(f"LAFAN1 {side}-foot hard-lock episode/mode track is invalid")
                if not np.all(np.isfinite(target_xy[active])) or not np.all(np.isfinite(continuity_offset_xy[active])) or np.any(np.isinf(target_xy)) or np.any(np.isinf(continuity_offset_xy)) or not np.all(np.isfinite(target_motion)) or not np.all(np.isfinite(target_error)) or np.any(target_motion < 0.0) or np.any(target_error < 0.0):
                    raise ValueError(f"LAFAN1 {side}-foot hard-lock targets or residuals are invalid")
        expected_shapes = {
            "root_pos": (root_pos, (frame_count, 3)),
            "root_quat": (root_quat, (frame_count, 4)),
        }
        for key, (array, shape) in expected_shapes.items():
            if array.shape != shape:
                raise ValueError(f"{key} has shape {array.shape}, expected {shape}")
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{key} contains non-finite values")
        if (
            joint_pos.ndim != 2
            or joint_pos.shape[0] != frame_count
            or joint_vel.shape != joint_pos.shape
            or not np.all(np.isfinite(joint_pos))
            or not np.all(np.isfinite(joint_vel))
        ):
            raise ValueError("joint_pos/joint_vel have invalid shape or values")
        pose_track_keys = [
            "target_pelvis_T",
            "target_torso_T",
            "target_l_foot_sole_T",
            "target_r_foot_sole_T",
            "target_l_wrist_T",
            "target_r_wrist_T",
        ]
        if dataset == "LAFAN1":
            pose_track_keys.extend(("target_l_wrist_torso_T", "target_r_wrist_torso_T"))
        for key in pose_track_keys:
            poses = np.asarray(data[key], dtype=float)
            if (
                poses.shape != (frame_count, 4, 4)
                or not np.all(np.isfinite(poses))
                or not np.allclose(
                    poses[:, 3],
                    np.asarray([0.0, 0.0, 0.0, 1.0]),
                    atol=1e-12,
                    rtol=0.0,
                )
                or not np.allclose(
                    np.swapaxes(poses[:, :3, :3], 1, 2)
                    @ poses[:, :3, :3],
                    np.eye(3),
                    atol=1e-8,
                    rtol=0.0,
                )
                or not np.allclose(
                    np.linalg.det(poses[:, :3, :3]),
                    1.0,
                    atol=1e-8,
                    rtol=0.0,
                )
            ):
                raise ValueError(f"{key} must contain finite SE(3) poses")
        if dataset == "LAFAN1":
            torso_poses = np.asarray(data["target_torso_T"], dtype=float)
            for side, side_upper in (("l", "L"), ("r", "R")):
                for landmark in ("shoulder", "elbow", "endpoint"):
                    key = f"target_{side}_arm_{landmark}_torso_pos"
                    points = np.asarray(data[key], dtype=float)
                    if points.shape != (frame_count, 3) or not np.all(np.isfinite(points)):
                        raise ValueError(f"{key} must contain finite torso-relative (T, 3) points")
                wrist_world = np.asarray(data[f"target_{side}_wrist_T"], dtype=float)
                wrist_local = np.asarray(data[f"target_{side}_wrist_torso_T"], dtype=float)
                expected_wrist_local = np.linalg.solve(torso_poses, wrist_world)
                if not np.allclose(wrist_local, expected_wrist_local, atol=1e-10, rtol=0.0):
                    raise ValueError(f"target_{side}_wrist_torso_T is inconsistent with target_torso_T and target_{side}_wrist_T")
                endpoint_to_hand = np.asarray(data[f"wrist_parent_to_hand_mount_{side_upper}"], dtype=float)
                if endpoint_to_hand.shape != (4, 4) or not np.all(np.isfinite(endpoint_to_hand)) or not np.allclose(endpoint_to_hand[3], np.asarray([0.0, 0.0, 0.0, 1.0]), atol=1e-12, rtol=0.0) or not np.allclose(endpoint_to_hand[:3, :3].T @ endpoint_to_hand[:3, :3], np.eye(3), atol=1e-10, rtol=0.0) or not np.isclose(np.linalg.det(endpoint_to_hand[:3, :3]), 1.0, atol=1e-10, rtol=0.0):
                    raise ValueError(f"wrist_parent_to_hand_mount_{side_upper} must be a finite SE(3) transform")
                endpoint_from_wrist = wrist_local @ np.linalg.inv(endpoint_to_hand)
                if not np.allclose(np.asarray(data[f"target_{side}_arm_endpoint_torso_pos"], dtype=float), endpoint_from_wrist[:, :3, 3], atol=1e-10, rtol=0.0):
                    raise ValueError(f"target_{side}_arm_endpoint_torso_pos violates the fixed hand-mount contract")
        for side in ("l", "r"):
            for point_name in ("heel", "toe"):
                key = f"target_{side}_foot_{point_name}_pos"
                points = np.asarray(data[key], dtype=float)
                if (
                    points.shape != (frame_count, 3)
                    or not np.all(np.isfinite(points))
                ):
                    raise ValueError(
                        f"{key} must contain finite (T, 3) points"
                    )
            for task_name, magnitude_name in (
                ("detail", "weight"),
                ("orientation", "scale"),
            ):
                active_key = (
                    f"target_{side}_foot_{task_name}_active"
                )
                magnitude_key = (
                    f"target_{side}_foot_{task_name}_{magnitude_name}"
                )
                active_raw = np.asarray(data[active_key])
                active = np.asarray(
                    active_raw,
                    dtype=bool,
                ).reshape(-1)
                magnitude = np.asarray(
                    data[magnitude_key],
                    dtype=float,
                ).reshape(-1)
                if (
                    active_raw.dtype.kind != "b"
                    or active.shape != (frame_count,)
                    or magnitude.shape != (frame_count,)
                    or not np.all(np.isfinite(magnitude))
                    or np.any(magnitude < 0.0)
                    or not np.array_equal(
                        active,
                        magnitude > 1e-9,
                    )
                ):
                    raise ValueError(
                        f"{side} foot {task_name} target track is invalid"
                    )
            if dataset == "LAFAN1" and np.any(np.asarray(data[f"stage1_{side}_foot_xy_lock_active"], dtype=bool) & np.asarray(data[f"target_{side}_foot_detail_active"], dtype=bool)):
                raise ValueError(f"LAFAN1 {side}-foot hard contact and soft detail tasks cannot be active together")
        collision_modes = np.asarray(
            data["stage1_self_collision_mode"],
            dtype=str,
        ).reshape(-1)
        ground_enforced = np.asarray(
            data["stage1_ground_collision_enforced"],
            dtype=bool,
        ).reshape(-1)
        valid_collision_modes = {"standard"}
        if (
            collision_modes.shape != (frame_count,)
            or ground_enforced.shape != (frame_count,)
            or any(
                mode not in valid_collision_modes
                for mode in collision_modes.tolist()
            )
        ):
            raise ValueError("Stage1 collision-mode tracks are invalid")

        quat_order = str(npz_scalar(data, "quaternion_order")).lower()
        root_quat_order = str(npz_scalar(data, "root_quat_order")).lower()
        if quat_order != "wxyz" or root_quat_order != "wxyz":
            raise ValueError(
                "Macro artifact quaternions must explicitly use wxyz"
            )
        quat_norm = np.linalg.norm(root_quat, axis=1)
        if not np.allclose(quat_norm, 1.0, atol=1e-8, rtol=0.0):
            raise ValueError("root_quat is not unit normalized")

        joint_names = np.asarray(data["joint_names"], dtype=str).reshape(-1)
        if joint_names.shape != (joint_pos.shape[1],):
            raise ValueError(
                "joint_names length does not match joint_pos width"
            )
        robot_nq = int(npz_scalar(data, "robot_nq"))
        if robot_nq != joint_pos.shape[1] + 7:
            raise ValueError(
                f"robot_nq={robot_nq} does not match trajectory width"
            )

        source_count = int(npz_scalar(data, "source_frame_count"))
        source_frame_time = float(npz_scalar(data, "source_frame_time"))
        source_fps = float(npz_scalar(data, "source_fps"))
        retimed_count = int(npz_scalar(data, "retimed_frame_count"))
        window_start = int(npz_scalar(data, "retimed_window_start"))
        window_end = int(npz_scalar(data, "retimed_window_end"))
        retime_indices = np.asarray(
            data["retime_source_indices"],
            dtype=float,
        ).reshape(-1)
        if (
            source_count <= 0
            or not np.isfinite(source_frame_time)
            or source_frame_time <= 0.0
            or not np.isfinite(source_fps)
            or source_fps <= 0.0
            or not np.isclose(
                source_frame_time * source_fps,
                1.0,
                atol=1e-9,
                rtol=0.0,
            )
            or retimed_count <= 0
        ):
            raise ValueError(
                "Source/retimed frame counts are inconsistent"
            )
        expected_retime_indices = retimed_source_indices(
            source_count,
            source_fps,
            MACRO_FPS,
        )
        if (
            retimed_count != expected_retime_indices.shape[0]
            or retime_indices.shape != (retimed_count,)
            or not np.all(np.isfinite(retime_indices))
            or not np.allclose(
                retime_indices,
                expected_retime_indices,
                atol=1e-12,
                rtol=0.0,
            )
        ):
            raise ValueError("retime_source_indices violate the time contract")
        if window_start < 0 or window_end <= window_start or window_end > retimed_count or window_end - window_start != frame_count:
            raise ValueError("Macro artifact retimed window does not match its trajectory length")
        if not allow_partial_window and (window_start != 0 or window_end != retimed_count):
            raise ValueError(
                "Formal Macro artifact must contain the complete retimed sequence"
            )

        source_sha256 = _require_sha256(
            str(npz_scalar(data, "source_sha256")),
            key="source_sha256",
        )
        robot_sha256 = _require_sha256(
            str(npz_scalar(data, "robot_model_sha256")),
            key="robot_model_sha256",
        )
        config_sha256 = _require_sha256(
            str(npz_scalar(data, "retarget_config_sha256")),
            key="retarget_config_sha256",
        )
        if (
            expected_robot_sha256 is not None
            and robot_sha256
            != _require_sha256(
                expected_robot_sha256,
                key="expected_robot_sha256",
            )
        ):
            raise ValueError("Macro artifact robot hash does not match this run")
        if (
            expected_config_sha256 is not None
            and config_sha256
            != _require_sha256(
                expected_config_sha256,
                key="expected_config_sha256",
            )
        ):
            raise ValueError(
                "Macro artifact retarget config hash does not match this run"
            )
        source_path = Path(str(npz_scalar(data, "source_path"))).resolve()
        robot_path = Path(str(npz_scalar(data, "robot_model_path"))).resolve()
        if verify_source_and_robot_files:
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Saved LAFAN1 source does not exist: {source_path}"
                )
            if not robot_path.is_file():
                raise FileNotFoundError(
                    f"Saved robot model does not exist: {robot_path}"
                )
            if sha256_file(source_path) != source_sha256:
                raise ValueError(
                    "Saved LAFAN1 source hash does not match source_path"
                )
            if sha256_file(robot_path) != robot_sha256:
                raise ValueError(
                    "Saved robot model hash does not match robot_model_path"
                )

        solver_world = np.asarray(
            data["solver_world_from_source"],
            dtype=float,
        )
        serialized_world = np.asarray(
            data["world_canonical_heading_transform"],
            dtype=float,
        )
        if (
            solver_world.shape != (4, 4)
            or serialized_world.shape != (4, 4)
            or not np.all(np.isfinite(solver_world))
            or not np.all(np.isfinite(serialized_world))
        ):
            raise ValueError("World transforms must be finite 4x4 matrices")
        for key, transform in (
            ("solver_world_from_source", solver_world),
            ("world_canonical_heading_transform", serialized_world),
        ):
            if (
                not np.allclose(
                    transform[3],
                    np.asarray([0.0, 0.0, 0.0, 1.0]),
                    atol=1e-12,
                    rtol=0.0,
                )
                or not np.allclose(
                    transform[:3, :3].T @ transform[:3, :3],
                    np.eye(3),
                    atol=1e-10,
                    rtol=0.0,
                )
                or not np.isclose(
                    np.linalg.det(transform[:3, :3]),
                    1.0,
                    atol=1e-10,
                    rtol=0.0,
                )
            ):
                raise ValueError(f"{key} is not a rigid SE(3) transform")
        if (
            str(npz_scalar(data, "world_frame_contract"))
            != MACRO_WORLD_FRAME_CONTRACT
        ):
            raise ValueError(
                "Macro artifact uses an unsupported world-frame contract"
            )
        expected_serialized = solver_world.copy()
        expected_serialized[2, 3] += float(
            npz_scalar(data, "world_z_shift_applied")
        )
        if not np.allclose(
            serialized_world,
            expected_serialized,
            atol=1e-12,
            rtol=0.0,
        ):
            raise ValueError(
                "Serialized world does not equal solver world plus z shift"
            )
        if not bool(npz_scalar(data, "ground_zero_applied")):
            raise ValueError("Formal Macro artifact must be ground-zeroed")
        if (
            "foot_floor_z" not in data
            or not np.isclose(
                float(npz_scalar(data, "foot_floor_z")),
                0.0,
                atol=1e-12,
                rtol=0.0,
            )
        ):
            raise ValueError("Serialized Macro ground must be z=0")

        finger_indices = np.asarray(
            data["finger_joint_indices"],
            dtype=np.int64,
        ).reshape(-1)
        finger_names = np.asarray(
            data["finger_joint_names"],
            dtype=str,
        ).reshape(-1)
        finger_neutral = np.asarray(
            data["finger_neutral_joint_pos"],
            dtype=float,
        ).reshape(-1)
        if (
            finger_indices.size <= 0
            or finger_names.shape != finger_indices.shape
            or finger_neutral.shape != finger_indices.shape
            or np.any(finger_indices < 0)
            or np.any(finger_indices >= joint_pos.shape[1])
            or np.unique(finger_indices).size != finger_indices.size
            or not np.array_equal(
                joint_names[finger_indices],
                finger_names,
            )
        ):
            raise ValueError("Finger neutral contract has invalid indices")
        actual_finger_deviation = float(
            np.max(
                np.abs(
                    joint_pos[:, finger_indices]
                    - finger_neutral[None, :]
                )
            )
        )
        saved_finger_deviation = float(
            npz_scalar(data, "finger_max_neutral_deviation")
        )
        if (
            actual_finger_deviation > 1e-12
            or not np.isclose(
                saved_finger_deviation,
                actual_finger_deviation,
                atol=1e-12,
                rtol=0.0,
            )
        ):
            raise ValueError(
                "Finger joints do not remain at their saved neutral pose"
            )

        scene_mode = str(npz_scalar(data, "scene_mode"))
        object_count = int(npz_scalar(data, "scene_object_count"))
        if dataset == "LAFAN1" and (
            scene_mode != "robot_only"
            or object_count != 0
            or str(npz_scalar(data, "finger_source")) != "none"
            or str(npz_scalar(data, "contact_preservation_applicability"))
            != "not_applicable"
            or not bool(npz_scalar(data, "upper_body_collision_enforced"))
            or bool(npz_scalar(data, "dynamics_enforced"))
        ):
            raise ValueError("LAFAN1 Macro scene/finger semantics are invalid")

        return {
            "path": str(artifact_path.resolve()),
            "schema": schema,
            "dataset": dataset,
            "sequence": sequence,
            "frame_count": frame_count,
            "retimed_frame_count": retimed_count,
            "retimed_window_start": window_start,
            "retimed_window_end": window_end,
            "source_frame_count": source_count,
            "source_path": str(source_path),
            "fps": fps,
            "source_sha256": source_sha256,
            "robot_path": str(robot_path),
            "robot_sha256": robot_sha256,
            "config_sha256": config_sha256,
            "robot_key": str(npz_scalar(data, "robot_key")),
            "finger_max_neutral_deviation": actual_finger_deviation,
        }
