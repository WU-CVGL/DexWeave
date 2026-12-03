from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from geometry.foot_geometry import G1_OFFICIAL_TOE_POINT_LOCAL_M, LAFAN1_HARD_CONTACT_POINT_CONTRACT
from motion.foot_state_utils import SOURCE_FOOT_STATE_CONTRACT, SOURCE_SOLE_STICK_SCHEDULE_CONTRACT
from utils.macro_artifact import LAFAN1_ARM_TRACKING_CONTRACT, sha256_file, validate_macro_artifact
from utils.trajectory_io import build_trajectory_payload, save_trajectory_npz


class _FakeModel:
    nq = 9
    njoints = 3
    names = ("universe", "finger_thumb", "hip")
    joints = (
        SimpleNamespace(nq=7, idx_q=0),
        SimpleNamespace(nq=1, idx_q=7),
        SimpleNamespace(nq=1, idx_q=8),
    )


def _trajectory(frame_count: int = 5) -> np.ndarray:
    trajectory = np.zeros((frame_count, _FakeModel.nq), dtype=float)
    trajectory[:, 3:7] = np.asarray([0.0, 0.0, 0.0, 1.0])
    trajectory[:, 7] = 0.25
    trajectory[:, 8] = np.linspace(0.0, 0.4, frame_count)
    return trajectory


class MacroArtifactTest(unittest.TestCase):
    def test_decouple_world_contract_rejects_refine_or_missing_stage(self):
        from main_pipeline import STAGE12_WORLD_FRAME_CONTRACT, _load_decouple_world_contract

        payload = {
            "artifact_stage": np.asarray("decouple"), "world_frame_contract": np.asarray(STAGE12_WORLD_FRAME_CONTRACT),
            "source_seq_name": np.asarray("sequence"), "source_motion_sha256": np.asarray("a" * 64),
            "robot_key": np.asarray("g1"), "robot_model_sha256": np.asarray("b" * 64), "source_dataset": np.asarray("HUMOTO"),
            "source_fps": np.asarray(50.), "fps": np.asarray(50.), "dt": np.asarray(0.02), "resample_ratio": np.asarray(1.),
            "retimed_frame_count": np.asarray(3), "retimed_window_start": np.asarray(0), "retimed_window_end": np.asarray(3),
            "retime_source_indices": np.arange(3, dtype=float), "solver_world_from_source": np.eye(4),
            "world_canonical_heading_applied": np.asarray(False), "world_canonical_heading_yaw_deg": np.asarray(0.),
            "world_canonical_heading_transform": np.eye(4), "world_canonical_heading_pivot": np.zeros(3), "world_z_shift_applied": np.asarray(0.),
            "scene_scaled_requested": np.asarray(False), "scene_scaled_effective": np.asarray(False), "scene_scaling_policy": np.asarray("disabled"),
            "hand_position_track_policy": np.asarray("contact_aware"), "body_scaler_applied": np.asarray(True),
            "source_foot_state_contract": np.asarray(SOURCE_FOOT_STATE_CONTRACT), "source_foot_sole_stick_contract": np.asarray(SOURCE_SOLE_STICK_SCHEDULE_CONTRACT),
        }
        for side in ("l", "r"):
            payload[f"source_{side}_foot_sole_stick_active"] = np.zeros(3, dtype=bool)
            payload[f"source_{side}_foot_sole_stick_episode_id"] = np.full(3, -1, dtype=int)
        kwargs = dict(source_seq_name="sequence", source_motion_sha256="a" * 64, robot_key="g1", robot_model_sha256="b" * 64, source_fps=50., full_retimed_frame_count=3, retime_source_indices_full=np.arange(3, dtype=float), source_dataset="HUMOTO", scene_scaled_effective=False, scene_scaled_requested=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.npz"
            np.savez(path, **payload)
            self.assertEqual(_load_decouple_world_contract(str(path), **kwargs)["fps"], 50.)
            payload["artifact_stage"] = np.asarray("refine")
            np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, "artifact_stage must be 'decouple'"):
                _load_decouple_world_contract(str(path), **kwargs)
            del payload["artifact_stage"]
            np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, "missing.*artifact_stage"):
                _load_decouple_world_contract(str(path), **kwargs)

    def test_saved_macro_uses_wxyz_and_validates_full_contract(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            source_path = temp_path / "walk1_subject1.bvh"
            robot_path = temp_path / "robot.urdf"
            artifact_path = temp_path / "walk1_subject1_refine.npz"
            source_path.write_bytes(b"source")
            robot_path.write_bytes(b"robot")

            solver_world = np.eye(4, dtype=float)
            solver_world[:3, 3] = np.asarray([1.0, 2.0, 3.0])
            serialized_world = solver_world.copy()
            serialized_world[2, 3] -= 0.1
            target_poses = np.tile(np.eye(4), (5, 1, 1))
            extras = {
                "artifact_stage": np.asarray("refine"),
                "schema": np.asarray("macro_trajectory_v1"),
                "artifact_kind": np.asarray("macro"),
                "dt": np.asarray(0.02),
                "source_dataset": np.asarray("LAFAN1"),
                "source_seq_name": np.asarray("walk1_subject1"),
                "source_path": np.asarray(str(source_path.resolve())),
                "source_sha256": np.asarray(sha256_file(source_path)),
                "source_frame_time": np.asarray(0.04),
                "source_fps": np.asarray(25.0),
                "source_frame_count": np.asarray(3),
                "source_foot_state_contract": np.asarray(SOURCE_FOOT_STATE_CONTRACT),
                "source_foot_sole_stick_contract": np.asarray(SOURCE_SOLE_STICK_SCHEDULE_CONTRACT),
                "source_l_foot_sole_stick_active": np.asarray([True, True, False, True, True]),
                "source_l_foot_sole_stick_episode_id": np.asarray([0, 0, -1, 1, 1]),
                "source_r_foot_sole_stick_active": np.asarray([False, True, True, True, False]),
                "source_r_foot_sole_stick_episode_id": np.asarray([-1, 0, 0, 0, -1]),
                "retime_source_indices": np.asarray(
                    [0.0, 0.5, 1.0, 1.5, 2.0]
                ),
                "retimed_frame_count": np.asarray(5),
                "retimed_window_start": np.asarray(0),
                "retimed_window_end": np.asarray(5),
                "robot_model_path": np.asarray(str(robot_path.resolve())),
                "robot_model_sha256": np.asarray(sha256_file(robot_path)),
                "robot_key": np.asarray("g1"),
                "robot_nq": np.asarray(_FakeModel.nq),
                "retarget_config_sha256": np.asarray("c" * 64),
                "macro_only": np.asarray(True),
                "wrist_source": np.asarray(
                    "bvh_LeftHand_RightHand_rigid_pose"
                ),
                "lafan1_arm_tracking_contract": np.asarray(LAFAN1_ARM_TRACKING_CONTRACT),
                "finger_source": np.asarray("none"),
                "wrist_configuration_track": np.asarray("scale_constant"),
                "wrist_configuration_track_state_L": np.full((5,), "scale", dtype="<U5"),
                "wrist_configuration_track_state_R": np.full((5,), "scale", dtype="<U5"),
                "wrist_configuration_track_alpha_L": np.zeros((5,), dtype=float),
                "wrist_configuration_track_alpha_R": np.zeros((5,), dtype=float),
                "scene_mode": np.asarray("robot_only"),
                "scene_object_count": np.asarray(0),
                "contact_preservation_applicability": np.asarray(
                    "not_applicable"
                ),
                "upper_body_collision_enforced": np.asarray(True),
                "dynamics_enforced": np.asarray(False),
                "stage1_self_collision_mode": np.full(
                    (5,),
                    "standard",
                ),
                "stage1_ground_collision_enforced": np.ones(
                    (5,),
                    dtype=bool,
                ),
                "lafan1_hard_contact_point_contract": np.asarray(LAFAN1_HARD_CONTACT_POINT_CONTRACT),
                "g1_official_toe_point_local_m": np.asarray(G1_OFFICIAL_TOE_POINT_LOCAL_M, dtype=float),
                "target_l_foot_hard_contact_point": np.zeros((5, 3), dtype=float),
                "target_r_foot_hard_contact_point": np.zeros((5, 3), dtype=float),
                "stage1_solver_primary_success": np.ones((5,), dtype=bool),
                "stage1_solver_success": np.ones((5,), dtype=bool),
                "stage1_lafan_contact_closure_xy": np.zeros((5, 2), dtype=float),
                "target_pelvis_T": target_poses,
                "target_torso_T": target_poses,
                "target_l_foot_sole_T": target_poses,
                "target_r_foot_sole_T": target_poses,
                "target_l_foot_heel_pos": np.zeros((5, 3)),
                "target_r_foot_heel_pos": np.zeros((5, 3)),
                "target_l_foot_toe_pos": np.zeros((5, 3)),
                "target_r_foot_toe_pos": np.zeros((5, 3)),
                "target_l_foot_detail_active": np.ones(
                    (5,),
                    dtype=bool,
                ),
                "target_r_foot_detail_active": np.ones(
                    (5,),
                    dtype=bool,
                ),
                "target_l_foot_detail_weight": np.ones((5,)),
                "target_r_foot_detail_weight": np.ones((5,)),
                "target_l_foot_orientation_active": np.ones(
                    (5,),
                    dtype=bool,
                ),
                "target_r_foot_orientation_active": np.ones(
                    (5,),
                    dtype=bool,
                ),
                "target_l_foot_orientation_scale": np.ones((5,)),
                "target_r_foot_orientation_scale": np.ones((5,)),
                "target_l_wrist_T": target_poses,
                "target_r_wrist_T": target_poses,
                "target_l_arm_shoulder_torso_pos": np.zeros((5, 3)),
                "target_r_arm_shoulder_torso_pos": np.zeros((5, 3)),
                "target_l_arm_elbow_torso_pos": np.zeros((5, 3)),
                "target_r_arm_elbow_torso_pos": np.zeros((5, 3)),
                "target_l_arm_endpoint_torso_pos": np.zeros((5, 3)),
                "target_r_arm_endpoint_torso_pos": np.zeros((5, 3)),
                "target_l_wrist_torso_T": target_poses,
                "target_r_wrist_torso_T": target_poses,
                "wrist_parent_to_hand_mount_L": np.eye(4),
                "wrist_parent_to_hand_mount_R": np.eye(4),
                "solver_world_from_source": solver_world,
                "world_canonical_heading_transform": serialized_world,
                "world_frame_contract": np.asarray("solver_world_v1"),
                "world_z_shift_applied": np.asarray(-0.1),
                "ground_zero_applied": np.asarray(True),
                "foot_floor_z": np.asarray(0.0),
                "finger_joint_names": np.asarray(["finger_thumb"]),
                "finger_joint_indices": np.asarray([0]),
                "finger_neutral_joint_pos": np.asarray([0.25]),
                "finger_max_neutral_deviation": np.asarray(0.0),
            }
            for side, active, episode in (("l", np.asarray([True, True, False, True, True]), np.asarray([0, 0, -1, 1, 1])), ("r", np.asarray([False, True, True, True, False]), np.asarray([-1, 0, 0, 0, -1]))):
                extras[f"stage1_{side}_foot_xy_lock_requested"] = active.copy()
                extras[f"stage1_{side}_foot_xy_lock_active"] = active.copy()
                extras[f"stage1_{side}_foot_xy_lock_episode_id"] = episode.copy()
                extras[f"stage1_{side}_foot_xy_lock_point_mode"] = np.where(active, "official_toe", "none")
                extras[f"stage1_{side}_foot_xy_lock_target_xy"] = np.where(active[:, None], np.zeros((5, 2), dtype=float), np.nan)
                extras[f"stage1_{side}_foot_xy_lock_continuity_offset_xy"] = np.where(active[:, None], np.zeros((5, 2), dtype=float), np.nan)
                extras[f"stage1_{side}_foot_xy_lock_target_motion_m"] = np.zeros((5,), dtype=float)
                extras[f"stage1_{side}_foot_xy_lock_target_relative_error_m"] = np.zeros((5,), dtype=float)
                extras[f"target_{side}_foot_detail_active"] = ~active
                extras[f"target_{side}_foot_detail_weight"] = (~active).astype(float)
            save_trajectory_npz(
                str(artifact_path),
                _trajectory(),
                _FakeModel(),
                50.0,
                extras=extras,
            )

            report = validate_macro_artifact(
                artifact_path,
                expected_dataset="LAFAN1",
                expected_sequence="walk1_subject1",
                expected_robot_sha256=sha256_file(robot_path),
                expected_config_sha256="c" * 64,
            )
            inconsistent_path = temp_path / "walk1_subject1_macro_inconsistent_arm_target.npz"
            inconsistent_extras = {key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value for key, value in extras.items()}
            inconsistent_extras["target_l_wrist_torso_T"][0, 0, 3] = 0.01
            save_trajectory_npz(str(inconsistent_path), _trajectory(), _FakeModel(), 50.0, extras=inconsistent_extras)
            with self.assertRaisesRegex(ValueError, "target_l_wrist_torso_T is inconsistent"):
                validate_macro_artifact(inconsistent_path)
            overlapping_foot_ownership_path = temp_path / "walk1_subject1_macro_overlapping_foot_ownership.npz"
            overlapping_foot_ownership_extras = {key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value for key, value in extras.items()}
            overlapping_foot_ownership_extras["target_l_foot_detail_active"][0] = True
            overlapping_foot_ownership_extras["target_l_foot_detail_weight"][0] = 1.0
            save_trajectory_npz(str(overlapping_foot_ownership_path), _trajectory(), _FakeModel(), 50.0, extras=overlapping_foot_ownership_extras)
            with self.assertRaisesRegex(ValueError, "hard contact and soft detail tasks cannot be active together"):
                validate_macro_artifact(overlapping_foot_ownership_path)
            folded_path = temp_path / "walk1_subject1_macro_folded_mode.npz"
            folded_extras = {key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value for key, value in extras.items()}
            folded_extras["stage1_self_collision_mode"][2] = "folded"
            save_trajectory_npz(str(folded_path), _trajectory(), _FakeModel(), 50.0, extras=folded_extras)
            with self.assertRaisesRegex(ValueError, "collision-mode tracks"):
                validate_macro_artifact(folded_path)
            partial_path = temp_path / "walk1_subject1_macro_partial.npz"
            partial_extras = {
                key: (
                    np.asarray(value)[1:4].copy()
                    if isinstance(value, np.ndarray)
                    and np.asarray(value).ndim >= 1
                    and np.asarray(value).shape[0] == 5
                    and key != "retime_source_indices"
                    else value
                )
                for key, value in extras.items()
            }
            partial_extras["retimed_window_start"] = np.asarray(1)
            partial_extras["retimed_window_end"] = np.asarray(4)
            save_trajectory_npz(str(partial_path), _trajectory()[1:4], _FakeModel(), 50.0, extras=partial_extras)
            with self.assertRaisesRegex(ValueError, "complete retimed sequence"):
                validate_macro_artifact(partial_path)
            partial_report = validate_macro_artifact(partial_path, allow_partial_window=True)
            with np.load(artifact_path, allow_pickle=True) as data:
                self.assertEqual(str(data["root_quat_order"]), "wxyz")
                self.assertEqual(str(data["quaternion_order"]), "wxyz")
                self.assertTrue(
                    np.array_equal(
                        data["root_quat"][0],
                        np.asarray([1.0, 0.0, 0.0, 0.0]),
                    )
                )

        self.assertEqual(report["frame_count"], 5)
        self.assertEqual(report["finger_max_neutral_deviation"], 0.0)
        self.assertEqual(partial_report["frame_count"], 3)
        self.assertEqual(partial_report["retimed_frame_count"], 5)
        self.assertEqual(partial_report["retimed_window_start"], 1)
        self.assertEqual(partial_report["retimed_window_end"], 4)

    def test_object_quaternions_convert_once_at_save_boundary(self):
        identity_xyzw = np.asarray([0.0, 0.0, 0.0, 1.0])
        payload = build_trajectory_payload(
            _trajectory(),
            _FakeModel(),
            50.0,
            extras={
                "object_quat": np.tile(identity_xyzw, (5, 1)),
                "object_quat_order": np.asarray("xyzw"),
                "scene_object_quat": np.tile(
                    identity_xyzw,
                    (1, 5, 1),
                ),
                "scene_object_quat_order": np.asarray("xyzw"),
            },
        )
        expected = np.asarray([1.0, 0.0, 0.0, 0.0])
        self.assertTrue(np.array_equal(payload["object_quat"][0], expected))
        self.assertTrue(
            np.array_equal(payload["scene_object_quat"][0, 0], expected)
        )
        self.assertEqual(str(payload["object_quat_order"]), "wxyz")
        self.assertEqual(str(payload["scene_object_quat_order"]), "wxyz")


if __name__ == "__main__":
    unittest.main()
