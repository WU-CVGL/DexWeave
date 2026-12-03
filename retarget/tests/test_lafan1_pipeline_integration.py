from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

from main_pipeline import run
from utils.rerun_visualizer import (
    RerunVisualizer,
    _resolve_rerun_robot_urdf,
    _resolve_rerun_trajectory_path,
)
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF, load_robot_semantics
from utils.macro_artifact import sha256_file, validate_macro_artifact

from test_lafan1_data import _synthetic_lafan1_bvh


ROBOT_URDF = Path(DEFAULT_G1_DEXTEROUS_URDF)


class Lafan1PipelineIntegrationTest(unittest.TestCase):
    def test_relocated_remote_robot_model_resolves_by_saved_hash(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_root = Path(temp_dir)
            sequence = "walk1_subject1"
            trajectory_path = output_root / "interactions_opt" / "g1" / sequence / "refine.npz"
            trajectory_path.parent.mkdir(parents=True)
            np.savez(
                trajectory_path,
                source_dataset=np.asarray("LAFAN1"),
                source_seq_name=np.asarray(sequence),
                robot_model_path=np.asarray(str(Path("/remote/robot") / ROBOT_URDF.name)),
                robot_model_sha256=np.asarray(sha256_file(ROBOT_URDF)),
            )
            resolved = _resolve_rerun_robot_urdf(None, data_root=str(output_root), seq_name=sequence, traj_override=None, trajectory_kind="macro")
            self.assertEqual(Path(resolved).resolve(), ROBOT_URDF.resolve())

    @staticmethod
    def _run_lafan1(temp_path):
        source_root = temp_path / "lafan1"
        output_root = temp_path / "output"
        bvh_dir = source_root / "bvh"
        bvh_dir.mkdir(parents=True)
        (bvh_dir / "walk1_subject1.bvh").write_text(
            _synthetic_lafan1_bvh(),
            encoding="utf-8",
        )

        pipeline_result = run("walk1_subject1", str(source_root), str(ROBOT_URDF), dataset="lafan1", output_root=str(output_root))
        return source_root, output_root, pipeline_result

    def test_full_macro_save_and_rerun_resolution(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            _, output_root, pipeline_result = self._run_lafan1(temp_path)
            self.assertIn("traj_macro", pipeline_result)
            self.assertIn("final_target_diagnostics", pipeline_result)
            trajectory_path = Path(pipeline_result["out_npz"])
            self.assertEqual({path.name for path in trajectory_path.parent.iterdir()}, {"decouple.npz", "refine.npz"})
            with np.load(pipeline_result["decouple_npz"], allow_pickle=True) as decouple:
                np.testing.assert_array_equal(decouple["joint_pos"], pipeline_result["traj_macro"][:, 7:])
                self.assertEqual(decouple["artifact_stage"].item(), "decouple")
                self.assertIn("debug__macro_frame_debug", decouple)
                self.assertNotIn("lafan1_final_solver_unsuccessful_count", decouple)
            artifact = validate_macro_artifact(
                trajectory_path,
                expected_dataset="LAFAN1",
                expected_sequence="walk1_subject1",
            )
            rerun_trajectory_path = _resolve_rerun_trajectory_path(
                str(output_root),
                "walk1_subject1",
                None,
                robot_key="g1",
                trajectory_kind="macro",
            )
            rerun_robot_path = _resolve_rerun_robot_urdf(
                None,
                data_root=str(output_root),
                seq_name="walk1_subject1",
                traj_override=None,
                trajectory_kind="macro",
            )
            with np.load(trajectory_path, allow_pickle=False) as saved:
                self.assertEqual(saved["wrist_configuration_track"].item(), "scale_constant")
                self.assertTrue(bool(saved["upper_body_collision_enforced"]))
                self.assertTrue(bool(saved["lafan1_wrist_only_final_clearance"]))
                self.assertIn("lafan1_final_solver_unsuccessful_count", saved.files)
                self.assertIn("lafan1_final_self_collision_violation_count", saved.files)
                self.assertNotIn("lafan1_macro_clearance_integrated", saved.files)
                self.assertEqual(saved["wrist_axis_map_mode_L"].item(), "lafan1_body_scaler_wrist_yaw_rx90_plus_urdf_fixed_hand_mount")
                self.assertEqual(saved["wrist_axis_map_mode_R"].item(), "lafan1_body_scaler_wrist_yaw_rx90_plus_urdf_fixed_hand_mount")
                robot_model = pin.buildModelFromUrdf(str(ROBOT_URDF), pin.JointModelFreeFlyer())
                robot_data = robot_model.createData()
                robot_neutral = pin.neutral(robot_model)
                pin.forwardKinematics(robot_model, robot_data, robot_neutral)
                pin.updateFramePlacements(robot_model, robot_data)
                semantics = load_robot_semantics(str(ROBOT_URDF), model=robot_model)
                expected_parents = {side: semantics.require_frame(f"{side.lower()}_arm_mount") for side in ("L", "R")}
                expected_mounts = {side: (robot_data.oMf[robot_model.getFrameId(expected_parents[side])].inverse() * robot_data.oMf[robot_model.getFrameId(semantics.require_frame(f"{side.lower()}_hand"))]).homogeneous for side in ("L", "R")}
                for side in ("L", "R"):
                    self.assertTrue(np.all(saved[f"wrist_configuration_track_state_{side}"] == "scale"))
                    self.assertTrue(np.all(saved[f"wrist_configuration_track_alpha_{side}"] == 0.0))
                    self.assertEqual(saved[f"wrist_mount_parent_frame_{side}"].item(), expected_parents[side])
                    np.testing.assert_allclose(saved[f"wrist_parent_to_hand_mount_{side}"], expected_mounts[side], atol=1e-12, rtol=0.0)
                    side_key = side.lower()
                    elbow_id = robot_model.getFrameId(semantics.require_frame(f"{side_key}_elbow"))
                    wrist_parent_id = robot_model.getFrameId(expected_parents[side])
                    expected_forearm_length = float(np.linalg.norm(robot_data.oMf[wrist_parent_id].translation - robot_data.oMf[elbow_id].translation))
                    mount_inverse = np.linalg.inv(expected_mounts[side])
                    for target in pipeline_result["targets_seq"]:
                        wrist_parent_target = np.asarray(target[f"{side_key}_wrist_scaled_ref"], dtype=float) @ mount_inverse
                        actual_forearm_length = float(np.linalg.norm(wrist_parent_target[:3, 3] - np.asarray(target[f"{side_key}_elbow_pos"], dtype=float)))
                        self.assertAlmostEqual(actual_forearm_length, expected_forearm_length, delta=3e-3)
                world_z_shift = float(saved["world_z_shift_applied"])
                for side in ("l", "r"):
                    expected = np.asarray([target[f"{side}_wrist_scaled_ref"] for target in pipeline_result["targets_seq"]], dtype=float)
                    expected[:, 2, 3] += world_z_shift
                    np.testing.assert_allclose(saved[f"target_{side}_wrist_T"], expected, atol=1e-12, rtol=0.0)
                    self.assertTrue(all(target["foot_optimization_contract"] == "support_aware" for target in pipeline_result["targets_seq"]))
                    self.assertTrue(all(target[f"{side}_configuration_track_state"] == "scale" for target in pipeline_result["targets_seq"]))
                    self.assertTrue(all(target[f"{side}_fingers_tips_true"] is None and target[f"{side}_fingers_chain_true"] is None for target in pipeline_result["targets_seq"]))

        self.assertEqual(artifact["frame_count"], 2)
        self.assertEqual(
            Path(rerun_trajectory_path).resolve(),
            trajectory_path.resolve(),
        )
        self.assertEqual(
            Path(rerun_robot_path).resolve(),
            ROBOT_URDF.resolve(),
        )


    def test_rerun_writes_recording(self):
        pytest.importorskip("rerun")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            source_root, output_root, _ = self._run_lafan1(temp_path)
            rerun_rrd_path = temp_path / "walk1_subject1.rrd"
            RerunVisualizer(
                str(ROBOT_URDF),
                str(ROBOT_URDF.parent / "meshes"),
            ).run(
                "walk1_subject1",
                str(output_root),
                None,
                max_frames=2,
                trajectory_kind="macro",
                save_rrd=str(rerun_rrd_path),
                source_root=str(source_root),
            )
            self.assertTrue(rerun_rrd_path.is_file())


if __name__ == "__main__":
    unittest.main()
