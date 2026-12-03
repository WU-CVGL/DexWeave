import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from retargeting.upper_body_refinement import _select_final_target_package
from main_pipeline import (
    _apply_world_transform_to_targets,
    _attach_multi_object_contact_payload,
    _position_track_contract,
    _scene_scaling_requested,
    main,
    run,
)
from dataset_loader.humoto_loader import HUMOTO_G1_TARGET_HEIGHT_M, HumotoDataLoader, measure_humoto_subject_height, reconstruct_scene_for_robot


def _poses(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    poses = np.repeat(
        np.eye(4, dtype=float)[None],
        points.shape[0],
        axis=0,
    )
    poses[:, :3, 3] = points
    return poses


class SceneReconstructionTest(unittest.TestCase):
    def test_main_pipeline_scene_scaling_defaults_are_dataset_specific(self):
        self.assertIsNone(inspect.signature(run).parameters["scene_scaled"].default)
        self.assertTrue(_scene_scaling_requested("humoto", None))
        self.assertTrue(_scene_scaling_requested("omomo", None))
        self.assertTrue(_scene_scaling_requested("grab", None))
        self.assertFalse(_scene_scaling_requested("lafan1", None))

    def test_main_pipeline_cli_uses_automatic_defaults(self):
        for dataset in ("humoto", "grab", "omomo", "lafan1"):
            with self.subTest(dataset=dataset), patch("main_pipeline.run") as run_mock:
                main(["--dataset", dataset, "--seq", "sequence"])
                self.assertNotIn("scene_scaled", run_mock.call_args.kwargs)
                self.assertNotIn("hand_position_track_policy", run_mock.call_args.kwargs)

    def test_omomo_optimization_supports_explicit_unscaled_override(self):
        from main_pipeline import _scene_scaling_effective
        self.assertFalse(_scene_scaling_effective("omomo", False))

    def test_position_targets_follow_contact_with_continuous_alpha(self):
        self.assertEqual(_position_track_contract("local_shape", 0.0), ("scaled", 0.0))
        self.assertEqual(_position_track_contract("world_contact", 0.4), ("true", 0.4))
        self.assertEqual(_position_track_contract("local_shape", 0.6), ("scaled", 0.6))
        self.assertEqual(_position_track_contract("world_contact", 2.0), ("true", 1.0))

    def test_humoto_omniretarget_scales_human_and_all_object_positions_about_one_anchor(self):
        frame_count = 2
        anchor_z = 0.02
        pelvis = _poses(np.asarray([[0.2, -0.1, 0.9], [0.3, -0.1, 0.9]]))
        toes = _poses(np.asarray([[0.0, 0.0, anchor_z], [0.1, 0.0, anchor_z]]))
        object_a = _poses(np.asarray([[1.0, 2.0, 0.4], [1.1, 2.0, 0.5]]))
        object_b = _poses(np.asarray([[-0.4, 0.5, 0.8], [-0.2, 0.6, 0.8]]))
        source = {"source_dataset": "HUMOTO", "pelvis_T": pelvis, "l_toe_base_T": toes, "r_toe_base_T": toes, "l_toe_tip_T": toes, "r_toe_tip_T": toes, "scene_object_T": np.stack([object_a, object_b]), "scene_object_scale": np.ones((2, frame_count))}
        result = reconstruct_scene_for_robot(source, source_height_m=1.65, target_robot_height_m=HUMOTO_G1_TARGET_HEIGHT_M)
        scale = HUMOTO_G1_TARGET_HEIGHT_M / 1.65
        np.testing.assert_allclose(result["scene_object_T"][0, :, :3, 3] - result["scene_object_T"][1, :, :3, 3], scale * (object_a[:, :3, 3] - object_b[:, :3, 3]), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(result["pelvis_T"][:, :3, 3] - result["scene_object_T"][0, :, :3, 3], scale * (pelvis[:, :3, 3] - object_a[:, :3, 3]), atol=1e-12, rtol=0.0)
        np.testing.assert_array_equal(result["scene_object_scale"], source["scene_object_scale"])
        np.testing.assert_allclose(result["scene_object_demo_scale"], result["scene_scale"] * source["scene_object_scale"], atol=1e-12, rtol=0.0)
        self.assertEqual(result["scene_demo_object_scale_factor"], result["scene_scale"])
        np.testing.assert_allclose(result["humoto_scene_scale_anchor"], np.asarray([0.0, 0.0, anchor_z]), atol=1e-12, rtol=0.0)

    def test_humoto_explicit_scaled_final_compares_against_scene_reconstructed_targets(self):
        anchor_z = 0.02
        toes = _poses(np.asarray([[0.0, 0.0, anchor_z]]))
        wrist = _poses(np.asarray([[0.4, -0.2, 0.9]]))
        tip = _poses(np.asarray([[0.46, -0.18, 0.92]]))
        source = {"source_dataset": "HUMOTO", "pelvis_T": _poses(np.asarray([[0.0, 0.0, 0.8]])), "l_toe_base_T": toes, "r_toe_base_T": toes, "l_toe_tip_T": toes, "r_toe_tip_T": toes, "l_wrist_T": wrist, "l_tips": {"thumb": tip}, "scene_object_T": _poses(np.asarray([[0.8, 0.1, 0.4]]))[None], "scene_object_scale": np.ones((1, 1))}
        reconstructed = reconstruct_scene_for_robot(source, source_height_m=1.65, target_robot_height_m=HUMOTO_G1_TARGET_HEIGHT_M)
        morphology_candidate = reconstructed["l_wrist_T"][0].copy()
        morphology_candidate[:3, 3] += np.asarray([0.2, 0.0, 0.0])
        targets = {"source_dataset": "HUMOTO", "scene_scaled_effective": True, "l_position_track_mode": "true", "l_position_track_alpha": 1.0, "l_wrist_ref": reconstructed["l_wrist_T"][0], "l_wrist_scaled_ref": morphology_candidate, "l_fingers_tips_true": {"thumb": reconstructed["l_tips"]["thumb"][0]}, "l_fingers_tips_scaled": {"thumb": morphology_candidate}}
        package = _select_final_target_package(targets, "L")
        scale = HUMOTO_G1_TARGET_HEIGHT_M / 1.65
        anchor = np.asarray([0.0, 0.0, anchor_z])
        np.testing.assert_allclose(package["wrist_ref"][:3, 3], anchor + scale * (wrist[0, :3, 3] - anchor), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(package["tips"]["thumb"][:3, 3], anchor + scale * (tip[0, :3, 3] - anchor), atol=1e-12, rtol=0.0)
        self.assertFalse(np.allclose(package["wrist_ref"][:3, 3], morphology_candidate[:3, 3]))

    def test_humoto_stature_measurement_uses_anatomical_chain_not_pose_height(self):
        positions = {"LeftFoot_matrix": 0.0, "RightFoot_matrix": 0.0, "LeftLeg_matrix": 0.4, "RightLeg_matrix": 0.4, "LeftUpLeg_matrix": 0.8, "RightUpLeg_matrix": 0.8, "Pelvis_matrix": 1.0, "Spine_matrix": 1.2, "Spine1_matrix": 1.4, "Spine2_matrix": 1.6, "Neck_matrix": 1.7, "Head_matrix": 1.8, "HeadTop_End_matrix": 2.0}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stature.npz"
            np.savez(path, **{key: _poses(np.asarray([[0.0, 0.0, z], [1.0, 2.0, z]])) for key, z in positions.items()})
            height = measure_humoto_subject_height(str(path), 1.0)
        self.assertAlmostEqual(height, 2.0)

    def test_humoto_loader_preserves_real_scene_scale(self):
        object_pos = np.asarray([[0.4, 0.2, 0.35], [0.5, 0.3, 0.35]])
        tip_pos = object_pos + np.asarray([0.04, -0.03, 0.08])
        foot_pos = np.asarray([[0.0, 0.0, 0.02], [0.1, 0.0, 0.02]])
        with tempfile.TemporaryDirectory() as directory:
            sequence_name = "synthetic"
            sequence_dir = Path(directory) / "sequence_npz" / sequence_name
            sequence_dir.mkdir(parents=True)
            np.savez(
                sequence_dir / f"{sequence_name}.npz",
                dt=np.asarray(1.0 / 30.0),
                Pelvis_matrix=_poses(foot_pos + np.asarray([0.0, 0.0, 0.9])),
                LeftHand_matrix=_poses(tip_pos - np.asarray([0.04, 0.0, 0.0])),
                LeftFoot_matrix=_poses(foot_pos),
                RightFoot_matrix=_poses(foot_pos),
                Object_matrix=_poses(object_pos),
                L_Thumb_matrix=_poses(tip_pos),
                scene_object_matrices=_poses(object_pos)[None],
                scene_object_names=np.asarray(["object"], dtype=object),
            )
            result = HumotoDataLoader(directory).load_sequence(sequence_name)

        self.assertEqual(result["unit_scale"], 1.0)
        np.testing.assert_allclose(result["obj_T"], _poses(object_pos), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(result["scene_object_T"], _poses(object_pos)[None], atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(result["l_tips"]["thumb"], _poses(tip_pos), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(
            result["l_tips"]["thumb"][:, :3, 3] - result["obj_T"][:, :3, 3],
            tip_pos - object_pos,
            atol=1e-12,
            rtol=0.0,
        )
        self.assertNotIn("scene_reconstruction_applied", result)
        self.assertNotIn("scene_scale", result)
        self.assertNotIn("scene_object_demo_scale", result)

    def test_humoto_loader_canonicalizes_object_rotations_to_so3(self):
        frame_count = 2
        poses = _poses(np.asarray([[0.4, 0.2, 0.35], [0.5, 0.3, 0.35]]))
        poses[:, 0, 0] += np.asarray([1.5e-6, -1.5e-6])
        feet = _poses(np.asarray([[0.0, 0.0, 0.02], [0.1, 0.0, 0.02]]))
        with tempfile.TemporaryDirectory() as directory:
            sequence_name = "near_rigid_objects"
            sequence_dir = Path(directory) / "sequence_npz" / sequence_name
            sequence_dir.mkdir(parents=True)
            np.savez(sequence_dir / f"{sequence_name}.npz", fps=np.asarray(30.0), Pelvis_matrix=_poses(np.asarray([[0.0, 0.0, 0.9]] * frame_count)), LeftHand_matrix=_poses(np.asarray([[0.2, 0.0, 0.8]] * frame_count)), LeftFoot_matrix=feet, RightFoot_matrix=feet, Object_matrix=poses, scene_object_matrices=poses[None], scene_object_names=np.asarray(["object"], dtype=object))
            result = HumotoDataLoader(directory).load_sequence(sequence_name)
        for rotations in (result["obj_T"][:, :3, :3], result["scene_object_T"][0, :, :3, :3]):
            np.testing.assert_allclose(np.einsum("tji,tjk->tik", rotations, rotations), np.repeat(np.eye(3)[None], frame_count, axis=0), atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(np.linalg.det(rotations), np.ones(frame_count), atol=1e-12, rtol=0.0)
        np.testing.assert_array_equal(result["obj_T"][:, :3, 3], poses[:, :3, 3])
        np.testing.assert_array_equal(result["scene_object_T"][0, :, :3, 3], poses[:, :3, 3])

    def test_humoto_final_blends_morphology_candidate_without_mutating_source_target(self):
        true_wrist = np.eye(4, dtype=float)
        true_wrist[:3, 3] = np.asarray([1.0, 2.0, 3.0])
        scaled_wrist = true_wrist.copy()
        scaled_wrist[:3, 3] += np.asarray([0.4, -0.2, 0.1])
        true_tip = true_wrist.copy()
        true_tip[:3, 3] += np.asarray([0.05, 0.02, 0.01])
        scaled_tip = true_tip.copy()
        scaled_tip[:3, 3] += scaled_wrist[:3, 3] - true_wrist[:3, 3]
        targets = {
            "source_dataset": "HUMOTO",
            "l_position_track_mode": "scaled",
            "l_position_track_alpha": 0.25,
            "l_wrist_ref": true_wrist.copy(),
            "l_wrist_scaled_ref": scaled_wrist.copy(),
            "l_palm_proxy_ref": true_wrist[:3, 3].copy(),
            "l_palm_proxy_scaled_ref": scaled_wrist[:3, 3].copy(),
            "l_fingers_tips_true": {"thumb": true_tip.copy()},
            "l_fingers_tips_scaled": {"thumb": scaled_tip.copy()},
            "l_fingers_chain_true": {"thumb": {"j1": true_tip.copy()}},
            "l_fingers_chain_scaled": {"thumb": {"j1": scaled_tip.copy()}},
        }
        package = _select_final_target_package(targets, "L")
        expected_tip = 0.75 * scaled_tip[:3, 3] + 0.25 * true_tip[:3, 3]
        np.testing.assert_allclose(package["tips"]["thumb"][:3, 3], expected_tip, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(package["wrist_ref"][:3, 3], 0.75 * scaled_wrist[:3, 3] + 0.25 * true_wrist[:3, 3], atol=1e-12, rtol=0.0)
        np.testing.assert_array_equal(targets["l_fingers_tips_true"]["thumb"], true_tip)
        np.testing.assert_array_equal(targets["l_wrist_ref"], true_wrist)

    def test_omomo_final_uses_wrist_without_synthetic_palm_fingertip_or_joint_shape(self):
        true_pose = np.eye(4, dtype=float)
        true_pose[:3, 3] = np.asarray([0.1, 0.2, 0.3])
        scaled_pose = true_pose.copy()
        scaled_pose[:3, 3] += 1.0
        fingers = ("thumb", "index", "middle", "ring", "pinky")
        targets = {
            "source_dataset": "OMOMO",
            "l_position_track_mode": "true",
            "l_position_track_alpha": 1.0,
            "l_configuration_track_state": "local_shape",
            "l_configuration_track_alpha": 0.0,
            "l_wrist_ref": true_pose.copy(),
            "l_palm_ref": true_pose.copy(),
            "l_wrist_scaled_ref": scaled_pose.copy(),
            "l_palm_proxy_ref": true_pose[:3, 3].copy(),
            "l_palm_proxy_scaled_ref": scaled_pose[:3, 3].copy(),
            "l_fingers_tips_true": {
                finger: true_pose.copy()
                for finger in fingers
            },
            "l_fingers_tips_scaled": {
                finger: scaled_pose.copy()
                for finger in fingers
            },
            "l_fingers_chain_true": {
                finger: {"j1": true_pose.copy()}
                for finger in fingers
            },
            "l_fingers_chain_scaled": {
                finger: {"j1": scaled_pose.copy()}
                for finger in fingers
            },
            "l_hand_shape_joints": {
                finger: {
                    label: true_pose.copy()
                    for label in ("j1", "j2", "j3")
                }
                for finger in fingers
            },
        }
        package = _select_final_target_package(targets, "L")
        self.assertEqual(package["tips"], {})
        self.assertEqual(package["chain"], {})
        self.assertEqual(package["target_mode"], "palm_surface")
        self.assertEqual(package["target_alpha"], 0.0)
        self.assertNotIn("hand_shape_observations", package)
        np.testing.assert_array_equal(package["wrist_ref"], true_pose)
        self.assertIsNone(package["palm_ref"])
        self.assertIsNone(package["palm_pose"])

    def test_omomo_final_does_not_require_joint_center_shape(self):
        pose = np.eye(4, dtype=float)
        targets = {
            "source_dataset": "OMOMO",
            "l_wrist_ref": pose.copy(),
            "l_palm_ref": pose.copy(),
            "l_palm_proxy_ref": pose[:3, 3].copy(),
        }
        package = _select_final_target_package(targets, "L")
        self.assertEqual(package["tips"], {})
        self.assertEqual(package["chain"], {})
        self.assertEqual(package["target_mode"], "palm_surface")

    def test_humoto_morphology_candidate_follows_heading_rigidly(self):
        wrist = np.eye(4, dtype=float)
        wrist[:3, 3] = np.asarray([0.3, -0.2, 0.8])
        tip = wrist.copy()
        tip[:3, 3] += np.asarray([0.05, 0.01, -0.02])
        targets = [{
            "l_wrist_scaled_ref": wrist.copy(),
            "l_palm_proxy_scaled_ref": wrist[:3, 3].copy(),
            "l_foot_hard_contact_point": np.asarray([0.2, 0.1, 0.0], dtype=float),
            "l_fingers_tips_scaled": {"thumb": tip.copy()},
            "l_fingers_chain_scaled": {"thumb": {"j1": tip.copy()}},
        }]
        transform = np.eye(4, dtype=float)
        transform[:3, :3] = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        transform[:3, 3] = np.asarray([0.4, 0.5, -0.1])
        _apply_world_transform_to_targets(targets, transform)
        expected_delta = transform[:3, :3] @ (tip[:3, 3] - wrist[:3, 3])
        np.testing.assert_allclose(targets[0]["l_fingers_tips_scaled"]["thumb"][:3, 3] - targets[0]["l_wrist_scaled_ref"][:3, 3], expected_delta, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(targets[0]["l_foot_hard_contact_point"], transform[:3, :3] @ np.asarray([0.2, 0.1, 0.0]) + transform[:3, 3], atol=1e-12, rtol=0.0)

    def test_demo_geometry_owns_contact_detection_and_saved_surface_targets(self):
        class UnitSphereSDF:
            def __init__(self, *_args, **_kwargs):
                pass

            def update_pose(self, pose):
                np.testing.assert_allclose(pose, np.eye(4))

            def unsigned_surface_query_world(self, points, *, need_nearest=False):
                points = np.asarray(points, dtype=float).reshape(-1, 3)
                norms = np.linalg.norm(points, axis=1)
                nearest = points / np.maximum(norms[:, None], 1e-12)
                unsigned = np.abs(norms - 1.0)
                return (
                    unsigned,
                    nearest if need_nearest else None,
                    None,
                )

        frame_count = 5
        tip_pose = np.eye(4, dtype=float)
        tip_pose[0, 3] = 0.5
        tips = {
            finger: tip_pose.copy()
            for finger in ("thumb", "index", "middle", "ring", "pinky")
        }
        chain = {
            finger: {
                label: tip_pose.copy()
                for label in ("j1", "j2", "j3")
            }
            for finger in ("thumb", "index", "middle", "ring", "pinky")
        }
        targets = [
            {
                "l_fingers_tips_true": tips,
                "r_fingers_tips_true": tips,
                "l_fingers_chain_true": chain,
                "r_fingers_chain_true": chain,
            }
            for _ in range(frame_count)
        ]
        with tempfile.TemporaryDirectory() as directory:
            mesh_path = Path(directory) / "object.obj"
            mesh_path.touch()
            payload = {
                "scene_object_names": np.asarray(["object"], dtype=object),
                "scene_object_mesh_paths": np.asarray(
                    [str(mesh_path)],
                    dtype=object,
                ),
                "scene_object_pos": np.zeros((1, frame_count, 3)),
                "scene_object_quat": np.broadcast_to(
                    np.asarray([0.0, 0.0, 0.0, 1.0]),
                    (1, frame_count, 4),
                ).copy(),
                "scene_object_scale": np.ones((1, frame_count)),
                "scene_object_demo_scale": np.full(
                    (1, frame_count),
                    0.5,
                ),
                "scene_object_active": np.ones(
                    (1, frame_count),
                    dtype=bool,
                ),
                "scene_object_auto_unit_scale": np.zeros(
                    (1,),
                    dtype=bool,
                ),
            }
            with patch(
                "geometry.humoto_object_sdf.ApproxMeshSDF",
                UnitSphereSDF,
            ):
                _attach_multi_object_contact_payload(
                    payload,
                    targets,
                )

        self.assertTrue(
            np.all(np.asarray(payload["contact_truth_left"], dtype=bool))
        )
        np.testing.assert_allclose(
            payload["contact_distance_left"],
            0.0,
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            payload["contact_target_pos_left_world"][..., 0],
            0.5,
            atol=1e-12,
            rtol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
