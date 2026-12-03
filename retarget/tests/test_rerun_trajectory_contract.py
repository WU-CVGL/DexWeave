from __future__ import annotations

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pinocchio as pin
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF, load_robot_semantics
from motion.reference_targets import _infer_neutral_hand_semantic_basis_local
from retargeting.hand_retargeting import HandRetargeter

from utils.rerun_visualizer import RerunVisualizer, _align_saved_meta_to_view, _validate_authored_trajectory_meta, _load_rerun_trajectory_array, _load_saved_object_meta, _normalize_scene_object_meta, _resolve_rerun_robot_urdf
from utils.macro_artifact import sha256_file
from utils.trajectory_io import _extract_joint_names, load_trajectory_for_model


ROBOT_URDF = Path(DEFAULT_G1_DEXTEROUS_URDF)


class RerunTrajectoryContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = pin.buildModelFromUrdf(str(ROBOT_URDF), pin.JointModelFreeFlyer())

    def test_authored_timeline_stays_aligned_in_partial_replay(self):
        frame_count = 4
        meta = {"full_frame_count": np.asarray(frame_count), "fps": np.asarray(50.), "dt": np.asarray(.02), "authored_frame_mask": np.asarray([True, True, False, False]), "authored_phase": np.asarray(["stand", "grasp", "source", "source"]), "scene_object_pos": np.arange(12, dtype=float).reshape(1, frame_count, 3)}
        _validate_authored_trajectory_meta(meta, frame_count)
        view = _align_saved_meta_to_view(meta, source_total_frames=frame_count, source_frame_start=0, view_start=1, view_end=3, label="authored")
        np.testing.assert_array_equal(view["authored_frame_mask"], [True, False])
        np.testing.assert_array_equal(view["authored_phase"], ["grasp", "source"])
        np.testing.assert_array_equal(view["scene_object_pos"], meta["scene_object_pos"][:, 1:3])
        for key, invalid in (("fps", 0.), ("dt", .04), ("full_frame_count", 3), ("authored_frame_mask", [True]), ("authored_phase", ["stand"]), ("scene_object_pos", np.zeros((1, 3, 3))), ("retime_source_indices", np.arange(frame_count))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _validate_authored_trajectory_meta({**meta, key: np.asarray(invalid)}, frame_count)

    def test_authored_timeline_is_loaded_from_opt(self):
        expected = {"artifact_kind": np.asarray("authored_pickup_prefix_opt_v1"), "authored_frame_mask": np.asarray([True, False]), "authored_phase": np.asarray(["stand", "source"])}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "authored.npz"
            np.savez(path, **expected)
            loaded = _load_saved_object_meta(str(path))
        for key, value in expected.items():
            np.testing.assert_array_equal(loaded[key], value)

    def test_structured_trajectory_is_mapped_by_joint_name(self):
        model_names = _extract_joint_names(self.model)
        trajectory = np.repeat(pin.neutral(self.model)[None], 2, axis=0)
        trajectory[:, :3] = np.asarray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        trajectory[:, 7:] = np.arange(trajectory.shape[0] * model_names.size, dtype=float).reshape(trajectory.shape[0], model_names.size) / 100.0
        saved_names = model_names[::-1]
        saved_joint_pos = trajectory[:, 7:][:, ::-1]
        saved_root_quat_wxyz = trajectory[:, [6, 3, 4, 5]]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "trajectory.npz"
            np.savez(path, root_pos=trajectory[:, :3], root_quat=saved_root_quat_wxyz, root_quat_order=np.asarray("wxyz"), joint_pos=saved_joint_pos, joint_names=saved_names)
            loaded = _load_rerun_trajectory_array(str(path), self.model)
            loaded_shared = load_trajectory_for_model(str(path), self.model)
        np.testing.assert_allclose(loaded, trajectory, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(loaded_shared, trajectory, atol=0.0, rtol=0.0)

    def test_structured_trajectory_requires_joint_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "trajectory.npz"
            np.savez(path, root_pos=np.zeros((1, 3)), root_quat=np.asarray([[1.0, 0.0, 0.0, 0.0]]), root_quat_order=np.asarray("wxyz"), joint_pos=np.zeros((1, self.model.nq - 7)))
            with self.assertRaisesRegex(KeyError, "joint_names"):
                _load_rerun_trajectory_array(str(path), self.model)

    def test_viewer_rejects_raw_npy_configuration_arrays(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "refine.npy"
            np.save(path, pin.neutral(self.model)[None])
            with self.assertRaisesRegex(ValueError, "structured .npz"):
                _load_rerun_trajectory_array(str(path), self.model)

    def test_robot_model_hash_must_match_even_for_explicit_urdf(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trajectory_path = Path(temp_dir) / "trajectory.npz"
            np.savez(trajectory_path, source_dataset=np.asarray("HUMOTO"), robot_model_sha256=np.asarray("0" * 64))
            with self.assertRaisesRegex(ValueError, "does not match"):
                _resolve_rerun_robot_urdf(str(ROBOT_URDF), data_root=temp_dir, seq_name="unused", traj_override=str(trajectory_path), trajectory_kind="opt")

    def test_matching_robot_model_hash_is_accepted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trajectory_path = Path(temp_dir) / "trajectory.npz"
            np.savez(trajectory_path, source_dataset=np.asarray("HUMOTO"), robot_model_sha256=np.asarray(sha256_file(ROBOT_URDF)))
            resolved = _resolve_rerun_robot_urdf(str(ROBOT_URDF), data_root=temp_dir, seq_name="unused", traj_override=str(trajectory_path), trajectory_kind="opt")
        self.assertEqual(Path(resolved).resolve(), ROBOT_URDF.resolve())

    def test_humoto_final_scene_tracks_preserve_unscaled_object_size(self):
        frame_count, object_count = 2, 3
        demo_scale = np.ones((frame_count, object_count), dtype=float)
        normalized = _normalize_scene_object_meta(
            {
                "object_names": np.asarray(["bowl", "table", "chair"]),
                "object_mesh_paths": np.asarray(["bowl.obj", "table.obj", "chair.obj"]),
                "object_pos": np.zeros((frame_count, object_count, 3), dtype=float),
                "object_quat": np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (frame_count, object_count, 1)),
                "object_scale": np.ones((frame_count, object_count), dtype=float),
                "object_demo_scale": demo_scale,
                "object_active": np.ones((frame_count, object_count), dtype=bool),
            },
            label="HUMOTO Final",
            dataset="HUMOTO",
        )
        np.testing.assert_allclose(normalized["scene_object_demo_scale"], np.swapaxes(demo_scale, 0, 1), atol=0.0, rtol=0.0)

    def test_humoto_saved_scaled_scene_height_contract_is_loaded_from_npz(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trajectory_path = Path(temp_dir) / "trajectory.npz"
            expected = {
                "scene_scaled_requested": np.asarray(True),
                "scene_scaled_effective": np.asarray(True),
                "humoto_source_height_m": np.asarray(1.5592018662049503),
                "humoto_target_robot_height_m": np.asarray(1.32),
                "humoto_scene_scale_source": np.asarray("anatomical_stature_chain_height_ratio"),
                "humoto_scene_scale_anchor": np.asarray([0.0, 0.0, 0.02]),
            }
            np.savez(trajectory_path, source_dataset=np.asarray("HUMOTO"), **expected)
            loaded = _load_saved_object_meta(str(trajectory_path))
        for key, value in expected.items():
            np.testing.assert_array_equal(loaded[key], value)

    def test_rerun_resolves_every_inspire_hand_mesh(self):
        visualizer = object.__new__(RerunVisualizer)
        links = ET.parse(ROBOT_URDF).getroot().findall("link")
        hand_meshes = sorted({ROBOT_URDF.parent / mesh.get("filename") for link in links if link.get("name").startswith(("L_", "R_")) for mesh in link.findall("visual/geometry/mesh")})
        self.assertEqual(len(hand_meshes), 26)
        for hand_mesh in hand_meshes:
            self.assertEqual(Path(visualizer._resolve_robot_mesh(str(hand_mesh))).resolve(), hand_mesh.resolve())

    def test_palm_mounts_use_the_inspire_urdf_transforms(self):
        root = ET.parse(ROBOT_URDF).getroot()
        semantics = load_robot_semantics(str(ROBOT_URDF), model=self.model)
        for side, rpy in (("l", (0., 0., np.pi / 2)), ("r", (np.pi, 0., -np.pi / 2))):
            name = semantics.require_joint(f"{side}_hand_mount_joint")
            origin = root.find(f"joint[@name='{name}']/origin")
            np.testing.assert_allclose(np.fromstring(origin.attrib["xyz"], sep=" "), [.0415, 0., 0.], atol=1e-12, rtol=0.)
            np.testing.assert_allclose(np.fromstring(origin.attrib["rpy"], sep=" "), rpy, atol=1e-9, rtol=0.)

    def test_positive_four_finger_angles_flex_toward_palm(self):
        left = HandRetargeter(str(ROBOT_URDF), "L")
        for side in ("L", "R"):
            hand = left if side == "L" else HandRetargeter(str(ROBOT_URDF), side, ik_backend=left.ik_backend)
            neutral = hand._apply_mimic_from_q(pin.neutral(hand.model))
            data = hand.model.createData()
            pin.framesForwardKinematics(hand.model, data, neutral)
            basis = _infer_neutral_hand_semantic_basis_local(hand.model, data, hand.semantics, side.lower())
            for index, finger in enumerate(("index", "middle", "ring", "pinky"), start=2):
                flexed = neutral.copy()
                flexed[hand.primary_idx[index]] = .35
                flexed = hand._apply_mimic_from_q(flexed)
                flexed_data = hand.model.createData()
                pin.framesForwardKinematics(hand.model, flexed_data, flexed)
                tip_id, offset = hand.tip_ids[finger], hand.tip_local_offsets[finger]
                before = data.oMf[hand.palm_id].inverse().act(data.oMf[tip_id].act(offset))
                after = flexed_data.oMf[hand.palm_id].inverse().act(flexed_data.oMf[tip_id].act(offset))
                delta = basis.T @ (after - before)
                self.assertGreater(delta[0], 0., msg=f"{side} {finger} flexed away from palm")
                self.assertLess(delta[1], 0., msg=f"{side} {finger} did not curl toward palm base")


if __name__ == "__main__":
    unittest.main()
