import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation as SciRot
import trimesh

from dataset_loader import grab_loader
from retargeting.upper_body_refinement import _select_final_target_package
from main_pipeline import _grab_decoder_asset_contract, _scene_scaling_effective
from utils.rerun_visualizer import (
    RerunVisualizer,
    _normalize_scene_object_meta,
    _resolve_rerun_cli_contract,
)
from motion.trajectory_retime import retime_sequence_data
from utils.trajectory_io import decouple_trajectory_npz_path, trajectory_npz_path


def _pose_sequence(frame_count: int, velocity_mps: float = 0.0) -> np.ndarray:
    times = np.arange(frame_count, dtype=float) / grab_loader.GRAB_SOURCE_FPS
    poses = np.repeat(np.eye(4, dtype=float)[None], frame_count, axis=0)
    poses[:, 0, 3] = velocity_mps * times
    poses[:, :3, :3] = SciRot.from_rotvec(
        np.column_stack((np.zeros(frame_count), np.zeros(frame_count), 0.4 * times))
    ).as_matrix()
    return poses


class GrabLoadingTest(unittest.TestCase):
    def test_direct_120_to_50_retime_preserves_physical_speed(self):
        frame_count = 491
        source = {
            "dt": 1.0 / grab_loader.GRAB_SOURCE_FPS,
            "pelvis_T": _pose_sequence(frame_count, velocity_mps=0.6),
            "obj_T": _pose_sequence(frame_count, velocity_mps=0.2),
            "scene_object_T": _pose_sequence(frame_count, velocity_mps=0.2)[None],
        }

        retimed, source_indices = retime_sequence_data(source, target_fps=50.0)

        self.assertEqual(retimed["pelvis_T"].shape[0], 205)
        np.testing.assert_allclose(source_indices, np.arange(205, dtype=float) * 2.4, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(np.diff(retimed["pelvis_T"][:, 0, 3]) / 0.02, 0.6, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(np.diff(retimed["obj_T"][:, 0, 3]) / 0.02, 0.2, atol=1e-12, rtol=0.0)
        angles = SciRot.from_matrix(retimed["pelvis_T"][:, :3, :3]).as_rotvec()[:, 2]
        np.testing.assert_allclose(np.diff(angles) / 0.02, 0.4, atol=1e-10, rtol=0.0)
        self.assertLessEqual(float(source_indices[-1]), frame_count - 1)
        self.assertLess((frame_count - 1) / 120.0 - (len(source_indices) - 1) / 50.0, 0.02)

    def test_loader_keeps_native_frames_and_explicit_meter_scales(self):
        frame_count = 5
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sequence_dir = root / "sequence_npz" / "s1"
            mesh_dir = root / "tools" / "object_meshes" / "contact_meshes"
            sequence_dir.mkdir(parents=True)
            mesh_dir.mkdir(parents=True)
            (mesh_dir / "mug.ply").write_bytes(b"mesh")
            (mesh_dir / "table.ply").write_bytes(b"mesh")
            params = {
                "transl": np.zeros((frame_count, 3), dtype=float),
                "global_orient": np.zeros((frame_count, 3), dtype=float),
            }
            np.savez(
                sequence_dir / "mug_drink_1.npz",
                framerate=np.asarray(120.0),
                n_frames=np.asarray(frame_count),
                n_comps=np.asarray(24),
                gender=np.asarray("male"),
                sbj_id=np.asarray("s1"),
                obj_name=np.asarray("mug"),
                motion_intent=np.asarray("drink"),
                body=np.asarray({"params": {}}, dtype=object),
                object=np.asarray({"params": params, "object_mesh": "mug"}, dtype=object),
                table=np.asarray({"params": params, "table_mesh": "table"}, dtype=object),
            )
            joint_names = sorted(
                set(grab_loader.BODY_JOINTS.values())
                | {f"{side}_{name}" for side in ("left", "right") for names in grab_loader.FINGER_CHAIN_JOINTS.values() for name in names}
                | {f"{side}_{name}" for side in ("left", "right") for names in grab_loader.FINGER_TIP_JOINTS.values() for name in names}
            )
            joint_map = {name: index for index, name in enumerate(joint_names)}
            joints = np.zeros((frame_count, len(joint_names), 3), dtype=float)
            joints[:, :, 2] = 0.5
            full_pose = np.zeros((frame_count, len(joint_names), 3), dtype=float)
            parents = np.zeros((len(joint_names),), dtype=np.int64)
            fake_assets = (root / "subject.ply", root / "SMPLX_MALE.npz")
            with patch.object(grab_loader, "_resolve_model_path", return_value=root), patch.object(
                grab_loader,
                "_load_smplx_joints",
                return_value=(joints, full_pose, parents, *fake_assets, 1.75),
            ), patch.object(grab_loader, "_joint_index_map", return_value=joint_map):
                sequence_name, sequence = grab_loader.load_sequence(
                    str(root),
                    "s1/mug_drink_1",
                )

        self.assertEqual(sequence_name, "s1/mug_drink_1")
        self.assertEqual(sequence["pelvis_T"].shape[0], frame_count)
        self.assertAlmostEqual(sequence["dt"], 1.0 / 120.0)
        self.assertEqual(sequence["fps"], 120.0)
        self.assertNotIn("target_fps", sequence)
        np.testing.assert_array_equal(sequence["scene_object_auto_unit_scale"], np.zeros(2, dtype=bool))
        np.testing.assert_array_equal(sequence["scene_object_active"], np.ones((2, frame_count), dtype=bool))
        np.testing.assert_allclose(sequence["scene_object_scale"], 1.0)
        self.assertFalse(sequence["object_mesh_auto_unit_scale"])

    def test_grab_scene_scaling_preserves_every_pairwise_object_offset(self):
        frame_count = 3
        anchor_z = 0.02
        object_a = _pose_sequence(frame_count)
        object_b = _pose_sequence(frame_count)
        object_a[:, :3, 3] = np.asarray([[0.4, 0.2, 0.12], [0.5, 0.1, 0.30], [0.6, 0.0, 0.45]])
        object_b[:, :3, 3] = np.asarray([[-0.2, 0.3, 0.02], [-0.1, 0.2, 0.04], [0.0, 0.1, 0.08]])
        pelvis = _pose_sequence(frame_count)
        pelvis[:, 2, 3] = 0.9
        toe = _pose_sequence(frame_count)
        toe[:, 2, 3] = anchor_z
        source = {
            "source_dataset": "GRAB",
            "subject_id": "s1",
            "grab_subject_template_height_m": 1.65,
            "pelvis_T": pelvis,
            "l_toe_base_T": toe,
            "r_toe_base_T": toe,
            "l_toe_tip_T": toe,
            "r_toe_tip_T": toe,
            "obj_T": object_a,
            "obj_scale": np.ones(frame_count),
            "scene_object_T": np.stack([object_a, object_b], axis=0),
            "scene_object_scale": np.ones((2, frame_count)),
        }

        result = grab_loader.reconstruct_scene_for_robot(source, target_robot_height_m=grab_loader.GRAB_G1_TARGET_HEIGHT_M)
        scale = grab_loader.GRAB_G1_TARGET_HEIGHT_M / 1.65

        np.testing.assert_allclose(result["scene_object_T"][0, :, :3, 3] - result["scene_object_T"][1, :, :3, 3], scale * (object_a[:, :3, 3] - object_b[:, :3, 3]), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(result["scene_object_demo_scale"], result["scene_scale"] * source["scene_object_scale"], atol=1e-12, rtol=0.0)
        np.testing.assert_array_equal(result["scene_object_scale"], source["scene_object_scale"])
        self.assertEqual(result["scene_demo_object_scale_factor"], result["scene_scale"])
        np.testing.assert_allclose(result["grab_scene_scale_anchor"], np.asarray([0.0, 0.0, anchor_z]), atol=1e-12, rtol=0.0)

    def test_scene_scaled_policy_includes_humoto_and_excludes_lafan1(self):
        self.assertTrue(_scene_scaling_effective("omomo", True))
        self.assertTrue(_scene_scaling_effective("grab", True))
        self.assertTrue(_scene_scaling_effective("humoto", True))
        self.assertFalse(_scene_scaling_effective("lafan1", True))
        self.assertFalse(_scene_scaling_effective("grab", False))

    def test_sequence_identity_requires_subject_component(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "sequence_npz" / "s1" / "mug_drink_1.npz"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"npz")
            self.assertEqual(
                grab_loader._resolve_sequence_path(root, "s1/mug_drink_1"),
                path,
            )
            with self.assertRaises(ValueError):
                grab_loader._resolve_sequence_path(root, "mug_drink_1")

    def test_decoder_asset_contract_hashes_every_geometry_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            smplx = root / "SMPLX_MALE.npz"
            template = root / "s1.ply"
            obj = root / "mug.ply"
            table = root / "table.ply"
            for index, path in enumerate((smplx, template, obj, table)):
                path.write_bytes(f"asset-{index}".encode("utf-8"))
            contract = _grab_decoder_asset_contract(
                {
                    "smplx_model_path": str(smplx),
                    "subject_template_path": str(template),
                    "scene_object_mesh_paths": np.asarray([obj, table], dtype=object),
                }
            )

        self.assertEqual(len(np.asarray(contract["grab_smplx_model_sha256"]).item()), 64)
        self.assertEqual(len(np.asarray(contract["grab_subject_template_sha256"]).item()), 64)
        self.assertEqual(np.asarray(contract["grab_scene_object_mesh_sha256"]).shape, (2,))

    def test_grab_uses_environment_final_target_blending(self):
        true_pose = np.eye(4, dtype=float)
        scaled_pose = np.eye(4, dtype=float)
        scaled_pose[0, 3] = 1.0
        targets = {
            "source_dataset": "GRAB",
            "l_position_track_mode": "scaled",
            "l_position_track_alpha": 0.25,
            "l_wrist_ref": true_pose,
            "l_wrist_scaled_ref": scaled_pose,
            "l_palm_proxy_ref": true_pose[:3, 3],
            "l_palm_proxy_scaled_ref": scaled_pose[:3, 3],
            "l_fingers_tips_true": {"thumb": true_pose},
            "l_fingers_tips_scaled": {"thumb": scaled_pose},
            "l_fingers_chain_true": {"thumb": {"j1": true_pose}},
            "l_fingers_chain_scaled": {"thumb": {"j1": scaled_pose}},
        }

        package = _select_final_target_package(targets, "L")

        self.assertEqual(package["target_mode"], "scaled")
        np.testing.assert_allclose(package["wrist_ref"][:3, 3], np.asarray([0.75, 0.0, 0.0]))
        np.testing.assert_allclose(package["tips"]["thumb"][:3, 3], np.asarray([0.75, 0.0, 0.0]))

    def test_nested_sequence_identity_uses_fixed_artifact_filenames(self):
        root = "/data/GRAB/optimized_result"
        sequence = "s1/mug_drink_1"
        self.assertEqual(
            trajectory_npz_path(root, sequence, "g1"),
            f"{root}/interactions_opt/g1/s1/mug_drink_1/refine.npz",
        )
        self.assertEqual(decouple_trajectory_npz_path(root, sequence, "g1"), f"{root}/interactions_opt/g1/s1/mug_drink_1/decouple.npz")

    def test_rerun_cli_uses_grab_root_and_nested_identity(self):
        root, kind, path = _resolve_rerun_cli_contract(
            "grab",
            "s1/mug_drink_1",
            root_override="/tmp/grab",
        )
        self.assertEqual(root, "/tmp/grab")
        self.assertEqual(kind, "opt")
        self.assertTrue(path.endswith("/interactions_opt/g1/s1/mug_drink_1/refine.npz"))

    def test_grab_final_tracks_normalize_to_absolute_object_major_scene(self):
        frame_count = 3
        names = np.asarray(["mug", "table"])
        absolute_meshes = np.asarray(["/source/mug.ply", "/source/table.ply"])
        positions = np.arange(frame_count * 2 * 3, dtype=float).reshape(frame_count, 2, 3)
        quaternions = np.zeros((frame_count, 2, 4), dtype=float)
        quaternions[..., 0] = 1.0
        normalized = _normalize_scene_object_meta(
            {
                "object_names": names,
                "object_mesh_paths": np.asarray(["relative/mug.ply", "relative/table.ply"]),
                "object_pos": positions,
                "object_quat": quaternions,
                "object_scale": np.ones((frame_count, 2), dtype=float),
                "object_demo_scale": np.ones((frame_count, 2), dtype=float),
                "object_active": np.ones((frame_count, 2), dtype=bool),
                "quaternion_order": np.asarray("wxyz"),
                "grab_scene_object_mesh_paths": absolute_meshes,
            },
            label="GRAB Final",
            dataset="GRAB",
        )

        np.testing.assert_array_equal(normalized["scene_object_names"], names)
        np.testing.assert_array_equal(normalized["scene_object_mesh_paths"], absolute_meshes)
        np.testing.assert_array_equal(normalized["scene_object_pos"], np.swapaxes(positions, 0, 1))
        np.testing.assert_array_equal(normalized["scene_object_auto_unit_scale"], np.zeros(2, dtype=bool))

    def test_grab_rerun_uploads_every_saved_ply_without_auto_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mesh_paths = []
            for name in ("mug", "table"):
                mesh_path = root / f"{name}.ply"
                trimesh.creation.box(extents=(0.1, 0.1, 0.1)).export(mesh_path)
                mesh_paths.append(str(mesh_path))
            meta = {
                "scene_object_names": np.asarray(["mug", "table"]),
                "scene_object_mesh_paths": np.asarray(mesh_paths),
                "scene_object_auto_unit_scale": np.zeros(2, dtype=bool),
            }
            fake_visualizer = SimpleNamespace(
                scene_object_entries=[],
                object_local_debug=None,
            )
            mesh = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
            with patch("utils.rerun_visualizer._smart_load_mesh", return_value=mesh) as load_mesh, patch("utils.rerun_visualizer.rr") as rerun:
                RerunVisualizer.log_saved_scene_objects_static(
                    fake_visualizer,
                    meta,
                )

        self.assertEqual([entry["name"] for entry in fake_visualizer.scene_object_entries], ["mug", "table"])
        self.assertEqual(rerun.log.call_count, 2)
        self.assertEqual(load_mesh.call_count, 2)
        self.assertTrue(all(call.kwargs["auto_unit_scale"] is False for call in load_mesh.call_args_list))


if __name__ == "__main__":
    unittest.main()
