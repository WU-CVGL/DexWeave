import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import trimesh

from utils.rerun_visualizer import (
    _align_saved_meta_to_view,
    _load_omomo_material_sdf_zero_surface,
    _load_saved_object_meta,
    _normalize_scene_object_meta,
    _rerun_scene_scaled_contract,
    _require_current_omomo_hand_contract,
    _require_current_scene_reconstruction_contract,
    _resolve_rerun_cli_contract,
)
from dataset_loader.omomo_loader import (
    INTERMIMIC_FINGERTIP_CONTRACT,
    INTERMIMIC_HAND_SHAPE_CONTRACT,
    INTERMIMIC_HAND_SOURCE,
)
from motion.scene_reconstruction import GROUP_SIMILARITY_SCALING_CONTRACT
from utils.dataset_paths import OUTPUT_ROOTS


class RerunOmomoObjectMetaTest(unittest.TestCase):
    def test_material_sdf_zero_surface_uses_official_grid_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "captured_objects" / "object.obj"
            sdf_root = root / "rest_object_sdf_256_npy_files"
            source_path.parent.mkdir()
            sdf_root.mkdir()
            source_path.touch()
            grid_path = sdf_root / "object.obj.npy"
            metadata_path = sdf_root / "object.obj.json"
            surface_path = sdf_root / "object.obj.ply"
            grid_path.touch()
            surface_path.touch()
            metadata_path.write_text(
                '{"coord_center":[1.0,2.0,3.0],"coord_min":-2.0,"coord_max":4.0}',
                encoding="utf-8",
            )
            normalized_vertices = np.asarray(
                [
                    [-1.0, -1.0, -1.0],
                    [1.0, -1.0, -1.0],
                    [-1.0, 1.0, 1.0],
                ],
                dtype=float,
            )
            normalized_surface = trimesh.Trimesh(
                vertices=normalized_vertices,
                faces=np.asarray([[0, 1, 2]], dtype=int),
                process=False,
            )
            with mock.patch(
                "utils.rerun_visualizer.np.load",
                return_value=SimpleNamespace(shape=(256, 256, 256)),
            ), mock.patch(
                "utils.rerun_visualizer.trimesh.load",
                return_value=normalized_surface,
            ):
                material_surface = _load_omomo_material_sdf_zero_surface(
                    str(source_path)
                )

        np.testing.assert_allclose(
            material_surface.vertices,
            np.asarray([1.0, 2.0, 3.0])[None, :]
            + 1.0
            + 3.0 * normalized_vertices,
        )
        self.assertEqual(len(material_surface.faces), 1)

    def test_material_sdf_index_surface_uses_centroid_extents_grid_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "captured_objects" / "object.obj"
            sdf_root = root / "rest_object_sdf_256_npy_files"
            source_path.parent.mkdir()
            sdf_root.mkdir()
            source_path.touch()
            (sdf_root / "object.obj.npy").touch()
            (sdf_root / "object.obj.obj").touch()
            (sdf_root / "object.obj.json").write_text(
                '{"centroid":[1.0,2.0,3.0],"extents":[2.0,6.0,4.0],"grid_dim":256}',
                encoding="utf-8",
            )
            index_vertices = np.asarray([[0.0, 0.0, 0.0], [255.0, 0.0, 0.0], [0.0, 255.0, 255.0]], dtype=float)
            index_surface = trimesh.Trimesh(vertices=index_vertices, faces=np.asarray([[0, 1, 2]], dtype=int), process=False)
            with mock.patch("utils.rerun_visualizer.np.load", return_value=SimpleNamespace(shape=(256, 256, 256))), mock.patch("utils.rerun_visualizer.trimesh.load", return_value=index_surface):
                material_surface = _load_omomo_material_sdf_zero_surface(str(source_path))

        np.testing.assert_allclose(material_surface.vertices, np.asarray([[-2.0, -1.0, 0.0], [4.0, -1.0, 0.0], [-2.0, 5.0, 6.0]]), atol=1e-12, rtol=0.0)
        self.assertEqual(len(material_surface.faces), 1)

    def test_main_trajectory_npz_exposes_scaled_scene_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "refine.npz"
            np.savez(
                path,
                source_dataset=np.asarray("OMOMO"),
                omomo_split=np.asarray("train"),
                scene_scaled_requested=np.asarray(True),
                scene_scaled_effective=np.asarray(True),
                scene_reconstruction_contract=np.asarray(GROUP_SIMILARITY_SCALING_CONTRACT),
                scene_scale=np.asarray(0.9),
                object_demo_scale=np.asarray([[0.6]], dtype=float),
            )

            meta = _load_saved_object_meta(str(path))

        self.assertTrue(bool(np.asarray(meta["scene_scaled_requested"]).item()))
        self.assertTrue(bool(np.asarray(meta["scene_scaled_effective"]).item()))
        self.assertEqual(str(np.asarray(meta["scene_reconstruction_contract"]).item()), GROUP_SIMILARITY_SCALING_CONTRACT)
        self.assertAlmostEqual(float(np.asarray(meta["scene_scale"]).item()), 0.9)
        self.assertEqual(
            str(np.asarray(meta["omomo_split"]).item()),
            "train",
        )
        np.testing.assert_array_equal(
            meta["object_demo_scale"],
            np.asarray([[0.6]], dtype=float),
        )

    def test_rerun_cli_constructs_refine_paths_for_all_datasets(self):
        for dataset in ("humoto", "grab", "omomo", "lafan1"):
            with self.subTest(dataset=dataset):
                seq = f"__unit_test_{dataset}_sequence__"
                root, kind, path = _resolve_rerun_cli_contract(dataset, seq)
                self.assertEqual(root, str(OUTPUT_ROOTS[dataset]))
                self.assertEqual(kind, "macro" if dataset == "lafan1" else "opt")
                self.assertEqual(Path(path), OUTPUT_ROOTS[dataset] / "interactions_opt" / "g1" / seq / "refine.npz")

    def test_rerun_cli_applies_root_override_for_all_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, kind, path = _resolve_rerun_cli_contract(
                "lafan1",
                "walk1_subject1",
                root_override=tmp,
            )
        self.assertEqual(root, os.path.abspath(tmp))
        self.assertEqual(kind, "macro")
        self.assertEqual(
            Path(path),
            Path(os.path.abspath(tmp))
            / "interactions_opt"
            / "g1"
            / "walk1_subject1"
            / "refine.npz",
        )

    def test_rerun_cli_rejects_unknown_dataset(self):
        with self.assertRaisesRegex(ValueError, "Rerun CLI dataset"):
            _resolve_rerun_cli_contract("unknown", "walk1_subject1")

    def test_rerun_scene_contract_matches_dataset_policy(self):
        self.assertFalse(_rerun_scene_scaled_contract({"scene_scaled_effective": np.asarray(False)}, dataset="HUMOTO"))
        self.assertTrue(_rerun_scene_scaled_contract({"scene_scaled_effective": np.asarray(True)}, dataset="HUMOTO"))
        self.assertTrue(_rerun_scene_scaled_contract({"scene_scaled_effective": np.asarray(True)}, dataset="OMOMO"))
        self.assertTrue(_rerun_scene_scaled_contract({"scene_scaled_effective": np.asarray(True)}, dataset="GRAB"))
        self.assertFalse(_rerun_scene_scaled_contract({"scene_scaled_effective": np.asarray(False)}, dataset="OMOMO"))
        with self.assertRaisesRegex(ValueError, "missing a valid scene_scaled_effective"):
            _rerun_scene_scaled_contract({}, dataset="OMOMO")

    def test_scaled_rerun_requires_current_scene_reconstruction_contract(self):
        _require_current_scene_reconstruction_contract({"scene_reconstruction_contract": np.asarray(GROUP_SIMILARITY_SCALING_CONTRACT)}, dataset="OMOMO")
        with self.assertRaisesRegex(ValueError, "Regenerate the trajectory"):
            _require_current_scene_reconstruction_contract({"scene_reconstruction_contract": np.asarray("legacy")}, dataset="OMOMO")

    def test_omomo_hand_contract_requires_recovered_fingertip_artifacts(self):
        _require_current_omomo_hand_contract(
            {
                "hand_source": np.asarray(INTERMIMIC_HAND_SOURCE),
                "intermimic_hand_shape_contract": np.asarray(
                    INTERMIMIC_HAND_SHAPE_CONTRACT
                ),
                "intermimic_fingertip_contract": np.asarray(
                    INTERMIMIC_FINGERTIP_CONTRACT
                ),
            }
        )
        with self.assertRaisesRegex(
            ValueError,
            "Regenerate the trajectory",
        ):
            _require_current_omomo_hand_contract(
                {
                    "hand_source": np.asarray(
                        "intermimic_fake_fingertips"
                    ),
                    "intermimic_hand_shape_contract": np.asarray(
                        INTERMIMIC_HAND_SHAPE_CONTRACT
                    ),
                    "intermimic_fingertip_contract": np.asarray(
                        INTERMIMIC_FINGERTIP_CONTRACT
                    ),
                }
            )

    def test_final_object_tracks_are_normalized_to_object_major_scene_tracks(self):
        frame_count = 4
        object_count = 2
        positions = np.arange(
            frame_count * object_count * 3,
            dtype=float,
        ).reshape(frame_count, object_count, 3)
        quaternions = np.zeros((frame_count, object_count, 4), dtype=float)
        quaternions[..., 0] = 1.0
        scales = np.arange(
            1,
            frame_count * object_count + 1,
            dtype=float,
        ).reshape(frame_count, object_count)
        demo_scales = 0.5 * scales
        active = np.ones((frame_count, object_count), dtype=bool)
        meta = {
            "object_names": np.asarray(["top", "bottom"]),
            "object_mesh_paths": np.asarray(["top.obj", "bottom.obj"]),
            "object_pos": positions,
            "object_quat": quaternions,
            "object_scale": scales,
            "object_demo_scale": demo_scales,
            "object_active": active,
            "quaternion_order": np.asarray("wxyz"),
            "frame_start": np.asarray(0),
        }

        normalized = _normalize_scene_object_meta(
            meta,
            label="test Final",
            dataset="OMOMO",
        )

        np.testing.assert_array_equal(
            normalized["scene_object_pos"],
            np.swapaxes(positions, 0, 1),
        )
        np.testing.assert_array_equal(
            normalized["scene_object_scale"],
            np.swapaxes(scales, 0, 1),
        )
        np.testing.assert_array_equal(
            normalized["scene_object_demo_scale"],
            np.swapaxes(demo_scales, 0, 1),
        )
        np.testing.assert_array_equal(
            normalized["scene_object_active"],
            np.swapaxes(active, 0, 1),
        )
        self.assertEqual(str(normalized["scene_object_quat_order"]), "wxyz")

        view = _align_saved_meta_to_view(
            normalized,
            source_total_frames=frame_count,
            source_frame_start=0,
            view_start=1,
            view_end=3,
            label="test Final",
        )
        self.assertEqual(view["object_scale"].shape, (2, object_count))
        self.assertEqual(view["object_demo_scale"].shape, (2, object_count))
        self.assertEqual(view["object_active"].shape, (2, object_count))
        self.assertEqual(
            view["scene_object_scale"].shape,
            (object_count, 2),
        )
        np.testing.assert_array_equal(view["object_scale"], scales[1:3])
        np.testing.assert_array_equal(
            view["object_demo_scale"],
            demo_scales[1:3],
        )
        np.testing.assert_array_equal(
            view["scene_object_scale"],
            np.swapaxes(scales[1:3], 0, 1),
        )
        np.testing.assert_array_equal(
            view["scene_object_demo_scale"],
            np.swapaxes(demo_scales[1:3], 0, 1),
        )

    def test_stage12_object_major_contract_is_preserved(self):
        meta = {
            "scene_object_names": np.asarray(["object"]),
            "scene_object_mesh_paths": np.asarray(["object.obj"]),
            "scene_object_pos": np.zeros((1, 3, 3), dtype=float),
            "scene_object_quat": np.asarray(
                [[
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]],
                dtype=float,
            ),
            "scene_object_scale": np.ones((1, 3), dtype=float),
            "scene_object_demo_scale": np.full((1, 3), 0.75, dtype=float),
            "scene_object_active": np.ones((1, 3), dtype=bool),
            "scene_object_quat_order": np.asarray("xyzw"),
        }

        normalized = _normalize_scene_object_meta(
            meta,
            label="test Stage12",
            dataset="OMOMO",
        )

        np.testing.assert_array_equal(
            normalized["scene_object_scale"],
            meta["scene_object_scale"],
        )
        np.testing.assert_array_equal(
            normalized["scene_object_demo_scale"],
            meta["scene_object_demo_scale"],
        )

    def test_omomo_object_tracks_require_demo_scale(self):
        with self.assertRaisesRegex(ValueError, "object_demo_scale"):
            _normalize_scene_object_meta(
                {
                    "object_names": np.asarray(["object"]),
                    "object_mesh_paths": np.asarray(["object.obj"]),
                    "object_pos": np.zeros((1, 1, 3), dtype=float),
                    "object_quat": np.asarray([[[1.0, 0.0, 0.0, 0.0]]]),
                    "object_scale": np.ones((1, 1), dtype=float),
                    "object_active": np.ones((1, 1), dtype=bool),
                    "quaternion_order": np.asarray("wxyz"),
                },
                label="test Final",
                dataset="OMOMO",
            )


if __name__ == "__main__":
    unittest.main()
