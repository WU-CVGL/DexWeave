import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

from geometry.humoto_object_sdf import ApproxMeshSDF


class HumotoObjectSDFTest(unittest.TestCase):
    def _make_sdf(self, directory: str, mesh: trimesh.Trimesh, *, name: str = "mesh.obj") -> ApproxMeshSDF:
        path = Path(directory) / name
        mesh.export(path)
        return ApproxMeshSDF(str(path), auto_unit_scale=False, n_samples=4000)

    def test_prebuilt_ray_parity_matches_trimesh_for_nested_and_disconnected_shells(self):
        outer = trimesh.creation.box(extents=np.ones(3, dtype=float))
        inner = trimesh.creation.box(extents=np.full(3, 0.4, dtype=float))
        separate = trimesh.creation.box(extents=np.asarray((0.2, 0.3, 0.4), dtype=float))
        separate.apply_translation(np.asarray((1.4, 0.1, -0.1), dtype=float))
        mesh = trimesh.util.concatenate((outer, inner, separate))
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory, mesh)
            rng = np.random.default_rng(20260828)
            random_points = rng.uniform(np.asarray((-0.7, -0.7, -0.7)), np.asarray((1.7, 0.7, 0.7)), size=(512, 3))
            points = np.vstack((np.asarray(((0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (1.4, 0.1, -0.1), (2.0, 0.0, 0.0)), dtype=float), random_points))
            expected = np.asarray(sdf.mesh.contains(points), dtype=bool)
            actual = sdf._watertight_contains_obj(points)
        self.assertEqual(sdf.query_workers, -1)
        self.assertEqual(sdf.parallel_query_threshold, 2048)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[:4], np.asarray((False, True, True, False), dtype=bool))

    def test_unsigned_query_uses_workers_at_the_configured_batch_threshold(self):
        class RecordingTree:
            def __init__(self):
                self.calls = []

            def query(self, points, **kwargs):
                self.calls.append(dict(kwargs))
                return np.zeros(len(points), dtype=float), np.zeros(len(points), dtype=int)

        sdf = object.__new__(ApproxMeshSDF)
        sdf.query_workers = 4
        sdf.parallel_query_threshold = 3
        sdf._face_kdt = RecordingTree()
        sdf._face_samples = np.zeros((1, 3), dtype=float)
        sdf._face_normals = np.asarray([[1.0, 0.0, 0.0]], dtype=float)
        sdf._feature_kdt = None
        sdf._feature_samples = np.zeros((0, 3), dtype=float)

        sdf._unsigned_surface_query_obj(np.zeros((2, 3), dtype=float))
        sdf._unsigned_surface_query_obj(np.zeros((3, 3), dtype=float))

        self.assertNotIn("workers", sdf._face_kdt.calls[0])
        self.assertEqual(sdf._face_kdt.calls[1]["workers"], 4)

    def test_unit_normalization_preserves_thin_mesh_containment(self):
        mesh = trimesh.creation.box(extents=np.asarray((0.08, 0.04, 0.001), dtype=float))
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory, mesh, name="thin.obj")
            rng = np.random.default_rng(11)
            points = rng.uniform(np.asarray((-0.05, -0.03, -0.001)), np.asarray((0.05, 0.03, 0.001)), size=(512, 3))
            expected = np.asarray(sdf.mesh.contains(points), dtype=bool)
            actual = sdf._watertight_contains_obj(points)
        np.testing.assert_array_equal(actual, expected)

    def test_surface_component_bounds_match_disconnected_mesh_components(self):
        left = trimesh.creation.box(extents=np.asarray((0.2, 0.4, 0.6), dtype=float))
        right = trimesh.creation.box(extents=np.asarray((0.3, 0.5, 0.7), dtype=float))
        right.apply_translation(np.asarray((1.5, -0.2, 0.1), dtype=float))
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory, trimesh.util.concatenate((left, right)))
            bounds = sdf.surface_component_bounds_obj()
        expected = np.asarray((left.bounds, right.bounds), dtype=float)
        np.testing.assert_allclose(bounds[np.argsort(bounds[:, 0, 0])], expected[np.argsort(expected[:, 0, 0])], atol=1e-12, rtol=0.0)
        self.assertIs(bounds, sdf.surface_component_bounds_obj())

    def test_surface_query_does_not_call_trimesh_contains_at_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory, trimesh.creation.box(extents=np.ones(3, dtype=float)))
            sdf.update_pose(np.eye(4, dtype=float))
            with patch.object(sdf.mesh, "contains", side_effect=AssertionError("runtime trimesh.contains call")):
                unsigned, signed, nearest, normals = sdf.surface_query_world(np.asarray(((0.0, 0.0, 0.0), (0.75, 0.0, 0.0))), need_nearest=True)
        self.assertTrue(np.all(np.isfinite(unsigned)))
        self.assertLess(float(signed[0]), 0.0)
        self.assertGreater(float(signed[1]), 0.0)
        self.assertTrue(np.all(np.isfinite(nearest)))
        self.assertTrue(np.all(np.isfinite(normals)))

    def test_unsigned_query_matches_surface_geometry_without_containment(self):
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory, trimesh.creation.box(extents=np.ones(3, dtype=float)))
            points = np.asarray(((0.0, 0.0, 0.0), (0.75, 0.1, -0.2), (-0.4, 0.45, 0.49)), dtype=float)
            expected_distance, _, expected_nearest, expected_normals = sdf.surface_query_world(points, need_nearest=True)
            with patch.object(sdf, "_watertight_contains_obj", side_effect=AssertionError("unsigned query performed containment")):
                actual_distance, actual_nearest, actual_normals = sdf.unsigned_surface_query_world(points, need_nearest=True)
        np.testing.assert_array_equal(actual_distance, expected_distance)
        np.testing.assert_array_equal(actual_nearest, expected_nearest)
        np.testing.assert_array_equal(actual_normals, expected_normals)

    def test_open_mesh_has_no_watertight_ray_tree(self):
        mesh = trimesh.Trimesh(vertices=np.asarray(((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0))), faces=np.asarray(((0, 1, 2), (0, 2, 3))), process=False)
        with tempfile.TemporaryDirectory() as directory:
            sdf = self._make_sdf(directory, mesh, name="plane.obj")
        self.assertIsNone(sdf._watertight_ray_tree)
        with self.assertRaisesRegex(ValueError, "watertight mesh"):
            sdf._watertight_contains_obj(np.zeros((1, 3), dtype=float))


if __name__ == "__main__":
    unittest.main()
