import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from motion.reference_targets import _capsule_centerline_track, _infer_body_object_contacts


class BodyObjectContactInferenceTest(unittest.TestCase):
    @staticmethod
    def _pose_track(position, frame_count=10, rotation=None):
        poses = np.repeat(np.eye(4, dtype=float)[None], frame_count, axis=0)
        poses[:, :3, 3] = np.asarray(position, dtype=float)
        if rotation is not None:
            poses[:, :3, :3] = np.asarray(rotation, dtype=float)
        return poses

    @classmethod
    def _base_sequence(cls, mesh_paths, object_names, frame_count=10):
        sequence = {
            "dt": 0.02,
            "pelvis_T": cls._pose_track((0.0, 0.0, 0.8), frame_count),
            "l_hip_T": cls._pose_track((0.1, 0.0, 0.4863), frame_count),
            "l_knee_T": cls._pose_track((0.1, 0.55, 0.4863), frame_count, rotation=np.asarray(((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))),
            "l_foot_T": cls._pose_track((0.1, 0.55, 0.05), frame_count),
            "r_hip_T": cls._pose_track((-0.1, 0.0, 0.75), frame_count),
            "r_knee_T": cls._pose_track((-0.1, 0.55, 0.55), frame_count),
            "r_foot_T": cls._pose_track((-0.1, 0.55, 0.05), frame_count),
            "scene_object_mesh_paths": np.asarray([str(path) for path in mesh_paths], dtype=object),
            "scene_object_names": np.asarray(object_names, dtype=object),
            "scene_object_T": np.repeat(np.eye(4, dtype=float)[None, None], len(mesh_paths), axis=0).repeat(frame_count, axis=1),
            "scene_object_demo_scale": np.ones((len(mesh_paths), frame_count), dtype=float),
            "scene_object_active": np.ones((len(mesh_paths), frame_count), dtype=bool),
            "scene_object_auto_unit_scale": np.zeros((len(mesh_paths),), dtype=bool),
        }
        return sequence

    def test_endpoint_capsule_contact_ignores_source_bone_rotation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            seat_path, table_path = Path(tmpdir) / "seat.obj", Path(tmpdir) / "table.obj"
            trimesh.creation.box(extents=(0.8, 0.8, 0.04), transform=trimesh.transformations.translation_matrix((0.0, 0.0, 0.40))).export(seat_path)
            trimesh.creation.box(extents=(1.2, 1.2, 0.04), transform=trimesh.transformations.translation_matrix((0.0, 0.0, 0.73))).export(table_path)
            result = _infer_body_object_contacts(self._base_sequence((seat_path, table_path), ("seat", "table")), (
                {"group": "l_thigh", "radius": 0.0663, "detail_radius": 0.0663},
                {"group": "l_shank", "radius": 0.0592, "detail_radius": 0.0592},
            ))

        self.assertIsNotNone(result)
        first_pairs = {(spec["group"], spec["object_name"], spec["alpha"]) for spec in result["contact_pairs"][0]}
        self.assertIn(("l_thigh", "seat", 1.0), first_pairs)
        self.assertNotIn(("l_shank", "seat", 1.0), first_pairs)
        self.assertNotIn(("l_shank", "table", 1.0), first_pairs)
        self.assertTrue(all(("l_thigh", "seat", 1.0) in {(spec["group"], spec["object_name"], spec["alpha"]) for spec in frame_pairs} for frame_pairs in result["contact_pairs"]))
        self.assertTrue(all("points_world" not in spec for frame_pairs in result["contact_pairs"] for spec in frame_pairs))

    def test_upper_arm_contact_uses_the_same_full_body_rule(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wall_path = Path(tmpdir) / "wall.obj"
            trimesh.creation.box(extents=(0.02, 1.0, 1.0), transform=trimesh.transformations.translation_matrix((0.31, 0.2, 1.0))).export(wall_path)
            sequence = self._base_sequence((wall_path,), ("wall",))
            sequence["l_shoulder_T"] = self._pose_track((0.2508, 0.0, 1.0))
            sequence["l_elbow_T"] = self._pose_track((0.2508, 0.4, 1.0))
            result = _infer_body_object_contacts(sequence, ({"group": "l_upper_arm", "radius": 0.0492, "detail_radius": 0.0390},))

        self.assertIsNotNone(result)
        self.assertTrue(all(any(spec["group"] == "l_upper_arm" and spec["object_name"] == "wall" and spec["alpha"] == 1.0 for spec in frame_pairs) for frame_pairs in result["contact_pairs"]))
        self.assertNotIn("weight", result)
        self.assertNotIn("surface_normal", result)

    def test_authoritative_group_contact_is_assigned_only_to_the_nearest_active_object(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            seat_path, table_path = Path(tmpdir) / "seat.obj", Path(tmpdir) / "table.obj"
            trimesh.creation.box(extents=(0.8, 0.8, 0.04), transform=trimesh.transformations.translation_matrix((0.0, 0.0, 0.40))).export(seat_path)
            trimesh.creation.box(extents=(1.2, 1.2, 0.04), transform=trimesh.transformations.translation_matrix((0.0, 0.0, 0.73))).export(table_path)
            sequence = self._base_sequence((seat_path, table_path), ("seat", "table"))
            sequence["intermimic_body_contact_group_weights"] = {"l_thigh": np.full((10,), 0.4, dtype=float)}
            result = _infer_body_object_contacts(sequence, ({"group": "l_thigh", "radius": 0.0663, "detail_radius": 0.0663},))

        self.assertTrue(all(len(frame_pairs) == 1 and frame_pairs[0]["group"] == "l_thigh" and frame_pairs[0]["object_name"] == "seat" and frame_pairs[0]["alpha"] == 0.4 for frame_pairs in result["contact_pairs"]))
        self.assertTrue(all(np.asarray(frame_pairs[0]["side_reference_point"], dtype=float).shape == (3,) and np.asarray(frame_pairs[0]["side_reference_normal"], dtype=float).shape == (3,) for frame_pairs in result["contact_pairs"]))

    def test_short_proximity_is_not_promoted_to_contact_truth(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            seat_path = Path(tmpdir) / "seat.obj"
            trimesh.creation.box(extents=(0.8, 0.8, 0.04), transform=trimesh.transformations.translation_matrix((0.0, 0.0, 0.40))).export(seat_path)
            sequence = self._base_sequence((seat_path,), ("seat",))
            sequence["l_hip_T"][2:, 2, 3] += 0.2
            sequence["l_knee_T"][2:, 2, 3] += 0.2
            result = _infer_body_object_contacts(sequence, ({"group": "l_thigh", "radius": 0.0663, "detail_radius": 0.0663},))

        self.assertIsNotNone(result)
        self.assertTrue(all(not frame_pairs for frame_pairs in result["contact_pairs"]))

    def test_capsule_centerline_contains_both_anatomical_endpoints(self):
        start = np.asarray(((0.0, 0.0, 0.0), (1.0, 2.0, 3.0)), dtype=float)
        end = np.asarray(((0.4, 0.1, 0.2), (1.2, 2.3, 3.4)), dtype=float)
        points, radii = _capsule_centerline_track(start, end, 0.05)
        np.testing.assert_allclose(points[:, 0], start, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(points[:, -1], end, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(radii, 0.05, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
