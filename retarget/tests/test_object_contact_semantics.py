import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from motion.object_contact_semantics import _sequence_side_surface_distances, sequence_side_object_surface_distances


class ObjectContactSemanticsTest(unittest.TestCase):
    @staticmethod
    def _poses(points):
        poses = np.repeat(np.eye(4, dtype=float)[None], len(points), axis=0)
        poses[:, :3, 3] = np.asarray(points, dtype=float)
        return poses

    def test_nearest_object_pruning_is_bitwise_equal_to_all_object_queries(self):
        frame_count = 6
        with tempfile.TemporaryDirectory() as directory:
            left_path, right_path = Path(directory) / "left.obj", Path(directory) / "right.obj"
            trimesh.creation.box(extents=(0.4, 0.4, 0.4)).export(left_path)
            trimesh.creation.box(extents=(0.3, 0.5, 0.2)).export(right_path)
            left_object = self._poses([(-0.7 + 0.05 * frame, 0.0, 0.5) for frame in range(frame_count)])
            right_object = self._poses([(0.7 - 0.04 * frame, 0.0, 0.6) for frame in range(frame_count)])
            sequence = {"pelvis_T": self._poses([(0.0, 0.0, 0.8)] * frame_count), "scene_object_names": np.asarray(("left", "right"), dtype=object), "scene_object_mesh_paths": np.asarray((str(left_path), str(right_path)), dtype=object), "scene_object_T": np.stack((left_object, right_object)), "scene_object_demo_scale": np.ones((2, frame_count), dtype=float), "scene_object_active": np.ones((2, frame_count), dtype=bool), "scene_object_auto_unit_scale": np.zeros((2,), dtype=bool)}
            for side, sign in (("l", -1.0), ("r", 1.0)):
                wrist = self._poses([(sign * (0.55 - 0.03 * frame), 0.0, 0.55) for frame in range(frame_count)])
                sequence[f"{side}_wrist_T"] = wrist
                sequence[f"{side}_chain"] = {"index": {label: self._poses([tuple(wrist[frame, :3, 3] + np.asarray((sign * offset, 0.01 * joint, 0.0))) for frame in range(frame_count)]) for joint, (label, offset) in enumerate((("j1", 0.02), ("j2", 0.05), ("j3", 0.08)), start=1)}}
                sequence[f"{side}_tips"] = {"index": self._poses([tuple(wrist[frame, :3, 3] + np.asarray((sign * 0.11, 0.03, 0.0))) for frame in range(frame_count)])}
            object_names, object_distances, full_count = sequence_side_object_surface_distances("synthetic", directory, sequence, strict=True)
            nearest_distances, closest_objects, nearest_count = _sequence_side_surface_distances("synthetic", directory, sequence)
        self.assertEqual(full_count, nearest_count)
        for side in ("L", "R"):
            np.testing.assert_array_equal(nearest_distances[side], np.min(object_distances[side], axis=0))
            self.assertEqual(closest_objects[side], object_names[int(np.argmin(np.min(object_distances[side], axis=1)))])


if __name__ == "__main__":
    unittest.main()
