import unittest

import numpy as np

from dataset_loader.omomo_loader import INTERMIMIC_BODY_QUATERNION_SLICE, INTERMIMIC_BODY_TO_OMOMO_24, INTERMIMIC_OBJECT_POSITION_SLICE, INTERMIMIC_OBJECT_QUATERNION_SLICE, INTERMIMIC_TENSOR_DIM, _align_intermimic_to_record


class OmomoInterMimicAlignmentTest(unittest.TestCase):
    def test_object_track_outlier_is_diagnostic_when_rigid_body_alignment_is_valid(self):
        frame_count = 3
        tensor = np.zeros((frame_count, INTERMIMIC_TENSOR_DIM), dtype=float)
        tensor[:, INTERMIMIC_OBJECT_POSITION_SLICE] = np.asarray([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.0]])
        tensor[:, INTERMIMIC_OBJECT_QUATERNION_SLICE] = np.asarray([0.0, 0.0, 0.0, 1.0])
        tensor[:, INTERMIMIC_BODY_QUATERNION_SLICE] = np.tile(np.asarray([0.0, 0.0, 0.0, 1.0]), 52)
        translation = np.asarray([-0.01 / frame_count, 0.0, 0.0])
        record_body_pos = np.zeros((frame_count, 24, 3), dtype=float)
        record_body_pos[:, np.asarray(tuple(INTERMIMIC_BODY_TO_OMOMO_24.values()), dtype=int)] = translation
        record = {
            "obj_rot": np.repeat(np.eye(3, dtype=float)[None], frame_count, axis=0),
            "obj_com_pos": np.zeros((frame_count, 3), dtype=float),
        }

        joints, _, report = _align_intermimic_to_record(record, tensor, record_body_pos)

        self.assertGreater(report["max_object_error_m"], 0.002)
        self.assertLess(report["max_body_error_m"], 1e-12)
        np.testing.assert_allclose(joints[:, np.asarray(tuple(INTERMIMIC_BODY_TO_OMOMO_24), dtype=int)], np.broadcast_to(translation, (frame_count, len(INTERMIMIC_BODY_TO_OMOMO_24), 3)), atol=1e-12, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
