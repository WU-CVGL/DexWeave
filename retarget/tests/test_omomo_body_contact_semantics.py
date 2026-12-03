import unittest

import numpy as np

from motion.trajectory_retime import retime_sequence_data
from dataset_loader.omomo_loader import (
    INTERMIMIC_SMPLH_JOINT_NAMES,
    intermimic_body_contact_group_weights,
)


class OmomoBodyContactSemanticsTest(unittest.TestCase):
    def test_only_positive_body_joint_labels_map_to_stage1_groups(self):
        labels = np.zeros((3, len(INTERMIMIC_SMPLH_JOINT_NAMES)), dtype=float)
        labels[0, 6] = 1.0
        labels[1, 10] = 1.0
        labels[1, 18] = 1.0
        labels[2, 9] = -1.0

        tracks = intermimic_body_contact_group_weights(labels)

        np.testing.assert_array_equal(tracks["r_shank"], np.asarray([1.0, 0.0, 0.0]))
        np.testing.assert_array_equal(tracks["torso"], np.asarray([0.0, 1.0, 0.0]))
        self.assertFalse(any(float(track[2]) > 0.0 for track in tracks.values()))

    def test_retime_interpolates_contact_boundary_without_changing_group_semantics(self):
        sequence = {
            "dt": 1.0 / 30.0,
            "pelvis_T": np.repeat(np.eye(4, dtype=float)[None], 3, axis=0),
            "intermimic_body_contact_group_weights": {
                "torso": np.asarray([0.0, 1.0, 0.0], dtype=float),
            },
        }

        retimed, source_indices = retime_sequence_data(sequence, target_fps=50.0)

        np.testing.assert_allclose(source_indices, np.asarray([0.0, 0.6, 1.2, 1.8]))
        np.testing.assert_allclose(
            retimed["intermimic_body_contact_group_weights"]["torso"],
            np.asarray([0.0, 0.6, 0.8, 0.2]),
        )

if __name__ == "__main__":
    unittest.main()
