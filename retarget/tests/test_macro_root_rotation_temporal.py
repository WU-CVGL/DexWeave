import unittest

import numpy as np
from scipy.spatial.transform import Rotation as SciRot

from retargeting.body_retargeting import _transport_root_rotation, _transport_root_translation


class MacroRootRotationTemporalTest(unittest.TestCase):
    def test_translation_transports_previous_correction_with_dataset_motion(self):
        previous_target = np.asarray([1.0, -2.0, 0.8], dtype=float)
        current_target = np.asarray([1.03, -2.02, 0.84], dtype=float)
        previous_root = np.asarray([0.86, -1.91, 0.75], dtype=float)

        actual = _transport_root_translation(previous_target, current_target, previous_root)

        np.testing.assert_allclose(actual, np.asarray([0.89, -1.93, 0.79], dtype=float), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(current_target - actual, previous_target - previous_root, atol=1e-12, rtol=0.0)

    def test_transports_previous_correction_with_dataset_motion(self):
        previous_target = SciRot.from_euler(
            "xyz",
            [12.0, -18.0, 35.0],
            degrees=True,
        ).as_matrix()
        target_increment = SciRot.from_euler(
            "xyz",
            [1.5, -2.0, 4.0],
            degrees=True,
        ).as_matrix()
        current_target = target_increment @ previous_target
        previous_correction = SciRot.from_euler(
            "xyz",
            [-9.0, 14.0, 6.0],
            degrees=True,
        ).as_matrix()
        previous_root = previous_target @ previous_correction

        actual = _transport_root_rotation(
            previous_target,
            current_target,
            previous_root,
        )

        np.testing.assert_allclose(
            actual,
            current_target @ previous_correction,
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            current_target.T @ actual,
            previous_target.T @ previous_root,
            atol=1e-12,
            rtol=0.0,
        )

    def test_identity_correction_tracks_current_dataset_target(self):
        previous_target = SciRot.from_euler(
            "xyz",
            [-20.0, 8.0, 71.0],
            degrees=True,
        ).as_matrix()
        current_target = SciRot.from_euler(
            "xyz",
            [-18.0, 11.0, 74.0],
            degrees=True,
        ).as_matrix()

        actual = _transport_root_rotation(
            previous_target,
            current_target,
            previous_target,
        )

        np.testing.assert_allclose(
            actual,
            current_target,
            atol=1e-12,
            rtol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
