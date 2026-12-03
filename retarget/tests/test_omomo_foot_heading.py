import unittest
from types import SimpleNamespace

import numpy as np

from motion.reference_targets import _foot_contact_transform_from_markers, _foot_swing_transform_from_markers
from motion.source_motion import continuous_single_toe_heading_rad


def _pose(position):
    out = np.eye(4, dtype=float)
    out[:3, 3] = np.asarray(position, dtype=float)
    return out


class OmomoFootHeadingTest(unittest.TestCase):
    def test_unobservable_toe_off_uses_continuous_neighbor_heading(self):
        heading = np.asarray([0.0, 0.05, 1.4, -1.2, 0.20, 0.25])
        horizontal_ratio = np.asarray([0.90, 0.80, 0.10, 0.12, 0.82, 0.90])
        direction = np.column_stack(
            [
                horizontal_ratio * np.cos(heading),
                horizontal_ratio * np.sin(heading),
                -np.sqrt(1.0 - horizontal_ratio**2),
            ]
        )
        foot = np.zeros_like(direction)
        recovered = continuous_single_toe_heading_rad(foot, direction)

        expected = np.interp(
            np.arange(heading.size, dtype=float),
            np.asarray([0.0, 1.0, 4.0, 5.0]),
            np.unwrap(heading[[0, 1, 4, 5]]),
        )
        np.testing.assert_allclose(recovered, expected, atol=1e-12, rtol=0.0)
        self.assertLess(
            float(np.max(np.abs(np.diff(recovered)))),
            np.deg2rad(5.0),
        )

    def test_reliable_heading_preserves_dataset_motion_and_unwraps(self):
        heading = np.deg2rad(np.asarray([170.0, 176.0, -178.0, -171.0]))
        horizontal_ratio = np.full((heading.size,), 0.90, dtype=float)
        direction = np.column_stack(
            [
                horizontal_ratio * np.cos(heading),
                horizontal_ratio * np.sin(heading),
                -np.sqrt(1.0 - horizontal_ratio**2),
            ]
        )
        recovered = continuous_single_toe_heading_rad(
            np.zeros_like(direction),
            direction,
        )
        np.testing.assert_allclose(
            recovered,
            np.unwrap(heading),
            atol=1e-12,
            rtol=0.0,
        )

    def test_contact_and_swing_share_explicit_heading_near_vertical(self):
        geometry = SimpleNamespace(
            sole_center=np.asarray([0.0, 0.0, -0.02], dtype=float),
            heel=np.asarray([-0.10, 0.0, -0.02], dtype=float),
            toe=np.asarray([0.12, 0.0, -0.02], dtype=float),
        )
        foot = _pose([0.0, 0.0, 0.15])
        toe = _pose([0.002, -0.001, 0.0])
        heading = 0.73

        contact = _foot_contact_transform_from_markers(
            foot,
            toe,
            None,
            geometry,
            heading_rad=heading,
        )
        swing = _foot_swing_transform_from_markers(
            foot,
            toe,
            None,
            geometry,
            root_trans=1.0,
            heading_rad=heading,
        )

        for pose in (contact, swing):
            recovered = float(np.arctan2(pose[1, 0], pose[0, 0]))
            self.assertAlmostEqual(recovered, heading, places=12)
            np.testing.assert_allclose(
                pose[:3, :3].T @ pose[:3, :3],
                np.eye(3),
                atol=1e-12,
                rtol=0.0,
            )
            self.assertAlmostEqual(float(np.linalg.det(pose[:3, :3])), 1.0, places=12)

    def test_swing_target_counts_world_height_motion_once(self):
        geometry = SimpleNamespace(sole_center=np.asarray([0.0, 0.0, -0.02], dtype=float), heel=np.asarray([-0.10, 0.0, -0.02], dtype=float), toe=np.asarray([0.12, 0.0, -0.02], dtype=float))
        foot_a, toe_a = _pose([0.0, 0.0, 0.15]), _pose([0.12, 0.0, 0.02])
        foot_b, toe_b = _pose([0.0, 0.0, 0.18]), _pose([0.12, 0.0, 0.05])
        target_a = _foot_swing_transform_from_markers(foot_a, toe_a, None, geometry, root_trans=0.7, heading_rad=0.0)
        target_b = _foot_swing_transform_from_markers(foot_b, toe_b, None, geometry, root_trans=0.7, heading_rad=0.0)
        np.testing.assert_allclose(target_b[:3, 3] - target_a[:3, 3], [0.0, 0.0, 0.03], atol=1e-12, rtol=0.0)

    def test_toe_pivot_scales_source_clearance_with_root_translation_scale(self):
        geometry = SimpleNamespace(sole_center=np.asarray([0.0, 0.0, -0.02], dtype=float), heel=np.asarray([-0.10, 0.0, -0.02], dtype=float), toe=np.asarray([0.12, 0.0, -0.02], dtype=float))
        foot, toe = _pose([0.0, 0.0, 0.15]), _pose([0.12, 0.0, 0.02])
        target = _foot_swing_transform_from_markers(foot, toe, None, geometry, root_trans=0.7, heading_rad=0.0, toe_pivot_weight=1.0, source_clearance_baseline=0.10)
        self.assertTrue(np.all(np.isfinite(target)))
        self.assertGreater(float(np.arctan2(target[0, 2], target[0, 0])), 0.0)


if __name__ == "__main__":
    unittest.main()
