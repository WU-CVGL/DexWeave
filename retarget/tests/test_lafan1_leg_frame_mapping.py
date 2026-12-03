import unittest

import numpy as np

from motion.reference_targets import _closest_planar_heading_rotation, _ground_anatomical_foot_rotation, _leg_axis_transport_rotation, _mapped_leg_anatomical_bend_direction, _mapped_leg_bend_plane_direction


class Lafan1LegFrameMappingTest(unittest.TestCase):
    @staticmethod
    def _rotation_z(yaw: float) -> np.ndarray:
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

    @staticmethod
    def _rotation_y(pitch: float) -> np.ndarray:
        c, s = float(np.cos(pitch)), float(np.sin(pitch))
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)

    def test_planar_heading_stays_observable_when_body_forward_becomes_vertical(self):
        expected = self._rotation_z(0.73)
        for pitch in np.linspace(-0.5 * np.pi, 0.5 * np.pi, 17):
            actual = _closest_planar_heading_rotation(expected @ self._rotation_y(float(pitch)))
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_leg_axis_transport_preserves_the_oriented_bend_branch(self):
        source_axis = np.array([0.0, 0.0, 1.0], dtype=float)
        source_bend = np.array([1.0, 0.0, 0.0], dtype=float)
        target_axis = np.array([0.0, 1.0, 0.0], dtype=float)
        rotation = _leg_axis_transport_rotation(source_axis, target_axis, source_bend)

        np.testing.assert_allclose(rotation @ source_axis, target_axis, atol=1e-12)
        np.testing.assert_allclose(rotation @ source_bend, source_bend, atol=1e-12)
        mapped = _mapped_leg_bend_plane_direction(np.eye(4), np.zeros(3), np.array([0.4, 0.0, 0.5]), source_axis, np.zeros(3), target_axis)
        np.testing.assert_allclose(mapped, source_bend, atol=1e-12)

    def test_straight_position_geometry_uses_the_observable_anatomical_branch(self):
        source_hip = np.eye(4, dtype=float)
        mapped = _mapped_leg_bend_plane_direction(source_hip, np.zeros(3), np.array([0.5, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.zeros(3), np.array([0.0, 1.0, 0.0]))
        np.testing.assert_allclose(mapped, np.array([-1.0, 0.0, 0.0]), atol=1e-12)

    def test_anatomical_hinge_keeps_the_branch_when_position_geometry_is_straight(self):
        source_hip = np.eye(4, dtype=float)
        mapped = _mapped_leg_anatomical_bend_direction(source_hip, np.array([1.0, 0.0, 0.0]), np.zeros(3), np.array([0.0, 1.0, 0.0]))
        np.testing.assert_allclose(mapped, np.array([-1.0, 0.0, 0.0]), atol=1e-12)

    def test_ground_foot_frame_preserves_forward_and_only_clamps_physical_roll(self):
        source_roll = 0.6
        desired = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(source_roll), -np.sin(source_roll)], [0.0, np.sin(source_roll), np.cos(source_roll)]], dtype=float)
        mapped = _ground_anatomical_foot_rotation(desired, hip_world=np.array([0.0, 0.0, 1.0]), knee_world=np.array([0.0, 0.0, 0.5]), foot_world=np.zeros(3), bend_direction_world=np.array([1.0, 0.0, 0.0]), ankle_pitch_lower=-0.5, ankle_pitch_upper=0.5, ankle_roll_lower=-0.2, ankle_roll_upper=0.3)
        np.testing.assert_allclose(mapped[:, 0], np.array([1.0, 0.0, 0.0]), atol=1e-12)
        np.testing.assert_allclose(mapped, np.array([[1.0, 0.0, 0.0], [0.0, np.cos(0.3), -np.sin(0.3)], [0.0, np.sin(0.3), np.cos(0.3)]], dtype=float), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
