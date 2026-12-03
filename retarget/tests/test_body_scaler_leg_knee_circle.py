import numpy as np

from motion.reference_targets import _closest_point_on_leg_knee_circle


def test_leg_knee_circle_keeps_the_source_branch_below_the_ground_plane():
    hip = np.array([0.0, 0.0, 0.4], dtype=float)
    foot = np.array([1.0, 0.0, 0.4], dtype=float)
    preferred = np.array([0.5, 0.02, -0.4], dtype=float)
    knee = _closest_point_on_leg_knee_circle(hip, foot, 0.7, 0.7, preferred_knee_world=preferred)
    assert knee[2] < 0.0
    np.testing.assert_allclose(np.linalg.norm(knee - hip), 0.7, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(np.linalg.norm(knee - foot), 0.7, atol=1e-12, rtol=0.0)


def test_leg_knee_circle_is_continuous_when_the_preferred_plane_crosses_laterally():
    hip = np.array([0.0, 0.0, 0.4], dtype=float)
    foot = np.array([1.0, 0.0, 0.4], dtype=float)
    knees = [_closest_point_on_leg_knee_circle(hip, foot, 0.7, 0.7, preferred_knee_world=np.array([0.5, lateral, -0.4], dtype=float)) for lateral in (-1e-6, 1e-6)]
    assert np.linalg.norm(knees[1] - knees[0]) < 2e-6
