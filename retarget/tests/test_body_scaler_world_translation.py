from types import SimpleNamespace

import numpy as np

from motion.reference_targets import _LAFAN1_FOOT_AXIS_MAP, _build_bilateral_reachable_pelvis_sequence, _foot_contact_transform_from_markers, _foot_swing_transform_from_markers, _foot_target_transform, _lafan1_official_toe_contact_point, _project_point_to_two_ball_intersection
from geometry.foot_geometry import G1_OFFICIAL_TOE_POINT_LOCAL_M


def test_robot_only_foot_target_scales_source_markers_before_robot_geometry():
    foot = np.eye(4, dtype=float)
    foot[:3, :3] = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    foot[:3, 3] = np.asarray([2.0, -3.0, 0.8], dtype=float)
    toe = np.eye(4, dtype=float)
    toe[:3, 3] = np.asarray([20.0, 30.0, 40.0], dtype=float)
    geometry = SimpleNamespace(toe=np.asarray([0.14, 0.0, -0.03], dtype=float), sole_center=np.asarray([0.05, 0.0, -0.03], dtype=float))
    actual = _foot_target_transform(foot, toe, None, geometry, 0.4, heading_rad=2.0, toe_pivot_weight=0.0, source_clearance_baseline=None, source_axis_map=_LAFAN1_FOOT_AXIS_MAP, world_translation_scale=0.75)
    scaled_foot, scaled_toe = foot.copy(), toe.copy()
    scaled_foot[:3, 3] *= 0.75
    scaled_toe[:3, 3] *= 0.75
    expected = _foot_swing_transform_from_markers(scaled_foot, scaled_toe, None, geometry, 0.4, heading_rad=2.0, source_axis_map=_LAFAN1_FOOT_AXIS_MAP)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.0)


def test_robot_only_contact_scales_source_markers_before_robot_geometry():
    foot = np.eye(4, dtype=float)
    foot[:3, 3] = np.asarray([2.0, -3.0, 0.8], dtype=float)
    toe = np.eye(4, dtype=float)
    toe[:3, 3] = np.asarray([2.3, -2.9, 0.7], dtype=float)
    geometry = SimpleNamespace(heel=np.asarray([-0.10, 0.0, -0.03], dtype=float), toe=np.asarray([0.14, 0.0, -0.03], dtype=float), sole_center=np.asarray([0.05, 0.0, -0.03], dtype=float))
    actual = _foot_contact_transform_from_markers(foot, toe, None, geometry, heading_rad=2.0, world_translation_scale=0.75)
    scaled_foot, scaled_toe = foot.copy(), toe.copy()
    scaled_foot[:3, 3] *= 0.75
    scaled_toe[:3, 3] *= 0.75
    expected = _foot_contact_transform_from_markers(scaled_foot, scaled_toe, None, geometry, heading_rad=2.0)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.0)


def test_lafan_hard_contact_uses_source_foot_heading_and_official_toe_geometry():
    toe_base = np.eye(4, dtype=float)
    toe_base[:3, 3] = np.asarray([2.0, 4.0, 0.6], dtype=float)
    geometry = SimpleNamespace(toe=np.asarray([0.04, 0.0, -0.01], dtype=float))
    heading = np.pi / 2.0
    actual = _lafan1_official_toe_contact_point(toe_base, heading, geometry, 0.5)
    rotation = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    expected = 0.5 * toe_base[:3, 3] + rotation @ (np.asarray(G1_OFFICIAL_TOE_POINT_LOCAL_M, dtype=float) - geometry.toe)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.0)


def test_bilateral_pelvis_reach_uses_the_robot_joint_limit_not_source_knee_flexion():
    pelvis_target = np.asarray([[0.0, 0.0, 0.0]], dtype=float)
    pelvis_track = np.eye(4, dtype=float)[None]
    left_foot = np.eye(4, dtype=float)[None]
    right_foot = np.eye(4, dtype=float)[None]
    left_foot[0, 0, 3] = -0.75
    right_foot[0, 0, 3] = 0.75
    geometry = {side: {"hip_local": np.zeros(3, dtype=float), "thigh_len": 0.5, "shank_len": 0.5, "knee_flex_lower": 0.0, "knee_flex_upper": np.pi} for side in ("l", "r")}
    projected, correction = _build_bilateral_reachable_pelvis_sequence(pelvis_target, pelvis_track, left_foot, right_foot, body_axis_map=np.eye(3, dtype=float), robot_leg_geometry=geometry, foot_sole_stick={side: np.ones((1,), dtype=bool) for side in ("l", "r")})
    np.testing.assert_allclose(projected, pelvis_target, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(correction, 0.0, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(left_foot[0, :3, 3], np.asarray([-0.75, 0.0, 0.0]), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(right_foot[0, :3, 3], np.asarray([0.75, 0.0, 0.0]), atol=0.0, rtol=0.0)


def test_disjoint_swing_leg_targets_do_not_become_hard_reach_constraints():
    pelvis_target = np.asarray([[0.0, 0.0, 0.6]], dtype=float)
    pelvis_track = np.eye(4, dtype=float)[None]
    left_foot = np.eye(4, dtype=float)[None]
    right_foot = np.eye(4, dtype=float)[None]
    left_foot[0, 0, 3], right_foot[0, 0, 3] = -1.1, 1.1
    geometry = {side: {"hip_local": np.zeros(3, dtype=float), "thigh_len": 0.5, "shank_len": 0.5, "knee_flex_lower": 0.0, "knee_flex_upper": np.pi} for side in ("l", "r")}
    projected, correction = _build_bilateral_reachable_pelvis_sequence(pelvis_target, pelvis_track, left_foot, right_foot, body_axis_map=np.eye(3, dtype=float), robot_leg_geometry=geometry, foot_sole_stick={side: np.zeros((1,), dtype=bool) for side in ("l", "r")})
    np.testing.assert_allclose(projected, pelvis_target, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(correction, 0.0, atol=0.0, rtol=0.0)


def test_two_ball_pelvis_projection_is_continuous_when_reach_becomes_active():
    centers = np.asarray([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=float)
    radii = np.asarray([0.8, 0.8], dtype=float)
    points = np.asarray([[0.0, 0.0, z] for z in np.linspace(0.60, 0.66, 61)], dtype=float)
    projected = np.asarray([_project_point_to_two_ball_intersection(point, centers, radii, np.asarray([0.0, 0.0, 1.0], dtype=float)) for point in points], dtype=float)
    input_steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    projected_steps = np.linalg.norm(np.diff(projected, axis=0), axis=1)
    max_input_step = float(np.max(input_steps))
    assert float(np.max(projected_steps)) <= max_input_step + 1e-12
    assert float(np.max(np.linalg.norm(projected[:, None, :] - centers[None, :, :], axis=2) - radii[None, :])) <= 1e-12
