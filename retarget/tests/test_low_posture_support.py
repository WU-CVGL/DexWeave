import unittest

import numpy as np

from motion.reference_targets import (
    _build_stable_pelvis_target_sequence,
    _fill_short_internal_weight_gaps,
    _infer_pelvis_ground_support_mask,
    _rotation_zxy,
    _rotation_zxy_angles,
    _slew_limited_unit_weight,
    _supported_noninverted_pelvis_rotation,
    _support_validated_low_posture_weight,
)


class LowPostureSupportTest(unittest.TestCase):
    @staticmethod
    def _pose_track(position, frame_count=40):
        track = np.repeat(np.eye(4, dtype=float)[None], frame_count, axis=0)
        track[:, :3, 3] = np.asarray(position, dtype=float)
        return track

    def test_prone_contact_enters_and_persists_through_crawling_limb_motion(self):
        frame_count = 40
        sequence = {"dt": 0.02, "pelvis_T": self._pose_track((0.0, 0.0, 0.25), frame_count)}
        for side, x in (("l", 0.1), ("r", -0.1)):
            sequence[f"{side}_hip_T"] = self._pose_track((x, 0.0, 0.25), frame_count)
            sequence[f"{side}_knee_T"] = self._pose_track((x, 0.4, 0.14), frame_count)
            sequence[f"{side}_foot_T"] = self._pose_track((x, 0.8, 0.03), frame_count)
            sequence[f"{side}_wrist_T"] = self._pose_track((x, 0.2, 0.08), frame_count)
        sequence["r_wrist_T"][12:, 2, 3] = 0.30
        support = {"l_support": np.ones((frame_count,), dtype=float), "r_support": np.ones((frame_count,), dtype=float)}

        mask, episode = _infer_pelvis_ground_support_mask(sequence, support)

        self.assertIsNotNone(mask)
        np.testing.assert_array_equal(episode, np.ones((frame_count,), dtype=float))

    def test_low_pelvis_without_prone_contact_does_not_enter_ground_mode(self):
        frame_count = 40
        sequence = {"dt": 0.02, "pelvis_T": self._pose_track((0.0, 0.0, 0.25), frame_count)}
        for side, x in (("l", 0.1), ("r", -0.1)):
            sequence[f"{side}_hip_T"] = self._pose_track((x, 0.0, 0.25), frame_count)
            sequence[f"{side}_knee_T"] = self._pose_track((x, 0.4, 0.14), frame_count)
            sequence[f"{side}_foot_T"] = self._pose_track((x, 0.8, 0.03), frame_count)
            sequence[f"{side}_wrist_T"] = self._pose_track((x, 0.2, 0.30), frame_count)
        support = {"l_support": np.ones((frame_count,), dtype=float), "r_support": np.ones((frame_count,), dtype=float)}

        mask, episode = _infer_pelvis_ground_support_mask(sequence, support)

        self.assertIsNone(mask)
        self.assertIsNone(episode)

    def test_ground_geometry_bridges_only_short_internal_support_gaps(self):
        weights = np.asarray([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=float)
        episode = np.asarray([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=float)
        np.testing.assert_allclose(_fill_short_internal_weight_gaps(weights, episode, 2), np.asarray([0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=float), atol=0.0, rtol=0.0)

    def test_ground_geometry_mode_changes_at_a_bounded_rate(self):
        np.testing.assert_allclose(_slew_limited_unit_weight(np.asarray([0.0, 1.0, 1.0, 0.0, 0.0], dtype=float), 2), np.asarray([0.0, 0.5, 1.0, 0.5, 0.0], dtype=float), atol=0.0, rtol=0.0)

    def test_ground_supported_pelvis_removes_only_backward_sagittal_pitch(self):
        heading = _rotation_zxy(0.4, 0.0, 0.0)
        source = heading @ _rotation_zxy(0.1, -0.15, -0.8)
        actual = _supported_noninverted_pelvis_rotation(heading, source, 1.0)
        yaw, roll, pitch = _rotation_zxy_angles(heading.T @ actual)
        np.testing.assert_allclose((yaw, roll, pitch), (0.1, -0.15, 0.0), atol=1e-12, rtol=0.0)

    def test_pelvis_branch_is_unchanged_without_support_or_backward_pitch(self):
        heading = _rotation_zxy(-0.3, 0.0, 0.0)
        backward = heading @ _rotation_zxy(0.05, 0.12, -0.7)
        forward = heading @ _rotation_zxy(-0.08, -0.1, 0.6)
        np.testing.assert_allclose(_supported_noninverted_pelvis_rotation(heading, backward, 0.0), backward, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(_supported_noninverted_pelvis_rotation(heading, forward, 1.0), forward, atol=1e-12, rtol=0.0)

    def test_ordinary_low_posture_keeps_foot_supported_pelvis_candidates(self):
        frame_count = 3
        pelvis = np.repeat(np.eye(4, dtype=float)[None], frame_count, axis=0)
        pelvis[:, 2, 3] = 1.0
        foot = np.repeat(np.eye(4, dtype=float)[None], frame_count, axis=0)
        hip = pelvis.copy()
        knee = np.repeat(np.eye(4, dtype=float)[None], frame_count, axis=0)
        knee[:, 0, 3] = 0.5
        knee[:, 2, 3] = 0.5
        support = {
            key: np.full((frame_count,), value, dtype=float)
            for key, value in (
                ("l_owner", 0.5),
                ("r_owner", 0.5),
                ("l_support", 1.0),
                ("r_support", 1.0),
                ("l_settle", 1.0),
                ("r_settle", 1.0),
                ("l_motion", 0.0),
                ("r_motion", 0.0),
            )
        }
        geometry = {
            side: {
                "thigh_len": 0.5,
                "shank_len": 0.5,
                "knee_flex_lower": 0.0,
                "knee_flex_upper": np.pi,
                "hip_local": np.zeros((3,), dtype=float),
                "sole_center_local": np.zeros((3,), dtype=float),
            }
            for side in ("l", "r")
        }
        target, _ = _build_stable_pelvis_target_sequence(
            pelvis,
            foot,
            foot,
            l_hip_arr=hip,
            l_knee_arr=knee,
            l_source_foot_arr=foot,
            r_hip_arr=hip,
            r_knee_arr=knee,
            r_source_foot_arr=foot,
            body_axis_map=np.eye(3, dtype=float),
            root_trans=1.0,
            robot_leg_geometry=geometry,
            foot_support=support,
            pelvis_low_posture_mask=np.ones((frame_count,), dtype=float),
        )
        self.assertLess(float(np.max(target[:, 2])), 0.95)

    def test_established_confidence_survives_support_release_only_within_episode(self):
        low = np.asarray(
            [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0, 1.0, 1.0],
            dtype=float,
        )
        supported = np.asarray(
            [0.0, 0.1, 0.6, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=float,
        )

        actual = _support_validated_low_posture_weight(low, supported)

        np.testing.assert_allclose(
            actual,
            np.asarray(
                [0.0, 0.1, 0.6, 0.6, 0.6, 0.3, 0.0, 0.0, 0.0],
                dtype=float,
            ),
            atol=1e-12,
            rtol=0.0,
        )

    def test_missing_support_never_enables_low_posture_mapping(self):
        low = np.asarray([0.2, 0.8, 1.0], dtype=float)
        np.testing.assert_array_equal(
            _support_validated_low_posture_weight(low, None),
            np.zeros_like(low),
        )


if __name__ == "__main__":
    unittest.main()
