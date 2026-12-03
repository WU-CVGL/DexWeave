import copy
import unittest

import numpy as np

from motion.foot_state_utils import SOURCE_FOOT_STATE_CONTRACT, TARGET_SUPPORT_FLOOR_CONTRACT, _elevated_support_episode_has_contact_causality, apply_source_foot_state_semantics, map_source_support_floors_to_target


class SupportPlaneMappingTest(unittest.TestCase):
    @staticmethod
    def _state(support_floor_z: float) -> dict:
        return {"support_floor_z": float(support_floor_z), "support_w": 1.0, "motion_w": 0.0, "settle_w": 1.0, "landing_w": 0.0, "landing_pose_w": 0.0, "liftoff_w": 0.0, "stance_w": 1.0, "swing_w": 0.0, "contact_w": 1.0, "stationary_support": True, "tracking_point_xy_speed": 0.0, "target_delta_pos": np.zeros(3, dtype=float), "target_delta_yaw": 0.0, "sole_active": True, "sole_stick": True}

    @classmethod
    def _source_target(cls, left_floor: float, right_floor: float) -> dict:
        return {"source_foot_state_contract": SOURCE_FOOT_STATE_CONTRACT, "foot_floor_z": 0.10, "l_foot_state": cls._state(left_floor), "r_foot_state": cls._state(right_floor), "double_support_w": 1.0, "support_owner": "both", "support_phase": "double"}

    @staticmethod
    def _target_state(wrong_floor: float) -> dict:
        return {"support_floor_z": float(wrong_floor), "target_delta_pos": np.zeros(3, dtype=float), "target_delta_yaw": 0.0, "stationary_support": True, "tracking_point_xy_speed": 0.0}

    def test_source_episode_height_is_mapped_affinely_and_not_reinferred_from_target_window(self):
        source = [self._source_target(1.10, 0.10), self._source_target(1.10, 0.10)]
        mapped = map_source_support_floors_to_target(source, target_foot_floor_z=0.02, vertical_scale=0.75)
        targets = [{"foot_floor_z": 0.02, "l_foot_state": self._target_state(0.02), "r_foot_state": self._target_state(0.02)} for _ in mapped]

        apply_source_foot_state_semantics(targets, mapped, np.arange(len(targets), dtype=int))

        self.assertEqual(mapped[0]["target_support_floor_contract"], TARGET_SUPPORT_FLOOR_CONTRACT)
        self.assertAlmostEqual(targets[0]["l_foot_state"]["source_support_floor_z"], 1.10)
        self.assertAlmostEqual(targets[0]["l_foot_state"]["support_floor_z"], 0.77)
        self.assertAlmostEqual(targets[0]["r_foot_state"]["support_floor_z"], 0.02)
        self.assertAlmostEqual(targets[0]["foot_floor_z"], 0.02)
        self.assertAlmostEqual(source[0]["l_foot_state"]["support_floor_z"], 1.10)

    def test_apply_rejects_unmapped_source_state_instead_of_splicing_target_floor_inference(self):
        source = [self._source_target(1.10, 0.10)]
        target = {"foot_floor_z": 0.02, "l_foot_state": self._target_state(0.02), "r_foot_state": self._target_state(0.02)}

        with self.assertRaisesRegex(ValueError, "Mapped target support-floor contract"):
            apply_source_foot_state_semantics([target], copy.deepcopy(source), np.asarray([0], dtype=int))

    def test_elevated_support_requires_the_foot_body_to_remain_on_the_support_side(self):
        contact = np.zeros((18, 3), dtype=float)
        contact[:, 2] = np.asarray([0.34, 0.31, 0.28, 0.25, 0.22, *([0.20] * 10), 0.24, 0.28, 0.31], dtype=float)
        stable = np.zeros((18,), dtype=bool)
        stable[5:15] = True
        valid_body = contact.copy()
        below_surface_body = contact.copy()
        below_surface_body[5:15, 2] = 0.16

        self.assertTrue(_elevated_support_episode_has_contact_causality(contact, 5, 15, 0.20, 0.02, stable, valid_body))
        self.assertFalse(_elevated_support_episode_has_contact_causality(contact, 5, 15, 0.20, 0.02, stable, below_surface_body))


if __name__ == "__main__":
    unittest.main()
