import unittest
import xml.etree.ElementTree as ET

import numpy as np

from utils.generate_humoto_training_opt_npz import (
    GENERALIZED_JOINT_NAMES,
    GENERALIZED_MOTION_KEYS,
    GENERALIZED_PROVENANCE_KEYS,
    LEFT_TARGET_LINK_NAMES,
    MIMIC_JOINT_RULES,
    RIGHT_TARGET_LINK_NAMES,
    _temporal_payload_from_mapping,
)
from motion.foot_state_utils import SOURCE_FOOT_STATE_CONTRACT, SOURCE_SOLE_STICK_SCHEDULE_CONTRACT
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF


class OmomoQualityStandardTest(unittest.TestCase):
    def test_training_temporal_payload_preserves_both_source_foot_contracts(self):
        mapping = {
            "source_fps": np.asarray(50.0),
            "resample_ratio": np.asarray(1.0),
            "source_frame_count": np.asarray(2),
            "full_frame_count": np.asarray(2),
            "retimed_window_start": np.asarray(0),
            "retimed_window_end": np.asarray(2),
            "retime_source_indices": np.asarray([0.0, 1.0]),
            "frame_start": np.asarray(0),
            "frame_cap": np.asarray(-1),
            "source_foot_state_contract": np.asarray(SOURCE_FOOT_STATE_CONTRACT),
            "source_foot_sole_stick_contract": np.asarray(SOURCE_SOLE_STICK_SCHEDULE_CONTRACT),
            "source_l_foot_sole_stick_active": np.asarray([True, False]),
            "source_l_foot_sole_stick_episode_id": np.asarray([0, -1]),
            "source_r_foot_sole_stick_active": np.asarray([False, True]),
            "source_r_foot_sole_stick_episode_id": np.asarray([-1, 0]),
        }
        payload = _temporal_payload_from_mapping(mapping, target_count=2)
        self.assertIn("source_foot_state_contract", GENERALIZED_MOTION_KEYS)
        self.assertEqual(str(np.asarray(payload["source_foot_state_contract"]).reshape(())), SOURCE_FOOT_STATE_CONTRACT)
        self.assertEqual(str(np.asarray(payload["source_foot_sole_stick_contract"]).reshape(())), SOURCE_SOLE_STICK_SCHEDULE_CONTRACT)

    def test_training_schema_matches_current_local_inspire_urdf(self):
        root = ET.parse(DEFAULT_G1_DEXTEROUS_URDF).getroot()
        articulated = {str(joint.get("name")) for joint in root.findall("joint") if str(joint.get("type")) != "fixed"}
        self.assertEqual(set(GENERALIZED_JOINT_NAMES), articulated)
        self.assertEqual(len(GENERALIZED_JOINT_NAMES), 53)
        self.assertEqual(len(MIMIC_JOINT_RULES), 12)
        for child, parent, multiplier, offset in MIMIC_JOINT_RULES:
            self.assertIn(child, articulated)
            self.assertIn(parent, articulated)
            self.assertEqual(multiplier, {"thumb_intermediate": 1.6, "thumb_distal": 2.4}.get(child[2:-6], 1.0))
            self.assertEqual(offset, 0.0)
        links = {str(link.get("name")) for link in root.findall("link")}
        self.assertTrue(set(LEFT_TARGET_LINK_NAMES + RIGHT_TARGET_LINK_NAMES) <= links)
        self.assertEqual(LEFT_TARGET_LINK_NAMES, ("L_thumb_proximal_base", "L_thumb_intermediate", "L_index_intermediate", "L_middle_intermediate", "L_ring_intermediate", "L_pinky_intermediate"))
        self.assertEqual(RIGHT_TARGET_LINK_NAMES, ("R_thumb_proximal_base", "R_thumb_intermediate", "R_index_intermediate", "R_middle_intermediate", "R_ring_intermediate", "R_pinky_intermediate"))

    def test_training_schema_records_neutral_macro_and_final_contracts(self):
        self.assertTrue(
            {
                "omomo_split",
                "intermimic_hand_shape_contract",
                "intermimic_fingertip_contract",
                "scene_reconstruction_contract",
                "omomo_micro_applied",
                "omomo_prefinal_hand_pose",
                "omomo_prefinal_finger_max_neutral_deviation",
                "intermimic_body_contact_source",
                "omomo_object_sdf_source",
                "omomo_macro_body_object_collision_mode",
                "omomo_solver_object_geometry_scale",
                "omomo_final_arm_wrist_object_soft_clearance_m",
                "omomo_final_arm_wrist_object_hard_boundary_enabled",
                "omomo_final_object_collision_mode",
                "omomo_final_hand_collision_geometry",
                "omomo_final_wrist_arm_collision_geometry",
            }.issubset(GENERALIZED_PROVENANCE_KEYS)
        )

if __name__ == "__main__":
    unittest.main()
