import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataset_loader.omomo_loader import (
    OMOMO_G1_TARGET_HEIGHT_M,
    OMOMO_SCENE_RECONSTRUCTION_CONTRACT,
    omniretarget_height_scale,
    object_geometry_parts,
    reconstruct_scene_for_robot,
)


def _poses(positions: np.ndarray) -> np.ndarray:
    positions = np.asarray(positions, dtype=float)
    result = np.repeat(
        np.eye(4, dtype=float)[None],
        positions.shape[0],
        axis=0,
    )
    result[:, :3, 3] = positions
    return result


class OmomoSceneReconstructionTest(unittest.TestCase):
    def _sequence(self) -> dict:
        pelvis_pos = np.asarray(
            [
                [1.0, 2.0, 1.00],
                [1.5, 2.3, 1.10],
                [2.0, 2.6, 1.20],
            ],
            dtype=float,
        )
        object_com = np.asarray(
            [
                [3.0, 4.0, 0.50],
                [4.0, 5.0, 1.50],
                [5.0, 6.0, 0.70],
            ],
            dtype=float,
        )
        object_origin_offset = np.asarray(
            [0.10, -0.04, -0.20],
            dtype=float,
        )
        object_origin = object_com - object_origin_offset[None]
        hand_offset = np.asarray([0.28, -0.12, 0.08], dtype=float)
        hand_pos = object_com + hand_offset[None]
        toe_pos = np.asarray(
            [
                [0.8, 1.9, 0.02],
                [1.3, 2.2, 0.12],
                [1.8, 2.5, 0.02],
            ],
            dtype=float,
        )
        foot_pos = toe_pos + np.asarray([0.0, 0.0, 0.03])
        bottom_pos = object_origin + np.asarray([0.0, -0.25, 0.0])

        joints = np.repeat(pelvis_pos[:, None], 52, axis=1)
        for joint_idx in range(52):
            joints[:, joint_idx, 0] += 0.01 * joint_idx
        for joint_idx in tuple(range(17, 33)) + tuple(range(36, 52)):
            joints[:, joint_idx] = (
                hand_pos
                + np.asarray([0.001 * joint_idx, 0.0, 0.0])
            )

        body_keys = {
            "pelvis_T": _poses(pelvis_pos),
            "torso_T": _poses(
                pelvis_pos + np.asarray([0.0, 0.0, 0.35])
            ),
            "head_T": _poses(
                pelvis_pos + np.asarray([0.0, 0.0, 0.70])
            ),
            "l_foot_T": _poses(foot_pos),
            "r_foot_T": _poses(
                foot_pos + np.asarray([0.0, -0.20, 0.0])
            ),
            "l_toe_base_T": _poses(toe_pos),
            "r_toe_base_T": _poses(
                toe_pos + np.asarray([0.0, -0.20, 0.0])
            ),
            "l_shoulder_T": _poses(
                pelvis_pos + np.asarray([0.0, 0.20, 0.45])
            ),
            "r_shoulder_T": _poses(
                pelvis_pos + np.asarray([0.0, -0.20, 0.45])
            ),
            "l_elbow_T": _poses(
                pelvis_pos + np.asarray([0.25, 0.20, 0.30])
            ),
            "r_elbow_T": _poses(
                pelvis_pos + np.asarray([0.25, -0.20, 0.30])
            ),
            "l_hip_T": _poses(
                pelvis_pos + np.asarray([0.0, 0.10, -0.10])
            ),
            "r_hip_T": _poses(
                pelvis_pos + np.asarray([0.0, -0.10, -0.10])
            ),
            "l_knee_T": _poses(
                pelvis_pos + np.asarray([0.10, 0.10, -0.45])
            ),
            "r_knee_T": _poses(
                pelvis_pos + np.asarray([0.10, -0.10, -0.45])
            ),
        }
        hand_pose = _poses(hand_pos)
        hand_shape = {
            "thumb": {
                "j1": _poses(hand_pos + np.asarray([0.02, 0.0, 0.0])),
                "j2": _poses(hand_pos + np.asarray([0.03, 0.0, 0.0])),
                "j3": _poses(hand_pos + np.asarray([0.04, 0.0, 0.0])),
            }
        }
        fingertips = {
            "thumb": _poses(
                hand_pos + np.asarray([0.055, 0.004, -0.006])
            )
        }
        object_pose = _poses(object_origin)
        bottom_pose = _poses(bottom_pos)
        return {
            "source_dataset": "OMOMO",
            "source_seq_name": "sub8_largebox_026",
            "object_name": "largebox",
            "obj_com_pos": object_com.copy(),
            "obj_T": object_pose,
            "obj_bottom_T": bottom_pose,
            "obj_scale": np.full(3, 0.35, dtype=float),
            "scene_object_T": np.stack(
                [object_pose, bottom_pose],
                axis=0,
            ),
            "scene_object_scale": np.full(
                (2, 3),
                0.35,
                dtype=float,
            ),
            "intermimic_joints_52": joints,
            "l_wrist_T": hand_pose,
            "r_wrist_T": hand_pose,
            "l_palm_T": hand_pose,
            "r_palm_T": hand_pose,
            "l_hand_shape_joints": hand_shape,
            "r_hand_shape_joints": hand_shape,
            "l_tips": fingertips,
            "r_tips": fingertips,
            **body_keys,
        }

    def test_matches_omniretarget_direct_scaling(self):
        source = self._sequence()
        source_copy = {
            "pelvis_T": source["pelvis_T"].copy(),
            "obj_T": source["obj_T"].copy(),
            "l_wrist_T": source["l_wrist_T"].copy(),
        }
        result = reconstruct_scene_for_robot(
            source,
            target_robot_height_m=OMOMO_G1_TARGET_HEIGHT_M,
        )
        scale = omniretarget_height_scale("sub8_largebox_026")

        self.assertTrue(result["scene_reconstruction_applied"])
        self.assertTrue(
            result["scene_physical_object_scale_unchanged"]
        )
        self.assertEqual(
            result["scene_reconstruction_contract"],
            "omniretarget_preprocess_motion_data",
        )
        self.assertEqual(OMOMO_SCENE_RECONSTRUCTION_CONTRACT, "omniretarget_preprocess_motion_data")
        self.assertAlmostEqual(result["scene_scale"], scale)
        np.testing.assert_array_equal(
            result["scene_xy_scale_origin"],
            np.zeros(2, dtype=float),
        )

        ground_z = 0.02
        for key in (
            "pelvis_T",
            "l_wrist_T",
            "r_wrist_T",
            "l_palm_T",
            "r_palm_T",
        ):
            expected = source[key][:, :3, 3].copy()
            expected[:, 2] -= ground_z
            expected *= scale
            np.testing.assert_allclose(
                result[key][:, :3, 3],
                expected,
                atol=1e-12,
                rtol=0.0,
            )
        expected_joints = source["intermimic_joints_52"].copy()
        expected_joints[:, :, 2] -= ground_z
        expected_joints *= scale
        np.testing.assert_allclose(
            result["intermimic_joints_52"],
            expected_joints,
            atol=1e-12,
            rtol=0.0,
        )
        for side in ("l", "r"):
            expected_tip = source[f"{side}_tips"]["thumb"][
                :, :3, 3
            ].copy()
            expected_tip[:, 2] -= ground_z
            expected_tip *= scale
            np.testing.assert_allclose(
                result[f"{side}_tips"]["thumb"][:, :3, 3],
                expected_tip,
                atol=1e-12,
                rtol=0.0,
            )
            for label in ("j1", "j2", "j3"):
                expected = source[f"{side}_hand_shape_joints"]["thumb"][label][
                    :, :3, 3
                ].copy()
                expected[:, 2] -= ground_z
                expected *= scale
                np.testing.assert_allclose(
                    result[f"{side}_hand_shape_joints"]["thumb"][label][
                        :, :3, 3
                    ],
                    expected,
                    atol=1e-12,
                    rtol=0.0,
                )

        for side in ("l", "r"):
            source_arm_lengths = (
                np.linalg.norm(
                    source[f"{side}_shoulder_T"][:, :3, 3]
                    - source[f"{side}_elbow_T"][:, :3, 3],
                    axis=1,
                )
                + np.linalg.norm(
                    source[f"{side}_elbow_T"][:, :3, 3]
                    - source[f"{side}_wrist_T"][:, :3, 3],
                    axis=1,
                )
            )
            self.assertAlmostEqual(
                result[f"{side}_arm_scale_reference_length_m"],
                scale * float(np.median(source_arm_lengths)),
            )

        source_obj = source["obj_T"][:, :3, 3]
        expected_obj = source_obj.copy()
        expected_obj[:, :2] *= scale
        expected_obj[:, 2] = (
            source_obj[0, 2]
            + scale * (source_obj[:, 2] - source_obj[0, 2])
        )
        np.testing.assert_allclose(
            result["obj_T"][:, :3, 3],
            expected_obj,
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            result["obj_com_pos"] - result["obj_T"][:, :3, 3],
            source["obj_com_pos"] - source["obj_T"][:, :3, 3],
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_array_equal(
            result["scene_object_scale"],
            source["scene_object_scale"],
        )
        np.testing.assert_array_equal(
            result["obj_scale"],
            source["obj_scale"],
        )
        np.testing.assert_array_equal(
            result["obj_demo_scale"],
            source["obj_scale"],
        )
        np.testing.assert_array_equal(
            result["scene_object_demo_scale"],
            source["scene_object_scale"],
        )
        self.assertEqual(result["scene_demo_object_scale_factor"], 1.0)
        np.testing.assert_allclose(
            result["scene_object_T"][1, :, :2, 3]
            - result["scene_object_T"][0, :, :2, 3],
            scale
            * (
                source["scene_object_T"][1, :, :2, 3]
                - source["scene_object_T"][0, :, :2, 3]
            ),
            atol=1e-12,
            rtol=0.0,
        )

        for key, value in source_copy.items():
            np.testing.assert_array_equal(source[key], value)

    def test_rejects_non_omomo_data(self):
        source = self._sequence()
        source["source_dataset"] = "HUMOTO"
        with self.assertRaisesRegex(
            ValueError,
            "only accepts OMOMO",
        ):
            reconstruct_scene_for_robot(
                source,
                target_robot_height_m=OMOMO_G1_TARGET_HEIGHT_M,
            )

    def test_matches_omniretarget_mat_height_rule(self):
        source = self._sequence()
        source["l_toe_base_T"][:, 2, 3] = 0.15
        source["r_toe_base_T"][:, 2, 3] = 0.15
        result = reconstruct_scene_for_robot(
            source,
            target_robot_height_m=OMOMO_G1_TARGET_HEIGHT_M,
        )
        scale = omniretarget_height_scale("sub8_largebox_026")
        self.assertAlmostEqual(result["scene_ground_z"], 0.05)
        np.testing.assert_allclose(
            result["pelvis_T"][:, 2, 3],
            scale * (source["pelvis_T"][:, 2, 3] - 0.05),
            atol=1e-12,
            rtol=0.0,
        )

    def test_source_contact_geometry_preserves_physical_object_size(self):
        source = reconstruct_scene_for_robot(
            self._sequence(),
            target_robot_height_m=OMOMO_G1_TARGET_HEIGHT_M,
        )
        with tempfile.TemporaryDirectory() as directory:
            mesh_dir = Path(directory) / "captured_objects"
            mesh_dir.mkdir()
            for suffix in ("top", "bottom"):
                (
                    mesh_dir
                    / f"largebox_cleaned_simplified_{suffix}.obj"
                ).touch()
            physical = object_geometry_parts(
                directory,
                source,
                geometry_space="physical",
            )
            demo = object_geometry_parts(
                directory,
                source,
                geometry_space="demo",
            )

        np.testing.assert_allclose(
            physical[0]["scales"],
            source["obj_scale"],
            atol=0.0,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            demo[0]["scales"],
            source["obj_scale"],
            atol=0.0,
            rtol=0.0,
        )
        self.assertEqual(physical[0]["geometry_space"], "physical")
        self.assertEqual(demo[0]["geometry_space"], "demo")


if __name__ == "__main__":
    unittest.main()
