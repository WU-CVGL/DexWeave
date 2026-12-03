from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as SciRot

from dataset_loader.lafan1_loader import (
    BVH_CENTIMETER_TO_METER,
    BVH_TO_PROJECT_ROTATION,
    LAFAN1_END_SITE_JOINTS,
    LAFAN1_JOINT_NAMES,
    LAFAN1_PARENTS,
    _continuous_foot_heading_from_rigid_rotation,
    assert_macro_only_sequence,
    build_macro_frame,
    load_bvh_file,
    read_bvh,
)
from motion.source_motion import continuous_single_toe_heading_rad


_OFFSETS = {
    "Hips": (0.0, 0.0, 0.0),
    "LeftUpLeg": (-10.0, 0.0, 10.0),
    "LeftLeg": (-40.0, 0.0, 0.0),
    "LeftFoot": (-40.0, 0.0, 0.0),
    "LeftToe": (0.0, 0.0, -15.0),
    "RightUpLeg": (-10.0, 0.0, -10.0),
    "RightLeg": (-40.0, 0.0, 0.0),
    "RightFoot": (-40.0, 0.0, 0.0),
    "RightToe": (0.0, 0.0, -15.0),
    "Spine": (15.0, 0.0, 0.0),
    "Spine1": (15.0, 0.0, 0.0),
    "Spine2": (15.0, 0.0, 0.0),
    "Neck": (15.0, 0.0, 0.0),
    "Head": (15.0, 0.0, 0.0),
    "LeftShoulder": (10.0, 0.0, 5.0),
    "LeftArm": (0.0, 0.0, 15.0),
    "LeftForeArm": (0.0, 0.0, 25.0),
    "LeftHand": (0.0, 0.0, 25.0),
    "RightShoulder": (10.0, 0.0, -5.0),
    "RightArm": (0.0, 0.0, -15.0),
    "RightForeArm": (0.0, 0.0, -25.0),
    "RightHand": (0.0, 0.0, -25.0),
}


def _synthetic_lafan1_bvh(end_site_offset: float = 0.0) -> str:
    children = {idx: [] for idx in range(len(LAFAN1_JOINT_NAMES))}
    for joint_idx, parent_idx in enumerate(LAFAN1_PARENTS):
        if int(parent_idx) >= 0:
            children[int(parent_idx)].append(joint_idx)

    lines = ["HIERARCHY"]

    def emit_joint(joint_idx: int, indent: str) -> None:
        name = LAFAN1_JOINT_NAMES[joint_idx]
        label = "ROOT" if joint_idx == 0 else "JOINT"
        lines.append(f"{indent}{label} {name}")
        lines.append(f"{indent}{{")
        x, y, z = _OFFSETS[name]
        lines.append(f"{indent}  OFFSET {x} {y} {z}")
        channels = (
            "6 Xposition Yposition Zposition Zrotation Yrotation Xrotation"
            if joint_idx == 0
            else "3 Zrotation Yrotation Xrotation"
        )
        lines.append(f"{indent}  CHANNELS {channels}")
        for child_idx in children[joint_idx]:
            emit_joint(child_idx, indent + "  ")
        if name in LAFAN1_END_SITE_JOINTS:
            lines.extend(
                (
                    f"{indent}  End Site",
                    f"{indent}  {{",
                    (
                        f"{indent}    OFFSET {end_site_offset} "
                        f"{end_site_offset} {end_site_offset}"
                    ),
                    f"{indent}  }}",
                )
            )
        lines.append(f"{indent}}}")

    emit_joint(0, "")
    channel_count = 6 + 3 * (len(LAFAN1_JOINT_NAMES) - 1)
    frame_0 = np.zeros((channel_count,), dtype=float)
    frame_1 = np.zeros((channel_count,), dtype=float)
    frame_0[1] = 100.0
    frame_1[0] = 10.0
    frame_1[1] = 100.0
    frame_0[3:6] = np.asarray([90.0, 0.0, 180.0])
    frame_1[3:6] = np.asarray([90.0, 0.0, 180.0])
    for foot_name in ("LeftFoot", "RightFoot"):
        rotation_start = 6 + 3 * (LAFAN1_JOINT_NAMES.index(foot_name) - 1)
        frame_0[rotation_start] = 90.0
        frame_1[rotation_start] = 90.0
    left_hand_rotation_start = 6 + 3 * (
        LAFAN1_JOINT_NAMES.index("LeftHand") - 1
    )
    frame_1[left_hand_rotation_start] = 30.0
    lines.extend(
        (
            "MOTION",
            "Frames: 2",
            "Frame Time: 0.033333",
            " ".join(str(value) for value in frame_0),
            " ".join(str(value) for value in frame_1),
        )
    )
    return "\n".join(lines) + "\n"


class Lafan1DataTest(unittest.TestCase):
    def test_foot_pitch_through_vertical_does_not_become_yaw(self):
        pitch = np.deg2rad(np.linspace(40.0, 140.0, 11))
        local_pitch = SciRot.from_rotvec(
            pitch[:, None] * np.asarray([0.0, 0.0, 1.0], dtype=float)
        ).as_matrix()
        rotations = np.einsum(
            "ij,tjk->tik",
            BVH_TO_PROJECT_ROTATION,
            local_pitch,
        )
        toe_offset = np.asarray([1.0, 0.0, 0.0], dtype=float)
        toe_direction = np.einsum("tij,j->ti", rotations, toe_offset)

        projected_toe_heading = continuous_single_toe_heading_rad(
            np.zeros_like(toe_direction),
            toe_direction,
        )
        rigid_heading = _continuous_foot_heading_from_rigid_rotation(
            rotations,
            toe_offset,
        )

        self.assertGreater(np.ptp(projected_toe_heading), np.deg2rad(170.0))
        np.testing.assert_allclose(rigid_heading, 0.0, atol=1e-12, rtol=0.0)

    def test_upside_down_foot_uses_toe_heading_to_fix_the_nonunique_planar_yaw(self):
        rotation = np.asarray([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]], dtype=float)
        heading = _continuous_foot_heading_from_rigid_rotation(rotation, np.asarray([1.0, 0.0, 0.0], dtype=float))
        np.testing.assert_allclose(heading, 0.0, atol=1e-12, rtol=0.0)

    def test_strict_parser_preserves_rigid_hand_motion_and_macro_contract(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "walk1_subject1.bvh"
            path.write_text(_synthetic_lafan1_bvh(), encoding="utf-8")

            raw = read_bvh(path)
            sequence = load_bvh_file(path)

        self.assertEqual(raw.joint_names, LAFAN1_JOINT_NAMES)
        self.assertTrue(np.array_equal(raw.parents, LAFAN1_PARENTS))
        self.assertEqual(raw.frame_count, 2)
        self.assertAlmostEqual(raw.frame_time, 0.033333)
        self.assertEqual(sequence["source_dataset"], "LAFAN1")
        self.assertEqual(sequence["world_translation_scale_contract"], "robot_only_global_anatomical")
        self.assertEqual(sequence["source_seq_name"], "walk1_subject1")
        self.assertEqual(sequence["source_subject"], "1")
        self.assertAlmostEqual(
            sequence["unit_scale"],
            BVH_CENTIMETER_TO_METER,
        )
        self.assertTrue(
            np.allclose(
                sequence["pelvis_T"][1, :3, 3]
                - sequence["pelvis_T"][0, :3, 3],
                np.asarray([0.1, 0.0, 0.0]),
                atol=1e-12,
                rtol=0.0,
            )
        )
        self.assertFalse(
            np.allclose(
                sequence["l_wrist_T"][0, :3, :3],
                sequence["l_wrist_T"][1, :3, :3],
            )
        )
        self.assertIsNone(sequence["l_toe_tip_T"])
        self.assertIsNone(sequence["r_toe_tip_T"])
        macro_frame = build_macro_frame(sequence, 1)
        np.testing.assert_array_equal(macro_frame["L_Hip_T"], sequence["l_hip_T"][1])
        np.testing.assert_array_equal(macro_frame["R_Hip_T"], sequence["r_hip_T"][1])
        self.assertTrue(
            np.allclose(
                sequence["initial_heading_forward"],
                np.asarray([1.0, 0.0, 0.0]),
                atol=1e-12,
                rtol=0.0,
            )
        )
        assert_macro_only_sequence(sequence)
        self.assertFalse(
            any(
                token in key.lower()
                for key in sequence
                for token in ("thumb", "index", "finger", "pinky")
            )
        )

    def test_nonzero_leaf_end_site_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "walk1_subject1.bvh"
            path.write_text(
                _synthetic_lafan1_bvh(end_site_offset=1.0),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "End Site OFFSET"):
                read_bvh(path)


if __name__ == "__main__":
    unittest.main()
