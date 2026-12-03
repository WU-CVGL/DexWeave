import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pytest

from dataset_loader.omomo_loader import (
    DEFAULT_INTERMIMIC_ROOT,
    INTERMIMIC_FINGERTIP_CONTRACT,
    INTERMIMIC_FINGERTIP_OFFSETS_M,
    INTERMIMIC_FINGER_JOINTS,
    INTERMIMIC_HAND_SOURCE,
    INTERMIMIC_HAND_SHAPE_CONTRACT,
    INTERMIMIC_PALM_FRAME_AXES,
    INTERMIMIC_PALM_FRAME_SOURCE,
    INTERMIMIC_SMPLH_JOINT_NAMES,
    build_pipeline_frame,
    load_record,
    sequence_data_from_record,
)
from motion.reference_targets import _map_omomo_wrist_and_palm_targets
from retargeting.hand_retargeting import HandRetargeter


class OmomoHandJointTest(unittest.TestCase):
    def test_joblib_record_selection_and_missing_errors(self):
        records = {index: {"seq_name": name, "trans": np.full((2, 3), index, dtype=np.float32), "details": {"index": index}} for index, name in ((7, "named_sequence"), (9, "7"), (11, "13"))}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_diffusion_manip_seq_joints24.p"
            joblib.dump(records, path)
            for selector, expected_index in (("7", 7), ("named_sequence", 7), ("13", 11)):
                with self.subTest(selector=selector):
                    index, record = load_record(directory, "train", selector)
                    self.assertEqual(index, expected_index)
                    self.assertEqual(record["seq_name"], records[index]["seq_name"])
                    self.assertEqual(record["details"], records[index]["details"])
                    np.testing.assert_array_equal(record["trans"], records[index]["trans"])
                    self.assertEqual(record["trans"].dtype, np.dtype(np.float32))
            with self.assertRaises(KeyError) as missing_sequence:
                load_record(directory, "train", "missing_sequence")
            self.assertEqual(missing_sequence.exception.args[0], f"OMOMO sequence not found in {path}: missing_sequence")
            with self.assertRaises(FileNotFoundError) as missing_file:
                load_record(directory, "test", "named_sequence")
            self.assertEqual(missing_file.exception.args[0], f"OMOMO sequence file not found: {Path(directory) / 'test_diffusion_manip_seq_joints24.p'}")

    def test_omomo_target_mapping_keeps_wrist_position_and_explicit_palm_axes(self):
        wrist = np.eye(4, dtype=float)
        wrist[:3, 3] = np.asarray([1.0, 2.0, 3.0])
        palm = np.eye(4, dtype=float)
        palm[:3, :3] = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        palm[:3, 3] = np.asarray([1.1, 2.2, 3.3])
        hand_basis = np.asarray([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        wrist_ref, palm_ref = _map_omomo_wrist_and_palm_targets(wrist, palm, np.eye(3), hand_basis)

        np.testing.assert_allclose(wrist_ref[:3, 3], wrist[:3, 3], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(palm_ref, palm, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(wrist_ref[:3, :3] @ hand_basis, palm_ref[:3, :3], atol=1e-12, rtol=0.0)

    def test_default_intermimic_root_is_repository_local(self):
        self.assertEqual(
            Path(DEFAULT_INTERMIMIC_ROOT),
            Path(__file__).resolve().parents[1] / "data/OMOMO/intermimic",
        )
        self.assertNotIn("holosoma", str(DEFAULT_INTERMIMIC_ROOT).lower())

    def test_sequence_exposes_joint_center_shape_and_distal_capsule_fingertips(self):
        torch = pytest.importorskip("torch")
        frame_count = 2
        rest_offsets = np.zeros((24, 3), dtype=float)
        rest_offsets[10, 0] = 0.1
        rest_offsets[11, 0] = 0.1
        record = {
            "trans": np.zeros((frame_count, 3), dtype=float),
            "root_orient": np.zeros((frame_count, 3), dtype=float),
            "pose_body": np.zeros((frame_count, 63), dtype=float),
            "rest_offsets": rest_offsets,
            "trans2joint": np.zeros(3, dtype=float),
            "obj_rot": np.repeat(
                np.eye(3, dtype=float)[None],
                frame_count,
                axis=0,
            ),
            "obj_trans": np.zeros((frame_count, 3), dtype=float),
            "obj_com_pos": np.zeros((frame_count, 3), dtype=float),
            "obj_scale": np.ones(frame_count, dtype=float),
            "seq_name": "sub1_object_000",
        }
        joints = np.zeros((frame_count, 52, 3), dtype=float)
        joints[:, 4, 0] = 0.1
        joints[:, 8, 0] = 0.1
        root_lateral = {
            "thumb": 0.04,
            "index": 0.03,
            "middle": 0.01,
            "ring": -0.01,
            "pinky": -0.03,
        }
        for side, side_chains in INTERMIMIC_FINGER_JOINTS.items():
            wrist_index = 17 if side == "l" else 36
            joints[:, wrist_index] = np.asarray([0.0, 0.0, 0.0])
            for finger, joint_indices in side_chains.items():
                root_x = 0.025 if finger == "thumb" else 0.05
                for chain_offset, joint_index in enumerate(joint_indices):
                    joints[:, joint_index] = np.asarray(
                        [
                            root_x + 0.02 * chain_offset,
                            root_lateral[finger],
                            0.0,
                        ],
                        dtype=float,
                    )
        tensor = np.zeros((frame_count, 591), dtype=np.float32)
        tensor[:, 162:318] = joints.reshape(frame_count, -1)
        tensor[:, 321:325] = np.asarray([0.0, 0.0, 0.0, 1.0])
        tensor[:, 383:591] = np.tile(
            np.asarray([0.0, 0.0, 0.0, 1.0]),
            (frame_count, 52),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sub1_object_000.pt"
            torch.save(torch.from_numpy(tensor), path)
            sequence = sequence_data_from_record(record, path)

        self.assertEqual(
            sequence["hand_source"],
            INTERMIMIC_HAND_SOURCE,
        )
        self.assertEqual(
            sequence["intermimic_hand_shape_contract"],
            INTERMIMIC_HAND_SHAPE_CONTRACT,
        )
        self.assertEqual(
            sequence["intermimic_fingertip_contract"],
            INTERMIMIC_FINGERTIP_CONTRACT,
        )
        self.assertEqual(
            sequence["intermimic_palm_frame_source"],
            INTERMIMIC_PALM_FRAME_SOURCE,
        )
        self.assertEqual(
            sequence["intermimic_palm_frame_axes"],
            INTERMIMIC_PALM_FRAME_AXES,
        )
        self.assertEqual(
            tuple(sequence["intermimic_joint_names"]),
            INTERMIMIC_SMPLH_JOINT_NAMES,
        )
        self.assertNotIn("l_hand_T", sequence)
        self.assertNotIn("r_hand_T", sequence)
        self.assertNotIn("l_chain", sequence)
        self.assertNotIn("r_chain", sequence)
        expected_palm_rotation = {
            "l": np.column_stack(
                (
                    np.asarray([0.0, 0.0, 1.0]),
                    np.asarray([1.0, 0.0, 0.0]),
                    np.asarray([0.0, 1.0, 0.0]),
                )
            ),
            "r": np.column_stack(
                (
                    np.asarray([0.0, 0.0, -1.0]),
                    np.asarray([1.0, 0.0, 0.0]),
                    np.asarray([0.0, -1.0, 0.0]),
                )
            ),
        }
        for side in ("l", "r"):
            np.testing.assert_allclose(
                sequence[f"{side}_wrist_T"][:, :3, :3],
                np.repeat(expected_palm_rotation[side][None], frame_count, axis=0),
                atol=1e-12,
                rtol=0.0,
            )
            np.testing.assert_allclose(
                sequence[f"{side}_palm_T"][:, :3, 3],
                np.repeat(
                    np.asarray([[0.025, 0.0, 0.0]]),
                    frame_count,
                    axis=0,
                ),
                atol=1e-8,
                rtol=0.0,
            )
            self.assertGreater(
                sequence[f"intermimic_{side}_palm_min_forward_span_m"],
                0.0,
            )
            self.assertGreater(
                sequence[f"intermimic_{side}_palm_min_lateral_span_m"],
                0.0,
            )
            self.assertEqual(
                set(sequence[f"{side}_hand_shape_joints"]),
                {"thumb", "index", "middle", "ring", "pinky"},
            )
            for finger, joint_indices in INTERMIMIC_FINGER_JOINTS[side].items():
                observations = sequence[
                    f"{side}_hand_shape_joints"
                ][finger]
                self.assertEqual(
                    set(observations),
                    {"j1", "j2", "j3"},
                )
                for chain_index, joint_index in enumerate(joint_indices, start=1):
                    np.testing.assert_allclose(
                        observations[
                            f"j{chain_index}"
                        ][:, :3, 3],
                        joints[:, joint_index],
                        atol=1e-8,
                        rtol=0.0,
                    )
                np.testing.assert_allclose(
                    observations["j1"][:, :3, :3],
                    sequence[f"{side}_wrist_T"][:, :3, :3],
                    atol=0.0,
                    rtol=0.0,
                )
                distal_index = int(joint_indices[-1])
                np.testing.assert_allclose(
                    sequence[f"{side}_tips"][finger][:, :3, 3],
                    joints[:, distal_index]
                    + INTERMIMIC_FINGERTIP_OFFSETS_M[side][finger],
                    atol=1e-8,
                    rtol=0.0,
                )
                np.testing.assert_allclose(
                    sequence[f"{side}_tips"][finger][:, :3, :3],
                    np.repeat(
                        np.eye(3, dtype=float)[None],
                        frame_count,
                        axis=0,
                    ),
                    atol=1e-12,
                    rtol=0.0,
                )
        frame = build_pipeline_frame(sequence, 0)
        np.testing.assert_allclose(frame["LeftHand_T"], sequence["l_wrist_T"][0], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(frame["RightHand_T"], sequence["r_wrist_T"][0], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(frame["LeftPalm_T"], sequence["l_palm_T"][0], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(frame["RightPalm_T"], sequence["r_palm_T"][0], atol=0.0, rtol=0.0)
        self.assertEqual(
            set(frame["l_fingers_tips"]),
            {"thumb", "index", "middle", "ring", "pinky"},
        )
        self.assertNotIn("l_fingers_chain", frame)
        self.assertIn("l_hand_shape_joints", frame)

    def test_micro_rejects_omomo_contract(self):
        solver = HandRetargeter.__new__(
            HandRetargeter
        )
        solver.side = "L"
        with self.assertRaisesRegex(ValueError, "must skip Micro"):
            solver.retarget_frame(
                np.zeros(1, dtype=float),
                {
                    "source_dataset": "OMOMO",
                },
            )


if __name__ == "__main__":
    unittest.main()
