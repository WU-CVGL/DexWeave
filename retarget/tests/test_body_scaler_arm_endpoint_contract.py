import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from dataset_loader.common_loader import build_environment_pipeline_frame
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from motion.reference_targets import ReferenceTargetBuilder, _knee_flexion_from_points, _semantic_palm_center_world
from retargeting.body_retargeting import BodyRetargeter, _leg_bend_direction_and_observability
from solvers.task_ik_solver import FrameAxisTask, FrameBendBranchTask, FrameBendDirectionTask, FramePointTask, FramePositionTask, FrameRelativePointTask


ROBOT_URDF = Path(DEFAULT_G1_DEXTEROUS_URDF)


def _track(position, frame_count=8):
    out = np.repeat(np.eye(4, dtype=float)[None], frame_count, axis=0)
    out[:, :3, 3] = np.asarray(position, dtype=float)
    return out


def _hand_chain(wrist_position, frame_count=8):
    wrist = np.asarray(wrist_position, dtype=float)
    offsets = {"thumb": (0.03, 0.045, 0.0), "index": (0.06, 0.03, 0.0), "middle": (0.065, 0.01, 0.0), "ring": (0.06, -0.01, 0.0), "pinky": (0.05, -0.03, 0.0)}
    return {finger: {"j1": _track(wrist + np.asarray(offset, dtype=float), frame_count=frame_count)} for finger, offset in offsets.items()}


def _source_sequence(dataset):
    return {
        "source_dataset": dataset,
        "dt": 0.02,
        "l_foot_heading_rad": np.zeros(8),
        "r_foot_heading_rad": np.zeros(8),
        "pelvis_T": _track((0.0, 0.0, 0.90)),
        "torso_T": _track((0.0, 0.0, 1.25)),
        "l_foot_T": _track((0.02, 0.10, 0.03)),
        "r_foot_T": _track((0.02, -0.10, 0.03)),
        "l_toe_base_T": _track((0.12, 0.10, 0.03)),
        "r_toe_base_T": _track((0.12, -0.10, 0.03)),
        "l_toe_tip_T": None,
        "r_toe_tip_T": None,
        "l_shoulder_T": _track((0.0, 0.22, 1.43)),
        "r_shoulder_T": _track((0.0, -0.22, 1.43)),
        "l_elbow_T": _track((0.30, 0.24, 1.30)),
        "r_elbow_T": _track((0.30, -0.24, 1.30)),
        "l_wrist_T": _track((0.53, 0.24, 1.20)),
        "r_wrist_T": _track((0.53, -0.24, 1.20)),
        "l_palm_T": _track((0.55, 0.24, 1.20)),
        "r_palm_T": _track((0.55, -0.24, 1.20)),
        "l_hip_T": _track((0.0, 0.10, 0.84)),
        "r_hip_T": _track((0.0, -0.10, 0.84)),
        "l_knee_T": _track((0.03, 0.10, 0.45)),
        "r_knee_T": _track((0.03, -0.10, 0.45)),
        "l_tips": {},
        "r_tips": {},
        "l_chain": _hand_chain((0.53, 0.24, 1.20)),
        "r_chain": _hand_chain((0.53, -0.24, 1.20)),
        "obj_T": None,
    }




class BodyScalerArmEndpointContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sequences = {dataset: _source_sequence(dataset) for dataset in ("HUMOTO", "OMOMO", "GRAB", "LAFAN1")}
        cls.scalers = {
            dataset: ReferenceTargetBuilder(
                str(ROBOT_URDF),
                wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map(dataset.lower()),
                body_axis_map=np.eye(3, dtype=float),
                sequence_data=sequence,
                reference_sequence_data=sequence,
                source_foot_state_sequence_data=sequence,
            )
            for dataset, sequence in cls.sequences.items()
        }

    def test_every_dataset_declares_the_endpoint_used_by_its_target_contract(self):
        for dataset in ("HUMOTO", "OMOMO", "GRAB"):
            scaler = self.scalers[dataset]
            self.assertEqual(scaler.wrist_source_endpoint_contract, "tracked_hand")
            self.assertEqual(scaler.arm_scale_endpoint_frame, {"l": "L_hand_base_link", "r": "R_hand_base_link"})
            for transform in scaler.arm_endpoint_to_hand.values():
                np.testing.assert_allclose(transform, np.eye(4), atol=0.0, rtol=0.0)
        lafan = self.scalers["LAFAN1"]
        self.assertEqual(lafan.wrist_source_endpoint_contract, "fixed_hand_mount_parent")
        self.assertEqual(lafan.arm_scale_endpoint_frame, {"l": "left_wrist_yaw_link", "r": "right_wrist_yaw_link"})

    def test_humoto_body_axis_is_dataset_fixed(self):
        sequence = _source_sequence("HUMOTO")
        scaler = ReferenceTargetBuilder(str(ROBOT_URDF), wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map("humoto"), sequence_data=sequence, reference_sequence_data=sequence, source_foot_state_sequence_data=sequence)
        np.testing.assert_array_equal(scaler.body_axis_map, ReferenceTargetBuilder.dedicated_body_axis_map("humoto"))
        self.assertEqual(scaler.body_axis_report, {"chosen_kind": "dataset_fixed"})

    def test_articulated_source_palm_semantics_are_mapped_to_the_current_robot_hand(self):
        for dataset in ("HUMOTO", "GRAB"):
            scaler = self.scalers[dataset]
            target = scaler.generate_target_frame(build_environment_pipeline_frame(self.sequences[dataset], 0))
            for side in ("l", "r"):
                source_semantic_world = np.asarray(self.sequences[dataset][f"{side}_wrist_T"][0, :3, :3]) @ scaler.source_hand_semantic_basis_local[side]
                robot_semantic_world = np.asarray(target[f"{side}_wrist_ref"][:3, :3]) @ scaler.hand_semantic_basis_local[side]
                np.testing.assert_allclose(robot_semantic_world, source_semantic_world, atol=1e-12, rtol=0.0)
                source_chain = {finger: {label: poses[0] for label, poses in joints.items()} for finger, joints in self.sequences[dataset][f"{side}_chain"].items()}
                source_palm_world = _semantic_palm_center_world(self.sequences[dataset][f"{side}_wrist_T"][0, :3, 3], source_chain, side)
                robot_palm_world = np.asarray(target[f"{side}_wrist_ref"][:3, 3]) + np.asarray(target[f"{side}_wrist_ref"][:3, :3]) @ scaler.palm_proxy_local[side]
                np.testing.assert_allclose(robot_palm_world, source_palm_world, atol=1e-12, rtol=0.0)

    def test_scaled_arm_segments_match_the_declared_robot_segments(self):
        for dataset in ("HUMOTO", "OMOMO", "GRAB", "LAFAN1"):
            scaler = self.scalers[dataset]
            frame = build_environment_pipeline_frame(self.sequences[dataset], 0)
            if dataset == "OMOMO":
                frame["LeftPalm_T"] = self.sequences[dataset]["l_palm_T"][0]
                frame["RightPalm_T"] = self.sequences[dataset]["r_palm_T"][0]
            target = scaler.generate_target_frame(frame)
            for side in ("l", "r"):
                shoulder_to_elbow = np.linalg.norm(np.asarray(target[f"{side}_elbow_pos"]) - np.asarray(target[f"{side}_shoulder_pos"]))
                endpoint_target = np.asarray(target[f"{side}_arm_endpoint_scaled_pos"], dtype=float)
                elbow_to_endpoint = np.linalg.norm(endpoint_target - np.asarray(target[f"{side}_elbow_pos"]))
                self.assertAlmostEqual(shoulder_to_elbow, scaler.robot_arm_segment_lengths[side]["upper"], places=12)
                self.assertAlmostEqual(elbow_to_endpoint, scaler.robot_arm_segment_lengths[side]["forearm"], places=12)
                if dataset != "OMOMO":
                    mapped_endpoint = np.asarray(target[f"{side}_wrist_scaled_ref"]) @ scaler.arm_hand_to_endpoint[side]
                    np.testing.assert_allclose(mapped_endpoint[:3, 3], endpoint_target, atol=1e-12, rtol=0.0)
                self.assertEqual(target[f"{side}_arm_endpoint_frame"], scaler.arm_scale_endpoint_frame[side])

    def test_lafan_fixed_hand_mount_is_composed_exactly_once(self):
        scaler = self.scalers["LAFAN1"]
        target = scaler.generate_target_frame(build_environment_pipeline_frame(self.sequences["LAFAN1"], 0))
        for side, source_key in (("l", "l_wrist_T"), ("r", "r_wrist_T")):
            mapped_endpoint = np.asarray(self.sequences["LAFAN1"][source_key][0], dtype=float).copy()
            mapped_endpoint[:3, :3] = mapped_endpoint[:3, :3] @ scaler.wrist_axis_map[side]
            np.testing.assert_allclose(np.asarray(target[f"{side}_wrist_ref"], dtype=float) @ scaler.arm_hand_to_endpoint[side], mapped_endpoint, atol=1e-12, rtol=0.0)
            self.assertAlmostEqual(float(np.linalg.norm(scaler.arm_endpoint_to_hand[side][:3, 3])), 0.0415, places=12)

    def test_lafan_arm_targets_have_one_exact_torso_relative_contract(self):
        scaler = self.scalers["LAFAN1"]
        target = scaler.generate_target_frame(build_environment_pipeline_frame(self.sequences["LAFAN1"], 0))
        torso = np.asarray(target["torso_ref"], dtype=float)
        for side in ("l", "r"):
            for world_key, local_key in ((f"{side}_shoulder_pos", f"{side}_shoulder_rel_pos_ref"), (f"{side}_elbow_pos", f"{side}_elbow_rel_pos_ref"), (f"{side}_arm_endpoint_scaled_pos", f"{side}_arm_endpoint_rel_pos_ref")):
                expected = torso[:3, :3].T @ (np.asarray(target[world_key], dtype=float) - torso[:3, 3])
                np.testing.assert_allclose(np.asarray(target[local_key], dtype=float), expected, atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(np.asarray(target[f"{side}_wrist_torso_ref"], dtype=float), np.linalg.solve(torso, np.asarray(target[f"{side}_wrist_scaled_ref"], dtype=float)), atol=1e-12, rtol=0.0)

    def test_lafan_leg_branch_geometry_comes_from_one_source_skeleton(self):
        scaler = self.scalers["LAFAN1"]
        sequence = self.sequences["LAFAN1"]
        target = scaler.generate_target_frame(build_environment_pipeline_frame(sequence, 0))
        for side, source_prefix in (("l", "l"), ("r", "r")):
            branch_hip = np.asarray(target[f"{side}_leg_branch_hip_pos"], dtype=float)
            branch_knee = np.asarray(target[f"{side}_leg_branch_knee_pos"], dtype=float)
            branch_foot = np.asarray(target[f"{side}_leg_branch_foot_pos"], dtype=float)
            source_thigh = sequence[f"{source_prefix}_knee_T"][0, :3, 3] - sequence[f"{source_prefix}_hip_T"][0, :3, 3]
            source_shank = sequence[f"{source_prefix}_foot_T"][0, :3, 3] - sequence[f"{source_prefix}_knee_T"][0, :3, 3]
            np.testing.assert_allclose((branch_knee - branch_hip) / np.linalg.norm(branch_knee - branch_hip), source_thigh / np.linalg.norm(source_thigh), atol=1e-12, rtol=0.0)
            np.testing.assert_allclose((branch_foot - branch_knee) / np.linalg.norm(branch_foot - branch_knee), source_shank / np.linalg.norm(source_shank), atol=1e-12, rtol=0.0)

    def test_cartesian_elbow_tracking_is_not_replaced_by_a_mechanical_phase_equality(self):
        for dataset in ("LAFAN1", "HUMOTO"):
            with self.subTest(dataset=dataset):
                macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=dataset == "LAFAN1")
                source_frame = build_environment_pipeline_frame(self.sequences[dataset], 0)
                source_frame.update(LeftFootHeading_rad=0.0, RightFootHeading_rad=0.0)
                target = self.scalers[dataset].generate_target_frame(source_frame)
                target.update(source_dataset=dataset, frame_dt=0.02, foot_floor_z=np.nan)
                for side in ("l", "r"):
                    target.update({side + "_position_track_mode": "scaled", side + "_position_track_alpha": 0.0, side + "_foot_state": {"sole_stick": False, "support_floor_z": np.nan}})
                q_seed = pin.neutral(macro.model)
                q_seed[:3] = target["pelvis_gt"][:3, 3]
                captured = []

                def body_solve(q, tasks, **kwargs):
                    captured.extend(tasks)
                    return SimpleNamespace(x=q.copy(), success=True, message="captured", cost=0.0, nit=0, history=[])

                def arm_solve(backend, q, tasks, *args, **kwargs):
                    captured.extend(tasks)
                    return SimpleNamespace(x=q.copy(), success=True, message="captured", nit=0)

                with patch.object(macro.stage12_ik, "solve", side_effect=body_solve), patch("retargeting.body_retargeting._solve_macro_arm_configuration", side_effect=arm_solve) as arm_block:
                    macro.solve_frame(q_seed, target)
                elbow_ids = {macro.ids["l_elbow"], macro.ids["r_elbow"]}
                elbow_tasks = [task for task in captured if isinstance(task, FrameRelativePointTask) and task.frame_id in elbow_ids]
                phases = [task for task in captured if isinstance(task, FrameBendBranchTask) and task.endpoint_frame_id in (macro.ids["l_hand"], macro.ids["r_hand"])]
                arm_block.assert_called_once()
                arm_tasks = arm_block.call_args.args[2]
                arm_point_ids = {task.frame_id for task in arm_tasks if isinstance(task, FrameRelativePointTask)}
                self.assertTrue(elbow_ids.issubset(arm_point_ids))
                self.assertFalse(phases)
                for task in elbow_tasks:
                    side = "l" if task.frame_id == macro.ids["l_elbow"] else "r"
                    self.assertEqual(task.weight, 1200.0)
                    if dataset == "LAFAN1":
                        np.testing.assert_array_equal(task.target_local, target[side + "_elbow_rel_pos_ref"])
                    else:
                        torso = target["torso_ref"]
                        np.testing.assert_allclose(task.target_local, torso[:3,:3].T @ (target[side + "_elbow_pos"] - torso[:3,3]), atol=1e-12)
                self.assertEqual(macro.last_debug["data_driven_macro"]["arm_secondary_task_mode"], "torso_relative_elbow_position_soft")

    def test_low_pose_uses_source_knee_flex_until_the_ground_episode(self):
        sequence = _source_sequence("HUMOTO")
        scaler = ReferenceTargetBuilder(str(ROBOT_URDF), wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map("humoto"), body_axis_map=np.eye(3, dtype=float), sequence_data=sequence, reference_sequence_data=sequence, source_foot_state_sequence_data=sequence)
        scaler.sequence_pelvis_ground_support_mask = np.ones((8,), dtype=float)
        scaler.sequence_pelvis_ground_geometry_mask = np.ones((8,), dtype=float)
        for grounded in (False, True):
            scaler.sequence_pelvis_ground_episode_mask = np.full(8, float(grounded))
            target = scaler.generate_target_frame(build_environment_pipeline_frame(sequence, 0))
            for side in ("l", "r"):
                semantic_flex = _knee_flexion_from_points(sequence[f"{side}_hip_T"][0, :3, 3], sequence[f"{side}_knee_T"][0, :3, 3], sequence[f"{side}_foot_T"][0, :3, 3])
                geometric_flex = _knee_flexion_from_points(target[f"{side}_hip_pos"], target[f"{side}_knee_pos"], target[f"{side}_foot_gt"][:3, 3])
                self.assertGreater(abs(semantic_flex - geometric_flex), 0.05)
                self.assertAlmostEqual(target[f"{side}_knee_flex_ref"], geometric_flex if grounded else semantic_flex, places=12)

    def test_robot_only_anatomical_mapping_preserves_foot_heading_and_source_knee_plane(self):
        sequence = _source_sequence("LAFAN1")
        sequence["world_translation_scale_contract"] = "robot_only_global_anatomical"
        sequence["l_toe_base_T"][:, :3, 3] = np.asarray([0.12, 0.18, 0.03], dtype=float)
        sequence["r_toe_base_T"][:, :3, 3] = np.asarray([0.12, -0.18, 0.03], dtype=float)
        scaler = ReferenceTargetBuilder(str(ROBOT_URDF), wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map("lafan1"), body_axis_map=np.eye(3, dtype=float), sequence_data=sequence, reference_sequence_data=sequence, source_foot_state_sequence_data=sequence)
        target = scaler.generate_target_frame(build_environment_pipeline_frame(sequence, 0))
        for side in ("l", "r"):
            foot = np.asarray(target[f"{side}_foot_gt"], dtype=float)
            self.assertAlmostEqual(float(np.arctan2(foot[1, 0], foot[0, 0])), 0.0, places=12)
            bend_direction, observability = _leg_bend_direction_and_observability(target[f"{side}_hip_pos"], target[f"{side}_knee_pos"], foot[:3, 3])
            chord = foot[:3, 3] - np.asarray(target[f"{side}_hip_pos"], dtype=float)
            source_hip, source_knee, source_foot = (sequence[f"{side}_{part}_T"][0, :3, 3] for part in ("hip", "knee", "foot"))
            source_axis = source_foot - source_hip
            source_axis /= np.linalg.norm(source_axis)
            source_bend, _ = _leg_bend_direction_and_observability(source_hip, source_knee, source_foot)
            transport, _ = Rotation.align_vectors([chord / np.linalg.norm(chord)], [source_axis])
            self.assertGreater(observability, 0.0)
            np.testing.assert_allclose(bend_direction, transport.apply(source_bend), atol=1e-12, rtol=0.0)

    def test_leg_bend_direction_has_geometric_observability(self):
        direction, observability = _leg_bend_direction_and_observability(np.asarray([0.0, 0.0, 0.0]), np.asarray([1.0, 1.0, 0.0]), np.asarray([2.0, 0.0, 0.0]))
        np.testing.assert_allclose(direction, np.asarray([0.0, 1.0, 0.0]), atol=1e-12, rtol=0.0)
        self.assertAlmostEqual(observability, 1.0, places=12)
        direction, observability = _leg_bend_direction_and_observability(np.asarray([0.0, 0.0, 0.0]), np.asarray([1.0, 0.0, 0.0]), np.asarray([2.0, 0.0, 0.0]))
        np.testing.assert_allclose(direction, np.zeros((3,), dtype=float), atol=0.0, rtol=0.0)
        self.assertEqual(observability, 0.0)

    def test_full_chain_foot_and_leg_tasks_do_not_leak_into_upper_body(self):
        macro = BodyRetargeter(str(ROBOT_URDF))
        target = self.scalers["HUMOTO"].generate_target_frame(build_environment_pipeline_frame(self.sequences["HUMOTO"], 0))
        target.update({"source_dataset": "HUMOTO", "frame_dt": 0.02, "foot_floor_z": np.nan, "l_position_track_mode": "true", "r_position_track_mode": "true", "l_position_track_alpha": 1.0, "r_position_track_alpha": 1.0, "l_foot_state": {"sole_stick": False, "support_floor_z": np.nan}, "r_foot_state": {"sole_stick": False, "support_floor_z": np.nan}})
        q_seed = pin.neutral(macro.model)
        q_seed[:3] = np.asarray(target["pelvis_gt"][:3, 3], dtype=float)
        q_seed[3:7] = pin.Quaternion(np.asarray(target["pelvis_gt"][:3, :3], dtype=float)).coeffs()
        captured_tasks = []

        def recording_solve(*args, **kwargs):
            captured_tasks.extend(args[1])
            return SimpleNamespace(x=np.asarray(args[0], dtype=float).copy(), success=True, message="captured", cost=0.0, nit=0, history=[])

        macro.stage12_ik.solve = recording_solve
        macro.solve_frame(q_seed, target)
        upper_ids = {int(macro.ids[key]) for key in ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hand", "r_hand")}
        upper_tasks = [task for task in captured_tasks if isinstance(task, (FramePositionTask, FrameAxisTask)) and int(task.frame_id) in upper_ids]
        foot_tasks = [task for task in captured_tasks if isinstance(task, (FramePositionTask, FramePointTask, FrameAxisTask)) and int(task.frame_id) in {int(macro.ids["l_foot"]), int(macro.ids["r_foot"])}]
        bend_tasks = [task for task in captured_tasks if isinstance(task, FrameBendDirectionTask)]
        branch_tasks = [task for task in captured_tasks if isinstance(task, FrameBendBranchTask)]
        self.assertTrue(upper_tasks)
        self.assertTrue(foot_tasks)
        self.assertTrue(bend_tasks)
        self.assertFalse(branch_tasks)
        self.assertTrue(all(task.blocked_v_indices is None for task in upper_tasks))
        self.assertTrue(all(task.blocked_v_indices is None for task in foot_tasks))
        for task in bend_tasks:
            side = "l" if int(task.shoulder_frame_id) == int(macro.ids["l_hip"]) else "r"
            leg_q_indices = macro.leg_q_indices_l if side == "l" else macro.leg_q_indices_r
            leg_v_indices = set(int(value) for value in macro._qidx_to_vidx(leg_q_indices))
            expected_blocked = np.asarray([value for value in range(macro.model.nv) if value not in leg_v_indices], dtype=int)
            np.testing.assert_array_equal(np.asarray(task.blocked_v_indices, dtype=int), expected_blocked)

        captured_tasks.clear()
        ground_target = {**target, "pelvis_ground_episode_w": 1.0}
        macro.solve_frame(q_seed, ground_target)
        ground_branch_tasks = [task for task in captured_tasks if isinstance(task, FrameBendBranchTask)]
        self.assertTrue(ground_branch_tasks)
        self.assertFalse(any(isinstance(task, FrameBendDirectionTask) for task in captured_tasks))
        for task in ground_branch_tasks:
            side = "l" if int(task.shoulder_frame_id) == int(macro.ids["l_hip"]) else "r"
            leg_q_indices = macro.leg_q_indices_l if side == "l" else macro.leg_q_indices_r
            leg_v_indices = set(int(value) for value in macro._qidx_to_vidx(leg_q_indices))
            expected_blocked = np.asarray([value for value in range(macro.model.nv) if value not in leg_v_indices], dtype=int)
            np.testing.assert_array_equal(np.asarray(task.blocked_v_indices, dtype=int), expected_blocked)

if __name__ == "__main__":
    unittest.main()
