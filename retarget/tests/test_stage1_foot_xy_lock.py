import unittest
from pathlib import Path
from unittest.mock import patch

import mink
import mujoco
import numpy as np
import pinocchio as pin

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import OMNIRETARGET_G1_OFFICIAL_TOE_POINT_LOCAL_M, BodyRetargeter, _equality_projection_active_pin_velocity_indices, _hard_foot_xy_lock_requested
from motion.foot_state_utils import (
    FOOT_STATIONARY_XY_COMPARISON_EPSILON_M,
    FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M,
    SOURCE_FOOT_STATE_CONTRACT,
    _foot_sequence_state,
    _minimum_true_run_mask,
    annotate_targets_with_foot_states,
    apply_source_foot_state_semantics,
    build_source_foot_state_targets,
    foot_xy_lock_requested,
    sole_stick_episode_schedule,
    sole_stick_schedule_payload,
    transport_contact_points_from_episode_anchor,
    validate_sole_stick_episode_tracks,
)
from solvers.mujoco_mink_ik_solver import (
    MujocoGeomSelfCollisionLimit,
    MujocoMinkStage12Solver,
    PrimitiveCollisionShape,
    PrimitiveGroundCollisionLimit,
    _FramePlanarTask,
)
from solvers.task_ik_solver import JointPostureTask


class FootStateSpeedUnitsTest(unittest.TestCase):
    def test_source_foot_state_is_invariant_to_retargeted_trajectory_scale(self):
        frame_count = 20
        source = {"source_dataset": "HUMOTO", "dt": 0.02}
        for key in ("pelvis_T", "torso_T", "l_knee_T", "r_knee_T", "l_foot_T", "r_foot_T", "l_toe_base_T", "r_toe_base_T"):
            source[key] = np.repeat(np.eye(4, dtype=float)[None], frame_count, axis=0)
        source["pelvis_T"][:, 2, 3] = 0.90
        source["torso_T"][:, 2, 3] = 1.20
        for side, lateral in (("l", 0.10), ("r", -0.10)):
            source[f"{side}_knee_T"][:, 1, 3] = lateral
            source[f"{side}_knee_T"][:, 2, 3] = 0.45
            source[f"{side}_foot_T"][:, 1, 3] = lateral
            source[f"{side}_foot_T"][:, 2, 3] = 0.08
            source[f"{side}_toe_base_T"][:, 1, 3] = lateral

        source_states = build_source_foot_state_targets(source)
        schedules = []
        for target_step in (0.0, 0.02):
            targets = []
            for frame_index in range(frame_count):
                foot = np.eye(4, dtype=float)
                foot[0, 3] = target_step * frame_index
                pelvis = np.eye(4, dtype=float)
                pelvis[2, 3] = 0.90
                targets.append({"l_foot_contact_gt": foot.copy(), "r_foot_contact_gt": foot.copy(), "l_foot_gt": foot.copy(), "r_foot_gt": foot.copy(), "pelvis_gt": pelvis.copy(), "torso_gt": pelvis.copy()})
            annotate_targets_with_foot_states(targets, dt=0.02)
            target_derived_schedule = np.asarray([target["l_foot_state"]["sole_stick"] for target in targets], dtype=bool)
            target_support_floor_z = float(targets[5]["l_foot_state"]["support_floor_z"])
            apply_source_foot_state_semantics(targets, source_states, np.arange(frame_count, dtype=int))
            schedules.append(np.asarray([target["l_foot_state"]["sole_stick"] for target in targets], dtype=bool))
            self.assertTrue(all(target["source_foot_state_contract"] == SOURCE_FOOT_STATE_CONTRACT for target in targets))
            self.assertEqual(targets[5]["l_foot_state"]["support_floor_z"], target_support_floor_z)
            if target_step > 0.0:
                self.assertFalse(np.any(target_derived_schedule))
                np.testing.assert_allclose(targets[5]["l_foot_state"]["target_delta_pos"], np.asarray([target_step, 0.0, 0.0]), atol=1e-12, rtol=0.0)
        self.assertTrue(np.all(schedules[0]))
        np.testing.assert_array_equal(schedules[0], schedules[1])

    def test_saved_schedule_rejects_target_derived_foot_state(self):
        foot = np.eye(4, dtype=float)
        pelvis = np.eye(4, dtype=float)
        pelvis[2, 3] = 0.90
        targets = [{"l_foot_contact_gt": foot.copy(), "r_foot_contact_gt": foot.copy(), "l_foot_gt": foot.copy(), "r_foot_gt": foot.copy(), "pelvis_gt": pelvis.copy(), "torso_gt": pelvis.copy()} for _ in range(8)]
        annotate_targets_with_foot_states(targets, dt=0.02)
        with self.assertRaisesRegex(ValueError, "raw source foot trajectories"):
            sole_stick_schedule_payload(targets)

    def test_hard_sole_lock_requires_persistent_contiguous_evidence(self):
        candidate = np.asarray([False, True, True, False, True, True, True, True, True, True, False], dtype=bool)
        np.testing.assert_array_equal(_minimum_true_run_mask(candidate, 6), np.asarray([False, False, False, False, True, True, True, True, True, True, False], dtype=bool))

    def test_sliding_ground_contact_is_not_frozen_or_hard_locked(self):
        targets = []
        for frame_index in range(20):
            foot = np.eye(4, dtype=float)
            foot[0, 3] = 0.2 * 0.02 * frame_index
            pelvis = np.eye(4, dtype=float)
            pelvis[2, 3] = 0.9
            targets.append({"l_foot_contact_gt": foot.copy(), "r_foot_contact_gt": foot.copy(), "l_foot_gt": foot.copy(), "r_foot_gt": foot.copy(), "pelvis_gt": pelvis.copy(), "torso_gt": pelvis.copy()})

        annotate_targets_with_foot_states(targets, dt=0.02)

        self.assertTrue(all(not target["l_foot_state"]["stationary_support"] for target in targets[1:]))
        self.assertTrue(all(not target["l_foot_state"]["sole_stick"] for target in targets))
        output_x = np.asarray([target["l_foot_contact_gt"][0, 3] for target in targets], dtype=float)
        np.testing.assert_allclose(np.diff(output_x), 0.004, atol=1e-12, rtol=0.0)

    def test_lafan_contact_targets_preserve_the_source_motion(self):
        targets = []
        source_x = 0.002 * np.arange(20, dtype=float)
        for x in source_x:
            foot = np.eye(4, dtype=float)
            foot[0, 3] = float(x)
            pelvis = np.eye(4, dtype=float)
            pelvis[2, 3] = 0.9
            targets.append({"source_dataset": "LAFAN1", "l_foot_contact_gt": foot.copy(), "r_foot_contact_gt": foot.copy(), "l_foot_gt": foot.copy(), "r_foot_gt": foot.copy(), "pelvis_gt": pelvis.copy(), "torso_gt": pelvis.copy()})

        annotate_targets_with_foot_states(targets, dt=0.02)

        np.testing.assert_allclose(np.asarray([target["l_foot_contact_gt"][0, 3] for target in targets]), source_x, atol=0.0, rtol=0.0)

    def test_lafan_promotes_sole_stick_to_a_hard_lock(self):
        support_aware = {"foot_optimization_contract": "support_aware", "l_foot_state": {"sole_stick": True}}

        self.assertTrue(_hard_foot_xy_lock_requested(support_aware, "l"))

    def test_humoto_support_aware_uses_the_metric_toe_as_a_hard_xy_constraint(self):
        macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)
        q_seed = pin.neutral(macro.model)
        q_seed[2] = 0.82
        pin.forwardKinematics(macro.model, macro.data, q_seed)
        pin.updateFramePlacements(macro.model, macro.data)

        def pose(key):
            return macro.data.oMf[macro.ids[key]].homogeneous.copy()

        def position(key):
            return macro.data.oMf[macro.ids[key]].translation.copy()

        l_foot_source = pose("l_foot")
        l_sole_world = l_foot_source[:3, 3] + l_foot_source[:3, :3] @ np.asarray(macro.sole_center_local["l"], dtype=float)
        l_foot_source[:3, :3] = l_foot_source[:3, :3] @ pin.AngleAxis(np.deg2rad(30.0), np.asarray([0.0, 1.0, 0.0])).matrix()
        l_foot_source[:3, 3] = l_sole_world - l_foot_source[:3, :3] @ np.asarray(macro.sole_center_local["l"], dtype=float)
        l_foot_contact = pose("l_foot")
        l_foot_contact[:3, 3] = l_sole_world
        targets = {
            "source_dataset": "HUMOTO",
            "body_object_contact_frame_index": 0,
            "foot_optimization_contract": "support_aware",
            "frame_dt": 0.02,
            "foot_floor_z": 0.0,
            "pelvis_gt": pose("pelvis"),
            "torso_gt": pose("torso"),
            "l_foot_gt": l_foot_source,
            "r_foot_gt": pose("r_foot"),
            "l_foot_contact_gt": l_foot_contact,
            "r_foot_contact_gt": pose("r_foot"),
            "l_wrist_ref": pose("l_hand"),
            "r_wrist_ref": pose("r_hand"),
            "l_wrist_scaled_ref": pose("l_hand"),
            "r_wrist_scaled_ref": pose("r_hand"),
            "l_position_track_mode": "scaled",
            "r_position_track_mode": "scaled",
            "l_position_track_alpha": 0.0,
            "r_position_track_alpha": 0.0,
            "l_foot_state": {"sole_stick": True, "support_floor_z": 0.0, "contact_w": 1.0, "support_w": 1.0, "stance_w": 1.0, "settle_w": 1.0},
            "r_foot_state": {"sole_stick": False, "support_floor_z": 0.0},
            "pelvis_ground_support_w": 1.0,
            "pelvis_ground_episode_w": 1.0,
            "pelvis_ground_geometry_w": 1.0,
        }
        for key in ("l_hip", "r_hip", "l_knee", "r_knee", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow"):
            targets[f"{key}_pos"] = position(key)
        for side in ("l", "r"):
            targets[f"{side}_knee_flex_ref"] = float(q_seed[int(macro.qidx[f"{side}_knee"])])
        torso_pose = pose("torso")
        torso_rotation = np.asarray(torso_pose[:3, :3], dtype=float)
        torso_translation = np.asarray(torso_pose[:3, 3], dtype=float)
        for side, endpoint_frame in (("l", "left_wrist_yaw_link"), ("r", "right_wrist_yaw_link")):
            endpoint_id = macro.model.getFrameId(endpoint_frame)
            endpoint_position = np.asarray(macro.data.oMf[endpoint_id].translation, dtype=float)
            targets[f"{side}_arm_endpoint_scaled_pos"] = endpoint_position
            targets[f"{side}_arm_endpoint_frame"] = endpoint_frame
            targets[f"{side}_shoulder_rel_pos_ref"] = torso_rotation.T @ (np.asarray(targets[f"{side}_shoulder_pos"], dtype=float) - torso_translation)
            targets[f"{side}_elbow_rel_pos_ref"] = torso_rotation.T @ (np.asarray(targets[f"{side}_elbow_pos"], dtype=float) - torso_translation)
            targets[f"{side}_arm_endpoint_rel_pos_ref"] = torso_rotation.T @ (endpoint_position - torso_translation)
            targets[f"{side}_wrist_torso_ref"] = np.linalg.solve(torso_pose, np.asarray(targets[f"{side}_wrist_scaled_ref"], dtype=float))

        stage12_solve = macro.stage12_ik.solve
        solve_limit_calls = []
        equality_constraint_calls = []
        def recording_solve(*args, **kwargs):
            solve_limit_calls.append(tuple(limit for key in ("extra_limits", "feasibility_limits", "termination_feasibility_limits") for limit in kwargs.get(key, ())))
            equality_constraint_calls.append(tuple(kwargs.get("equality_constraints", ())))
            return stage12_solve(*args, **kwargs)
        macro.stage12_ik.solve = recording_solve
        q_result = macro.solve_frame(q_seed, targets)
        q_result = macro.solve_frame(q_result, targets)
        debug = macro.last_debug["data_driven_macro"]
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(q_result))

        self.assertTrue(debug["ground_collision_enforced"])
        self.assertTrue(debug["pelvis_ground_friction"]["requested"])
        self.assertFalse(debug["pelvis_ground_friction"]["active"])
        self.assertTrue(debug["foot_xy_lock"]["l"]["requested"])
        self.assertTrue(debug["foot_xy_lock"]["l"]["active"])
        self.assertEqual(debug["foot_xy_lock"]["l"]["point_mode"], "official_toe")
        np.testing.assert_array_equal(macro._foot_xy_lock_local_offsets("l", "official_toe")[0], np.asarray(OMNIRETARGET_G1_OFFICIAL_TOE_POINT_LOCAL_M, dtype=float))
        self.assertTrue(any(constraints for constraints in equality_constraint_calls))
        self.assertTrue(np.all(np.isfinite(debug["foot_target"]["l"]["sole_pose"])))
        self.assertLess(float((l_foot_source[:3, :3] @ (np.asarray(macro.toe_off["l"], dtype=float) - np.asarray(macro.heel_off["l"], dtype=float)))[2]), -0.08)
        np.testing.assert_allclose(debug["foot_target"]["l"]["sole_pose"][:3, :3], l_foot_source[:3, :3], atol=1e-12, rtol=0.0)
        self.assertTrue(solve_limit_calls)
        self.assertTrue(any(isinstance(limit, MujocoGeomSelfCollisionLimit) for limits in solve_limit_calls for limit in limits))
        self.assertGreaterEqual(macro.stage1_ground_collision_limit.minimum_margin(macro.stage12_ik.configuration), -1e-6)

        prior_sole = macro.stage12_ik.frame_points_world(q_result, macro.ids["l_foot"], (macro.sole_center_local["l"],))[0]
        displaced_soft_foot = l_foot_source.copy()
        displaced_soft_foot[0, 3] += 0.07
        ground_release = {**targets, "l_foot_gt": displaced_soft_foot, "l_foot_state": {**targets["l_foot_state"], "sole_stick": False}}
        q_result = macro.solve_frame(q_result, ground_release, [q_result])
        release_debug = macro.last_debug["data_driven_macro"]
        self.assertFalse(release_debug["foot_xy_lock"]["l"]["active"])
        np.testing.assert_allclose(release_debug["foot_target"]["l"]["sole_pose"][:2, 3], prior_sole[:2], atol=1e-12, rtol=0.0)

        l_foot_swing = l_foot_source.copy()
        l_foot_swing[2, 3] += 0.12
        swing_targets = {**targets, "l_foot_gt": l_foot_swing, "l_foot_state": {"sole_stick": False, "contact_w": 0.0, "support_w": 0.0, "stance_w": 0.0, "motion_w": 1.0, "swing_w": 1.0}, "pelvis_ground_support_w": 0.0, "pelvis_ground_episode_w": 0.0, "pelvis_ground_geometry_w": 0.0}
        macro.solve_frame(q_result, swing_targets)
        swing_debug = macro.last_debug["data_driven_macro"]
        self.assertFalse(swing_debug["pelvis_ground_friction"]["requested"])
        self.assertFalse(swing_debug["pelvis_ground_friction"]["active"])
        self.assertLess(float(swing_debug["foot_target"]["l"]["toe_pos"][2] - swing_debug["foot_target"]["l"]["heel_pos"][2]), 0.0)

        stale_landing_targets = {**swing_targets, "l_foot_state": {**swing_targets["l_foot_state"], "support_floor_z": 0.0, "support_w": 1.0, "settle_w": 1.0, "landing_w": 1.0}}
        macro._prev_foot_lift_alpha["l"] = 0.0
        macro.solve_frame(q_result, stale_landing_targets)
        stale_landing_debug = macro.last_debug["data_driven_macro"]
        stale_landing_target_z = np.asarray([stale_landing_debug["foot_target"]["l"]["sole_pose"][2, 3], stale_landing_debug["foot_target"]["l"]["heel_pos"][2], stale_landing_debug["foot_target"]["l"]["toe_pos"][2]], dtype=float)
        stale_high_floor_targets = {**stale_landing_targets, "l_foot_state": {**stale_landing_targets["l_foot_state"], "support_floor_z": 0.2}}
        macro._prev_foot_lift_alpha["l"] = 0.0
        macro.solve_frame(q_result, stale_high_floor_targets)
        stale_high_floor_debug = macro.last_debug["data_driven_macro"]
        stale_high_floor_target_z = np.asarray([stale_high_floor_debug["foot_target"]["l"]["sole_pose"][2, 3], stale_high_floor_debug["foot_target"]["l"]["heel_pos"][2], stale_high_floor_debug["foot_target"]["l"]["toe_pos"][2]], dtype=float)
        np.testing.assert_allclose(stale_high_floor_target_z, stale_landing_target_z, atol=1e-12, rtol=0.0)

    def test_stage1_hard_bounds_recover_the_full_history_single_support_error(self):
        macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)
        self.assertTrue(all(bool(getattr(limit, "allow_initial_infeasibility", False)) for limit in (macro.stage1_self_collision_limit, macro.stage1_exact_self_collision_limit)))
        q_seed = pin.neutral(macro.model)
        q_seed[2] = 0.8
        frame_id = macro.ids["l_foot"]
        local_offset = np.asarray(macro.sole_center_local["l"], dtype=float)
        point = macro.stage12_ik.frame_points_world(q_seed, frame_id, (local_offset,))[0]
        yaw = macro.stage12_ik.frame_yaw_world(q_seed, frame_id)
        constraint = macro.stage12_ik.make_frame_planar_constraint(frame_id=frame_id, local_offset=local_offset, target_xy=point[:2] + np.asarray([0.14005456414718642, -0.00132169813456251], dtype=float), target_yaw=yaw - 0.2574614157808292)
        active_v = _equality_projection_active_pin_velocity_indices(macro.stage12_ik.mj_v_to_pin_v, (constraint,))

        result = macro.stage12_ik.solve(q_seed, (), active_v_indices=active_v, q_lower=macro.q_lower, q_upper=macro.q_upper, max_iters=22, damping=5e-1, max_step=0.36, ftol=1e-10, solver="daqp", equality_constraints=(constraint,), equality_tolerance=FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M)

        self.assertTrue(result.success, result.message)
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(result.x))
        self.assertLessEqual(float(np.max(np.abs(constraint.compute_error(macro.stage12_ik.configuration)))), FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M)

    def test_support_aware_points_use_the_sole_center_and_lafan_uses_the_official_toe(self):
        macro = BodyRetargeter.__new__(BodyRetargeter)
        macro.sole_center_local = {"l": np.asarray([0.03, 0.01, -0.04]), "r": np.asarray([0.04, -0.01, -0.03])}
        for use_omomo_material_sdf in (False, True):
            macro.use_omomo_material_sdf = use_omomo_material_sdf
            for side in ("l", "r"):
                for point_mode in ("sole", "toe"):
                    np.testing.assert_array_equal(macro._foot_xy_lock_local_offsets(side, point_mode)[0], macro.sole_center_local[side])
                np.testing.assert_array_equal(macro._foot_xy_lock_local_offsets(side, "official_toe")[0], np.asarray(OMNIRETARGET_G1_OFFICIAL_TOE_POINT_LOCAL_M, dtype=float))

    def test_constraint_mode_change_preserves_the_support_episode_anchor(self):
        macro = BodyRetargeter.__new__(BodyRetargeter)
        macro.reset_foot_xy_lock_state()
        anchor_points = np.asarray([[1.0, 2.0, 3.0]], dtype=float)
        anchor_target_pose = np.eye(4, dtype=float)
        target_correction_xy = np.asarray([0.01, -0.02], dtype=float)
        macro._foot_xy_lock_state["l"] = {"active": True, "episode_id": 7, "point_mode": "sole", "anchor_points_world": anchor_points, "yaw_anchor_world": 0.4, "yaw_anchor_target_pose": anchor_target_pose.copy(), "anchor_target_pose": anchor_target_pose, "target_correction_xy": target_correction_xy}

        macro._set_foot_xy_lock_constraint_mode("l", "toe", np.zeros((7,), dtype=float), np.eye(4, dtype=float))

        state = macro._foot_xy_lock_state["l"]
        self.assertEqual(state["episode_id"], 7)
        self.assertEqual(state["point_mode"], "toe")
        self.assertIs(state["anchor_points_world"], anchor_points)
        self.assertIs(state["anchor_target_pose"], anchor_target_pose)
        self.assertIs(state["target_correction_xy"], target_correction_xy)
        self.assertIsNone(state["yaw_anchor_world"])
        self.assertIsNone(state["yaw_anchor_target_pose"])

    def test_reset_releases_grounded_pelvis_friction_state(self):
        macro = BodyRetargeter.__new__(BodyRetargeter)
        macro._pelvis_ground_friction_active = True

        macro.reset_foot_xy_lock_state()

        self.assertFalse(macro._pelvis_ground_friction_active)

    def test_toe_to_flat_mode_anchors_only_the_new_yaw_component(self):
        macro = BodyRetargeter.__new__(BodyRetargeter)
        macro.reset_foot_xy_lock_state()
        macro.ids = {"l_foot": 12}

        class Stage12:
            @staticmethod
            def frame_yaw_world(q, frame_id):
                self.assertEqual(frame_id, 12)
                np.testing.assert_array_equal(q, np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
                return -0.35

        macro.stage12_ik = Stage12()
        anchor_points = np.asarray([[1.0, 2.0, 3.0]], dtype=float)
        anchor_target_pose = np.eye(4, dtype=float)
        target_correction_xy = np.asarray([0.01, -0.02], dtype=float)
        macro._foot_xy_lock_state["l"] = {"active": True, "episode_id": 7, "point_mode": "toe", "anchor_points_world": anchor_points, "yaw_anchor_world": None, "yaw_anchor_target_pose": None, "anchor_target_pose": anchor_target_pose, "target_correction_xy": target_correction_xy}
        current_target_pose = np.eye(4, dtype=float)
        current_target_pose[:3, :3] = pin.AngleAxis(0.6, np.asarray([0.0, 0.0, 1.0])).matrix()

        macro._set_foot_xy_lock_constraint_mode("l", "sole", np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), current_target_pose)

        state = macro._foot_xy_lock_state["l"]
        self.assertEqual(state["episode_id"], 7)
        self.assertEqual(state["point_mode"], "sole")
        self.assertIs(state["anchor_points_world"], anchor_points)
        self.assertIs(state["anchor_target_pose"], anchor_target_pose)
        self.assertIs(state["target_correction_xy"], target_correction_xy)
        self.assertEqual(state["yaw_anchor_world"], -0.35)
        np.testing.assert_array_equal(state["yaw_anchor_target_pose"], current_target_pose)

    def test_airborne_hold_does_not_invent_elevated_foot_support(self):
        targets = []
        height = np.concatenate([
            np.zeros((8,), dtype=float),
            np.asarray([0.04, 0.08, 0.12, 0.16], dtype=float),
            np.full((12,), 0.16, dtype=float),
        ])
        for z in height:
            foot = np.eye(4, dtype=float)
            foot[2, 3] = float(z)
            pelvis = np.eye(4, dtype=float)
            pelvis[2, 3] = 0.9
            targets.append({"l_foot_contact_gt": foot.copy(), "r_foot_contact_gt": foot.copy(), "l_foot_gt": foot.copy(), "r_foot_gt": foot.copy(), "pelvis_gt": pelvis.copy(), "torso_gt": pelvis.copy()})

        annotate_targets_with_foot_states(targets, dt=0.02)

        self.assertTrue(all(not target["l_foot_state"]["sole_stick"] for target in targets[12:]))
        self.assertTrue(all(target["l_foot_state"]["support_floor_z"] == 0.0 for target in targets))

    def test_landing_from_above_acquires_elevated_support(self):
        left_height = np.concatenate([
            np.zeros((8,), dtype=float),
            np.asarray([0.10, 0.20, 0.26, 0.22, 0.18], dtype=float),
            np.full((16,), 0.16, dtype=float),
        ])
        targets = []
        for z in left_height:
            left = np.eye(4, dtype=float)
            left[2, 3] = float(z)
            right = np.eye(4, dtype=float)
            pelvis = np.eye(4, dtype=float)
            pelvis[2, 3] = 0.9
            targets.append({"l_foot_contact_gt": left.copy(), "r_foot_contact_gt": right.copy(), "l_foot_gt": left.copy(), "r_foot_gt": right.copy(), "pelvis_gt": pelvis.copy(), "torso_gt": pelvis.copy()})

        annotate_targets_with_foot_states(targets, dt=0.02)

        elevated = [target["l_foot_state"] for target in targets if target["l_foot_state"]["support_floor_z"] > 0.12]
        self.assertTrue(elevated)
        self.assertTrue(any(state["sole_stick"] for state in elevated))
        self.assertTrue(all(target["r_foot_state"]["support_floor_z"] == 0.0 for target in targets))

    def test_same_elevated_surface_survives_a_split_stable_episode(self):
        left_position = np.asarray(
            [(0.0, 0.0, 0.0)] * 8
            + [(0.0, 0.0, 0.10), (0.0, 0.0, 0.20), (0.0, 0.0, 0.26), (0.0, 0.0, 0.22), (0.0, 0.0, 0.18)]
            + [(0.0, 0.0, 0.16)] * 10
            + [(0.014, 0.0, 0.162), (0.028, 0.0, 0.164), (0.042, 0.0, 0.166), (0.056, 0.0, 0.168)]
            + [(0.056, 0.0, 0.167)] * 10
            + [(0.056, 0.0, 0.18), (0.056, 0.0, 0.20), (0.056, 0.0, 0.22)]
            + [(0.056, 0.0, 0.22)] * 6,
            dtype=float,
        )
        targets = []
        for position in left_position:
            left = np.eye(4, dtype=float)
            left[:3, 3] = position
            right = np.eye(4, dtype=float)
            pelvis = np.eye(4, dtype=float)
            pelvis[2, 3] = 0.9
            targets.append({"l_foot_contact_gt": left.copy(), "r_foot_contact_gt": right.copy(), "l_foot_gt": left.copy(), "r_foot_gt": right.copy(), "pelvis_gt": pelvis.copy(), "torso_gt": pelvis.copy()})

        annotate_targets_with_foot_states(targets, dt=0.02)

        split_support = np.asarray([target["l_foot_state"]["support_floor_z"] for target in targets[28:35]], dtype=float)
        np.testing.assert_allclose(split_support, 0.16, atol=1e-12, rtol=0.0)
        self.assertTrue(any(target["l_foot_state"]["sole_stick"] for target in targets[31:36]))

    def test_midair_pause_that_continues_below_surface_is_not_support(self):
        left_height = np.concatenate([
            np.zeros((8,), dtype=float),
            np.asarray([0.10, 0.20, 0.26, 0.22, 0.18], dtype=float),
            np.full((10,), 0.16, dtype=float),
            np.asarray([0.14, 0.10, 0.06, 0.00, 0.00], dtype=float),
        ])
        targets = []
        for z in left_height:
            left = np.eye(4, dtype=float)
            left[2, 3] = float(z)
            right = np.eye(4, dtype=float)
            pelvis = np.eye(4, dtype=float)
            pelvis[2, 3] = 0.9
            targets.append({"l_foot_contact_gt": left.copy(), "r_foot_contact_gt": right.copy(), "l_foot_gt": left.copy(), "r_foot_gt": right.copy(), "pelvis_gt": pelvis.copy(), "torso_gt": pelvis.copy()})

        annotate_targets_with_foot_states(targets, dt=0.02)

        self.assertTrue(all(target["l_foot_state"]["support_floor_z"] == 0.0 for target in targets))
        self.assertTrue(all(not target["l_foot_state"]["sole_stick"] for target in targets[13:]))

    def test_descending_support_surface_replaces_the_previous_higher_surface(self):
        left_position = np.asarray(
            [(0.0, 0.0, 0.0)] * 8
            + [(0.00, 0.0, 0.20), (0.00, 0.0, 0.55), (0.00, 0.0, 0.50)]
            + [(0.0, 0.0, 0.48)] * 10
            + [(0.02, 0.0, 0.46), (0.06, 0.0, 0.42), (0.12, 0.0, 0.35)]
            + [(0.16, 0.0, 0.30)] * 10
            + [(0.18, 0.0, 0.28), (0.22, 0.0, 0.24), (0.28, 0.0, 0.15), (0.34, 0.0, 0.00)]
            + [(0.34, 0.0, 0.0)] * 8,
            dtype=float,
        )
        targets = []
        for position in left_position:
            left = np.eye(4, dtype=float)
            left[:3, 3] = position
            right = np.eye(4, dtype=float)
            pelvis = np.eye(4, dtype=float)
            pelvis[2, 3] = 0.9
            targets.append({"l_foot_contact_gt": left.copy(), "r_foot_contact_gt": right.copy(), "l_foot_gt": left.copy(), "r_foot_gt": right.copy(), "pelvis_gt": pelvis.copy(), "torso_gt": pelvis.copy()})

        annotate_targets_with_foot_states(targets, dt=0.02)

        high_support = np.asarray([target["l_foot_state"]["support_floor_z"] for target in targets[12:21]], dtype=float)
        low_support = np.asarray([target["l_foot_state"]["support_floor_z"] for target in targets[25:34]], dtype=float)
        np.testing.assert_allclose(high_support, 0.48, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(low_support, 0.30, atol=1e-12, rtol=0.0)
        self.assertEqual(targets[23]["l_foot_state"]["support_floor_z"], 0.0)

    def test_stationary_lock_uses_sole_stick_for_flat_and_toe_support(self):
        for toe_pivot_w in (0.0, 0.5):
            targets = {
                "l_foot_state": {"sole_stick": True},
                "l_toe_pivot_w": toe_pivot_w,
            }
            self.assertTrue(foot_xy_lock_requested(targets, "l"))
        self.assertFalse(
            foot_xy_lock_requested(
                {"l_foot_state": {"sole_stick": False}},
                "l",
            )
        )

    def test_metric_schedule_uses_exactly_the_shared_sole_stick_state(self):
        targets = [
            {"l_foot_state": {"sole_stick": value}, "r_foot_state": {"sole_stick": False}}
            for value in (False, True, True, False, True, True)
        ]

        l_active, r_active, l_episode, r_episode = sole_stick_episode_schedule(targets)

        np.testing.assert_array_equal(l_active, np.asarray([False, True, True, False, True, True]))
        np.testing.assert_array_equal(l_episode, np.asarray([-1, 0, 0, -1, 1, 1]))
        np.testing.assert_array_equal(r_active, np.zeros((6,), dtype=bool))
        np.testing.assert_array_equal(r_episode, np.full((6,), -1, dtype=int))
        with self.assertRaisesRegex(ValueError, "contiguous episodes"):
            validate_sole_stick_episode_tracks(l_active, np.asarray([-1, 0, 1, -1, 2, 2]), 6, side="l")

    def test_equal_physical_speed_has_equal_state_response(self):
        speed_mps = 0.2

        def state(dt):
            position = np.zeros((4, 3), dtype=float)
            position[:, 0] = speed_mps * dt * np.arange(4, dtype=float)
            position[:, 2] = 0.05
            return _foot_sequence_state(
                position,
                np.zeros((4,), dtype=float),
                0.0,
                dt=dt,
            )

        state_50hz = state(1.0 / 50.0)
        state_100hz = state(1.0 / 100.0)
        for key in (
            "support_w",
            "motion_w",
            "settle_w",
            "landing_w",
            "liftoff_w",
            "stance_w",
            "swing_w",
            "contact_w",
        ):
            np.testing.assert_allclose(
                state_50hz[key],
                state_100hz[key],
                atol=1e-12,
                rtol=0.0,
            )

    def test_lafan_moving_elevated_support_is_not_stationary(self):
        position = np.zeros((8, 3), dtype=float)
        position[:, 0] = 0.008 * np.arange(8, dtype=float)
        position[:, 2] = 0.16
        support_floor = np.full((8,), 0.16, dtype=float)
        generic = _foot_sequence_state(position, np.zeros((8,), dtype=float), 0.0, dt=0.02, support_floor_z=support_floor)
        lafan = _foot_sequence_state(position, np.zeros((8,), dtype=float), 0.0, dt=0.02, support_floor_z=support_floor, require_stationary_elevated_support=True)
        self.assertTrue(np.all(generic["stationary_support"]))
        self.assertTrue(np.all(~lafan["stationary_support"][1:]))

    def test_stationary_position_tolerance_is_numerical_only(self):
        self.assertLessEqual(
            FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M,
            1e-4,
        )
        self.assertLessEqual(
            FOOT_STATIONARY_XY_COMPARISON_EPSILON_M,
            1e-7,
        )

    def test_episode_anchor_follows_only_dataset_target_motion(self):
        anchor_points = np.asarray([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=float)
        anchor_target = np.eye(4, dtype=float)
        current_target = np.eye(4, dtype=float)
        current_target[:3, :3] = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        current_target[:3, 3] = np.asarray([2.0, 3.0, 0.0])
        np.testing.assert_allclose(transport_contact_points_from_episode_anchor(anchor_points, anchor_target, current_target), np.asarray([[2.0, 4.0, 0.0], [0.0, 3.0, 0.0]], dtype=float), atol=1e-12, rtol=0.0)

class StationaryFootPlanarConstraintTest(unittest.TestCase):
    def test_planar_twist_yaw_matches_flat_foot_heading(self):
        heading = 1.234
        rotation = np.asarray([[np.cos(heading), -np.sin(heading), 0.0], [np.sin(heading), np.cos(heading), 0.0], [0.0, 0.0, 1.0]], dtype=float)
        self.assertAlmostEqual(_FramePlanarTask._yaw(rotation), heading)

    def test_ground_projection_preserves_planar_foot_constraint(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="root" pos="0 0 0.2">
                  <freejoint/>
                  <geom type="sphere" size="0.01"/>
                  <body name="support" pos="0.2 0 -0.19"><geom type="sphere" size="0.01"/></body>
                  <body name="swing" pos="-0.2 0 -0.19"><geom type="sphere" size="0.01"/></body>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        configuration = mink.Configuration(model)
        primitives = tuple(PrimitiveCollisionShape(name=name, group=name, body_id=int(model.body(name).id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01) for name in ("support", "swing"))
        ground = PrimitiveGroundCollisionLimit(model, primitives)
        ground.set_floor_z(0.0)
        planar = _FramePlanarTask(model, body_id=int(model.body("support").id), local_point=np.zeros(3), frame_local_rotation=np.eye(3), target_xy=np.zeros(2), target_yaw=0.0)
        q_trial = np.asarray(configuration.q, dtype=float).copy()
        q_trial[0] += 0.15
        q_trial[2] -= 0.012
        configuration.update(q_trial)
        planar_error_before = planar.compute_error(configuration)
        q_projected = ground.project_nonlinear_feasible_configuration(configuration)
        configuration.update(q_projected)
        np.testing.assert_allclose(planar.compute_error(configuration), planar_error_before, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(np.delete(q_projected, 2), np.delete(q_trial, 2), atol=0.0, rtol=0.0)
        self.assertGreaterEqual(ground.minimum_margin(configuration), -1e-12)
        np.testing.assert_array_equal(ground.project_nonlinear_feasible_configuration(configuration), q_projected)

    def test_free_flyer_translation_bounds_are_present_in_the_qp_map(self):
        urdf = Path(DEFAULT_G1_DEXTEROUS_URDF)
        pin_model = pin.buildModelFromUrdf(
            str(urdf),
            pin.JointModelFreeFlyer(),
        )
        solver = MujocoMinkStage12Solver(pin_model, str(urdf))
        np.testing.assert_array_equal(
            solver.mj_v_to_q[:3],
            np.arange(3, dtype=int),
        )
        np.testing.assert_array_equal(
            solver.mj_v_to_q[3:6],
            -np.ones((3,), dtype=int),
        )

    def test_optional_merit_check_rejects_a_soft_cost_increasing_step(self):
        urdf = Path(DEFAULT_G1_DEXTEROUS_URDF)
        pin_model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
        solver = MujocoMinkStage12Solver(pin_model, str(urdf))
        q_seed = pin.neutral(pin_model)
        joint = pin_model.joints[pin_model.getJointId("waist_yaw_joint")]
        q_idx, v_idx = int(joint.idx_q), int(joint.idx_v)
        q_to_v = np.full((pin_model.nq,), -1, dtype=int)
        q_to_v[q_idx] = v_idx
        task = JointPostureTask(np.asarray((q_idx,), dtype=int), np.asarray((q_seed[q_idx],), dtype=float), np.asarray((1.0,), dtype=float), q_to_v)
        velocity = np.zeros((solver.model.nv,), dtype=float)
        velocity[int(solver.pin_v_to_mj_v[v_idx])] = 0.1
        solve_kwargs = dict(active_v_indices=np.asarray((v_idx,), dtype=int), max_iters=1, max_step=np.asarray((0.2,), dtype=float), damping=0.5, solver="daqp", reuse_converted_tasks=True)

        with patch("solvers.mujoco_mink_ik_solver.solve_collision_envelope_ik", return_value=velocity):
            unguarded = solver.solve(q_seed, (task,), require_cost_decrease=False, **solve_kwargs)
            guarded = solver.solve(q_seed, (task,), require_cost_decrease=True, **solve_kwargs)

        self.assertGreater(abs(float(unguarded.x[q_idx] - q_seed[q_idx])), 0.09)
        self.assertAlmostEqual(float(guarded.x[q_idx]), float(q_seed[q_idx]), places=12)
        self.assertTrue(all(float(entry["decrease"]) >= 0.0 for entry in guarded.history))

    def test_planar_projection_uses_root_and_leg_but_not_sibling_arm(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="root">
                  <freejoint/>
                  <geom type="sphere" size="0.01"/>
                  <body name="leg">
                    <joint name="leg_joint" type="hinge"/>
                    <geom type="sphere" size="0.01"/>
                    <body name="foot">
                      <geom type="sphere" size="0.01"/>
                    </body>
                  </body>
                  <body name="arm">
                    <joint name="arm_joint" type="hinge"/>
                    <geom type="sphere" size="0.01"/>
                  </body>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        task = _FramePlanarTask(
            model,
            body_id=int(model.body("foot").id),
            local_point=np.zeros(3, dtype=float),
            frame_local_rotation=np.eye(3, dtype=float),
            target_xy=np.zeros(2, dtype=float),
            target_yaw=0.0,
        )
        sensitive = set(
            _equality_projection_active_pin_velocity_indices(
                np.arange(model.nv, dtype=int),
                (task,),
            ).tolist()
        )
        self.assertTrue(set(range(6)).issubset(sensitive))
        self.assertIn(
            int(model.joint("leg_joint").dofadr[0]),
            sensitive,
        )
        self.assertNotIn(
            int(model.joint("arm_joint").dofadr[0]),
            sensitive,
        )

    def test_planar_constraint_jacobian_matches_mujoco_integration(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="foot" pos="0.2 -0.1 0.5" euler="0.2 -0.3 0.4">
                  <freejoint/>
                  <geom type="sphere" size="0.01"/>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        configuration = mink.Configuration(model)
        q = np.asarray(configuration.q, dtype=float).copy()
        configuration.update(q)
        task = _FramePlanarTask(
            model,
            body_id=int(model.body("foot").id),
            local_point=np.asarray([0.12, -0.03, 0.04], dtype=float),
            frame_local_rotation=np.eye(3, dtype=float),
            target_xy=np.zeros(2, dtype=float),
            target_yaw=0.0,
        )
        analytical = task.compute_jacobian(configuration)
        error_before = task.compute_error(configuration)
        finite_difference = np.zeros_like(analytical)
        step = 1e-7
        for velocity_index in range(model.nv):
            configuration.update(q)
            velocity = np.zeros((model.nv,), dtype=float)
            velocity[velocity_index] = 1.0
            configuration.integrate_inplace(velocity, step)
            delta = task.compute_error(configuration) - error_before
            delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
            finite_difference[:, velocity_index] = delta / step
        np.testing.assert_allclose(
            analytical,
            finite_difference,
            atol=1e-7,
            rtol=0.0,
        )

    def test_planar_constraint_is_finite_with_a_vertical_forward_axis(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="foot" euler="0 1.5707963267948966 0">
                  <freejoint/>
                  <geom type="sphere" size="0.01"/>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        configuration = mink.Configuration(model)
        task = _FramePlanarTask(model, body_id=int(model.body("foot").id), local_point=np.zeros(3, dtype=float), frame_local_rotation=np.eye(3, dtype=float), target_xy=np.zeros(2, dtype=float), target_yaw=0.0)
        analytical = task.compute_jacobian(configuration)
        error_before = task.compute_error(configuration)
        finite_difference = np.zeros_like(analytical)
        step = 1e-7
        q = np.asarray(configuration.q, dtype=float).copy()
        for velocity_index in range(model.nv):
            configuration.update(q)
            velocity = np.zeros((model.nv,), dtype=float)
            velocity[velocity_index] = 1.0
            configuration.integrate_inplace(velocity, step)
            delta = task.compute_error(configuration) - error_before
            delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
            finite_difference[:, velocity_index] = delta / step
        self.assertTrue(np.all(np.isfinite(analytical)))
        np.testing.assert_allclose(analytical, finite_difference, atol=1e-7, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
