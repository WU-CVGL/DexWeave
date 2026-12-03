import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from retargeting.upper_body_refinement import _build_final_mimic_coupling_limit, _build_ik_tasks, _HandObjectClearanceSet, _collision_feasibility_phase_terms, _configure_final_collision_terms, _annotate_omomo_surface_contact_transitions, _apply_hand_mimics, _first_frame_target_basin_terms, _initial_solve_configuration, _reachable_mimic_couplings, _select_final_target_package
from solvers.task_ik_solver import FrameAxisTask, FramePointTask, FramePositionTask, FrameRelativeAxisTask, FrameRelativePointTask, JointCouplingTask, JointPostureTask
from solvers.mujoco_mink_ik_solver import (
    PrimitiveSelfCollisionLimit,
    PrimitiveSelfCollisionTask,
    SDFObjectCollisionLimit,
    SDFObjectCollisionTask,
)


class FinalInitialConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.side_cfg = {
            "L": {
                "arm_idx": np.asarray([0], dtype=int),
                "primary_idx": np.asarray([1], dtype=int),
                "mimic_q_indices": np.zeros((0,), dtype=int),
                "solver": SimpleNamespace(primary_idx=()),
            },
        }
        self.side_targets = {"L": {"source_dataset": "HUMOTO"}}
        self.lower = np.full(3, -10.0, dtype=float)
        self.upper = np.full(3, 10.0, dtype=float)

    def test_first_frame_starts_from_the_stage12_anchor(self):
        result = _initial_solve_configuration(
            np.zeros(3, dtype=float),
            None,
            self.side_targets,
            self.side_cfg,
            None,
            self.lower,
            self.upper,
        )

        np.testing.assert_allclose(result, np.zeros(3, dtype=float))

    def test_final_reuses_one_hand_link_sample_set_for_all_object_meshes(self):
        left_sample, right_sample = object(), object()
        supplied_samples = []

        def build_clearance(_urdf, _model, _object_sdf, *, precomputed_link_samples=None):
            supplied_samples.append(precomputed_link_samples)
            samples = {"L": [left_sample], "R": [right_sample]} if precomputed_link_samples is None else {side: list(precomputed_link_samples[side]) for side in ("L", "R")}
            return SimpleNamespace(_samples_by_side=samples)

        with patch("retargeting.upper_body_refinement._build_hand_object_sdf", side_effect=lambda mesh_path, **_kwargs: object()), patch("retargeting.upper_body_refinement._build_hand_object_clearance", side_effect=build_clearance):
            clearances = _HandObjectClearanceSet("robot.urdf", object())
            clearances.prime_objects(({"mesh_path": "first.obj"}, {"mesh_path": "second.obj"}))

        self.assertIsNone(supplied_samples[0])
        self.assertIs(supplied_samples[1]["L"][0], left_sample)
        self.assertIs(supplied_samples[1]["R"][0], right_sample)


    def test_mimic_ownership_includes_the_full_driver_reachable_chain(self):
        couplings = ((1, 2, 1.2, 0.0), (2, 3, 0.8, 0.0), (8, 9, 1.0, 0.0))

        self.assertEqual(_reachable_mimic_couplings(couplings, np.asarray([1], dtype=int)), couplings[:2])

    def test_final_seed_transports_arm_correction_and_keeps_finger_continuity(self):
        q_anchor_prev = np.asarray([0.20, 0.0, 0.0], dtype=float)
        q_anchor = np.asarray([0.30, 0.5, 0.7], dtype=float)
        q_prev = np.asarray([0.25, 0.4, 0.6], dtype=float)
        side_targets = {"L": {"source_dataset": "HUMOTO"}}

        result = _initial_solve_configuration(q_anchor, q_anchor_prev, side_targets, self.side_cfg, q_prev, self.lower, self.upper)

        np.testing.assert_allclose(result[0], q_anchor[0] + q_prev[0] - q_anchor_prev[0], atol=1e-15, rtol=0.)
        self.assertEqual(result[1], q_prev[1])
        self.assertEqual(result[2], q_anchor[2])

    def test_lafan_final_seed_transports_the_arm_correction(self):
        q_anchor_prev = np.asarray([0.20, 0.0, 0.0], dtype=float)
        q_anchor = np.asarray([0.30, 0.0, 0.0], dtype=float)
        q_prev = np.asarray([0.25, 0.0, 0.0], dtype=float)
        side_targets = {"L": {"source_dataset": "LAFAN1"}}

        result = _initial_solve_configuration(q_anchor, q_anchor_prev, side_targets, self.side_cfg, q_prev, self.lower, self.upper)

        np.testing.assert_allclose(result[0], q_anchor[0] + q_prev[0] - q_anchor_prev[0], atol=1e-15, rtol=0.)
        np.testing.assert_array_equal(result[1:], q_anchor[1:])

    def test_lafan_final_seed_does_not_rewrite_the_stage12_waist(self):
        side_cfg = {"L": {"arm_idx": np.asarray([0], dtype=int), "primary_idx": np.asarray([1], dtype=int), "mimic_q_indices": np.zeros((0,), dtype=int), "solver": SimpleNamespace(primary_idx=())}}
        q_anchor_prev = np.asarray([0.2, 0.0, 0.0, 0.1, -0.1, 0.2], dtype=float)
        q_anchor = np.asarray([0.3, 0.0, 0.0, 0.2, -0.2, 0.3], dtype=float)
        q_prev = np.asarray([0.25, 0.0, 0.0, -0.4, 0.4, -0.3], dtype=float)

        result = _initial_solve_configuration(q_anchor, q_anchor_prev, {"L": {"source_dataset": "LAFAN1"}}, side_cfg, q_prev, np.full(6, -10.0), np.full(6, 10.0))

        np.testing.assert_allclose(result[0], q_anchor[0] + q_prev[0] - q_anchor_prev[0], atol=1e-15, rtol=0.)
        np.testing.assert_array_equal(result[1:], q_anchor[1:])

    def test_large_anchor_transition_keeps_a_coupled_initial_step_and_finger_history(self):
        cfg = {"L": {"arm_idx": np.asarray([0, 1]), "primary_idx": np.asarray([2]), "mimic_q_indices": np.zeros(0, dtype=int), "solver": SimpleNamespace(primary_idx=())}}
        previous_anchor = np.asarray([-0.8, -0.4, 0.0, -0.2])
        anchor = np.asarray([0.8, 0.4, 0.0, 0.3])
        previous = np.asarray([0.1, 0.2, 0.4, -0.2])
        lower, upper = np.full(4, -1.0), np.full(4, 1.0)
        result = _initial_solve_configuration(anchor, previous_anchor, {"L": {}}, cfg, previous, lower, upper)
        np.testing.assert_allclose(result[:2], [0.3, 0.3], atol=1e-15, rtol=0.)
        self.assertEqual(result[2], previous[2])
        self.assertEqual(result[3], anchor[3])

    def test_small_anchor_transition_is_bitwise_identical_to_the_existing_correction(self):
        previous_anchor = np.asarray([0.217314719, 0.0, 0.0])
        anchor = np.asarray([0.351124129, 0.5, 0.7])
        previous = np.asarray([0.271577716, 0.4, 0.6])
        result = _initial_solve_configuration(anchor, previous_anchor, self.side_targets, self.side_cfg, previous, self.lower, self.upper)
        self.assertEqual(result[0], anchor[0] + (previous[0] - previous_anchor[0]))

    def test_lafan_final_objective_preserves_the_transported_arm_correction(self):
        target = {"length_scale": 1.0, "hand_id": 1, "source_dataset": "LAFAN1", "arm_tracking_frame": "world", "target_alpha": 0.0, "tip_entries": (), "chain_entries": (), "palm_local": np.zeros(3), "palm_ref_world": None, "wrist_ref_world": None, "elbow_id": 2, "elbow_ref_world": np.asarray([0.1, 0.2, 0.3]), "semantic_basis_local": np.eye(3), "R_sem_world": np.eye(3)}
        cfg = {"arm_idx": np.asarray([0], dtype=int), "primary_idx": np.zeros((0,), dtype=int), "mimic_q_indices": np.zeros((0,), dtype=int), "torso_id": 0}
        q_anchor_prev = np.asarray([0.20, 0.0, 0.0], dtype=float)
        q_anchor = np.asarray([0.30, 0.0, 0.0], dtype=float)
        q_prev = np.asarray([0.25, 0.0, 0.0], dtype=float)

        tasks, _ = _build_ik_tasks(q_anchor, q_anchor_prev, {"L": target, "R": None}, {"L": cfg}, q_prev, np.full(3, -1.0), np.full(3, 1.0), np.arange(3))
        arm_posture_targets = [float(np.asarray(task.target).reshape(-1)[0]) for task in tasks if isinstance(task, JointPostureTask) and np.array_equal(np.asarray(task.q_indices), np.asarray([0]))]

        self.assertTrue(any(np.isclose(value, q_anchor[0] + q_prev[0] - q_anchor_prev[0], atol=1e-12, rtol=0.0) for value in arm_posture_targets))

    def test_omomo_final_tracks_wrist_position_without_inferred_palm_position(self):
        target = {
            "length_scale": 1.0,
            "hand_id": 1,
            "source_dataset": "OMOMO",
            "arm_tracking_frame": "world",
            "target_alpha": 0.0,
            "tip_entries": (),
            "chain_entries": (),
            "palm_local": np.zeros(3, dtype=float),
            "palm_ref_world": np.ones(3, dtype=float),
            "wrist_ref_world": np.ones(3, dtype=float),
            "elbow_id": 2,
            "semantic_basis_local": np.eye(3, dtype=float),
            "R_sem_world": np.eye(3, dtype=float),
        }
        cfg = {"arm_idx": np.zeros((0,), dtype=int), "primary_idx": np.zeros((0,), dtype=int), "torso_id": 0}
        tasks, _ = _build_ik_tasks(np.zeros(2), None, {"L": target, "R": None}, {"L": cfg}, None, np.full(2, -1.0), np.full(2, 1.0), np.arange(2))

        self.assertEqual(len([task for task in tasks if isinstance(task, FramePointTask)]), 0)
        self.assertEqual(len([task for task in tasks if isinstance(task, FrameAxisTask)]), 3)
        wrist_tasks = [task for task in tasks if isinstance(task, FramePositionTask)]
        self.assertEqual(len(wrist_tasks), 1)

    def test_omomo_surface_contact_keeps_the_wrist_position_target(self):
        target = {"length_scale": 1.0, "hand_id": 1, "elbow_id": 2, "source_dataset": "OMOMO", "arm_tracking_frame": "world", "target_alpha": 0.0, "tip_entries": (), "chain_entries": (), "palm_local": np.zeros(3), "palm_ref_world": np.asarray([1.0, 2.0, 3.0]), "wrist_ref_world": np.ones(3), "semantic_basis_local": np.eye(3), "R_sem_world": np.eye(3)}
        cfg = {"arm_idx": np.zeros((0,), dtype=int), "primary_idx": np.zeros((0,), dtype=int), "torso_id": 0}
        tasks, _ = _build_ik_tasks(np.zeros(2), None, {"L": target, "R": None}, {"L": cfg}, None, np.full(2, -1.0), np.full(2, 1.0), np.arange(2))

        self.assertEqual(len([task for task in tasks if isinstance(task, FramePointTask)]), 0)
        self.assertEqual(len([task for task in tasks if isinstance(task, FramePositionTask)]), 1)
        self.assertEqual(len([task for task in tasks if isinstance(task, FrameAxisTask)]), 3)

    def test_lafan_tracking_uses_world_wrist_pose_and_only_arm_dofs(self):
        target = {"length_scale": 1.0, "hand_id": 1, "source_dataset": "LAFAN1", "arm_tracking_frame": "world", "target_alpha": 0.0, "tip_entries": (), "chain_entries": (), "palm_local": np.zeros(3), "palm_ref_world": np.ones(3), "wrist_ref_world": np.ones(3), "elbow_id": 2, "elbow_ref_world": np.asarray([0.1, 0.2, 0.3]), "semantic_basis_local": np.eye(3), "R_sem_world": np.eye(3)}
        arm_idx = np.asarray([3], dtype=int)
        cfg = {"arm_idx": arm_idx, "primary_idx": np.zeros((0,), dtype=int), "torso_id": 0}
        tasks, active_q = _build_ik_tasks(np.zeros(4), None, {"L": target, "R": None}, {"L": cfg}, None, np.full(4, -1.0), np.full(4, 1.0), np.arange(4))
        self.assertEqual([int(task.frame_id) for task in tasks if isinstance(task, FramePositionTask)], [1, 2])
        self.assertEqual(len([task for task in tasks if isinstance(task, FrameAxisTask)]), 3)
        self.assertFalse(any(isinstance(task, FrameRelativePointTask) for task in tasks))
        self.assertFalse(any(isinstance(task, FrameRelativeAxisTask) for task in tasks))
        np.testing.assert_array_equal(active_q, arm_idx)

    def test_world_arm_tracking_uses_wrist_pose_and_soft_elbow_position(self):
        elbow_target = np.asarray([0.1, -0.2, 0.5])
        target = {"length_scale": 1.0, "hand_id": 1, "elbow_id": 2, "source_dataset": "HUMOTO", "arm_tracking_frame": "world", "target_alpha": 0.0, "tip_entries": (), "chain_entries": (), "palm_local": np.zeros(3), "palm_ref_world": None, "wrist_ref_world": np.ones(3), "elbow_ref_world": elbow_target, "semantic_basis_local": np.eye(3), "R_sem_world": np.eye(3)}
        cfg = {"arm_idx": np.zeros((0,), dtype=int), "primary_idx": np.zeros((0,), dtype=int), "torso_id": 0}

        tasks, _ = _build_ik_tasks(np.zeros(4), None, {"L": target, "R": None}, {"L": cfg}, None, np.full(4, -1.0), np.full(4, 1.0), np.arange(4))

        position_tasks = [task for task in tasks if isinstance(task, FramePositionTask)]
        self.assertEqual([int(task.frame_id) for task in position_tasks], [1, 2])
        np.testing.assert_array_equal(position_tasks[1].target, elbow_target)
        self.assertGreater(position_tasks[1].weight, 0.)
        self.assertEqual(len([task for task in tasks if isinstance(task, FrameAxisTask)]), 3)
        self.assertFalse(any(isinstance(task, FrameRelativeAxisTask) for task in tasks))

    def test_lafan_primary_wrist_budget_preserves_complete_pose_and_temporal_contract(self):
        target = {"length_scale": 1.0, "hand_id": 1, "arm_tracking_frame": "world", "target_alpha": 0.0, "tip_entries": (), "chain_entries": (), "palm_local": np.zeros(3), "palm_ref_world": np.ones(3), "wrist_ref_world": np.ones(3), "elbow_id": 2, "elbow_ref_world": np.zeros(3), "semantic_basis_local": np.eye(3), "R_sem_world": np.eye(3)}
        cfg = {"arm_idx": np.asarray([0]), "primary_idx": np.zeros(0, dtype=int), "torso_id": 0}
        tasks = {dataset: _build_ik_tasks(np.zeros(2), np.zeros(2), {"L": dict(target, source_dataset=dataset)}, {"L": cfg}, np.ones(2) * 0.1, -np.ones(2), np.ones(2), np.arange(2))[0] for dataset in ("HUMOTO", "LAFAN1")}
        pose = {dataset: [task for task in entries if isinstance(task, (FramePositionTask, FramePointTask, FrameAxisTask)) and task.frame_id == 1] for dataset, entries in tasks.items()}
        self.assertEqual(len(pose["LAFAN1"]), 5)
        ratios = [new.weight / old.weight for old, new in zip(pose["HUMOTO"], pose["LAFAN1"])]
        self.assertGreater(ratios[0], 1.0)
        np.testing.assert_allclose(ratios, ratios[0], atol=1e-14, rtol=0.0)
        for old, new in zip(tasks["HUMOTO"], tasks["LAFAN1"]):
            attribute = "target_axis" if isinstance(old, FrameAxisTask) else "target_axis_local" if isinstance(old, FrameRelativeAxisTask) else "target"
            np.testing.assert_array_equal(getattr(new, attribute), getattr(old, attribute))
            if isinstance(old, FrameRelativeAxisTask): self.assertAlmostEqual(new.weight / old.weight, ratios[0])
            if isinstance(old, JointPostureTask): np.testing.assert_array_equal(new.weights, old.weights)

    def test_omomo_target_package_uses_only_wrist_without_finger_or_palm_observations(self):
        palm_pose = np.eye(4, dtype=float)
        palm_pose[:3, 3] = np.asarray([1.0, 2.0, 3.0], dtype=float)
        package = _select_final_target_package({"source_dataset": "OMOMO", "l_wrist_ref": np.eye(4), "l_palm_ref": palm_pose, "l_fingers_tips_true": {"index": np.eye(4)}}, "L")

        self.assertIsNone(package["palm_ref"])
        self.assertIsNone(package["palm_pose"])
        self.assertEqual(package["tips"], {})
        self.assertEqual(package["chain"], {})
        self.assertEqual(package["target_alpha"], 0.0)

    def test_omomo_four_finger_drivers_are_independent_with_soft_cohesion(self):
        target = {"length_scale": 1.0, "hand_id": 1, "elbow_id": 2, "source_dataset": "OMOMO", "arm_tracking_frame": "world", "target_alpha": 0.0, "tip_entries": (), "chain_entries": (), "palm_local": np.zeros(3), "palm_ref_world": None, "wrist_ref_world": np.ones(3), "elbow_ref_world": None, "semantic_basis_local": np.eye(3), "R_sem_world": np.eye(3), "finger_temporal_priority": 0.4}
        primary_idx = np.asarray([1, 2, 3, 4], dtype=int)
        cfg = {"arm_idx": np.zeros((0,), dtype=int), "primary_idx": primary_idx, "mimic_q_indices": np.zeros((0,), dtype=int), "torso_id": 0, "solver": SimpleNamespace(primary_finger_names=("index", "middle", "ring", "pinky"), primary_idx=primary_idx)}

        tasks, _ = _build_ik_tasks(np.zeros(6), None, {"L": target, "R": None}, {"L": cfg}, None, np.full(6, -1.0), np.full(6, 1.0), np.arange(6))
        couplings = [task for task in tasks if isinstance(task, JointCouplingTask)]

        self.assertEqual(len(couplings), 6)
        self.assertEqual({(int(task.source_q_idx), int(task.target_q_idx)) for task in couplings}, {(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)})
        self.assertTrue(all(float(task.weight) == 0.1 for task in couplings))

    def test_omomo_surface_contact_transition_has_continuous_activation(self):
        sequence = [{"L": {"contact_fingers": (), "contact_object_names_by_finger": {}}, "R": None} for _ in range(26)]
        for frame_index in range(10, 21):
            sequence[frame_index]["L"] = {"contact_fingers": ("index",), "contact_object_names_by_finger": {"index": ("box",)}}

        _annotate_omomo_surface_contact_transitions(sequence)

        self.assertAlmostEqual(sequence[0]["L"]["surface_contact_alpha_by_finger"]["index"], 0.0)
        self.assertAlmostEqual(sequence[5]["L"]["surface_contact_alpha_by_finger"]["index"], 0.5)
        self.assertAlmostEqual(sequence[10]["L"]["surface_contact_alpha_by_finger"]["index"], 1.0)
        self.assertTrue(all(frame["L"]["surface_contact_fingers"] == ("index",) for frame in sequence[:21]))

    def test_thumb_only_contact_does_not_release_the_whole_palm(self):
        sequence = [{"L": {"contact_fingers": ("thumb",), "contact_object_names_by_finger": {"thumb": ("box",)}}, "R": None} for _ in range(20)]

        _annotate_omomo_surface_contact_transitions(sequence)

        self.assertTrue(all("palm_surface_alpha" not in frame["L"] for frame in sequence))

    def test_existing_thumb_contact_does_not_release_palm_before_four_finger_contact(self):
        sequence = [{"L": {"contact_fingers": ("thumb",), "contact_object_names_by_finger": {"thumb": ("box",)}}, "R": None} for _ in range(16)]
        for frame_index in range(10, 16):
            sequence[frame_index]["L"] = {"contact_fingers": ("thumb", "index"), "contact_object_names_by_finger": {"thumb": ("box",), "index": ("box",)}}

        _annotate_omomo_surface_contact_transitions(sequence)

        self.assertTrue(all("palm_surface_alpha" not in frame["L"] for frame in sequence))

    def test_final_mimic_limit_contains_only_declared_robot_mimics(self):
        macro = SimpleNamespace(
            q_to_v=np.arange(8, dtype=int),
            stage12_ik=SimpleNamespace(
                pin_q_to_mj_q=np.arange(8, dtype=int),
                pin_v_to_mj_v=np.arange(8, dtype=int),
                model=SimpleNamespace(nq=8, nv=8),
            ),
        )
        side_cfg = {
            "L": {
                "mimic_couplings": ((1, 5, 0.8, 0.1),),
            },
        }

        limit = _build_final_mimic_coupling_limit(
            macro,
            side_cfg,
            ("L",),
        )

        self.assertEqual(limit.couplings, ((1, 5, 1, 5, 0.8, 0.1),))

    def test_omomo_four_finger_output_projection_preserves_independent_drivers(self):
        solver = SimpleNamespace(
            primary_idx=np.asarray([1, 2, 3, 4], dtype=int),
            extract_theta_from_q=lambda q: np.asarray(q[1:5], dtype=float),
            _apply_theta=lambda q, theta: None,
        )
        q = _apply_hand_mimics(np.asarray([0.0, 0.3, 0.1, 0.2, 0.4]), {"L": {"solver": solver}})

        np.testing.assert_allclose(q[1:5], np.asarray([0.3, 0.1, 0.2, 0.4]))

    def test_phase_one_contains_all_recoverable_hard_collision_tasks(self):
        self_collision_limit = object.__new__(PrimitiveSelfCollisionLimit)
        self_collision_limit.allow_initial_infeasibility = True
        body_limit = object.__new__(SDFObjectCollisionLimit)
        body_limit.soft_feasibility_recovery = True
        hand_limit = object.__new__(SDFObjectCollisionLimit)
        hand_limit.soft_feasibility_recovery = True
        surface_limit = object.__new__(SDFObjectCollisionLimit)
        surface_limit.soft_feasibility_recovery = True
        self_collision_task = object.__new__(PrimitiveSelfCollisionTask)
        self_collision_task.collision = self_collision_limit
        body_task = object.__new__(SDFObjectCollisionTask)
        body_task.collision = body_limit
        body_task.feasibility_recovery = True
        hand_task = object.__new__(SDFObjectCollisionTask)
        hand_task.collision = hand_limit
        hand_task.feasibility_recovery = True
        hand_surface_task = object.__new__(SDFObjectCollisionTask)
        hand_surface_task.collision = surface_limit
        hand_surface_task.feasibility_recovery = False
        mimic_limit = object()

        recovery_limits, recovery_tasks, solve_limits, strict_limits = (
            _collision_feasibility_phase_terms(
                (hand_surface_task, hand_task, body_task, self_collision_task),
                (
                    self_collision_limit,
                    body_limit,
                    hand_limit,
                    surface_limit,
                    mimic_limit,
                ),
                (self_collision_limit, body_limit, hand_limit),
            )
        )

        self.assertEqual(
            recovery_limits,
            (self_collision_limit, body_limit, hand_limit),
        )
        self.assertEqual(recovery_tasks, (hand_task, body_task, self_collision_task))
        self.assertEqual(solve_limits, (mimic_limit,))
        self.assertEqual(strict_limits, ())

    def test_first_frame_target_basin_retains_soft_self_clearance_and_defers_its_hard_limit(self):
        self_collision_limit = object.__new__(PrimitiveSelfCollisionLimit)
        self_collision_task = object.__new__(PrimitiveSelfCollisionTask)
        self_collision_task.collision = self_collision_limit
        target_task = object()
        mimic_limit = object()

        result = _first_frame_target_basin_terms((target_task, self_collision_task), (self_collision_limit, mimic_limit), (self_collision_limit,), (self_collision_limit,), {"L": {"source_dataset": "HUMOTO"}}, None)

        self.assertEqual(result, ((target_task, self_collision_task), (mimic_limit,), (), (self_collision_limit,)))
        self.assertIsNone(_first_frame_target_basin_terms((target_task, self_collision_task), (self_collision_limit, mimic_limit), (self_collision_limit,), (self_collision_limit,), {"L": {"source_dataset": "HUMOTO"}}, np.zeros(1)))
        self.assertEqual(_first_frame_target_basin_terms((target_task, self_collision_task), (self_collision_limit, mimic_limit), (self_collision_limit,), (self_collision_limit,), {"L": {"source_dataset": "OMOMO"}}, None), ((target_task, self_collision_task), (mimic_limit,), (), (self_collision_limit,)))

    def test_omomo_final_does_not_preserve_stage12_self_collision_penetration(self):
        self_collision_limit = SimpleNamespace(_preserve_seed_distances=False)
        self_collision_limit.set_preserve_seed_distances = lambda enabled: setattr(self_collision_limit, "_preserve_seed_distances", bool(enabled))

        limits, tasks = _configure_final_collision_terms(self_collision_limit, None, {}, {"source_dataset": "OMOMO"}, {}, None, np.zeros(1, dtype=float), None, None)

        self.assertEqual(limits, (self_collision_limit,))
        self.assertEqual(tasks, ())
        self.assertFalse(self_collision_limit._preserve_seed_distances)

    def test_phase_one_requires_the_body_recovery_task(self):
        body_limit = object.__new__(SDFObjectCollisionLimit)
        body_limit.soft_feasibility_recovery = True

        with self.assertRaisesRegex(
            RuntimeError,
            "matching Phase-I collision task",
        ):
            _collision_feasibility_phase_terms(
                (),
                (body_limit,),
                (body_limit,),
            )


if __name__ == "__main__":
    unittest.main()
