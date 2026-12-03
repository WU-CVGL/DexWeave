import unittest
from pathlib import Path
from unittest.mock import patch

import mink
import mujoco
import numpy as np
import pinocchio as pin
import trimesh

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from motion.reference_targets import _LAFAN1_FOOT_AXIS_MAP, _remap_foot_transform
from retargeting.upper_body_refinement import FINAL_COLLISION_BODY_GROUPS, _build_final_self_collision_limit, _build_final_ground_collision_limit, _build_side_configs
from retargeting.body_retargeting import G1_BODY_COLLISION_CAPSULES, BodyRetargeter, mujoco_collision_group, _foot_detail_ownership_scale, _transport_torso_waist_correction, _zxy_angles
from geometry.mesh_collision import mujoco_emittable_self_collision_pairs, mujoco_self_collision_pairs
from solvers.mujoco_mink_ik_solver import COLLISION_FEASIBILITY_COMPARISON_EPSILON_M, JointMimicCouplingLimit, MujocoGeomGroundCollisionLimit, MujocoGeomSelfCollisionLimit, MujocoGeomSelfCollisionTask, PrimitiveCollisionShape, PrimitiveGroundCollisionLimit, PrimitiveGroundCollisionTask, PrimitiveSelfCollisionLimit, _SubsetPostureTask
from solvers.task_ik_solver import LinearVelocityTask


ROBOT_URDF = Path(DEFAULT_G1_DEXTEROUS_URDF)
ARM_GROUPS = {"l_upper_arm", "l_forearm", "r_upper_arm", "r_forearm"}
WRIST_GROUPS = {"l_wrist", "r_wrist"}
HAND_GROUPS = {"l_hand", "r_hand"}
ARM_AND_WRIST_GROUPS = ARM_GROUPS | WRIST_GROUPS


def _pair_names(limit):
    return {tuple(sorted((limit.primitives[int(i)].name, limit.primitives[int(j)].name))) for i, j in limit.pair_indices}


class Lafan1MacroCollisionTest(unittest.TestCase):
    def test_solver_validates_collision_on_the_exact_active_and_mimic_manifold(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        source_joint = macro.model.joints[macro.model.getJointId("left_shoulder_pitch_joint")]
        target_joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        inactive_joint = macro.model.joints[macro.model.getJointId("waist_yaw_joint")]
        source_q, target_q, inactive_q = int(source_joint.idx_q), int(target_joint.idx_q), int(inactive_joint.idx_q)
        source_v, target_v, inactive_v = int(source_joint.idx_v), int(target_joint.idx_v), int(inactive_joint.idx_v)
        source_mj_q, target_mj_q = int(macro.stage12_ik.pin_q_to_mj_q[source_q]), int(macro.stage12_ik.pin_q_to_mj_q[target_q])
        source_mj_v, target_mj_v, inactive_mj_v = int(macro.stage12_ik.pin_v_to_mj_v[source_v]), int(macro.stage12_ik.pin_v_to_mj_v[target_v]), int(macro.stage12_ik.pin_v_to_mj_v[inactive_v])
        manifold = JointMimicCouplingLimit(macro.stage12_ik.model, ((source_mj_q, target_mj_q, source_mj_v, target_mj_v, 0.5, 0.0),))
        q_seed = pin.neutral(macro.model)
        q_seed[3:7] = np.asarray((0.2, -0.3, 0.4, 0.8), dtype=float)
        q_seed[3:7] /= np.linalg.norm(q_seed[3:7])
        expected_root_quaternion = q_seed[3:7].copy()
        q_seed[source_q], q_seed[target_q] = 0.2, 0.1
        velocity = np.zeros((macro.stage12_ik.model.nv,), dtype=float)
        velocity[source_mj_v], velocity[target_mj_v], velocity[inactive_mj_v] = 0.4, -3.0, 0.7
        task = LinearVelocityTask(np.asarray([source_v], dtype=int), np.asarray([0.4], dtype=float), np.ones((1,), dtype=float))

        with patch("solvers.mujoco_mink_ik_solver.solve_collision_envelope_ik", return_value=velocity):
            result = macro.stage12_ik.solve(q_seed, (task,), active_v_indices=np.asarray([source_v, target_v], dtype=int), max_iters=1, configuration_manifolds=(manifold,))

        self.assertEqual(result.x[target_q], 0.5 * result.x[source_q])
        self.assertEqual(result.x[inactive_q], q_seed[inactive_q])
        np.testing.assert_array_equal(result.x[3:7], expected_root_quaternion)
        np.testing.assert_array_equal(macro.stage12_ik.mj_to_pin_q(macro.stage12_ik.pin_to_mj_q(result.x), result.x), result.x)
        with self.assertRaisesRegex(ValueError, "split a coupling"):
            manifold.validate_active_velocity_indices(np.asarray([source_mj_v], dtype=int))

    def test_lafan_foot_axis_map_preserves_source_toe_and_up_axes(self):
        source_pose = np.eye(4, dtype=float)
        mapped = _remap_foot_transform(source_pose, _LAFAN1_FOOT_AXIS_MAP)

        np.testing.assert_allclose(mapped[:3, 0], np.asarray([1.0, 0.0, 0.0]), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(mapped[:3, 2], np.asarray([0.0, 1.0, 0.0]), atol=1e-12, rtol=0.0)
        self.assertAlmostEqual(np.linalg.det(mapped[:3, :3]), 1.0)

    def test_qp_failure_is_reported_without_interrupting_the_frame_sequence(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        shoulder_v = int(macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")].idx_v)
        task = LinearVelocityTask(np.asarray([shoulder_v], dtype=int), np.asarray([1.0], dtype=float), np.asarray([1.0], dtype=float))
        with patch("solvers.mujoco_mink_ik_solver.solve_collision_envelope_ik", side_effect=RuntimeError("forced QP failure")):
            result = macro.stage12_ik.solve(q_seed, (task,), active_v_indices=np.asarray([shoulder_v], dtype=int), max_iters=1)
        self.assertFalse(result.success)
        self.assertIn("forced QP failure", result.message)
        np.testing.assert_allclose(result.x, q_seed, atol=1e-12, rtol=0.0)

    def test_body_capsules_enclose_the_urdf_collision_surface(self):
        specs_by_link = {}
        for spec in G1_BODY_COLLISION_CAPSULES:
            specs_by_link.setdefault(spec[2], []).append(spec)
        mesh_root = ROBOT_URDF.parent / "meshes"
        for link_name, specs in specs_by_link.items():
            if "shoulder_pitch" in link_name:
                self.assertGreaterEqual(float(specs[0][5]), float(np.hypot(0.03, 0.025)) - 1e-12)
                continue
            if "shoulder_roll" in link_name:
                self.assertGreaterEqual(float(specs[0][5]), float(np.hypot(0.03, 0.015)) - 1e-12)
                continue
            mesh_name = "torso_link_rev_1_0.STL" if link_name == "torso_link" else f"{link_name}.STL"
            vertices = np.unique(np.asarray(trimesh.load_mesh(mesh_root / mesh_name, process=True).vertices, dtype=float), axis=0)
            surface_clearances = []
            for _, _, _, local_a, local_b, radius in specs:
                local_a = np.asarray(local_a, dtype=float)
                local_b = np.asarray(local_b, dtype=float)
                segment = local_b - local_a
                denominator = float(segment @ segment)
                alpha = np.zeros((vertices.shape[0],), dtype=float) if denominator <= 1e-16 else np.clip(np.einsum("ij,j->i", vertices - local_a, segment) / denominator, 0.0, 1.0)
                surface_clearances.append(np.linalg.norm(vertices - local_a - alpha[:, None] * segment, axis=1) - float(radius))
            self.assertLessEqual(float(np.max(np.min(np.asarray(surface_clearances), axis=0))), 1e-9, msg=link_name)

    def test_lafan_final_ground_scope_uses_exact_arm_and_wrist_geometry(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        final_limit = _build_final_ground_collision_limit(macro, ground_groups=ARM_AND_WRIST_GROUPS)
        self.assertIsInstance(final_limit, MujocoGeomGroundCollisionLimit)
        self.assertEqual(set(final_limit.geom_groups.values()), ARM_AND_WRIST_GROUPS)
        self.assertTrue(HAND_GROUPS.isdisjoint(set(final_limit.geom_groups.values())))
        self.assertFalse(final_limit.project_shared_free_root)
        self.assertTrue(final_limit.allow_initial_infeasibility)

    def test_ground_geometry_only_suppresses_contact_owned_foot_detail(self):
        self.assertEqual(_foot_detail_ownership_scale(1.0, 0.0), 0.0)
        self.assertEqual(_foot_detail_ownership_scale(1.0, 1.0), 1.0)
        self.assertAlmostEqual(_foot_detail_ownership_scale(0.8, 0.75), 0.8, places=14)

    def test_torso_correction_transport_is_independent_of_the_human_euler_branch(self):
        previous_target = pin.exp3(np.deg2rad(np.asarray([90.0, 0.0, 0.0])))
        target_increment = pin.exp3(np.deg2rad(np.asarray([0.2, -0.1, 0.3])))
        current_target = previous_target @ target_increment
        previous_waist = np.deg2rad(np.asarray([20.0, 10.0, 25.0]))
        lower = np.deg2rad(np.asarray([-150.0, -30.0, -30.0]))
        upper = np.deg2rad(np.asarray([150.0, 30.0, 30.0]))

        transported = _transport_torso_waist_correction(current_target, previous_target, previous_waist, lower, upper)
        previous_actual_rotation = pin.AngleAxis(float(previous_waist[0]), np.asarray([0.0, 0.0, 1.0])).matrix() @ pin.AngleAxis(float(previous_waist[1]), np.asarray([1.0, 0.0, 0.0])).matrix() @ pin.AngleAxis(float(previous_waist[2]), np.asarray([0.0, 1.0, 0.0])).matrix()
        expected_rotation = current_target @ previous_target.T @ previous_actual_rotation

        np.testing.assert_allclose(transported, _zxy_angles(expected_rotation), atol=1e-12)

    def test_cached_wrapped_posture_error_matches_rebuilt_target_branch(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint type="hinge" limited="false"/><geom type="sphere" size="0.1"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        target = 3.13
        task = _SubsetPostureTask(model, target_q=np.asarray([target]), v_indices=np.asarray([0]), costs=np.asarray([1.0]), wrap=True)
        for current in (-9.4, -3.13, 0.2, 3.13, 9.4):
            configuration.update(np.asarray([current]))
            expected = (current - target + np.pi) % (2.0 * np.pi) - np.pi
            self.assertAlmostEqual(float(task.compute_error(configuration)[0]), expected, places=14)

    def test_first_verified_backtracking_keeps_a_positive_nonlinear_feasible_step(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        pin_q_index = int(joint.idx_q)
        pin_v_index = int(joint.idx_v)
        mj_q_index = int(macro.stage12_ik.pin_q_to_mj_q[pin_q_index])
        mj_v_index = int(macro.stage12_ik.pin_v_to_mj_v[pin_v_index])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)

        class CurvedFeasibleSet:
            use_first_verified_feasible_backtracking = True
            nonlinear_feasibility_tolerance = 0.0
            configuration_velocity_indices = np.asarray([mj_v_index], dtype=int)

            @staticmethod
            def margins(configuration):
                displacement = abs(float(configuration.q[mj_q_index]) - float(seed_mj[mj_q_index]))
                return np.asarray([1e-3 - np.sqrt(displacement)], dtype=float)

            nonlinear_feasibility_margins = margins

        limit = CurvedFeasibleSet()
        result = macro.stage12_ik.solve(q_seed, (LinearVelocityTask(np.asarray([pin_v_index], dtype=int), np.asarray([1.0], dtype=float), np.asarray([1.0], dtype=float)),), active_v_indices=np.asarray([pin_v_index], dtype=int), max_iters=1, max_step=0.1, damping=1e-6, feasibility_limits=(limit,), nonlinear_collision_step_resolution=1e-9)
        result_mj = macro.stage12_ik.pin_to_mj_q(result.x)
        displacement = float(result_mj[mj_q_index] - seed_mj[mj_q_index])
        macro.stage12_ik.configuration.update(result_mj)

        self.assertGreater(displacement, 0.0)
        self.assertLess(displacement, 1e-6)
        self.assertGreaterEqual(float(limit.margins(macro.stage12_ik.configuration)[0]), 0.0)
        self.assertGreater(float(result.history[0]["collision_step_scale"]), 0.0)

    def test_nonlinear_trial_uses_feasible_line_search_without_projection(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        tangent_joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        tangent_pin_q, tangent_pin_v = int(tangent_joint.idx_q), int(tangent_joint.idx_v)
        tangent_mj_q, tangent_mj_v = int(macro.stage12_ik.pin_q_to_mj_q[tangent_pin_q]), int(macro.stage12_ik.pin_v_to_mj_v[tangent_pin_v])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)
        dependency_calls = {"count": 0}

        class CurvedContactManifold:
            configuration_velocity_indices = np.asarray([tangent_mj_v], dtype=int)
            nonlinear_feasibility_velocity_indices_configuration_independent = True

            @staticmethod
            def margins(configuration):
                tangent = float(configuration.q[tangent_mj_q] - seed_mj[tangent_mj_q])
                return np.asarray([0.0025 - tangent * tangent], dtype=float)

            nonlinear_feasibility_margins = margins

            @staticmethod
            def nonlinear_feasibility_velocity_indices(configuration):
                del configuration
                dependency_calls["count"] += 1
                return (np.asarray([tangent_mj_v], dtype=int),)

            @staticmethod
            def project_nonlinear_feasible_configuration(configuration):
                del configuration
                raise AssertionError("A feasible SQP seed must not project a trial step")

        limit = CurvedContactManifold()
        task = LinearVelocityTask(np.asarray([tangent_pin_v], dtype=int), np.asarray([0.08], dtype=float), np.ones((1,), dtype=float))
        result = macro.stage12_ik.solve(q_seed, (task,), active_v_indices=np.asarray([tangent_pin_v], dtype=int), max_iters=1, max_step=0.1, damping=1e-6, feasibility_limits=(limit,))
        result_mj = macro.stage12_ik.pin_to_mj_q(result.x)
        macro.stage12_ik.configuration.update(result_mj)

        self.assertTrue(result.success, result.message)
        self.assertGreater(float(result_mj[tangent_mj_q] - seed_mj[tangent_mj_q]), 0.04)
        self.assertLessEqual(float(result_mj[tangent_mj_q] - seed_mj[tangent_mj_q]), 0.05 + 1e-8)
        self.assertGreaterEqual(float(limit.margins(macro.stage12_ik.configuration)[0]), -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
        self.assertGreater(float(result.history[0]["collision_step_scale"]), 0.0)
        self.assertLess(float(result.history[0]["collision_step_scale"]), 1.0)
        self.assertEqual(dependency_calls["count"], 1)

    def test_recoverable_initial_configuration_is_projected_before_sqp(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        pin_q_index, pin_v_index = int(joint.idx_q), int(joint.idx_v)
        mj_q_index, mj_v_index = int(macro.stage12_ik.pin_q_to_mj_q[pin_q_index]), int(macro.stage12_ik.pin_v_to_mj_v[pin_v_index])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)
        q_seed[pin_q_index] += 0.02

        class ProjectableInitialBoundary:
            allow_initial_infeasibility = True
            configuration_velocity_indices = np.asarray([mj_v_index], dtype=int)

            @staticmethod
            def margins(configuration):
                return np.asarray([float(seed_mj[mj_q_index] - configuration.q[mj_q_index])], dtype=float)

            nonlinear_feasibility_margins = margins

            @staticmethod
            def project_nonlinear_feasible_configuration(configuration):
                projected = np.asarray(configuration.q, dtype=float).copy()
                projected[mj_q_index] = min(float(projected[mj_q_index]), float(seed_mj[mj_q_index]))
                return projected

        limit = ProjectableInitialBoundary()
        stationary_task = LinearVelocityTask(np.asarray([pin_v_index], dtype=int), np.zeros((1,), dtype=float), np.ones((1,), dtype=float))
        result = macro.stage12_ik.solve(q_seed, (stationary_task,), active_v_indices=np.asarray([pin_v_index], dtype=int), max_iters=1, feasibility_limits=(limit,))
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(result.x))

        self.assertTrue(result.success, result.message)
        self.assertGreaterEqual(float(limit.margins(macro.stage12_ik.configuration)[0]), -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)

    def test_nonlinear_backtracking_preserves_independent_joint_motion(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        limited_joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        independent_joint = macro.model.joints[macro.model.getJointId("left_shoulder_pitch_joint")]
        limited_pin_q = int(limited_joint.idx_q)
        independent_pin_q = int(independent_joint.idx_q)
        limited_pin_v = int(limited_joint.idx_v)
        independent_pin_v = int(independent_joint.idx_v)
        limited_mj_q = int(macro.stage12_ik.pin_q_to_mj_q[limited_pin_q])
        independent_mj_q = int(macro.stage12_ik.pin_q_to_mj_q[independent_pin_q])
        limited_mj_v = int(macro.stage12_ik.pin_v_to_mj_v[limited_pin_v])
        independent_mj_v = int(macro.stage12_ik.pin_v_to_mj_v[independent_pin_v])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)

        class IndependentMargins:
            configuration_velocity_indices = np.asarray([limited_mj_v, independent_mj_v], dtype=int)

            @staticmethod
            def margins(configuration):
                return np.asarray([1e-3 - np.sqrt(abs(float(configuration.q[limited_mj_q] - seed_mj[limited_mj_q]))), 1.0 - abs(float(configuration.q[independent_mj_q] - seed_mj[independent_mj_q]))], dtype=float)

            @staticmethod
            def nonlinear_feasibility_velocity_indices(configuration):
                del configuration
                return (np.asarray([limited_mj_v], dtype=int), np.asarray([independent_mj_v], dtype=int))

        result = macro.stage12_ik.solve(q_seed, (LinearVelocityTask(np.asarray([limited_pin_v, independent_pin_v], dtype=int), np.asarray([0.1, 0.1], dtype=float), np.ones((2,), dtype=float)),), active_v_indices=np.asarray([limited_pin_v, independent_pin_v], dtype=int), max_iters=1, max_step=0.1, damping=1e-6, feasibility_limits=(IndependentMargins(),), nonlinear_collision_step_resolution=1e-9)
        result_mj = macro.stage12_ik.pin_to_mj_q(result.x)
        limited_delta = abs(float(result_mj[limited_mj_q] - seed_mj[limited_mj_q]))
        independent_delta = abs(float(result_mj[independent_mj_q] - seed_mj[independent_mj_q]))

        self.assertLess(limited_delta, 1e-6)
        self.assertGreater(independent_delta, 0.05)
        self.assertLess(float(result.history[0]["collision_step_scale"]), 0.1)

    def test_certified_collision_neutral_motion_ignores_only_float_comparison_noise(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        joint = macro.model.joints[macro.model.getJointId("left_shoulder_pitch_joint")]
        pin_q_index = int(joint.idx_q)
        pin_v_index = int(joint.idx_v)
        mj_q_index = int(macro.stage12_ik.pin_q_to_mj_q[pin_q_index])
        mj_v_index = int(macro.stage12_ik.pin_v_to_mj_v[pin_v_index])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)

        class RigidTransformRoundoff:
            configuration_velocity_indices = np.asarray([mj_v_index], dtype=int)

            @staticmethod
            def margins(configuration):
                moved = float(configuration.q[mj_q_index]) != float(seed_mj[mj_q_index])
                return np.asarray([-0.5 * COLLISION_FEASIBILITY_COMPARISON_EPSILON_M if moved else 0.0], dtype=float)

            @staticmethod
            def nonlinear_feasibility_velocity_indices(configuration):
                del configuration
                return (np.zeros((0,), dtype=int),)

        result = macro.stage12_ik.solve(q_seed, (LinearVelocityTask(np.asarray([pin_v_index], dtype=int), np.asarray([0.1], dtype=float), np.asarray([1.0], dtype=float)),), active_v_indices=np.asarray([pin_v_index], dtype=int), max_iters=1, max_step=0.1, damping=1e-6, feasibility_limits=(RigidTransformRoundoff(),))
        result_mj = macro.stage12_ik.pin_to_mj_q(result.x)

        self.assertTrue(result.success, result.message)
        self.assertGreater(abs(float(result_mj[mj_q_index] - seed_mj[mj_q_index])), 0.05)

    def test_certified_row_neutral_roundoff_does_not_freeze_independent_motion(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        limited_joint = macro.model.joints[macro.model.getJointId("left_shoulder_pitch_joint")]
        independent_joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        limited_pin_q, limited_pin_v = int(limited_joint.idx_q), int(limited_joint.idx_v)
        independent_pin_q, independent_pin_v = int(independent_joint.idx_q), int(independent_joint.idx_v)
        limited_mj_q, limited_mj_v = int(macro.stage12_ik.pin_q_to_mj_q[limited_pin_q]), int(macro.stage12_ik.pin_v_to_mj_v[limited_pin_v])
        independent_mj_q, independent_mj_v = int(macro.stage12_ik.pin_q_to_mj_q[independent_pin_q]), int(macro.stage12_ik.pin_v_to_mj_v[independent_pin_v])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)
        tolerance = 1e-6

        class RigidPairRoundoff:
            configuration_velocity_indices = np.asarray([limited_mj_v, independent_mj_v], dtype=int)

            @staticmethod
            def margins(configuration):
                rigid_roundoff = 0.2 * tolerance if float(configuration.q[independent_mj_q]) != float(seed_mj[independent_mj_q]) else 0.0
                return np.asarray([-rigid_roundoff - abs(float(configuration.q[limited_mj_q]) - float(seed_mj[limited_mj_q]))], dtype=float)

            nonlinear_feasibility_margins = margins

            @staticmethod
            def nonlinear_feasibility_velocity_indices(configuration):
                del configuration
                return (np.asarray([limited_mj_v], dtype=int),)

        result = macro.stage12_ik.solve(q_seed, (LinearVelocityTask(np.asarray([limited_pin_v, independent_pin_v], dtype=int), np.asarray([0.1, 0.1], dtype=float), np.ones((2,), dtype=float)),), active_v_indices=np.asarray([limited_pin_v, independent_pin_v], dtype=int), max_iters=1, max_step=0.1, damping=1e-6, feasibility_limits=(RigidPairRoundoff(),), feasibility_tolerance=tolerance, nonlinear_collision_step_resolution=1e-9)
        result_mj = macro.stage12_ik.pin_to_mj_q(result.x)

        self.assertTrue(result.success, result.message)
        self.assertLess(abs(float(result_mj[limited_mj_q] - seed_mj[limited_mj_q])), 1e-6)
        self.assertGreater(abs(float(result_mj[independent_mj_q] - seed_mj[independent_mj_q])), 0.05)

    def test_nonlinear_feasibility_stays_inside_the_declared_numerical_boundary(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        pin_q_index = int(joint.idx_q)
        pin_v_index = int(joint.idx_v)
        mj_q_index = int(macro.stage12_ik.pin_q_to_mj_q[pin_q_index])
        mj_v_index = int(macro.stage12_ik.pin_v_to_mj_v[pin_v_index])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)
        tolerance = 5e-6

        class NumericalBoundary:
            allow_initial_infeasibility = True
            nonlinear_feasibility_tolerance = tolerance
            configuration_velocity_indices = np.asarray([mj_v_index], dtype=int)

            @staticmethod
            def margins(configuration):
                return np.asarray([-abs(float(configuration.q[mj_q_index]) - float(seed_mj[mj_q_index]))], dtype=float)

            nonlinear_feasibility_margins = margins

        limit = NumericalBoundary()
        result = macro.stage12_ik.solve(q_seed, (LinearVelocityTask(np.asarray([pin_v_index], dtype=int), np.asarray([1.0], dtype=float), np.asarray([1.0], dtype=float)),), active_v_indices=np.asarray([pin_v_index], dtype=int), max_iters=22, max_step=0.1, damping=1e-6, feasibility_limits=(limit,), feasibility_tolerance=1e-6)
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(result.x))
        margin = float(limit.margins(macro.stage12_ik.configuration)[0])

        self.assertGreaterEqual(margin, -(tolerance + 1.01 * COLLISION_FEASIBILITY_COMPARISON_EPSILON_M))

    def test_trial_may_use_the_declared_collision_residual_band(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        pin_q_index = int(joint.idx_q)
        pin_v_index = int(joint.idx_v)
        mj_q_index = int(macro.stage12_ik.pin_q_to_mj_q[pin_q_index])
        mj_v_index = int(macro.stage12_ik.pin_v_to_mj_v[pin_v_index])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)
        tolerance = 5e-6
        seed_margin = -0.98 * tolerance

        class NumericalToleranceEdge:
            allow_initial_infeasibility = True
            nonlinear_feasibility_tolerance = tolerance
            configuration_velocity_indices = np.asarray([mj_v_index], dtype=int)

            @staticmethod
            def margins(configuration):
                displacement = abs(float(configuration.q[mj_q_index]) - float(seed_mj[mj_q_index]))
                return np.asarray([seed_margin - displacement], dtype=float)

            nonlinear_feasibility_margins = margins

        limit = NumericalToleranceEdge()
        result = macro.stage12_ik.solve(q_seed, (LinearVelocityTask(np.asarray([pin_v_index], dtype=int), np.asarray([1.0], dtype=float), np.asarray([1.0], dtype=float)),), active_v_indices=np.asarray([pin_v_index], dtype=int), max_iters=1, max_step=0.1, damping=1e-6, feasibility_limits=(limit,), feasibility_tolerance=1e-6)
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(result.x))

        self.assertTrue(result.success, result.message)
        final_margin = float(limit.margins(macro.stage12_ik.configuration)[0])
        self.assertGreaterEqual(final_margin, -(tolerance + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M))
        self.assertLess(final_margin, seed_margin)

    def test_nonlinear_backtracking_does_not_cross_the_declared_numerical_boundary(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        pin_q_index = int(joint.idx_q)
        pin_v_index = int(joint.idx_v)
        mj_q_index = int(macro.stage12_ik.pin_q_to_mj_q[pin_q_index])
        mj_v_index = int(macro.stage12_ik.pin_v_to_mj_v[pin_v_index])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)
        seed_margin = -1e-6

        class NumericalMargin:
            allow_initial_infeasibility = True
            nonlinear_feasibility_tolerance = 5e-6
            configuration_velocity_indices = np.asarray([mj_v_index], dtype=int)

            @staticmethod
            def margins(configuration):
                displacement = abs(float(configuration.q[mj_q_index]) - float(seed_mj[mj_q_index]))
                return np.asarray([seed_margin - displacement], dtype=float)

            nonlinear_feasibility_margins = margins

        limit = NumericalMargin()
        result = macro.stage12_ik.solve(q_seed, (LinearVelocityTask(np.asarray([pin_v_index], dtype=int), np.asarray([1.0], dtype=float), np.asarray([1.0], dtype=float)),), active_v_indices=np.asarray([pin_v_index], dtype=int), max_iters=4, max_step=0.1, damping=1e-6, feasibility_limits=(limit,))
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(result.x))

        self.assertTrue(result.success, result.message)
        final_margin = float(limit.margins(macro.stage12_ik.configuration)[0])
        self.assertGreaterEqual(final_margin, -(limit.nonlinear_feasibility_tolerance + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M))
        self.assertLess(final_margin, seed_margin)

    def test_strict_nonlinear_collision_still_rejects_a_truly_invalid_seed(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        joint = macro.model.joints[macro.model.getJointId("right_shoulder_pitch_joint")]
        mj_v_index = int(macro.stage12_ik.pin_v_to_mj_v[int(joint.idx_v)])

        class InvalidHalfSpace:
            configuration_velocity_indices = np.asarray([mj_v_index], dtype=int)

            @staticmethod
            def margins(configuration):
                return np.asarray([-1e-3], dtype=float)

            nonlinear_feasibility_margins = margins

        with self.assertRaisesRegex(ValueError, "initial configuration within tolerance"):
            macro.stage12_ik.solve(q_seed, (), active_v_indices=np.asarray([int(joint.idx_v)], dtype=int), feasibility_limits=(InvalidHalfSpace(),))

    def test_macro_arm_wrist_clearance_joins_nonhand_self_and_ground_scope(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        stage1_groups = {str(primitive.group) for primitive in macro.stage1_collision_primitives}
        ground_groups = {str(primitive.group) for primitive in macro.stage1_ground_collision_limit.primitives}

        self.assertTrue(ARM_AND_WRIST_GROUPS.issubset(stage1_groups))
        self.assertTrue(HAND_GROUPS.isdisjoint(stage1_groups))
        self.assertTrue(ARM_AND_WRIST_GROUPS.issubset(ground_groups))
        self.assertTrue(HAND_GROUPS.isdisjoint(ground_groups))
        self.assertEqual(ground_groups, stage1_groups)
        self.assertIsInstance(macro.stage1_ground_collision_limit, MujocoGeomGroundCollisionLimit)

    def test_exact_ground_reports_clearance_for_one_semantic_group(self):
        macro = BodyRetargeter(str(ROBOT_URDF))
        limit = macro.stage1_ground_collision_limit
        q_seed = pin.neutral(macro.model)
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(q_seed))
        pelvis_slots = limit._geom_slots_by_group["pelvis"]
        pelvis_floor_z = min(float(limit._geom_support_point_world(macro.stage12_ik.configuration.data, int(limit.geom_ids[int(slot)]))[2]) for slot in pelvis_slots)
        limit.set_floor_z(pelvis_floor_z)

        self.assertAlmostEqual(limit.minimum_group_clearance(macro.stage12_ik.configuration, "pelvis"), 0.0, places=12)
        with self.assertRaisesRegex(KeyError, "no geometry group"):
            limit.minimum_group_clearance(macro.stage12_ik.configuration, "unknown")

    def test_macro_exact_body_and_final_arm_collision_ownership(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        self.assertTrue(macro.stage1_ground_collision_limit.margin_specific_backtracking)
        full_limit = macro.stage1_self_collision_limit
        body_limit = macro.stage1_exact_self_collision_limit
        self.assertIsNotNone(full_limit)
        self.assertIsNotNone(body_limit)
        self.assertFalse(full_limit.margin_specific_backtracking)
        self.assertIsInstance(body_limit, MujocoGeomSelfCollisionLimit)
        self.assertTrue(body_limit.margin_specific_backtracking)
        self.assertTrue(body_limit.constrain_all_near_pairs)
        self.assertTrue(body_limit.broadphase.margin_specific_backtracking)
        self.assertEqual(body_limit.minimum_distance, 0.0)
        self.assertEqual(_pair_names(body_limit.broadphase), _pair_names(full_limit))
        groups = set(body_limit.geom_groups.values())
        self.assertTrue(ARM_AND_WRIST_GROUPS.issubset(groups))
        self.assertTrue(HAND_GROUPS.isdisjoint(groups))
        canonical_arm_pairs = {pair for pair in mujoco_self_collision_pairs(body_limit.model, body_limit.geom_groups) if any(body_limit.geom_groups[geom_id] in ARM_AND_WRIST_GROUPS for geom_id in pair)}
        self.assertTrue(canonical_arm_pairs)
        final_limit = _build_final_self_collision_limit(macro, {}, include_hand_geometry=False)
        self.assertTrue(ARM_AND_WRIST_GROUPS.issubset(set(final_limit.geom_groups.values())))

    def test_lafan_body_collision_does_not_add_a_dataset_specific_feasibility_reserve(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        self.assertFalse(hasattr(macro.stage1_exact_self_collision_limit, "nonlinear_feasibility_tolerance"))
        self.assertFalse(hasattr(macro.stage1_ground_collision_limit, "nonlinear_feasibility_tolerance"))

    def test_lafan_macro_preserves_baseline_emittable_body_pairs(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        exact = macro.stage1_exact_self_collision_limit
        group_pairs = {tuple(sorted((exact.geom_groups[left], exact.geom_groups[right]))) for left, right in exact.geom_id_pairs}
        self.assertIn(("l_shank", "r_shank"), group_pairs)
        self.assertIn(("r_thigh", "torso"), group_pairs)
        body_geoms = {geom_id for geom_id, group in exact.geom_groups.items() if group not in ARM_AND_WRIST_GROUPS}
        body_pairs = mujoco_emittable_self_collision_pairs(exact.model, body_geoms)
        self.assertTrue(body_pairs.issubset(set(exact.geom_id_pairs)))
        self.assertEqual(frozenset(exact.geom_id_pairs), mujoco_emittable_self_collision_pairs(exact.model, exact.geom_groups))

    def test_lafan_pelvis_thigh_backtracking_does_not_freeze_the_rest_of_the_robot(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        exact = macro.stage1_exact_self_collision_limit
        group_slot = exact.group_pairs.index(("l_thigh", "pelvis"))
        expected = {int(macro.stage12_ik.pin_v_to_mj_v[int(macro.model.joints[macro.model.getJointId(name)].idx_v)]) for name in ("left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint")}

        self.assertEqual(set(exact._group_velocity_indices[group_slot].tolist()), expected)

    def test_mujoco_emittable_pairs_keep_grandparent_contacts_but_not_joint_shells(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="root"><freejoint/><geom name="root_geom" type="sphere" size="0.01"/><body name="child"><joint type="hinge"/><geom name="child_geom" type="sphere" size="0.01"/><body name="grandchild"><joint type="hinge"/><geom name="grandchild_geom" type="sphere" size="0.01"/></body></body></body></worldbody></mujoco>')
        root_geom = int(model.geom("root_geom").id)
        child_geom = int(model.geom("child_geom").id)
        grandchild_geom = int(model.geom("grandchild_geom").id)
        pairs = mujoco_emittable_self_collision_pairs(model, (root_geom, child_geom, grandchild_geom))

        self.assertNotIn(tuple(sorted((root_geom, child_geom))), pairs)
        self.assertNotIn(tuple(sorted((child_geom, grandchild_geom))), pairs)
        self.assertIn(tuple(sorted((root_geom, grandchild_geom))), pairs)

    def test_lafan_macro_analysis_geometry_excludes_hands_and_fingertips(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        limit = macro.stage1_self_collision_limit
        self.assertIsNotNone(limit)
        groups = {str(primitive.group) for primitive in limit.primitives}
        self.assertTrue(ARM_AND_WRIST_GROUPS.issubset(groups))
        self.assertTrue(HAND_GROUPS.isdisjoint(groups))
        self.assertFalse(any("fingertip" in str(primitive.name) for primitive in limit.primitives))
        self.assertAlmostEqual(limit.minimum_distance, 0.005, places=12)

    def test_lafan_final_and_macro_cover_all_emitted_nonhand_pairs(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        limit = _build_final_self_collision_limit(macro, {}, include_hand_geometry=False)

        self.assertIsNotNone(limit)
        self.assertEqual(limit.minimum_distance, 0.0)
        self.assertTrue(limit.allow_initial_infeasibility)
        self.assertTrue(limit.margin_specific_backtracking)
        self.assertTrue(WRIST_GROUPS.issubset(set(limit.geom_groups.values())))
        self.assertTrue(HAND_GROUPS.isdisjoint(set(limit.geom_groups.values())))
        self.assertIsInstance(limit.broadphase, PrimitiveSelfCollisionLimit)
        exact_group_pairs = {tuple(sorted((limit.geom_groups[int(left_index)], limit.geom_groups[int(right_index)]))) for left_index, right_index in limit.geom_id_pairs}
        self.assertIn(("l_wrist", "r_wrist"), exact_group_pairs)
        self.assertIn(("l_forearm", "r_forearm"), exact_group_pairs)
        self.assertIn(("l_forearm", "torso"), exact_group_pairs)
        self.assertIn(("l_upper_arm", "torso"), exact_group_pairs)
        self.assertNotIn(("r_foot", "torso"), exact_group_pairs)
        self.assertNotIn(("l_thigh", "torso"), exact_group_pairs)
        self.assertNotIn(("l_shank", "r_shank"), exact_group_pairs)
        final_affected_groups = ARM_AND_WRIST_GROUPS
        expected = frozenset(pair for pair in mujoco_emittable_self_collision_pairs(limit.model, limit.geom_groups) if limit.geom_groups[pair[0]] in final_affected_groups or limit.geom_groups[pair[1]] in final_affected_groups)
        self.assertEqual(frozenset(limit.geom_id_pairs), expected)
        official_geoms = {
            geom_id for geom_id in range(limit.model.ngeom)
            if limit.model.geom_bodyid[geom_id] > 0
            and (limit.model.geom_contype[geom_id] or limit.model.geom_conaffinity[geom_id])
            and mujoco_collision_group(limit.model, geom_id) not in HAND_GROUPS
        }
        self.assertEqual(frozenset(macro.stage1_exact_self_collision_limit.geom_id_pairs) | expected, mujoco_emittable_self_collision_pairs(limit.model, official_geoms))
        by_body = {name: {g for g in limit.geom_groups if int(limit.model.geom_bodyid[g]) == int(limit.model.body(name).id)} for name in ("torso_link", "left_shoulder_pitch_link", "left_shoulder_yaw_link")}
        yaw_pairs = {tuple(sorted((a,b))) for a in by_body["torso_link"] for b in by_body["left_shoulder_yaw_link"]}
        pitch_pairs = {tuple(sorted((a,b))) for a in by_body["torso_link"] for b in by_body["left_shoulder_pitch_link"]}
        self.assertTrue(yaw_pairs and yaw_pairs.issubset(expected))
        self.assertTrue(pitch_pairs.isdisjoint(expected))

    def test_standard_final_uses_urdf_surfaces_with_capsules_only_as_broadphase(self):
        macro = BodyRetargeter(str(ROBOT_URDF))
        side_cfg = _build_side_configs(macro.model, macro.data, macro, str(ROBOT_URDF), optimize_fingers=True)
        self.assertTrue(all(int(cfg["torso_id"]) == int(macro.ids["torso"]) for cfg in side_cfg.values()))
        limit = _build_final_self_collision_limit(macro, side_cfg)

        self.assertIsInstance(limit, MujocoGeomSelfCollisionLimit)
        self.assertIsInstance(limit.broadphase, PrimitiveSelfCollisionLimit)
        self.assertAlmostEqual(limit.minimum_distance, 0.0, places=12)
        self.assertTrue(HAND_GROUPS.issubset(set(limit.geom_groups.values())))
        self.assertTrue(set(FINAL_COLLISION_BODY_GROUPS).issubset(set(limit.geom_groups.values())))
        exact_group_pairs = {tuple(sorted((limit.geom_groups[left], limit.geom_groups[right]))) for left, right in limit.geom_id_pairs}
        moving_groups = ARM_AND_WRIST_GROUPS | HAND_GROUPS
        self.assertTrue(all(bool(set(pair) & moving_groups) for pair in exact_group_pairs))
        expected = frozenset(pair for pair in mujoco_self_collision_pairs(limit.model, limit.geom_groups) if limit.geom_groups[pair[0]] in moving_groups or limit.geom_groups[pair[1]] in moving_groups)
        self.assertEqual(frozenset(limit.geom_id_pairs), expected)
        self.assertIn(("l_hand", "l_hand"), exact_group_pairs)
        self.assertIn(("r_hand", "r_hand"), exact_group_pairs)

    def test_exact_lafan_self_collision_backtracks_only_relative_pair_joints(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="root"><freejoint/><geom type="sphere" size="0.001" mass="1" contype="0" conaffinity="0"/><body name="left"><joint name="left_joint" type="hinge"/><geom name="left_geom" type="sphere" size="0.01"/></body><body name="left_far" pos="0.1 0 0"><joint name="left_far_joint" type="hinge"/><geom name="left_far_geom" type="sphere" size="0.01"/></body><body name="right" pos="0.015 0 0"><joint name="right_joint" type="hinge"/><geom name="right_geom" type="sphere" size="0.01"/></body></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        left_body = int(model.body("left").id)
        right_body = int(model.body("right").id)
        left_far_body = int(model.body("left_far").id)
        primitives = (PrimitiveCollisionShape(name="left_capsule", group="left", body_id=left_body, local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01), PrimitiveCollisionShape(name="left_far_capsule", group="left", body_id=left_far_body, local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01), PrimitiveCollisionShape(name="right_capsule", group="right", body_id=right_body, local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("left", "right"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {int(model.geom("left_geom").id): "left", int(model.geom("left_far_geom").id): "left", int(model.geom("right_geom").id): "right"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035, margin_specific_backtracking=True)

        dependencies = exact.nonlinear_feasibility_velocity_indices(configuration)
        left_v = int(model.jnt_dofadr[int(model.joint("left_joint").id)])
        left_far_v = int(model.jnt_dofadr[int(model.joint("left_far_joint").id)])
        right_v = int(model.jnt_dofadr[int(model.joint("right_joint").id)])

        self.assertEqual(len(dependencies), 1)
        self.assertEqual(set(dependencies[0].tolist()), {left_v, left_far_v, right_v})
        self.assertTrue(set(range(6)).isdisjoint(dependencies[0].tolist()))

    def test_exact_lafan_self_collision_uses_conservative_sphere_pruning(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving" pos="0 0 0"><freejoint/><geom type="sphere" size="0.01" contype="1" conaffinity="1"/></body><body name="body" pos="0.1 0 0"><freejoint/><geom type="sphere" size="0.01" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        moving_body = int(model.body("moving").id)
        body_body = int(model.body("body").id)
        primitives = (
            PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=moving_body, local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08),
            PrimitiveCollisionShape(name="body_capsule", group="body", body_id=body_body, local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08),
        )
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {0: "moving", 1: "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035)

        self.assertLess(broadphase.minimum_margin(configuration), 0.0)
        self.assertGreater(exact.minimum_margin(configuration), 0.035 - 1e-12)
        self.assertEqual(exact.last_stats["broadphase_candidate_group_count"], 0)
        self.assertEqual(exact.last_stats["evaluated_pair_count"], 0)
        self.assertEqual(exact.last_stats["violation_count"], 0)

    def test_exact_lafan_self_collision_prunes_far_convex_components_inside_a_near_group_pair(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><freejoint/><geom name="moving_near" type="sphere" size="0.01"/><geom name="moving_far" type="sphere" size="0.01" pos="10 0 0"/></body><body name="body" pos="0.03 0 0"><geom name="body_near" type="sphere" size="0.01"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08), PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {int(model.geom("moving_near").id): "moving", int(model.geom("moving_far").id): "moving", int(model.geom("body_near").id): "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035)

        exact.compute_qp_inequalities(configuration, 1.0)
        self.assertEqual(len(exact.geom_id_pairs), 2)
        self.assertEqual(exact.last_stats["broadphase_candidate_group_count"], 1)
        self.assertEqual(exact.last_stats["evaluated_pair_count"], 1)

    def test_exact_lafan_self_collision_constrains_the_closest_convex_pair_per_body_pair(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><freejoint/><geom name="moving_a" type="sphere" size="0.01" pos="0 0.005 0"/><geom name="moving_b" type="sphere" size="0.01" pos="0 -0.005 0"/></body><body name="body" pos="0.015 0 0"><geom name="body_geom" type="sphere" size="0.01"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08), PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {int(model.geom("moving_a").id): "moving", int(model.geom("moving_b").id): "moving", int(model.geom("body_geom").id): "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035)

        constraint = exact.compute_qp_inequalities(configuration, 1.0)
        task = MujocoGeomSelfCollisionTask(exact, physical_clearance=True)
        self.assertEqual(len(exact.geom_id_pairs), 2)
        self.assertEqual(len(exact.group_pairs), 1)
        self.assertEqual(exact.last_stats["evaluated_pair_count"], 2)
        self.assertEqual(exact.last_stats["active_count"], 1)
        self.assertEqual(constraint.G.shape, (1, model.nv))
        self.assertEqual(task.compute_error(configuration).shape, (1,))

    def test_exact_lafan_self_collision_retains_a_trial_blocking_convex_pair_with_its_own_distance(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><freejoint/><geom name="moving_a" type="sphere" size="0.01" pos="0 0.02 0"/><geom name="moving_b" type="sphere" size="0.01" pos="0 -0.02 0"/></body><body name="body" pos="0.025 0.02 0"><geom name="body_geom" type="sphere" size="0.01"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08), PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {int(model.geom("moving_a").id): "moving", int(model.geom("moving_b").id): "moving", int(model.geom("body_geom").id): "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035)
        initial_q = np.asarray(configuration.q, dtype=float).copy()

        initial_constraint = exact.compute_qp_inequalities(configuration, 1.0)
        initial_active_slot = int(exact._group_active_pair_slots[0])
        trial_q = initial_q.copy()
        trial_q[:3] = np.asarray([0.01, 0.0, 0.0], dtype=float)
        trial_q[3:7] = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=float)
        configuration.update(trial_q)
        self.assertTrue(exact.register_nonlinear_trial_violations(configuration, np.zeros((1,), dtype=float)))
        trial_active_slot = int(exact._group_active_pair_slots[0])
        self.assertNotEqual(trial_active_slot, initial_active_slot)

        configuration.update(initial_q)
        retained_constraint = exact.compute_qp_inequalities(configuration, 1.0)
        active_slots = np.asarray(sorted((initial_active_slot, trial_active_slot)), dtype=int)
        expected_bounds = exact.gain * (exact._distances[active_slots] - exact._target_group_distances[0]) + exact.bound_relaxation
        self.assertEqual(initial_constraint.G.shape, (1, model.nv))
        self.assertEqual(retained_constraint.G.shape, (2, model.nv))
        np.testing.assert_allclose(retained_constraint.h, expected_bounds, atol=1e-12, rtol=0.0)

        exact.begin_nonlinear_solve()
        self.assertEqual(exact.compute_qp_inequalities(configuration, 1.0).G.shape, (1, model.nv))

    def test_exact_stage1_self_collision_constrains_all_near_convex_pairs(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><freejoint/><geom name="moving_a" type="sphere" size="0.01" pos="0 0.005 0"/><geom name="moving_b" type="sphere" size="0.01" pos="0 -0.005 0"/></body><body name="body" pos="0.015 0 0"><geom name="body_geom" type="sphere" size="0.01"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08), PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.08))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {int(model.geom("moving_a").id): "moving", int(model.geom("moving_b").id): "moving", int(model.geom("body_geom").id): "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035, constrain_all_near_pairs=True)

        constraint = exact.compute_qp_inequalities(configuration, 1.0)
        self.assertEqual(exact.last_stats["evaluated_pair_count"], 2)
        self.assertEqual(exact.last_stats["active_count"], 2)
        self.assertEqual(constraint.G.shape, (2, model.nv))

    def test_selected_exact_collision_margins_equal_the_full_unfiltered_rows(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        exact = _build_final_self_collision_limit(macro, {}, include_hand_geometry=False)
        configuration = macro.stage12_ik.configuration
        configuration.update(macro.stage12_ik.pin_to_mj_q(pin.neutral(macro.model)))
        full_margins = exact.margins(configuration)
        selected_rows = np.arange(0, len(exact.group_pairs), 3, dtype=int)

        selected_margins = exact.nonlinear_feasibility_selected_margins(configuration, selected_rows)
        certified_margins = exact.nonlinear_feasibility_selected_margins_for_bounds(configuration, selected_rows, np.zeros(selected_rows.shape, dtype=float))

        np.testing.assert_allclose(selected_margins, full_margins[selected_rows], atol=0.0, rtol=0.0)
        np.testing.assert_array_equal(certified_margins >= -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M, full_margins[selected_rows] >= -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)

    def test_exact_lafan_ground_collision_uses_capsules_only_as_a_broad_phase(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="body" pos="0 0 0.1"><freejoint/><geom type="sphere" size="0.01" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitive = PrimitiveCollisionShape(name="broadphase_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.1)
        broadphase = PrimitiveGroundCollisionLimit(model, (primitive,), detection_distance=0.035)
        broadphase.set_floor_z(0.0)
        exact = MujocoGeomGroundCollisionLimit(model, {0: "body"}, broadphase=broadphase, detection_distance=0.035)
        exact.set_floor_z(0.0)

        self.assertAlmostEqual(float(broadphase.minimum_margin(configuration)), 0.0, places=12)
        self.assertAlmostEqual(float(exact.minimum_margin(configuration)), 0.035, places=12)
        self.assertEqual(exact.last_stats["broadphase_candidate_group_count"], 1)
        self.assertEqual(exact.last_stats["violation_count"], 0)

    def test_exact_lafan_self_collision_does_not_inherit_capsule_clearance(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><freejoint/><geom type="sphere" size="0.01" contype="1" conaffinity="1"/></body><body name="body" pos="0.02 0 0"><geom type="sphere" size="0.01" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01), PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.005, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {0: "moving", 1: "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035)

        self.assertGreaterEqual(float(exact.minimum_margin(configuration)), -1e-12)
        self.assertGreaterEqual(float(exact.physical_margins(configuration)[0]), -1e-12)
        self.assertAlmostEqual(float(exact._minimum_group_distances[0]), 0.0, places=12)

    def test_exact_lafan_self_collision_has_an_outward_recovery_gradient(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><freejoint/><geom type="sphere" size="0.01" contype="1" conaffinity="1"/></body><body name="body" pos="0.015 0 0"><geom type="sphere" size="0.01" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (
            PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01),
            PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01),
        )
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {0: "moving", 1: "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035)
        constraint = exact.compute_qp_inequalities(configuration, 1.0)

        self.assertLess(exact.minimum_margin(configuration), 0.0)
        self.assertEqual(constraint.G.shape, (1, model.nv))
        self.assertGreater(float(constraint.G[0, 0]), 0.0)
        self.assertAlmostEqual(float(constraint.h[0]), 0.0, places=12)

    def test_exact_self_collision_projection_applies_only_a_relative_normal_correction(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><freejoint/><geom name="moving_geom" type="sphere" size="0.01"/></body><body name="body" pos="0.015 0 0"><geom name="body_geom" type="sphere" size="0.01"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01), PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {int(model.geom("moving_geom").id): "moving", int(model.geom("body_geom").id): "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035, margin_specific_backtracking=True)
        projected = exact.project_nonlinear_feasible_configuration(configuration, limits=())
        configuration.update(projected)

        self.assertLess(float(projected[0]), 0.0)
        np.testing.assert_allclose(projected[1:3], np.zeros((2,), dtype=float), atol=1e-12, rtol=0.0)
        self.assertGreaterEqual(float(exact.minimum_margin(configuration)), -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)

    def test_exact_lafan_convex_mesh_overlap_has_signed_depth_and_outward_gradient(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><asset><mesh name="cube" vertex="-0.01 -0.01 -0.01  0.01 -0.01 -0.01  -0.01 0.01 -0.01  0.01 0.01 -0.01  -0.01 -0.01 0.01  0.01 -0.01 0.01  -0.01 0.01 0.01  0.01 0.01 0.01"/></asset><worldbody><body name="moving"><freejoint/><geom type="mesh" mesh="cube" contype="1" conaffinity="1"/></body><body name="body" pos="0.015 0 0"><geom type="mesh" mesh="cube" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01), PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {0: "moving", 1: "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035)
        constraint = exact.compute_qp_inequalities(configuration, 1.0)

        self.assertAlmostEqual(float(exact.minimum_margin(configuration)), -0.005, places=6)
        self.assertEqual(constraint.G.shape, (1, model.nv))
        self.assertGreater(float(constraint.G[0, 0]), 0.0)

    def test_exact_lafan_self_collision_uses_the_physical_group_boundary(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><freejoint/><geom type="sphere" size="0.01" contype="1" conaffinity="1"/></body><body name="body" pos="0.015 0 0"><geom type="sphere" size="0.01" contype="1" conaffinity="1"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01), PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {0: "moving", 1: "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035)

        exact._target_group_distances[0] = -0.005
        exact.reset_physical_targets()
        hard_margin = exact.margins(configuration)
        physical_margin = exact.physical_margins(configuration)
        task_error = MujocoGeomSelfCollisionTask(exact, physical_clearance=True).compute_error(configuration)

        self.assertAlmostEqual(float(exact._target_group_distances[0]), 0.0, places=6)
        self.assertAlmostEqual(float(hard_margin[0]), -0.005, places=6)
        self.assertAlmostEqual(float(physical_margin[0]), -0.005, places=6)
        self.assertAlmostEqual(float(task_error[0]), -0.005, places=6)

    def test_exact_lafan_self_collision_never_relaxes_the_physical_boundary_to_the_seed(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><freejoint/><geom type="sphere" size="0.01"/></body><body name="body" pos="0.015 0 0"><geom type="sphere" size="0.01"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitives = (PrimitiveCollisionShape(name="moving_capsule", group="moving", body_id=int(model.body("moving").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01), PrimitiveCollisionShape(name="body_capsule", group="body", body_id=int(model.body("body").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.01))
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), allowed_group_pairs=(("moving", "body"),), minimum_distance=0.0, detection_distance=0.035)
        exact = MujocoGeomSelfCollisionLimit(model, {0: "moving", 1: "body"}, broadphase=broadphase, minimum_distance=0.0, detection_distance=0.035)

        exact.reset_physical_targets()
        self.assertAlmostEqual(float(exact.margins(configuration)[0]), -0.005, places=6)
        self.assertAlmostEqual(float(exact.physical_margins(configuration)[0]), -0.005, places=6)
        self.assertAlmostEqual(float(MujocoGeomSelfCollisionTask(exact, physical_clearance=True).compute_error(configuration)[0]), -0.005, places=6)
        deeper = np.asarray(configuration.q, dtype=float).copy()
        deeper[0] = 0.002
        configuration.update(deeper)
        self.assertAlmostEqual(float(exact.margins(configuration)[0]), -0.007, places=6)
        shallower = deeper.copy()
        shallower[0] = -0.002
        configuration.update(shallower)
        self.assertAlmostEqual(float(exact.margins(configuration)[0]), -0.003, places=6)

    def test_lafan_and_default_use_the_same_urdf_fitted_body_capsules(self):
        lafan = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        default = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=False)
        lafan_primitives = {primitive.name: primitive for primitive in lafan.collision_primitives}
        default_primitives = {primitive.name: primitive for primitive in default.collision_primitives}
        self.assertEqual(set(lafan_primitives), set(default_primitives))
        for name, _, _, _, _, _ in G1_BODY_COLLISION_CAPSULES:
            with self.subTest(name=name):
                np.testing.assert_allclose(lafan_primitives[name].local_a, default_primitives[name].local_a, atol=1e-12)
                np.testing.assert_allclose(lafan_primitives[name].local_b, default_primitives[name].local_b, atol=1e-12)
                self.assertAlmostEqual(lafan_primitives[name].radius, default_primitives[name].radius, places=12)

    def test_body_capsules_follow_each_articulated_urdf_collision_link(self):
        links = {link_name for _, _, link_name, _, _, _ in G1_BODY_COLLISION_CAPSULES}
        self.assertTrue({"left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link", "left_ankle_pitch_link"}.issubset(links))
        self.assertTrue({"right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link", "right_knee_link", "right_ankle_pitch_link"}.issubset(links))
        self.assertTrue({"left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link", "left_elbow_link"}.issubset(links))
        self.assertTrue({"right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link", "right_elbow_link"}.issubset(links))

    def test_forearm_capsules_do_not_duplicate_the_wrist_region(self):
        specs = {name: (np.asarray(local_a), np.asarray(local_b), radius) for name, _, _, local_a, local_b, radius in G1_BODY_COLLISION_CAPSULES}
        for name in ("g1:left_elbow", "g1:right_elbow"):
            with self.subTest(name=name):
                local_a, local_b, radius = specs[name]
                self.assertLessEqual(max(local_a[0], local_b[0]) + radius, 0.109)

    def test_lafan_macro_ground_collision_allows_contact_and_constrains_arm_penetration(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        full_names = {primitive.name for primitive in macro.stage1_ground_collision_limit.primitives}

        self.assertTrue(full_names)
        self.assertTrue(ARM_GROUPS.issubset({str(primitive.group) for primitive in macro.stage1_ground_collision_limit.primitives}))
        self.assertTrue(WRIST_GROUPS.issubset({str(primitive.group) for primitive in macro.stage1_ground_collision_limit.primitives}))
        self.assertTrue(macro.stage1_ground_collision_limit.project_shared_free_root)
        self.assertEqual(macro.stage1_ground_collision_limit.max_recovery_step, 0.0)
        self.assertFalse(hasattr(macro, "lafan_clearance_ground_collision_limit"))

    def test_ground_contact_is_legal_and_penetration_has_an_upward_recovery_gradient(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="root" pos="0 0 0.1"><freejoint/><geom type="sphere" size="0.1"/></body></worldbody></mujoco>')
        configuration = mink.Configuration(model)
        primitive = PrimitiveCollisionShape(name="wrist", group="l_wrist", body_id=int(model.body("root").id), local_a=np.zeros(3), local_b=np.zeros(3), radius=0.1)
        ground = PrimitiveGroundCollisionLimit(model, (primitive,))
        ground.set_floor_z(0.0)
        task = PrimitiveGroundCollisionTask(ground, target_margin=0.0)

        self.assertAlmostEqual(ground.minimum_margin(configuration), 0.0, places=12)
        np.testing.assert_array_equal(task.compute_error(configuration), np.asarray([0.0]))
        penetrating_q = np.asarray(configuration.q, dtype=float).copy()
        penetrating_q[2] = 0.099
        configuration.update(penetrating_q)
        self.assertAlmostEqual(ground.minimum_margin(configuration), -0.001, places=12)
        error = task.compute_error(configuration)
        jacobian = task.compute_jacobian(configuration)
        self.assertTrue(np.all(error < 0.0))
        self.assertTrue(np.all(jacobian[:, 2] > 0.0))

    def test_default_stage1_collision_scope_is_unchanged(self):
        macro = BodyRetargeter(str(ROBOT_URDF))
        stage1_groups = {str(primitive.group) for primitive in macro.stage1_collision_primitives}
        ground_groups = {str(primitive.group) for primitive in macro.stage1_ground_collision_limit.primitives}

        self.assertTrue(ARM_AND_WRIST_GROUPS.isdisjoint(stage1_groups))
        self.assertEqual(ground_groups, {"pelvis", "l_thigh", "l_shank", "l_foot", "r_thigh", "r_shank", "r_foot"})
        self.assertIsInstance(macro.stage1_exact_self_collision_limit, MujocoGeomSelfCollisionLimit)
        self.assertTrue(macro.stage1_exact_self_collision_limit.margin_specific_backtracking)
        self.assertTrue(macro.stage1_exact_self_collision_limit.constrain_all_near_pairs)
        self.assertFalse(hasattr(macro, "stage1_arm_self_collision_limits"))

    def test_full_ground_scope_keeps_the_original_body_self_pairs(self):
        baseline = BodyRetargeter(str(ROBOT_URDF))
        expanded = BodyRetargeter(str(ROBOT_URDF), include_full_ground_collision=True)
        expected = {"pelvis", "torso", "head", "l_thigh", "r_thigh", "l_shank", "r_shank", "l_foot", "r_foot"}
        self.assertEqual(set(expanded.stage1_ground_collision_limit.geom_groups.values()), expected)
        self.assertEqual({str(primitive.group) for primitive in expanded.stage1_ground_collision_limit.primitives}, expected)
        self.assertEqual(expanded.stage1_exact_self_collision_limit.geom_id_pairs, baseline.stage1_exact_self_collision_limit.geom_id_pairs)
        self.assertEqual(_pair_names(expanded.stage1_self_collision_limit), _pair_names(baseline.stage1_self_collision_limit))

    def test_humoto_macro_uses_coarse_arms_and_final_owns_exact_arm_hand_ground(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_full_ground_collision=True)
        final_limit = _build_final_ground_collision_limit(macro, ground_groups=ARM_AND_WRIST_GROUPS | HAND_GROUPS)
        self.assertTrue((ARM_AND_WRIST_GROUPS | HAND_GROUPS).isdisjoint(set(macro.stage1_ground_collision_limit.geom_groups.values())))
        self.assertEqual({p.group for p in macro.stage1_arm_ground_collision_limit.primitives}, ARM_AND_WRIST_GROUPS)
        self.assertEqual(set(final_limit.geom_groups.values()), ARM_AND_WRIST_GROUPS | HAND_GROUPS)
        self.assertFalse(final_limit.project_shared_free_root)
        q_seed = pin.neutral(macro.model)
        macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(q_seed))
        wrist_geom_ids = [geom_id for geom_id, group in final_limit.geom_groups.items() if group == "l_wrist"]
        floor_z = min(float(final_limit._geom_support_point_world(macro.stage12_ik.configuration.data, geom_id)[2]) for geom_id in wrist_geom_ids)
        final_limit.set_floor_z(floor_z)
        self.assertAlmostEqual(final_limit.minimum_group_clearance(macro.stage12_ik.configuration, "l_wrist"), 0.0, places=12)
        final_limit.set_floor_z(floor_z + 0.001)
        self.assertAlmostEqual(final_limit.minimum_group_clearance(macro.stage12_ik.configuration, "l_wrist"), -0.001, places=12)

    def test_foot_equality_backtracking_preserves_equality_and_ground_clearance(self):
        macro = BodyRetargeter(str(ROBOT_URDF), include_macro_arm_wrist_clearance=True)
        q_seed = pin.neutral(macro.model)
        leg = macro.model.joints[macro.model.getJointId("right_knee_joint")]
        arm = macro.model.joints[macro.model.getJointId("left_shoulder_pitch_joint")]
        leg_q = int(macro.stage12_ik.pin_q_to_mj_q[int(leg.idx_q)])
        leg_v, arm_v = int(macro.stage12_ik.pin_v_to_mj_v[int(leg.idx_v)]), int(macro.stage12_ik.pin_v_to_mj_v[int(arm.idx_v)])
        seed_mj = macro.stage12_ik.pin_to_mj_q(q_seed)

        class NonlinearLegEquality:
            configuration_velocity_indices = np.asarray([leg_v], dtype=int)

            @staticmethod
            def compute_error(configuration):
                return np.asarray([(float(configuration.q[leg_q]) - float(seed_mj[leg_q])) ** 2])

        broadphase = PrimitiveGroundCollisionLimit(macro.stage12_ik.model, tuple(p for p in macro.collision_primitives if p.group == "l_forearm"), project_shared_free_root=False, margin_specific_backtracking=True)
        exact = MujocoGeomGroundCollisionLimit(macro.stage12_ik.model, {geom_id: group for geom_id, group in macro.stage1_ground_collision_limit.geom_groups.items() if group == "l_forearm"}, broadphase=broadphase, project_shared_free_root=False, margin_specific_backtracking=True)
        velocity = np.zeros(macro.stage12_ik.model.nv, dtype=float)
        velocity[[leg_v, arm_v]] = 0.1 / macro.stage12_ik.dt
        for limit in (broadphase, exact):
            limit.set_floor_z(0.0)
            q_contact = q_seed.copy()
            q_contact[int(arm.idx_q)] += 0.04
            macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(q_contact))
            floor_contact = min(float(limit._geom_support_point_world(macro.stage12_ik.configuration.data, geom_id)[2]) for geom_id in limit.geom_ids) if isinstance(limit, MujocoGeomGroundCollisionLimit) else float(limit.minimum_margin(macro.stage12_ik.configuration))
            for floor_z, equality_tolerance in ((floor_contact - 1.0, 1e-4), (floor_contact, 1e-4), (floor_contact, 0.1)):
                with self.subTest(limit=type(limit).__name__, floor_z=floor_z, tolerance=equality_tolerance), patch("solvers.mujoco_mink_ik_solver.solve_collision_envelope_ik", return_value=velocity):
                    limit.set_floor_z(floor_z)
                    result = macro.stage12_ik.solve(q_seed, (), active_v_indices=np.asarray([int(leg.idx_v), int(arm.idx_v)]), max_iters=1, max_step=0.1, feasibility_limits=(limit,), equality_constraints=(NonlinearLegEquality(),), equality_tolerance=equality_tolerance)
                    macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(result.x))
                    self.assertGreater(float(result.x[int(arm.idx_q)] - q_seed[int(arm.idx_q)]), 0.0)
                    self.assertLessEqual(float(result.x[int(arm.idx_q)] - q_seed[int(arm.idx_q)]), 0.1 + 1e-6)
                    self.assertGreaterEqual(float(limit.minimum_margin(macro.stage12_ik.configuration)), -1e-6)
                    self.assertLessEqual(float(NonlinearLegEquality.compute_error(macro.stage12_ik.configuration)[0]), equality_tolerance + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
                    self.assertGreaterEqual(float(limit.minimum_margin(macro.stage12_ik.configuration)), -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)


if __name__ == "__main__":
    unittest.main()
