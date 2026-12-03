import sys
import unittest
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation as SciRot


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from retargeting.body_retargeting import _select_wrist_position_target
from solvers.task_ik_solver import axis_geodesic_error_jacobian, FrameAxisLineTask, FrameAxisTask, FrameBendBranchTask


def _pose(translation, yaw_deg):
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = SciRot.from_euler("z", yaw_deg, degrees=True).as_matrix()
    pose[:3, 3] = np.asarray(translation, dtype=float)
    return pose


class MacroWristPositionTargetTest(unittest.TestCase):
    def setUp(self):
        self.scaled = _pose([1.0, 2.0, 3.0], 10.0)
        self.true = _pose([3.0, 4.0, 5.0], 50.0)

    def _targets(self, mode, alpha):
        return {"l_position_track_mode": mode, "l_position_track_alpha": alpha, "l_wrist_scaled_ref": self.scaled, "l_wrist_ref": self.true}

    def test_scaled_mode_uses_scaled_wrist(self):
        np.testing.assert_allclose(_select_wrist_position_target(self._targets("scaled", 0.0), "l"), self.scaled, atol=1e-12)

    def test_true_mode_uses_true_wrist(self):
        np.testing.assert_allclose(_select_wrist_position_target(self._targets("true", 1.0), "l"), self.true, atol=1e-12)

    def test_transition_blends_scaled_to_true(self):
        blended = _select_wrist_position_target(self._targets("scaled", 0.25), "l")
        np.testing.assert_allclose(blended[:3, 3], [1.5, 2.5, 3.5], atol=1e-12)
        self.assertAlmostEqual(float(SciRot.from_matrix(blended[:3, :3]).as_euler("zyx", degrees=True)[0]), 20.0, places=10)

    def test_configuration_state_cannot_override_position_mode(self):
        targets = self._targets("scaled", 0.0)
        targets["l_configuration_track_state"] = "world_contact"
        np.testing.assert_allclose(_select_wrist_position_target(targets, "l"), self.scaled, atol=1e-12)

    def test_missing_position_contract_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "position_track_mode"):
            _select_wrist_position_target({"l_wrist_scaled_ref": self.scaled, "l_wrist_ref": self.true}, "l")

    def test_axis_task_blocks_body_velocity_columns(self):
        model = pin.buildSampleModelHumanoidRandom()
        data = model.createData()
        q = pin.neutral(model)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        frame_id = next(frame_id for frame_id in range(1, model.nframes) if model.frames[frame_id].parentJoint > 0)
        task = FrameAxisTask(frame_id, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 1.0, blocked_v_indices=np.array([0, 1, 2], dtype=int))
        evaluation = task.evaluate(model, data, q)
        np.testing.assert_allclose(evaluation.jacobian[:, :3], 0.0, atol=0.0)

    def test_axis_line_task_treats_opposite_axes_as_the_same_hinge(self):
        model = pin.buildSampleModelHumanoidRandom()
        data = model.createData()
        q = pin.neutral(model)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        frame_id = next(frame_id for frame_id in range(1, model.nframes) if model.frames[frame_id].parentJoint > 0)
        local_axis = np.array([0.0, 1.0, 0.0])
        world_axis = np.asarray(data.oMf[frame_id].rotation, dtype=float) @ local_axis
        aligned = FrameAxisLineTask(frame_id, local_axis, world_axis, 1.0).evaluate(model, data, q)
        opposite = FrameAxisLineTask(frame_id, local_axis, -world_axis, 1.0).evaluate(model, data, q)
        np.testing.assert_allclose(aligned.residual, 0.0, atol=1e-12)
        np.testing.assert_allclose(opposite.residual, 0.0, atol=1e-12)
        directed_opposite = FrameAxisTask(frame_id, local_axis, -world_axis, 1.0, antipodal_axis=np.asarray(data.oMf[frame_id].rotation, dtype=float) @ np.array([1.0, 0.0, 0.0])).evaluate(model, data, q)
        np.testing.assert_allclose(np.linalg.norm(directed_opposite.residual), np.pi, atol=1e-12, rtol=0.0)
        self.assertGreater(float(np.linalg.norm(directed_opposite.jacobian.T @ directed_opposite.residual)), 1.0)

    def test_directed_axis_geodesic_jacobian_matches_finite_difference_near_antipode(self):
        axis = np.array([1.0, 0.0, 0.0])
        target = np.array([-np.cos(1e-3), np.sin(1e-3), 0.0])
        direction = np.array([0.0, 0.3, -0.4])
        _, jacobian = axis_geodesic_error_jacobian(axis, target, np.array([0.0, 0.0, 1.0]))
        epsilon = 1e-7
        minus = axis_geodesic_error_jacobian(axis - epsilon * direction, target, np.array([0.0, 0.0, 1.0]))[0]
        plus = axis_geodesic_error_jacobian(axis + epsilon * direction, target, np.array([0.0, 0.0, 1.0]))[0]
        np.testing.assert_allclose((plus - minus) / (2.0 * epsilon), jacobian @ direction, atol=2e-5, rtol=2e-5)

    def test_bend_branch_parallel_transport_matches_the_shortest_axis_rotation(self):
        target_axis = np.asarray([1.0, 0.0, 0.0], dtype=float)
        target_bend = np.asarray([0.0, 1.0, 0.0], dtype=float)
        robot_axis = np.asarray([0.6, 0.0, 0.8], dtype=float)
        robot_axis /= np.linalg.norm(robot_axis)
        zeros = np.zeros((3, 0), dtype=float)
        transported, jacobian, actual_axis = FrameBendBranchTask._transported_direction_and_jacobian(target_axis, target_bend, np.zeros(3, dtype=float), robot_axis, zeros, zeros)
        rotation_axis = np.cross(target_axis, robot_axis)
        expected = SciRot.from_rotvec(rotation_axis / np.linalg.norm(rotation_axis) * np.arctan2(np.linalg.norm(rotation_axis), np.dot(target_axis, robot_axis))).apply(target_bend)
        np.testing.assert_allclose(transported, expected, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(actual_axis, robot_axis, atol=1e-12, rtol=0.0)
        self.assertEqual(jacobian.shape, (3, 0))
        np.testing.assert_allclose(np.dot(transported, actual_axis), 0.0, atol=1e-12)

    def test_bend_branch_error_jacobian_matches_finite_difference(self):
        rng = np.random.default_rng(7)
        target_axis = np.asarray([0.8, -0.3, -0.5], dtype=float)
        target_axis /= np.linalg.norm(target_axis)
        target_bend = np.asarray([0.2, 0.9, -0.1], dtype=float)
        target_bend -= float(np.dot(target_bend, target_axis)) * target_axis
        target_bend /= np.linalg.norm(target_bend)
        shoulder = np.asarray([0.1, -0.2, 0.8], dtype=float)
        elbow = np.asarray([0.34, -0.11, 0.51], dtype=float)
        endpoint = np.asarray([0.48, 0.07, 0.19], dtype=float)
        shoulder_jacobian, elbow_jacobian, endpoint_jacobian = (rng.normal(size=(3, 8)) for _ in range(3))
        error, jacobian = FrameBendBranchTask._error_and_jacobian(target_axis, target_bend, shoulder, elbow, endpoint, shoulder_jacobian, elbow_jacobian, endpoint_jacobian)
        direction = rng.normal(size=(8,))
        epsilon = 1e-7
        minus = FrameBendBranchTask._error_and_jacobian(target_axis, target_bend, shoulder - epsilon * shoulder_jacobian @ direction, elbow - epsilon * elbow_jacobian @ direction, endpoint - epsilon * endpoint_jacobian @ direction, shoulder_jacobian, elbow_jacobian, endpoint_jacobian)[0]
        plus = FrameBendBranchTask._error_and_jacobian(target_axis, target_bend, shoulder + epsilon * shoulder_jacobian @ direction, elbow + epsilon * elbow_jacobian @ direction, endpoint + epsilon * endpoint_jacobian @ direction, shoulder_jacobian, elbow_jacobian, endpoint_jacobian)[0]
        np.testing.assert_allclose((plus - minus) / (2.0 * epsilon), jacobian @ direction, atol=2e-8, rtol=2e-8)
        self.assertEqual(error.shape, (1,))
        self.assertGreater(float(np.linalg.norm(error)), 0.0)

    def test_bend_branch_only_preserves_the_target_hemisphere_without_tracking_phase(self):
        target_axis = np.asarray([0.0, 0.0, 1.0], dtype=float)
        target_bend = np.asarray([1.0, 0.0, 0.0], dtype=float)
        shoulder = np.zeros((3,), dtype=float)
        endpoint = np.asarray([0.0, 0.0, 1.0], dtype=float)
        zeros = np.zeros((3, 0), dtype=float)
        within = np.asarray([np.cos(np.deg2rad(60.0)), np.sin(np.deg2rad(60.0)), 0.5], dtype=float)
        opposite = np.asarray([-1.0, 0.0, 0.5], dtype=float)
        within_error, within_jacobian = FrameBendBranchTask._branch_error_and_jacobian(target_axis, target_bend, shoulder, within, endpoint, zeros, zeros, zeros)
        opposite_error, opposite_jacobian = FrameBendBranchTask._branch_error_and_jacobian(target_axis, target_bend, shoulder, opposite, endpoint, zeros, zeros, zeros)
        np.testing.assert_allclose(within_error, 0.0, atol=0.0)
        np.testing.assert_allclose(within_jacobian, 0.0, atol=0.0)
        np.testing.assert_allclose(opposite_error, np.asarray([0.5 * np.pi]), atol=1e-12, rtol=0.0)
        self.assertEqual(opposite_jacobian.shape, (1, 0))

    def test_bend_branch_evaluation_does_not_mutate_targets(self):
        target_axis = np.asarray([0.8, -0.3, -0.5], dtype=float)
        target_bend = np.asarray([0.2, 0.9, -0.1], dtype=float)
        axis_before, bend_before = target_axis.copy(), target_bend.copy()
        zeros = np.zeros((3, 0), dtype=float)
        first = FrameBendBranchTask._error_and_jacobian(target_axis, target_bend, np.asarray([0.1, -0.2, 0.8]), np.asarray([0.34, -0.11, 0.51]), np.asarray([0.48, 0.07, 0.19]), zeros, zeros, zeros)[0]
        second = FrameBendBranchTask._error_and_jacobian(target_axis, target_bend, np.asarray([0.1, -0.2, 0.8]), np.asarray([0.34, -0.11, 0.51]), np.asarray([0.48, 0.07, 0.19]), zeros, zeros, zeros)[0]
        np.testing.assert_array_equal(target_axis, axis_before)
        np.testing.assert_array_equal(target_bend, bend_before)
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
