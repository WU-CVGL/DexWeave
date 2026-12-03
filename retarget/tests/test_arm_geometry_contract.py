"""Independent derivatives and Macro/Final target ownership for a moving torso."""
import copy
import pickle
import mujoco
import numpy as np
import pinocchio as pin
import pytest

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter, _ContactAwareArmPositionTask
from retargeting.hand_retargeting import HandRetargeter
from retargeting.upper_body_refinement import _build_side_configs_from_solvers, _build_side_target
from solvers.task_ik_solver import FrameRelativePointTask
from motion.reference_targets import ReferenceTargetBuilder
from dataset_loader.common_loader import build_environment_pipeline_frame
from test_body_scaler_arm_endpoint_contract import _source_sequence



@pytest.fixture(scope="module")
def robot():
    return BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)


@pytest.mark.parametrize("side", ("l", "r"))
@pytest.mark.parametrize("alpha", (0., .35, 1.))
def test_contact_aware_point_full_jacobian(robot, side, alpha):
    backend = robot.stage12_ik
    q = pin.neutral(robot.model)
    q[robot.arm_q_indices_l + robot.arm_q_indices_r] = np.tile([.25, .35, -.4, .7, .2, -.2, .3], 2)
    state = backend.pin_to_mj_q(q)
    task = _ContactAwareArmPositionTask(backend, robot.ids[side + "_hand"], robot.ids["torso"], [.17, -.2, -.16], [.34, .11, .75], alpha, 1.)
    backend.configuration.update(state)
    jacobian = task.compute_jacobian(backend.configuration)
    rng = np.random.default_rng(724)
    for direction in np.r_[np.eye(backend.model.nv)[:6], rng.normal(size=(5, backend.model.nv))]:
        values = []
        for sign in (-1., 1.):
            trial = state.copy()
            mujoco.mj_integratePos(backend.model, trial, direction, sign * 1e-7)
            backend.configuration.update(trial)
            values.append(task.compute_error(backend.configuration))
        np.testing.assert_allclose((values[1] - values[0]) / 2e-7, jacobian @ direction, atol=3e-8, rtol=3e-8)
    np.testing.assert_allclose(jacobian[:, :3], alpha * np.eye(3), atol=1e-12)


@pytest.mark.parametrize("side", ("l", "r"))
def test_elbow_position_stays_observed_when_arm_is_straight(robot, side):
    q = pin.neutral(robot.model)
    indices = robot.arm_q_indices_l if side == "l" else robot.arm_q_indices_r
    q[indices] = [0., 0., 0., 1.396, 0., 0., 0.]
    pin.framesForwardKinematics(robot.model, robot.data, q)
    torso = robot.data.oMf[robot.ids["torso"]].copy()
    elbow = robot.data.oMf[robot.ids[side + "_elbow"]].translation.copy()
    upper = elbow - robot.data.oMf[robot.ids[side + "_shoulder"]].translation
    forearm = robot.data.oMf[robot.ids[side + "_wrist"]].translation - elbow
    assert np.rad2deg(np.arccos(np.clip(upper @ forearm / np.linalg.norm(upper) / np.linalg.norm(forearm), -1., 1.))) < 2.
    task = FrameRelativePointTask(robot.ids[side + "_elbow"], robot.ids["torso"], np.zeros(3), np.zeros(3), torso.actInv(elbow), 1200.)
    pin.computeJointJacobians(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    result = task.evaluate(robot.model, robot.data, q)
    assert np.linalg.norm(result.jacobian[:, robot._qidx_to_vidx(indices)]) > 1.
    np.testing.assert_allclose(result.residual, 0., atol=1e-12)


@pytest.fixture(scope="module")
def final_context(robot):
    sequence = _source_sequence('HUMOTO')
    scaler = ReferenceTargetBuilder(robot.urdf_path, wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map('humoto'), body_axis_map=np.eye(3), sequence_data=sequence, reference_sequence_data=sequence, source_foot_state_sequence_data=sequence)
    target = scaler.generate_target_frame(build_environment_pipeline_frame(sequence, 0))
    target['source_dataset'] = 'HUMOTO'
    q = robot._project_finger_mimics(pin.neutral(robot.model))
    q[:3] = target['pelvis_ref'][:3, 3]
    record = {'targets_seq': [target], 'traj_decouple': [q]}
    hands = {side: HandRetargeter(robot.urdf_path, side, ik_backend=robot.stage12_ik) for side in ('L', 'R')}
    return record, _build_side_configs_from_solvers(robot.model, robot.data, robot, hands)


@pytest.mark.parametrize("side", ("l", "r"))
@pytest.mark.parametrize("alpha", (0., .35, 1.))
def test_final_and_macro_share_positions_without_moving_source(robot, final_context, side, alpha):
    record, configs = final_context
    target = copy.deepcopy(record['targets_seq'][0])
    target[side + '_position_track_alpha'] = alpha
    target[side + '_position_track_mode'] = 'true' if alpha == 1. else 'scaled'
    before = pickle.dumps(target, protocol=5)
    q = np.asarray(record['traj_decouple'][0]).copy()
    q[:3] += [.11, -.07, .09]
    pin.framesForwardKinematics(robot.model, robot.data, q)
    torso = robot.data.oMf[robot.ids['torso']].copy()
    hand = robot.data.oMf[robot.ids[side + '_hand']].translation.copy()
    reference = target['torso_ref']
    local = reference[:3, :3].T @ (target[side + '_wrist_scaled_ref'][:3, 3] - reference[:3, 3])
    macro_task = _ContactAwareArmPositionTask(robot.stage12_ik, robot.ids[side + '_hand'], robot.ids['torso'], local, target[side + '_wrist_ref'][:3, 3], alpha, 1.)
    robot.stage12_ik.configuration.update(robot.stage12_ik.pin_to_mj_q(q))
    package = _build_side_target(q, target, side.upper(), configs[side.upper()], robot.model, robot.data)
    np.testing.assert_allclose(macro_task.compute_error(robot.stage12_ik.configuration), hand - package['wrist_ref_world'], atol=7e-7)
    expected_elbow = torso.act(reference[:3, :3].T @ (target[side + '_elbow_pos'] - reference[:3, 3]))
    np.testing.assert_allclose(package['elbow_ref_world'], expected_elbow, atol=1e-12)
    if alpha == 1.: np.testing.assert_array_equal(package['wrist_ref_world'], target[side + '_wrist_ref'][:3, 3])
    assert before == pickle.dumps(target, protocol=5)
