"""Anatomical observation, independent physical boundary, and frame/Jacobian contracts."""
import numpy as np
import pinocchio as pin
import mujoco
import pytest
from scipy.spatial.transform import Rotation
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from motion.reference_targets import ReferenceTargetBuilder
from dataset_loader.common_loader import build_environment_pipeline_frame
from retargeting.body_retargeting import BodyRetargeter
from main_pipeline import _apply_world_transform_to_targets



@pytest.fixture(scope='module')
def macro():
    return BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)


def test_physical_boundary_matches_robot_geometry_and_derivative(macro):
    backend = macro.stage12_ik; q = pin.neutral(macro.model); data = macro.model.createData(); rng = np.random.default_rng(19)
    for _ in range(20):
        q[macro.arm_q_indices_l + macro.arm_q_indices_r] = rng.uniform(-.7, .7, 14)
        pin.framesForwardKinematics(macro.model, data, q)
        expected = []
        for side in ('l', 'r'):
            shoulder, elbow, wrist = [data.oMf[macro.ids[f'{side}_{part}']] for part in ('shoulder', 'elbow', 'wrist')]
            upper, lower = elbow.translation - shoulder.translation, wrist.translation - elbow.translation
            normal = elbow.rotation @ macro.arm_configuration_bend_axes[side]
            expected.append(normal @ np.cross(lower, upper) / (np.linalg.norm(upper) * np.linalg.norm(lower)))
        state = backend.pin_to_mj_q(q); backend.configuration.update(state)
        actual = macro.arm_bend_domain.values(backend.configuration)
        # The independent Pinocchio/MuJoCo models include import/export roundoff; the derivative check below uses one model.
        np.testing.assert_allclose(actual[0], expected, atol=1e-7, rtol=0.)
        direction = rng.normal(size=backend.model.nv); samples=[]; epsilon=1e-6
        for sign in (-1., 1.):
            trial=state.copy(); mujoco.mj_integratePos(backend.model,trial,direction,sign*epsilon); backend.configuration.update(trial)
            samples.append(macro.arm_bend_domain.margins(backend.configuration))
        np.testing.assert_allclose((samples[1]-samples[0])/(2.*epsilon),actual[1]@direction,atol=2e-8,rtol=2e-8)


def test_body_scaler_keeps_anatomical_wrist_separate_and_transforms_it():
    from test_body_scaler_arm_endpoint_contract import _source_sequence
    sequence=_source_sequence('HUMOTO'); scaler=ReferenceTargetBuilder(DEFAULT_G1_DEXTEROUS_URDF,wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map('humoto'),sequence_data=sequence,reference_sequence_data=sequence,source_foot_state_sequence_data=sequence)
    target=scaler.generate_target_frame(build_environment_pipeline_frame(sequence,0))
    for side in ('l','r'):
        np.testing.assert_array_equal(target[f'{side}_wrist_data'],sequence[f'{side}_wrist_T'][0,:3,3])
        assert np.linalg.norm(target[f'{side}_wrist_ref'][:3,3]-target[f'{side}_wrist_data']) > 1e-3
    transform=np.eye(4); transform[:3,:3]=Rotation.from_rotvec([.1,.2,.3]).as_matrix(); transform[:3,3]=[1.,2.,3.]
    _apply_world_transform_to_targets([target],transform)
    for side in ('l','r'): np.testing.assert_allclose(target[f'{side}_wrist_data'],transform[:3,:3]@sequence[f'{side}_wrist_T'][0,:3,3]+transform[:3,3],atol=1e-12)
