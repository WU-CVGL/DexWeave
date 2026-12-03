"""Inspect real task construction with IK replaced by a state-preserving recorder."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pinocchio as pin
import pytest
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from motion.reference_targets import ReferenceTargetBuilder
from dataset_loader.common_loader import build_environment_pipeline_frame
from retargeting.upper_body_refinement import _build_side_configs, _build_side_target
from retargeting.body_retargeting import BodyRetargeter
from solvers.task_ik_solver import FramePositionTask, FrameRelativePointTask
from test_body_scaler_arm_endpoint_contract import _source_sequence


@pytest.mark.parametrize('dataset', ('HUMOTO', 'GRAB', 'LAFAN1', 'OMOMO'))
def test_macro_and_final_elbow_targets_agree_after_body_motion(dataset):
    urdf = DEFAULT_G1_DEXTEROUS_URDF; sequence = _source_sequence(dataset)
    scaler = ReferenceTargetBuilder(urdf, wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map(dataset.lower()), sequence_data=sequence, reference_sequence_data=sequence, source_foot_state_sequence_data=sequence)
    frame = build_environment_pipeline_frame(sequence, 0)
    if dataset == 'OMOMO': frame.update(LeftPalm_T=sequence['l_palm_T'][0], RightPalm_T=sequence['r_palm_T'][0])
    target = scaler.generate_target_frame(frame); target.update(source_dataset=dataset, frame_dt=.02, foot_floor_z=np.nan)
    for side in ('l', 'r'): target.update({side + '_position_track_mode': 'scaled', side + '_position_track_alpha': 0., side + '_foot_state': {'sole_stick': False, 'support_floor_z': np.nan}})
    macro = BodyRetargeter(urdf); seed = pin.neutral(macro.model); seed[:3] = target['pelvis_gt'][:3, 3]; captured = []
    def solve(q, tasks, **options):
        captured.extend(tasks)
        return SimpleNamespace(x=q.copy(), success=True, message='task capture; IK disabled', cost=0., nit=0, history=[])
    with patch.object(macro.stage12_ik, 'solve', side_effect=solve), patch("retargeting.body_retargeting._solve_macro_arm_configuration", side_effect=lambda backend, q, tasks, **options: solve(q, tasks, **options)):
        macro.solve_frame(seed, target)
    assert macro.last_debug["data_driven_macro"]["arm_secondary_task_mode"] == ("world_elbow_position_soft" if dataset == "OMOMO" else "torso_relative_elbow_position_soft")
    cfg = _build_side_configs(macro.model, macro.data, macro, urdf, optimize_fingers=dataset != 'LAFAN1')
    moved = macro._project_finger_mimics(seed.copy()); moved[:3] += [.11, -.07, .09]; moved[3:7] = pin.Quaternion(pin.exp3(np.array([.22, -.13, .31]))).coeffs()
    pin.framesForwardKinematics(macro.model, macro.data, moved); torso = macro.data.oMf[macro.ids['torso']].copy()
    for side in ('l', 'r'):
        elbow = [task for task in captured if isinstance(task, (FramePositionTask, FrameRelativePointTask)) and task.frame_id == macro.ids[side + '_elbow'] and task.weight == 1200.]
        assert elbow
        final = _build_side_target(moved, target, side.upper(), cfg[side.upper()], macro.model, macro.data)
        if dataset == 'OMOMO':
            assert all(isinstance(task, FramePositionTask) for task in elbow)
            for task in elbow: np.testing.assert_allclose(task.target, final['elbow_ref_world'], atol=1e-12)
            np.testing.assert_array_equal(final['elbow_ref_world'], target[side + '_elbow_pos'])
        else:
            assert all(isinstance(task, FrameRelativePointTask) for task in elbow)
            for task in elbow: np.testing.assert_allclose(torso.act(task.target_local), final['elbow_ref_world'], atol=1e-12)
