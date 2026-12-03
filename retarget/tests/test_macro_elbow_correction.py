"""Configuration continuity follows source motion instead of holding old joint angles."""
from types import SimpleNamespace
from unittest.mock import patch
import copy
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from motion.reference_targets import ReferenceTargetBuilder
from dataset_loader.common_loader import build_environment_pipeline_frame
from retargeting.body_retargeting import BodyRetargeter, BODY_CLEARANCE_CORRECTION_RESPONSE_S
from main_pipeline import _apply_world_transform_to_targets
from solvers.task_ik_solver import FramePositionTask
from test_body_scaler_arm_endpoint_contract import _source_sequence



def test_elbow_correction_is_transported_and_source_motion_is_not_delayed():
    urdf = DEFAULT_G1_DEXTEROUS_URDF; sequence = _source_sequence('HUMOTO')
    scaler = ReferenceTargetBuilder(urdf, wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map('humoto'), sequence_data=sequence, reference_sequence_data=sequence, source_foot_state_sequence_data=sequence)
    first = scaler.generate_target_frame(build_environment_pipeline_frame(sequence, 0))
    first.update(source_dataset='HUMOTO', frame_dt=.02, foot_floor_z=np.nan)
    for side in ('l', 'r'): first.update({side+'_position_track_mode':'scaled', side+'_position_track_alpha':0., side+'_foot_state':{'sole_stick':False,'support_floor_z':np.nan}})
    macro = BodyRetargeter(urdf); seed = pin.neutral(macro.model); seed[:3] = first['pelvis_gt'][:3,3]; tasks = []
    def solve(q, descriptors, **kwargs):
        tasks.extend(descriptors)
        return SimpleNamespace(x=q.copy(), success=True, message='captured', cost=0., nit=0, history=[])
    def arm_solve(backend, q, descriptors, **kwargs): return solve(q, descriptors, **kwargs)
    with patch.object(macro.stage12_ik, 'solve', side_effect=solve), patch("retargeting.body_retargeting._solve_macro_arm_configuration", side_effect=arm_solve):
        previous = macro.solve_frame(seed, first); pin.framesForwardKinematics(macro.model, macro.data, previous)
        actual = {s:macro.data.oMf[macro.ids[s+'_elbow']].translation.copy() for s in ('l','r')}
        for dt in (.02, .04):
            # Start from the same source/output history when comparing sample periods.
            macro._prev_elbow_targets = {s:first[s+'_elbow_pos'].copy() for s in ('l','r')}; macro._prev_torso_target = first['torso_ref'].copy(); macro._prev_pelvis_target = first['pelvis_gt'].copy()
            moved = copy.deepcopy(first); transform=np.eye(4); transform[:3,:3]=Rotation.from_rotvec([0.,0.,.2]).as_matrix(); transform[:3,3]=[.05,-.03,.01]
            _apply_world_transform_to_targets([moved], transform); moved['frame_dt']=dt
            source_change=np.array([.015,-.005,.008])
            for side in ('l','r'): moved[side+'_elbow_pos'] += source_change
            tasks.clear(); macro.solve_frame(previous, moved, q_history=[previous])
            expected_weight=1200.*BODY_CLEARANCE_CORRECTION_RESPONSE_S/dt
            corrections=[t for t in tasks if isinstance(t,FramePositionTask) and t.frame_id in (macro.ids['l_elbow'],macro.ids['r_elbow']) and t.weight==expected_weight]
            assert corrections
            for task in corrections:
                side='l' if task.frame_id==macro.ids['l_elbow'] else 'r'
                np.testing.assert_allclose(task.target, transform[:3,:3]@actual[side]+transform[:3,3]+source_change, atol=1e-12, rtol=0.)
                assert task.weight*dt == 1200.*BODY_CLEARANCE_CORRECTION_RESPONSE_S
