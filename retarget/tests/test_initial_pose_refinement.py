"""Same-frame refinement must retain the complete feasible root and knee seed."""
import numpy as np
import pinocchio as pin
import pytest
from scipy.spatial.transform import Rotation
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter


@pytest.mark.parametrize('prepare', [False, True])
def test_initialization_and_refinement_have_distinct_seed_ownership(monkeypatch, prepare):
    macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF, include_full_ground_collision=True)
    source = macro._project_finger_mimics(pin.neutral(macro.model)); source[2] = 1.4
    knees = [macro.qidx[side+'_knee'] for side in ('l', 'r')]; source[knees] = .7
    pin.forwardKinematics(macro.model, macro.data, source); pin.updateFramePlacements(macro.model, macro.data)
    pose = lambda name: macro.data.oMf[macro.ids[name]].homogeneous.copy()
    targets = dict(source_dataset='HUMOTO', body_object_contact_frame_index=0, foot_optimization_contract='support_aware', pelvis_gt=pose('pelvis'), torso_ref=pose('torso'), foot_floor_z=0., pelvis_ground_episode_w=1., pelvis_ground_geometry_w=0.)
    for side in ('l', 'r'):
        targets.update({side+'_foot_gt': pose(side+'_foot'), side+'_wrist_ref': pose(side+'_hand'), side+'_position_track_mode': 'true', side+'_position_track_alpha': 1., side+'_knee_flex_ref': .7})
        targets[side+'_wrist_scaled_ref'] = pose(side+'_hand')
        for part in ('hip', 'knee', 'shoulder', 'elbow'): targets[side+'_'+part+'_pos'] = pose(side+'_'+part)[:3, 3]
        targets[side+'_shoulder_data'] = targets[side+'_shoulder_pos'].copy()
    seed = source.copy(); seed[:3] = [-.1, .2, 1.8]; seed[3:7] = Rotation.from_euler('xyz', [.1, -.05, .2]).as_quat(); seed[knees] = .45
    captured = []
    class ReachedSolver(BaseException): pass
    def capture(q, tasks, **options):
        captured.append(q.copy()); raise ReachedSolver
    monkeypatch.setattr(macro, '_solve_macro_body', capture)
    with pytest.raises(ReachedSolver): macro.solve_frame(seed, targets, [], prepare_data_pose=prepare)
    if prepare:
        np.testing.assert_allclose(captured[0][:3], targets['pelvis_gt'][:3, 3], atol=1e-12, rtol=0.)
        np.testing.assert_array_equal(captured[0][knees], source[knees])
    else:
        np.testing.assert_array_equal(captured[0][:7], seed[:7])
        np.testing.assert_array_equal(captured[0][knees], seed[knees])
