import copy
import numpy as np
import pytest
from motion.foot_state_utils import SOURCE_FOOT_STATE_CONTRACT, apply_source_foot_state_semantics, map_source_support_floors_to_target, _soft_stabilize_support_contact_poses

@pytest.mark.parametrize("target_stationary", [False, True])
def test_scaled_heel_motion_does_not_release_a_source_sticking_toe(target_stationary):
    source=[];targets=[];poses=[]
    for i in range(12):
        source_state=dict(support_floor_z=0.,support_w=1.,settle_w=1.,stance_w=1.,contact_w=1.,motion_w=0.,swing_w=0.,liftoff_w=0.,landing_w=0.,landing_pose_w=0.,stationary_support=i<8,sole_stick=i<8)
        source.append(dict(source_foot_state_contract=SOURCE_FOOT_STATE_CONTRACT,foot_floor_z=0.,double_support_w=1.,support_owner='both',support_phase='double',l_foot_state=copy.deepcopy(source_state),r_foot_state=copy.deepcopy(source_state)))
        target_state=dict(target_delta_pos=np.array([.02,0.,0.]),target_delta_yaw=0.,tracking_point_xy_speed=1.,stationary_support=target_stationary)
        targets.append(dict(l_foot_state=copy.deepcopy(target_state),r_foot_state=copy.deepcopy(target_state)))
        pose=np.eye(4);pose[0,3]=.02*i;poses.append(pose)
    mapped=map_source_support_floors_to_target(source,target_foot_floor_z=0.,vertical_scale=1.)
    apply_source_foot_state_semantics(targets,mapped,np.arange(len(targets)))
    states={k:np.asarray([t['l_foot_state'][k] for t in targets]) for k in source_state if k not in ('support_floor_z','sole_stick')}
    corrected=np.asarray(_soft_stabilize_support_contact_poses(poses,states,.02))
    np.testing.assert_array_equal(corrected[:8,:2,3],np.zeros((8,2)))
    assert corrected[8,0,3]>0. and corrected[-1,0,3]>corrected[8,0,3]
    assert not targets[8]['l_foot_state']['sole_stick'] and not targets[8]['l_foot_state']['stationary_support']
    np.testing.assert_array_equal(targets[5]['l_foot_state']['target_delta_pos'],[.02,0.,0.])
    assert source[5]['l_foot_state']['stationary_support']
