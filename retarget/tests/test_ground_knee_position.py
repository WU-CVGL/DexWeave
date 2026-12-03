"""Ground poses observe both knee positions without changing walking ownership."""
from unittest.mock import patch
import numpy as np
import pinocchio as pin
import pytest
from motion.reference_targets import ReferenceTargetBuilder
from dataset_loader.common_loader import build_environment_pipeline_frame
from retargeting.body_retargeting import BodyRetargeter
from solvers.task_ik_solver import FramePositionTask
from test_body_scaler_arm_endpoint_contract import ROBOT_URDF,_source_sequence

class CapturedTasks(Exception):
    def __init__(self,tasks):self.tasks=tasks

@pytest.fixture(scope='module')
def context():
    sequence=_source_sequence('HUMOTO');scaler=ReferenceTargetBuilder(str(ROBOT_URDF),wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map('humoto'),body_axis_map=np.eye(3),sequence_data=sequence,reference_sequence_data=sequence,source_foot_state_sequence_data=sequence)
    return BodyRetargeter(str(ROBOT_URDF)),scaler.generate_target_frame(build_environment_pipeline_frame(sequence,0))

def capture(context,ground,shank_left,shank_right):
    macro,source=context;macro.reset_foot_xy_lock_state();target={**source,'source_dataset':'HUMOTO','frame_dt':.02,'foot_floor_z':np.nan,'pelvis_ground_geometry_w':ground,'pelvis_ground_episode_w':float(ground>0.),'l_position_track_mode':'true','r_position_track_mode':'true','l_position_track_alpha':1.,'r_position_track_alpha':1.}
    for side,value in [('l',shank_left),('r',shank_right)]:target[side+'_foot_state']={'sole_stick':False,'support_floor_z':np.nan,'shank_near_ground_w':value}
    q=pin.neutral(macro.model);q[:3]=target['pelvis_gt'][:3,3];q[3:7]=pin.Quaternion(target['pelvis_gt'][:3,:3]).coeffs()
    def intercept(q,tasks,**kwargs):raise CapturedTasks(tasks)
    with patch.object(macro,'_solve_macro_body',side_effect=intercept),pytest.raises(CapturedTasks) as caught:macro.solve_frame(q,target)
    tasks=[t for t in caught.value.tasks if isinstance(t,FramePositionTask) and t.frame_id in [macro.ids['l_knee'],macro.ids['r_knee']]]
    return macro,q,target,tasks

@pytest.mark.parametrize('ground,left,right',[(0.,0.,0.),(0.,1.,1.),(0.,1.,0.)])
def test_walking_does_not_gain_a_knee_position_task(context,ground,left,right):
    assert capture(context,ground,left,right)[3]==[]

def test_ground_pose_tracks_both_knees_without_grounding_the_lifted_one(context):
    macro,q,target,tasks=capture(context,1.,1.,0.)
    assert len(tasks)==2
    for side,task in zip(['l','r'],tasks):
        assert task.frame_id==macro.ids[side+'_knee']
        np.testing.assert_array_equal(task.target,target[side+'_knee_pos'])
        pin.forwardKinematics(macro.model,macro.data,q);pin.updateFramePlacements(macro.model,macro.data);value=task.evaluate(macro.model,macro.data,q)
        assert value.jacobian.shape==(3,macro.model.nv) and abs(value.jacobian[2,2])>0.
        arm_v=macro._qidx_to_vidx(macro.arm_q_indices_l+macro.arm_q_indices_r)
        np.testing.assert_array_equal(value.jacobian[:,arm_v],0.)


def test_knee_observation_fades_continuously_with_ground_geometry(context):
    full=capture(context,1.,1.,0.)[3][0];partial=capture(context,.5,.5,0.)[3][0]
    np.testing.assert_array_equal(partial.target,full.target)
    assert partial.weight==.5*full.weight


def test_knee_position_task_keeps_the_complete_kinematic_jacobian(context):
    macro,q,_,tasks=capture(context,1.,1.,0.);task=tasks[0]
    pin.forwardKinematics(macro.model,macro.data,q);pin.updateFramePlacements(macro.model,macro.data);actual=task.evaluate(macro.model,macro.data,q).jacobian.copy();expected=np.zeros_like(actual)
    for column in range(macro.model.nv):
        velocity=np.zeros(macro.model.nv);velocity[column]=1.;errors=[]
        for sign in [-1.,1.]:
            trial=pin.integrate(macro.model,q,sign*1e-6*velocity);pin.forwardKinematics(macro.model,macro.data,trial);pin.updateFramePlacements(macro.model,macro.data);errors.append(task.evaluate(macro.model,macro.data,trial).residual)
        expected[:,column]=(errors[1]-errors[0])/2e-6
    np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)
