"""Collision restoration terminates at the solve-wide physical residual budget."""
from types import SimpleNamespace
import numpy as np
import pinocchio as pin
import pytest
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter
from solvers.mujoco_mink_ik_solver import nonlinear_feasibility_tolerance
from solvers.task_ik_solver import FramePositionTask

@pytest.fixture(scope='module')
def macro():
    return BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)

@pytest.mark.parametrize('value,expected', [(None,1e-5),(0.,0.),(2e-6,2e-6)])
def test_unset_tolerance_inherits_global_budget(value,expected):
    assert nonlinear_feasibility_tolerance(SimpleNamespace(nonlinear_feasibility_tolerance=value),1e-5)==expected
    assert nonlinear_feasibility_tolerance(SimpleNamespace(),1e-5)==1e-5

def test_all_collision_residuals_must_pass_before_restoration_stops(macro):
    backend=macro.stage12_ik;q=macro._project_finger_mimics(pin.neutral(macro.model));backend.configuration.update(backend.pin_to_mj_q(q))
    pin.forwardKinematics(macro.model,macro.data,q);pin.updateFramePlacements(macro.model,macro.data)
    target=macro.data.oMf[macro.ids['pelvis']].translation.copy();target[0]+=.001
    task=FramePositionTask(macro.ids['pelvis'],target,1.)
    limits=(SimpleNamespace(nonlinear_feasibility_tolerance=None,margins=lambda configuration:np.array([-.009e-3])), SimpleNamespace(margins=lambda configuration:np.array([-.004e-3,-.01e-3])))
    result=backend.solve(q,(task,),active_v_indices=[0],max_iters=None,termination_feasibility_limits=limits,feasibility_tolerance=1e-5)
    assert result.success and result.nit==0 and result.nfev==1
    np.testing.assert_array_equal(result.x,q)
    limits[1].margins=lambda configuration:np.array([configuration.q[0]-.015e-3])
    result=backend.solve(q,(task,),active_v_indices=[0],max_iters=None,termination_feasibility_limits=limits,feasibility_tolerance=1e-5,max_step=.001)
    assert result.success and result.nit>0 and result.x[0]>q[0]


def test_restoration_checks_other_owned_collisions_too(macro):
    backend=macro.stage12_ik;q=macro._project_finger_mimics(pin.neutral(macro.model))
    pin.forwardKinematics(macro.model,macro.data,q);pin.updateFramePlacements(macro.model,macro.data)
    target=macro.data.oMf[macro.ids['pelvis']].translation.copy();target[0]+=.001
    class Collision:
        allow_initial_infeasibility=True
        nonlinear_feasibility_tolerance=None
        configuration_velocity_indices=np.array([0])
        def margins(self,configuration):return np.array([configuration.q[0]-.015e-3])
    collision=Collision();recovered=SimpleNamespace(margins=lambda configuration:np.array([0.]))
    result=backend.solve(q,(FramePositionTask(macro.ids['pelvis'],target,1.),),active_v_indices=[0],max_iters=None,feasibility_limits=(collision,),termination_feasibility_limits=(recovered,),feasibility_tolerance=1e-5,max_step=.001)
    assert result.success and result.nit>0,result.message
    backend.configuration.update(backend.pin_to_mj_q(result.x))
    assert collision.margins(backend.configuration)[0]>=-1e-5
