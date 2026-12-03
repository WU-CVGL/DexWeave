"""A decreasing soft objective cannot prolong collision recovery below physical resolution."""
import mink, numpy as np, pinocchio as pin
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter
from solvers.mujoco_mink_ik_solver import COLLISION_RECOVERY_PROGRESS_TOLERANCE_M as PROGRESS


def test_collision_recovery_stops_when_global_residual_makes_no_resolved_progress():
    backend=BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF).stage12_ik
    class SlowCollision:
        allow_initial_infeasibility=True
        nonlinear_feasibility_tolerance=1e-5
        configuration_velocity_indices=np.array([0])
        def margins(self,cfg):return np.array([-.001+.1*PROGRESS*cfg.q[0]])
    class TranslatingGoal(mink.Task):
        def __init__(self):super().__init__(cost=np.ones(1),gain=1.,lm_damping=0.)
        def compute_error(self,cfg):return cfg.q[:1]-100.
        def compute_jacobian(self,cfg):
            jac=np.zeros((1,cfg.model.nv));jac[0,0]=1.;return jac
    goal=TranslatingGoal()
    seed=pin.neutral(backend.pin_model);collision=SlowCollision()
    result=backend.solve(seed,[goal],active_v_indices=[0],max_iters=100,max_step=.1,damping=1e-6,ftol=1e-12,feasibility_limits=[collision],termination_feasibility_limits=[collision],feasibility_tolerance=1e-5)
    assert not result.success and np.isfinite(result.x).all()
    assert result.nit<10,result.message
    assert result.x[0]>seed[0]
    assert all(row['decrease']>0 for row in result.history)
    assert 'global collision recovery progress below tolerance' in result.message
