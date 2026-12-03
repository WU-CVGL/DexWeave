"""An overshooting step must not hide a reachable feasible interval from an infeasible seed."""
import mink
import numpy as np
import pinocchio as pin
from mink.limits.limit import Constraint, Limit
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter

def test_infeasible_origin_reaches_the_interior_of_a_curved_feasible_interval():
    macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)
    class Tracking(mink.Task):
        def __init__(self): super().__init__(cost=np.ones(1), gain=1., lm_damping=0.)
        def compute_error(self, configuration): return np.array([configuration.q[0]-1.])
        def compute_jacobian(self, configuration):
            jac = np.zeros((1, configuration.model.nv)); jac[0, 0] = 1.; return jac
    class CurvedBoundary(Limit):
        allow_initial_infeasibility = True
        configuration_velocity_indices = np.array([0])
        def margins(self, configuration):
            x = configuration.q[0]; return np.array([x*(.4-x)-.02])
        def compute_qp_inequalities(self, configuration, dt):
            jac = np.zeros((1, configuration.model.nv)); jac[0, 0] = -( .4-2.*configuration.q[0]); return Constraint(G=jac, h=self.margins(configuration)/dt)
    seed = pin.neutral(macro.model); boundary = CurvedBoundary()
    result = macro.stage12_ik.solve(seed, (Tracking(),), active_v_indices=np.array([0]), max_iters=20, max_step=1., damping=.5, require_cost_decrease=True, extra_limits=(boundary,), feasibility_limits=(boundary,), feasibility_tolerance=1e-5)
    assert result.success, result.message
    assert result.x[0]*(.4-result.x[0])-.02 >= -1.001e-5
    assert result.history[0]['strict_min_margin_after']-result.history[0]['strict_min_margin_before'] > 1e-3
    np.testing.assert_array_equal(result.x[1:],seed[1:])
