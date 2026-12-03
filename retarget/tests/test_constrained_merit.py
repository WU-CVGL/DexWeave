"""An infeasible minimizer requires increasing tracking cost to satisfy a hard constraint."""

import mink
import numpy as np
import pinocchio as pin
from mink.limits.limit import Constraint, Limit
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter


def test_joint_tracking_reaches_feasibility_without_a_separate_restoration_solve():
    macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)

    class Tracking(mink.Task):
        def __init__(self):
            super().__init__(cost=np.ones(1), gain=1., lm_damping=0.)

        def compute_error(self, configuration):
            return np.array([configuration.q[0]+1.])

        def compute_jacobian(self, configuration):
            jac = np.zeros((1, configuration.model.nv)); jac[0, 0] = 1.
            return jac

    class PositivePosition(Limit):
        allow_initial_infeasibility = True
        configuration_velocity_indices = np.array([0])

        def margins(self, configuration):
            return configuration.q[:1].copy()

        def compute_qp_inequalities(self, configuration, dt):
            jac = np.zeros((1, configuration.model.nv)); jac[0, 0] = -1.
            return Constraint(G=jac, h=.85*configuration.q[:1]/dt)

    seed = pin.neutral(macro.model); seed[0] = -1.
    constraint = PositivePosition()
    result = macro.stage12_ik.solve(seed, (Tracking(),), active_v_indices=np.array([0]), max_iters=20, max_step=2., damping=.5, require_cost_decrease=True, extra_limits=(constraint,), feasibility_limits=(constraint,), feasibility_tolerance=1e-6)
    assert result.success, result.message
    assert -1.001e-6 <= result.x[0] <= 1e-6
    np.testing.assert_allclose(result.cost, .5, atol=1e-6)
    assert any(row['decrease'] < 0. for row in result.history)
    margins = np.array([row['strict_min_margin_after'] for row in result.history])
    assert np.all(np.diff(margins) >= -1e-9)
    np.testing.assert_array_equal(result.x[1:], seed[1:])
