"""A valid nonlinear least-squares descent direction may require more than three halvings."""

import mink
import numpy as np
import pinocchio as pin
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter


def test_small_initial_derivative_does_not_turn_a_descent_direction_into_a_zero_step():
    macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)

    class SquaredPositionTask(mink.Task):
        def __init__(self):
            super().__init__(cost=np.ones(1), gain=1., lm_damping=0.)

        def compute_error(self, configuration):
            return np.array([configuration.q[0] ** 2 - 1.])

        def compute_jacobian(self, configuration):
            jacobian = np.zeros((1, configuration.model.nv))
            jacobian[0, 0] = 2. * configuration.q[0]
            return jacobian

    seed = pin.neutral(macro.model); seed[0] = .01
    result = macro.stage12_ik.solve(seed, (SquaredPositionTask(),), active_v_indices=np.array([0]), max_iters=1, max_step=100., damping=1e-6, require_cost_decrease=True)
    assert .5 < result.x[0] < 1.2
    assert (result.x[0] ** 2 - 1.) ** 2 < (seed[0] ** 2 - 1.) ** 2
    assert result.history[0]['step_inf'] > .5
