from types import SimpleNamespace
import mink
import numpy as np
import pinocchio as pin
import pytest
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter


@pytest.fixture(scope='module')
def backend():
    return BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF).stage12_ik


class Position(mink.Task):
    def __init__(self, target):
        super().__init__(cost=np.ones(1), gain=1., lm_damping=0.)
        self.target = target

    def compute_error(self, configuration):
        return configuration.q[:1] - self.target

    def compute_jacobian(self, configuration):
        jacobian = np.zeros((1, configuration.model.nv)); jacobian[0, 0] = 1.
        return jacobian


@pytest.mark.parametrize('max_iters', [None, 20])
def test_equality_restoration_can_increase_infeasible_tracking_cost(backend, max_iters):
    seed = pin.neutral(backend.pin_model); seed[0] = -1.
    result = backend.solve(seed, (Position(-1.),), active_v_indices=[0], max_iters=max_iters, max_step=2., damping=.5, require_cost_decrease=True, equality_constraints=(Position(0.),), equality_tolerance=1e-6, termination_feasibility_limits=(SimpleNamespace(margins=lambda cfg: cfg.q[:1].copy()),))
    assert result.success, result.message
    assert abs(result.x[0]) <= 1e-6
    np.testing.assert_array_equal(result.x[1:], seed[1:])
    assert any(step['decrease'] < 0. for step in result.history)
    assert result.history[-1]['equality_error_max'] <= 1e-6
