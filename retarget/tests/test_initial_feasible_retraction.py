"""A transported seed must satisfy the same physical boundary as subsequent steps."""
import mink
import numpy as np
import pinocchio as pin
import pytest
from mink.limits.limit import Constraint, Limit
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter
from solvers.nonlinear_feasible_step import NonlinearFeasibleStep

@pytest.mark.parametrize('project_initial', [True, False])
def test_joint_retraction_restores_small_seed_penetration_without_moving_body(project_initial):
    m = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)
    b = m.stage12_ik; q_index = m.arm_q_indices_l[0]; v_pin = int(m.q_to_v[q_index]); v_mj = int(b.pin_v_to_mj_v[v_pin]); q_mj = int(b.mj_v_to_q[v_mj])
    class Boundary(Limit):
        allow_initial_infeasibility = True
        nonlinear_feasibility_tolerance = 1e-5
        def margins(self, configuration): return configuration.q[[q_mj]].copy()
        def margin_jacobian(self, configuration):
            jac = np.zeros((1, configuration.model.nv)); jac[0, v_mj] = 1.; return jac
        def linearized_feasibility_margins(self, configuration): return self.margins(configuration), self.margin_jacobian(configuration), np.array([0])
        def compute_qp_inequalities(self, configuration, dt): return Constraint(G=-self.margin_jacobian(configuration), h=np.maximum(self.margins(configuration), 0.))
    seed = m._project_finger_mimics(pin.neutral(m.model)); seed[q_index] = -2e-5
    boundary = Boundary(); tracking = mink.PostureTask(b.model, cost=1.); tracking.set_target(b.pin_to_mj_q(seed))
    options = dict(active_v_indices=np.array([v_pin]), q_lower=m.q_lower, q_upper=m.q_upper, max_step=.1, feasibility_limits=(boundary,))
    retraction = NonlinearFeasibleStep(b, options)
    result = b.solve(seed, (tracking,), **options, extra_limits=(boundary,), trial_configuration_retraction=retraction, project_initial_configuration=project_initial, require_cost_decrease=True, max_iters=20 if project_initial else 0)
    if not project_initial:
        np.testing.assert_array_equal(result.x, seed)
        assert retraction.stats['corrected_trials'] == 0
        return
    assert result.success, result.message
    assert result.x[q_index] >= -1.0001e-5
    np.testing.assert_array_equal(np.delete(result.x, q_index), np.delete(seed, q_index))
    assert retraction.stats['corrected_trials'] > 0
