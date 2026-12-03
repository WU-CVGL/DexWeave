from types import SimpleNamespace
import mink
import numpy as np
import pytest
import qpsolvers
from solvers.mujoco_mink_ik_solver import _apply_common_collision_recovery, _CollisionRecoveryInfeasible
from solvers.nonlinear_feasible_step import NonlinearFeasibleStep
from test_nonlinear_feasible_step import mechanism


def test_infeasible_trial_returns_to_existing_acceptance_checks():
    backend, ground, options = mechanism()
    class Equality:
        def compute_error(self, cfg): return cfg.q[2:3] - .2
        def compute_jacobian(self, cfg): return np.eye(cfg.model.nv)[2:3]
    options['equality_constraints'] = (Equality(),)
    trial = np.array([0., 0., 0., 1., 0., 0., 0., .08])
    corrector = NonlinearFeasibleStep(backend, options)
    result = corrector(trial, np.zeros(1), 0.)
    np.testing.assert_array_equal(result, trial)
    assert corrector.stats['failed_correction_qps'] == 1
    assert ground.minimum_margin(backend.configuration) < 0.


def test_infeasibility_has_a_distinct_status():
    problem = qpsolvers.Problem(np.eye(1), np.zeros(1), np.array([[1.], [-1.]]), np.array([0., -1.]))
    with pytest.raises(_CollisionRecoveryInfeasible): _apply_common_collision_recovery(problem, np.array([.1, 0.]), ())


def test_numeric_failure_is_not_treated_as_an_infeasible_trial(monkeypatch):
    monkeypatch.setattr('scipy.optimize.linprog', lambda *args, **kwargs: SimpleNamespace(status=4, success=False, x=None))
    problem = qpsolvers.Problem(np.eye(1), np.zeros(1), np.array([[1.]]), np.array([1.]))
    with pytest.raises(mink.NoSolutionFound) as error: _apply_common_collision_recovery(problem, np.array([.1]), ())
    assert not isinstance(error.value, _CollisionRecoveryInfeasible)
