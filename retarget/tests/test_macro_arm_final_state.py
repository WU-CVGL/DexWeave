"""The state accepted after SLSQP must be exactly the state that is returned."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from retargeting.body_retargeting import _solve_macro_arm_configuration


class ArmProblem:
    def __init__(self, seed, invalidated=None):
        self.q_pin = seed.copy(); self.q0 = seed.copy(); self.active = self.active_q = np.arange(14)
        self.lo = -np.ones(15); self.hi = np.ones(15); self.bounds = list(zip(self.lo[:14] - seed[:14], self.hi[:14] - seed[:14]))
        self.equalities = self.orientation_domains = self.limits = (object(),); self.material = ()
        self.invalidated = invalidated; self._objective_x = None; self.queries = []

    def update(self, x):
        self.q = self.q0.copy(); self.q[:14] += x; return self.q.copy()

    def objective(self, x):
        q = self.update(x)
        if self._objective_x is not None and np.array_equal(self._objective_x, x): return self._objective_cache
        self._objective_x = np.asarray(x).copy(); self._objective_cache = (float(q @ q), 2.0 * q[:14]); return self._objective_cache

    def objective_curvature(self, x): return np.zeros((14, 14))

    def query(self, kind, x):
        q = self.update(x); self.queries.append(q.copy())
        return np.asarray([0.001 if kind == 'equality' else -0.001]) if self.invalidated == kind and q[11] == -1.0 else np.zeros(1)

    def equality(self, x): return self.query('equality', x)
    def equality_jacobian(self, x): return np.zeros((1, 14))
    def orientation_margins(self, x): return self.query('orientation', x)
    def orientation_jacobian(self, x): return np.zeros((1, 14))
    def margins(self, x): return self.query('collision', x)
    def margin_jacobian(self, x): return np.zeros((1, 14))


def solve(seed, delta, invalidated=None):
    problem = ArmProblem(seed, invalidated)
    backend = SimpleNamespace(mj_to_pin_q=lambda q, reference: q.copy())
    def minimize(fun, initial, **kwargs):
        # The solver can report success with a residual on a linear bound.
        fun(delta)
        return SimpleNamespace(x=delta.copy(), success=True, nfev=1, nit=1, message='injected SLSQP boundary residual')
    with patch("retargeting.body_retargeting._MacroArmConfigurationProblem", return_value=problem), patch("retargeting.body_retargeting.minimize", side_effect=minimize):
        result = _solve_macro_arm_configuration(backend, seed, (), arm_q_indices=np.arange(14), damping=1.0)
    return result, problem


def test_roundoff_bound_is_projected_and_every_acceptance_query_uses_the_output():
    seed = np.zeros(15); seed[11] = -1.0; seed[14] = 0.125
    delta = np.zeros(14); delta[11] = -6.237086402904879e-10
    result, problem = solve(seed, delta)
    assert result.success and result.x[11] == -1.0
    np.testing.assert_array_equal(result.x, seed)
    for q in problem.queries: np.testing.assert_array_equal(q, result.x)
    assert result.cost == float(result.x @ result.x)


@pytest.mark.parametrize('kind', ['equality', 'orientation', 'collision'])
def test_projection_does_not_bypass_other_constraints(kind):
    seed = np.zeros(15); seed[11] = -1.0
    delta = np.zeros(14); delta[11] = -0.001
    result, problem = solve(seed, delta, kind)
    assert not result.success
    assert result.x[11] == -1.0 and np.isfinite(result.x).all()
    for q in problem.queries: np.testing.assert_array_equal(q, result.x)


def test_rebased_zero_step_does_not_reuse_the_unprojected_objective_cache():
    seed = np.zeros(15); seed[11] = -1.0001
    result, _ = solve(seed, np.zeros(14))
    assert result.x[11] == -1.0 and result.cost == 1.0


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_nonfinite_solver_output_is_not_hidden_by_projection(value):
    delta = np.zeros(14); delta[11] = value
    with pytest.raises(FloatingPointError, match='Nonfinite Macro arm'): solve(np.zeros(15), delta)
