"""Fixed surface quadrature has no active-count jump and no sampling-density force."""
from types import SimpleNamespace
import numpy as np
import pytest
from solvers.mujoco_mink_ik_solver import SDFObjectCollisionTask

def build_task(duplicates):
    class Collision:
        model = SimpleNamespace(nv=1)
        use_omomo_signed_sdf = False
        primitives = (SimpleNamespace(group='hand'), SimpleNamespace(group='hand'))
        _objects = ({'sdf': SimpleNamespace(material_signed_distance_available=True)},)
        _sample_prim_idx = np.repeat([0, 1], duplicates)
        _sample_allowed_distances = np.zeros((1, 2*duplicates))
        _sample_body_ids = np.zeros(2*duplicates, dtype=int)
        _blocked_v_indices = np.zeros(0, dtype=int)
        def _sample_object_distances_and_normals(self, data):
            return np.repeat([[-.01, data.q[0]]], duplicates, axis=1), np.repeat([[0., 0., 0.], [1., 0., 0.]], duplicates, axis=0), np.tile([[[1., 0., 0.]]], (1, 2*duplicates, 1))
    task = SDFObjectCollisionTask(Collision(), np.array([15., 15.]), normalize_groups=True)
    configuration = SimpleNamespace(q=np.zeros(1)); configuration.data = configuration
    return task, configuration

def cost(task, configuration, q):
    configuration.q = np.array([q]); error = task.compute_error(configuration)
    return .5*np.dot(task.cost*error, task.cost*error)

def test_objective_and_gradient_are_continuous_when_a_sample_leaves_clearance():
    task, configuration = build_task(1)
    epsilon = 1e-8
    minus, plus = cost(task, configuration, -epsilon), cost(task, configuration, epsilon)
    assert abs(plus-minus) < 1e-14
    assert abs((plus-minus)/(2*epsilon)) < 1e-6
    assert plus == pytest.approx(.00075)

@pytest.mark.parametrize('q', [-.003, .002])
def test_repeated_surface_samples_preserve_cost_gradient_and_hessian(q, monkeypatch):
    monkeypatch.setattr("solvers.mujoco_mink_ik_solver.point_jacobians", lambda model, data, points, bodies: np.asarray([[[point[0]], [0.], [0.]] for point in points]))
    results = []
    for duplicates in [1, 3, 10]:
        task, configuration = build_task(duplicates)
        value = cost(task, configuration, q); objective = task.compute_qp_objective(configuration)
        results.append(np.r_[value, objective.c.ravel(), objective.H.ravel()])
    np.testing.assert_allclose(results, np.tile(results[0], (3, 1)), atol=1e-12)
