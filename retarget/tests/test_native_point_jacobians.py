"""The native loop uses the matching live MuJoCo data and validates array bounds."""
import mujoco
import numpy as np
import pytest
from geometry._collision_batch import point_jacobians
from test_batched_self_jacobian import make_collision


def test_native_point_batch_matches_scalar_calls_for_strided_inputs():
    model, configuration, _ = make_collision()
    rng = np.random.default_rng(57)
    q = configuration.q.copy(); mujoco.mj_integratePos(model, q, rng.normal(size=model.nv), .2); configuration.update(q)
    points = rng.normal(size=(36, 6))[:, ::2]
    bodies = np.resize(np.arange(model.nbody), len(points))
    actual = point_jacobians(model, configuration.data, points, bodies)
    expected = np.zeros(actual.shape)
    for row, (point, body) in enumerate(zip(points, bodies)): mujoco.mj_jac(model, configuration.data, expected[row], None, point, int(body))
    np.testing.assert_array_equal(actual, expected)
    assert point_jacobians(model, configuration.data, np.empty((0, 3)), np.empty(0, dtype=int)).shape == (0, 3, model.nv)


def test_native_point_batch_rejects_mismatched_model_and_data():
    model, configuration, _ = make_collision()
    other, _, _ = make_collision()
    with pytest.raises(ValueError, match="model and data must match"): point_jacobians(other, configuration.data, np.zeros((1, 3)), [0])
    with pytest.raises(TypeError, match="MuJoCo model and data"): point_jacobians(None, configuration.data, np.zeros((1, 3)), [0])


def test_native_point_batch_rejects_bad_shapes_and_body_indices():
    model, configuration, _ = make_collision()
    with pytest.raises(ValueError, match="N by 3"): point_jacobians(model, configuration.data, np.zeros((1, 2)), [0])
    with pytest.raises(ValueError, match="N by 3"): point_jacobians(model, configuration.data, np.zeros((1, 3)), [])
    for invalid in (-1, model.nbody):
        with pytest.raises(IndexError, match="out of range"): point_jacobians(model, configuration.data, np.zeros((1, 3)), [invalid])
