"""Lazy complete geometry must certify the same convex QP, including future contacts."""
import mujoco
import numpy as np
import qpsolvers

from geometry._collision_batch import point_jacobians
from solvers.mujoco_mink_ik_solver import _solve_complete_envelope_qp, solve_equality_reduced_qp
from test_contact_array_bridge import make_dense_contact


def test_separated_feature_is_added_when_tracking_crosses_it():
    initial = qpsolvers.Problem(np.diag([1., 100.]), np.array([-1., 0.]), np.array([[-1., -1.], [0., -1.]]), np.zeros(2))
    G, h, groups = np.array([[-1., -1.], [1., -1.]]), np.array([0., .02]), np.zeros(2, dtype=int)
    full = qpsolvers.Problem(initial.P, initial.q, np.r_[initial.G, G], np.r_[initial.h, h])
    actual = _solve_complete_envelope_qp(initial, 'daqp', [lambda _: (G, h, groups)])
    np.testing.assert_allclose(actual, solve_equality_reduced_qp(full, 'daqp'), atol=1e-12)
    np.testing.assert_allclose(actual, [3./101., 3./101.-.02], atol=1e-12)


def test_dense_envelopes_preserve_bounds_equality_and_full_optimum():
    rng = np.random.default_rng(912); count = 4000; groups = rng.integers(0, 2, count)
    G = np.c_[rng.normal(size=(count, 3)), -np.eye(2)[groups]]; h = rng.uniform(-.03, .03, count)
    fixed = np.r_[np.c_[np.eye(3), np.zeros((3, 2))], np.c_[-np.eye(3), np.zeros((3, 2))], np.c_[np.zeros((2, 3)), -np.eye(2)]]
    initial = qpsolvers.Problem(np.diag([1., 2., 3., 10., 20.]), np.array([-.5, .7, -.3, 0., 0.]), fixed, np.r_[np.full(6, .1), np.zeros(2)], np.array([[1., 1., 0., 0., 0.]]), np.zeros(1))
    full = qpsolvers.Problem(initial.P, initial.q, np.r_[fixed, G, G], np.r_[initial.h, h, h], initial.A, initial.b)
    actual = _solve_complete_envelope_qp(initial, 'daqp', [lambda _: (np.r_[G, G], np.r_[h, h], np.r_[groups, groups])])
    np.testing.assert_allclose(actual, solve_equality_reduced_qp(full, 'daqp'), atol=2e-10)
    assert np.max(full.G @ actual - full.h) < 1e-8
    np.testing.assert_allclose(full.A @ actual, full.b, atol=1e-12)


def test_no_separators_preserve_original_solver_result():
    problem = qpsolvers.Problem(np.eye(2), np.array([-1., 2.]), -np.eye(2), np.zeros(2))
    np.testing.assert_array_equal(_solve_complete_envelope_qp(problem, 'daqp', []), solve_equality_reduced_qp(problem, 'daqp'))


def test_penetration_query_equals_zero_clipped_complete_geometry_after_motion():
    model, configuration, geometry = make_dense_contact()
    for angle, height in [(0., .48), (.07, .5), (-.12, .51), (0., .521), (0., .499999)]:
        q = model.qpos0.copy(); q[2] = height; q[3:7] = [np.cos(angle/2), 0., np.sin(angle/2), 0.]; configuration.update(q)
        np.testing.assert_array_equal(geometry.penetration_margins(configuration), np.minimum(geometry.margins(configuration), 0.))
    geometry.object_source._objects[0]['pose'][2, 3] = .1
    geometry.sync_objects(); geometry.set_enabled_groups(('body',))
    np.testing.assert_array_equal(geometry.penetration_margins(configuration), np.minimum(geometry.margins(configuration), 0.))


def test_motion_bound_keeps_every_violating_translation_rotation_feature():
    model, configuration, geometry = make_dense_contact(); rng = np.random.default_rng(502)
    checked = pruned = violating = pruned_while_violating = 0
    def residuals(features, displacement, slack):
        values = []
        for row, (distances, points, normals) in features.items():
            geom = geometry._pair_geom_ids[row]
            jacobian = point_jacobians(model, configuration.data, points, np.full(len(points), model.geom_bodyid[geom], dtype=np.int64))
            values.extend(distances + ((normals[:, None, :] @ jacobian)[:, 0, :] @ displacement) + slack)
        return np.asarray(values)
    for angle, height in [(0., .499), (0., .51), (.04, .51), (-.025, .501)]:
        q = model.qpos0.copy(); q[2] = height; q[3:7] = [np.cos(angle/2), 0., np.sin(angle/2), 0.]; configuration.update(q)
        for scale in (.001, .01, .03):
            for slack in (0., .002, .02):
                displacement = rng.normal(size=model.nv)*scale
                # Do not let a prior full-query pose cache make the pruning test vacuous.
                geometry._pose_distance_cache.clear(); geometry._envelope_pose_cache.clear(); geometry._cache_q = None
                bounded = geometry.motion_contact_features(configuration, displacement, {'body': slack})
                geometry._update_cache(configuration)
                full = residuals(geometry._contact_features, displacement, slack); selected = residuals(bounded, displacement, slack)
                checked += 1; pruned += int(len(selected) < len(full))
                if len(full) and np.min(full) < -1e-9:
                    violating += 1
                    pruned_while_violating += int(len(selected) < len(full))
                    assert len(selected)
                    np.testing.assert_allclose(np.min(selected), np.min(full), atol=1e-10)
    assert checked == 36 and pruned > 0 and violating > 0 and pruned_while_violating > 0
