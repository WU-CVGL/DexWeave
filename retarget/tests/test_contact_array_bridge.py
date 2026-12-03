"""Native transfer preserves every original triangle contact and its derivative."""
from types import SimpleNamespace
import hppfcl
import mink
import mujoco
import numpy as np
import trimesh
from geometry._collision_batch import contact_arrays
from solvers.mujoco_mink_ik_solver import MujocoGeomObjectCollisionLimit


def make_dense_contact():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="box" size=".5 .4 .5"/></body></worldbody></mujoco>')
    mesh = trimesh.Trimesh(vertices=[[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]], faces=[[0, 1, 2], [0, 2, 3]], process=False)
    for _ in range(5): mesh = mesh.subdivide()
    source = SimpleNamespace(model=model, _objects=[dict(name="surface", pose=np.eye(4), scale=1., bounds=mesh.bounds, is_watertight=False, sdf=SimpleNamespace(mesh=mesh))])
    limit = MujocoGeomObjectCollisionLimit(model, {0: "body"}, source); limit.sync_objects(); limit.set_enabled_groups(("body",))
    return model, mink.Configuration(model), limit


def test_native_transfer_preserves_contact_order_fields_and_lifetime():
    empty = contact_arrays(hppfcl.CollisionResult())
    assert tuple(array.shape for array in empty) == ((0,), (0,), (0, 3), (0, 3))
    model, configuration, limit = make_dense_contact()
    for angle in (0., .07, -.12):
        q = model.qpos0.copy(); q[2] = .49; q[3:7] = [np.cos(angle/2), 0., np.sin(angle/2), 0.]; configuration.update(q)
        result = limit._geom_object_distance(configuration, 0, 0, limit._objects[0])
        contacts = tuple(limit._collision_result.getContacts())
        assert len(contacts) > 100
        raw = contact_arrays(limit._collision_result)
        expected = (np.asarray([c.b2 for c in contacts]), np.asarray([c.penetration_depth for c in contacts]), np.asarray([c.getNearestPoint1() for c in contacts]), np.asarray([c.normal for c in contacts]))
        for actual, reference in zip(raw, expected): np.testing.assert_array_equal(actual, reference)
        normalized = np.asarray([-normal/np.linalg.norm(normal) for normal in expected[3]])
        for actual, reference in zip(result[5], (expected[1], expected[2], normalized)):
            np.testing.assert_array_equal(actual, reference)
            assert not actual.flags.writeable
        minimum = int(np.argmin(expected[1]))
        assert result[0] == expected[1][minimum]
        np.testing.assert_array_equal(result[1], expected[2][minimum]); np.testing.assert_array_equal(result[2], normalized[minimum])
        limit._collision_result.clear()
        for actual, reference in zip(raw, expected): np.testing.assert_array_equal(actual, reference)
        assert limit._geom_object_distance(configuration, 0, 0, limit._objects[0]) is result


def test_batched_object_jacobian_preserves_native_arithmetic_after_motion():
    model, configuration, limit = make_dense_contact()
    for height in (.48, .50, .51):
        q = model.qpos0.copy(); q[2] = height; configuration.update(q)
        margins, jacobian, owners = limit.feature_margin_jacobian(configuration, [0])
        distances, points, normals = limit._contact_features[0]
        expected = np.empty(jacobian.shape); linear, angular = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        for row, (point, normal) in enumerate(zip(points, normals)):
            mujoco.mj_jac(model, configuration.data, linear, angular, point, 1)
            expected[row] = (normal.reshape(1, 3) @ linear).reshape(model.nv)
        np.testing.assert_array_equal(margins, distances); np.testing.assert_array_equal(owners, np.zeros(len(distances), dtype=int)); np.testing.assert_array_equal(jacobian, expected)
