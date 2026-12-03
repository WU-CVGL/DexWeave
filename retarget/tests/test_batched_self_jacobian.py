"""Batched collision derivatives retain MuJoCo's joint and ownership semantics."""
import mink
import mujoco
import numpy as np
from solvers.mujoco_mink_ik_solver import MujocoGeomSelfCollisionLimit, PrimitiveCollisionShape, PrimitiveSelfCollisionLimit


def make_collision():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body pos="0 0 .4"><freejoint/><geom type="sphere" size=".04"/><body pos=".15 .03 0"><joint type="hinge" axis="0 1 0"/><geom type="sphere" size=".03"/><body pos=".12 0 0"><joint type="ball"/><geom type="sphere" size=".025"/><body pos=".08 0 0"><joint type="slide" axis="1 0 0"/><geom type="sphere" size=".02"/><body pos=".04 0 0"><geom type="box" size=".015 .02 .03"/></body></body></body></body></body><body pos=".4 .1 .4"><geom type="sphere" size=".05"/></body></worldbody></mujoco>')
    groups = {i: f'group{i}' for i in range(model.ngeom)}
    primitives = tuple(PrimitiveCollisionShape(name=f'primitive{i}', group=groups[i], body_id=int(model.geom_bodyid[i]), local_a=np.zeros(3), local_b=np.zeros(3), radius=.05) for i in groups)
    broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), minimum_distance=0., detection_distance=2.)
    limit = MujocoGeomSelfCollisionLimit(model, groups, broadphase=broadphase, detection_distance=2., group_pair_blocked_velocity_indices={('group0', 'group1'): (0, 3)})
    return model, mink.Configuration(model), limit


def test_pair_cache_updates_after_motion_and_preserves_blocked_columns():
    model, configuration, collision = make_collision()
    rng = np.random.default_rng(725)
    for _ in range(12):
        q = configuration.q.copy(); mujoco.mj_integratePos(model, q, rng.normal(size=model.nv), .04); configuration.update(q)
        collision.margins(configuration)
        slots = np.flatnonzero(collision._evaluated)
        actual = collision.pair_margin_jacobian(configuration, slots)
        expected = np.zeros(actual.shape)
        ja, jb = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        for row, slot in enumerate(slots):
            first, second = collision.geom_id_pairs[slot]
            mujoco.mj_jac(model, configuration.data, ja, None, collision._fromto[slot, :3], int(model.geom_bodyid[first]))
            mujoco.mj_jac(model, configuration.data, jb, None, collision._fromto[slot, 3:], int(model.geom_bodyid[second]))
            expected[row] = (collision._normals[slot].reshape(1, 3) @ (jb - ja)).reshape(model.nv)
            expected[row, collision._pair_blocked_velocity_indices[slot]] = 0.
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual, collision.pair_margin_jacobian(configuration, slots))
