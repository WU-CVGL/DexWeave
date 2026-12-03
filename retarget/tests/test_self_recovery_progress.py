"""Overlapping convex pieces must share attainable physical-envelope recovery."""
import mink
import mujoco
import numpy as np
import pytest

from solvers.mujoco_mink_ik_solver import MujocoGeomSelfCollisionLimit, MujocoGeomSelfCollisionTask, PrimitiveCollisionShape, PrimitiveSelfCollisionLimit, _StepLimit, solve_collision_envelope_ik


@pytest.mark.parametrize('duplicates', [1, 3])
@pytest.mark.parametrize('step_bound', [None, .002])
def test_opposing_contacts_recover_the_shared_envelope_within_all_bounds(duplicates, step_bound):
    walls = ''.join(f'<geom name="left_{i}" type="box" pos="-.1 0 0" size=".1 .1 .1"/><geom name="right_{i}" type="box" pos=".11 0 0" size=".1 .1 .1"/>' for i in range(duplicates))
    model = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{walls}<body><joint name="slide" type="slide" axis="1 0 0"/><geom name="sphere" type="sphere" size=".02" mass="1"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model)
    sphere = int(model.geom('sphere').id)
    groups = {i: 'moving' if i == sphere else 'body' for i in range(model.ngeom)}
    primitives = tuple(PrimitiveCollisionShape(name=f'geom_{i}', group=groups[i], body_id=int(model.geom_bodyid[i]), local_a=model.geom_pos[i].copy(), local_b=model.geom_pos[i].copy(), radius=float(model.geom_rbound[i])) for i in range(model.ngeom))
    broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), minimum_distance=0., detection_distance=.035)
    collision = MujocoGeomSelfCollisionLimit(model, groups, broadphase=broadphase, minimum_distance=0., detection_distance=.035, constrain_all_near_pairs=True, eligible_geom_pairs={(i, sphere) for i in range(sphere)})
    collision.allow_initial_infeasibility = True
    tracking = mink.PostureTask(model, cost=1.); tracking.set_target(np.array([-.05]))
    limits = [] if step_bound is None else [_StepLimit(1, active_v=np.array([0]), max_step=step_bound, mj_v_to_q=np.array([0]), q_lower=np.array([-np.inf]), q_upper=np.array([np.inf]))]
    velocity = solve_collision_envelope_ik(configuration, [tracking, MujocoGeomSelfCollisionTask(collision)], .02, 'daqp', damping=0., limits=limits + [collision])
    # d_left=-.02+x, d_right=-.01-x. With gain .85, maximum shared recovery
    # satisfies x=.017*rho and x+.017*rho=.0085, hence x=.00425, rho=.25.
    expected_step = .00425 if step_bound is None else step_bound
    np.testing.assert_allclose(.02 * velocity, [expected_step], atol=2e-8)
    configuration.update(np.array([expected_step]))
    assert collision.margins(configuration)[0] > -.02
    assert collision.linear_recovery_lp_count == 1
