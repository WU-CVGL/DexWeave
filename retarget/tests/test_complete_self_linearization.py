"""A semantic minimum requires all simultaneously active geometric inequalities."""
from types import SimpleNamespace
import mink
import mujoco
import numpy as np
from solvers.mujoco_mink_ik_solver import MujocoGeomSelfCollisionLimit, PrimitiveCollisionShape, PrimitiveSelfCollisionLimit
from solvers.nonlinear_feasible_step import NonlinearFeasibleStep
from geometry.material_geometry import CompiledRobotContactGeometry


def test_contact_normal_retains_distance_derivative_at_zero_witness_separation():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving" pos=".03 0 0"><joint type="slide" axis="1 0 0"/><geom type="sphere" size=".03"/></body><body name="wall" pos="-.01 0 0"><geom type="box" size=".01 1 1"/></body></worldbody></mujoco>')
    data = mujoco.MjData(model)
    geometry = CompiledRobotContactGeometry(model, (0, 1), distance_tolerance=1e-9)
    witnesses, normal = np.zeros(6), np.zeros(3)
    mujoco.mj_forward(model, data)
    assert abs(geometry.query(data, 0, 1, .035, witnesses, normal)) < 1e-9
    assert np.linalg.norm(witnesses[3:] - witnesses[:3]) < 1e-9
    np.testing.assert_allclose(normal, [-1., 0., 0.], atol=1e-8)
    distances = []
    for displacement in (-1e-5, 1e-5):
        data.qpos[0] = displacement
        mujoco.mj_forward(model, data)
        distances.append(geometry.query(data, 0, 1, .035, witnesses, np.zeros(3)))
    np.testing.assert_allclose((distances[1] - distances[0]) / 2e-5, -normal[0], atol=1e-6)


def test_corner_contact_is_corrected_in_one_complete_linearization():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="arm" pos=".02 .02 0"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><geom type="sphere" size=".03"/></body><body name="wall_x" pos="-.01 0 0"><geom type="box" size=".01 1 1"/></body><body name="wall_y" pos="0 -.01 0"><geom type="box" size="1 .01 1"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model)
    primitives = tuple(PrimitiveCollisionShape(name=name, group=group, body_id=body, local_a=np.zeros(3), local_b=np.zeros(3), radius=radius) for name, group, body, radius in [('tip', 'arm', 1, .03), ('wall_x', 'body', 2, 2.), ('wall_y', 'body', 3, 2.)])
    broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), minimum_distance=0., detection_distance=.035)
    limit = MujocoGeomSelfCollisionLimit(model, {0: 'arm', 1: 'body', 2: 'body'}, broadphase=broadphase, eligible_geom_pairs=((0, 1), (0, 2)), constrain_all_near_pairs=True)
    backend = SimpleNamespace(model=model, configuration=configuration, pin_v_to_mj_v=np.arange(model.nv), mj_v_to_q=np.arange(model.nq), dt=.02, _pin_bounds_to_mj=lambda lo, hi: (np.full(model.nq, -np.inf), np.full(model.nq, np.inf)))
    corrector = NonlinearFeasibleStep(backend, dict(active_v_indices=np.arange(model.nv), max_step=.1, feasibility_limits=(limit,)))
    result = corrector(np.zeros(2), np.zeros(1), 0.)
    np.testing.assert_allclose(result, [.01, .01], atol=1e-8)
    assert limit.minimum_margin(configuration) >= -1e-9
    assert corrector.stats['correction_qps'] == 1
