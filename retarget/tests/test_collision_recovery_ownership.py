import mink
import mujoco
import numpy as np
from solvers.mujoco_mink_ik_solver import JointMimicCouplingLimit, MujocoGeomSelfCollisionLimit, PrimitiveCollisionShape, PrimitiveSelfCollisionLimit, _StepLimit


def collision_fixture():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="moving"><joint type="slide" axis="1 0 0"/><geom name="moving" type="sphere" size=".01" mass="1"/></body><body name="fixed" pos=".015 0 0"><joint type="slide" axis="1 0 0"/><geom name="fixed" type="sphere" size=".01" mass="1"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model)
    primitives = tuple(PrimitiveCollisionShape(name=str(i), group=str(i), body_id=int(model.geom_bodyid[i]), local_a=np.zeros(3), local_b=np.zeros(3), radius=.01) for i in range(2))
    broad = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), minimum_distance=0., detection_distance=.035)
    exact = MujocoGeomSelfCollisionLimit(model, {0: '0', 1: '1'}, broadphase=broad, minimum_distance=0., detection_distance=.035)
    return model, configuration, exact


def test_projection_uses_the_owned_velocity_before_solving():
    model, configuration, exact = collision_fixture()
    bounds = _StepLimit(model.nv, active_v=np.array([0]), max_step=np.array([.01]), mj_v_to_q=np.array([0, 1]), q_lower=np.array([-.02, -.02]), q_upper=np.array([.02, .02]))
    q = exact.project_nonlinear_feasible_configuration(configuration, limits=[bounds])
    np.testing.assert_allclose(q, [-.005, 0.], atol=1e-9, rtol=0.)
    assert q[1] == 0.
    configuration.update(q); assert exact.minimum_margin(configuration) >= -1e-9


def test_bounded_partial_projection_keeps_the_exact_mimic_tangent():
    model, configuration, exact = collision_fixture()
    coupling = JointMimicCouplingLimit(model, ((0, 1, 0, 1, -1., 0.),))
    bounds = _StepLimit(model.nv, active_v=np.array([0, 1]), max_step=np.array([.001, .001]), mj_v_to_q=np.array([0, 1]), q_lower=np.array([-.002, -.002]), q_upper=np.array([.002, .002]))
    q = exact.project_nonlinear_feasible_configuration(configuration, limits=[bounds, coupling])
    np.testing.assert_allclose(q, [-.001, .001], atol=1e-9, rtol=0.)
    assert abs(q[0]+q[1]) < 1e-12
    configuration.update(q); assert abs(exact.minimum_margin(configuration)+.003) < 1e-9
