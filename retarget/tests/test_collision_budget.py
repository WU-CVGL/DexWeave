"""An acceptance budget must not turn physical collision clearance into a dead zone."""
import mink
import mujoco
import numpy as np
import pytest

from solvers.mujoco_mink_ik_solver import MujocoGeomSelfCollisionLimit, MujocoGeomSelfCollisionTask, PrimitiveCollisionShape, PrimitiveSelfCollisionLimit


@pytest.mark.parametrize('position', [-0.010, 0.0, 0.007])
def test_acceptance_budget_preserves_physical_clearance_objective_and_jacobian(position):
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="arm"><joint type="slide" axis="1 0 0"/><geom type="sphere" size="0.03"/></body><body name="torso" pos="0.055 0 0"><geom type="sphere" size="0.03"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model)
    configuration.update(np.array([position]))
    primitives = tuple(PrimitiveCollisionShape(name=group, group=group, body_id=body, local_a=np.zeros(3), local_b=np.zeros(3), radius=.03) for group, body in [('arm', 1), ('torso', 2)])
    tasks, limits = [], []
    for boundary in (0., -.010):
        broadphase = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), minimum_distance=boundary, detection_distance=.035)
        limit = MujocoGeomSelfCollisionLimit(model, {0: 'arm', 1: 'torso'}, broadphase=broadphase, minimum_distance=boundary, detection_distance=.035)
        limits.append(limit)
        tasks.append(MujocoGeomSelfCollisionTask(limit, target_margin=-boundary, physical_clearance=True))
    expected = min(-.005-position, 0.)
    np.testing.assert_allclose(tasks[1].compute_error(configuration), [expected], atol=1e-12)
    np.testing.assert_allclose(tasks[1].compute_error(configuration), tasks[0].compute_error(configuration), atol=1e-12)
    np.testing.assert_allclose(tasks[1].compute_jacobian(configuration), tasks[0].compute_jacobian(configuration), atol=1e-12)
    np.testing.assert_allclose(limits[1].margins(configuration)-limits[0].margins(configuration), [.010], atol=1e-12)
    if expected < 0.:
        step = 1e-7
        configuration.update(np.array([position+step])); plus = tasks[1].compute_error(configuration)
        configuration.update(np.array([position-step])); minus = tasks[1].compute_error(configuration)
        configuration.update(np.array([position]))
        np.testing.assert_allclose((plus-minus)/(2.*step), tasks[1].compute_jacobian(configuration)[:, 0], atol=1e-8)
