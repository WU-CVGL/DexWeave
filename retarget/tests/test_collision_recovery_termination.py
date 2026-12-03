"""Unlimited recovery must descend or report a local failure, without a time/iteration cap."""
import mink
import numpy as np
import pinocchio as pin
import pytest
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter

@pytest.fixture(scope="module")
def backend():
    return BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF).stage12_ik

class TwoSheets(mink.Task):
    """Exact translational distances from a 20 mm box to sheets at +/-5 mm."""
    def __init__(self):
        super().__init__(cost=np.array([1e4]), gain=1., lm_damping=0.)
        self.observations = 0

    def margins(self, configuration):
        return np.abs(configuration.q[0] - np.array([-.005, .005])) - .01

    def compute_error(self, configuration):
        self.observations += 1
        assert self.observations < 2000, "diagnostic test guard: recovery repeats without convergence"
        return np.array([min(0., self.margins(configuration).min())])

    def compute_jacobian(self, configuration):
        distances = self.margins(configuration)
        row = int(np.argmin(distances))
        derivative = np.sign(configuration.q[0] - [-.005, .005][row]) or 1.
        jac = np.zeros((1, configuration.model.nv)); jac[0, 0] = derivative if distances[row] < 0. else 0.
        return jac

def test_unlimited_recovery_does_not_cycle_between_opposing_contact_normals(backend):
    seed = pin.neutral(backend.pin_model); seed[0] = .002
    task = TwoSheets()
    result = backend.solve(seed, (task,), active_v_indices=[0], max_step=.1, damping=.5, max_iters=None, ftol=1e-12, termination_feasibility_limits=(task,), feasibility_tolerance=1e-5)
    assert not result.success and "termination feasibility not reached" in result.message
    assert np.all(np.isfinite(result.x))
    assert "global collision recovery progress below tolerance" in result.message
    assert task.observations < 200
    backend.configuration.update(backend.pin_to_mj_q(result.x))
    assert task.margins(backend.configuration).min() < -.0049
    # This failure is local: a feasible state exists outside the two sheets.
    feasible = result.x.copy(); feasible[0] = .016
    backend.configuration.update(backend.pin_to_mj_q(feasible))
    assert task.margins(backend.configuration).min() > 0.

def test_unlimited_recovery_globalizes_an_overshooting_but_recoverable_step(backend):
    class NonlinearClearance(mink.Task):
        def __init__(self): super().__init__(cost=np.ones(1), gain=1., lm_damping=0.)
        def margins(self, configuration): return np.array([configuration.q[0]**2 - 1.])
        def compute_error(self, configuration): return self.margins(configuration)
        def compute_jacobian(self, configuration):
            jac = np.zeros((1, configuration.model.nv)); jac[0,0] = 2.*configuration.q[0]
            return jac
    seed = pin.neutral(backend.pin_model); seed[0] = .01
    task = NonlinearClearance()
    result = backend.solve(seed, (task,), active_v_indices=[0], max_step=100., damping=1e-6, max_iters=None, termination_feasibility_limits=(task,), feasibility_tolerance=1e-6)
    assert result.success, result.message
    backend.configuration.update(backend.pin_to_mj_q(result.x))
    assert task.margins(backend.configuration).min() >= -1e-6
    assert all(row["decrease"] >= 0. for row in result.history)

def test_material_clearance_crosses_a_triangle_penetration_barrier(tmp_path):
    import mujoco
    import trimesh
    from solvers.mujoco_mink_ik_solver import PrimitiveCollisionShape, SDFObjectCollisionLimit, SDFObjectCollisionTask, MujocoGeomObjectCollisionLimit, MujocoGeomObjectCollisionTask, solve_collision_envelope_ik
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot"><freejoint/><geom name="body" type="sphere" size=".01"/></body></worldbody></mujoco>')
    path = tmp_path / "thin_wall.obj"
    trimesh.creation.box(extents=[.0033, .1, .1]).export(path)
    primitive = PrimitiveCollisionShape("body", "torso", 1, np.zeros(3), np.zeros(3), .01)
    field = SDFObjectCollisionLimit(model, (primitive,), minimum_distance=0., detection_distance=.035, use_surface_sdf_broadphase=True)
    field.set_objects([dict(name="wall", pose=np.eye(4), mesh_path=str(path), auto_unit_scale=False)])
    geometry = MujocoGeomObjectCollisionLimit(model, {0:"torso"}, field)
    geometry.sync_objects(); geometry.set_enabled_groups(("torso",))
    material = SDFObjectCollisionTask(field, np.array([.5 / 1e-4**2]), normalize_groups=True)
    triangle = MujocoGeomObjectCollisionTask(geometry, penetration_tolerance=0., transition_distance=1e-4, distance_scale=1e-4)
    configuration = mink.Configuration(model)
    q = model.qpos0.copy(); q[0] = .001; configuration.update(q)
    def value(task):
        error = task.compute_error(configuration)
        return .5 * np.sum((task.cost * error)**2)
    before_material, before_triangle = value(material), value(triangle)
    material_gradient = material.compute_qp_objective(configuration).c[0]
    triangle_gradient = triangle.compute_qp_objective(configuration).c[0]
    q[0] = .0013; configuration.update(q)
    assert value(material) < before_material and value(triangle) > before_triangle
    assert material_gradient < 0. and triangle_gradient > 0.
    q[0] = .001; configuration.update(q)
    velocity = solve_collision_envelope_ik(configuration, (material,), .02, "daqp", damping=.5, limits=())
    configuration.integrate_inplace(velocity, .02)
    # A sampled capsule distance crosses the material barrier; exact geometry owns final clearance.
    assert value(material) < before_material
    assert configuration.q[0] > .0033 / 2.
    velocity = solve_collision_envelope_ik(configuration, (triangle,), .02, "daqp", damping=.5, limits=())
    configuration.integrate_inplace(velocity, .02)
    assert geometry.minimum_margin(configuration) >= -1e-5
    assert configuration.q[0] > .0116


def test_unlimited_recovery_stops_unresolved_subresolution_progress_without_claiming_feasibility(backend):
    from solvers.task_ik_solver import FramePositionTask
    from types import SimpleNamespace
    seed=pin.neutral(backend.pin_model);backend.configuration.update(backend.pin_to_mj_q(seed));frame=backend.pin_model.getFrameId('pelvis');data=backend.pin_model.createData();pin.forwardKinematics(backend.pin_model,data,seed);pin.updateFramePlacements(backend.pin_model,data)
    target=np.asarray(data.oMf[frame].translation).copy();target[0]+=.06
    limit=SimpleNamespace(margins=lambda cfg:np.array([cfg.q[0]-.06]))
    result=backend.solve(seed,(FramePositionTask(frame,target,1.),),active_v_indices=[0],max_iters=None,damping=1e6,ftol=1e-12,termination_feasibility_limits=(limit,))
    assert not result.success and 0.<result.x[0]<1e-5
    assert 'global collision recovery progress below tolerance' in result.message
    margins = [row['collision_recovery_residual_m'] for row in result.history]
    assert 0. < margins[-2] - margins[-1] <= 1e-5
    assert margins[-1] == pytest.approx(.06 - result.x[0], abs=1e-12, rel=0.)


def test_nonmonotone_recovery_stops_alternating_contact_groups_at_residual_resolution(backend):
    class AlternatingGroups(TwoSheets):
        def __init__(self):
            super().__init__()
            self.cost = np.full(2, 1e4)
        def compute_error(self, configuration):
            error = np.zeros(2); error[int(configuration.q[0] < 0.)] = super().compute_error(configuration)[0]
            return error
        def compute_jacobian(self, configuration):
            self.linearized_error = self.compute_error(configuration)
            jacobian = np.zeros((2, configuration.model.nv)); jacobian[int(configuration.q[0] < 0.)] = super().compute_jacobian(configuration)[0]
            return jacobian
    seed = pin.neutral(backend.pin_model); seed[0] = .002
    task = AlternatingGroups()
    result = backend.solve(seed, (task,), active_v_indices=[0], max_step=.1, damping=.5, max_iters=None, ftol=1e-12, termination_feasibility_limits=(task,), feasibility_tolerance=1e-5)
    assert not result.success and "global collision recovery progress below tolerance" in result.message
    assert "termination feasibility not reached" in result.message
    assert np.isfinite(result.x).all() and task.observations < 200
    backend.configuration.update(backend.pin_to_mj_q(result.x))
    final_error = task.compute_error(backend.configuration)
    assert np.argmax(np.abs(final_error)) != np.argmax(np.abs(task.linearized_error))
    assert np.linalg.norm(final_error - task.linearized_error, ord=np.inf) > 1e-3


def test_initial_reference_preserves_a_valid_temporary_residual_increase(backend):
    class SinusoidalResidual(mink.Task):
        def __init__(self): super().__init__(cost=np.ones(1), gain=1., lm_damping=0.)
        def compute_error(self, configuration): return np.sin(configuration.q[:1])
        def compute_jacobian(self, configuration):
            jacobian = np.zeros((1, configuration.model.nv)); jacobian[0, 0] = np.cos(configuration.q[0])
            return jacobian
        def margins(self, configuration): return -np.abs(self.compute_error(configuration))
    seed = pin.neutral(backend.pin_model); seed[0] = 1.4
    task = SinusoidalResidual()
    result = backend.solve(seed, (task,), active_v_indices=[0], max_step=10., damping=1e-10, max_iters=None, ftol=1e-12, termination_feasibility_limits=(task,), feasibility_tolerance=1e-8)
    assert result.success, result.message
    assert result.history[1]["decrease"] < 0.
    assert result.history[1]["cost"] < .5 * np.sin(seed[0])**2
    assert abs(result.x[0] - np.pi) < 1e-6
