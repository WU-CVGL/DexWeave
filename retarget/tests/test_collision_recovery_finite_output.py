"""An infeasible exact clearance must not throw before the bounded shared QP."""
from types import SimpleNamespace
import mujoco, mink, numpy as np
from solvers.mujoco_mink_ik_solver import MujocoMinkStage12Solver, MujocoGeomSelfCollisionLimit, MujocoGeomSelfCollisionTask, PrimitiveCollisionShape, PrimitiveSelfCollisionLimit


def test_conflicting_self_contacts_return_a_finite_reported_failure():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom name="left" type="box" pos="-.1 0 0" size=".1 .1 .1"/><geom name="right" type="box" pos=".115 0 0" size=".1 .1 .1"/><body><joint type="slide" axis="1 0 0"/><geom name="sphere" type="sphere" size=".02" mass="1"/></body></worldbody></mujoco>')
    cfg = mink.Configuration(model); sphere = int(model.geom('sphere').id); groups = {i: str(i) for i in range(model.ngeom)}
    primitives = tuple(PrimitiveCollisionShape(name=f'geom_{i}', group=groups[i], body_id=int(model.geom_bodyid[i]), local_a=model.geom_pos[i].copy(), local_b=model.geom_pos[i].copy(), radius=float(model.geom_rbound[i])) for i in range(model.ngeom))
    broad = PrimitiveSelfCollisionLimit(model, primitives, adjacent_groups=(), minimum_distance=0., detection_distance=.035)
    collision = MujocoGeomSelfCollisionLimit(model, groups, broadphase=broad, minimum_distance=0., detection_distance=.035, constrain_all_near_pairs=True, eligible_geom_pairs={(0, sphere), (1, sphere)})
    collision.allow_initial_infeasibility = True
    backend = MujocoMinkStage12Solver.__new__(MujocoMinkStage12Solver)
    backend.model = model; backend.configuration = cfg; backend.pin_model = SimpleNamespace(nq=1, nv=1); backend.dt = .02; backend.pin_v_to_mj_v = np.array([0]); backend.mj_v_to_q = np.array([0])
    backend.pin_to_mj_q = lambda q: q.copy(); backend.mj_to_pin_q = lambda q, q_template=None: q.copy()
    backend._pin_bounds_to_mj = lambda lower, upper: (np.full(1, -.05), np.full(1, .05))
    result = backend.solve(np.zeros(1), [MujocoGeomSelfCollisionTask(collision)], active_v_indices=[0], max_iters=20, max_step=.002, damping=.5, extra_limits=[collision], feasibility_limits=[collision], termination_feasibility_limits=[collision], feasibility_tolerance=1e-5, require_cost_decrease=True)
    assert not result.success
    assert np.isfinite(result.x).all()
    assert all(row['step_inf'] <= .002 + 1e-9 for row in result.history)
    assert abs(result.x[0]) <= .05 + 1e-9
    cfg.update(result.x); assert collision.margins(cfg).min() >= -.020000001
