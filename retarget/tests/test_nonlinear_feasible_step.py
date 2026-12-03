"""Physical regression: a tangent rotation penetrates a planar boundary at second order."""
from types import SimpleNamespace
import mink
import mujoco
import numpy as np
from solvers.nonlinear_feasible_step import NonlinearFeasibleStep
from solvers.mujoco_mink_ik_solver import PrimitiveCollisionShape, PrimitiveGroundCollisionLimit, MujocoGeomGroundCollisionLimit
from solvers.mujoco_mink_ik_solver import JointMimicCouplingLimit

def mechanism():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="base"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/><body name="link"><joint type="hinge" axis="0 1 0"/><geom type="sphere" size="0.1" pos="0 0 1"/></body></body></worldbody></mujoco>')
    c=mink.Configuration(model); primitive=PrimitiveCollisionShape('tip','link',int(model.body('link').id),np.array([0.,0.,1.]),np.array([0.,0.,1.]),.1)
    broad=PrimitiveGroundCollisionLimit(model,(primitive,));ground=MujocoGeomGroundCollisionLimit(model,{0:'link'},broadphase=broad);ground.set_floor_z(.9)
    backend=SimpleNamespace(model=model,configuration=c,pin_v_to_mj_v=np.arange(model.nv),mj_v_to_q=np.array([0,1,2,-1,-1,-1,7]),dt=.02,_pin_bounds_to_mj=lambda lo,hi:(np.full(model.nq,-np.inf),np.full(model.nq,np.inf)))
    options=dict(active_v_indices=np.array([2,6]),max_step=.1,feasibility_limits=(ground,))
    return backend,ground,options

def test_curved_feasible_boundary_preserves_first_order_motion():
    b,ground,options=mechanism();corrections=[]
    for angle in (.08,.04,.02):
        trial=np.array([0.,0.,0.,1.,0.,0.,0.,angle]);b.configuration.update(trial)
        assert ground.minimum_margin(b.configuration)<-1e-5
        retract=NonlinearFeasibleStep(b,options);q=retract(trial,np.zeros(1),0.)
        b.configuration.update(q)
        assert ground.minimum_margin(b.configuration)>=-1e-9
        assert q[7]>.99*angle
        np.testing.assert_array_equal(q[[0,1,3,4,5,6]],trial[[0,1,3,4,5,6]])
        corrections.append(np.linalg.norm(q-trial))
    np.testing.assert_allclose(np.array(corrections[:-1])/corrections[1:],4.,rtol=.02)

def test_feasible_trial_is_preserved_exactly():
    b,ground,options=mechanism();trial=np.array([0.,0.,.01,1.,0.,0.,0.,.04]);retract=NonlinearFeasibleStep(b,options);q=retract(trial,np.zeros(1),0.)
    np.testing.assert_array_equal(q,trial)
    assert retract.stats['correction_qps']==0


def test_fixed_root_rotation_is_identical_at_every_correction_geometry_query():
    b, ground, options = mechanism()
    rotation = np.array([.9983459277580049, -.05566842756463955, -.004729135889389071, -.01356723904213874])
    anchor = b.configuration.q.copy(); anchor[3:7] = rotation
    b.configuration.update(anchor)
    ground.set_floor_z(float(ground._geom_support_point_world(b.configuration.data, 0)[2]))
    original_update = b.configuration.update
    queries = []

    def checked_update(q):
        np.testing.assert_array_equal(q[3:7], rotation)
        queries.append(q.copy())
        return original_update(q)

    b.configuration.update = checked_update
    trial = anchor.copy(); trial[7] = .08
    result = NonlinearFeasibleStep(b, options)(trial, np.zeros(1), 0.)
    assert len(queries) > 1
    assert ground.minimum_margin(b.configuration) >= -1e-9
    np.testing.assert_array_equal(result[3:7], rotation)

def test_joint_bound_and_curved_contact_hold_simultaneously():
    b,ground,options=mechanism();lo=np.full(b.model.nq,-np.inf);hi=np.full(b.model.nq,np.inf);hi[2]=.002
    b._pin_bounds_to_mj=lambda lower,upper:(lo,hi)
    trial=np.array([0.,0.,0.,1.,0.,0.,0.,.08]);retract=NonlinearFeasibleStep(b,options);q=retract(trial,np.zeros(1),0.)
    assert q[2]<=hi[2]
    b.configuration.update(q)
    assert ground.minimum_margin(b.configuration)>=-1e-9
    assert abs(q[7]-np.arccos(1.-hi[2]))<1e-6


def test_mimic_manifold_holds_at_every_nonlinear_geometry_query():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="base"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/><body name="driver"><joint type="hinge" axis="0 1 0"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/><body name="link"><joint type="hinge" axis="0 1 0"/><geom type="sphere" size="0.1" pos="0 0 1"/></body></body></body></worldbody></mujoco>')
    config = mink.Configuration(model)
    primitive = PrimitiveCollisionShape('tip', 'link', int(model.body('link').id), np.array([0., 0., 1.]), np.array([0., 0., 1.]), .1)
    ground = MujocoGeomGroundCollisionLimit(model, {0: 'link'}, broadphase=PrimitiveGroundCollisionLimit(model, (primitive,)))
    ground.set_floor_z(.9)
    mimic = JointMimicCouplingLimit(model, ((7, 8, 6, 7, .5, 0.),))
    backend = SimpleNamespace(model=model, configuration=config, pin_v_to_mj_v=np.arange(model.nv), mj_v_to_q=np.array([0, 1, 2, -1, -1, -1, 7, 8]), dt=.02, _pin_bounds_to_mj=lambda lo, hi: (np.full(model.nq, -np.inf), np.full(model.nq, np.inf)))
    update = config.update
    queries = []

    def check(q):
        assert q[8] == .5*q[7]
        queries.append(q.copy())
        return update(q)

    config.update = check
    trial = np.array([0., 0., 0., 1., 0., 0., 0., .06, .03])
    corrector = NonlinearFeasibleStep(backend, dict(active_v_indices=np.array([2, 6, 7]), max_step=.1, feasibility_limits=(ground,), configuration_manifolds=(mimic,)))
    result = corrector(trial, np.zeros(1), 0.)
    assert len(queries) > 1
    assert result[8] == .5*result[7]
    assert result[7] > .99*trial[7]
    assert ground.minimum_margin(config) >= -1e-9
    np.testing.assert_array_equal(result[[0, 1, 3, 4, 5, 6]], trial[[0, 1, 3, 4, 5, 6]])
