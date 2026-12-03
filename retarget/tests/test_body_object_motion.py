"""Physical separating-feature continuity, not sequence-specific joint limits."""
from types import SimpleNamespace
import mink
import mujoco
import numpy as np
import pytest
import trimesh
from solvers.body_object_motion import BodyObjectMotionLimit
from solvers.mujoco_mink_ik_solver import MujocoGeomObjectCollisionLimit


def fixture(kind='sphere', size='.04'):
    model=mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><body pos="0 0 .065"><freejoint/><geom type="{kind}" size="{size}" mass="1"/></body></worldbody></mujoco>')
    configuration=mink.Configuration(model)
    mesh=trimesh.creation.box(extents=(.2,.2,.02))
    source=SimpleNamespace(model=model,_objects=[dict(name='obstacle',sdf=SimpleNamespace(mesh=mesh),pose=np.eye(4),scale=1.)])
    geometry=MujocoGeomObjectCollisionLimit(model,{0:'body'},source,detection_distance=.02,nonlinear_feasibility_tolerance=1e-5)
    geometry.sync_objects();geometry.set_enabled_groups(geometry.groups)
    return model,configuration,geometry


def test_disjoint_endpoints_do_not_allow_crossing_a_thin_board():
    model,configuration,geometry=fixture()
    assert geometry.minimum_margin(configuration)>0.
    motion=BodyObjectMotionLimit(geometry,configuration)
    assert motion.minimum_margin(configuration)>0.
    q=model.qpos0.copy();q[2]=-.065;configuration.update(q)
    assert geometry.minimum_margin(configuration)>0.
    assert motion.minimum_margin(configuration)<-.1


def test_nonseparating_near_contact_normal_does_not_pin_a_supported_body(monkeypatch):
    import solvers.body_object_motion as body_object_motion
    model, configuration, geometry = fixture()
    original = body_object_motion.contact_arrays
    def contacts(result):
        faces, distances, points, normals = original(result)
        return np.r_[faces, faces[0]], np.r_[distances, 0.], np.vstack((points, points[0])), np.vstack((normals, [1., 0., 0.]))
    monkeypatch.setattr(body_object_motion, 'contact_arrays', contacts)
    motion = BodyObjectMotionLimit(geometry, configuration)
    assert motion.minimum_margin(configuration) >= -geometry.nonlinear_feasibility_tolerance
    q = model.qpos0.copy(); q[2] += .1; configuration.update(q)
    assert motion.minimum_margin(configuration) > 0.
    q[2] = -.065; configuration.update(q)
    assert motion.minimum_margin(configuration) < -.1


def test_slide_around_edge_releases_the_contact_on_the_next_output_frame():
    model,configuration,geometry=fixture();motion=BodyObjectMotionLimit(geometry,configuration)
    q=model.qpos0.copy();q[0]=.2;configuration.update(q)
    assert motion.minimum_margin(configuration)>0.
    released=BodyObjectMotionLimit(geometry,configuration)
    assert len(released.geom_ids)==0
    q[2]=-.065;configuration.update(q)
    assert geometry.minimum_margin(configuration)>0.


def test_feature_normals_move_with_the_same_rigid_object():
    model,configuration,geometry=fixture();motion=BodyObjectMotionLimit(geometry,configuration)
    original=motion.margins(configuration)
    pose=np.eye(4);pose[:3,3]=[.03,-.02,.04]
    motion.set_objects([{**geometry._objects[0],'pose':pose}])
    q=model.qpos0.copy();q[:3]+=pose[:3,3];configuration.update(q)
    np.testing.assert_allclose(motion.margins(configuration),original,atol=1e-12)


def test_object_rotation_and_scale_preserve_the_local_feature_distance():
    from scipy.spatial.transform import Rotation
    model,configuration,geometry=fixture();motion=BodyObjectMotionLimit(geometry,configuration)
    original=motion.margins(configuration);rotation=Rotation.from_rotvec([.4,-.7,.2])
    pose=np.eye(4);pose[:3,:3]=rotation.as_matrix();pose[:3,3]=[.3,-.2,.4]
    motion.set_objects([{**geometry._objects[0],'pose':pose,'scale':.5}])
    q=model.qpos0.copy();q[:3]=pose[:3,3]+pose[:3,:3]@np.array([0.,0.,.060]);q[3:7]=rotation.as_quat()[[3,0,1,2]];configuration.update(q)
    np.testing.assert_allclose(motion.margins(configuration),original,atol=1e-12)


@pytest.mark.parametrize('kind,size',[('sphere','.04'),('box','.025 .03 .04'),('capsule','.025 .015'),('cylinder','.03 .04'),('ellipsoid','.025 .03 .04')])
def test_exact_primitive_support_and_configuration_jacobian(kind,size):
    model,configuration,geometry=fixture(kind,size);motion=BodyObjectMotionLimit(geometry,configuration)
    q=model.qpos0.copy();q[3:7]=[.995004165278,.055439032755,-.07391871034,.03695935517];q[3:7]/=np.linalg.norm(q[3:7]);configuration.update(q)
    assert len(motion.geom_ids)>0
    jacobian=motion.margin_jacobian(configuration)
    direction=np.array([.2,-.4,.3,.11,-.23,.15]);values=[]
    for sign in (-1.,1.):
        trial=q.copy();mujoco.mj_integratePos(model,trial,direction,sign*1e-6);configuration.update(trial);values.append(motion.margins(configuration))
    np.testing.assert_allclose((values[1]-values[0])/2e-6,jacobian@direction,atol=1e-7,rtol=1e-7)


def test_penetrating_pair_can_recover_toward_a_clear_surface_point():
    model, configuration, geometry = fixture(kind='box', size='.04 .04 .04')
    q = model.qpos0.copy(); q[[0, 2]] = [.1, .04]; configuration.update(q)
    assert geometry.minimum_margin(configuration) < -.009
    motion = BodyObjectMotionLimit(geometry, configuration)
    distances = []
    for fraction in np.linspace(0., 1., 11):
        q[[0, 2]] = [.1-.05*fraction, .04+.02*fraction]; configuration.update(q)
        distances.append(geometry.minimum_margin(configuration))
        assert motion.minimum_margin(configuration) >= -geometry.nonlinear_feasibility_tolerance
    assert np.min(np.diff(distances)) >= -1e-9
    assert distances[-1] > .009


def test_numerically_feasible_contact_keeps_the_thin_board_side():
    model, configuration, geometry = fixture()
    q = model.qpos0.copy(); q[2] = .05-1e-5-5e-10; configuration.update(q)
    distance = geometry.minimum_margin(configuration)
    assert -1e-5-1e-9 <= distance < -1e-5
    motion = BodyObjectMotionLimit(geometry, configuration)
    q[2] = -.065; configuration.update(q)
    assert geometry.minimum_margin(configuration) > 0.
    assert motion.minimum_margin(configuration) < -geometry.nonlinear_feasibility_tolerance
