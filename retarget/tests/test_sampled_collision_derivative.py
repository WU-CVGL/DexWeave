"""The collision Jacobian differentiates its scalar, not the source face normal."""
import mink
import mujoco
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from geometry.humoto_object_sdf import ApproxMeshSDF
from solvers.mujoco_mink_ik_solver import PrimitiveCollisionShape, SDFObjectCollisionLimit, SDFObjectCollisionTask


@pytest.mark.parametrize('geometry', ['closed', 'open_unsigned', 'open_signed'])
@pytest.mark.parametrize('rotated', [False, True])
def test_sampled_collision_jacobian_matches_finite_difference(tmp_path, geometry, rotated):
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=.2) if geometry == 'closed' else trimesh.Trimesh(vertices=[[-.2,-.2,0],[.2,-.2,0],[.2,.2,0],[-.2,.2,0]], faces=[[0,1,2],[0,2,3]], process=False)
    path = tmp_path/'surface.ply'; mesh.export(path)
    sdf = ApproxMeshSDF(str(path), auto_unit_scale=False, n_samples=4000)
    pose = np.eye(4)
    if rotated: pose[:3,:3], pose[:3,3] = Rotation.from_euler('xyz', [.4,-.2,.7]).as_matrix(), [.3,-.4,.6]
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="probe"><freejoint/><geom type="sphere" size=".035" mass="1"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model)
    primitive = PrimitiveCollisionShape('probe', 'body', int(model.body('probe').id), np.zeros(3), np.zeros(3), .035)
    collision = SDFObjectCollisionLimit(model, [primitive], sample_count=1, detection_distance=.1, use_signed_distance_for_open_meshes=geometry == 'open_signed')
    collision.set_objects([dict(name='surface', mesh_path=str(path), pose=pose, scale=1., auto_unit_scale=False, sdf=sdf)])
    task = SDFObjectCollisionTask(collision, np.array([1.]), normalize_groups=True)
    for sign in (-1., 1.):
        sample = sdf._face_samples[127]; normal = sdf._face_normals[127]
        point = sample + sign*.012*normal + np.array([.0013,-.0021,.0007])
        q = model.qpos0.copy(); q[:3] = point@pose[:3,:3].T + pose[:3,3]; configuration.update(q)
        query = sdf.surface_query_world(q[:3].reshape(1,3), need_nearest=True)
        np.testing.assert_array_equal(sdf.unsigned_surface_query_world(q[:3].reshape(1,3), need_nearest=True)[2], query[3])
        derivative = task.compute_jacobian(configuration)[:,:3].copy()
        numerical = []
        for axis in range(3):
            step = np.zeros(model.nq); step[axis] = 1e-7
            configuration.update(q+step); plus = task.compute_error(configuration).copy()
            configuration.update(q-step); minus = task.compute_error(configuration).copy()
            numerical.append((plus-minus)/2e-7)
        np.testing.assert_allclose(derivative, np.asarray(numerical).T, atol=2e-6, rtol=0.)
