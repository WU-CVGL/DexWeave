"""A valid compiled hand convex and triangle must return a physical depth."""
from pathlib import Path
from types import SimpleNamespace
import hppfcl
import mink
import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from solvers.mujoco_mink_ik_solver import MujocoGeomObjectCollisionLimit
DISTANCE_TOLERANCE_M = 1e-6


def test_valid_convex_triangle_has_finite_depth_and_escape_normal():
    fixture = np.load(Path(__file__).with_name('fixtures')/'convex_triangle_precision.npz')
    points, triangles = hppfcl.StdVec_Vec3s(), hppfcl.StdVec_Triangle()
    for point in fixture['robot_vertices']: points.append(point)
    for face in fixture['robot_faces']: triangles.append(hppfcl.Triangle(*[int(x) for x in face]))
    convex = hppfcl.Convex(points, triangles)
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="box" size=".01 .01 .01"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model)
    q = model.qpos0.copy(); q[:3] = fixture['robot_translation']; q[3:7] = Rotation.from_matrix(fixture['robot_rotation']).as_quat()[[3,0,1,2]]; configuration.update(q)
    pose = np.eye(4); pose[:3,:3] = fixture['object_rotation']; pose[:3,3] = fixture['object_translation']
    mesh = trimesh.Trimesh(vertices=fixture['triangle'], faces=[[0,1,2]], process=False)
    source = SimpleNamespace(model=model, _objects=[dict(name='triangle', pose=pose, scale=1., bounds=mesh.bounds, is_watertight=False, sdf=SimpleNamespace(mesh=mesh))])
    limit = MujocoGeomObjectCollisionLimit(model, {0:'hand'}, source, distance_tolerance=DISTANCE_TOLERANCE_M)
    # Preserve the exact compiled convex instead of asking MuJoCo to re-canonicalize its vertices.
    limit._robot_shapes[0] = convex
    limit.sync_objects()
    distance, point, normal, collided, _, _ = limit._compute_geom_object_distance(configuration, 0, 0, limit._objects[0])
    assert np.isfinite(distance) and np.isfinite(point).all() and np.isfinite(normal).all() and collided
    # Independent separating-axis certificate on the complete polytope and triangle.
    assert abs(distance - (-0.0002410114921987767)) < DISTANCE_TOLERANCE_M
    escape = np.asarray([0.30348692183437936, -0.6950230878789339, -0.6517964372338428])
    assert float(normal @ escape) > .999
