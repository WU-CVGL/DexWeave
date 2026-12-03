"""Thin surfaces missed by samples still constrain one unduplicated soft budget."""
from types import SimpleNamespace

import mink
import mujoco
import numpy as np
import pytest
import trimesh

from solvers.mujoco_mink_ik_solver import ObjectCollisionEnvelopeTask, MujocoGeomObjectCollisionLimit, solve_collision_envelope_ik


def collision_case(duplicates, sample_error):
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint type="slide" axis="1 0 0"/><geom type="sphere" size=".02" mass="1"/></body></worldbody></mujoco>')
    configuration = mink.Configuration(model); configuration.update(np.array([.003]))
    vertices = np.asarray([[x,y,z] for x in (-.012,.012) for y,z in ((-.1,-.1),(.1,-.1),(.1,.1),(-.1,.1))])
    faces = np.tile(np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6]]),(duplicates,1))
    source = SimpleNamespace(model=model, _objects=[dict(name='walls', sdf=SimpleNamespace(mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)), pose=np.eye(4), scale=1.)])
    geometry = MujocoGeomObjectCollisionLimit(model,{0:'l_hand'},source); geometry.sync_objects(); geometry.set_enabled_groups({'l_hand'})
    sampled = SimpleNamespace(model=model, aggregate_per_primitive=False, normalize_groups=True, _row_groups=np.array(['l_hand','l_hand']), cost=np.array([3.,4.]), compute_error=lambda _:np.asarray(sample_error), compute_jacobian=lambda _:np.zeros((2,1)))
    return model, configuration, ObjectCollisionEnvelopeTask(sampled,geometry)


@pytest.mark.parametrize('duplicates',[1,4])
def test_complete_surface_uses_both_opposing_normals_without_duplicate_weight(duplicates):
    model, configuration, task = collision_case(duplicates,[0.,0.])
    # A 20 mm sphere between walls at +/-12 mm has depth 8 mm + abs(x).
    np.testing.assert_allclose(task.compute_error(configuration),[-5*.011],atol=1e-8)
    tracking = mink.PostureTask(model,cost=1.); tracking.set_target(np.array([.03]))
    velocity = solve_collision_envelope_ik(configuration,[tracking,task],.02,'daqp',damping=0.,limits=[])
    # min (x-.03)^2 + 25*(.008+abs(x))^2 has its unique minimum at x=0.
    np.testing.assert_allclose(.003+.02*velocity,[0.],atol=1e-8)


def test_existing_sample_objective_is_preserved_when_it_covers_the_collision():
    _, configuration, task = collision_case(1,[-.03,-.04])
    original = .5*np.sum(np.square(np.array([3.,4.])*np.array([-.03,-.04])))
    np.testing.assert_allclose(.5*np.sum(task.compute_error(configuration)**2),original,atol=1e-14)
