"""Boundary certificates preserve exact violations and the full optimization cache."""
from types import SimpleNamespace
import mink,mujoco,numpy as np,pytest,trimesh
from solvers.mujoco_mink_ik_solver import MujocoGeomObjectCollisionLimit


@pytest.mark.parametrize('gap',[-.01,-1.1e-5,-1.e-5,-.9e-5,0.,1.e-5,.003,.012])
@pytest.mark.parametrize('required',[-1.e-5,0.,.005])
def test_exact_boundary_query_matches_full_geometry_without_changing_optimization_features(gap,required):
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="box" size=".05 .04 .05"/></body></worldbody></mujoco>')
    mesh=trimesh.Trimesh(vertices=[[-1.,-1.,0.],[1.,-1.,0.],[1.,1.,0.],[-1.,1.,0.]],faces=[[0,1,2],[0,2,3]],process=False)
    source=SimpleNamespace(model=model,_objects=[dict(name='plane',pose=np.eye(4),scale=1.,bounds=mesh.bounds,is_watertight=False,sdf=SimpleNamespace(mesh=mesh))])
    limit=MujocoGeomObjectCollisionLimit(model,{0:'body'},source,detection_distance=.02);limit.sync_objects();limit.set_enabled_groups(('body',));cfg=mink.Configuration(model);q=model.qpos0.copy();q[2]=.05+gap;cfg.update(q)
    exact=limit.margins(cfg);features=tuple(v.copy() for v in limit._contact_features[0]) if 0 in limit._contact_features else ()
    limit._pose_distance_cache.clear()
    certified=limit.nonlinear_feasibility_selected_margins_for_bounds(cfg,[0],[required]);np.testing.assert_array_equal(certified,np.minimum(exact,required))
    assert not limit._pose_distance_cache
    limit._cache_q=None;np.testing.assert_array_equal(limit.margins(cfg),exact)
    for before,after in zip(features,limit._contact_features.get(0,())): np.testing.assert_array_equal(before,after)
