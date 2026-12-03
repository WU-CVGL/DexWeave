import numpy as np
import trimesh
import geometry.humoto_object_sdf as module

def make_sdf(tmp_path,mesh):
    path=tmp_path/'object.obj';mesh.export(path);return module.HumotoMeshSDF(str(path),auto_unit_scale=False)

def test_overlapping_closed_shells_are_queried_as_material_union(tmp_path):
    first=trimesh.creation.box(extents=(.02,.04,.04));second=first.copy();second.apply_translation((.01,0,0));sdf=make_sdf(tmp_path,trimesh.util.concatenate((first,second)))
    _,distance,_,gradient=sdf.surface_query_world(np.array([[.004,0,0],[.016,0,0],[.024,0,0]]),need_nearest=True)
    np.testing.assert_allclose(distance,[-.014,-.004,.004],atol=1e-12)
    assert gradient[0,0]<0 and gradient[1,0]>0
    assert sdf.prepare_query_grid()['grid_points']==0

def test_negative_inner_shell_retains_its_cavity(tmp_path):
    outer=trimesh.creation.box(extents=(.08,.08,.08));inner=trimesh.creation.box(extents=(.04,.04,.04));inner.invert();sdf=make_sdf(tmp_path,trimesh.util.concatenate((outer,inner)))
    _,distance,_,_=sdf.surface_query_world(np.array([[0,0,0],[.03,0,0],[.05,0,0]]),need_nearest=True)
    np.testing.assert_allclose(distance,[.02,-.01,.01],atol=1e-12)
    assert any(c.volume<0 for c in sdf._query_mesh.split())

def test_original_collision_mesh_is_not_replaced_by_union(tmp_path):
    first=trimesh.creation.box(extents=(.02,.04,.04));second=first.copy();second.apply_translation((.01,0,0));sdf=make_sdf(tmp_path,trimesh.util.concatenate((first,second)));raw=module.ApproxMeshSDF(sdf.mesh_path,auto_unit_scale=False)
    np.testing.assert_array_equal(sdf.mesh.vertices,raw.mesh.vertices);np.testing.assert_array_equal(sdf.mesh.faces,raw.mesh.faces)
    assert sdf.mesh is not sdf._query_mesh

def test_material_boundary_gradient_matches_finite_difference(tmp_path):
    first=trimesh.creation.box(extents=(.02,.04,.04));second=first.copy();second.apply_translation((.01,0,0));sdf=make_sdf(tmp_path,trimesh.util.concatenate((first,second)));points=np.array([[.004,.001,.003],[.024,.025,.004]])
    _,_,_,gradient=sdf.surface_query_world(points,need_nearest=True);step=1e-7
    fd=np.column_stack([(sdf.surface_query_world(points+step*np.eye(3)[axis])[1]-sdf.surface_query_world(points-step*np.eye(3)[axis])[1])/(2*step) for axis in range(3)])
    np.testing.assert_allclose(gradient,fd,atol=1e-8)

def test_touching_solids_have_a_closed_material_boundary_at_shared_edges(tmp_path):
    first=trimesh.creation.box(extents=(.02,.02,.02));second=first.copy();second.apply_translation((.02,.02,.005));sdf=make_sdf(tmp_path,trimesh.util.concatenate((first,second)))
    assert sdf.mesh.is_watertight and not sdf._query_mesh.is_watertight
    assert np.max(np.bincount(sdf._query_mesh.edges_unique_inverse))==4
    points=np.array([[0,0,0],[.02,.02,.005],[.011,.009,.005],[.01,.01,.005]])
    _,distance,_,gradient=sdf.surface_query_world(points,need_nearest=True)
    np.testing.assert_allclose(distance,[-.01,-.01,.001,0.],atol=1e-12)
    assert np.isfinite(gradient).all() and sdf.prepare_query_grid()['grid_points']==0

def test_collinear_boolean_faces_do_not_enter_nearest_surface_queries(tmp_path):
    sdf=make_sdf(tmp_path,trimesh.creation.box(extents=(.02,.02,.02)));mesh=sdf._query_mesh;edge=mesh.edges_unique[0];vertices=np.vstack((mesh.vertices,mesh.vertices[edge].mean(axis=0)));sdf._query_mesh=trimesh.Trimesh(vertices,np.vstack((mesh.faces,[edge[0],edge[1],len(vertices)-1])),process=False)
    _,distance,_,gradient=sdf.surface_query_world(np.array([[.02,0,0]]),need_nearest=True)
    np.testing.assert_allclose(distance,[.01],atol=1e-12);np.testing.assert_allclose(gradient,[[1,0,0]],atol=1e-12)
    assert len(sdf._exact_surface_faces)==len(mesh.faces)
