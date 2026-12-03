from pathlib import Path
from types import SimpleNamespace
import hppfcl as fcl
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import solvers.material_soft as material


def geometry():
    a=np.load(Path(__file__).parent/'fixtures/material_failed_contact.npz')
    vertices,faces=fcl.StdVec_Vec3s(),fcl.StdVec_Triangle()
    for p in a['robot_vertices']:vertices.append(p)
    for t in a['robot_faces']:faces.append(fcl.Triangle(*map(int,t)))
    shape=fcl.Convex(vertices,faces);shape.computeLocalAABB()
    vertices,faces=fcl.StdVec_Vec3s(),fcl.StdVec_Triangle()
    for p in a['triangle']:vertices.append(p)
    faces.append(fcl.Triangle(0,1,2));bvh=fcl.BVHModelOBBRSS();bvh.beginModel(1,3);bvh.addSubModel(vertices,faces);bvh.endModel()
    obj={'exact_geometry':{'vertices':a['triangle'],'faces':np.array([[0,1,2]]),'bvh':bvh},'exact_transform':fcl.Transform3f(a['object_rotation'],a['object_translation'])}
    return a,SimpleNamespace(shape=shape),obj


def separation(a, rotation, translation):
    robot=a['robot_vertices']@rotation.T+translation;tri=a['triangle']@a['object_rotation'].T+a['object_translation']
    rv=robot[a['robot_faces']];te=np.roll(tri,-1,axis=0)-tri;edges=np.concatenate((rv[:,1]-rv[:,0],rv[:,2]-rv[:,1],rv[:,0]-rv[:,2]))
    axes=np.vstack((np.cross(rv[:,1]-rv[:,0],rv[:,2]-rv[:,0]),np.cross(te[0],te[1]),np.cross(edges[:,None,:],te[None,:,:]).reshape(-1,3)))
    norms=np.linalg.norm(axes,axis=1);axes=axes[norms>1e-14]/norms[norms>1e-14,None];r=robot@axes.T;t=tri@axes.T
    return np.maximum(t.min(axis=0)-r.max(axis=0),r.min(axis=0)-t.max(axis=0)).max()


def test_native_failure_is_resolved_as_the_same_finite_face():
    a,compiled,obj=geometry();request=material._material_collision_request(1,0.);result=fcl.CollisionResult()
    fcl.collide(compiled.shape,fcl.Transform3f(a['robot_rotation'],a['robot_translation']),obj['exact_geometry']['bvh'],obj['exact_transform'],request,result)
    assert any(float(c.penetration_depth)==-np.finfo(float).max for c in result.getContacts())
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        face,witness,normal,distance,*_=material._discover_exact_faces_with_lower_bound(compiled,a['robot_rotation'],a['robot_translation'],obj,security_margin=0.)
    np.testing.assert_array_equal(face,[0]);assert np.isfinite(witness).all() and np.isfinite(normal).all()
    assert abs(distance[0]-separation(a,a['robot_rotation'],a['robot_translation']))<1e-5
    assert material._finite_face_witness_mask(obj,face,witness,normal,distance,request).all()


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('offset',[-2e-5,0.,2e-5])
def test_face_refinement_matches_independent_separating_axes_near_failure(axis,offset):
    a,compiled,obj=geometry();position=a['robot_translation'].copy();position[axis]+=offset
    face,witness,normal,distance,*_=material._refine_unresolved_faces(compiled,a['robot_rotation'],position,obj,np.array([0]),0.,failed_face_indices=[0])
    expected=separation(a,a['robot_rotation'],position)
    assert expected < -1e-5 and len(face)==1
    assert abs(distance[0]-expected)<1e-5
    assert material._finite_face_witness_mask(obj,face,witness,normal,distance,material._material_collision_request(1,0.)).all()


def test_true_nonfinite_query_is_not_silently_accepted(monkeypatch):
    _,compiled,obj=geometry();result=SimpleNamespace(getContacts=lambda:[SimpleNamespace(penetration_depth=np.nan)])
    with pytest.raises(FloatingPointError):material._material_contacts_within_margin(result,0.)
