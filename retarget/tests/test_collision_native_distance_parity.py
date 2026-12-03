"""The batch must preserve the original Coal values and pair order exactly."""
import hppfcl
import mujoco
import numpy as np
import pytest
from geometry._collision_batch import convex_distances
from geometry.material_geometry import CompiledRobotContactGeometry

@pytest.mark.parametrize('offset', [-.003,0.,.003,.08])
def test_batched_signed_distance_witnesses_and_normals_are_bytewise_equal(offset):
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="box" size=".01 .02 .03"/><geom type="ellipsoid" size=".01 .02 .03" pos=".02 0 0"/><geom type="capsule" size=".01 .04" pos=".01 .03 0" euler="20 30 10"/><geom type="sphere" size=".01" pos="0 .04 .01"/></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data);data.geom_xpos[1,0]+=offset
    geometry=CompiledRobotContactGeometry(model,range(model.ngeom),distance_tolerance=1e-5)
    pairs=np.array([[i,j] for i in range(model.ngeom) for j in range(model.ngeom) if i!=j]+[[0,1]],dtype=np.int64)
    transforms={i:hppfcl.Transform3f(data.geom_xmat[i].reshape(3,3),data.geom_xpos[i]) for i in range(model.ngeom)}
    expected=(np.empty(len(pairs)),np.empty((len(pairs),6)),np.empty((len(pairs),3)))
    for row,(left,right) in enumerate(pairs):
        geometry.result.clear();expected[0][row]=hppfcl.distance(geometry.shapes[left],transforms[left],geometry.shapes[right],transforms[right],geometry.request,geometry.result)
        expected[1][row,:3],expected[1][row,3:],expected[2][row]=geometry.result.getNearestPoint1(),geometry.result.getNearestPoint2(),geometry.result.normal
    actual=convex_distances(geometry.shapes,transforms,pairs,geometry.request,geometry.result)
    for left,right in zip(actual,expected):assert left.shape==right.shape and left.dtype==right.dtype and left.tobytes()==right.tobytes()
    empty=convex_distances({}, {},np.empty((0,2),dtype=np.int64),geometry.request,geometry.result)
    assert tuple(x.shape for x in empty)==((0,),(0,6),(0,3))
    with pytest.raises(IndexError):convex_distances(geometry.shapes,{},pairs,geometry.request,geometry.result)
    with pytest.raises(ValueError):convex_distances(geometry.shapes,transforms,np.array([0,1]),geometry.request,geometry.result)
