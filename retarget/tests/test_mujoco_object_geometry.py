from types import SimpleNamespace

import mujoco
import numpy as np

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.body_retargeting import BodyRetargeter
from solvers.mujoco_mink_ik_solver import MujocoGeomObjectCollisionLimit


def test_object_queries_use_the_compiled_collision_hull_instead_of_input_mesh_topology():
    macro=BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF)
    model=macro.stage12_ik.model
    body_id=int(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'L_thumb_proximal'))
    geom_id=next(i for i in range(model.ngeom) if int(model.geom_bodyid[i])==body_id and (int(model.geom_contype[i]) or int(model.geom_conaffinity[i])))
    mesh_id=int(model.geom_dataid[geom_id])
    address=int(model.mesh_graphadr[mesh_id])
    hull_vertices,hull_faces=map(int,model.mesh_graph[address:address+2])
    assert hull_vertices<int(model.mesh_vertnum[mesh_id])
    limit=MujocoGeomObjectCollisionLimit(model,{geom_id:'l_hand'},SimpleNamespace(model=model))
    shape=limit._robot_shapes[geom_id]
    assert int(shape.num_points)==hull_vertices
    assert int(shape.num_polygons)==hull_faces
    global_ids=np.asarray(model.mesh_graph[address+2+hull_vertices:address+2+2*hull_vertices],dtype=int)
    expected=np.asarray(model.mesh_vert[int(model.mesh_vertadr[mesh_id])+global_ids])
    np.testing.assert_array_equal(np.asarray([shape.point(i) for i in range(hull_vertices)]),expected)
