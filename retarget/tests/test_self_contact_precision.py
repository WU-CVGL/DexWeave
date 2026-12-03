"""Query precision is a geometric contract, separate from feasibility comparisons."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from geometry.material_geometry import mujoco_compiled_convex, CompiledRobotContactGeometry, COLLISION_QUERY_TOLERANCE_M
from solvers.mujoco_mink_ik_solver import COLLISION_FEASIBILITY_COMPARISON_EPSILON_M


def test_compiled_distance_resolves_the_declared_geometric_scale():
    case = json.loads((Path(__file__).parent/'fixtures/nanometre_separated_convex_pair.json').read_text())
    # Preserve the exact pair even when CoACD regenerates the robot's hulls.
    xml = ET.Element("mujoco")
    assets = ET.SubElement(xml, "asset")
    world = ET.SubElement(xml, "worldbody")
    for mesh in case["meshes"]:
        ET.SubElement(assets, "mesh", mesh)
        ET.SubElement(world, "geom", type="mesh", mesh=mesh["name"])
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    ids = (0, 1)
    vertices = []
    for geom_id, position, matrix in zip(ids, case["geom_xpos"], case["geom_xmat"]):
        data.geom_xpos[geom_id], data.geom_xmat[geom_id] = position, matrix
        mesh_vertices = mujoco_compiled_convex(model, geom_id).vertices
        vertices.append(mesh_vertices @ np.asarray(matrix).reshape(3, 3).T + position)
    direction = np.asarray(case['separating_direction'])
    lower_bound = float(np.min(vertices[1] @ direction) - np.max(vertices[0] @ direction))
    np.testing.assert_allclose(lower_bound, case['separation_lower_bound_m'], atol=1e-15, rtol=0.)
    assert lower_bound > 10 * COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
    geometry = CompiledRobotContactGeometry(model, ids, distance_tolerance=COLLISION_QUERY_TOLERANCE_M)
    witness, normal = np.zeros(6), np.zeros(3)
    distance = geometry.query(data, *ids, .035, witness, normal)
    assert distance >= lower_bound - COLLISION_QUERY_TOLERANCE_M
    for shift in (2e-5, 2e-4):
        data.geom_xpos[ids[1]] = np.asarray(case["geom_xpos"][1]) + shift * direction
        separated = geometry.query(data, *ids, .035, np.zeros(6), np.zeros(3))
        assert separated >= lower_bound + shift - COLLISION_QUERY_TOLERANCE_M
    np.testing.assert_allclose(np.linalg.norm(normal), 1., atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(witness[3:] - witness[:3]), distance, atol=COLLISION_QUERY_TOLERANCE_M)
