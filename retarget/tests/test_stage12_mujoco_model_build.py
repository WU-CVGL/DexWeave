from pathlib import Path
import tempfile
import unittest

import mujoco
import trimesh

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from robot.build_stage12_mujoco_model import build_stage12_mujoco_model, validate_stage12_mujoco_model


_MINIMAL_URDF = """<?xml version="1.0"?>
<robot name="minimal">
  <link name="base"><inertial><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial><collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision></link>
  <link name="child"><inertial><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <joint name="hinge" type="revolute"><parent link="base"/><child link="child"/><axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
</robot>
"""

_CONCAVE_URDF = """<?xml version="1.0"?>
<robot name="concave">
  <link name="base"><inertial><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial><collision><geometry><mesh filename="concave.stl"/></geometry></collision></link>
</robot>
"""


class Stage12MujocoModelBuildTest(unittest.TestCase):
    def test_builder_adds_one_root_free_joint_and_preserves_joint_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            urdf = Path(tmp) / "minimal.urdf"
            urdf.write_text(_MINIMAL_URDF, encoding="utf-8")
            output = build_stage12_mujoco_model(urdf)
            model = mujoco.MjModel.from_xml_path(str(output))
            validate_stage12_mujoco_model(urdf, model)
            self.assertEqual((model.nq, model.nv), (8, 7))
            self.assertEqual(model.joint(0).name, "root_joint")
            self.assertEqual(model.joint(1).name, "hinge")

    def test_plain_urdf_import_is_rejected_without_free_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            urdf = Path(tmp) / "minimal.urdf"
            urdf.write_text(_MINIMAL_URDF, encoding="utf-8")
            model = mujoco.MjModel.from_xml_path(str(urdf))
            with self.assertRaisesRegex(ValueError, "root_joint free joint"):
                validate_stage12_mujoco_model(urdf, model)

    def test_builder_uses_multiple_convex_components_for_a_concave_collision_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            horizontal = trimesh.creation.box(extents=(0.3, 0.1, 0.1), transform=trimesh.transformations.translation_matrix((0.1, 0.0, 0.0)))
            vertical = trimesh.creation.box(extents=(0.1, 0.3, 0.1), transform=trimesh.transformations.translation_matrix((0.0, 0.1, 0.0)))
            trimesh.util.concatenate((horizontal, vertical)).export(root / "concave.stl")
            urdf = root / "concave.urdf"
            urdf.write_text(_CONCAVE_URDF, encoding="utf-8")
            output = build_stage12_mujoco_model(urdf)
            model = mujoco.MjModel.from_xml_path(str(output))
            active_mesh_names = {str(model.mesh(int(model.geom_dataid[geom_id])).name) for geom_id in range(model.ngeom) if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH) and (int(model.geom_contype[geom_id]) != 0 or int(model.geom_conaffinity[geom_id]) != 0)}
            self.assertGreater(len(active_mesh_names), 1)
            self.assertTrue(all("__collision_convex_" in name for name in active_mesh_names))
            urdf.write_text(_CONCAVE_URDF.replace('name="concave"', 'name="concave_changed"'), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "current URDF"):
                validate_stage12_mujoco_model(urdf, model)

    def test_current_inspire_asset_obeys_stage12_contract(self):
        root = Path(__file__).resolve().parents[1]
        urdf = Path(DEFAULT_G1_DEXTEROUS_URDF)
        mjcf = urdf.with_name(f"{urdf.stem}_mujoco.xml")
        model = mujoco.MjModel.from_xml_path(str(mjcf))
        validate_stage12_mujoco_model(urdf, model)
        self.assertEqual((model.nq, model.nv), (60, 59))
        self.assertGreater(model.body("L_hand_base_link").id, 0)
        self.assertGreater(model.body("R_hand_base_link").id, 0)

if __name__ == "__main__":
    unittest.main()
