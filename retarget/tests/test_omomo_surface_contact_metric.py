import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import mujoco
import pinocchio as pin

from retargeting.body_retargeting import BODY_OBJECT_SURFACE_SAMPLES_PER_CONVEX, BodyRetargeter, mujoco_collision_group
from geometry.mesh_collision import mujoco_self_collision_pairs
from retargeting.upper_body_refinement import _omomo_contact_surface_finger
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF, load_robot_semantics


def test_current_local_inspire_urdf_resolves_complete_hands_and_fingertips() -> None:
    urdf = Path(DEFAULT_G1_DEXTEROUS_URDF)
    model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
    semantics = load_robot_semantics(str(urdf), model=model)
    assert semantics.require_frame("l_hand") == "L_hand_base_link"
    assert semantics.require_frame("r_hand") == "R_hand_base_link"
    assert semantics.require_joint("l_thumb_yaw_driver") == "L_thumb_proximal_yaw_joint"
    assert semantics.require_joint("r_pinky_driver") == "R_pinky_proximal_joint"
    assert len(semantics.require_joint_group("l_fingers")) == 12
    assert len(semantics.require_joint_group("r_fingers")) == 12


def test_current_inspire_articulated_surface_names_resolve_to_semantic_fingers() -> None:
    assert _omomo_contact_surface_finger("L_thumb_distal:72") == "thumb"
    assert _omomo_contact_surface_finger("R_pinky_intermediate:198") == "pinky"
    assert _omomo_contact_surface_finger("hand_surface:L:L_index_intermediate") == "index"
    assert _omomo_contact_surface_finger("L_index_proximal:82") == "index"
    assert _omomo_contact_surface_finger("L_hand_base_link:0") == ""


def test_current_inspire_self_collision_pairs_follow_joint_topology() -> None:
    urdf = Path(DEFAULT_G1_DEXTEROUS_URDF)
    xml = urdf.with_name(f"{urdf.stem}_mujoco.xml")
    model = mujoco.MjModel.from_xml_path(str(xml))
    geom_ids = frozenset(geom_id for geom_id in range(int(model.ngeom)) if int(model.geom_bodyid[geom_id]) > 0 and (int(model.geom_contype[geom_id]) != 0 or int(model.geom_conaffinity[geom_id]) != 0))
    pairs = mujoco_self_collision_pairs(model, geom_ids)

    def first_geom(body_name: str) -> int:
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
        candidates = [geom_id for geom_id in range(int(model.body_geomadr[body_id]), int(model.body_geomadr[body_id] + model.body_geomnum[body_id])) if geom_id in geom_ids]
        assert candidates
        return candidates[0]

    def pair(body_a: str, body_b: str) -> tuple[int, int]:
        return tuple(sorted((first_geom(body_a), first_geom(body_b))))

    assert pair("L_hand_base_link", "L_thumb_proximal_base") not in pairs
    assert pair("L_thumb_proximal_base", "L_thumb_proximal") not in pairs
    assert pair("L_pinky_proximal", "L_pinky_intermediate") not in pairs
    assert pair("L_thumb_proximal_base", "L_thumb_intermediate") not in pairs
    assert pair("L_thumb_proximal_base", "L_index_proximal") not in pairs
    assert pair("L_hand_base_link", "L_thumb_intermediate") in pairs
    assert pair("L_pinky_proximal", "torso_link") in pairs
    assert pair("L_pinky_proximal", "R_pinky_intermediate") in pairs


class OmomoSurfaceContactMetricTest(unittest.TestCase):
    def test_stage1_object_collision_scope_matches_shared_body_only_scope(self):
        macro = BodyRetargeter(
            DEFAULT_G1_DEXTEROUS_URDF,
            use_omomo_material_sdf=True,
            use_body_object_surface_mesh=True,
        )
        primitives = tuple(macro.stage1_object_collision_limit.primitives)
        expected_geoms = {g for g in range(macro.stage12_ik.model.ngeom) if (macro.stage12_ik.model.geom_contype[g] or macro.stage12_ik.model.geom_conaffinity[g]) and mujoco_collision_group(macro.stage12_ik.model,g) not in macro._stage1_non_body_collision_groups()}
        self.assertEqual({p.source_geom_id for p in primitives},expected_geoms)
        self.assertTrue(all(primitive.sample_points_local is not None for primitive in primitives))
        self.assertFalse(macro.stage1_object_collision_limit.use_surface_sdf_broadphase)
        self.assertFalse(macro.stage1_object_collision_limit.use_signed_distance_for_open_meshes)
        self.assertFalse(macro.stage1_object_collision_limit.preserve_open_mesh_side)
        self.assertIsNone(macro.stage1_exact_object_collision_limit)
        groups = {str(primitive.group) for primitive in primitives}
        self.assertEqual(groups, {str(primitive.group) for primitive in macro.stage1_collision_primitives})
        self.assertTrue({"pelvis", "torso", "l_thigh", "r_thigh"}.issubset(groups))
        self.assertTrue(all(0 < len(p.sample_points_local) <= BODY_OBJECT_SURFACE_SAMPLES_PER_CONVEX for p in primitives))
        self.assertTrue(
            groups.isdisjoint(
                {
                    "l_upper_arm",
                    "l_forearm",
                    "l_hand",
                    "r_upper_arm",
                    "r_forearm",
                    "r_hand",
                }
            )
        )

    def test_stage1_surface_broadphase_is_scoped_to_humoto_mesh_sdf(self):
        omomo_macro = BodyRetargeter(
            DEFAULT_G1_DEXTEROUS_URDF,
            use_omomo_material_sdf=True,
        )
        self.assertTrue(omomo_macro.stage1_object_collision_limit.use_omomo_signed_sdf)
        self.assertFalse(omomo_macro.stage1_object_collision_limit.use_surface_sdf_broadphase)
        self.assertIsNone(omomo_macro.stage1_exact_object_collision_limit)

    def test_near_body_group_switches_from_capsule_proxy_to_surface_mesh(self):
        macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF, use_body_object_surface_mesh=True)
        surface_limit = macro.stage1_object_collision_limit
        proxy_limit = macro.stage1_object_collision_proxy_limit
        proxy_clearances = np.full((1, proxy_limit.fixed_sample_count), np.inf, dtype=float)
        torso_sample = np.flatnonzero(np.asarray([proxy_limit.primitives[int(index)].group == "torso" for index in proxy_limit._sample_prim_idx], dtype=bool))[0]
        proxy_clearances[0, torso_sample] = surface_limit.detection_distance
        with patch.object(proxy_limit, "clearances", return_value=proxy_clearances):
            active_groups = macro._select_stage1_object_collision_geometry(pin.neutral(macro.model))
        self.assertEqual(active_groups, ("torso",))
        self.assertTrue(all(surface_limit._disabled_primitives[index] == (primitive.group != "torso") for index, primitive in enumerate(surface_limit.primitives)))
        self.assertTrue(all(proxy_limit._disabled_primitives[index] == (primitive.group == "torso") for index, primitive in enumerate(proxy_limit.primitives)))

    def test_far_body_groups_use_only_capsule_proxies(self):
        macro = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF, use_body_object_surface_mesh=True)
        surface_limit = macro.stage1_object_collision_limit
        proxy_limit = macro.stage1_object_collision_proxy_limit
        with patch.object(proxy_limit, "clearances", return_value=np.full((1, proxy_limit.fixed_sample_count), np.inf, dtype=float)):
            active_groups = macro._select_stage1_object_collision_geometry(pin.neutral(macro.model))
        self.assertEqual(active_groups, ())
        self.assertTrue(np.all(surface_limit._disabled_primitives))
        self.assertFalse(np.any(proxy_limit._disabled_primitives))

if __name__ == "__main__":
    unittest.main()
