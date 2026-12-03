from pathlib import Path

import mujoco

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from retargeting.upper_body_refinement import FINAL_COLLISION_MOVING_GROUPS, _build_final_self_collision_limit, _build_side_configs
from retargeting.body_retargeting import BodyRetargeter
from geometry.mesh_collision import mujoco_self_collision_pairs


def test_final_covers_all_canonical_pairs_affected_by_its_active_joints():
    urdf = Path(DEFAULT_G1_DEXTEROUS_URDF)
    macro = BodyRetargeter(str(urdf))
    cfg = _build_side_configs(macro.model, macro.data, macro, str(urdf), optimize_fingers=True)
    limit = _build_final_self_collision_limit(macro, cfg)
    moving = set(FINAL_COLLISION_MOVING_GROUPS)
    expected = frozenset(pair for pair in mujoco_self_collision_pairs(limit.model, limit.geom_groups) if limit.geom_groups[pair[0]] in moving or limit.geom_groups[pair[1]] in moving)
    assert frozenset(limit.geom_id_pairs) == expected
    assert ('l_hand', 'l_hand') in limit.group_pairs
    assert ('r_hand', 'r_hand') in limit.group_pairs
    assert ('l_forearm', 'r_forearm') in limit.group_pairs
    assert ('l_shank', 'r_shank') not in limit.group_pairs
    palm_body = int(mujoco.mj_name2id(limit.model, mujoco.mjtObj.mjOBJ_BODY, 'R_hand_base_link'))
    thumb_body = int(mujoco.mj_name2id(limit.model, mujoco.mjtObj.mjOBJ_BODY, 'R_thumb_distal'))
    palm = [geom for geom in limit.geom_groups if int(limit.model.geom_bodyid[geom]) == palm_body]
    thumb = [geom for geom in limit.geom_groups if int(limit.model.geom_bodyid[geom]) == thumb_body]
    assert palm and thumb
    assert all(tuple(sorted((left, right))) in limit.geom_id_pairs for left in palm for right in thumb)


def test_omomo_macro_excludes_fine_arms_and_final_covers_palm_finger_ground():
    import numpy as np
    import pinocchio as pin
    from retargeting.upper_body_refinement import _build_final_ground_collision_limit
    urdf = Path(DEFAULT_G1_DEXTEROUS_URDF)
    macro = BodyRetargeter(str(urdf), use_omomo_material_sdf=True, include_full_ground_collision=True)
    moving = set(FINAL_COLLISION_MOVING_GROUPS)
    assert moving.isdisjoint(set(macro.stage1_ground_collision_limit.geom_groups.values()))
    assert moving.isdisjoint({primitive.group for primitive in macro.stage1_self_collision_primitives})
    assert {primitive.group for primitive in macro.stage1_arm_object_collision_limit.primitives} == moving - {'l_hand', 'r_hand'}
    assert macro.stage1_arm_object_collision_limit.use_omomo_signed_sdf
    final = _build_final_ground_collision_limit(macro, ground_groups=moving)
    assert set(final.geom_groups.values()) == moving
    macro.stage12_ik.configuration.update(macro.stage12_ik.pin_to_mj_q(pin.neutral(macro.model)))
    for side in ('l', 'r'):
        group = side + '_hand'
        geom_ids = [geom_id for geom_id, owner in final.geom_groups.items() if owner == group]
        names = [str(final.model.body(int(final.model.geom_bodyid[geom_id])).name) for geom_id in geom_ids]
        assert macro.semantics.require_frame(side + '_hand') in names
        assert any('thumb' in name for name in names) and any('index' in name for name in names)
        floor = min(float(final._geom_support_point_world(macro.stage12_ik.configuration.data, geom_id)[2]) for geom_id in geom_ids)
        final.set_floor_z(floor + 0.001)
        np.testing.assert_allclose(final.minimum_group_clearance(macro.stage12_ik.configuration, group), -0.001, atol=1e-12)
