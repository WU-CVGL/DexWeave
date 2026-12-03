"""LAFAN collision exclusion and a single arm observation across stage owners."""
import pickle
import numpy as np
import pinocchio as pin
import pytest
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF
from motion.reference_targets import ReferenceTargetBuilder
from dataset_loader.common_loader import build_environment_pipeline_frame
from retargeting.upper_body_refinement import _build_side_configs, _build_side_target, _build_final_self_collision_limit, _build_final_ground_collision_limit, FINAL_COLLISION_MOVING_GROUPS
from retargeting.body_retargeting import BodyRetargeter, mujoco_collision_group
from geometry.mesh_collision import mujoco_emittable_self_collision_pairs
from test_body_scaler_arm_endpoint_contract import _source_sequence


@pytest.fixture(scope='module')
def context():
    m = BodyRetargeter(DEFAULT_G1_DEXTEROUS_URDF, include_macro_arm_wrist_clearance=True, include_full_ground_collision=True)
    return m, _build_side_configs(m.model, m.data, m, m.urdf_path, optimize_fingers=False)

def test_macro_and_final_cover_native_non_hand_geometry(context):
    m, cfg = context; model = m.stage12_ik.model
    geoms = {g for g in range(model.ngeom) if (model.geom_contype[g] or model.geom_conaffinity[g]) and mujoco_collision_group(model, g) not in {None, 'l_hand', 'r_hand'}}
    expected_pairs = mujoco_emittable_self_collision_pairs(model, geoms)
    final_self = _build_final_self_collision_limit(m, cfg, include_hand_geometry=False)
    final_ground = _build_final_ground_collision_limit(m, ground_groups=set(FINAL_COLLISION_MOVING_GROUPS) - {'l_hand', 'r_hand'})
    assert set(m.stage1_exact_self_collision_limit.geom_id_pairs) == set(expected_pairs)
    assert set(final_self.geom_id_pairs) <= set(expected_pairs)
    assert set(m.stage1_ground_collision_limit.geom_groups) == geoms
    assert set(final_ground.geom_groups) <= geoms
    for limit in (m.stage1_exact_self_collision_limit, m.stage1_ground_collision_limit, final_self, final_ground):
        assert not {'l_hand', 'r_hand'} & set(limit.geom_groups.values())

@pytest.mark.parametrize('side', ('l', 'r'))
def test_final_preserves_macro_torso_relative_pose_in_frozen_world(context, side):
    m, cfg = context
    source = _source_sequence('LAFAN1'); source.update(l_chain={}, r_chain={}, l_palm_T=None, r_palm_T=None)
    scaler = ReferenceTargetBuilder(m.urdf_path, wrist_axis_map=ReferenceTargetBuilder.dedicated_wrist_axis_map('lafan1'), body_axis_map=np.eye(3), sequence_data=source, reference_sequence_data=source, source_foot_state_sequence_data=source)
    target = scaler.generate_target_frame(build_environment_pipeline_frame(source, 0)); target['source_dataset'] = 'LAFAN1'
    for prefix in ('l', 'r'): target.update({prefix + '_position_track_mode': 'scaled', prefix + '_position_track_alpha': 0., prefix + '_configuration_track_state': 'scale'})
    before = pickle.dumps(target, protocol=5)
    q = m._project_finger_mimics(pin.neutral(m.model)); q[:3] = [.11, -.07, .92]; q[3:7] = pin.Quaternion(pin.exp3(np.array([.24, -.15, .33]))).coeffs()
    pin.framesForwardKinematics(m.model, m.data, q); torso = m.data.oMf[m.ids['torso']].copy()
    expected = torso.homogeneous @ target[side + '_wrist_torso_ref']
    result = _build_side_target(q, target, side.upper(), cfg[side.upper()], m.model, m.data)
    np.testing.assert_allclose(result['wrist_ref_world'], expected[:3, 3], atol=1e-12)
    np.testing.assert_allclose(result['wrist_ref_rotation'], expected[:3, :3], atol=1e-12)
    np.testing.assert_allclose(result['palm_ref_world'], expected[:3, 3] + expected[:3, :3] @ target[side + '_palm_proxy_local'], atol=1e-12)
    np.testing.assert_allclose(result['elbow_ref_world'], torso.act(target[side + '_elbow_rel_pos_ref']), atol=1e-12)
    assert not result['tips_target'] and not result['tip_entries']
    assert 'chain_entries' not in result and 'chain_target' not in result
    assert pickle.dumps(target, protocol=5) == before
