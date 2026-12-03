from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pinocchio as pin
import pytest
import trimesh

from motion.reference_targets import _infer_neutral_hand_semantic_basis_local
from robot.build_stage12_mujoco_model import _dexterous_hand_subtree_links, validate_stage12_mujoco_model
from utils.generate_humoto_training_opt_npz import _enforce_generalized_joint_schema, robot_training_schema
from retargeting.hand_retargeting import FINGER_NAMES, HandRetargeter
from robot.robot_semantics import (
    DEFAULT_G1_DEXTEROUS_URDF,
    dexterous_finger_identity,
    load_inspire_mimic_rules,
    load_robot_semantics,
)

URDF = Path(DEFAULT_G1_DEXTEROUS_URDF)


def test_hand_mount_names_follow_urdf_topology(tmp_path):
    tree = ET.parse(URDF)
    semantics = load_robot_semantics(str(URDF))
    for side, prefix in (("l", "left"), ("r", "right")):
        cap = side.upper()
        name = semantics.require_joint(f"{side}_hand_mount_joint")
        assert name == f"{prefix}_wrist_yaw_link_to_{cap}_hand_base_link_fixed"
        tree.find(f"joint[@name='{name}']").set("name", f"{cap}_base_link_joint")

    renamed_urdf = tmp_path / "renamed.urdf"
    tree.write(renamed_urdf)
    renamed_semantics = load_robot_semantics(str(renamed_urdf))
    for side in ("l", "r"):
        assert renamed_semantics.require_joint(f"{side}_hand_mount_joint") == f"{side.upper()}_base_link_joint"


def test_explicit_urdf_mimics_take_precedence(tmp_path):
    tree = ET.parse(URDF)
    joint = tree.find("joint[@name='L_thumb_intermediate_joint']")
    ET.SubElement(joint, "mimic", joint="L_thumb_proximal_pitch_joint", multiplier="1.2", offset="0.1")
    tagged_urdf = tmp_path / "tagged.urdf"
    tree.write(tagged_urdf)
    assert load_inspire_mimic_rules(tagged_urdf) == (
        ("L_thumb_intermediate_joint", "L_thumb_proximal_pitch_joint", 1.2, 0.1),
    )


@pytest.fixture(scope='module')
def hands():
    left = HandRetargeter(str(URDF), 'L')
    return {'L': left, 'R': HandRetargeter(str(URDF), 'R', ik_backend=left.ik_backend)}


def test_inspire_schema_mounts_and_body_ownership(hands):
    model = hands['L'].model
    data = model.createData()
    semantics = hands['L'].semantics
    q = pin.neutral(model)
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    assert (model.nq, model.nv) == (60, 59)
    assert len(semantics.require_joint_group('fingers')) == 24
    for side, inward in (('l', -1), ('r', 1)):
        assert len(semantics.require_joint_group(f'{side}_arm')) == 7
        assert len(semantics.require_joint_group(f'{side}_fingers')) == 12
        palm_basis = _infer_neutral_hand_semantic_basis_local(model, data, semantics, side)
        mount = data.oMf[model.getFrameId(semantics.require_frame(f'{side}_arm_mount'))].inverse() * data.oMf[model.getFrameId(semantics.require_frame(f'{side}_hand'))]
        np.testing.assert_allclose(mount.translation, [.0415, 0, 0], atol=1e-14)
        basis_in_wrist = mount.rotation @ palm_basis
        assert basis_in_wrist[0, 1] > .999  # Fingers extend beyond the wrist.
        assert inward * basis_in_wrist[1, 0] > .999  # Palms face inward on both sides.
        hand = hands[side.upper()]
        np.testing.assert_allclose(hand.primary_bounds[1], [0, .5], atol=1e-14)
        for finger in FINGER_NAMES:
            assert dexterous_finger_identity(semantics.require_frame(f'{side}_{finger}_tip')) == (side.upper(), finger)


def test_inspire_meshes_and_fingertips_are_actual_distal_surfaces(hands):
    root = ET.parse(URDF).getroot()
    for mesh in root.findall('.//mesh'):
        assert (URDF.parent / mesh.get('filename')).is_file()
    subtree = _dexterous_hand_subtree_links(root)
    assert len(subtree) == 26
    assert 'left_wrist_yaw_link' not in subtree and 'right_wrist_yaw_link' not in subtree
    for side, hand in hands.items():
        for finger in FINGER_NAMES:
            name = hand.model.frames[hand.tip_ids[finger]].name
            link = root.find(f"link[@name='{name}']")
            mesh = trimesh.load_mesh(URDF.parent / link.find('visual/geometry/mesh').get('filename'))
            point = hand.tip_local_offsets[finger]
            _, distance, _ = trimesh.proximity.closest_point(mesh, point[None])
            assert distance[0] < 1e-9
            assert np.linalg.norm(point) > .02
            # The distal point must lie near the end, not on the curved finger side.
            if finger != 'thumb':
                assert abs(point[1]) > .99 * np.max(np.abs(mesh.vertices[:, 1]))
            assert dexterous_finger_identity(link.find('visual/geometry/mesh').get('filename')) == (side, finger)


def test_inspire_pinocchio_and_generated_mujoco_model_agree(hands):
    hand = hands['L']
    model, data = hand.model, hand.model.createData()
    mj = hand.ik_backend.model
    validate_stage12_mujoco_model(URDF, mj)
    rng = np.random.default_rng(4141)
    for _ in range(8):
        q = pin.neutral(model)
        q[:3] = [.1, -.2, .8]
        q[3:7] = pin.Quaternion(pin.rpy.rpyToMatrix(.12, -.17, .24)).coeffs()
        for jid in range(2, model.njoints):
            idx = model.joints[jid].idx_q
            q[idx] = rng.uniform(.2 * model.lowerPositionLimit[idx], .2 * model.upperPositionLimit[idx])
        for solver in hands.values():
            q = solver._apply_mimic_from_q(q)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        md = mujoco.MjData(mj)
        md.qpos[:3], md.qpos[3:7] = q[:3], q[[6, 3, 4, 5]]
        for jid in range(2, model.njoints):
            md.qpos[mj.joint(str(model.names[jid])).qposadr[0]] = q[model.joints[jid].idx_q]
        mujoco.mj_forward(mj, md)
        for bid in range(1, mj.nbody):
            fid = model.getFrameId(mj.body(bid).name)
            assert fid != model.nframes
            # Text MJCF rounds body quaternions; require sub-micrometre FK agreement.
            np.testing.assert_allclose(md.xpos[bid], data.oMf[fid].translation, atol=1e-6, rtol=0)
            np.testing.assert_allclose(md.xmat[bid].reshape(3, 3), data.oMf[fid].rotation, atol=3e-6, rtol=0)


def _target_from_q(hand, q):
    data = hand.model.createData()
    pin.forwardKinematics(hand.model, data, q)
    pin.updateFramePlacements(hand.model, data)
    tips = {}
    chains = {}
    for finger in FINGER_NAMES:
        pose = data.oMf[hand.tip_ids[finger]].homogeneous.copy()
        pose[:3, 3] += pose[:3, :3] @ hand.tip_local_offsets[finger]
        tips[finger] = pose
        chains[finger] = {label: data.oMf[fid].homogeneous.copy() for label, fid in hand.chain_frame_ids[finger].items() if label != 'tip'}
    side = hand.side.lower()
    return {'source_dataset': 'HUMOTO', f'{side}_wrist_ref': data.oMf[hand.palm_id].homogeneous.copy(), f'{side}_position_track_alpha': 1., f'{side}_fingers_tips_true': tips, f'{side}_fingers_chain_true': chains}


@pytest.mark.parametrize('side', ['L', 'R'])
def test_micro_recovers_reachable_shape_without_moving_body_or_other_hand(hands, side):
    hand = hands[side]
    q0 = pin.neutral(hand.model)
    q0[:3] = [.1, -.2, .8]
    q0 = hand._apply_mimic_from_q(q0)
    goal = q0.copy()
    hand._apply_theta(goal, np.asarray([.6, .3, .65, .8, .7, .6]))
    target = _target_from_q(hand, goal)
    hand.reset_temporal_state()
    result = hand.retarget_frame(q0, target)
    frozen = np.setdiff1d(np.arange(hand.model.nq), np.r_[hand.primary_idx, hand.mimic_q_indices])
    np.testing.assert_array_equal(result[frozen], q0[frozen])
    for source, dependent, multiplier, offset in hand.mimic_couplings:
        assert result[dependent] == result[source] * multiplier + offset
    assert np.all(result[7:] >= hand.model.lowerPositionLimit[7:] - 1e-12)
    assert np.all(result[7:] <= hand.model.upperPositionLimit[7:] + 1e-12)
    initial, actual = _target_from_q(hand, q0), _target_from_q(hand, result)
    key = f'{side.lower()}_fingers_tips_true'
    error = lambda value: np.mean([np.linalg.norm(value[key][finger][:3, 3] - target[key][finger][:3, 3]) for finger in FINGER_NAMES])
    assert error(actual) < .008 and error(actual) < .25 * error(initial)


def test_training_export_preserves_selected_robot_and_rejects_wrong_mimics():
    path = URDF
    names, mimics, left, right = robot_training_schema(str(path))
    pos = np.zeros((2, len(names)))
    indices = {name: i for i, name in enumerate(names)}
    # Evaluate dependencies in topological URDF order without changing the export state.
    for child, parent, scale, offset in mimics:
        pos[:, indices[child]] = scale * pos[:, indices[parent]] + offset
    order = np.arange(len(names))[::-1]
    saved_names, saved = _enforce_generalized_joint_schema(np.asarray(names)[order], pos[:, order], urdf_path=str(path))
    np.testing.assert_array_equal(saved_names, names)
    np.testing.assert_array_equal(saved, pos)
    assert len(left) == len(right) == 6
    damaged = pos.copy()
    damaged[0, indices[mimics[0][0]]] += .01
    with pytest.raises(ValueError, match='mimic'):
        _enforce_generalized_joint_schema(np.asarray(names), damaged, urdf_path=str(path))
