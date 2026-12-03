"""Reach certificates must never reject real FK; scene resizing preserves contact geometry."""
from pathlib import Path
import sys
import numpy as np
import pinocchio as pin
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF, load_robot_semantics
from motion.scene_reachability import SOURCE_FINGERTIP_CONTACT_CONTRACT, arm_chain_reach_upper_bound, scene_reachability_report
from motion.scene_reconstruction import reconstruct_scene_with_group_similarity_scaling


@pytest.fixture(scope="module")
def robot():
    urdf = DEFAULT_G1_DEXTEROUS_URDF
    model = pin.buildModelFromUrdf(urdf, pin.JointModelFreeFlyer())
    return model, load_robot_semantics(urdf, model)


def report(targets, robot, contact=True):
    model, semantics = robot
    contacts = {s: np.full(len(targets), bool(contact), dtype=bool) for s in ("L", "R")}
    return scene_reachability_report(targets, model, semantics, contacts, source_contact_contract=SOURCE_FINGERTIP_CONTACT_CONTRACT, dt=0.02, min_duration_s=4.0 / 30.0)


def target_pair(distance, robot):
    model, semantics = robot; data = model.createData(); pin.framesForwardKinematics(model, data, pin.neutral(model))
    torso = data.oMf[model.getFrameId(semantics.require_frame("torso"))]; target = {"torso_ref": np.eye(4)}
    for side in ("l", "r"):
        root = model.getJointId(semantics.require_joint_group(side + "_arm")[0]); wrist = np.eye(4)
        wrist[:3, 3] = torso.actInv(data.oMi[root].translation) + [distance, 0., 0.]
        target[side + "_wrist_ref"] = wrist
    return target


def test_random_reachable_fk_is_never_rejected(robot):
    model, semantics = robot
    data = model.createData()
    rng = np.random.default_rng(0)
    targets = []
    for _ in range(500):
        q = pin.neutral(model)
        q[7:] = rng.uniform(model.lowerPositionLimit[7:], model.upperPositionLimit[7:])
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        target = {"torso_ref": data.oMf[model.getFrameId(semantics.require_frame("torso"))].homogeneous.copy(), **{side + "_wrist_ref": data.oMf[model.getFrameId(semantics.require_frame(side + "_hand"))].homogeneous.copy() for side in ("l", "r")}}
        targets.extend([target] * 7)
    assert not report(targets, robot)["resize_required"]


def test_isolated_noise_and_noncontact_do_not_resize(robot):
    targets = [target_pair(0.25, robot) for _ in range(40)]
    targets[20] = target_pair(0.75, robot)
    assert not report(targets, robot)["resize_required"]
    assert not report([target_pair(0.75, robot) for _ in range(40)], robot, contact=False)["resize_required"]


def test_sustained_exterior_is_detected_and_rigid_frame_invariant(robot):
    targets = [target_pair(0.75, robot) for _ in range(40)]
    first = report(targets, robot)
    assert first["resize_required"] and first["sides"]["l"]["intervals"] == [[0, 40]]
    rotation, translation = pin.exp3(np.array([0.3, -0.8, 1.1])), np.array([3.0, -5.0, 9.0])
    transform = pin.SE3(rotation, translation).homogeneous
    for target in targets:
        for key in ("torso_ref", "l_wrist_ref", "r_wrist_ref"): target[key] = transform @ target[key]
    second = report(targets, robot)
    assert first["resize_required"] == second["resize_required"]
    np.testing.assert_allclose(first["sides"]["l"]["max_interaction_excess_m"], second["sides"]["l"]["max_interaction_excess_m"], atol=1e-12)


def test_numerical_tolerance_does_not_turn_boundary_noise_into_resize(robot):
    radius = arm_chain_reach_upper_bound(*robot, "l")
    assert not report([target_pair(radius + 0.5e-5, robot) for _ in range(40)], robot)["resize_required"]


def test_whole_scene_scale_keeps_support_and_hand_surface_relation(tmp_path):
    meshes = [trimesh.creation.box(extents=[1.0, 0.6, 1.0]), trimesh.creation.box(extents=[0.12, 0.12, 0.2])]
    poses = np.broadcast_to(np.eye(4), (2, 3, 4, 4)).copy()
    poses[0, :, :3, 3] = [0.9, 0.0, 0.5]
    poses[1, :, :3, 3] = [0.9, 0.0, 1.1]
    paths = []
    for i, mesh in enumerate(meshes):
        path = tmp_path / f"object{i}.obj"
        mesh.export(path)
        paths.append(str(path))
    pelvis = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
    hand = pelvis.copy()
    hand[:, :3, 3] = [0.96, 0.0, 1.1]
    source = dict(pelvis_T=pelvis, l_wrist_T=hand, r_wrist_T=hand, scene_object_T=poses, scene_object_mesh_paths=paths, scene_object_scale=np.ones((2, 3)), scene_object_active=np.ones((2, 3), bool), scene_object_auto_unit_scale=np.zeros(2, bool))
    anchor, scale = np.array([0.2, -0.1, 0.0]), 0.8
    result = reconstruct_scene_with_group_similarity_scaling(source, scene_scale=scale, scene_anchor=anchor)
    world = []
    for index, mesh in enumerate(meshes):
        before = mesh.vertices + poses[index, 0, :3, 3]
        after = mesh.vertices * result["scene_object_demo_scale"][index, 0] + result["scene_object_T"][index, 0, :3, 3]
        np.testing.assert_allclose(after, anchor + scale * (before - anchor), atol=1e-12)
        world.append(after)
    np.testing.assert_allclose(world[0][:, 2].max(), world[1][:, 2].min(), atol=1e-12)
    np.testing.assert_allclose(result["l_wrist_T"][:, :3, 3], anchor + scale * (hand[:, :3, 3] - anchor), atol=1e-12)
    np.testing.assert_array_equal(result["scene_object_scale"], source["scene_object_scale"])
    np.testing.assert_array_equal(result["scene_object_T"][..., :3, :3], source["scene_object_T"][..., :3, :3])


def test_saved_scene_request_and_actual_decision_are_distinct():
    import json
    from motion.scene_reachability import SCENE_SCALING_POLICY, REACHABILITY_CONTRACT, validate_scene_scaling_decision
    meta = dict(scene_scaled_requested=True, scene_scaled_effective=False, scene_scaling_policy=SCENE_SCALING_POLICY, scene_reachability_report=json.dumps(dict(contract=REACHABILITY_CONTRACT, source_contact_contract=SOURCE_FINGERTIP_CONTACT_CONTRACT, resize_required=False)))
    assert validate_scene_scaling_decision(meta, requested=True) is False
    meta["scene_scaled_effective"] = True
    with pytest.raises(ValueError, match="disagrees"):
        validate_scene_scaling_decision(meta, requested=True)


def test_rerun_uses_actual_grab_scene_decision():
    from utils.rerun_visualizer import _rerun_scene_scaled_contract
    assert _rerun_scene_scaled_contract({"scene_scaled_effective": np.array(False)}, dataset="GRAB") is False
    assert _rerun_scene_scaled_contract({"scene_scaled_effective": np.array(True)}, dataset="GRAB") is True
