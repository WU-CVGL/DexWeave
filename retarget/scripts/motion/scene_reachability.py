"""Conservative sequence-level reach certificates; no IK failure classification."""

import json
import numpy as np
import pinocchio as pin

SCENE_SCALING_POLICY = "unscaled_interaction_reach_then_shared_similarity_v1"
REACHABILITY_CONTRACT = "sustained_source_contact_outside_complete_urdf_arm_chain_at_torso_target_v3"
SOURCE_FINGERTIP_CONTACT_CONTRACT = "unscaled_source_fingertip_surface_contact_30mm_100ms_v1"
SOURCE_INTERMIMIC_CONTACT_CONTRACT = "unscaled_intermimic_positive_hand_wrist_joint_labels_v1"
SOURCE_CONTACT_CONTRACTS = frozenset((SOURCE_FINGERTIP_CONTACT_CONTRACT, SOURCE_INTERMIMIC_CONTACT_CONTRACT))


def validate_scene_scaling_decision(metadata, *, requested: bool) -> bool:
    """Keep the request, whole-sequence decision and saved geometry contract distinct."""
    def scalar(key):
        value = np.asarray(metadata[key])
        if value.size != 1:
            raise ValueError(f"{key} must be scalar")
        return value.reshape(-1)[0].item()
    effective = bool(scalar("scene_scaled_effective"))
    if bool(scalar("scene_scaled_requested")) != requested or scalar("scene_scaling_policy") != (SCENE_SCALING_POLICY if requested else "disabled"):
        raise ValueError("Saved scene scaling policy does not match this request; regenerate the trajectory")
    if requested:
        report = json.loads(scalar("scene_reachability_report"))
        if report["contract"] != REACHABILITY_CONTRACT or report.get("source_contact_contract") not in SOURCE_CONTACT_CONTRACTS or bool(report["resize_required"]) != effective:
            raise ValueError("Saved scene scaling decision disagrees with its reachability report")
    elif effective:
        raise ValueError("A disabled scene scaling request cannot produce a scaled scene")
    return effective


def arm_chain_reach_upper_bound(model, semantics, side: str) -> float:
    """Triangle-inequality upper bound, even with unrestricted revolute joints."""
    root = model.getJointId(semantics.require_joint_group(f"{side}_arm")[0])
    hand = model.frames[model.getFrameId(semantics.require_frame(f"{side}_hand"))]
    joint = int(hand.parentJoint)
    radius = float(np.linalg.norm(hand.placement.translation))
    while joint != root:
        if joint == 0 or model.joints[joint].nq != 1 or model.joints[joint].shortname().startswith("JointModelP"):
            raise ValueError("Scene reach check requires a revolute shoulder-to-hand chain")
        radius += float(np.linalg.norm(model.jointPlacements[joint].translation))
        joint = int(model.parents[joint])
    return radius


def scene_reachability_report(targets, model, semantics, source_contacts, *, source_contact_contract: str, dt: float, min_duration_s: float) -> dict:
    """Certify sustained interaction targets outside the arm envelope at the requested body pose.

    Being inside this envelope is not an IK/collision feasibility certificate.
    Only certain exterior violations may select the existing whole-scene similarity.
    """
    if not targets or not np.isfinite(dt) or dt <= 0.0 or not np.isfinite(min_duration_s) or min_duration_s <= 0.0:
        raise ValueError("Scene reach check requires finite full-sequence targets and timing")
    if source_contact_contract not in SOURCE_CONTACT_CONTRACTS:
        raise ValueError("Scene reach check requires an explicit source contact contract")
    min_frames = max(1, int(np.ceil(min_duration_s / dt - 1e-12)))
    data = model.createData(); pin.framesForwardKinematics(model, data, pin.neutral(model))
    torso_id = model.getFrameId(semantics.require_frame("torso"))
    report = {"contract": REACHABILITY_CONTRACT, "source_contact_contract": source_contact_contract, "frames": len(targets), "dt": float(dt), "min_frames": min_frames, "numerical_tolerance_m": 1e-5, "resize_required": False, "sides": {}}
    for side in ("l", "r"):
        radius = arm_chain_reach_upper_bound(model, semantics, side)
        root = model.getJointId(semantics.require_joint_group(f"{side}_arm")[0])
        if int(model.parents[root]) != int(model.frames[torso_id].parentJoint): raise ValueError("Arm reach root must be directly attached to the tracked torso")
        root_local = data.oMf[torso_id].actInv(data.oMi[root].translation)
        distances = np.asarray([np.linalg.norm(np.asarray(t[f"{side}_wrist_ref"])[:3, 3] - (np.asarray(t["torso_ref"])[:3, 3] + np.asarray(t["torso_ref"])[:3, :3] @ root_local)) for t in targets])
        interaction = np.asarray(source_contacts[side.upper()])
        if interaction.dtype.kind != "b" or interaction.shape != distances.shape or not np.isfinite(distances).all():
            raise ValueError("Scene reach check requires aligned boolean source contact and finite target tracks")
        outside = interaction & (distances > radius + report["numerical_tolerance_m"])
        edges = np.flatnonzero(np.diff(np.r_[False, outside, False].astype(np.int8)))
        intervals = [[int(start), int(end)] for start, end in zip(edges[::2], edges[1::2]) if end - start >= min_frames]
        report["sides"][side] = {"root_joint": model.names[root], "root_local_in_torso": root_local.tolist(), "reach_upper_bound_m": radius, "interaction_frames": int(interaction.sum()), "max_requested_distance_m": float(distances.max()), "max_interaction_excess_m": float(max(0.0, (distances[interaction] - radius).max())) if interaction.any() else 0.0, "intervals": intervals}
        report["resize_required"] |= bool(intervals)
    return report
