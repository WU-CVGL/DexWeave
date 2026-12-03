from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import pinocchio as pin


FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
DEFAULT_G1_DEXTEROUS_URDF = str(
    Path(__file__).resolve().parents[3]
    / "assets/robots/g1_inspire_53dof/g1_inspire_53dof_vendor_hand_inertial.urdf"
)


def load_inspire_mimic_rules(urdf_path: str | Path) -> tuple[tuple[str, str, float, float], ...]:
    """Return (dependent, driver, multiplier, offset) for URDF or DFQ couplings."""
    joints = ET.parse(urdf_path).findall("joint")
    rules = []
    for joint in joints:
        mimic = joint.find("mimic")
        if mimic is not None:
            source = mimic.get("joint")
            if not source:
                raise ValueError(f"Mimic joint {joint.get('name')!r} has no source joint")
            rules.append((joint.attrib["name"], source, float(mimic.get("multiplier", "1")), float(mimic.get("offset", "0"))))
    if rules:
        return tuple(rules)

    joint_names = {joint.get("name") for joint in joints}
    couplings = (
        ("thumb_intermediate", "thumb_proximal_pitch", 1.6),
        ("thumb_distal", "thumb_proximal_pitch", 2.4),
        *((f"{finger}_intermediate", f"{finger}_proximal", 1.0) for finger in FINGER_NAMES[1:]),
    )
    for side in ("L", "R"):
        for dependent, driver, multiplier in couplings:
            target, source = f"{side}_{dependent}_joint", f"{side}_{driver}_joint"
            if target in joint_names and source in joint_names:
                rules.append((target, source, multiplier, 0.0))
    return tuple(rules)


def inspire_finger_identity(name: str) -> tuple[str, str] | None:
    """Resolve Inspire link/joint names and the numbered meshes in its URDF."""
    for fragment in reversed(str(name or "").strip().lower().split(":")):
        parts = fragment.rsplit("/", 1)[-1].split(".", 1)[0].split("_")
        if len(parts) >= 2 and parts[0] in {"l", "r"} and parts[1] in FINGER_NAMES:
            return parts[0].upper(), parts[1]
        if len(parts) == 2 and parts[1] in {"l", "r"} and parts[0].startswith("link") and parts[0][4:].isdigit():
            number = int(parts[0][4:])
            if 11 <= number <= 22:
                return parts[1].upper(), "thumb" if number <= 14 else FINGER_NAMES[1 + (number - 15) // 2]
    return None


def dexterous_finger_identity(name: str) -> tuple[str, str] | None:
    """Resolve the supported G1 Inspire finger identity."""
    return inspire_finger_identity(name)


def _validate_inspire_joints(root: ET.Element) -> None:
    body = {f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")}
    for side in ("left", "right"):
        body.update(f"{side}_{part}_joint" for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"))
    fingers = {f"{side}_{finger}_{segment}_joint" for side in ("L", "R") for finger in FINGER_NAMES[1:] for segment in ("proximal", "intermediate")}
    fingers.update(f"{side}_thumb_{segment}_joint" for side in ("L", "R") for segment in ("proximal_yaw", "proximal_pitch", "intermediate", "distal"))
    observed = {str(joint.get("name", "")) for joint in root.findall("joint") if joint.get("type") != "fixed"}
    expected = body | fingers
    if observed != expected:
        raise ValueError(f"Only the complete G1 Inspire 41-DoF joint schema is supported; missing={sorted(expected - observed)}, unexpected={sorted(observed - expected)}")


def _frame_names() -> dict[str, str]:
    frames = {"pelvis": "pelvis", "torso": "torso_link"}
    body = {"foot": "ankle_roll", "shoulder": "shoulder_roll", "elbow": "elbow", "arm_mount": "wrist_yaw", "hip": "hip_pitch", "knee": "knee", "wrist": "wrist_roll"}
    for side, prefix, cap in (("l", "left", "L"), ("r", "right", "R")):
        frames.update({f"{side}_{key}": f"{prefix}_{part}_link" for key, part in body.items()})
        frames.update({f"{side}_hand": f"{cap}_hand_base_link", f"{side}_hand_mount_joint_frame": f"{cap}_hand_base_link", f"{side}_thumb_base": f"{cap}_thumb_proximal_base"})
        for finger in FINGER_NAMES:
            frames[f"{side}_{finger}_tip"] = f"{cap}_{finger}_distal" if finger == "thumb" else f"{cap}_{finger}_intermediate"
            frames[f"{side}_{finger}_j1"] = f"{cap}_thumb_proximal_base" if finger == "thumb" else f"{cap}_{finger}_proximal"
            frames[f"{side}_{finger}_j2"] = f"{cap}_thumb_proximal" if finger == "thumb" else f"{cap}_{finger}_intermediate"
            if finger != "thumb":
                frames[f"{side}_{finger}_knuckle"] = f"{cap}_{finger}_proximal"
        frames[f"{side}_thumb_j3"] = f"{cap}_thumb_intermediate"
    return frames


def _joint_names(root: ET.Element) -> dict[str, str]:
    joints = {f"waist_{axis}": f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")}
    for side, prefix, cap in (("l", "left", "L"), ("r", "right", "R")):
        mounts = [
            joint.attrib["name"]
            for joint in root.findall("joint[@type='fixed']")
            if joint.find(f"parent[@link='{prefix}_wrist_yaw_link']") is not None
            and joint.find(f"child[@link='{cap}_hand_base_link']") is not None
        ]
        if len(mounts) != 1:
            raise ValueError(f"Expected one fixed joint from {prefix}_wrist_yaw_link to {cap}_hand_base_link")
        joints.update({f"{side}_{part}": f"{prefix}_{part}_joint" for part in ("hip_pitch", "hip_roll", "hip_yaw", "ankle_pitch", "ankle_roll", "knee")})
        joints.update({f"{side}_hand_mount_joint": mounts[0], f"{side}_thumb_yaw_driver": f"{cap}_thumb_proximal_yaw_joint", f"{side}_thumb_pitch_driver": f"{cap}_thumb_proximal_pitch_joint"})
        joints.update({f"{side}_{finger}_driver": f"{cap}_{finger}_proximal_joint" for finger in FINGER_NAMES[1:]})
    return joints


def _infer_finger_joint_groups(root: ET.Element, frame_names: dict[str, str]) -> dict[str, tuple[str, ...]]:
    children: dict[str, list[ET.Element]] = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        if parent is not None and parent.get("link"):
            children.setdefault(str(parent.get("link")), []).append(joint)
    result: dict[str, tuple[str, ...]] = {}
    for side in ("l", "r"):
        pending = [frame_names[f"{side}_hand"]]
        visited: set[str] = set()
        joint_names: list[str] = []
        while pending:
            parent_link = pending.pop()
            if parent_link in visited:
                continue
            visited.add(parent_link)
            for joint in children.get(parent_link, ()):
                name = str(joint.get("name", ""))
                if str(joint.get("type", "")).lower() != "fixed" and name:
                    joint_names.append(name)
                child = joint.find("child")
                if child is not None and child.get("link"):
                    pending.append(str(child.get("link")))
        result[f"{side}_fingers"] = tuple(joint_names)
    result["fingers"] = tuple(dict.fromkeys(result["l_fingers"] + result["r_fingers"]))
    return result


@dataclass(frozen=True)
class RobotSemantics:
    urdf_path: str
    robot_key: str
    frame_names: dict[str, str | None]
    joint_names: dict[str, str | None]
    joint_groups: dict[str, tuple[str, ...]]

    def require_frame(self, key: str) -> str:
        name = self.frame_names.get(key, None)
        if name is None:
            raise ValueError(f"Robot semantics: required frame '{key}' is unresolved")
        return name

    def optional_frame(self, key: str) -> str | None:
        return self.frame_names.get(key, None)

    def require_joint(self, key: str) -> str:
        name = self.joint_names.get(key, None)
        if name is None:
            raise ValueError(f"Robot semantics: required joint '{key}' is unresolved")
        return name

    def optional_joint(self, key: str) -> str | None:
        return self.joint_names.get(key, None)

    def require_joint_group(self, key: str) -> tuple[str, ...]:
        names = self.joint_groups.get(key, None)
        if not names:
            raise ValueError(f"Robot semantics: required joint group '{key}' is unresolved")
        return names

    def optional_joint_group(self, key: str) -> tuple[str, ...]:
        return self.joint_groups.get(key, tuple())

    def contact_target_link_names(self, side: str) -> tuple[str, ...]:
        return tuple(self.require_frame(f"{side}_{key}") for key in ("thumb_j1", "thumb_j3", "index_j2", "middle_j2", "ring_j2", "pinky_j2"))


def _joint_path_from_root(model: pin.Model, joint_id: int) -> list[int]:
    out: list[int] = []
    jid = int(joint_id)
    while jid > 0:
        out.append(jid)
        jid = int(model.parents[jid])
    return list(reversed(out))


def _infer_arm_joint_groups(model: pin.Model, frame_names: dict[str, str]) -> dict[str, tuple[str, ...]]:
    groups = {}
    torso_joint = int(model.frames[model.getFrameId(frame_names["torso"])].parentJoint)
    for side in ("l", "r"):
        hand_joint = int(model.frames[model.getFrameId(frame_names[f"{side}_hand"])].parentJoint)
        chain = _joint_path_from_root(model, hand_joint)
        chain = chain[chain.index(torso_joint) + 1:]
        elbow_joint = int(model.frames[model.getFrameId(frame_names[f"{side}_elbow"])].parentJoint)
        wrist_joint = int(model.frames[model.getFrameId(frame_names[f"{side}_wrist"])].parentJoint)
        elbow_split, wrist_split = chain.index(elbow_joint), chain.index(wrist_joint)
        if (elbow_split, wrist_split, len(chain)) != (3, 4, 7):
            raise ValueError(f"G1 Inspire {side}-arm must contain 3 shoulder, 1 elbow and 3 wrist joints")
        for name, joint_ids in (("arm", chain), ("arm_shoulder", chain[:elbow_split]), ("arm_elbow", chain[elbow_split:wrist_split]), ("arm_wrist", chain[wrist_split:])):
            groups[f"{side}_{name}"] = tuple(str(model.names[joint_id]) for joint_id in joint_ids)
    return groups


def detect_robot_key(urdf_path: str, model: pin.Model | None = None) -> str:
    _validate_inspire_joints(ET.parse(urdf_path).getroot())
    return "g1"


def load_robot_semantics(urdf_path: str, model: pin.Model | None = None) -> RobotSemantics:
    root = ET.parse(urdf_path).getroot()
    _validate_inspire_joints(root)
    if model is None:
        model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())
    frame_names, joint_names = _frame_names(), _joint_names(root)
    for key, name in frame_names.items():
        if model.getFrameId(name) == model.nframes:
            raise ValueError(f"Robot semantics: required G1 Inspire frame {key!r} is missing: {name}")
    urdf_joint_names = {joint.get("name", "") for joint in root.findall("joint")}
    for key, name in joint_names.items():
        if name not in urdf_joint_names:
            raise ValueError(f"Robot semantics: required G1 Inspire joint {key!r} is missing: {name}")
    joint_groups = _infer_arm_joint_groups(model, frame_names)
    joint_groups.update(_infer_finger_joint_groups(root, frame_names))
    return RobotSemantics(urdf_path=urdf_path, robot_key="g1", frame_names=frame_names, joint_names=joint_names, joint_groups=joint_groups)
