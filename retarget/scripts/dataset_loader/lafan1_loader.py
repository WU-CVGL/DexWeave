"""LAFAN1 source-data loading and BVH target construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation as SciRot

from motion.source_motion import continuous_single_toe_heading_rad
from utils.dataset_paths import SOURCE_ROOTS


DEFAULT_LAFAN1_ROOT = str(SOURCE_ROOTS["lafan1"])

LAFAN1_JOINT_NAMES = (
    "Hips",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "LeftToe",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "RightToe",
    "Spine",
    "Spine1",
    "Spine2",
    "Neck",
    "Head",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
)

LAFAN1_PARENTS = np.asarray(
    (
        -1,
        0,
        1,
        2,
        3,
        0,
        5,
        6,
        7,
        0,
        9,
        10,
        11,
        12,
        11,
        14,
        15,
        16,
        11,
        18,
        19,
        20,
    ),
    dtype=np.int64,
)

LAFAN1_ROOT_CHANNELS = (
    "Xposition",
    "Yposition",
    "Zposition",
    "Zrotation",
    "Yrotation",
    "Xrotation",
)
LAFAN1_JOINT_CHANNELS = (
    "Zrotation",
    "Yrotation",
    "Xrotation",
)
LAFAN1_END_SITE_JOINTS = (
    "LeftToe",
    "RightToe",
    "Head",
    "LeftHand",
    "RightHand",
)

BVH_TO_PROJECT_ROTATION = np.asarray(
    (
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
    ),
    dtype=float,
)
BVH_CENTIMETER_TO_METER = 0.01
SOURCE_FOOT_FLOOR_CLEARANCE_M = 0.02


@dataclass(frozen=True)
class Lafan1Bvh:
    path: Path
    frame_time: float
    joint_names: tuple[str, ...]
    parents: np.ndarray
    offsets_cm: np.ndarray
    channels: tuple[tuple[str, ...], ...]
    end_site_offsets_cm: dict[str, np.ndarray]
    local_positions_cm: np.ndarray
    local_rotations: np.ndarray

    @property
    def frame_count(self) -> int:
        return int(self.local_positions_cm.shape[0])


def _parse_sequence_identity(path: Path) -> tuple[str, str, str, int]:
    stem = path.stem
    match = re.fullmatch(r"(?P<take>.+)_subject(?P<subject>[1-5])", stem)
    if match is None:
        raise ValueError(
            "LAFAN1 filename must match <theme><take>_subject<1-5>.bvh, "
            f"got {path.name!r}"
        )
    take = str(match.group("take"))
    theme_match = re.fullmatch(r"(?P<theme>.+?)(?P<number>\d+)", take)
    if theme_match is None:
        raise ValueError(
            f"LAFAN1 take must end in a numeric take number, got {take!r}"
        )
    return (
        stem,
        str(match.group("subject")),
        str(theme_match.group("theme")),
        int(theme_match.group("number")),
    )


def resolve_bvh_path(data_root: str | Path, sequence: str) -> Path:
    sequence_name = str(sequence).strip()
    if not sequence_name or sequence_name.endswith(".bvh"):
        raise ValueError("LAFAN1 --seq must be a non-empty BVH stem without .bvh")
    path = Path(data_root).expanduser().resolve() / "bvh" / f"{sequence_name}.bvh"
    if not path.is_file():
        raise FileNotFoundError(f"LAFAN1 BVH not found: {path}")
    return path


def _rotation_matrix_from_channels(
    channel_names: tuple[str, ...],
    channel_values: np.ndarray,
) -> np.ndarray:
    rotation_channels = tuple(
        name for name in channel_names if name.endswith("rotation")
    )
    if rotation_channels != LAFAN1_JOINT_CHANNELS:
        raise ValueError(
            "LAFAN1 joint rotations must use Zrotation Yrotation Xrotation, "
            f"got {rotation_channels}"
        )
    indices = [channel_names.index(name) for name in rotation_channels]
    angles_deg = np.asarray(channel_values[:, indices], dtype=float)
    return SciRot.from_euler("ZYX", angles_deg, degrees=True).as_matrix()


def read_bvh(path: str | Path) -> Lafan1Bvh:
    bvh_path = Path(path).expanduser().resolve()
    if not bvh_path.is_file():
        raise FileNotFoundError(f"LAFAN1 BVH not found: {bvh_path}")

    lines = bvh_path.read_text(encoding="utf-8").splitlines()
    try:
        motion_line = next(
            idx for idx, line in enumerate(lines)
            if line.strip() == "MOTION"
        )
    except StopIteration as exc:
        raise ValueError(f"LAFAN1 BVH is missing MOTION: {bvh_path}") from exc

    joint_names: list[str] = []
    parents: list[int] = []
    offsets: list[np.ndarray] = []
    channels: list[tuple[str, ...]] = []
    end_site_offsets: dict[str, np.ndarray] = {}
    node_stack: list[tuple[str, int]] = []
    pending_node: tuple[str, int] | None = None

    for line_number, raw_line in enumerate(lines[:motion_line], start=1):
        line = raw_line.strip()
        if not line or line == "HIERARCHY":
            continue
        root_match = re.fullmatch(r"ROOT\s+(\S+)", line)
        joint_match = re.fullmatch(r"JOINT\s+(\S+)", line)
        if root_match is not None or joint_match is not None:
            name = (
                root_match.group(1)
                if root_match is not None
                else joint_match.group(1)
            )
            parent = next(
                (
                    node_idx
                    for node_kind, node_idx in reversed(node_stack)
                    if node_kind == "joint"
                ),
                -1,
            )
            joint_idx = len(joint_names)
            joint_names.append(name)
            parents.append(parent)
            offsets.append(np.full((3,), np.nan, dtype=float))
            channels.append(())
            pending_node = ("joint", joint_idx)
            continue
        if line == "End Site":
            parent = next(
                (
                    node_idx
                    for node_kind, node_idx in reversed(node_stack)
                    if node_kind == "joint"
                ),
                -1,
            )
            if parent < 0:
                raise ValueError(
                    f"End Site has no joint parent at {bvh_path}:{line_number}"
                )
            pending_node = ("end", parent)
            continue
        if line == "{":
            if pending_node is None:
                raise ValueError(
                    f"Unexpected '{{' at {bvh_path}:{line_number}"
                )
            node_stack.append(pending_node)
            pending_node = None
            continue
        if line == "}":
            if not node_stack:
                raise ValueError(
                    f"Unexpected '}}' at {bvh_path}:{line_number}"
                )
            node_stack.pop()
            continue
        offset_match = re.fullmatch(
            r"OFFSET\s+([-+\deE.]+)\s+([-+\deE.]+)\s+([-+\deE.]+)",
            line,
        )
        if offset_match is not None:
            if not node_stack:
                raise ValueError(
                    f"OFFSET has no active node at {bvh_path}:{line_number}"
                )
            value = np.asarray(
                [float(component) for component in offset_match.groups()],
                dtype=float,
            )
            node_kind, node_idx = node_stack[-1]
            if node_kind == "joint":
                offsets[node_idx] = value
            else:
                end_site_offsets[joint_names[node_idx]] = value
            continue
        channel_match = re.fullmatch(r"CHANNELS\s+(\d+)\s+(.+)", line)
        if channel_match is not None:
            if not node_stack or node_stack[-1][0] != "joint":
                raise ValueError(
                    f"CHANNELS has no active joint at {bvh_path}:{line_number}"
                )
            count = int(channel_match.group(1))
            names = tuple(channel_match.group(2).split())
            if len(names) != count:
                raise ValueError(
                    f"CHANNELS count mismatch at {bvh_path}:{line_number}"
                )
            channels[node_stack[-1][1]] = names
            continue
        raise ValueError(
            f"Unsupported BVH hierarchy line at {bvh_path}:{line_number}: {line!r}"
        )

    if node_stack:
        raise ValueError(f"Unclosed BVH hierarchy blocks: {bvh_path}")

    joint_names_tuple = tuple(joint_names)
    parents_array = np.asarray(parents, dtype=np.int64)
    offsets_array = np.asarray(offsets, dtype=float)
    channels_tuple = tuple(channels)
    if joint_names_tuple != LAFAN1_JOINT_NAMES:
        raise ValueError(
            "LAFAN1 joint hierarchy mismatch: "
            f"expected={LAFAN1_JOINT_NAMES}, got={joint_names_tuple}"
        )
    if not np.array_equal(parents_array, LAFAN1_PARENTS):
        raise ValueError(
            "LAFAN1 parent hierarchy mismatch: "
            f"expected={LAFAN1_PARENTS.tolist()}, got={parents_array.tolist()}"
        )
    if channels_tuple[0] != LAFAN1_ROOT_CHANNELS:
        raise ValueError(
            f"LAFAN1 root channels mismatch: {channels_tuple[0]}"
        )
    wrong_joint_channels = [
        joint_names_tuple[idx]
        for idx in range(1, len(joint_names_tuple))
        if channels_tuple[idx] != LAFAN1_JOINT_CHANNELS
    ]
    if wrong_joint_channels:
        raise ValueError(
            f"LAFAN1 joint channels mismatch: {wrong_joint_channels}"
        )
    if not np.all(np.isfinite(offsets_array)):
        raise ValueError(f"LAFAN1 hierarchy contains invalid OFFSET values: {bvh_path}")
    if tuple(end_site_offsets) != LAFAN1_END_SITE_JOINTS:
        raise ValueError(
            "LAFAN1 End Site joints mismatch: "
            f"expected={LAFAN1_END_SITE_JOINTS}, got={tuple(end_site_offsets)}"
        )
    for name, offset in end_site_offsets.items():
        if not np.array_equal(np.asarray(offset, dtype=float), np.zeros(3)):
            raise ValueError(
                f"LAFAN1 {name} End Site OFFSET must be exactly zero, got {offset}"
            )

    motion_header = [
        (idx + 1, lines[idx].strip())
        for idx in range(motion_line + 1, min(motion_line + 4, len(lines)))
        if lines[idx].strip()
    ]
    if len(motion_header) < 2:
        raise ValueError(f"Incomplete LAFAN1 MOTION header: {bvh_path}")
    frames_match = re.fullmatch(r"Frames:\s+(\d+)", motion_header[0][1])
    frame_time_match = re.fullmatch(
        r"Frame Time:\s+([-+\deE.]+)",
        motion_header[1][1],
    )
    if frames_match is None or frame_time_match is None:
        raise ValueError(f"Invalid LAFAN1 MOTION header: {bvh_path}")
    frame_count = int(frames_match.group(1))
    frame_time = float(frame_time_match.group(1))
    if frame_count <= 0 or not np.isfinite(frame_time) or frame_time <= 0.0:
        raise ValueError(
            f"Invalid LAFAN1 frame count/time: frames={frame_count}, dt={frame_time}"
        )

    data_start = motion_header[1][0]
    motion_rows = [
        line.strip()
        for line in lines[data_start:]
        if line.strip()
    ]
    if len(motion_rows) != frame_count:
        raise ValueError(
            "LAFAN1 motion row count mismatch: "
            f"declared={frame_count}, actual={len(motion_rows)}, path={bvh_path}"
        )
    channel_count = sum(len(names) for names in channels_tuple)
    motion = np.empty((frame_count, channel_count), dtype=float)
    for frame_idx, row in enumerate(motion_rows):
        values = np.fromstring(row, sep=" ", dtype=float)
        if values.shape != (channel_count,):
            raise ValueError(
                "LAFAN1 motion channel count mismatch: "
                f"frame={frame_idx}, expected={channel_count}, got={values.size}"
            )
        motion[frame_idx] = values
    if not np.all(np.isfinite(motion)):
        raise ValueError(f"LAFAN1 motion contains non-finite values: {bvh_path}")

    local_positions = np.repeat(
        offsets_array[None, :, :],
        frame_count,
        axis=0,
    )
    local_rotations = np.tile(
        np.eye(3, dtype=float)[None, None, :, :],
        (frame_count, len(joint_names_tuple), 1, 1),
    )
    column = 0
    for joint_idx, joint_channels in enumerate(channels_tuple):
        count = len(joint_channels)
        values = motion[:, column:column + count]
        column += count
        for axis_idx, axis_name in enumerate(
            ("Xposition", "Yposition", "Zposition")
        ):
            if axis_name in joint_channels:
                local_positions[:, joint_idx, axis_idx] = values[
                    :,
                    joint_channels.index(axis_name),
                ]
        local_rotations[:, joint_idx] = _rotation_matrix_from_channels(
            joint_channels,
            values,
        )

    det = np.linalg.det(local_rotations.reshape(-1, 3, 3))
    ortho = np.matmul(
        np.swapaxes(local_rotations, -1, -2),
        local_rotations,
    )
    if (
        not np.allclose(det, 1.0, atol=1e-8, rtol=0.0)
        or not np.allclose(ortho, np.eye(3), atol=1e-8, rtol=0.0)
    ):
        raise ValueError(f"LAFAN1 local rotations are not valid SO(3): {bvh_path}")

    return Lafan1Bvh(
        path=bvh_path,
        frame_time=frame_time,
        joint_names=joint_names_tuple,
        parents=parents_array,
        offsets_cm=offsets_array,
        channels=channels_tuple,
        end_site_offsets_cm={
            name: np.asarray(offset, dtype=float).copy()
            for name, offset in end_site_offsets.items()
        },
        local_positions_cm=local_positions,
        local_rotations=local_rotations,
    )


def forward_kinematics(
    local_positions: np.ndarray,
    local_rotations: np.ndarray,
    parents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(local_positions, dtype=float)
    rotations = np.asarray(local_rotations, dtype=float)
    parent_indices = np.asarray(parents, dtype=np.int64)
    if (
        positions.ndim != 3
        or positions.shape[2] != 3
        or rotations.shape != positions.shape[:2] + (3, 3)
        or parent_indices.shape != (positions.shape[1],)
    ):
        raise ValueError("Invalid local FK array shapes")
    global_positions = np.zeros_like(positions)
    global_rotations = np.zeros_like(rotations)
    global_positions[:, 0] = positions[:, 0]
    global_rotations[:, 0] = rotations[:, 0]
    for joint_idx in range(1, positions.shape[1]):
        parent_idx = int(parent_indices[joint_idx])
        if parent_idx < 0 or parent_idx >= joint_idx:
            raise ValueError(
                f"Invalid parent index for joint {joint_idx}: {parent_idx}"
            )
        global_positions[:, joint_idx] = (
            np.einsum(
                "tij,tj->ti",
                global_rotations[:, parent_idx],
                positions[:, joint_idx],
            )
            + global_positions[:, parent_idx]
        )
        global_rotations[:, joint_idx] = np.einsum(
            "tij,tjk->tik",
            global_rotations[:, parent_idx],
            rotations[:, joint_idx],
        )
    return global_positions, global_rotations


def _pose_sequence(positions: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    pos = np.asarray(positions, dtype=float)
    rot = np.asarray(rotations, dtype=float)
    if rot.shape != pos.shape[:-1] + (3, 3):
        raise ValueError("Pose positions and rotations have incompatible shapes")
    out = np.repeat(
        np.eye(4, dtype=float)[None],
        pos.shape[0],
        axis=0,
    )
    out[:, :3, :3] = rot
    out[:, :3, 3] = pos
    return out


def _initial_heading_contract(
    global_positions_m: np.ndarray,
    joint_index: dict[str, int],
) -> tuple[np.ndarray, float]:
    l_hip = global_positions_m[0, joint_index["LeftUpLeg"]]
    r_hip = global_positions_m[0, joint_index["RightUpLeg"]]
    l_shoulder = global_positions_m[0, joint_index["LeftArm"]]
    r_shoulder = global_positions_m[0, joint_index["RightArm"]]
    hip_side = l_hip - r_hip
    shoulder_side = l_shoulder - r_shoulder
    hip_horizontal_ratio = float(
        np.linalg.norm(hip_side[:2]) / max(np.linalg.norm(hip_side), 1e-12)
    )
    shoulder_horizontal_ratio = float(
        np.linalg.norm(shoulder_side[:2])
        / max(np.linalg.norm(shoulder_side), 1e-12)
    )
    if hip_horizontal_ratio < 0.95 or shoulder_horizontal_ratio < 0.95:
        raise ValueError(
            "LAFAN1 initial body lateral axes must be horizontal: "
            f"hip_ratio={hip_horizontal_ratio:.6f}, "
            f"shoulder_ratio={shoulder_horizontal_ratio:.6f}"
        )
    hip_side_xy = hip_side[:2] / np.linalg.norm(hip_side[:2])
    shoulder_side_xy = shoulder_side[:2] / np.linalg.norm(
        shoulder_side[:2]
    )
    alignment = float(np.dot(hip_side_xy, shoulder_side_xy))
    if alignment < 0.99:
        raise ValueError(
            "LAFAN1 initial hip/shoulder lateral axes disagree: "
            f"dot={alignment:.6f}"
        )
    forward = np.asarray(
        [hip_side_xy[1], -hip_side_xy[0], 0.0],
        dtype=float,
    )
    return forward, float(np.arctan2(forward[1], forward[0]))


def _continuous_foot_heading_from_rigid_rotation(
    foot_rotations: np.ndarray,
    toe_offset: np.ndarray,
) -> np.ndarray:
    rotations = np.asarray(foot_rotations, dtype=float)
    forward_local = np.asarray(toe_offset, dtype=float).reshape(3)
    source_up_local = np.asarray([0.0, 1.0, 0.0], dtype=float)
    forward_local = forward_local - float(np.dot(forward_local, source_up_local)) * source_up_local
    forward_norm = float(np.linalg.norm(forward_local))
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or not np.all(np.isfinite(rotations)) or not np.isfinite(forward_norm) or forward_norm <= 1e-8:
        raise ValueError("LAFAN1 foot heading requires finite rigid rotations and a nonzero toe offset")
    forward_local /= forward_norm
    right_local = np.cross(forward_local, source_up_local)
    right_local /= float(np.linalg.norm(right_local))
    forward_world = np.einsum("tij,j->ti", rotations, forward_local)
    left_world = -np.einsum("tij,j->ti", rotations, right_local)
    nearest_heading = np.column_stack((forward_world[:, 0] + left_world[:, 1], forward_world[:, 1] - left_world[:, 0], np.zeros((rotations.shape[0],), dtype=float)))
    nonunique = np.linalg.norm(nearest_heading[:, :2], axis=1) <= 1e-8
    nearest_heading[nonunique, :2] = forward_world[nonunique, :2]
    return continuous_single_toe_heading_rad(np.zeros_like(nearest_heading), nearest_heading)


def sequence_data_from_bvh(data: Lafan1Bvh) -> dict:
    sequence_name, subject, theme, take_number = _parse_sequence_identity(data.path)
    global_pos_cm, global_rot_bvh = forward_kinematics(
        data.local_positions_cm,
        data.local_rotations,
        data.parents,
    )
    global_pos_m = (
        np.einsum(
            "ij,tkj->tki",
            BVH_TO_PROJECT_ROTATION,
            global_pos_cm,
        )
        * BVH_CENTIMETER_TO_METER
    )
    global_rot = np.einsum(
        "ij,tkjl->tkil",
        BVH_TO_PROJECT_ROTATION,
        global_rot_bvh,
    )
    joint_index = {
        name: idx for idx, name in enumerate(data.joint_names)
    }

    floor_joint_indices = [
        joint_index["LeftFoot"],
        joint_index["LeftToe"],
        joint_index["RightFoot"],
        joint_index["RightToe"],
    ]
    floor_offset = np.asarray(
        [
            0.0,
            0.0,
            SOURCE_FOOT_FLOOR_CLEARANCE_M
            - float(np.min(global_pos_m[:, floor_joint_indices, 2])),
        ],
        dtype=float,
    )
    global_pos_m = global_pos_m + floor_offset[None, None, :]

    def pose(name: str) -> np.ndarray:
        idx = joint_index[name]
        return _pose_sequence(global_pos_m[:, idx], global_rot[:, idx])

    l_foot_heading = _continuous_foot_heading_from_rigid_rotation(
        global_rot[:, joint_index["LeftFoot"]],
        data.offsets_cm[joint_index["LeftToe"]],
    )
    r_foot_heading = _continuous_foot_heading_from_rigid_rotation(
        global_rot[:, joint_index["RightFoot"]],
        data.offsets_cm[joint_index["RightToe"]],
    )
    initial_forward, initial_heading = _initial_heading_contract(
        global_pos_m,
        joint_index,
    )

    out = {
        "dt": float(data.frame_time),
        "fps": float(1.0 / data.frame_time),
        "unit_scale": float(BVH_CENTIMETER_TO_METER),
        "source_unit": "centimeter",
        "project_unit": "meter",
        "source_axis_rotation": BVH_TO_PROJECT_ROTATION.copy(),
        "world_offset": floor_offset.copy(),
        "world_translation_scale_contract": "robot_only_global_anatomical",
        "source_dataset": "LAFAN1",
        "source_seq_name": sequence_name,
        "source_subject": subject,
        "source_theme": theme,
        "source_take_number": int(take_number),
        "source_path": str(data.path),
        "source_frame_count": int(data.frame_count),
        "source_joint_names": np.asarray(data.joint_names, dtype=str),
        "source_parents": data.parents.copy(),
        "source_offsets_m": data.offsets_cm.copy()
        * BVH_CENTIMETER_TO_METER,
        "source_end_site_offsets_m": {
            name: offset.copy() * BVH_CENTIMETER_TO_METER
            for name, offset in data.end_site_offsets_cm.items()
        },
        "initial_heading_forward": initial_forward,
        "initial_heading_rad": float(initial_heading),
        "pelvis_T": pose("Hips"),
        "torso_T": pose("Spine2"),
        "head_T": pose("Head"),
        "l_foot_T": pose("LeftFoot"),
        "r_foot_T": pose("RightFoot"),
        "l_toe_base_T": pose("LeftToe"),
        "r_toe_base_T": pose("RightToe"),
        "l_toe_tip_T": None,
        "r_toe_tip_T": None,
        "l_foot_heading_rad": l_foot_heading,
        "r_foot_heading_rad": r_foot_heading,
        "l_wrist_T": pose("LeftHand"),
        "r_wrist_T": pose("RightHand"),
        "l_shoulder_T": pose("LeftArm"),
        "r_shoulder_T": pose("RightArm"),
        "l_elbow_T": pose("LeftForeArm"),
        "r_elbow_T": pose("RightForeArm"),
        "l_hip_T": pose("LeftUpLeg"),
        "r_hip_T": pose("RightUpLeg"),
        "l_knee_T": pose("LeftLeg"),
        "r_knee_T": pose("RightLeg"),
    }
    assert_macro_only_sequence(out)
    return out


def assert_macro_only_sequence(sequence_data: dict) -> None:
    forbidden = (
        "thumb",
        "index",
        "middle",
        "ring",
        "pinky",
        "finger",
        "chain",
    )
    bad = [
        key
        for key in sequence_data
        if any(token in str(key).lower() for token in forbidden)
    ]
    bad += [
        key
        for key in sequence_data
        if str(key).lower() in ("l_tips", "r_tips")
    ]
    if bad:
        raise ValueError(
            f"LAFAN1 macro-only adapter produced hand target keys: {bad}"
        )


def load_bvh_file(path: str | Path) -> dict:
    return sequence_data_from_bvh(read_bvh(path))


def load_sequence(data_root: str | Path, sequence: str) -> dict:
    return load_bvh_file(resolve_bvh_path(data_root, sequence))


def build_macro_frame(sequence_data: dict, frame_idx: int) -> dict:
    return {
        "frame_index": int(frame_idx),
        "retimed_frame_index": int(frame_idx),
        "Pelvis_p": sequence_data["pelvis_T"][frame_idx, :3, 3],
        "Pelvis_T": sequence_data["pelvis_T"][frame_idx],
        "Torso_p": sequence_data["torso_T"][frame_idx, :3, 3],
        "Torso_T": sequence_data["torso_T"][frame_idx],
        "LeftFoot_p": sequence_data["l_foot_T"][frame_idx, :3, 3],
        "RightFoot_p": sequence_data["r_foot_T"][frame_idx, :3, 3],
        "LeftFoot_T": sequence_data["l_foot_T"][frame_idx],
        "RightFoot_T": sequence_data["r_foot_T"][frame_idx],
        "LeftToeBase_T": sequence_data["l_toe_base_T"][frame_idx],
        "RightToeBase_T": sequence_data["r_toe_base_T"][frame_idx],
        "L_ToeTip_T": None,
        "R_ToeTip_T": None,
        "LeftFootHeading_rad": float(
            sequence_data["l_foot_heading_rad"][frame_idx]
        ),
        "RightFootHeading_rad": float(
            sequence_data["r_foot_heading_rad"][frame_idx]
        ),
        "L_Shoulder_p": sequence_data["l_shoulder_T"][frame_idx, :3, 3],
        "R_Shoulder_p": sequence_data["r_shoulder_T"][frame_idx, :3, 3],
        "L_Elbow_p": sequence_data["l_elbow_T"][frame_idx, :3, 3],
        "R_Elbow_p": sequence_data["r_elbow_T"][frame_idx, :3, 3],
        "LeftHand_p": sequence_data["l_wrist_T"][frame_idx, :3, 3],
        "RightHand_p": sequence_data["r_wrist_T"][frame_idx, :3, 3],
        "LeftHand_T": sequence_data["l_wrist_T"][frame_idx],
        "RightHand_T": sequence_data["r_wrist_T"][frame_idx],
        "L_Hip_p": sequence_data["l_hip_T"][frame_idx, :3, 3],
        "R_Hip_p": sequence_data["r_hip_T"][frame_idx, :3, 3],
        "L_Hip_T": sequence_data["l_hip_T"][frame_idx],
        "R_Hip_T": sequence_data["r_hip_T"][frame_idx],
        "L_Knee_p": sequence_data["l_knee_T"][frame_idx, :3, 3],
        "R_Knee_p": sequence_data["r_knee_T"][frame_idx, :3, 3],
    }
