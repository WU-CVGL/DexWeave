import copy

import numpy as np


SOURCE_SOLE_STICK_SCHEDULE_CONTRACT = "foot_state_utils.sole_stick_episode_v2"
SOURCE_FOOT_STATE_CONTRACT = "foot_state_utils.raw_source_foot_trajectory_v1"
TARGET_SUPPORT_FLOOR_CONTRACT = "foot_state_utils.source_episode_target_plane_v1"


_SOURCE_FOOT_STATE_POSE_TRACKS = (
    "pelvis_T",
    "torso_T",
    "l_knee_T",
    "r_knee_T",
    "l_foot_T",
    "r_foot_T",
    "l_toe_base_T",
    "r_toe_base_T",
)


_ELEVATED_SUPPORT_MIN_HEIGHT = 0.120
_ELEVATED_SUPPORT_SURFACE_BAND = 0.040
_ELEVATED_SUPPORT_BELOW_TOL = 0.012
_ELEVATED_SUPPORT_BELOW_BAND = 0.012
_ELEVATED_SUPPORT_ENTRY_LOOKBACK_S = 0.30
_ELEVATED_SUPPORT_ENTRY_CLEARANCE_M = 0.025
_ELEVATED_SUPPORT_ENTRY_DESCENT_SPEED_MPS = 0.05
_ELEVATED_SUPPORT_EXIT_BELOW_TOL_M = 0.025
_ELEVATED_SUPPORT_EDGE_DEPARTURE_M = 0.05

_SHANK_ROBUST_WINDOW_S = 0.20
_SHANK_MIN_PERSISTENCE_S = 0.12
_SOLE_STICK_MIN_PERSISTENCE_S = 0.12
_SHANK_RHO_ENTER = 0.30
_SHANK_RHO_HOLD = 0.35
_SHANK_ETA_ENTER = 0.33
_SHANK_ETA_HOLD = 0.37
_SHANK_NORMAL_SPEED_ENTER = 0.15
_SHANK_NORMAL_SPEED_HOLD = 0.25
_SHANK_TANGENT_SPEED_ENTER = 0.15
_SHANK_TANGENT_SPEED_HOLD = 0.25
_SHANK_ANGULAR_SPEED_ENTER = 0.50
_SHANK_ANGULAR_SPEED_HOLD = 0.80
_SUPPORT_RELEASE_THRESHOLD = 0.25
FOOT_SUPPORT_CORRECTION_SPEED_MPS = 0.15
FOOT_SUPPORT_CORRECTION_YAW_RATE_RAD_S = np.deg2rad(30.0)
FOOT_STATIONARY_XY_NUMERICAL_TOLERANCE_M = 1e-4
FOOT_STATIONARY_XY_COMPARISON_EPSILON_M = 1e-7

# These rates preserve the existing state response on the canonical 50 Hz
# optimization grid while making every temporal threshold explicit in SI units.
_FLOOR_STABLE_XY_SPEED_MPS = 1.00
_FLOOR_STABLE_Z_SPEED_MPS = 0.25
_SUPPORT_SURFACE_XY_SPEED_MPS = 0.50
_SUPPORT_SURFACE_Z_SPEED_MPS = 0.30
_SUPPORT_SURFACE_YAW_SPEED_RAD_S = np.deg2rad(100.0)
_STABLE_CONTACT_XY_SPEED_MPS = 0.30
_STABLE_CONTACT_Z_SPEED_MPS = 0.25
_STABLE_CONTACT_YAW_SPEED_RAD_S = np.deg2rad(100.0)
_MOTION_XY_SPEED_MPS = 1.75
_MOTION_Z_SPEED_MPS = 1.00
_MOTION_YAW_SPEED_RAD_S = np.deg2rad(400.0)
_STILL_XY_SPEED_MPS = 1.00
_STILL_Z_SPEED_MPS = 1.00
_STILL_YAW_SPEED_RAD_S = np.deg2rad(300.0)
_LANDING_DESCENT_SPEED_MPS = 0.50
_LIFTOFF_ASCENT_SPEED_MPS = 0.60
_LANDING_XY_SPEED_MPS = 2.75
_PROGRESS_SPEED_MPS = 1.50
_HEADING_CHANGE_SPEED_RAD_S = np.deg2rad(350.0)


def _wrap_to_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(float(angle)), np.cos(float(angle))))


def _yaw_from_T(T: np.ndarray) -> float:
    R = np.asarray(T[:3, :3], dtype=float)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _safe_pose(targets: dict, *keys: str) -> np.ndarray:
    for key in keys:
        value = targets.get(key, None)
        if value is not None:
            arr = np.asarray(value, dtype=float)
            if arr.shape == (4, 4):
                return arr
    return np.eye(4, dtype=float)


def extract_source_foot_trajectory(sequence_data: dict) -> dict:
    """Copy the method-independent source tracks used to infer foot state."""
    if not isinstance(sequence_data, dict):
        raise TypeError("Source foot trajectory must be provided as sequence data")
    missing = [key for key in _SOURCE_FOOT_STATE_POSE_TRACKS if sequence_data.get(key, None) is None]
    if missing:
        raise KeyError(f"Source foot trajectory is missing required pose tracks: {missing}")
    tracks = {key: np.asarray(sequence_data[key], dtype=float).copy() for key in _SOURCE_FOOT_STATE_POSE_TRACKS}
    frame_counts = {int(value.shape[0]) for value in tracks.values() if value.ndim == 3 and value.shape[1:] == (4, 4)}
    invalid = [key for key, value in tracks.items() if value.ndim != 3 or value.shape[1:] != (4, 4) or not np.all(np.isfinite(value))]
    if invalid or len(frame_counts) != 1 or next(iter(frame_counts), 0) <= 0:
        raise ValueError(f"Source foot trajectory pose tracks must be finite aligned (T,4,4) arrays; invalid={invalid}, frame_counts={sorted(frame_counts)}")
    dt = float(sequence_data.get("dt", 0.0))
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("Source foot trajectory requires a positive finite dt")
    source_dataset_raw = np.asarray(sequence_data.get("source_dataset", ""), dtype=object).reshape(-1)
    source_dataset = str(source_dataset_raw[0]).strip().upper() if source_dataset_raw.size else ""
    if not source_dataset:
        raise ValueError("Source foot trajectory requires source_dataset")
    return {**tracks, "dt": dt, "source_dataset": source_dataset, "source_foot_state_contract": SOURCE_FOOT_STATE_CONTRACT}


def build_source_foot_state_targets(sequence_data: dict) -> list[dict]:
    """Infer the authoritative foot state directly from source toe/ankle motion."""
    source = extract_source_foot_trajectory(sequence_data)
    frame_count = int(np.asarray(source["pelvis_T"]).shape[0])
    targets = []
    for frame_index in range(frame_count):
        frame = {"source_dataset": source["source_dataset"], "source_foot_state_contract": SOURCE_FOOT_STATE_CONTRACT, "pelvis_gt": np.asarray(source["pelvis_T"][frame_index], dtype=float).copy(), "torso_gt": np.asarray(source["torso_T"][frame_index], dtype=float).copy()}
        for side in ("l", "r"):
            foot_pose = np.asarray(source[f"{side}_foot_T"][frame_index], dtype=float).copy()
            toe_pose = np.asarray(source[f"{side}_toe_base_T"][frame_index], dtype=float)
            contact_pose = foot_pose.copy()
            contact_pose[:3, 3] = toe_pose[:3, 3]
            frame[f"{side}_foot_contact_gt"] = contact_pose
            frame[f"{side}_foot_gt"] = foot_pose
            frame[f"{side}_knee_data_observation"] = np.asarray(source[f"{side}_knee_T"][frame_index, :3, 3], dtype=float).copy()
            frame[f"{side}_foot_data_observation"] = np.asarray(foot_pose[:3, 3], dtype=float).copy()
        targets.append(frame)
    annotate_targets_with_foot_states(targets, dt=float(source["dt"]), stabilize_contact_targets=False)
    return map_source_support_floors_to_target(targets, target_foot_floor_z=float(targets[0]["foot_floor_z"]), vertical_scale=1.0)


def map_source_support_floors_to_target(source_state_targets: list[dict], *, target_foot_floor_z: float, vertical_scale: float) -> list[dict]:
    """Map authoritative source support episodes into one target world-Z coordinate."""
    if not source_state_targets:
        raise ValueError("Support-floor mapping requires a non-empty source foot-state trajectory")
    target_floor = float(target_foot_floor_z)
    scale = float(vertical_scale)
    if not np.isfinite(target_floor) or not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Support-floor mapping requires a finite target floor and positive vertical scale")
    source_floors = np.asarray([target["foot_floor_z"] for target in source_state_targets], dtype=float)
    if not np.all(np.isfinite(source_floors)) or float(np.ptp(source_floors)) > 1e-9:
        raise ValueError("Source foot-state trajectory must have one finite global floor")
    source_floor = float(source_floors[0])
    mapped_targets = copy.deepcopy(source_state_targets)
    for mapped_target in mapped_targets:
        if str(mapped_target.get("source_foot_state_contract", "")) != SOURCE_FOOT_STATE_CONTRACT:
            raise ValueError("Source foot-state target contract is missing or invalid")
        mapped_target["target_foot_floor_z"] = target_floor
        mapped_target["target_support_floor_contract"] = TARGET_SUPPORT_FLOOR_CONTRACT
        for side in ("l", "r"):
            source_support_floor = float(mapped_target[f"{side}_foot_state"]["support_floor_z"])
            if not np.isfinite(source_support_floor):
                raise ValueError(f"Source {side}-foot support floor must be finite")
            mapped_target[f"{side}_target_support_floor_z"] = target_floor + scale * (source_support_floor - source_floor)
    return mapped_targets


def apply_source_foot_state_semantics(targets_seq: list[dict], source_state_targets: list[dict], source_indices: np.ndarray) -> list[dict]:
    """Copy authoritative source contact semantics without deriving them from scaled target geometry."""
    indices = np.asarray(source_indices, dtype=int).reshape(-1)
    if indices.shape != (len(targets_seq),) or np.any(indices < 0) or np.any(indices >= len(source_state_targets)):
        raise ValueError("Source foot-state indices must map every target to one source-state frame")
    geometry_keys = ("target_delta_pos", "target_delta_yaw", "tracking_point_xy_speed")
    aggregate_keys = ("double_support_w", "support_owner", "support_phase")
    for target, source_index in zip(targets_seq, indices):
        source_target = source_state_targets[int(source_index)]
        if str(source_target.get("source_foot_state_contract", "")) != SOURCE_FOOT_STATE_CONTRACT:
            raise ValueError("Source foot-state target contract is missing or invalid")
        source_floor_z = float(source_target["foot_floor_z"])
        if str(source_target.get("target_support_floor_contract", "")) != TARGET_SUPPORT_FLOOR_CONTRACT:
            raise ValueError("Mapped target support-floor contract is missing or invalid")
        target_floor_z = float(source_target["target_foot_floor_z"])
        if not np.isfinite(target_floor_z):
            raise ValueError("Mapped target global foot floor must be finite")
        for side in ("l", "r"):
            target_state = dict(target.get(f"{side}_foot_state", {}))
            source_state = copy.deepcopy(source_target[f"{side}_foot_state"])
            missing_geometry = [key for key in geometry_keys if key not in target_state]
            if missing_geometry:
                raise KeyError(f"Target-derived {side}-foot geometry state is incomplete: {missing_geometry}")
            source_support_floor_z = float(source_state["support_floor_z"])
            target_support_floor_z = float(source_target[f"{side}_target_support_floor_z"])
            if not np.isfinite(target_support_floor_z):
                raise ValueError(f"Mapped target {side}-foot support floor must be finite")
            source_state.update({key: copy.deepcopy(target_state[key]) for key in geometry_keys})
            source_state["source_support_floor_z"] = source_support_floor_z
            source_state["support_floor_z"] = target_support_floor_z
            target[f"{side}_foot_state"] = source_state
        for key in aggregate_keys:
            target[key] = copy.deepcopy(source_target[key])
        target["source_foot_floor_z"] = source_floor_z
        target["foot_floor_z"] = target_floor_z
        target["source_foot_state_contract"] = SOURCE_FOOT_STATE_CONTRACT
    return targets_seq


def foot_xy_lock_requested(targets: dict, side: str) -> bool:
    """Return the single authoritative Stage12 stationary-foot lock request."""
    side_key = str(side).strip().lower()
    if side_key not in ("l", "r"):
        raise ValueError(f"Unsupported foot side: {side!r}")
    state = dict(targets.get(f"{side_key}_foot_state", {}))
    return bool(state.get("sole_stick", False))


def sole_stick_episode_schedule(targets_seq: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Serialize the authoritative source-derived stationary-foot episodes."""
    frame_count = len(targets_seq)
    if frame_count <= 0:
        raise ValueError("Sole-stick schedule requires at least one target frame")
    active_by_side = {}
    episode_by_side = {}
    for side in ("l", "r"):
        active = np.zeros((frame_count,), dtype=bool)
        for frame_index, targets in enumerate(targets_seq):
            state = targets.get(f"{side}_foot_state")
            if not isinstance(state, dict) or "sole_stick" not in state:
                raise KeyError(f"Target frame {frame_index} is missing {side}_foot_state.sole_stick")
            active[frame_index] = bool(state["sole_stick"])
        episode = np.full((frame_count,), -1, dtype=np.int64)
        episode_id = -1
        for frame_index in np.flatnonzero(active):
            if frame_index == 0 or not active[frame_index - 1]:
                episode_id += 1
            episode[frame_index] = episode_id
        active_by_side[side] = active
        episode_by_side[side] = episode
    return active_by_side["l"], active_by_side["r"], episode_by_side["l"], episode_by_side["r"]


def validate_sole_stick_episode_tracks(active, episode, frame_count: int, *, side: str) -> tuple[np.ndarray, np.ndarray]:
    active_raw = np.asarray(active)
    episode_raw = np.asarray(episode)
    if active_raw.dtype.kind != "b" or episode_raw.dtype.kind not in "iu":
        raise ValueError(f"{side}-foot sole-stick active/episode tracks must use bool/integer dtypes")
    active_arr = np.asarray(active_raw, dtype=bool).reshape(-1)
    episode_arr = np.asarray(episode_raw, dtype=np.int64).reshape(-1)
    expected_count = int(frame_count)
    if active_arr.shape != (expected_count,) or episode_arr.shape != (expected_count,):
        raise ValueError(f"{side}-foot sole-stick tracks must have shape {(expected_count,)}, got {active_arr.shape} and {episode_arr.shape}")
    expected_episode = np.full((expected_count,), -1, dtype=np.int64)
    episode_id = -1
    for frame_index in np.flatnonzero(active_arr):
        if frame_index == 0 or not active_arr[frame_index - 1]:
            episode_id += 1
        expected_episode[frame_index] = episode_id
    if not np.array_equal(episode_arr, expected_episode):
        raise ValueError(f"{side}-foot sole-stick episode ids are not the contiguous episodes implied by the active track")
    return active_arr.copy(), episode_arr.copy()


def sole_stick_schedule_payload(targets_seq: list[dict]) -> dict[str, np.ndarray]:
    invalid_contract_frames = [frame_index for frame_index, targets in enumerate(targets_seq) if str(targets.get("source_foot_state_contract", "")) != SOURCE_FOOT_STATE_CONTRACT]
    if invalid_contract_frames:
        raise ValueError(f"Sole-stick schedule must come from raw source foot trajectories; invalid frames={invalid_contract_frames[:8]}")
    l_active, r_active, l_episode, r_episode = sole_stick_episode_schedule(targets_seq)
    return {
        "source_foot_state_contract": np.asarray(SOURCE_FOOT_STATE_CONTRACT),
        "source_foot_sole_stick_contract": np.asarray(SOURCE_SOLE_STICK_SCHEDULE_CONTRACT),
        "source_l_foot_sole_stick_active": l_active,
        "source_r_foot_sole_stick_active": r_active,
        "source_l_foot_sole_stick_episode_id": l_episode,
        "source_r_foot_sole_stick_episode_id": r_episode,
    }


def transport_contact_points_from_episode_anchor(
    anchor_points_world: np.ndarray,
    anchor_target_pose: np.ndarray,
    current_target_pose: np.ndarray,
) -> np.ndarray:
    """Transport acquired robot contact points by the dataset target motion."""
    points = np.asarray(anchor_points_world, dtype=float).reshape(-1, 3)
    target_anchor = np.asarray(anchor_target_pose, dtype=float).reshape(4, 4)
    target_current = np.asarray(current_target_pose, dtype=float).reshape(4, 4)
    if not (
        np.all(np.isfinite(points))
        and np.all(np.isfinite(target_anchor))
        and np.all(np.isfinite(target_current))
    ):
        raise ValueError("Stationary-foot episode anchors must be finite")
    relative_rotation = np.asarray(target_current[:3, :3], dtype=float) @ np.asarray(target_anchor[:3, :3], dtype=float).T
    return np.asarray(target_current[:3, 3], dtype=float) + (relative_rotation @ (points - np.asarray(target_anchor[:3, 3], dtype=float)).T).T


def _pose_positions_and_yaw(poses: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n = len(poses)
    pos = np.zeros((n, 3), dtype=float)
    yaw = np.zeros((n,), dtype=float)
    for idx, pose in enumerate(poses):
        pos[idx] = np.asarray(pose[:3, 3], dtype=float)
        yaw[idx] = _yaw_from_T(pose)
    return pos, yaw


def _causal_smooth(raw: np.ndarray, rise: float, fall: float) -> np.ndarray:
    out = np.asarray(raw, dtype=float).copy()
    if out.size <= 1:
        return out
    for idx in range(1, out.size):
        prev = float(out[idx - 1])
        cur = float(raw[idx])
        alpha = float(rise if cur >= prev else fall)
        out[idx] = float(prev + alpha * (cur - prev))
    return np.clip(out, 0.0, 1.0)


def _build_settle_weight(support_w: np.ndarray, motion_w: np.ndarray) -> np.ndarray:
    support_w = np.asarray(support_w, dtype=float)
    motion_w = np.asarray(motion_w, dtype=float)
    settle_w = np.zeros_like(support_w)
    if support_w.size == 0:
        return settle_w
    settle_w[0] = float(np.clip(support_w[0] * (1.0 - motion_w[0]), 0.0, 1.0))
    for idx in range(1, support_w.size):
        if motion_w[idx] > 0.55 or support_w[idx] < 0.20:
            settle_w[idx] = 0.0
            continue
        target = float(np.clip(support_w[idx] * (1.0 - motion_w[idx]), 0.0, 1.0))
        if support_w[idx] > support_w[idx - 1]:
            settle_w[idx] = float(np.clip(settle_w[idx - 1] + 0.55 * (target - settle_w[idx - 1]), 0.0, 1.0))
        else:
            settle_w[idx] = float(np.clip(0.82 * settle_w[idx - 1] + 0.18 * target, 0.0, 1.0))
    return settle_w


def _build_landing_pose_weight(
    landing_w: np.ndarray,
    dt: float,
) -> np.ndarray:
    landing_w = np.asarray(landing_w, dtype=float)
    landing_event_w = np.clip(landing_w / 0.35, 0.0, 1.0)
    landing_event_w = landing_event_w * landing_event_w * (3.0 - 2.0 * landing_event_w)
    touch_w = np.clip(landing_event_w, 0.0, 1.0)
    pose_w = touch_w.copy()
    if pose_w.size <= 1:
        return pose_w
    decay = float(np.exp(-max(float(dt), 1e-6) / 0.36))
    for idx in range(pose_w.size - 2, -1, -1):
        pose_w[idx] = max(float(touch_w[idx]), decay * float(pose_w[idx + 1]))
    for idx in range(1, pose_w.size):
        pose_w[idx] = max(float(pose_w[idx]), decay * float(pose_w[idx - 1]))
    return np.clip(pose_w, 0.0, 1.0)


def _smoothstep01(x: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return arr * arr * (3.0 - 2.0 * arr)


def _copy_state_arrays(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: np.asarray(value, dtype=float).copy() for key, value in state.items()}


def _duration_frames(duration_s: float, dt: float) -> int:
    dt_value = float(dt)
    if not np.isfinite(dt_value) or dt_value <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    return max(1, int(np.ceil(float(duration_s) / dt_value)))


def _minimum_true_run_mask(values: np.ndarray, min_frames: int) -> np.ndarray:
    mask = np.asarray(values, dtype=bool).reshape(-1)
    out = np.zeros_like(mask)
    start = None
    for idx in range(mask.size + 1):
        active = bool(mask[idx]) if idx < mask.size else False
        if active and start is None:
            start = idx
        elif not active and start is not None:
            if idx - start >= int(min_frames):
                out[start:idx] = True
            start = None
    return out


def _rolling_median(values: np.ndarray, window_frames: int) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0 or int(window_frames) <= 1:
        return values.copy()
    width = max(1, int(window_frames))
    left = (width - 1) // 2
    right = width - left
    out = np.empty_like(values)
    for idx in range(values.size):
        start = max(0, idx - left)
        end = min(values.size, idx + right)
        out[idx] = float(np.median(values[start:end]))
    return out


def _persistent_hysteresis(
    enter: np.ndarray,
    hold: np.ndarray,
    min_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build full-history episodes from persistent enter/hold evidence."""
    enter_arr = np.asarray(enter, dtype=bool).reshape(-1)
    hold_arr = np.asarray(hold, dtype=bool).reshape(-1)
    if enter_arr.shape != hold_arr.shape:
        raise ValueError("enter and hold must have the same shape")
    n = int(enter_arr.size)
    active = np.zeros((n,), dtype=bool)
    episode_ids = np.full((n,), -1, dtype=int)
    if n == 0:
        return active, episode_ids

    persistence = max(1, int(min_frames))
    is_active = False
    enter_count = 0
    exit_count = 0
    episode_id = -1
    for idx in range(n):
        if not is_active:
            enter_count = enter_count + 1 if bool(enter_arr[idx]) else 0
            if enter_count < persistence:
                continue
            is_active = True
            episode_id += 1
            start = idx - enter_count + 1
            active[start:idx + 1] = True
            episode_ids[start:idx + 1] = episode_id
            exit_count = 0
            continue

        active[idx] = True
        episode_ids[idx] = episode_id
        exit_count = exit_count + 1 if not bool(hold_arr[idx]) else 0
        if exit_count < persistence:
            continue
        exit_start = idx - exit_count + 1
        active[exit_start:idx + 1] = False
        episode_ids[exit_start:idx + 1] = -1
        is_active = False
        enter_count = 0
        exit_count = 0
    return active, episode_ids


def _safe_point_track(targets_seq: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    points = np.full((len(targets_seq), 3), np.nan, dtype=float)
    valid = np.zeros((len(targets_seq),), dtype=bool)
    for idx, targets in enumerate(targets_seq):
        value = targets.get(key, None)
        if value is None:
            continue
        arr = np.asarray(value, dtype=float)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            continue
        points[idx] = arr
        valid[idx] = True
    return points, valid


def _shank_source_state(
    targets_seq: list[dict],
    side: str,
    floor_z: float,
    dt: float,
) -> dict[str, np.ndarray]:
    """Infer source-side near-ground and stick episodes for one shank.

    This is only a data hint.  It does not select robot contact samples or
    assert that either end of the robot shank is touching the floor.
    """
    n = len(targets_seq)
    empty = {
        "near_ground_w": np.zeros((n,), dtype=float),
        "stick_w": np.zeros((n,), dtype=float),
        "episode_id": np.full((n,), -1, dtype=int),
    }
    if n == 0 or not np.isfinite(float(floor_z)):
        return empty

    knee, knee_valid = _safe_point_track(targets_seq, f"{side}_knee_data_observation")
    foot, foot_valid = _safe_point_track(targets_seq, f"{side}_foot_data_observation")
    segment = foot - knee
    length = np.linalg.norm(segment, axis=1)
    valid = knee_valid & foot_valid & np.isfinite(length) & (length > 1e-6)
    if not np.any(valid):
        return empty

    direction = np.zeros_like(segment)
    direction[valid] = segment[valid] / length[valid, None]
    midpoint = 0.5 * (knee + foot)
    rho = np.full((n,), np.inf, dtype=float)
    eta = np.full((n,), np.inf, dtype=float)
    rho[valid] = np.abs(segment[valid, 2]) / length[valid]
    eta[valid] = (midpoint[valid, 2] - float(floor_z)) / length[valid]

    tangent_speed = np.full((n,), np.inf, dtype=float)
    normal_speed = np.full((n,), np.inf, dtype=float)
    angular_speed = np.full((n,), np.inf, dtype=float)
    if valid[0]:
        tangent_speed[0] = 0.0
        normal_speed[0] = 0.0
        angular_speed[0] = 0.0
    for idx in range(1, n):
        if not (valid[idx - 1] and valid[idx]):
            continue
        scale = max(0.5 * float(length[idx - 1] + length[idx]), 1e-6)
        delta = midpoint[idx] - midpoint[idx - 1]
        tangent_speed[idx] = float(np.linalg.norm(delta[:2]) / (float(dt) * scale))
        normal_speed[idx] = float(abs(delta[2]) / (float(dt) * scale))
        cosine = float(np.clip(np.dot(direction[idx - 1], direction[idx]), -1.0, 1.0))
        angular_speed[idx] = float(np.arccos(cosine) / float(dt))

    robust_frames = _duration_frames(_SHANK_ROBUST_WINDOW_S, dt)
    tangent_speed = _rolling_median(tangent_speed, robust_frames)
    normal_speed = _rolling_median(normal_speed, robust_frames)
    angular_speed = _rolling_median(angular_speed, robust_frames)

    near_enter = (
        valid
        & (rho <= _SHANK_RHO_ENTER)
        & (eta <= _SHANK_ETA_ENTER)
        & (normal_speed <= _SHANK_NORMAL_SPEED_ENTER)
    )
    near_hold = (
        valid
        & (rho <= _SHANK_RHO_HOLD)
        & (eta <= _SHANK_ETA_HOLD)
        & (normal_speed <= _SHANK_NORMAL_SPEED_HOLD)
    )
    persistence_frames = _duration_frames(_SHANK_MIN_PERSISTENCE_S, dt)
    near_active, episode_ids = _persistent_hysteresis(
        near_enter,
        near_hold,
        persistence_frames,
    )

    stick_enter = (
        near_active
        & (tangent_speed <= _SHANK_TANGENT_SPEED_ENTER)
        & (angular_speed <= _SHANK_ANGULAR_SPEED_ENTER)
    )
    stick_hold = (
        near_active
        & (tangent_speed <= _SHANK_TANGENT_SPEED_HOLD)
        & (angular_speed <= _SHANK_ANGULAR_SPEED_HOLD)
    )
    stick_active, _ = _persistent_hysteresis(
        stick_enter,
        stick_hold,
        persistence_frames,
    )
    stick_active &= near_active
    return {
        "near_ground_w": near_active.astype(float),
        "stick_w": stick_active.astype(float),
        "episode_id": episode_ids,
    }


def _soft_stabilize_support_contact_poses(
    poses: list[np.ndarray],
    state: dict[str, np.ndarray],
    dt: float,
    disable_mask: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Hold support anchors and return to source motion without a release jump."""
    if not poses:
        return []
    pos = np.zeros((len(poses), 3), dtype=float)
    yaw = np.zeros((len(poses),), dtype=float)
    for idx, pose in enumerate(poses):
        arr = np.asarray(pose, dtype=float).reshape(4, 4)
        pos[idx] = arr[:3, 3]
        yaw[idx] = _yaw_from_T(arr)
    yaw = np.unwrap(yaw)
    delta_pos = np.zeros_like(pos)
    delta_yaw = np.zeros((len(poses),), dtype=float)
    if len(poses) > 1:
        delta_pos[1:] = pos[1:] - pos[:-1]
        delta_yaw[1:] = yaw[1:] - yaw[:-1]

    support_w = np.asarray(state.get("support_w", np.zeros(len(poses))), dtype=float).reshape(-1)
    settle_w = np.asarray(state.get("settle_w", np.zeros(len(poses))), dtype=float).reshape(-1)
    stance_w = np.asarray(state.get("stance_w", np.zeros(len(poses))), dtype=float).reshape(-1)
    motion_w = np.asarray(state.get("motion_w", np.zeros(len(poses))), dtype=float).reshape(-1)
    swing_w = np.asarray(state.get("swing_w", np.zeros(len(poses))), dtype=float).reshape(-1)
    liftoff_w = np.asarray(state.get("liftoff_w", np.zeros(len(poses))), dtype=float).reshape(-1)
    landing_w = np.asarray(state.get("landing_w", np.zeros(len(poses))), dtype=float).reshape(-1)
    landing_pose_w = np.asarray(state.get("landing_pose_w", landing_w), dtype=float).reshape(-1)
    contact_w = np.asarray(state.get("contact_w", np.zeros(len(poses))), dtype=float).reshape(-1)
    stationary_support = np.asarray(state.get("stationary_support", np.ones(len(poses), dtype=bool)), dtype=bool).reshape(-1)
    if not all(arr.shape[0] == len(poses) for arr in (
        support_w,
        settle_w,
        stance_w,
        motion_w,
        swing_w,
        liftoff_w,
        landing_w,
        landing_pose_w,
        contact_w,
        stationary_support,
    )):
        return [np.asarray(pose, dtype=float).copy() for pose in poses]
    if disable_mask is None:
        disabled = np.zeros((len(poses),), dtype=bool)
    else:
        disabled = np.asarray(disable_mask, dtype=bool).reshape(-1)
        if disabled.shape[0] != len(poses):
            raise ValueError("disable_mask must match the pose sequence length")

    release_raw = np.clip(np.maximum.reduce([motion_w, swing_w, liftoff_w]), 0.0, 1.0)
    release_strength = release_raw * release_raw * release_raw
    contact_support = contact_w * (1.0 - release_strength)
    support_strength = np.maximum.reduce([support_w, settle_w, stance_w, contact_support])

    out: list[np.ndarray] = []
    ref_xy = pos[0, :2].copy()
    ref_yaw = float(yaw[0])
    output_xy = ref_xy.copy()
    output_yaw = ref_yaw
    active = False
    release_threshold = _SUPPORT_RELEASE_THRESHOLD
    frame_dt = float(dt)
    if not np.isfinite(frame_dt) or frame_dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    for idx, pose in enumerate(poses):
        if bool(disabled[idx]):
            active = False
            ref_xy = pos[idx, :2].copy()
            ref_yaw = float(yaw[idx])
            output_xy = ref_xy.copy()
            output_yaw = ref_yaw
            out.append(np.asarray(pose, dtype=float).copy())
            continue
        support_level = float(np.clip(support_strength[idx], 0.0, 1.0))
        episode_release = max(
            float(release_raw[idx]),
            float(landing_w[idx]),
        )
        if idx == 0:
            ref_xy = pos[idx, :2].copy()
            ref_yaw = float(yaw[idx])
            active = bool(stationary_support[idx]) and support_level > 0.55 and episode_release < release_threshold
        elif active:
            if not bool(stationary_support[idx]) or support_level < 0.20 or episode_release >= release_threshold:
                active = False
        elif bool(stationary_support[idx]) and support_level > 0.55 and episode_release < release_threshold:
            active = True
            ref_xy = pos[idx, :2].copy()
            ref_yaw = float(yaw[idx])

        desired_xy = ref_xy if active else pos[idx, :2]
        desired_yaw = ref_yaw if active else float(yaw[idx])
        if idx == 0:
            output_xy = np.asarray(desired_xy, dtype=float).copy()
            output_yaw = float(desired_yaw)
        else:
            source_xy_step = float(np.linalg.norm(pos[idx, :2] - pos[idx - 1, :2]))
            max_xy_step = (
                source_xy_step
                + FOOT_SUPPORT_CORRECTION_SPEED_MPS * frame_dt
            )
            xy_delta = np.asarray(desired_xy, dtype=float) - output_xy
            xy_distance = float(np.linalg.norm(xy_delta))
            if xy_distance <= max_xy_step or xy_distance <= 1e-12:
                output_xy = np.asarray(desired_xy, dtype=float).copy()
            else:
                output_xy = output_xy + (max_xy_step / xy_distance) * xy_delta

            source_yaw_step = abs(_wrap_to_pi(float(yaw[idx]) - float(yaw[idx - 1])))
            max_yaw_step = (
                source_yaw_step
                + FOOT_SUPPORT_CORRECTION_YAW_RATE_RAD_S * frame_dt
            )
            yaw_delta = _wrap_to_pi(float(desired_yaw) - output_yaw)
            output_yaw = float(
                output_yaw
                + np.clip(yaw_delta, -max_yaw_step, max_yaw_step)
            )

        c = float(np.cos(output_yaw))
        s = float(np.sin(output_yaw))
        stabilized = np.asarray(pose, dtype=float).copy()
        stabilized[:3, :3] = np.asarray(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        stabilized[0, 3] = float(output_xy[0])
        stabilized[1, 3] = float(output_xy[1])
        out.append(stabilized)
    return out


def _stable_contact_lift_baseline(
    lift_z: np.ndarray,
    contact_lift: np.ndarray,
    xy_speed: np.ndarray,
    contact_z_speed: np.ndarray,
) -> np.ndarray:
    lift_z = np.asarray(lift_z, dtype=float).reshape(-1)
    if lift_z.size == 0:
        return lift_z.copy()
    contact_lift = np.asarray(contact_lift, dtype=float).reshape(-1)
    xy_speed = np.asarray(xy_speed, dtype=float).reshape(-1)
    contact_z_speed = np.asarray(contact_z_speed, dtype=float).reshape(-1)
    if (
        contact_lift.shape[0] != lift_z.shape[0]
        or xy_speed.shape[0] != lift_z.shape[0]
        or contact_z_speed.shape[0] != lift_z.shape[0]
    ):
        return np.full_like(lift_z, float(np.percentile(lift_z, 5.0)))

    stable_contact = (
        np.isfinite(lift_z)
        & np.isfinite(contact_lift)
        & np.isfinite(xy_speed)
        & np.isfinite(contact_z_speed)
        & (contact_lift <= 0.025)
        & (xy_speed <= _FLOOR_STABLE_XY_SPEED_MPS)
        & (contact_z_speed <= _FLOOR_STABLE_Z_SPEED_MPS)
    )
    fallback = float(np.percentile(lift_z[np.isfinite(lift_z)], 5.0)) if np.any(np.isfinite(lift_z)) else 0.0
    baseline = np.full_like(lift_z, fallback)
    last = None
    for idx, z in enumerate(lift_z):
        if stable_contact[idx]:
            last = float(z)
        if last is not None:
            baseline[idx] = float(last)
    last = None
    for idx in range(lift_z.shape[0] - 1, -1, -1):
        if stable_contact[idx]:
            last = float(lift_z[idx])
        if last is not None and not np.any(stable_contact[:idx + 1]):
            baseline[idx] = float(last)
    return baseline


def _stable_low_contact_mask(
    contact_lift: np.ndarray,
    body_lift: np.ndarray,
    xy_speed: np.ndarray,
    contact_z_speed: np.ndarray,
    yaw_speed: np.ndarray,
) -> np.ndarray:
    contact_lift = np.asarray(contact_lift, dtype=float).reshape(-1)
    body_lift = np.asarray(body_lift, dtype=float).reshape(-1)
    xy_speed = np.asarray(xy_speed, dtype=float).reshape(-1)
    contact_z_speed = np.asarray(contact_z_speed, dtype=float).reshape(-1)
    yaw_speed = np.asarray(yaw_speed, dtype=float).reshape(-1)
    if not (
        body_lift.shape == contact_lift.shape
        and xy_speed.shape == contact_lift.shape
        and contact_z_speed.shape == contact_lift.shape
        and yaw_speed.shape == contact_lift.shape
    ):
        return np.zeros_like(contact_lift, dtype=bool)
    return (
        np.isfinite(contact_lift)
        & np.isfinite(body_lift)
        & np.isfinite(xy_speed)
        & np.isfinite(contact_z_speed)
        & np.isfinite(yaw_speed)
        & (contact_lift <= 0.025)
        & (body_lift <= 0.012)
        & (xy_speed <= _STABLE_CONTACT_XY_SPEED_MPS)
        & (contact_z_speed <= _STABLE_CONTACT_Z_SPEED_MPS)
        & (yaw_speed <= _STABLE_CONTACT_YAW_SPEED_RAD_S)
    )


def _stable_elevated_contact_confidence(
    contact_lift: np.ndarray,
    body_lift: np.ndarray,
    xy_speed: np.ndarray,
    contact_z_speed: np.ndarray,
    yaw_speed: np.ndarray,
    elevated_surface_w: np.ndarray | None = None,
) -> np.ndarray:
    contact_lift = np.asarray(contact_lift, dtype=float).reshape(-1)
    body_lift = np.asarray(body_lift, dtype=float).reshape(-1)
    xy_speed = np.asarray(xy_speed, dtype=float).reshape(-1)
    contact_z_speed = np.asarray(contact_z_speed, dtype=float).reshape(-1)
    yaw_speed = np.asarray(yaw_speed, dtype=float).reshape(-1)
    if not (
        body_lift.shape == contact_lift.shape
        and xy_speed.shape == contact_lift.shape
        and contact_z_speed.shape == contact_lift.shape
        and yaw_speed.shape == contact_lift.shape
    ):
        return np.zeros_like(contact_lift, dtype=float)
    stable = (
        np.isfinite(contact_lift)
        & np.isfinite(body_lift)
        & np.isfinite(xy_speed)
        & np.isfinite(contact_z_speed)
        & np.isfinite(yaw_speed)
        & (contact_lift <= 0.095)
        & (body_lift <= 0.035)
        & (xy_speed <= _STABLE_CONTACT_XY_SPEED_MPS)
        & (contact_z_speed <= _STABLE_CONTACT_Z_SPEED_MPS)
        & (yaw_speed <= _STABLE_CONTACT_YAW_SPEED_RAD_S)
    )
    height_w = _smoothstep01((0.095 - contact_lift) / 0.040)
    out = np.where(stable, height_w, 0.0)
    if elevated_surface_w is None:
        return out
    surface_w = np.asarray(elevated_surface_w, dtype=float).reshape(-1)
    if surface_w.shape[0] != out.shape[0]:
        return np.zeros_like(out)
    return out * np.clip(surface_w, 0.0, 1.0)


def _infer_floor_z_from_contact_tracks(
    *foot_positions: np.ndarray,
    dt: float,
) -> float:
    frame_dt = float(dt)
    if not np.isfinite(frame_dt) or frame_dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    finite_tracks = []
    for positions in foot_positions:
        arr = np.asarray(positions, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0:
            arr = arr[:, :3]
            arr = arr[np.all(np.isfinite(arr), axis=1)]
            if arr.shape[0] > 0:
                finite_tracks.append(arr)
    if not finite_tracks:
        return 0.0

    all_z = np.concatenate([track[:, 2] for track in finite_tracks], axis=0)
    raw_floor_z = float(np.min(all_z))
    stable_z = []
    for track in finite_tracks:
        if track.shape[0] <= 2:
            continue
        prev_delta = np.zeros_like(track)
        next_delta = np.zeros_like(track)
        prev_delta[1:] = track[1:] - track[:-1]
        next_delta[:-1] = track[1:] - track[:-1]
        centered_xy_speed = np.maximum(
            np.linalg.norm(prev_delta[:, :2], axis=1),
            np.linalg.norm(next_delta[:, :2], axis=1),
        ) / frame_dt
        centered_z_speed = (
            np.maximum(np.abs(prev_delta[:, 2]), np.abs(next_delta[:, 2]))
            / frame_dt
        )
        stable = (
            (centered_xy_speed <= _FLOOR_STABLE_XY_SPEED_MPS)
            & (centered_z_speed <= _FLOOR_STABLE_Z_SPEED_MPS)
        )
        if np.any(stable):
            stable_z.append(track[stable, 2])

    if not stable_z:
        return raw_floor_z
    stable_all_z = np.concatenate(stable_z, axis=0)
    if stable_all_z.size < 8:
        return raw_floor_z
    return float(np.percentile(stable_all_z, 1.0))


def _elevated_support_episode_has_contact_causality(
    foot_pos: np.ndarray,
    start: int,
    end: int,
    support_z: float,
    dt: float,
    stable_mask: np.ndarray,
    support_body_pos: np.ndarray | None = None,
) -> bool:
    positions = np.asarray(foot_pos, dtype=float)
    stable = np.asarray(stable_mask, dtype=bool).reshape(-1)
    support_body = None if support_body_pos is None else np.asarray(support_body_pos, dtype=float)
    n = int(positions.shape[0]) if positions.ndim == 2 else 0
    start_idx = int(start)
    end_idx = int(end)
    if n <= 0 or positions.shape[1] < 3 or stable.shape[0] != n or not (0 <= start_idx < end_idx <= n):
        return False
    if support_body is not None:
        if support_body.shape != positions.shape or not np.all(np.isfinite(support_body[start_idx:end_idx, :3])):
            return False
        if float(np.min(support_body[start_idx:end_idx, 2])) < float(support_z) - _ELEVATED_SUPPORT_BELOW_TOL:
            return False
    lookback = _duration_frames(_ELEVATED_SUPPORT_ENTRY_LOOKBACK_S, dt)
    entry_start = max(0, start_idx - lookback)
    entry_z = np.asarray(positions[entry_start:start_idx + 1, 2], dtype=float)
    if entry_z.size < 2 or not np.all(np.isfinite(entry_z)):
        return False
    entry_speed = np.diff(entry_z) / float(dt)
    entry_from_above = bool(np.max(entry_z[:-1]) >= float(support_z) + _ELEVATED_SUPPORT_ENTRY_CLEARANCE_M)
    descending_to_surface = bool(np.any((entry_z[:-1] >= float(support_z) + _ELEVATED_SUPPORT_BELOW_TOL) & (entry_speed <= -_ELEVATED_SUPPORT_ENTRY_DESCENT_SPEED_MPS)))
    if not (entry_from_above and descending_to_surface):
        return False

    plateau_xy = np.asarray(positions[start_idx:end_idx, :2], dtype=float)
    finite_xy = plateau_xy[np.all(np.isfinite(plateau_xy), axis=1)]
    if finite_xy.shape[0] == 0:
        return False
    anchor_xy = np.median(finite_xy, axis=0)
    min_len = _duration_frames(0.12, dt)
    descended_below_surface = False
    for idx in range(end_idx, n):
        point = np.asarray(positions[idx, :3], dtype=float)
        if not np.all(np.isfinite(point)):
            return False
        if point[2] >= float(support_z) + _ELEVATED_SUPPORT_ENTRY_CLEARANCE_M:
            return True
        if point[2] <= float(support_z) - _ELEVATED_SUPPORT_EXIT_BELOW_TOL_M:
            descended_below_surface = True
            if np.linalg.norm(point[:2] - anchor_xy) >= _ELEVATED_SUPPORT_EDGE_DEPARTURE_M:
                return True
        if idx + min_len <= n and np.all(stable[idx:idx + min_len]):
            settled_z = float(np.median(positions[idx:idx + min_len, 2]))
            if not descended_below_surface and abs(settled_z - float(support_z)) <= _ELEVATED_SUPPORT_BELOW_TOL:
                continue
            return False
    return not descended_below_surface


def _infer_support_floor_z_sequence(
    foot_pos: np.ndarray,
    foot_yaw: np.ndarray,
    floor_z: float,
    dt: float,
    support_body_pos: np.ndarray | None = None,
) -> np.ndarray:
    foot_pos = np.asarray(foot_pos, dtype=float)
    foot_yaw = np.asarray(foot_yaw, dtype=float).reshape(-1)
    support_body = None if support_body_pos is None else np.asarray(support_body_pos, dtype=float)
    n = int(foot_pos.shape[0]) if foot_pos.ndim == 2 else 0
    support_z = np.full((n,), float(floor_z), dtype=float)
    if n <= 2 or foot_pos.shape[1] < 3 or foot_yaw.shape[0] != n:
        return support_z
    if support_body is not None and (support_body.shape != foot_pos.shape or not np.all(np.isfinite(support_body[:, :3]))):
        raise ValueError("support_body_pos must be a finite trajectory matching foot_pos")
    frame_dt = float(dt)
    if not np.isfinite(frame_dt) or frame_dt <= 0.0:
        raise ValueError("dt must be finite and positive")

    prev_delta = np.zeros_like(foot_pos)
    next_delta = np.zeros_like(foot_pos)
    prev_delta[1:] = foot_pos[1:] - foot_pos[:-1]
    next_delta[:-1] = foot_pos[1:] - foot_pos[:-1]
    centered_xy_speed = np.maximum(
        np.linalg.norm(prev_delta[:, :2], axis=1),
        np.linalg.norm(next_delta[:, :2], axis=1),
    ) / frame_dt
    centered_z_speed = (
        np.maximum(np.abs(prev_delta[:, 2]), np.abs(next_delta[:, 2]))
        / frame_dt
    )

    yaw_delta = np.zeros((n,), dtype=float)
    for idx in range(1, n):
        yaw_delta[idx] = abs(_wrap_to_pi(float(foot_yaw[idx]) - float(foot_yaw[idx - 1])))
    centered_yaw_speed = np.maximum(
        np.concatenate([yaw_delta[1:], yaw_delta[-1:]], axis=0),
        np.concatenate([yaw_delta[:1], yaw_delta[1:]], axis=0),
    ) / frame_dt

    stable = (
        np.all(np.isfinite(foot_pos[:, :3]), axis=1)
        & np.isfinite(foot_yaw)
        & (centered_xy_speed <= _SUPPORT_SURFACE_XY_SPEED_MPS)
        & (centered_z_speed <= _SUPPORT_SURFACE_Z_SPEED_MPS)
        & (centered_yaw_speed <= _SUPPORT_SURFACE_YAW_SPEED_RAD_S)
    )
    min_len = _duration_frames(0.12, frame_dt)
    idx = 0
    while idx < n:
        if not stable[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and stable[idx]:
            idx += 1
        end = idx
        if end - start < min_len:
            continue
        z = np.asarray(foot_pos[start:end, 2], dtype=float)
        finite = z[np.isfinite(z)]
        if finite.size < min_len:
            continue
        z_band = float(np.percentile(finite, 95.0) - np.percentile(finite, 5.0))
        if z_band > 0.025:
            z_med = float(np.median(finite))
            plateau = np.isfinite(z) & (np.abs(z - z_med) <= 0.025)
            plateau_idx = 0
            while plateau_idx < plateau.shape[0]:
                if not plateau[plateau_idx]:
                    plateau_idx += 1
                    continue
                plateau_start = plateau_idx
                while plateau_idx < plateau.shape[0] and plateau[plateau_idx]:
                    plateau_idx += 1
                plateau_end = plateau_idx
                if plateau_end - plateau_start < min_len:
                    continue
                plateau_z = z[plateau_start:plateau_end]
                plateau_finite = plateau_z[np.isfinite(plateau_z)]
                if plateau_finite.size < min_len:
                    continue
                plateau_band = float(np.percentile(plateau_finite, 95.0) - np.percentile(plateau_finite, 5.0))
                if plateau_band > 0.025:
                    continue
                plateau_med = float(np.median(plateau_finite))
                absolute_start = start + plateau_start
                absolute_end = start + plateau_end
                if plateau_med - float(floor_z) > _ELEVATED_SUPPORT_MIN_HEIGHT and _elevated_support_episode_has_contact_causality(foot_pos, absolute_start, absolute_end, plateau_med, frame_dt, stable, support_body):
                    support_z[start + plateau_start:start + plateau_end] = plateau_med
            continue
        z_med = float(np.median(finite))
        if z_med - float(floor_z) > _ELEVATED_SUPPORT_MIN_HEIGHT and _elevated_support_episode_has_contact_causality(foot_pos, start, end, z_med, frame_dt, stable, support_body):
            support_z[start:end] = z_med

    elevated_min_z = float(floor_z) + _ELEVATED_SUPPORT_MIN_HEIGHT
    low_stable = (
        stable
        & np.all(np.isfinite(foot_pos[:, :3]), axis=1)
        & (foot_pos[:, 2] - float(floor_z) <= 0.055)
    )
    active_z: float | None = None
    for idx in range(n):
        if support_z[idx] > elevated_min_z:
            active_z = float(support_z[idx])
            continue
        if active_z is None:
            continue
        if bool(low_stable[idx]):
            active_z = None
            continue
        if not np.all(np.isfinite(foot_pos[idx, :3])):
            active_z = None
            continue
        if foot_pos[idx, 2] <= active_z - _ELEVATED_SUPPORT_EXIT_BELOW_TOL_M:
            active_z = None
            continue
        if support_body is not None and support_body[idx, 2] < active_z - _ELEVATED_SUPPORT_BELOW_TOL:
            active_z = None
            continue
        support_z[idx] = active_z
    return support_z


def _foot_sequence_state(
    foot_pos: np.ndarray,
    foot_yaw: np.ndarray,
    floor_z: float,
    lift_pos: np.ndarray | None = None,
    dt: float = 1.0 / 30.0,
    support_floor_z: np.ndarray | None = None,
    tracking_points: np.ndarray | None = None,
    require_stationary_elevated_support: bool = False,
) -> dict[str, np.ndarray]:
    n = foot_pos.shape[0]
    frame_dt = float(dt)
    if not np.isfinite(frame_dt) or frame_dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if support_floor_z is None:
        support_floor_z_arr = np.full((n,), float(floor_z), dtype=float)
    else:
        support_floor_z_arr = np.asarray(support_floor_z, dtype=float).reshape(-1)
        if support_floor_z_arr.shape[0] != n:
            support_floor_z_arr = np.full((n,), float(floor_z), dtype=float)
    delta_pos = np.zeros_like(foot_pos)
    delta_yaw = np.zeros((n,), dtype=float)
    if n > 1:
        delta_pos[1:] = foot_pos[1:] - foot_pos[:-1]
        for idx in range(1, n):
            delta_yaw[idx] = _wrap_to_pi(foot_yaw[idx] - foot_yaw[idx - 1])

    delta_xy = np.linalg.norm(delta_pos[:, :2], axis=1)
    contact_delta_z = np.abs(delta_pos[:, 2])
    signed_contact_delta_z = delta_pos[:, 2]
    xy_speed = delta_xy / frame_dt
    contact_z_speed = contact_delta_z / frame_dt
    signed_contact_z_speed = signed_contact_delta_z / frame_dt
    yaw_speed = np.abs(delta_yaw) / frame_dt
    tracking_point_xy_speed = np.zeros((n,), dtype=float)
    if tracking_points is not None:
        tracking_points_arr = np.asarray(tracking_points, dtype=float)
        if tracking_points_arr.ndim != 3 or tracking_points_arr.shape[0] != n or tracking_points_arr.shape[2] != 3 or not np.all(np.isfinite(tracking_points_arr)):
            raise ValueError("tracking_points must have finite shape (T, P, 3) matching the foot sequence")
        if n > 1:
            tracking_point_xy_speed[1:] = np.max(np.linalg.norm(np.diff(tracking_points_arr[:, :, :2], axis=0), axis=2), axis=1) / frame_dt
    contact_lift = np.clip(foot_pos[:, 2] - support_floor_z_arr, 0.0, None)
    body_lift = contact_lift.copy()
    lift = contact_lift.copy()
    delta_z = contact_z_speed.copy()
    signed_delta_z = signed_contact_z_speed.copy()
    if lift_pos is not None:
        lift_arr = np.asarray(lift_pos, dtype=float)
        if lift_arr.shape == foot_pos.shape and lift_arr.shape[0] == n and np.all(np.isfinite(lift_arr)):
            lift_delta_z = np.zeros((n,), dtype=float)
            if n > 1:
                lift_delta_z[1:] = lift_arr[1:, 2] - lift_arr[:-1, 2]
            lift_z_speed = np.abs(lift_delta_z) / frame_dt
            lift_ref_z = _stable_contact_lift_baseline(
                lift_arr[:, 2],
                contact_lift,
                xy_speed,
                contact_z_speed,
            )
            frame_lift = np.clip(lift_arr[:, 2] - lift_ref_z, 0.0, None)
            body_lift = frame_lift
            lift = np.maximum(contact_lift, frame_lift)
            use_frame_delta = lift_z_speed > contact_z_speed
            delta_z = np.maximum(contact_z_speed, lift_z_speed)
            signed_delta_z = np.where(use_frame_delta, lift_delta_z, signed_contact_delta_z)
            signed_delta_z = signed_delta_z / frame_dt

    motion_xy = np.clip(xy_speed / _MOTION_XY_SPEED_MPS, 0.0, 1.0)
    motion_z = np.clip(
        np.maximum(lift / 0.055, delta_z / _MOTION_Z_SPEED_MPS),
        0.0,
        1.0,
    )
    motion_yaw = np.clip(yaw_speed / _MOTION_YAW_SPEED_RAD_S, 0.0, 1.0)
    motion_raw = np.maximum.reduce([motion_xy, motion_z, motion_yaw])
    stable_low_contact = _stable_low_contact_mask(
        contact_lift,
        body_lift,
        xy_speed,
        contact_z_speed,
        yaw_speed,
    )
    elevated_height = support_floor_z_arr - float(floor_z)
    elevated_support = elevated_height > _ELEVATED_SUPPORT_MIN_HEIGHT
    elevated_stationary_motion = elevated_support & (xy_speed <= _STABLE_CONTACT_XY_SPEED_MPS) & (contact_z_speed <= _STABLE_CONTACT_Z_SPEED_MPS) & (yaw_speed <= _STABLE_CONTACT_YAW_SPEED_RAD_S)
    stationary_elevated_support = elevated_stationary_motion if bool(require_stationary_elevated_support) else elevated_support
    stationary_support = (stationary_elevated_support | ((xy_speed <= FOOT_SUPPORT_CORRECTION_SPEED_MPS) & (yaw_speed <= FOOT_SUPPORT_CORRECTION_YAW_RATE_RAD_S))) & (tracking_point_xy_speed <= FOOT_SUPPORT_CORRECTION_SPEED_MPS)
    below_surface_depth = support_floor_z_arr - foot_pos[:, 2]
    surface_contact_side = np.where(
        elevated_support,
        1.0 - _smoothstep01((below_surface_depth - _ELEVATED_SUPPORT_BELOW_TOL) / _ELEVATED_SUPPORT_BELOW_BAND),
        1.0,
    )
    elevated_surface_w = (
        _smoothstep01((elevated_height - _ELEVATED_SUPPORT_MIN_HEIGHT) / _ELEVATED_SUPPORT_SURFACE_BAND)
        * surface_contact_side
    )
    stable_elevated_contact = _stable_elevated_contact_confidence(
        contact_lift,
        body_lift,
        xy_speed,
        contact_z_speed,
        yaw_speed,
        elevated_surface_w=elevated_surface_w,
    )
    stable_contact = np.maximum(stable_low_contact.astype(float), stable_elevated_contact)
    swing_lift = lift * (1.0 - stable_contact)
    motion_raw = motion_raw * (1.0 - stable_contact)
    motion_w = _causal_smooth(motion_raw, rise=0.70, fall=0.35)

    low_alpha = _smoothstep01((0.055 - contact_lift) / 0.055)
    still_xy = 1.0 - np.clip(xy_speed / _STILL_XY_SPEED_MPS, 0.0, 1.0)
    still_z = 1.0 - np.clip(contact_z_speed / _STILL_Z_SPEED_MPS, 0.0, 1.0)
    still_yaw = 1.0 - np.clip(yaw_speed / _STILL_YAW_SPEED_RAD_S, 0.0, 1.0)
    below_surface = np.clip(below_surface_depth / 0.080, 0.0, 1.0)
    surface_proximity = np.where(elevated_support, 1.0 - _smoothstep01(below_surface), 1.0)
    surface_contact_w = surface_proximity * surface_contact_side
    support_raw = np.clip(low_alpha * still_xy * still_z * still_yaw * surface_contact_w, 0.0, 1.0)
    support_raw = np.where(stable_low_contact, np.maximum(support_raw, low_alpha), support_raw)
    support_raw = np.maximum(support_raw, stable_elevated_contact)
    support_w = _causal_smooth(support_raw, rise=0.40, fall=0.75)
    settle_w = _build_settle_weight(support_w, motion_w)
    motion_release_w = _smoothstep01((motion_w - 0.10) / 0.25)
    settle_w = settle_w * (1.0 - motion_release_w)

    prev_support_raw = np.concatenate([support_raw[:1], support_raw[:-1]], axis=0)
    prev_motion_raw = np.concatenate([motion_raw[:1], motion_raw[:-1]], axis=0)
    support_rise = np.clip((support_raw - prev_support_raw) / 0.22, 0.0, 1.0)
    support_fall = np.clip((prev_support_raw - support_raw) / 0.22, 0.0, 1.0)
    descending = np.clip(
        (-signed_delta_z) / _LANDING_DESCENT_SPEED_MPS,
        0.0,
        1.0,
    )
    lifting = np.clip(
        signed_delta_z / _LIFTOFF_ASCENT_SPEED_MPS,
        0.0,
        1.0,
    )
    prev_lift = np.concatenate([lift[:1], lift[:-1]], axis=0)
    recent_lift = np.maximum(prev_lift, lift)
    recent_airborne = _smoothstep01((recent_lift - 0.006) / 0.024)
    low_for_contact = _smoothstep01((0.065 - contact_lift) / 0.065) * surface_contact_w
    low_for_landing = (
        _smoothstep01((0.055 - contact_lift) / 0.055)
        * _smoothstep01((0.085 - body_lift) / 0.085)
        * surface_contact_w
    )
    landing_raw = np.clip(
        low_for_landing
        * np.maximum(support_rise * recent_airborne, descending * np.maximum(prev_motion_raw, motion_raw))
        * (1.0 - lifting)
        * (1.0 - _smoothstep01(xy_speed / _LANDING_XY_SPEED_MPS)),
        0.0,
        1.0,
    )
    landing_w = _causal_smooth(landing_raw, rise=0.75, fall=0.42)
    liftoff_clearance = _smoothstep01((lift - 0.035) / 0.030)
    vertical_departure = lifting * _smoothstep01((lift - 0.018) / 0.032)
    liftoff_raw = np.clip(
        low_for_contact
        * np.maximum(support_fall * liftoff_clearance, vertical_departure)
        * np.maximum(prev_motion_raw, motion_raw),
        0.0,
        1.0,
    )
    liftoff_w = _causal_smooth(liftoff_raw, rise=0.75, fall=0.45)
    stance_base_w = np.maximum(settle_w, support_w * (1.0 - 0.65 * motion_w))
    stance_w = np.clip(stance_base_w * (1.0 - motion_release_w), 0.0, 1.0)
    contact_raw = np.clip(np.maximum.reduce([
        stance_w,
        settle_w,
        support_w * (1.0 - 0.20 * motion_w),
        landing_w * low_for_landing,
        low_for_contact * (1.0 - liftoff_clearance) * (1.0 - 0.50 * lifting),
    ]), 0.0, 1.0)
    contact_w = _causal_smooth(contact_raw, rise=0.68, fall=0.22)
    contact_w = np.clip(np.maximum.reduce([contact_w, stance_w, landing_w * low_for_landing]), 0.0, 1.0)
    swing_w = np.clip(np.maximum(motion_w, np.clip(swing_lift / 0.045, 0.0, 1.0)) * (1.0 - 0.45 * stance_w), 0.0, 1.0)
    landing_pose_w = _build_landing_pose_weight(landing_w, dt)

    return {
        "support_w": support_w,
        "motion_w": motion_w,
        "settle_w": settle_w,
        "landing_w": landing_w,
        "liftoff_w": liftoff_w,
        "stance_w": stance_w,
        "swing_w": swing_w,
        "landing_pose_w": landing_pose_w,
        "contact_w": contact_w,
        "support_floor_z": support_floor_z_arr,
        "stationary_support": stationary_support,
        "tracking_point_xy_speed": tracking_point_xy_speed,
        "target_delta_pos": delta_pos,
        "target_delta_yaw": delta_yaw,
    }


def stabilize_foot_contact_targets_from_states(targets_seq: list[dict], dt: float) -> list[dict]:
    """Apply the existing target stabilizer using the states already attached to each frame."""
    if not targets_seq:
        return targets_seq
    preserve_source_contact_motion = all(str(targets.get("source_dataset", "")).strip().upper() == "LAFAN1" for targets in targets_seq)
    state_keys = ("support_w", "settle_w", "stance_w", "motion_w", "swing_w", "liftoff_w", "landing_w", "landing_pose_w", "contact_w", "stationary_support")
    for side in ("l", "r"):
        poses = [_safe_pose(targets, f"{side}_foot_contact_gt", f"{side}_foot_contact_ref", f"{side}_foot_gt", f"{side}_foot_ref") for targets in targets_seq]
        states = [targets.get(f"{side}_foot_state") for targets in targets_seq]
        if any(not isinstance(state, dict) for state in states):
            raise KeyError(f"Target sequence is missing {side}-foot states")
        missing = sorted({key for state in states for key in state_keys if key not in state})
        if missing:
            raise KeyError(f"Target sequence has incomplete {side}-foot states: {missing}")
        state_arrays = {key: np.asarray([state[key] for state in states]) for key in state_keys}
        stabilized = [pose.copy() for pose in poses] if preserve_source_contact_motion else _soft_stabilize_support_contact_poses(poses, state_arrays, dt)
        for frame_index, targets in enumerate(targets_seq):
            for key in (f"{side}_foot_contact_gt", f"{side}_foot_contact_ref"):
                if targets.get(key, None) is not None:
                    targets[key] = np.asarray(stabilized[frame_index], dtype=float).copy()
    return targets_seq


def annotate_targets_with_foot_states(targets_seq: list[dict], dt: float, *, stabilize_contact_targets: bool = True) -> list[dict]:
    if not targets_seq:
        return targets_seq

    l_foot_poses = [_safe_pose(targets, "l_foot_contact_gt", "l_foot_contact_ref", "l_foot_gt", "l_foot_ref") for targets in targets_seq]
    r_foot_poses = [_safe_pose(targets, "r_foot_contact_gt", "r_foot_contact_ref", "r_foot_gt", "r_foot_ref") for targets in targets_seq]
    l_lift_poses = [_safe_pose(targets, "l_foot_gt", "l_foot_ref", "l_foot_contact_gt", "l_foot_contact_ref") for targets in targets_seq]
    r_lift_poses = [_safe_pose(targets, "r_foot_gt", "r_foot_ref", "r_foot_contact_gt", "r_foot_contact_ref") for targets in targets_seq]
    pelvis_poses = [_safe_pose(targets, "pelvis_gt", "pelvis_ref") for targets in targets_seq]
    torso_poses = [_safe_pose(targets, "torso_gt", "torso_ref", "pelvis_gt", "pelvis_ref") for targets in targets_seq]
    obj_poses = [_safe_pose(targets, "obj_pose") if targets.get("obj_pose", None) is not None else None for targets in targets_seq]

    l_foot_pos, l_foot_yaw = _pose_positions_and_yaw(l_foot_poses)
    r_foot_pos, r_foot_yaw = _pose_positions_and_yaw(r_foot_poses)
    l_lift_pos, _ = _pose_positions_and_yaw(l_lift_poses)
    r_lift_pos, _ = _pose_positions_and_yaw(r_lift_poses)

    pelvis_pos, pelvis_yaw = _pose_positions_and_yaw(pelvis_poses)
    _, torso_yaw = _pose_positions_and_yaw(torso_poses)

    floor_z = _infer_floor_z_from_contact_tracks(
        l_foot_pos,
        r_foot_pos,
        dt=dt,
    )
    l_support_floor_z = _infer_support_floor_z_sequence(
        l_foot_pos,
        l_foot_yaw,
        floor_z,
        dt,
        l_lift_pos,
    )
    r_support_floor_z = _infer_support_floor_z_sequence(
        r_foot_pos,
        r_foot_yaw,
        floor_z,
        dt,
        r_lift_pos,
    )
    source_datasets = {str(targets.get("source_dataset", "")).strip().upper() for targets in targets_seq}
    require_stationary_elevated_support = source_datasets == {"LAFAN1"}
    l_state = _foot_sequence_state(
        l_foot_pos,
        l_foot_yaw,
        floor_z,
        lift_pos=l_lift_pos,
        dt=dt,
        support_floor_z=l_support_floor_z,
        require_stationary_elevated_support=require_stationary_elevated_support,
    )
    r_state = _foot_sequence_state(
        r_foot_pos,
        r_foot_yaw,
        floor_z,
        lift_pos=r_lift_pos,
        dt=dt,
        support_floor_z=r_support_floor_z,
        require_stationary_elevated_support=require_stationary_elevated_support,
    )
    l_shank_state = _shank_source_state(targets_seq, "l", floor_z, dt)
    r_shank_state = _shank_source_state(targets_seq, "r", floor_z, dt)

    heading_change_w = np.zeros((len(targets_seq),), dtype=float)
    progress_w = np.zeros((len(targets_seq),), dtype=float)
    obj_delta_xy = np.zeros((len(targets_seq),), dtype=float)
    for idx in range(1, len(targets_seq)):
        pelvis_xy_speed = float(
            np.linalg.norm(pelvis_pos[idx, :2] - pelvis_pos[idx - 1, :2])
            / float(dt)
        )
        heading_delta = max(
            abs(_wrap_to_pi(pelvis_yaw[idx] - pelvis_yaw[idx - 1])),
            abs(_wrap_to_pi(torso_yaw[idx] - torso_yaw[idx - 1])),
        )
        heading_speed = float(heading_delta / float(dt))
        if obj_poses[idx] is not None and obj_poses[idx - 1] is not None:
            p_obj = np.asarray(obj_poses[idx][:3, 3], dtype=float)
            p_obj_prev = np.asarray(obj_poses[idx - 1][:3, 3], dtype=float)
            obj_delta_xy[idx] = float(
                np.linalg.norm(p_obj[:2] - p_obj_prev[:2]) / float(dt)
            )
        progress_speed = max(pelvis_xy_speed, float(obj_delta_xy[idx]))
        heading_change_w[idx] = float(
            np.clip(heading_speed / _HEADING_CHANGE_SPEED_RAD_S, 0.0, 1.0)
        )
        progress_w[idx] = float(
            np.clip(progress_speed / _PROGRESS_SPEED_MPS, 0.0, 1.0)
        )
    heading_change_w = _causal_smooth(heading_change_w, rise=0.65, fall=0.40)
    progress_w = _causal_smooth(progress_w, rise=0.65, fall=0.45)

    raw_l_state = _copy_state_arrays(l_state)
    raw_r_state = _copy_state_arrays(r_state)
    for idx, targets in enumerate(targets_seq):
        def _continuous_state(
            state: dict[str, np.ndarray],
            raw_state: dict[str, np.ndarray],
            shank_state: dict[str, np.ndarray],
        ) -> dict:
            contact_w = float(state["contact_w"][idx])
            support_w = float(state["support_w"][idx])
            stance_w = float(state["stance_w"][idx])
            swing_w = float(state["swing_w"][idx])
            landing_w = float(state["landing_w"][idx])
            landing_pose_w = float(state["landing_pose_w"][idx])
            liftoff_w = float(state["liftoff_w"][idx])
            if landing_w >= 0.35:
                phase = "landing"
            elif liftoff_w >= 0.35:
                phase = "liftoff"
            elif support_w >= 0.55:
                phase = "stance"
            else:
                phase = "swing"
            shank_near_ground_w = float(shank_state["near_ground_w"][idx])
            shank_stick_w = float(shank_state["stick_w"][idx])
            shank_episode_id = int(shank_state["episode_id"][idx])
            sole_active = bool(
                contact_w >= 0.50 or landing_w >= 0.35 or support_w >= 0.55
            )
            release_raw = max(
                float(state["motion_w"][idx]),
                swing_w,
                liftoff_w,
            )
            contact_support = contact_w * (1.0 - release_raw**3)
            support_strength = max(
                support_w,
                stance_w,
                float(state["settle_w"][idx]),
                contact_support,
            )
            sole_stick = bool(
                sole_active
                and bool(state["stationary_support"][idx])
                and support_strength >= 0.55
                and max(release_raw, landing_w) < _SUPPORT_RELEASE_THRESHOLD
            )
            shank_active = bool(shank_near_ground_w > 0.5)
            shank_stick = bool(shank_stick_w > 0.5)
            return {
                "support_w": support_w,
                "motion_w": float(state["motion_w"][idx]),
                "settle_w": float(state["settle_w"][idx]),
                "landing_w": landing_w,
                "landing_pose_w": landing_pose_w,
                "liftoff_w": liftoff_w,
                "stance_w": stance_w,
                "swing_w": swing_w,
                "contact_w": contact_w,
                "support_floor_z": float(state["support_floor_z"][idx]),
                "stationary_support": bool(state["stationary_support"][idx]),
                "tracking_point_xy_speed": float(state["tracking_point_xy_speed"][idx]),
                "raw_contact_w": float(raw_state["contact_w"][idx]),
                "raw_support_w": float(raw_state["support_w"][idx]),
                "raw_stance_w": float(raw_state["stance_w"][idx]),
                "raw_swing_w": float(raw_state["swing_w"][idx]),
                "raw_landing_pose_w": float(raw_state["landing_pose_w"][idx]),
                "target_delta_pos": np.asarray(state["target_delta_pos"][idx], dtype=float).copy(),
                "target_delta_yaw": float(state["target_delta_yaw"][idx]),
                "phase": phase,
                "scheduled_contact": bool(sole_active or shank_active),
                "sole_active": sole_active,
                "sole_stick": sole_stick,
                "shank_active": shank_active,
                "shank_stick": shank_stick,
                "shank_near_ground_w": shank_near_ground_w,
                "shank_stick_w": shank_stick_w,
                "shank_episode_id": shank_episode_id,
            }

        targets["l_foot_state"] = _continuous_state(l_state, raw_l_state, l_shank_state)
        targets["r_foot_state"] = _continuous_state(r_state, raw_r_state, r_shank_state)
        targets["double_support_w"] = float(min(
            max(
                targets["l_foot_state"]["contact_w"],
                targets["l_foot_state"]["shank_near_ground_w"],
            ),
            max(
                targets["r_foot_state"]["contact_w"],
                targets["r_foot_state"]["shank_near_ground_w"],
            ),
        ))
        l_score = float(max(
            targets["l_foot_state"]["contact_w"],
            targets["l_foot_state"]["support_w"],
            targets["l_foot_state"]["stance_w"],
            0.75 * targets["l_foot_state"]["landing_w"],
            targets["l_foot_state"]["shank_near_ground_w"],
        ))
        r_score = float(max(
            targets["r_foot_state"]["contact_w"],
            targets["r_foot_state"]["support_w"],
            targets["r_foot_state"]["stance_w"],
            0.75 * targets["r_foot_state"]["landing_w"],
            targets["r_foot_state"]["shank_near_ground_w"],
        ))
        if max(l_score, r_score) < 0.08:
            targets["support_owner"] = None
        else:
            targets["support_owner"] = "l" if l_score >= r_score else "r"
        l_sched = bool(targets["l_foot_state"]["scheduled_contact"])
        r_sched = bool(targets["r_foot_state"]["scheduled_contact"])
        targets["support_phase"] = (
            "double" if l_sched and r_sched else
            "left" if l_sched else
            "right" if r_sched else
            "flight"
        )
        targets["heading_change_w"] = float(heading_change_w[idx])
        targets["progress_w"] = float(progress_w[idx])
        targets["foot_floor_z"] = float(floor_z)
        targets["frame_dt"] = float(dt)
    minimum_stick_frames = _duration_frames(_SOLE_STICK_MIN_PERSISTENCE_S, dt)
    for side in ("l", "r"):
        persistent = _minimum_true_run_mask(np.asarray([targets[f"{side}_foot_state"]["sole_stick"] for targets in targets_seq], dtype=bool), minimum_stick_frames)
        for idx, active in enumerate(persistent):
            targets_seq[idx][f"{side}_foot_state"]["sole_stick"] = bool(active)
    if stabilize_contact_targets:
        stabilize_foot_contact_targets_from_states(targets_seq, dt)
    return targets_seq
