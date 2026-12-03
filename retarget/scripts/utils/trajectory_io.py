import os

import numpy as np
from utils.dataset_paths import SOURCE_ROOTS


DEFAULT_HUMOTO_ROOT = str(SOURCE_ROOTS["humoto"])


def _normalized_sequence_identity(seq: str) -> tuple[str, str]:
    identity = os.path.normpath(str(seq).strip())
    if not identity or identity in {".", ".."} or os.path.isabs(identity) or identity.startswith(f"..{os.sep}"):
        raise ValueError(f"Sequence identity must be a non-empty relative path, got {seq!r}")
    return identity, os.path.basename(identity)


def interaction_sequence_dir(root: str, seq: str, robot_key: str | None = None) -> str:
    identity, _ = _normalized_sequence_identity(seq)
    if robot_key:
        return os.path.join(root, "interactions_opt", str(robot_key), identity)
    return os.path.join(root, "interactions_opt", identity)


def trajectory_npz_path(root: str, seq: str, robot_key: str | None = None) -> str:
    return os.path.join(interaction_sequence_dir(root, seq, robot_key), "refine.npz")


def decouple_trajectory_npz_path(root: str, seq: str, robot_key: str | None = None) -> str:
    return os.path.join(interaction_sequence_dir(root, seq, robot_key), "decouple.npz")


def resolve_trajectory_path(root: str, seq: str, override: str | None = None, robot_key: str | None = None) -> str:
    return override if override is not None else trajectory_npz_path(root, seq, robot_key)


def resolve_decouple_trajectory_path(root: str, seq: str, override: str | None = None, robot_key: str | None = None) -> str:
    return override if override is not None else decouple_trajectory_npz_path(root, seq, robot_key)


def load_trajectory_debug(path: str) -> dict:
    with np.load(path, allow_pickle=True) as data:
        return {key.removeprefix("debug__"): data[key] for key in data.files if key.startswith("debug__")}


def load_trajectory_array(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return np.asarray(np.load(path), dtype=float)

    with np.load(path, allow_pickle=True) as data:
        if "traj" in data:
            return np.asarray(data["traj"], dtype=float)
        if "q" in data:
            return np.asarray(data["q"], dtype=float)
        required = {"root_pos", "root_quat", "joint_pos"}
        if required.issubset(set(data.files)):
            root_pos = np.asarray(data["root_pos"], dtype=float)
            root_quat = _quat_to_xyzw(
                np.asarray(data["root_quat"], dtype=float),
                order=_quat_order_from_npz(data, "root_quat_order"),
            )
            joint_pos = np.asarray(data["joint_pos"], dtype=float)
            return np.concatenate([root_pos, root_quat, joint_pos], axis=1)
        if len(data.files) == 1:
            return np.asarray(data[data.files[0]], dtype=float)
    raise ValueError(f"Unsupported trajectory file format: {path}")


def load_trajectory_for_model(path: str, model, root_nq: int = 7) -> np.ndarray:
    if path.endswith(".npy"):
        return load_trajectory_array(path)

    with np.load(path, allow_pickle=True) as data:
        required = {"root_pos", "root_quat", "joint_pos"}
        if not required.issubset(set(data.files)):
            return load_trajectory_array(path)

        root_pos = np.asarray(data["root_pos"], dtype=float)
        root_quat = _quat_to_xyzw(
            np.asarray(data["root_quat"], dtype=float),
            order=_quat_order_from_npz(data, "root_quat_order"),
        )
        joint_pos = np.asarray(data["joint_pos"], dtype=float)
        if "joint_names" not in data:
            raise KeyError(f"Structured trajectory {path} is missing joint_names, so its joint_pos columns cannot be mapped to the robot model")

        joint_names = np.asarray(data["joint_names"], dtype=str).reshape(-1)
        model_joint_names = _extract_joint_names(model, root_nq=root_nq)
        if root_pos.ndim != 2 or root_pos.shape[1] != 3 or root_quat.ndim != 2 or root_quat.shape[1] != 4 or joint_pos.ndim != 2 or not (root_pos.shape[0] == root_quat.shape[0] == joint_pos.shape[0]):
            raise ValueError(f"Structured trajectory arrays have invalid shapes: root_pos={root_pos.shape}, root_quat={root_quat.shape}, joint_pos={joint_pos.shape}")
        if joint_names.size != joint_pos.shape[1]:
            raise ValueError(f"Structured trajectory joint_names count {joint_names.size} does not match joint_pos width {joint_pos.shape[1]}")
        if np.unique(joint_names).size != joint_names.size:
            duplicates = sorted({name for name in joint_names.tolist() if np.count_nonzero(joint_names == name) > 1})
            raise ValueError(f"Structured trajectory contains duplicate joint names: {duplicates}")
        source_names, target_names = set(joint_names.tolist()), set(model_joint_names.tolist())
        if source_names != target_names:
            raise ValueError(f"Structured trajectory joint schema does not match the robot model: missing={sorted(target_names - source_names)}, extra={sorted(source_names - target_names)}")
        source_index = {name: idx for idx, name in enumerate(joint_names.tolist())}
        mapped_joint_pos = joint_pos[:, [source_index[name] for name in model_joint_names.tolist()]]
        return np.concatenate([root_pos, root_quat, mapped_joint_pos], axis=1)


def _extract_joint_names(model, root_nq: int = 7) -> np.ndarray:
    entries = []
    for joint_id in range(1, model.njoints):
        joint = model.joints[joint_id]
        if joint.nq <= 0:
            continue
        joint_name = model.names[joint_id]
        for dof_idx in range(joint.nq):
            q_idx = joint.idx_q + dof_idx
            if q_idx < root_nq:
                continue
            label = joint_name if joint.nq == 1 else f"{joint_name}[{dof_idx}]"
            entries.append((q_idx, label))
    entries.sort(key=lambda item: item[0])
    names = [label for _, label in entries]
    return np.asarray(names, dtype=str)


def _quat_order_scalar(value, default: str = "xyzw") -> str:
    if value is None:
        return default
    try:
        arr = np.asarray(value)
        if arr.size <= 0:
            return default
        order = str(arr.reshape(-1)[0]).lower()
    except Exception:
        return default
    return order if order in {"xyzw", "wxyz"} else default


def _quat_order_from_npz(data: np.lib.npyio.NpzFile, primary_key: str, default: str = "xyzw") -> str:
    if primary_key in data:
        return _quat_order_scalar(data[primary_key], default=default)
    if "quaternion_order" in data:
        return _quat_order_scalar(data["quaternion_order"], default=default)
    return default


def _quat_to_xyzw(quat: np.ndarray, order: str = "xyzw") -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    if q.shape[-1] != 4:
        raise ValueError(f"Quaternion last dim must be 4, got {q.shape}")
    if _quat_order_scalar(order) == "wxyz":
        return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)
    return q.copy()


def _quat_xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    if q.shape[-1] != 4:
        raise ValueError(f"Quaternion last dim must be 4, got {q.shape}")
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def _extras_with_wxyz_quaternions(extras: dict | None) -> dict:
    if not extras:
        return {}
    out = {
        key: (np.array(value, copy=True) if isinstance(value, np.ndarray) else value)
        for key, value in extras.items()
    }
    quaternion_fields = (
        ("reference_object_quat", "reference_object_quat_order"),
        ("object_quat", "object_quat_order"),
        ("scene_object_quat", "scene_object_quat_order"),
    )
    for value_key, order_key in quaternion_fields:
        if value_key not in out:
            continue
        if order_key not in out and "quaternion_order" not in out:
            raise ValueError(
                f"{value_key} requires explicit {order_key} or quaternion_order"
            )
        order = _quat_order_scalar(
            out.get(order_key, out.get("quaternion_order")),
            default="",
        )
        if order not in {"xyzw", "wxyz"}:
            raise ValueError(
                f"{value_key} has invalid quaternion order {order!r}"
            )
        out[value_key] = _quat_xyzw_to_wxyz(
            _quat_to_xyzw(np.asarray(out[value_key], dtype=float), order=order)
        )
        out[order_key] = np.asarray("wxyz")
    out["quaternion_order"] = np.asarray("wxyz")
    return out


def _finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    vel = np.zeros_like(arr, dtype=float)
    if arr.shape[0] <= 1 or dt <= 0.0:
        return vel
    vel[0] = (arr[1] - arr[0]) / dt
    vel[-1] = (arr[-1] - arr[-2]) / dt
    if arr.shape[0] > 2:
        vel[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * dt)
    return vel


def _normalize_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    out = np.asarray(quat, dtype=float).reshape(4).copy()
    norm = float(np.linalg.norm(out))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return out / norm


def _align_quaternion_signs(quats: np.ndarray) -> np.ndarray:
    out = np.asarray(quats, dtype=float).copy()
    if out.shape[0] == 0:
        return out
    out[0] = _normalize_quat_xyzw(out[0])
    for idx in range(1, out.shape[0]):
        out[idx] = _normalize_quat_xyzw(out[idx])
        if float(np.dot(out[idx - 1], out[idx])) < 0.0:
            out[idx] *= -1.0
    return out


def _quat_conjugate(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=float).reshape(4)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def _quat_multiply(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.asarray(q_a, dtype=float).reshape(4)
    bx, by, bz, bw = np.asarray(q_b, dtype=float).reshape(4)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=float,
    )


def _quat_delta_to_omega(quat_a: np.ndarray, quat_b: np.ndarray, dt: float) -> np.ndarray:
    if dt <= 0.0:
        return np.zeros(3, dtype=float)
    q_rel = _quat_multiply(_quat_conjugate(quat_a), quat_b)
    q_rel = _normalize_quat_xyzw(q_rel)
    vec = np.asarray(q_rel[:3], dtype=float)
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm < 1e-12:
        return np.zeros(3, dtype=float)
    angle = 2.0 * float(np.arctan2(vec_norm, q_rel[3]))
    if angle > np.pi:
        angle -= 2.0 * np.pi
    axis = vec / vec_norm
    return axis * (angle / dt)


def _angular_velocity_from_quats(quats_xyzw: np.ndarray, dt: float) -> np.ndarray:
    quats = _align_quaternion_signs(quats_xyzw)
    omega = np.zeros((quats.shape[0], 3), dtype=float)
    if quats.shape[0] <= 1 or dt <= 0.0:
        return omega
    omega[0] = _quat_delta_to_omega(quats[0], quats[1], dt)
    omega[-1] = _quat_delta_to_omega(quats[-2], quats[-1], dt)
    for idx in range(1, quats.shape[0] - 1):
        omega[idx] = _quat_delta_to_omega(quats[idx - 1], quats[idx + 1], 2.0 * dt)
    return omega


def build_trajectory_payload(traj: np.ndarray, model, fps: float, extras: dict | None = None) -> dict:
    q_traj = np.asarray(traj, dtype=float)
    if q_traj.ndim != 2 or q_traj.shape[0] <= 0 or q_traj.shape[1] < 8:
        raise ValueError(f"traj must have shape (T>0, nq>=8), got {q_traj.shape}")
    root_pos = q_traj[:, :3].copy()
    root_quat_xyzw = _align_quaternion_signs(q_traj[:, 3:7])
    root_quat_wxyz = _quat_xyzw_to_wxyz(root_quat_xyzw)
    joint_pos = q_traj[:, 7:].copy()
    joint_names = _extract_joint_names(model)
    if joint_names.shape[0] != joint_pos.shape[1]:
        joint_names = np.asarray([f"joint_{idx}" for idx in range(joint_pos.shape[1])], dtype=str)

    fps_value = float(fps) if fps is not None and fps > 0.0 else 1.0
    dt = 1.0 / fps_value
    payload = {
        "fps": np.array(fps_value, dtype=float),
        "joint_names": joint_names,
        "joint_pos": joint_pos,
        "joint_vel": _finite_difference(joint_pos, dt),
        "root_pos": root_pos,
        "root_quat": root_quat_wxyz,
        "root_quat_order": np.asarray("wxyz"),
        "quaternion_order": np.asarray("wxyz"),
        "root_lin_vel": _finite_difference(root_pos, dt),
        "root_ang_vel": _angular_velocity_from_quats(root_quat_xyzw, dt),
        "initial_root_pos": root_pos[0].copy(),
        "initial_root_quat": root_quat_wxyz[0].copy(),
        "initial_joint_pos": joint_pos[0].copy(),
        "initial_qpos": np.concatenate(
            [root_pos[0], root_quat_wxyz[0], joint_pos[0]],
            axis=0,
        ),
        "initial_qpos_quat_order": np.asarray("wxyz"),
        "initial_state_source": np.asarray("trajectory_frame_0_optimized"),
    }
    normalized_extras = _extras_with_wxyz_quaternions(extras)
    if normalized_extras:
        reserved = sorted(
            set(normalized_extras)
            & {
                "root_pos",
                "root_quat",
                "root_quat_order",
                "joint_pos",
                "joint_names",
                "fps",
            }
        )
        if reserved:
            raise ValueError(
                f"Trajectory extras cannot overwrite core fields: {reserved}"
            )
        for key, value in normalized_extras.items():
            payload[key] = value
    return payload


def save_trajectory_npz(path: str, traj: np.ndarray, model, fps: float, extras: dict | None = None, debug: dict | None = None) -> str:
    payload = build_trajectory_payload(traj, model, fps, extras=extras)
    payload.update({f"debug__{key}": value for key, value in (debug or {}).items()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **payload)
    return path
