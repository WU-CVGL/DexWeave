import copy

import numpy as np
from scipy.spatial.transform import Rotation as SciRot
from scipy.spatial.transform import Slerp


DEFAULT_TARGET_FPS = 50.0


def _validated_fps(value: float, *, name: str) -> float:
    fps = float(value)
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return fps


def source_fps_from_sequence(sequence_data: dict) -> float:
    dt = float(sequence_data.get("dt", 0.0))
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"sequence_data['dt'] must be positive and finite, got {dt}")
    return 1.0 / dt


def retimed_length(
    source_count: int,
    source_fps: float,
    target_fps: float = DEFAULT_TARGET_FPS,
) -> int:
    source_count = int(source_count)
    if source_count <= 1:
        return max(0, source_count)
    source_fps = _validated_fps(source_fps, name="source_fps")
    target_fps = _validated_fps(target_fps, name="target_fps")
    duration_sec = float(source_count - 1) / source_fps
    return int(np.floor(duration_sec * target_fps + 1e-12)) + 1


def retimed_source_indices(
    source_count: int,
    source_fps: float,
    target_fps: float = DEFAULT_TARGET_FPS,
) -> np.ndarray:
    source_count = int(source_count)
    source_fps = _validated_fps(source_fps, name="source_fps")
    target_fps = _validated_fps(target_fps, name="target_fps")
    out_count = retimed_length(source_count, source_fps, target_fps)
    if source_count <= 0:
        return np.zeros((0,), dtype=float)
    if source_count == 1:
        return np.zeros((1,), dtype=float)
    return np.arange(out_count, dtype=float) * (source_fps / target_fps)


def retimed_window_bounds(
    source_indices: np.ndarray,
    start_frame: int,
    end_frame_exclusive: int,
) -> tuple[int, int]:
    src = np.asarray(source_indices, dtype=float).reshape(-1)
    if src.size <= 0:
        return 0, 0
    start = float(max(0, int(start_frame)))
    end_exclusive = max(int(end_frame_exclusive), int(start_frame) + 1)
    end_inclusive = float(end_exclusive - 1)
    lo = int(np.searchsorted(src, start, side="left"))
    hi = int(np.searchsorted(src, end_inclusive, side="right"))
    lo = min(max(lo, 0), src.size - 1)
    hi = min(max(hi, lo + 1), src.size)
    return lo, hi


def retime_sequence_data(
    sequence_data: dict,
    target_fps: float = DEFAULT_TARGET_FPS,
    source_indices: np.ndarray | None = None,
) -> tuple[dict, np.ndarray]:
    source_count = _infer_sequence_length(sequence_data)
    source_fps = source_fps_from_sequence(sequence_data)
    target_fps = _validated_fps(target_fps, name="target_fps")
    src_idx = (
        retimed_source_indices(source_count, source_fps, target_fps)
        if source_indices is None
        else np.asarray(source_indices, dtype=float).reshape(-1)
    )
    out = _retime_value(sequence_data, source_count, src_idx)
    if isinstance(out, dict):
        out["dt"] = 1.0 / target_fps
        out["fps"] = float(target_fps)
        out["source_fps"] = float(source_fps)
        out["resample_ratio"] = float(target_fps / source_fps)
        out["retime_source_indices"] = src_idx.copy()
        out["source_frame_count"] = int(source_count)
        out["retimed_frame_count"] = int(src_idx.size)
    return out, src_idx


def slice_sequence_data(sequence_data: dict, start: int, end: int) -> dict:
    count = _infer_sequence_length(sequence_data)
    start_i = min(max(0, int(start)), max(count - 1, 0))
    end_i = min(max(start_i + 1, int(end)), count)
    out = _slice_value(sequence_data, count, start_i, end_i)
    if isinstance(out, dict):
        if "retime_source_indices" in out:
            out["retime_source_indices"] = np.asarray(out["retime_source_indices"], dtype=float).copy()
        out["retimed_frame_count"] = int(end_i - start_i)
    return out


def _infer_sequence_length(sequence_data: dict) -> int:
    pelvis = sequence_data.get("pelvis_T", None)
    if pelvis is None:
        raise ValueError("sequence_data is missing pelvis_T")
    arr = np.asarray(pelvis)
    if arr.ndim < 1:
        raise ValueError("sequence_data['pelvis_T'] must be a sequence")
    return int(arr.shape[0])


def _retime_value(value, source_count: int, src_idx: np.ndarray):
    if isinstance(value, dict):
        return {key: _retime_value(child, source_count, src_idx) for key, child in value.items()}
    if value is None:
        return None
    if not isinstance(value, np.ndarray):
        return copy.deepcopy(value)

    arr = np.asarray(value)
    if arr.ndim == 3 and arr.shape[0] == source_count and arr.shape[1:] == (4, 4):
        return _interp_pose_axis0(arr, src_idx)
    if arr.ndim == 4 and arr.shape[1] == source_count and arr.shape[-2:] == (4, 4):
        out = np.zeros((arr.shape[0], src_idx.size, 4, 4), dtype=float)
        for obj_idx in range(arr.shape[0]):
            out[obj_idx] = _interp_pose_axis0(arr[obj_idx], src_idx)
        return out
    if arr.ndim >= 1 and arr.shape[0] == source_count and np.issubdtype(arr.dtype, np.number):
        return _interp_numeric_axis(arr, src_idx, axis=0)
    if arr.ndim >= 2 and arr.shape[1] == source_count and np.issubdtype(arr.dtype, np.number):
        return _interp_numeric_axis(arr, src_idx, axis=1)
    if arr.ndim >= 1 and arr.shape[0] == source_count and np.issubdtype(arr.dtype, np.bool_):
        return _sample_discrete_axis(arr, src_idx, axis=0)
    if arr.ndim >= 2 and arr.shape[1] == source_count and np.issubdtype(arr.dtype, np.bool_):
        return _sample_discrete_axis(arr, src_idx, axis=1)
    return arr.copy()


def _slice_value(value, count: int, start: int, end: int):
    if isinstance(value, dict):
        return {key: _slice_value(child, count, start, end) for key, child in value.items()}
    if value is None:
        return None
    if not isinstance(value, np.ndarray):
        return copy.deepcopy(value)
    arr = np.asarray(value)
    if arr.ndim >= 1 and arr.shape[0] == count:
        return arr[start:end].copy()
    if arr.ndim >= 2 and arr.shape[1] == count:
        return arr[:, start:end].copy()
    return arr.copy()


def _interp_numeric_axis(arr: np.ndarray, src_idx: np.ndarray, axis: int) -> np.ndarray:
    data = np.asarray(arr, dtype=float)
    moved = np.moveaxis(data, axis, 0)
    x = np.arange(moved.shape[0], dtype=float)
    flat = moved.reshape(moved.shape[0], -1)
    out_flat = np.zeros((src_idx.size, flat.shape[1]), dtype=float)
    for col in range(flat.shape[1]):
        out_flat[:, col] = np.interp(src_idx, x, flat[:, col])
    out = out_flat.reshape((src_idx.size,) + moved.shape[1:])
    return np.moveaxis(out, 0, axis)


def _sample_discrete_axis(
    arr: np.ndarray,
    src_idx: np.ndarray,
    axis: int,
) -> np.ndarray:
    data = np.asarray(arr)
    if data.shape[axis] <= 0:
        shape = list(data.shape)
        shape[axis] = int(src_idx.size)
        return np.empty(shape, dtype=data.dtype)
    indices = np.rint(np.asarray(src_idx, dtype=float)).astype(int)
    indices = np.clip(indices, 0, data.shape[axis] - 1)
    return np.take(data, indices, axis=axis)


def _interp_pose_axis0(poses: np.ndarray, src_idx: np.ndarray) -> np.ndarray:
    mats = np.asarray(poses, dtype=float)
    if mats.shape[0] <= 0:
        return np.zeros((0, 4, 4), dtype=float)
    if mats.shape[0] == 1:
        return np.repeat(mats[:1], src_idx.size, axis=0)

    x = np.arange(mats.shape[0], dtype=float)
    out = np.repeat(np.eye(4, dtype=float)[None, :, :], src_idx.size, axis=0)
    for axis in range(3):
        out[:, axis, 3] = np.interp(src_idx, x, mats[:, axis, 3])
    rotations = SciRot.from_matrix(mats[:, :3, :3])
    slerp = Slerp(x, rotations)
    out[:, :3, :3] = slerp(np.clip(src_idx, x[0], x[-1])).as_matrix()
    return out
