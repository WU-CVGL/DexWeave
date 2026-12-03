from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pinocchio as pin


Array = np.ndarray


def _as_vec3(value) -> Array:
    return np.asarray(value, dtype=float).reshape(3)


def _safe_unit(value) -> Array | None:
    vec = np.asarray(value, dtype=float).reshape(3)
    n = float(np.linalg.norm(vec))
    if n < 1e-12:
        return None
    return vec / n


def axis_geodesic_error_jacobian(axis: Array, target_axis: Array, antipodal_axis: Array | None = None) -> tuple[Array, Array]:
    """Return the directed S2 log error and its derivative with respect to ``axis``."""
    raw_axis = _as_vec3(axis)
    axis_norm = float(np.linalg.norm(raw_axis))
    target = _safe_unit(target_axis)
    if not np.isfinite(axis_norm) or axis_norm <= 1e-12 or target is None:
        raise ValueError("Geodesic axis alignment requires finite non-zero axes")
    current = raw_axis / axis_norm
    dot = float(np.clip(np.dot(current, target), -1.0, 1.0))
    cross = np.cross(current, target)
    sine = float(np.linalg.norm(cross))
    tangent_projection = np.eye(3, dtype=float) - np.outer(current, current)
    if sine > 1e-12:
        angle = float(np.arctan2(sine, dot))
        rotation_axis = cross / sine
        error = -angle * rotation_axis
        error_wrt_rotation = (1.0 - angle * dot / sine) * np.outer(rotation_axis, rotation_axis) - (angle / sine) * (np.outer(current, target) - dot * np.eye(3, dtype=float))
    elif dot >= 0.0:
        error = np.zeros((3,), dtype=float)
        error_wrt_rotation = tangent_projection
    else:
        branch = None if antipodal_axis is None else tangent_projection @ _as_vec3(antipodal_axis)
        if branch is None or float(np.linalg.norm(branch)) <= 1e-12:
            basis = np.eye(3, dtype=float)[int(np.argmin(np.abs(current)))]
            branch = tangent_projection @ basis
        rotation_axis = branch / np.linalg.norm(branch)
        if sine > 0.0 and float(np.dot(rotation_axis, cross)) < 0.0:
            rotation_axis = -rotation_axis
        error = -np.pi * rotation_axis
        error_wrt_rotation = tangent_projection
    normalized_axis_jacobian = tangent_projection / axis_norm
    return error, error_wrt_rotation @ pin.skew(current) @ normalized_axis_jacobian


def _point_jacobian_world(J6: Array, R_frame: Array, local_offset) -> Array:
    J6 = np.asarray(J6, dtype=float)
    if local_offset is None:
        return np.asarray(J6[:3, :], dtype=float)
    offset_local = np.asarray(local_offset, dtype=float).reshape(3)
    if float(np.linalg.norm(offset_local)) < 1e-12:
        return np.asarray(J6[:3, :], dtype=float)
    offset_world = np.asarray(R_frame, dtype=float) @ offset_local
    return np.asarray(J6[:3, :], dtype=float) - pin.skew(offset_world) @ np.asarray(J6[3:, :], dtype=float)


@dataclass
class TaskEval:
    residual: Array
    jacobian: Array


class Task:
    def evaluate(self, model, data, q: Array) -> TaskEval:
        raise NotImplementedError


@dataclass
class FramePositionTask(Task):
    frame_id: int
    target: Array
    weight: float
    blocked_v_indices: Array | None = None

    def evaluate(self, model, data, q: Array) -> TaskEval:
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        scale = float(np.sqrt(2.0 * self.weight))
        pos = np.asarray(data.oMf[int(self.frame_id)].translation, dtype=float)
        J6 = pin.computeFrameJacobian(model, data, q, int(self.frame_id), pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        J = np.asarray(J6[:3, :], dtype=float).copy()
        if self.blocked_v_indices is not None:
            J[:, np.asarray(self.blocked_v_indices, dtype=int).reshape(-1)] = 0.0
        return TaskEval(scale * (pos - np.asarray(self.target, dtype=float).reshape(3)), scale * J)


@dataclass
class FramePointTask(Task):
    frame_id: int
    local_offset: Array
    target: Array
    weight: float
    blocked_v_indices: Array | None = None

    def evaluate(self, model, data, q: Array) -> TaskEval:
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        scale = float(np.sqrt(2.0 * self.weight))
        M = data.oMf[int(self.frame_id)]
        local = _as_vec3(self.local_offset)
        pos = np.asarray(M.translation, dtype=float) + np.asarray(M.rotation, dtype=float) @ local
        J6 = pin.computeFrameJacobian(model, data, q, int(self.frame_id), pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        Jp = _point_jacobian_world(J6, M.rotation, local)
        if self.blocked_v_indices is not None:
            Jp[:, np.asarray(self.blocked_v_indices, dtype=int).reshape(-1)] = 0.0
        return TaskEval(scale * (pos - np.asarray(self.target, dtype=float).reshape(3)), scale * Jp)


@dataclass
class FrameRelativePointTask(Task):
    frame_id: int
    reference_frame_id: int
    local_offset: Array
    reference_local_offset: Array
    target_local: Array
    weight: float

    def evaluate(self, model, data, q: Array) -> TaskEval:
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        scale = float(np.sqrt(2.0 * self.weight))
        moving_M = data.oMf[int(self.frame_id)]
        reference_M = data.oMf[int(self.reference_frame_id)]
        moving_local = _as_vec3(self.local_offset)
        reference_local = _as_vec3(self.reference_local_offset)
        moving_pos = (
            np.asarray(moving_M.translation, dtype=float)
            + np.asarray(moving_M.rotation, dtype=float) @ moving_local
        )
        reference_pos = (
            np.asarray(reference_M.translation, dtype=float)
            + np.asarray(reference_M.rotation, dtype=float) @ reference_local
        )
        reference_R = np.asarray(reference_M.rotation, dtype=float)
        delta = moving_pos - reference_pos
        relative_point = reference_R.T @ delta

        moving_J6 = pin.computeFrameJacobian(
            model,
            data,
            q,
            int(self.frame_id),
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        reference_J6 = pin.computeFrameJacobian(
            model,
            data,
            q,
            int(self.reference_frame_id),
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        moving_Jp = _point_jacobian_world(moving_J6, moving_M.rotation, moving_local)
        reference_Jp = _point_jacobian_world(
            reference_J6,
            reference_M.rotation,
            reference_local,
        )
        reference_Jw = np.asarray(reference_J6[3:, :], dtype=float)
        J_relative = reference_R.T @ (
            moving_Jp
            - reference_Jp
            + pin.skew(delta) @ reference_Jw
        )
        return TaskEval(
            scale
            * (
                relative_point
                - np.asarray(self.target_local, dtype=float).reshape(3)
            ),
            scale * J_relative,
        )


@dataclass
class FrameBendDirectionTask(Task):
    shoulder_frame_id: int
    elbow_frame_id: int
    endpoint_frame_id: int
    target_direction: Array
    weight: float
    blocked_v_indices: Array | None = None
    antipodal_axis: Array | None = None

    @staticmethod
    def _radial_and_jacobian(shoulder: Array, elbow: Array, endpoint: Array, shoulder_jacobian: Array, elbow_jacobian: Array, endpoint_jacobian: Array) -> tuple[Array, Array]:
        chord = np.asarray(endpoint, dtype=float).reshape(3) - np.asarray(shoulder, dtype=float).reshape(3)
        chord_norm = float(np.linalg.norm(chord))
        if not np.isfinite(chord_norm) or chord_norm <= 1e-9:
            raise ValueError("Bend-direction task requires distinct shoulder and endpoint points")
        chord_direction = chord / chord_norm
        chord_jacobian = (np.eye(3, dtype=float) - np.outer(chord_direction, chord_direction)) @ (np.asarray(endpoint_jacobian, dtype=float) - np.asarray(shoulder_jacobian, dtype=float)) / chord_norm
        upper = np.asarray(elbow, dtype=float).reshape(3) - np.asarray(shoulder, dtype=float).reshape(3)
        upper_jacobian = np.asarray(elbow_jacobian, dtype=float) - np.asarray(shoulder_jacobian, dtype=float)
        axial = float(np.dot(chord_direction, upper))
        axial_jacobian = upper.reshape(1, 3) @ chord_jacobian + chord_direction.reshape(1, 3) @ upper_jacobian
        radial = upper - axial * chord_direction
        radial_jacobian = upper_jacobian - axial * chord_jacobian - chord_direction.reshape(3, 1) @ axial_jacobian
        if not np.all(np.isfinite(radial)) or not np.all(np.isfinite(radial_jacobian)):
            raise ValueError("Bend-vector task produced non-finite geometry")
        return radial, radial_jacobian

    @staticmethod
    def _direction_and_jacobian(shoulder: Array, elbow: Array, endpoint: Array, shoulder_jacobian: Array, elbow_jacobian: Array, endpoint_jacobian: Array) -> tuple[Array, Array]:
        radial, radial_jacobian = FrameBendDirectionTask._radial_and_jacobian(shoulder, elbow, endpoint, shoulder_jacobian, elbow_jacobian, endpoint_jacobian)
        radial_norm_squared = float(np.dot(radial, radial))
        if not np.isfinite(radial_norm_squared):
            raise ValueError("Bend-direction task produced a non-finite radial arm vector")
        radial_scale = float(np.sqrt(radial_norm_squared + 1e-12))
        direction = radial / radial_scale
        direction_jacobian = (np.eye(3, dtype=float) / radial_scale - np.outer(radial, radial) / (radial_scale ** 3)) @ radial_jacobian
        return direction, direction_jacobian

    def evaluate(self, model, data, q: Array) -> TaskEval:
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        target = _safe_unit(self.target_direction)
        if target is None:
            raise ValueError("Bend-direction task requires a non-zero target direction")
        frame_ids = (int(self.shoulder_frame_id), int(self.elbow_frame_id), int(self.endpoint_frame_id))
        positions = [np.asarray(data.oMf[frame_id].translation, dtype=float) for frame_id in frame_ids]
        jacobians = [np.asarray(pin.computeFrameJacobian(model, data, q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :], dtype=float) for frame_id in frame_ids]
        direction, jacobian = self._direction_and_jacobian(*positions, *jacobians)
        error, error_wrt_direction = axis_geodesic_error_jacobian(direction, target, self.antipodal_axis)
        if self.blocked_v_indices is not None:
            jacobian[:, np.asarray(self.blocked_v_indices, dtype=int).reshape(-1)] = 0.0
        scale = float(np.sqrt(self.weight))
        return TaskEval(scale * error, scale * (error_wrt_direction @ jacobian))


@dataclass
class FrameBendBranchTask(Task):
    """Track the directed bend phase after transporting it between leg axes."""

    shoulder_frame_id: int
    elbow_frame_id: int
    endpoint_frame_id: int
    target_leg_axis: Array
    target_bend_direction: Array
    weight: float
    blocked_v_indices: Array | None = None
    branch_only: bool = False
    bend_local_axis: Array | None = None

    @staticmethod
    def _transported_direction_and_jacobian(target_leg_axis: Array, target_bend_direction: Array, shoulder: Array, endpoint: Array, shoulder_jacobian: Array, endpoint_jacobian: Array) -> tuple[Array, Array, Array]:
        source_axis = _safe_unit(target_leg_axis)
        if source_axis is None:
            raise ValueError("Bend-branch task requires a non-zero target leg axis")
        source_bend = np.asarray(target_bend_direction, dtype=float).reshape(3).copy()
        source_bend -= float(np.dot(source_bend, source_axis)) * source_axis
        source_bend = _safe_unit(source_bend)
        if source_bend is None:
            raise ValueError("Bend-branch task requires a target bend direction transverse to the target leg axis")
        shoulder = np.asarray(shoulder, dtype=float).reshape(3)
        endpoint = np.asarray(endpoint, dtype=float).reshape(3)
        shoulder_jacobian = np.asarray(shoulder_jacobian, dtype=float)
        endpoint_jacobian = np.asarray(endpoint_jacobian, dtype=float)
        chord = endpoint - shoulder
        chord_norm = float(np.linalg.norm(chord))
        if not np.isfinite(chord_norm) or chord_norm <= 1e-9:
            raise ValueError("Bend-branch task requires distinct shoulder and endpoint points")
        robot_axis = chord / chord_norm
        robot_axis_jacobian = (np.eye(3, dtype=float) - np.outer(robot_axis, robot_axis)) @ (endpoint_jacobian - shoulder_jacobian) / chord_norm
        denominator = 1.0 + float(np.dot(source_axis, robot_axis))
        if not np.isfinite(denominator) or denominator <= 1e-6:
            raise ValueError("Bend-branch task cannot transport between antipodal leg axes")
        bend_dot = float(np.dot(source_bend, robot_axis))
        bend_dot_jacobian = source_bend.reshape(1, 3) @ robot_axis_jacobian
        denominator_jacobian = source_axis.reshape(1, 3) @ robot_axis_jacobian
        transport_scale = bend_dot / denominator
        transport_scale_jacobian = (denominator * bend_dot_jacobian - bend_dot * denominator_jacobian) / (denominator * denominator)
        transported_raw = source_bend - transport_scale * (source_axis + robot_axis)
        transported_raw_jacobian = -(source_axis + robot_axis).reshape(3, 1) @ transport_scale_jacobian - transport_scale * robot_axis_jacobian
        transported_norm = float(np.linalg.norm(transported_raw))
        if not np.isfinite(transported_norm) or transported_norm <= 1e-9:
            raise ValueError("Bend-branch task produced a degenerate transported direction")
        transported = transported_raw / transported_norm
        transported_jacobian = (np.eye(3, dtype=float) - np.outer(transported, transported)) @ transported_raw_jacobian / transported_norm
        return transported, transported_jacobian, robot_axis

    @staticmethod
    def _error_and_jacobian(target_leg_axis: Array, target_bend_direction: Array, shoulder: Array, elbow: Array, endpoint: Array, shoulder_jacobian: Array, elbow_jacobian: Array, endpoint_jacobian: Array, bend_direction: Array | None = None, bend_jacobian: Array | None = None) -> tuple[Array, Array]:
        if bend_direction is None:
            bend_direction, bend_jacobian = FrameBendDirectionTask._direction_and_jacobian(shoulder, elbow, endpoint, shoulder_jacobian, elbow_jacobian, endpoint_jacobian)
        elif bend_jacobian is None:
            raise ValueError("A supplied bend direction requires its analytical Jacobian")
        transported, transported_jacobian, robot_axis = FrameBendBranchTask._transported_direction_and_jacobian(target_leg_axis, target_bend_direction, shoulder, endpoint, shoulder_jacobian, endpoint_jacobian)
        chord = np.asarray(endpoint, dtype=float).reshape(3) - np.asarray(shoulder, dtype=float).reshape(3)
        chord_norm = float(np.linalg.norm(chord))
        robot_axis_jacobian = (np.eye(3, dtype=float) - np.outer(robot_axis, robot_axis)) @ (np.asarray(endpoint_jacobian, dtype=float) - np.asarray(shoulder_jacobian, dtype=float)) / chord_norm
        cosine = float(np.dot(transported, bend_direction))
        sine = float(np.dot(robot_axis, np.cross(transported, bend_direction)))
        denominator = cosine * cosine + sine * sine
        if not np.isfinite(denominator) or denominator <= 1e-12:
            raise ValueError("Bend-branch task produced a degenerate phase")
        cosine_jacobian = transported.reshape(1, 3) @ bend_jacobian + bend_direction.reshape(1, 3) @ transported_jacobian
        sine_jacobian = np.cross(robot_axis, transported).reshape(1, 3) @ bend_jacobian + np.cross(bend_direction, robot_axis).reshape(1, 3) @ transported_jacobian + np.cross(transported, bend_direction).reshape(1, 3) @ robot_axis_jacobian
        return np.asarray([np.arctan2(sine, cosine)], dtype=float), (cosine * sine_jacobian - sine * cosine_jacobian) / denominator

    @staticmethod
    def _branch_error_and_jacobian(target_leg_axis: Array, target_bend_direction: Array, shoulder: Array, elbow: Array, endpoint: Array, shoulder_jacobian: Array, elbow_jacobian: Array, endpoint_jacobian: Array, bend_direction: Array | None = None, bend_jacobian: Array | None = None) -> tuple[Array, Array]:
        phase_error, phase_jacobian = FrameBendBranchTask._error_and_jacobian(target_leg_axis, target_bend_direction, shoulder, elbow, endpoint, shoulder_jacobian, elbow_jacobian, endpoint_jacobian, bend_direction, bend_jacobian)
        phase = float(phase_error[0])
        if abs(phase) <= 0.5 * np.pi:
            return np.zeros((1,), dtype=float), np.zeros_like(phase_jacobian)
        return np.asarray([phase - np.copysign(0.5 * np.pi, phase)], dtype=float), phase_jacobian

    def evaluate(self, model, data, q: Array) -> TaskEval:
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        frame_ids = (int(self.shoulder_frame_id), int(self.elbow_frame_id), int(self.endpoint_frame_id))
        positions = [np.asarray(data.oMf[frame_id].translation, dtype=float) for frame_id in frame_ids]
        jacobians = [np.asarray(pin.computeFrameJacobian(model, data, q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :], dtype=float) for frame_id in frame_ids]
        residual = self._branch_error_and_jacobian if self.branch_only else self._error_and_jacobian
        bend, bend_jacobian = None, None
        if self.bend_local_axis is not None:
            bend = np.asarray(data.oMf[frame_ids[1]].rotation, dtype=float) @ _as_vec3(self.bend_local_axis)
            bend_jacobian = -pin.skew(bend) @ np.asarray(pin.computeFrameJacobian(model, data, q, frame_ids[1], pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[3:, :], dtype=float)
        error, jacobian = residual(self.target_leg_axis, self.target_bend_direction, *positions, *jacobians, bend, bend_jacobian)
        if self.blocked_v_indices is not None:
            jacobian[:, np.asarray(self.blocked_v_indices, dtype=int).reshape(-1)] = 0.0
        scale = float(np.sqrt(self.weight))
        return TaskEval(scale * error, scale * jacobian)


@dataclass
class FrameHeightTask(Task):
    frame_id: int
    target_z: float
    weight: float
    local_offset: Array | None = None
    minimum: bool = False
    blocked_v_indices: Array | None = None

    def evaluate(self, model, data, q: Array) -> TaskEval:
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        scale = float(np.sqrt(2.0 * self.weight))
        M = data.oMf[int(self.frame_id)]
        local = None if self.local_offset is None else _as_vec3(self.local_offset)
        if local is None:
            pos = np.asarray(M.translation, dtype=float)
        else:
            pos = np.asarray(M.translation, dtype=float) + np.asarray(M.rotation, dtype=float) @ local
        J6 = pin.computeFrameJacobian(model, data, q, int(self.frame_id), pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        Jp = _point_jacobian_world(J6, M.rotation, np.zeros(3, dtype=float) if local is None else local)
        if self.blocked_v_indices is not None:
            Jp[:, np.asarray(self.blocked_v_indices, dtype=int).reshape(-1)] = 0.0
        error = float(pos[2]) - float(self.target_z)
        if self.minimum and error >= 0.0:
            return TaskEval(np.zeros((1,), dtype=float), np.zeros((1, model.nv), dtype=float))
        return TaskEval(scale * np.asarray([error], dtype=float), scale * Jp[2:3, :])


@dataclass
class FrameAxisTask(Task):
    frame_id: int
    local_axis: Array
    target_axis: Array
    weight: float
    blocked_v_indices: Array | None = None
    antipodal_axis: Array | None = None

    def evaluate(self, model, data, q: Array) -> TaskEval:
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        local = _safe_unit(self.local_axis)
        if local is None or _safe_unit(self.target_axis) is None:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        scale = float(np.sqrt(self.weight))
        M = data.oMf[int(self.frame_id)]
        axis = np.asarray(M.rotation, dtype=float) @ local
        J6 = pin.computeFrameJacobian(model, data, q, int(self.frame_id), pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        J_axis = -pin.skew(axis) @ np.asarray(J6[3:, :], dtype=float)
        error, error_wrt_axis = axis_geodesic_error_jacobian(axis, self.target_axis, self.antipodal_axis)
        jacobian = error_wrt_axis @ J_axis
        if self.blocked_v_indices is not None:
            jacobian[:, np.asarray(self.blocked_v_indices, dtype=int).reshape(-1)] = 0.0
        return TaskEval(scale * error, scale * jacobian)


@dataclass
class FrameAxisLineTask(Task):
    frame_id: int
    local_axis: Array
    target_axis: Array
    weight: float
    blocked_v_indices: Array | None = None

    def evaluate(self, model, data, q: Array) -> TaskEval:
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        local = _safe_unit(self.local_axis)
        target = _safe_unit(self.target_axis)
        if local is None or target is None:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        scale = float(np.sqrt(self.weight))
        M = data.oMf[int(self.frame_id)]
        axis = np.asarray(M.rotation, dtype=float) @ local
        J6 = pin.computeFrameJacobian(model, data, q, int(self.frame_id), pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        J_axis = -pin.skew(axis) @ np.asarray(J6[3:, :], dtype=float)
        if self.blocked_v_indices is not None:
            J_axis[:, np.asarray(self.blocked_v_indices, dtype=int).reshape(-1)] = 0.0
        return TaskEval(scale * np.cross(axis, target), scale * (-pin.skew(target) @ J_axis))


@dataclass
class FrameRelativeAxisTask(Task):
    frame_id: int
    reference_frame_id: int
    local_axis: Array
    target_axis_local: Array
    weight: float
    blocked_v_indices: Array | None = None
    antipodal_axis_local: Array | None = None

    def evaluate(self, model, data, q: Array) -> TaskEval:
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        local = _safe_unit(self.local_axis)
        if local is None or _safe_unit(self.target_axis_local) is None:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        moving_M = data.oMf[int(self.frame_id)]
        reference_M = data.oMf[int(self.reference_frame_id)]
        axis_world = np.asarray(moving_M.rotation, dtype=float) @ local
        reference_R = np.asarray(reference_M.rotation, dtype=float)
        moving_J6 = pin.computeFrameJacobian(model, data, q, int(self.frame_id), pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        reference_J6 = pin.computeFrameJacobian(model, data, q, int(self.reference_frame_id), pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        axis_local = reference_R.T @ axis_world
        J_relative = reference_R.T @ pin.skew(axis_world) @ (np.asarray(reference_J6[3:, :], dtype=float) - np.asarray(moving_J6[3:, :], dtype=float))
        error, error_wrt_axis = axis_geodesic_error_jacobian(axis_local, self.target_axis_local, self.antipodal_axis_local)
        jacobian = error_wrt_axis @ J_relative
        if self.blocked_v_indices is not None:
            jacobian[:, np.asarray(self.blocked_v_indices, dtype=int).reshape(-1)] = 0.0
        scale = float(np.sqrt(self.weight))
        return TaskEval(scale * error, scale * jacobian)


@dataclass
class JointPostureTask(Task):
    q_indices: Array
    target: Array
    weights: Array
    q_to_v: Array
    wrap: bool = False

    def evaluate(self, model, data, q: Array) -> TaskEval:
        q_idx = np.asarray(self.q_indices, dtype=int).reshape(-1)
        if q_idx.size == 0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        weights = np.asarray(self.weights, dtype=float).reshape(-1)
        if weights.size == 1:
            weights = np.full((q_idx.size,), float(weights[0]), dtype=float)
        if weights.size != q_idx.size:
            raise ValueError("JointPostureTask weights must match q_indices")
        active = weights > 0.0
        if not np.any(active):
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        q_idx = q_idx[active]
        weights = weights[active]
        target = np.asarray(self.target, dtype=float).reshape(-1)[active]
        err = np.asarray(q[q_idx], dtype=float) - target
        if self.wrap:
            err = (err + np.pi) % (2.0 * np.pi) - np.pi
        scale = np.sqrt(2.0 * weights)
        J = np.zeros((q_idx.size, model.nv), dtype=float)
        v_idx = np.asarray(self.q_to_v, dtype=int)[q_idx]
        valid = v_idx >= 0
        J[np.arange(q_idx.size)[valid], v_idx[valid]] = 1.0
        return TaskEval(scale * err, scale[:, None] * J)


@dataclass
class JointCouplingTask(Task):
    source_q_idx: int
    target_q_idx: int
    multiplier: float
    offset: float
    weight: float
    q_to_v: Array

    def evaluate(self, model, data, q: Array) -> TaskEval:
        del data
        if self.weight <= 0.0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        src_q = int(self.source_q_idx)
        tgt_q = int(self.target_q_idx)
        if src_q < 0 or tgt_q < 0 or src_q >= model.nq or tgt_q >= model.nq:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        q_to_v = np.asarray(self.q_to_v, dtype=int)
        src_v = int(q_to_v[src_q]) if src_q < q_to_v.size else -1
        tgt_v = int(q_to_v[tgt_q]) if tgt_q < q_to_v.size else -1
        if src_v < 0 or tgt_v < 0:
            return TaskEval(np.zeros((0,), dtype=float), np.zeros((0, model.nv), dtype=float))
        scale = float(np.sqrt(2.0 * self.weight))
        err = float(q[tgt_q] - (float(self.multiplier) * q[src_q] + float(self.offset)))
        J = np.zeros((1, model.nv), dtype=float)
        J[0, tgt_v] = 1.0
        J[0, src_v] = -float(self.multiplier)
        return TaskEval(scale * np.asarray([err], dtype=float), scale * J)


@dataclass
class LinearVelocityTask(Task):
    v_indices: Array
    target_delta: Array
    weights: Array

    def evaluate(self, model, data, q: Array) -> TaskEval:
        # This task is evaluated against the current linearization variable by
        # the solver, so it contributes no residual at q. It is kept as a typed
        # hook for callers that need constant Jacobian rows.
        v_idx = np.asarray(self.v_indices, dtype=int).reshape(-1)
        weights = np.asarray(self.weights, dtype=float).reshape(-1)
        if weights.size == 1:
            weights = np.full((v_idx.size,), float(weights[0]), dtype=float)
        active = weights > 0.0
        v_idx = v_idx[active]
        weights = weights[active]
        target = np.asarray(self.target_delta, dtype=float).reshape(-1)[active]
        scale = np.sqrt(2.0 * weights)
        J = np.zeros((v_idx.size, model.nv), dtype=float)
        J[np.arange(v_idx.size), v_idx] = 1.0
        return TaskEval(-scale * target, scale[:, None] * J)

__all__ = [
    "axis_geodesic_error_jacobian",
    "FrameAxisLineTask",
    "FrameAxisTask",
    "FrameBendBranchTask",
    "FrameBendDirectionTask",
    "FrameHeightTask",
    "FramePointTask",
    "FrameRelativeAxisTask",
    "FrameRelativePointTask",
    "FramePositionTask",
    "JointCouplingTask",
    "JointPostureTask",
    "LinearVelocityTask",
]
