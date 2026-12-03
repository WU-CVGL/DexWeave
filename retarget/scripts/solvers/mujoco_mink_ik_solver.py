from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import mink
import hppfcl
from geometry._collision_batch import contact_arrays, point_jacobians
import mujoco
import numpy as np
import pinocchio as pin
import qpsolvers
from mink.limits.limit import Constraint, Limit
from mink.tasks.task import Objective, Task as MinkTask

from solvers.task_ik_solver import (
    axis_geodesic_error_jacobian,
    FrameAxisLineTask,
    FrameAxisTask,
    FrameBendBranchTask,
    FrameBendDirectionTask,
    FrameHeightTask,
    FramePointTask,
    FrameRelativeAxisTask,
    FrameRelativePointTask,
    FramePositionTask,
    JointCouplingTask,
    JointPostureTask,
    LinearVelocityTask,
)
from robot.build_stage12_mujoco_model import validate_stage12_mujoco_model
from geometry.material_geometry import COLLISION_QUERY_TOLERANCE_M


Array = np.ndarray
COLLISION_FEASIBILITY_COMPARISON_EPSILON_M = 1e-9
COLLISION_RECOVERY_PROGRESS_TOLERANCE_M = 1e-5
NONLINEAR_FEASIBILITY_PROJECTION_MAX_ITERS = 12
OMOMO_MATERIAL_SDF_NUMERICAL_TOLERANCE_M = 1e-5
OBJECT_SDF_QUERY_DISTANCE_M = 0.020


def integrate_configuration(model: mujoco.MjModel, q_before: Array, velocity: Array, dt: float) -> Array:
    """Integrate before geometry queries while preserving every zero-velocity coordinate exactly."""
    q_trial = np.asarray(q_before, dtype=float).copy()
    mujoco.mj_integratePos(model, q_trial, velocity, dt)
    for joint_id in range(int(model.njnt)):
        joint_type, q_address, v_address = int(model.jnt_type[joint_id]), int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            if np.all(velocity[v_address:v_address + 3] == 0.0):
                q_trial[q_address:q_address + 3] = q_before[q_address:q_address + 3]
            if np.all(velocity[v_address + 3:v_address + 6] == 0.0):
                q_trial[q_address + 3:q_address + 7] = q_before[q_address + 3:q_address + 7]
        elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            if np.all(velocity[v_address:v_address + 3] == 0.0):
                q_trial[q_address:q_address + 4] = q_before[q_address:q_address + 4]
        elif velocity[v_address] == 0.0:
            q_trial[q_address] = q_before[q_address]
    return q_trial


def _quat_wxyz_to_matrix(q_raw: Array) -> Array:
    q = np.asarray(q_raw, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n <= 1e-12:
        return np.eye(3)
    w, x, y, z = q / n
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _skew(v_raw: Array) -> Array:
    x, y, z = np.asarray(v_raw, dtype=float).reshape(3)
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def _unit(v_raw: Array) -> Array | None:
    v = np.asarray(v_raw, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return None
    return v / n


def _coerce_optional_text(value) -> str | None:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=object).reshape(-1)
        if arr.size == 0 or arr[0] is None:
            return None
        text = str(arr[0]).strip()
    except Exception:
        text = str(value).strip()
    return text or None


def _transform_local_bounds(bounds: Array, T_world_local: Array) -> Array:
    bounds = np.asarray(bounds, dtype=float).reshape(2, 3)
    T = np.asarray(T_world_local, dtype=float).reshape(4, 4)
    lo, hi = bounds
    corners = np.asarray(
        [
            [lo[0], lo[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], hi[1], hi[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], lo[2]],
            [hi[0], hi[1], hi[2]],
        ],
        dtype=float,
    )
    world = corners @ T[:3, :3].T + T[:3, 3]
    return np.stack([np.min(world, axis=0), np.max(world, axis=0)], axis=0)


@dataclass
class MinkIKResult:
    x: Array
    success: bool
    cost: float
    nfev: int
    nit: int
    message: str = ""
    history: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class PrimitiveCollisionShape:
    name: str
    group: str
    body_id: int
    local_a: Array
    local_b: Array
    radius: float
    sample_points_local: Array | None = None
    source_geom_id: int | None = None


def _body_ancestor_velocity_indices(
    model: mujoco.MjModel,
    body_ids: Iterable[int],
) -> Array:
    """Return the exact MuJoCo velocities that can move the given bodies."""
    joint_dof_counts = {
        int(mujoco.mjtJoint.mjJNT_FREE): 6,
        int(mujoco.mjtJoint.mjJNT_BALL): 3,
        int(mujoco.mjtJoint.mjJNT_SLIDE): 1,
        int(mujoco.mjtJoint.mjJNT_HINGE): 1,
    }
    affected: set[int] = set()
    visited_bodies: set[int] = set()
    for body_id_raw in body_ids:
        body_id = int(body_id_raw)
        if body_id < 0 or body_id >= int(model.nbody):
            raise IndexError(f"MuJoCo body index is out of range: {body_id}")
        while body_id > 0 and body_id not in visited_bodies:
            visited_bodies.add(body_id)
            joint_start = int(model.body_jntadr[body_id])
            joint_count = int(model.body_jntnum[body_id])
            for joint_id in range(joint_start, joint_start + joint_count):
                joint_type = int(model.jnt_type[joint_id])
                if joint_type not in joint_dof_counts:
                    raise ValueError(
                        f"Unsupported MuJoCo joint type {joint_type} "
                        f"for joint {joint_id}"
                    )
                dof_start = int(model.jnt_dofadr[joint_id])
                affected.update(
                    range(dof_start, dof_start + joint_dof_counts[joint_type])
                )
            body_id = int(model.body_parentid[body_id])
    return np.asarray(sorted(affected), dtype=int)


class PrimitiveGroundCollisionLimit(Limit):
    nonlinear_feasibility_velocity_indices_configuration_independent = True

    """Hard non-penetration plane for fixed body-primitive samples."""

    def __init__(
        self,
        model: mujoco.MjModel,
        primitives: Sequence[PrimitiveCollisionShape],
        *,
        detection_distance: float = 0.035,
        gain: float = 0.85,
        max_recovery_step: float = 0.0025,
        project_shared_free_root: bool = True,
        margin_specific_backtracking: bool = False,
    ) -> None:
        self.model = model
        self.primitives = tuple(primitives)
        self.detection_distance = float(detection_distance)
        self.gain = float(gain)
        self.max_recovery_step = max(0.0, float(max_recovery_step))
        self.project_shared_free_root = bool(project_shared_free_root)
        self.margin_specific_backtracking = bool(margin_specific_backtracking)
        body_ids = []
        local_points = []
        radii = []
        names = []
        for primitive in self.primitives:
            points = (
                np.asarray(primitive.local_a, dtype=float).reshape(3),
                np.asarray(primitive.local_b, dtype=float).reshape(3),
            )
            if np.allclose(points[0], points[1], atol=1e-12, rtol=0.0):
                points = points[:1]
            for endpoint_idx, point in enumerate(points):
                body_ids.append(int(primitive.body_id))
                local_points.append(point)
                radii.append(float(primitive.radius))
                names.append(f"{primitive.name}:endpoint_{endpoint_idx}")
        self._body_ids = np.asarray(body_ids, dtype=int)
        self._local_points = np.asarray(local_points, dtype=float).reshape(-1, 3)
        self._radii = np.asarray(radii, dtype=float).reshape(-1)
        self._sample_names = tuple(names)
        self.configuration_velocity_indices = _body_ancestor_velocity_indices(
            model,
            self._body_ids,
        )
        self._sample_velocity_indices = tuple(
            _body_ancestor_velocity_indices(model, (int(body_id),))
            for body_id in self._body_ids
        )
        free_joint_ids = np.flatnonzero(np.asarray(model.jnt_type, dtype=int) == int(mujoco.mjtJoint.mjJNT_FREE))
        shared_free_joint_ids = [int(joint_id) for joint_id in free_joint_ids if self._body_ids.size and all(self._body_descends_from(int(body_id), int(model.jnt_bodyid[joint_id])) for body_id in self._body_ids)]
        self._vertical_translation_qpos_index = int(model.jnt_qposadr[shared_free_joint_ids[0]]) + 2 if len(shared_free_joint_ids) == 1 else None
        self._floor_z = np.nan
        self._jac = np.zeros((3, model.nv), dtype=float)
        self._zero_jacr = np.zeros((3, model.nv), dtype=float)
        self.last_stats = self._empty_stats()

    def _body_descends_from(self, body_id: int, ancestor_body_id: int) -> bool:
        while body_id > 0 and body_id != ancestor_body_id:
            body_id = int(self.model.body_parentid[body_id])
        return body_id == ancestor_body_id

    def _empty_stats(self) -> dict:
        return {
            "primitive_count": int(len(self.primitives)),
            "sample_count": int(self._body_ids.size),
            "active_count": 0,
            "violation_count": 0,
            "floor_z_m": float(self._floor_z),
            "min_clearance_m": np.nan,
            "closest_sample": None,
            "detection_distance_m": float(self.detection_distance),
        }

    def set_floor_z(self, floor_z: float | None) -> None:
        try:
            value = float(floor_z)
        except (TypeError, ValueError):
            value = np.nan
        self._floor_z = value if np.isfinite(value) else np.nan
        self.last_stats = self._empty_stats()

    def _sample_points_world(self, data: mujoco.MjData) -> Array:
        if self._body_ids.size == 0:
            return np.zeros((0, 3), dtype=float)
        xpos = np.asarray(data.xpos[self._body_ids], dtype=float).reshape(-1, 3)
        xmat = np.asarray(data.xmat[self._body_ids], dtype=float).reshape(-1, 3, 3)
        return xpos + np.einsum("nij,nj->ni", xmat, self._local_points)

    def clearances(self, configuration: mink.Configuration) -> Array:
        if not np.isfinite(self._floor_z) or self._body_ids.size == 0:
            return np.zeros((0,), dtype=float)
        points = self._sample_points_world(configuration.data)
        return np.asarray(
            points[:, 2] - self._radii - float(self._floor_z),
            dtype=float,
        )

    def margins(self, configuration: mink.Configuration) -> Array:
        return self.clearances(configuration)

    def nonlinear_feasibility_velocity_indices(
        self,
        configuration: mink.Configuration,
    ) -> tuple[Array, ...] | None:
        del configuration
        return self._sample_velocity_indices if self.margin_specific_backtracking else None

    def project_nonlinear_feasible_configuration(self, configuration: mink.Configuration) -> Array:
        """Project onto the ground half-space by translating the shared free root in world Z."""
        q_projected = np.asarray(configuration.q, dtype=float).copy()
        clearances = self.clearances(configuration)
        if clearances.size and self.project_shared_free_root and self._vertical_translation_qpos_index is not None:
            q_projected[self._vertical_translation_qpos_index] += max(0.0, -float(np.min(clearances)))
        return q_projected

    def minimum_margin(self, configuration: mink.Configuration) -> float:
        margins = self.margins(configuration)
        return np.inf if margins.size == 0 else float(np.min(margins))

    def clearance_jacobian(self, configuration: mink.Configuration, sample_idx: int) -> Array:
        sample_idx = int(sample_idx)
        if sample_idx < 0 or sample_idx >= self._body_ids.size:
            raise IndexError(f"Ground collision sample index is out of range: {sample_idx}")
        point_world = self._sample_points_world(configuration.data)[sample_idx]
        self._jac.fill(0.0)
        self._zero_jacr.fill(0.0)
        mujoco.mj_jac(self.model, configuration.data, self._jac, self._zero_jacr, point_world, int(self._body_ids[sample_idx]))
        return np.asarray(self._jac[2], dtype=float).copy()

    def compute_qp_inequalities(
        self,
        configuration: mink.Configuration,
        dt: float,
    ) -> Constraint:
        del dt
        if not np.isfinite(self._floor_z) or self._body_ids.size == 0:
            self.last_stats = self._empty_stats()
            return Constraint()
        points_world = self._sample_points_world(configuration.data)
        clearances = np.asarray(
            points_world[:, 2] - self._radii - float(self._floor_z),
            dtype=float,
        )
        active_indices = np.flatnonzero(
            clearances < float(self.detection_distance)
        )
        rows = []
        bounds = []
        for sample_idx_raw in active_indices:
            sample_idx = int(sample_idx_raw)
            point_world = points_world[sample_idx]
            self._jac.fill(0.0)
            self._zero_jacr.fill(0.0)
            mujoco.mj_jac(
                self.model,
                configuration.data,
                self._jac,
                self._zero_jacr,
                np.asarray(point_world, dtype=float).reshape(3),
                int(self._body_ids[sample_idx]),
            )
            rows.append(-np.asarray(self._jac[2], dtype=float))
            clearance = float(clearances[sample_idx])
            raw_bound = float(self.gain * clearance)
            if clearance >= 0.0:
                bounds.append(raw_bound)
            elif self.max_recovery_step > 0.0:
                bounds.append(max(raw_bound, -float(self.max_recovery_step)))
            else:
                bounds.append(0.0)
        min_idx = int(np.argmin(clearances))
        self.last_stats = {
            "primitive_count": int(len(self.primitives)),
            "sample_count": int(self._body_ids.size),
            "active_count": int(active_indices.size),
            "violation_count": int(np.count_nonzero(clearances < 0.0)),
            "floor_z_m": float(self._floor_z),
            "min_clearance_m": float(clearances[min_idx]),
            "closest_sample": self._sample_names[min_idx],
            "detection_distance_m": float(self.detection_distance),
        }
        if not rows:
            return Constraint()
        return Constraint(
            G=np.asarray(rows, dtype=float).reshape(len(rows), self.model.nv),
            h=np.asarray(bounds, dtype=float).reshape(len(bounds)),
        )

    def margin_jacobian(self, configuration):
        margins = self.margins(configuration)
        return np.asarray([self.clearance_jacobian(configuration, row) for row in range(len(margins))]).reshape(len(margins), self.model.nv)

    def linearized_feasibility_margins(self, configuration):
        margins = self.margins(configuration)
        return margins, self.margin_jacobian(configuration), np.arange(len(margins), dtype=int)


class MujocoGeomGroundCollisionLimit(Limit):
    nonlinear_feasibility_velocity_indices_configuration_independent = True

    """Exact MuJoCo collision-surface ground constraint gated by a capsule broad phase."""

    def __init__(self, model: mujoco.MjModel, geom_groups: Mapping[int, str], *, broadphase: PrimitiveGroundCollisionLimit, detection_distance: float = 0.035, gain: float = 0.85, max_recovery_step: float = 0.0, project_shared_free_root: bool = True, margin_specific_backtracking: bool = False) -> None:
        self.model = model
        self.geom_groups = {int(geom_id): str(group) for geom_id, group in geom_groups.items()}
        self.geom_ids = np.asarray(sorted(self.geom_groups), dtype=int)
        self.broadphase = broadphase
        self.primitives = broadphase.primitives
        self.detection_distance = float(detection_distance)
        self.gain = float(gain)
        self.max_recovery_step = max(0.0, float(max_recovery_step))
        self.project_shared_free_root = bool(project_shared_free_root)
        self.margin_specific_backtracking = bool(margin_specific_backtracking)
        self._body_ids = np.asarray([int(model.geom_bodyid[int(geom_id)]) for geom_id in self.geom_ids], dtype=int)
        self._geom_rbounds = np.asarray([float(model.geom_rbound[int(geom_id)]) for geom_id in self.geom_ids], dtype=float)
        self._geom_slots_by_group = {group: np.asarray([slot for slot, geom_id in enumerate(self.geom_ids.tolist()) if self.geom_groups[int(geom_id)] == group], dtype=int) for group in set(self.geom_groups.values())}
        self._broadphase_sample_groups = np.asarray([str(primitive.group) for primitive in self.broadphase.primitives for _ in ((0,) if np.allclose(primitive.local_a, primitive.local_b, atol=1e-12, rtol=0.0) else (0, 1))], dtype=object)
        self.configuration_velocity_indices = _body_ancestor_velocity_indices(model, self._body_ids)
        self._sample_velocity_indices = tuple(_body_ancestor_velocity_indices(model, (int(body_id),)) for body_id in self._body_ids)
        free_joint_ids = np.flatnonzero(np.asarray(model.jnt_type, dtype=int) == int(mujoco.mjtJoint.mjJNT_FREE))
        shared_free_joint_ids = [int(joint_id) for joint_id in free_joint_ids if self._body_ids.size and all(self._body_descends_from(int(body_id), int(model.jnt_bodyid[joint_id])) for body_id in self._body_ids)]
        self._vertical_translation_qpos_index = int(model.jnt_qposadr[shared_free_joint_ids[0]]) + 2 if len(shared_free_joint_ids) == 1 else None
        self._mesh_vertices = {}
        for geom_id in self.geom_ids.tolist():
            if int(model.geom_type[int(geom_id)]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            mesh_id = int(model.geom_dataid[int(geom_id)])
            start = int(model.mesh_vertadr[mesh_id])
            self._mesh_vertices[int(geom_id)] = np.asarray(model.mesh_vert[start:start + int(model.mesh_vertnum[mesh_id])], dtype=float).copy()
        self._floor_z = np.nan
        self._cache_q = None
        self._clearances = np.full((self.geom_ids.size,), self.detection_distance, dtype=float)
        self._support_points = np.zeros((self.geom_ids.size, 3), dtype=float)
        self._evaluated = np.zeros((self.geom_ids.size,), dtype=bool)
        self._candidate_groups = set()
        self._jac = np.zeros((3, model.nv), dtype=float)
        self._zero_jacr = np.zeros((3, model.nv), dtype=float)
        self.last_stats = self._empty_stats()

    def _body_descends_from(self, body_id: int, ancestor_body_id: int) -> bool:
        while body_id > 0 and body_id != ancestor_body_id:
            body_id = int(self.model.body_parentid[body_id])
        return body_id == ancestor_body_id

    def _geom_label(self, geom_id: int) -> str:
        body_id = int(self.model.geom_bodyid[int(geom_id)])
        body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        mesh_id = int(self.model.geom_dataid[int(geom_id)]) if int(self.model.geom_type[int(geom_id)]) == int(mujoco.mjtGeom.mjGEOM_MESH) else -1
        mesh_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) if mesh_id >= 0 else None
        return f"{body_name}:{mesh_name or f'geom_{int(geom_id)}'}"

    def _empty_stats(self) -> dict:
        return {"primitive_count": int(len(self.primitives)), "geom_count": int(self.geom_ids.size), "sample_count": int(self.geom_ids.size), "broadphase_candidate_group_count": 0, "active_count": 0, "violation_count": 0, "floor_z_m": float(self._floor_z), "min_clearance_m": np.nan, "closest_sample": None, "detection_distance_m": float(self.detection_distance)}

    def set_floor_z(self, floor_z: float | None) -> None:
        try:
            value = float(floor_z)
        except (TypeError, ValueError):
            value = np.nan
        self._floor_z = value if np.isfinite(value) else np.nan
        self.broadphase.set_floor_z(self._floor_z)
        self._cache_q = None
        self.last_stats = self._empty_stats()

    def _broadphase_candidate_groups(self, configuration: mink.Configuration) -> set[str]:
        clearances = self.broadphase.clearances(configuration)
        return set(self._broadphase_sample_groups[clearances < self.detection_distance].tolist())

    def _geom_support_point_world(self, data: mujoco.MjData, geom_id: int) -> Array:
        geom_id = int(geom_id)
        geom_type = int(self.model.geom_type[geom_id])
        size = np.asarray(self.model.geom_size[geom_id], dtype=float)
        center = np.asarray(data.geom_xpos[geom_id], dtype=float)
        rotation = np.asarray(data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
        down_local = -rotation[2]
        if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            local = size[0] * down_local
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            local = -np.sign(rotation[2, 2]) * size[1] * np.asarray([0.0, 0.0, 1.0]) + size[0] * down_local
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            axis = rotation[:, 2]
            radial = np.asarray([0.0, 0.0, -1.0]) + axis[2] * axis
            radial_norm = float(np.linalg.norm(radial))
            radial = radial / radial_norm if radial_norm > 1e-12 else np.zeros((3,), dtype=float)
            return center - np.sign(axis[2]) * size[1] * axis + size[0] * radial
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
            local = -np.sign(rotation[2]) * size
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            scaled_down = size * down_local
            denominator = float(np.linalg.norm(scaled_down))
            local = size * scaled_down / denominator if denominator > 1e-12 else np.zeros((3,), dtype=float)
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
            vertices = self._mesh_vertices[geom_id]
            local = vertices[int(np.argmin(np.einsum("ij,j->i", vertices, rotation[2])))]
        else:
            raise ValueError(f"Unsupported exact ground collision geom type: {geom_type}")
        return center + rotation @ local

    def _update_cache(self, configuration: mink.Configuration) -> None:
        q = np.asarray(configuration.q, dtype=float)
        if self._cache_q is not None and np.array_equal(q, self._cache_q):
            return
        self._candidate_groups = self._broadphase_candidate_groups(configuration) if np.isfinite(self._floor_z) else set()
        self._clearances.fill(self.detection_distance)
        self._support_points.fill(0.0)
        self._evaluated.fill(False)
        candidate_slot_arrays = [self._geom_slots_by_group[group] for group in self._candidate_groups if group in self._geom_slots_by_group]
        candidate_slots = np.concatenate(candidate_slot_arrays) if candidate_slot_arrays else np.zeros((0,), dtype=int)
        if candidate_slots.size:
            lower_bounds = np.asarray(configuration.data.geom_xpos[self.geom_ids[candidate_slots], 2], dtype=float) - self._geom_rbounds[candidate_slots] - float(self._floor_z)
            candidate_slots = candidate_slots[lower_bounds < self.detection_distance]
        for slot_raw in candidate_slots:
            slot = int(slot_raw)
            geom_id = int(self.geom_ids[slot])
            support = self._geom_support_point_world(configuration.data, int(geom_id))
            self._support_points[slot] = support
            self._clearances[slot] = float(support[2] - self._floor_z)
            self._evaluated[slot] = True
        self._cache_q = q.copy()

    def _update_stats(self, active_count: int) -> None:
        stats = self._empty_stats()
        stats["broadphase_candidate_group_count"] = int(len(self._candidate_groups))
        stats["active_count"] = int(active_count)
        evaluated_slots = np.flatnonzero(self._evaluated)
        if evaluated_slots.size:
            closest_slot = int(evaluated_slots[int(np.argmin(self._clearances[evaluated_slots]))])
            stats["min_clearance_m"] = float(self._clearances[closest_slot])
            stats["violation_count"] = int(np.count_nonzero(self._clearances[evaluated_slots] < 0.0))
            stats["closest_sample"] = self._geom_label(int(self.geom_ids[closest_slot]))
        self.last_stats = stats

    def clearances(self, configuration: mink.Configuration) -> Array:
        if not np.isfinite(self._floor_z) or self.geom_ids.size == 0:
            return np.zeros((0,), dtype=float)
        self._update_cache(configuration)
        return np.asarray(self._clearances, dtype=float).copy()

    def minimum_group_clearance(self, configuration: mink.Configuration, group: str) -> float:
        group_key = str(group)
        if group_key not in self._geom_slots_by_group:
            raise KeyError(f"Exact ground collision has no geometry group {group_key!r}")
        clearances = self.clearances(configuration)
        return np.inf if clearances.size == 0 else float(np.min(clearances[self._geom_slots_by_group[group_key]]))

    margins = clearances
    nonlinear_feasibility_margins = clearances

    def nonlinear_feasibility_velocity_indices(self, configuration: mink.Configuration) -> tuple[Array, ...] | None:
        del configuration
        return self._sample_velocity_indices if self.margin_specific_backtracking else None

    def project_nonlinear_feasible_configuration(self, configuration: mink.Configuration) -> Array:
        q_projected = np.asarray(configuration.q, dtype=float).copy()
        clearances = self.clearances(configuration)
        if clearances.size and self.project_shared_free_root and self._vertical_translation_qpos_index is not None:
            q_projected[self._vertical_translation_qpos_index] += max(0.0, -float(np.min(clearances)))
        return q_projected

    def minimum_margin(self, configuration: mink.Configuration) -> float:
        margins = self.margins(configuration)
        self._update_stats(0)
        return np.inf if margins.size == 0 else float(np.min(margins))

    def clearance_jacobian(self, configuration: mink.Configuration, sample_idx: int) -> Array:
        self._update_cache(configuration)
        sample_idx = int(sample_idx)
        if sample_idx < 0 or sample_idx >= self.geom_ids.size:
            raise IndexError(f"Exact ground collision sample index is out of range: {sample_idx}")
        self._jac.fill(0.0)
        self._zero_jacr.fill(0.0)
        mujoco.mj_jac(self.model, configuration.data, self._jac, self._zero_jacr, self._support_points[sample_idx], int(self._body_ids[sample_idx]))
        return np.asarray(self._jac[2], dtype=float).copy()

    def compute_qp_inequalities(self, configuration: mink.Configuration, dt: float) -> Constraint:
        del dt
        clearances = self.clearances(configuration)
        active_slots = np.flatnonzero(clearances < self.detection_distance)
        rows, bounds = [], []
        for sample_idx_raw in active_slots:
            sample_idx = int(sample_idx_raw)
            clearance = float(clearances[sample_idx])
            rows.append(-self.clearance_jacobian(configuration, sample_idx))
            bounds.append(float(self.gain * max(clearance, 0.0)) if self.max_recovery_step <= 0.0 else float(self.gain * clearance + self.max_recovery_step))
        self._update_stats(len(rows))
        if not rows:
            return Constraint()
        return Constraint(G=np.asarray(rows, dtype=float).reshape(len(rows), self.model.nv), h=np.asarray(bounds, dtype=float).reshape(len(bounds)))

    def margin_jacobian(self, configuration):
        margins = self.margins(configuration)
        jacobian = np.zeros((len(margins), self.model.nv))
        for row in np.flatnonzero(self._evaluated) if margins.size else (): jacobian[row] = self.clearance_jacobian(configuration, int(row))
        return jacobian

    def linearized_feasibility_margins(self, configuration):
        margins = self.margins(configuration)
        return margins, self.margin_jacobian(configuration), np.arange(len(margins), dtype=int)


class PrimitiveGroundCollisionTask(MinkTask):
    """Phase-I ground non-penetration recovery for selected body primitives."""

    def __init__(self, collision: PrimitiveGroundCollisionLimit | MujocoGeomGroundCollisionLimit, *, distance_scale: float | None = None, target_margin: float = 0.0) -> None:
        self.collision = collision
        self.model = collision.model
        scale = float(collision.detection_distance) if distance_scale is None else float(distance_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("Ground collision task distance_scale must be positive")
        self.target_margin = max(0.0, float(target_margin))
        super().__init__(cost=np.full((collision._body_ids.size,), 1.0 / scale, dtype=float), gain=1.0, lm_damping=0.0)

    def compute_error(self, configuration: mink.Configuration) -> Array:
        clearances = self.collision.clearances(configuration)
        if not clearances.size:
            # An unset floor disables every sample of this fixed-size task.
            return np.zeros_like(self.cost)
        return np.minimum(clearances - self.target_margin, 0.0)

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        error = self.compute_error(configuration)
        jacobian = np.zeros((error.size, self.model.nv), dtype=float)
        for sample_idx in np.flatnonzero(error < 0.0).tolist():
            jacobian[int(sample_idx)] = self.collision.clearance_jacobian(configuration, int(sample_idx))
        return jacobian

    def compute_qp_objective(self, configuration: mink.Configuration) -> Objective:
        error = np.asarray(self.compute_error(configuration), dtype=float)
        jacobian = np.asarray(self.compute_jacobian(configuration), dtype=float)
        weighted_error = np.asarray(self.cost, dtype=float) * (-float(self.gain) * error)
        weighted_jacobian = np.asarray(self.cost, dtype=float)[:, None] * jacobian
        if not np.all(np.isfinite(weighted_error)) or not np.all(np.isfinite(weighted_jacobian)):
            raise FloatingPointError("Ground collision objective has non-finite inputs")
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            H = weighted_jacobian.T @ weighted_jacobian
            c = -weighted_error @ weighted_jacobian
        if not np.all(np.isfinite(H)) or not np.all(np.isfinite(c)):
            raise FloatingPointError(f"Ground collision objective overflowed: max_error={float(np.max(np.abs(weighted_error))):.9e}, max_jacobian={float(np.max(np.abs(weighted_jacobian))):.9e}")
        return Objective(H, c)


class JointMimicCouplingLimit(Limit):
    """Exact linear mimic-joint constraints in the MuJoCo QP coordinates."""

    def __init__(
        self,
        model: mujoco.MjModel,
        couplings: Sequence[tuple[int, int, int, int, float, float]],
        *,
        tolerance: float = 0.0,
    ) -> None:
        self.model = model
        raw_couplings = tuple(
            (
                int(source_q),
                int(target_q),
                int(source_v),
                int(target_v),
                float(multiplier),
                float(offset),
            )
            for source_q, target_q, source_v, target_v, multiplier, offset
            in couplings
        )
        self.tolerance = max(0.0, float(tolerance))
        target_positions: set[int] = set()
        target_velocities: set[int] = set()
        for source_q, target_q, source_v, target_v, multiplier, offset in raw_couplings:
            if not (0 <= source_q < model.nq and 0 <= target_q < model.nq):
                raise ValueError("mimic coupling position index outside MuJoCo q range")
            if not (0 <= source_v < model.nv and 0 <= target_v < model.nv):
                raise ValueError("mimic coupling velocity index outside MuJoCo v range")
            if not np.isfinite(multiplier) or not np.isfinite(offset):
                raise ValueError("mimic coupling multiplier and offset must be finite")
            if source_q == target_q or source_v == target_v or target_q in target_positions or target_v in target_velocities:
                raise ValueError("mimic couplings must form an ordered forest with one parent per target")
            target_positions.add(target_q)
            target_velocities.add(target_v)
        pending = list(raw_couplings)
        ordered = []
        while pending:
            pending_targets = {int(coupling[1]) for coupling in pending}
            ready = [coupling for coupling in pending if int(coupling[0]) not in pending_targets]
            if not ready:
                raise ValueError("mimic couplings must be acyclic")
            ordered.extend(ready)
            ready_ids = {id(coupling) for coupling in ready}
            pending = [coupling for coupling in pending if id(coupling) not in ready_ids]
        self.couplings = tuple(ordered)

    def validate_active_velocity_indices(self, active_velocity_indices: Array) -> None:
        active = set(np.asarray(active_velocity_indices, dtype=int).reshape(-1).tolist())
        split_couplings = [
            (source_v, target_v)
            for _, _, source_v, target_v, _, _ in self.couplings
            if (source_v in active) != (target_v in active)
        ]
        if split_couplings:
            raise ValueError(f"Exact mimic manifold cannot split a coupling across active and inactive velocities: {split_couplings}")

    def project_configuration(self, q_raw: Array) -> Array:
        q = np.asarray(q_raw, dtype=float).copy()
        for source_q, target_q, _, _, multiplier, offset in self.couplings:
            q[target_q] = multiplier * q[source_q] + offset
        if not np.all(np.isfinite(q)):
            raise FloatingPointError("Exact mimic configuration projection produced non-finite joints")
        return q

    def project_velocity(self, velocity_raw: Array) -> Array:
        velocity = np.asarray(velocity_raw, dtype=float).copy()
        for _, _, source_v, target_v, multiplier, _ in self.couplings:
            velocity[target_v] = multiplier * velocity[source_v]
        if not np.all(np.isfinite(velocity)):
            raise FloatingPointError("Exact mimic tangent projection produced non-finite velocities")
        return velocity

    def compute_qp_inequalities(
        self,
        configuration: mink.Configuration,
        dt: float,
    ) -> Constraint:
        del dt
        if not self.couplings:
            return Constraint()
        q = np.asarray(configuration.q, dtype=float)
        rows = []
        bounds = []
        for source_q, target_q, source_v, target_v, multiplier, offset in self.couplings:
            error = float(q[target_q] - multiplier * q[source_q] - offset)
            row = np.zeros((self.model.nv,), dtype=float)
            row[target_v] = 1.0
            row[source_v] = -multiplier
            rows.extend((row, -row))
            bounds.extend((self.tolerance - error, self.tolerance + error))
        return Constraint(
            G=np.asarray(rows, dtype=float),
            h=np.asarray(bounds, dtype=float),
        )


def _segment_segment_distance_batch(a0: Array, a1: Array, b0: Array, b1: Array) -> tuple[Array, Array, Array]:
    a0 = np.asarray(a0, dtype=float).reshape(-1, 3)
    a1 = np.asarray(a1, dtype=float).reshape(-1, 3)
    b0 = np.asarray(b0, dtype=float).reshape(-1, 3)
    b1 = np.asarray(b1, dtype=float).reshape(-1, 3)
    count = a0.shape[0]
    if count == 0:
        empty = np.zeros((0, 3), dtype=float)
        return np.zeros((0,), dtype=float), empty, empty

    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    aa = np.einsum("ij,ij->i", d1, d1)
    ee = np.einsum("ij,ij->i", d2, d2)
    ff = np.einsum("ij,ij->i", d2, r)
    cc = np.einsum("ij,ij->i", d1, r)
    bb = np.einsum("ij,ij->i", d1, d2)
    eps = 1e-12

    s = np.zeros((count,), dtype=float)
    t = np.zeros((count,), dtype=float)
    a_degenerate = aa <= eps
    e_degenerate = ee <= eps
    only_a_degenerate = a_degenerate & ~e_degenerate
    only_e_degenerate = ~a_degenerate & e_degenerate
    regular = ~a_degenerate & ~e_degenerate

    t[only_a_degenerate] = np.clip(ff[only_a_degenerate] / ee[only_a_degenerate], 0.0, 1.0)
    s[only_e_degenerate] = np.clip(-cc[only_e_degenerate] / aa[only_e_degenerate], 0.0, 1.0)

    denom = aa * ee - bb * bb
    nonparallel = regular & (np.abs(denom) > eps)
    s[nonparallel] = np.clip(
        (bb[nonparallel] * ff[nonparallel] - cc[nonparallel] * ee[nonparallel]) / denom[nonparallel],
        0.0,
        1.0,
    )
    t[regular] = (bb[regular] * s[regular] + ff[regular]) / ee[regular]

    t_low = regular & (t < 0.0)
    if np.any(t_low):
        t[t_low] = 0.0
        s[t_low] = np.clip(-cc[t_low] / aa[t_low], 0.0, 1.0)

    t_high = regular & (t > 1.0)
    if np.any(t_high):
        t[t_high] = 1.0
        s[t_high] = np.clip((bb[t_high] - cc[t_high]) / aa[t_high], 0.0, 1.0)

    p_a = a0 + s.reshape(-1, 1) * d1
    p_b = b0 + t.reshape(-1, 1) * d2
    return np.linalg.norm(p_a - p_b, axis=1), p_a, p_b


class PrimitiveSelfCollisionLimit(Limit):
    def __init__(
        self,
        model: mujoco.MjModel,
        primitives: Sequence[PrimitiveCollisionShape],
        *,
        adjacent_groups: Iterable[tuple[str, str]],
        allowed_group_pairs: Iterable[tuple[str, str]] | None = None,
        allowed_body_pairs: Iterable[tuple[int, int]] | None = None,
        minimum_distance: float = 0.005,
        detection_distance: float = 0.035,
        gain: float = 0.85,
        bound_relaxation: float = 0.0,
        max_recovery_step: float = 0.0,
        margin_specific_backtracking: bool = False,
        allow_same_group_pairs: bool = False,
    ) -> None:
        self.model = model
        self.primitives = tuple(primitives)
        self.minimum_distance = float(minimum_distance)
        self.detection_distance = float(detection_distance)
        self.gain = float(gain)
        self.bound_relaxation = float(bound_relaxation)
        self.max_recovery_step = max(0.0, float(max_recovery_step))
        self.margin_specific_backtracking = bool(margin_specific_backtracking)
        self.allow_same_group_pairs = bool(allow_same_group_pairs)
        self.adjacent_groups = {
            tuple(sorted((str(a), str(b))))
            for a, b in adjacent_groups
        }
        self.allowed_group_pairs = None if allowed_group_pairs is None else {
            tuple(sorted((str(a), str(b))))
            for a, b in allowed_group_pairs
        }
        self.allowed_body_pairs = None if allowed_body_pairs is None else frozenset(tuple(sorted((int(model.body_weldid[a]), int(model.body_weldid[b])))) for a, b in allowed_body_pairs)
        self.pair_indices = self._build_pair_indices()
        self._body_ids = np.asarray([int(p.body_id) for p in self.primitives], dtype=int)
        self.configuration_velocity_indices = _body_ancestor_velocity_indices(
            model,
            self._body_ids,
        )
        self._local_a = np.asarray([np.asarray(p.local_a, dtype=float).reshape(3) for p in self.primitives], dtype=float)
        self._local_b = np.asarray([np.asarray(p.local_b, dtype=float).reshape(3) for p in self.primitives], dtype=float)
        self._radii = np.asarray([float(p.radius) for p in self.primitives], dtype=float)
        self._pair_i = np.asarray([i for i, _ in self.pair_indices], dtype=int)
        self._pair_j = np.asarray([j for _, j in self.pair_indices], dtype=int)
        self._pair_velocity_indices = tuple(
            _body_ancestor_velocity_indices(
                model,
                (
                    int(self._body_ids[int(i)]),
                    int(self._body_ids[int(j)]),
                ),
            )
            for i, j in self.pair_indices
        )
        self._allowed_pair_distances = np.full((len(self.pair_indices),), float(self.minimum_distance), dtype=float)
        self._jac_a = np.zeros((3, model.nv), dtype=float)
        self._jac_b = np.zeros((3, model.nv), dtype=float)
        self._zero_jacr = np.zeros((3, model.nv), dtype=float)
        self.last_stats = {
            "primitive_count": int(len(self.primitives)),
            "pair_count": int(len(self.pair_indices)),
            "active_count": 0,
            "violation_count": 0,
            "min_distance_m": np.nan,
            "min_margin_m": np.nan,
            "closest_pair": None,
            "closest_violation_pair": None,
            "minimum_distance_m": float(self.minimum_distance),
            "detection_distance_m": float(self.detection_distance),
            "preserve_seed_distances": False,
            "min_allowed_distance_m": float(np.min(self._allowed_pair_distances)) if self._allowed_pair_distances.size else np.nan,
            "seed_disabled_count": 0,
            "max_recovery_step_m": float(self.max_recovery_step),
        }

    def _build_pair_indices(self) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        for i, lhs in enumerate(self.primitives):
            for j in range(i + 1, len(self.primitives)):
                rhs = self.primitives[j]
                if int(lhs.body_id) == int(rhs.body_id):
                    continue
                if self.allowed_body_pairs is not None and tuple(sorted((int(self.model.body_weldid[lhs.body_id]), int(self.model.body_weldid[rhs.body_id])))) not in self.allowed_body_pairs:
                    continue
                if str(lhs.group) == str(rhs.group) and not self.allow_same_group_pairs:
                    continue
                group_pair = tuple(sorted((str(lhs.group), str(rhs.group))))
                if self.allowed_group_pairs is not None and group_pair not in self.allowed_group_pairs:
                    continue
                if group_pair in self.adjacent_groups:
                    continue
                pairs.append((i, j))
        return pairs

    def _world_segments(self, data: mujoco.MjData) -> tuple[Array, Array]:
        xpos = np.asarray(data.xpos[self._body_ids], dtype=float).reshape(-1, 3)
        xmat = np.asarray(data.xmat[self._body_ids], dtype=float).reshape(-1, 3, 3)
        return (
            xpos + np.einsum("nij,nj->ni", xmat, self._local_a),
            xpos + np.einsum("nij,nj->ni", xmat, self._local_b),
        )


    def _point_jacobian(self, data: mujoco.MjData, body_id: int, point_world: Array, out: Array) -> Array:
        out.fill(0.0)
        self._zero_jacr.fill(0.0)
        mujoco.mj_jac(
            self.model,
            data,
            out,
            self._zero_jacr,
            np.asarray(point_world, dtype=float).reshape(3),
            int(body_id),
        )
        return out

    def _stats_from_distance_array(self, distances: Array, active_count: int) -> None:
        distances = np.asarray(distances, dtype=float).reshape(-1)
        min_allowed = float(np.min(self._allowed_pair_distances)) if self._allowed_pair_distances.size else np.nan
        allowed = np.asarray(self._allowed_pair_distances, dtype=float)
        valid = np.isfinite(distances) & np.isfinite(allowed)
        margins = np.full(distances.shape, np.nan, dtype=float)
        margins[valid] = distances[valid] - allowed[valid]
        violation_slots = np.flatnonzero(valid & (margins < 0.0))
        min_margin = float(np.min(margins[valid])) if np.any(valid) else np.nan
        closest_violation_pair = None
        if violation_slots.size:
            violation_slot = int(violation_slots[int(np.argmin(margins[violation_slots]))])
            violation_lhs = self.primitives[int(self._pair_i[violation_slot])]
            violation_rhs = self.primitives[int(self._pair_j[violation_slot])]
            closest_violation_pair = (violation_lhs.name, violation_rhs.name)
        if distances.size:
            min_idx = int(np.argmin(distances))
            lhs = self.primitives[int(self._pair_i[min_idx])]
            rhs = self.primitives[int(self._pair_j[min_idx])]
            self.last_stats = {
                "primitive_count": int(len(self.primitives)),
                "pair_count": int(len(self.pair_indices)),
                "active_count": int(active_count),
                "violation_count": int(violation_slots.size),
                "min_distance_m": float(distances[min_idx]),
                "min_margin_m": min_margin,
                "closest_pair": (lhs.name, rhs.name),
                "closest_violation_pair": closest_violation_pair,
                "minimum_distance_m": float(self.minimum_distance),
                "detection_distance_m": float(self.detection_distance),
                "preserve_seed_distances": False,
                "min_allowed_distance_m": min_allowed,
                "seed_disabled_count": 0,
                "max_recovery_step_m": float(self.max_recovery_step),
            }
        else:
            self.last_stats = {
                "primitive_count": int(len(self.primitives)),
                "pair_count": int(len(self.pair_indices)),
                "active_count": int(active_count),
                "violation_count": 0,
                "min_distance_m": np.nan,
                "min_margin_m": np.nan,
                "closest_pair": None,
                "closest_violation_pair": None,
                "minimum_distance_m": float(self.minimum_distance),
                "detection_distance_m": float(self.detection_distance),
                "preserve_seed_distances": False,
                "min_allowed_distance_m": min_allowed,
                "seed_disabled_count": 0,
                "max_recovery_step_m": float(self.max_recovery_step),
            }


    def margins(self, configuration: mink.Configuration) -> Array:
        if self._pair_i.size == 0:
            return np.zeros((0,), dtype=float)
        world_a, world_b = self._world_segments(configuration.data)
        separation, _, _ = _segment_segment_distance_batch(
            world_a[self._pair_i],
            world_b[self._pair_i],
            world_a[self._pair_j],
            world_b[self._pair_j],
        )
        distances = separation - self._radii[self._pair_i] - self._radii[self._pair_j]
        allowed = np.asarray(self._allowed_pair_distances, dtype=float)
        valid = np.isfinite(distances) & np.isfinite(allowed)
        return np.asarray(distances[valid] - allowed[valid], dtype=float)

    def nonlinear_feasibility_velocity_indices(
        self,
        configuration: mink.Configuration,
    ) -> tuple[Array, ...] | None:
        if not self.margin_specific_backtracking:
            return None
        if self._pair_i.size == 0:
            return ()
        world_a, world_b = self._world_segments(configuration.data)
        separation, _, _ = _segment_segment_distance_batch(
            world_a[self._pair_i],
            world_b[self._pair_i],
            world_a[self._pair_j],
            world_b[self._pair_j],
        )
        distances = separation - self._radii[self._pair_i] - self._radii[self._pair_j]
        valid = np.isfinite(distances) & np.isfinite(self._allowed_pair_distances)
        return tuple(
            self._pair_velocity_indices[int(pair_slot)]
            for pair_slot in np.flatnonzero(valid)
        )

    def minimum_margin(self, configuration: mink.Configuration) -> float:
        margins = self.margins(configuration)
        return np.inf if margins.size == 0 else float(np.min(margins))

    def compute_qp_inequalities(self, configuration: mink.Configuration, dt: float) -> Constraint:
        rows: list[Array] = []
        bounds: list[float] = []
        data = configuration.data
        min_dist = self.minimum_distance
        detect = self.detection_distance
        gain = self.gain
        relaxation = self.bound_relaxation
        del dt
        world_a, world_b = self._world_segments(data)
        sep, p_a_all, p_b_all = _segment_segment_distance_batch(
            world_a[self._pair_i],
            world_b[self._pair_i],
            world_a[self._pair_j],
            world_b[self._pair_j],
        )
        distances = sep - self._radii[self._pair_i] - self._radii[self._pair_j]
        allowed = np.full_like(distances, min_dist, dtype=float)
        active_pair_slots = np.flatnonzero(distances < detect)
        for pair_slot in active_pair_slots:
            pair_slot = int(pair_slot)
            i = int(self._pair_i[pair_slot])
            j = int(self._pair_j[pair_slot])
            lhs = self.primitives[i]
            rhs = self.primitives[j]
            a0, a1 = world_a[i], world_b[i]
            b0, b1 = world_a[j], world_b[j]
            p_a = p_a_all[pair_slot]
            p_b = p_b_all[pair_slot]
            distance = float(distances[pair_slot])
            direction = p_a - p_b
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-12:
                center_delta = 0.5 * (a0 + a1) - 0.5 * (b0 + b1)
                norm = float(np.linalg.norm(center_delta))
                if norm <= 1e-12:
                    normal = np.asarray([0.0, 0.0, 1.0], dtype=float)
                else:
                    normal = center_delta / norm
            else:
                normal = direction / norm
            jac_a = self._point_jacobian(data, int(lhs.body_id), p_a, self._jac_a)
            jac_b = self._point_jacobian(data, int(rhs.body_id), p_b, self._jac_b)
            distance_jacobian = normal.reshape(1, 3) @ (jac_a - jac_b)
            rows.append(-distance_jacobian.reshape(self.model.nv))
            target_distance = float(allowed[pair_slot])
            raw_bound = float(gain * (distance - target_distance) + relaxation)
            if distance > target_distance:
                bounds.append(raw_bound)
            elif self.max_recovery_step > 0.0:
                bounds.append(max(raw_bound, -float(self.max_recovery_step)))
            else:
                bounds.append(float(relaxation))
        self._stats_from_distance_array(distances, len(rows))
        if not rows:
            return Constraint()
        return Constraint(
            G=np.asarray(rows, dtype=float).reshape(len(rows), self.model.nv),
            h=np.asarray(bounds, dtype=float).reshape(len(bounds)),
        )


class PrimitiveSelfCollisionTask(MinkTask):
    """Continuous soft residual for restoring or tracking collision clearance."""

    def __init__(
        self,
        collision: PrimitiveSelfCollisionLimit,
        *,
        distance_scale: float | None = None,
        target_margin: float = 0.0,
    ) -> None:
        self.collision = collision
        self.model = collision.model
        scale = (
            float(collision.detection_distance)
            if distance_scale is None
            else float(distance_scale)
        )
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("self-collision task distance_scale must be positive")
        self.target_margin = max(0.0, float(target_margin))
        super().__init__(
            cost=np.full((len(collision.pair_indices),), 1.0 / scale, dtype=float),
            gain=1.0,
            lm_damping=0.0,
        )
        self._cache_q: Array | None = None
        self._cache_error = np.zeros((len(collision.pair_indices),), dtype=float)
        self._cache_world_a = np.zeros((len(collision.primitives), 3), dtype=float)
        self._cache_world_b = np.zeros((len(collision.primitives), 3), dtype=float)
        self._cache_p_a = np.zeros((len(collision.pair_indices), 3), dtype=float)
        self._cache_p_b = np.zeros((len(collision.pair_indices), 3), dtype=float)
        self._cache_jacobian: Array | None = None

    def _update_cache(self, configuration: mink.Configuration) -> None:
        q = np.asarray(configuration.q, dtype=float)
        if self._cache_q is not None and np.array_equal(q, self._cache_q):
            return
        collision = self.collision
        world_a, world_b = collision._world_segments(configuration.data)
        separation, p_a, p_b = _segment_segment_distance_batch(
            world_a[collision._pair_i],
            world_b[collision._pair_i],
            world_a[collision._pair_j],
            world_b[collision._pair_j],
        )
        distances = (
            separation
            - collision._radii[collision._pair_i]
            - collision._radii[collision._pair_j]
        )
        margins = distances - collision._allowed_pair_distances
        valid = np.isfinite(margins)
        error = np.zeros_like(margins)
        error[valid] = np.minimum(
            margins[valid] - self.target_margin,
            0.0,
        )
        collision._stats_from_distance_array(distances, int(np.count_nonzero(error < 0.0)))
        self._cache_q = q.copy()
        self._cache_error = error
        self._cache_world_a = world_a
        self._cache_world_b = world_b
        self._cache_p_a = p_a
        self._cache_p_b = p_b
        self._cache_jacobian = None

    def compute_error(self, configuration: mink.Configuration) -> Array:
        self._update_cache(configuration)
        return self._cache_error

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        self._update_cache(configuration)
        if self._cache_jacobian is not None:
            return self._cache_jacobian
        collision = self.collision
        jacobian = np.zeros((len(collision.pair_indices), self.model.nv), dtype=float)
        for pair_slot_raw in np.flatnonzero(self._cache_error < 0.0).tolist():
            pair_slot = int(pair_slot_raw)
            i = int(collision._pair_i[pair_slot])
            j = int(collision._pair_j[pair_slot])
            lhs = collision.primitives[i]
            rhs = collision.primitives[j]
            p_a = self._cache_p_a[pair_slot]
            p_b = self._cache_p_b[pair_slot]
            direction = p_a - p_b
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-12:
                center_delta = (
                    0.5 * (self._cache_world_a[i] + self._cache_world_b[i])
                    - 0.5 * (self._cache_world_a[j] + self._cache_world_b[j])
                )
                norm = float(np.linalg.norm(center_delta))
                normal = (
                    np.asarray([0.0, 0.0, 1.0], dtype=float)
                    if norm <= 1e-12
                    else center_delta / norm
                )
            else:
                normal = direction / norm
            jac_a = collision._point_jacobian(
                configuration.data,
                int(lhs.body_id),
                p_a,
                collision._jac_a,
            )
            jac_b = collision._point_jacobian(
                configuration.data,
                int(rhs.body_id),
                p_b,
                collision._jac_b,
            )
            jacobian[pair_slot] = (
                normal.reshape(1, 3) @ (jac_a - jac_b)
            ).reshape(self.model.nv)
        self._cache_jacobian = jacobian
        return jacobian

    def compute_qp_objective(
        self,
        configuration: mink.Configuration,
    ) -> Objective:
        error = np.asarray(self.compute_error(configuration), dtype=float)
        jacobian = np.asarray(self.compute_jacobian(configuration), dtype=float)
        cost = np.asarray(self.cost, dtype=float)
        weighted_error = cost * (-float(self.gain) * error)
        weighted_jacobian = cost[:, None] * jacobian
        if (
            not np.all(np.isfinite(weighted_error))
            or not np.all(np.isfinite(weighted_jacobian))
        ):
            raise FloatingPointError(
                "Primitive self-collision objective has non-finite inputs"
            )
        # DAQP may leave floating-point status flags set.  NumPy's next matmul can
        # then emit a stale divide/overflow warning even when both operands and the
        # resulting objective are finite, so validate the result explicitly.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            mu = float(self.lm_damping) * float(
                weighted_error @ weighted_error
            )
            H = weighted_jacobian.T @ weighted_jacobian
            if mu > 0.0:
                H = H + mu * configuration._eye_nv
            c = -weighted_error @ weighted_jacobian
        if not np.all(np.isfinite(H)) or not np.all(np.isfinite(c)):
            raise FloatingPointError(
                "Primitive self-collision QP objective is non-finite"
            )
        return Objective(H, c)


class MujocoGeomSelfCollisionLimit(Limit):
    nonlinear_feasibility_velocity_indices_configuration_independent = True

    """Exact MuJoCo self-collision constraint with conservative sphere pruning."""

    def __init__(
        self,
        model: mujoco.MjModel,
        geom_groups: Mapping[int, str],
        *,
        broadphase: PrimitiveSelfCollisionLimit,
        minimum_distance: float = 0.0,
        detection_distance: float = 0.035,
        gain: float = 0.85,
        bound_relaxation: float = 0.0,
        eligible_geom_pairs: Iterable[tuple[int, int]] | None = None,
        margin_specific_backtracking: bool = False,
        constrain_all_near_pairs: bool = False,
        group_pair_blocked_velocity_indices: Mapping[tuple[str, str], Iterable[int]] | None = None,
    ) -> None:
        self.model = model
        self.geom_groups = {int(geom_id): str(group) for geom_id, group in geom_groups.items()}
        from geometry.material_geometry import CompiledRobotContactGeometry
        self.contact_geometry = CompiledRobotContactGeometry(model, self.geom_groups, distance_tolerance=COLLISION_QUERY_TOLERANCE_M)
        self.broadphase = broadphase
        self.minimum_distance = float(minimum_distance)
        self.detection_distance = float(detection_distance)
        self.gain = float(gain)
        self.bound_relaxation = float(bound_relaxation)
        self.linear_recovery_lp_count = 0
        self.margin_specific_backtracking = bool(margin_specific_backtracking)
        self.constrain_all_near_pairs = bool(constrain_all_near_pairs)
        self.eligible_geom_pairs = None if eligible_geom_pairs is None else frozenset(tuple(sorted((int(left), int(right)))) for left, right in eligible_geom_pairs)
        if self.eligible_geom_pairs is not None and any(left == right or left not in self.geom_groups or right not in self.geom_groups for left, right in self.eligible_geom_pairs):
            raise ValueError("Exact self-collision eligible geom pairs must be distinct selected geoms")
        if self.detection_distance <= self.minimum_distance:
            raise ValueError("Exact self-collision detection distance must exceed its minimum distance")
        self.adjacent_groups = set(broadphase.adjacent_groups)
        self.allowed_group_pairs = None if broadphase.allowed_group_pairs is None else set(broadphase.allowed_group_pairs)
        self.geom_id_pairs = self._build_geom_id_pairs()
        self.pair_indices = self.geom_id_pairs
        self._pair_groups = tuple(tuple(sorted((self.geom_groups[i], self.geom_groups[j]))) for i, j in self.geom_id_pairs)
        self._pair_slots_by_group = {group_pair: np.asarray([slot for slot, observed in enumerate(self._pair_groups) if observed == group_pair], dtype=int) for group_pair in set(self._pair_groups)}
        self.group_pairs = tuple(sorted(self._pair_slots_by_group))
        blocked_by_group = {tuple(sorted((str(pair[0]), str(pair[1])))): np.unique(np.asarray(tuple(indices), dtype=int).reshape(-1)) for pair, indices in dict(group_pair_blocked_velocity_indices or {}).items()}
        if any(len(pair) != 2 for pair in blocked_by_group) or any(np.any((indices < 0) | (indices >= int(model.nv))) for indices in blocked_by_group.values()):
            raise ValueError("Exact self-collision group-pair blocked velocity indices are invalid")
        unknown_blocked_groups = set(blocked_by_group) - set(self.group_pairs)
        if unknown_blocked_groups:
            raise ValueError(f"Exact self-collision blocked velocity ownership references absent group pairs: {sorted(unknown_blocked_groups)}")
        self.group_pair_blocked_velocity_indices = blocked_by_group
        group_slot_by_pair = {pair_slot: group_slot for group_slot, group_pair in enumerate(self.group_pairs) for pair_slot in self._pair_slots_by_group[group_pair]}
        self._group_slot_by_pair_slot = np.asarray([group_slot_by_pair[pair_slot] for pair_slot in range(len(self.geom_id_pairs))], dtype=int)
        self._pair_i = np.asarray([pair[0] for pair in self.geom_id_pairs], dtype=int)
        self._pair_j = np.asarray([pair[1] for pair in self.geom_id_pairs], dtype=int)
        ancestor_velocity_indices = {body_id: frozenset(_body_ancestor_velocity_indices(model, (body_id,)).tolist()) for body_id in {int(model.geom_bodyid[geom_id]) for pair in self.geom_id_pairs for geom_id in pair}}
        self._pair_blocked_velocity_indices = tuple(self.group_pair_blocked_velocity_indices.get(group_pair, np.zeros((0,), dtype=int)) for group_pair in self._pair_groups)
        self._pair_velocity_indices = tuple(np.setdiff1d(np.asarray(sorted(ancestor_velocity_indices[int(model.geom_bodyid[left])] ^ ancestor_velocity_indices[int(model.geom_bodyid[right])]), dtype=int), self._pair_blocked_velocity_indices[pair_slot], assume_unique=True) for pair_slot, (left, right) in enumerate(self.geom_id_pairs))
        self._group_velocity_indices = tuple(np.unique(np.concatenate([self._pair_velocity_indices[int(pair_slot)] for pair_slot in self._pair_slots_by_group[group_pair]])) if self._pair_slots_by_group[group_pair].size else np.zeros((0,), dtype=int) for group_pair in self.group_pairs)
        self._pair_radii = np.asarray(model.geom_rbound[self._pair_i] + model.geom_rbound[self._pair_j], dtype=float)
        broadphase_group_distances: dict[tuple[str, str], set[float]] = {}
        for pair_slot, (i, j) in enumerate(broadphase.pair_indices):
            group_pair = tuple(sorted((str(broadphase.primitives[i].group), str(broadphase.primitives[j].group))))
            broadphase_group_distances.setdefault(group_pair, set()).add(float(broadphase._allowed_pair_distances[pair_slot]))
        inconsistent_group_distances = {group_pair: sorted(distances) for group_pair, distances in broadphase_group_distances.items() if len(distances) != 1}
        if inconsistent_group_distances:
            raise ValueError(f"Exact self-collision broad phase has inconsistent distances within a group pair: {inconsistent_group_distances}")
        broadphase_groups = set(broadphase_group_distances)
        missing_broadphase_groups = sorted(set(self._pair_groups) - broadphase_groups)
        if missing_broadphase_groups:
            raise ValueError(f"Exact self-collision pairs lack capsule broad-phase coverage: {missing_broadphase_groups}")
        body_ids = np.asarray(sorted({int(model.geom_bodyid[geom_id]) for pair in self.geom_id_pairs for geom_id in pair}), dtype=int)
        self.configuration_velocity_indices = np.unique(np.concatenate(self._pair_velocity_indices)) if self.group_pair_blocked_velocity_indices else _body_ancestor_velocity_indices(model, body_ids)
        self._distances = np.full((len(self.geom_id_pairs),), self.detection_distance, dtype=float)
        self._fromto = np.zeros((len(self.geom_id_pairs), 6), dtype=float)
        self._normals = np.zeros((len(self.geom_id_pairs), 3), dtype=float)
        self._pair_jacobians = np.zeros((len(self.geom_id_pairs), model.nv), dtype=float)
        self._pair_jacobian_valid = np.zeros(len(self.geom_id_pairs), dtype=bool)
        self._evaluated = np.zeros((len(self.geom_id_pairs),), dtype=bool)
        self._group_distances = np.full((len(self.group_pairs),), self.detection_distance, dtype=float)
        self._minimum_group_distances = np.full((len(self.group_pairs),), self.minimum_distance, dtype=float)
        self._target_group_distances = self._minimum_group_distances.copy()
        self._group_active_pair_slots = np.full((len(self.group_pairs),), -1, dtype=int)
        self._evaluated_groups = np.zeros((len(self.group_pairs),), dtype=bool)
        self._candidate_groups: set[tuple[str, str]] = set()
        self._working_pair_slots: set[int] = set()
        self._cache_q: Array | None = None
        self._cache_geom_xpos = None
        self._cache_geom_xmat = None
        self.last_stats = self._empty_stats()

    def _build_geom_id_pairs(self) -> list[tuple[int, int]]:
        pairs = []
        geom_ids = sorted(self.geom_groups)
        candidates = self.eligible_geom_pairs if self.eligible_geom_pairs is not None else tuple((geom_i, geom_j) for slot, geom_i in enumerate(geom_ids) for geom_j in geom_ids[slot + 1:])
        for geom_i, geom_j in sorted(candidates):
            group_i = self.geom_groups[geom_i]
            group_j = self.geom_groups[geom_j]
            if int(self.model.geom_bodyid[geom_i]) == int(self.model.geom_bodyid[geom_j]) or (group_i == group_j and self.eligible_geom_pairs is None):
                continue
            group_pair = tuple(sorted((group_i, group_j)))
            if self.allowed_group_pairs is not None and group_pair not in self.allowed_group_pairs:
                continue
            if group_pair in self.adjacent_groups:
                continue
            pairs.append((geom_i, geom_j))
        return pairs

    def _empty_stats(self) -> dict:
        return {
            "geom_count": int(len(self.geom_groups)),
            "pair_count": int(len(self.geom_id_pairs)),
            "group_pair_count": int(len(self.group_pairs)),
            "distance_query_count": self.contact_geometry.query_count,
            "distance_query_internal_flags_or": self.contact_geometry.internal_flags_or,
            "broadphase_candidate_group_count": 0,
            "evaluated_pair_count": 0,
            "active_count": 0,
            "violation_count": 0,
            "min_distance_m": float(self.detection_distance),
            "min_margin_m": float(self.detection_distance - self.minimum_distance),
            "physical_violation_count": 0,
            "min_physical_margin_m": float(self.detection_distance - self.minimum_distance),
            "closest_pair": None,
            "closest_violation_pair": None,
            "closest_physical_violation_pair": None,
            "minimum_distance_m": float(self.minimum_distance),
            "detection_distance_m": float(self.detection_distance),
        }

    def _geom_label(self, geom_id: int) -> str:
        body_id = int(self.model.geom_bodyid[int(geom_id)])
        body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        mesh_id = int(self.model.geom_dataid[int(geom_id)]) if int(self.model.geom_type[int(geom_id)]) == int(mujoco.mjtGeom.mjGEOM_MESH) else -1
        mesh_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) if mesh_id >= 0 else None
        return f"{body_name}:{mesh_name or f'geom_{int(geom_id)}'}"

    def _update_cache(self, configuration: mink.Configuration) -> None:
        q = np.asarray(configuration.q, dtype=float)
        if self._cache_q is not None and np.array_equal(q, self._cache_q):
            return
        self._pair_jacobian_valid.fill(False)
        if self.geom_id_pairs:
            center_distances = np.linalg.norm(configuration.data.geom_xpos[self._pair_j] - configuration.data.geom_xpos[self._pair_i], axis=1)
            candidate_slots = np.flatnonzero(center_distances - self._pair_radii < self.detection_distance)
        else:
            candidate_slots = np.zeros((0,), dtype=int)
        self._candidate_groups = {self._pair_groups[int(pair_slot)] for pair_slot in candidate_slots}
        # A changed finger or arm must not invalidate stationary body pairs.
        changed = np.ones(self.model.ngeom, dtype=bool) if self._cache_geom_xpos is None else np.any(configuration.data.geom_xpos != self._cache_geom_xpos, axis=1) | np.any(configuration.data.geom_xmat != self._cache_geom_xmat, axis=1)
        query_slots = candidate_slots[~self._evaluated[candidate_slots] | changed[self._pair_i[candidate_slots]] | changed[self._pair_j[candidate_slots]]]
        self._evaluated.fill(False)
        self._evaluated[candidate_slots] = True
        self._distances[~self._evaluated] = self.detection_distance
        self._fromto[~self._evaluated] = 0.0
        self._distances[query_slots], self._fromto[query_slots], self._normals[query_slots] = self.contact_geometry.query_many(configuration.data, np.column_stack((self._pair_i[query_slots], self._pair_j[query_slots])), self.detection_distance)
        self._group_distances.fill(self.detection_distance)
        candidate_groups = self._group_slot_by_pair_slot[candidate_slots]
        np.minimum.at(self._group_distances, candidate_groups, self._distances[candidate_slots])
        closest_slots = candidate_slots[self._distances[candidate_slots] == self._group_distances[candidate_groups]]
        self._group_active_pair_slots.fill(len(self.geom_id_pairs))
        np.minimum.at(self._group_active_pair_slots, self._group_slot_by_pair_slot[closest_slots], closest_slots)
        self._evaluated_groups[:] = self._group_active_pair_slots < len(self.geom_id_pairs)
        self._group_active_pair_slots[~self._evaluated_groups] = -1
        self._group_distances[self._evaluated_groups] = self._distances[self._group_active_pair_slots[self._evaluated_groups]]
        self._cache_q = q.copy()
        self._cache_geom_xpos = configuration.data.geom_xpos.copy()
        self._cache_geom_xmat = configuration.data.geom_xmat.copy()

    def _update_stats(self, candidate_groups: set[tuple[str, str]], active_count: int) -> None:
        evaluated_slots = np.flatnonzero(self._evaluated)
        stats = self._empty_stats()
        stats["broadphase_candidate_group_count"] = int(len(candidate_groups))
        stats["evaluated_pair_count"] = int(evaluated_slots.size)
        stats["active_count"] = int(active_count)
        if evaluated_slots.size:
            group_slots = np.flatnonzero(self._evaluated_groups)
            margins = self._group_distances[group_slots] - self._target_group_distances[group_slots]
            physical_margins = self._group_distances[group_slots] - self._minimum_group_distances[group_slots]
            closest_slot = int(evaluated_slots[int(np.argmin(self._distances[evaluated_slots]))])
            violation_group_slots = group_slots[margins < 0.0]
            physical_violation_group_slots = group_slots[physical_margins < 0.0]
            pair = self.geom_id_pairs[closest_slot]
            stats["min_distance_m"] = float(self._distances[closest_slot])
            stats["min_margin_m"] = float(np.min(margins))
            stats["min_physical_margin_m"] = float(np.min(physical_margins))
            stats["closest_pair"] = tuple(self._geom_label(geom_id) for geom_id in pair)
            stats["violation_count"] = int(violation_group_slots.size)
            stats["physical_violation_count"] = int(physical_violation_group_slots.size)
            if violation_group_slots.size:
                violation_slot = int(self._group_active_pair_slots[int(violation_group_slots[int(np.argmin(self._group_distances[violation_group_slots]))])])
                stats["closest_violation_pair"] = tuple(self._geom_label(geom_id) for geom_id in self.geom_id_pairs[violation_slot])
            if physical_violation_group_slots.size:
                violation_slot = int(self._group_active_pair_slots[int(physical_violation_group_slots[int(np.argmin(self._group_distances[physical_violation_group_slots]))])])
                stats["closest_physical_violation_pair"] = tuple(self._geom_label(geom_id) for geom_id in self.geom_id_pairs[violation_slot])
        self.last_stats = stats

    def reset_physical_targets(self) -> None:
        """Restore the non-penetration boundary for every semantic group pair."""
        self._target_group_distances[:] = self._minimum_group_distances
        self._cache_q = None

    def begin_nonlinear_solve(self) -> None:
        self._working_pair_slots.clear()
        self.linear_recovery_lp_count = 0

    def register_nonlinear_trial_violations(self, configuration: mink.Configuration, required_margins: Array) -> bool:
        if self.constrain_all_near_pairs:
            return False
        required = np.asarray(required_margins, dtype=float).reshape(-1)
        if required.shape != (len(self.group_pairs),):
            raise ValueError("Exact self-collision trial margins must match semantic group pairs")
        self._update_cache(configuration)
        pair_groups = self._group_slot_by_pair_slot
        violating_pairs = self._evaluated & (self._distances - self._target_group_distances[pair_groups] < required[pair_groups] - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
        candidate_slots = set(np.flatnonzero(violating_pairs).tolist())
        added = candidate_slots - self._working_pair_slots
        self._working_pair_slots.update(added)
        return bool(added)

    def physical_margins(self, configuration: mink.Configuration) -> Array:
        self._update_cache(configuration)
        return np.asarray(self._group_distances - self._minimum_group_distances, dtype=float)

    def _update_pair_jacobians(self, configuration, slots):
        slots = slots[~self._pair_jacobian_valid[slots]]
        if not slots.size: return
        body_i, body_j = self.model.geom_bodyid[self._pair_i[slots]], self.model.geom_bodyid[self._pair_j[slots]]
        jac_a = point_jacobians(self.model, configuration.data, self._fromto[slots, :3], body_i)
        jac_b = point_jacobians(self.model, configuration.data, self._fromto[slots, 3:], body_j)
        jacobian = (self._normals[slots, None, :] @ (jac_b - jac_a))[:, 0, :]
        if self.group_pair_blocked_velocity_indices:
            for row, slot in enumerate(slots): jacobian[row, self._pair_blocked_velocity_indices[slot]] = 0.0
        self._pair_jacobians[slots] = jacobian
        self._pair_jacobian_valid[slots] = True

    def _distance_jacobian(self, configuration: mink.Configuration, pair_slot: int) -> Array:
        self._update_pair_jacobians(configuration, np.asarray([pair_slot], dtype=int))
        return self._pair_jacobians[pair_slot]

    def margins(self, configuration: mink.Configuration) -> Array:
        self._update_cache(configuration)
        return np.asarray(self._group_distances - self._target_group_distances, dtype=float)

    def pair_margins(self, configuration: mink.Configuration) -> Array:
        self._update_cache(configuration)
        return self._distances - self._target_group_distances[self._group_slot_by_pair_slot]

    def pair_margin_jacobian(self, configuration: mink.Configuration, pair_slots: Array) -> Array:
        self._update_cache(configuration)
        slots = np.asarray(pair_slots, dtype=int)
        jacobian = np.zeros((len(slots), self.model.nv))
        evaluated_rows = np.flatnonzero(self._evaluated[slots])
        self._update_pair_jacobians(configuration, slots[evaluated_rows])
        jacobian[evaluated_rows] = self._pair_jacobians[slots[evaluated_rows]]
        return jacobian

    nonlinear_feasibility_margins = margins

    def nonlinear_feasibility_selected_margins(self, configuration: mink.Configuration, row_indices: Array) -> Array:
        rows = np.asarray(row_indices, dtype=int).reshape(-1)
        if np.any((rows < 0) | (rows >= len(self.group_pairs))):
            raise IndexError("Exact self-collision selected margin row is out of range")
        if not rows.size:
            return np.zeros((0,), dtype=float)
        unique_rows, inverse = np.unique(rows, return_inverse=True)
        pair_slots = np.concatenate([self._pair_slots_by_group[self.group_pairs[int(group_slot)]] for group_slot in unique_rows])
        center_distances = np.linalg.norm(configuration.data.geom_xpos[self._pair_j[pair_slots]] - configuration.data.geom_xpos[self._pair_i[pair_slots]], axis=1)
        candidate_slots = pair_slots[center_distances - self._pair_radii[pair_slots] < self.detection_distance]
        group_to_selected = np.full((len(self.group_pairs),), -1, dtype=int)
        group_to_selected[unique_rows] = np.arange(unique_rows.size, dtype=int)
        selected_distances = np.full((unique_rows.size,), self.detection_distance, dtype=float)
        candidate_distances, _, _ = self.contact_geometry.query_many(configuration.data, np.column_stack((self._pair_i[candidate_slots], self._pair_j[candidate_slots])), self.detection_distance)
        np.minimum.at(selected_distances, group_to_selected[self._group_slot_by_pair_slot[candidate_slots]], candidate_distances)
        return (selected_distances - self._target_group_distances[unique_rows])[inverse]

    def nonlinear_feasibility_selected_margins_for_bounds(self, configuration: mink.Configuration, row_indices: Array, required_margins: Array) -> Array:
        """Return exact violations and certified boundary values for backtracking."""
        rows = np.asarray(row_indices, dtype=int).reshape(-1)
        required = np.asarray(required_margins, dtype=float).reshape(-1)
        if required.shape != rows.shape:
            raise ValueError("Exact self-collision selected rows and required margins must match")
        if np.any((rows < 0) | (rows >= len(self.group_pairs))):
            raise IndexError("Exact self-collision selected margin row is out of range")
        if not rows.size:
            return np.zeros((0,), dtype=float)
        unique_rows, first, inverse = np.unique(rows, return_index=True, return_inverse=True)
        unique_required = required[first]
        if np.any(required != unique_required[inverse]):
            raise ValueError("Duplicate exact self-collision rows have inconsistent required margins")
        pair_slots = np.concatenate([self._pair_slots_by_group[self.group_pairs[int(group_slot)]] for group_slot in unique_rows])
        group_to_selected = np.full((len(self.group_pairs),), -1, dtype=int)
        group_to_selected[unique_rows] = np.arange(unique_rows.size, dtype=int)
        pair_selected = group_to_selected[self._group_slot_by_pair_slot[pair_slots]]
        center_distances = np.linalg.norm(configuration.data.geom_xpos[self._pair_j[pair_slots]] - configuration.data.geom_xpos[self._pair_i[pair_slots]], axis=1)
        lower_bounds = center_distances - self._pair_radii[pair_slots]
        distance_bounds = self._target_group_distances[unique_rows][pair_selected] + unique_required[pair_selected]
        candidate_slots = pair_slots[lower_bounds < distance_bounds + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M]
        certified_margins = unique_required.copy()
        distances, _, _ = self.contact_geometry.query_many(configuration.data, np.column_stack((self._pair_i[candidate_slots], self._pair_j[candidate_slots])), self.detection_distance)
        np.minimum.at(certified_margins, group_to_selected[self._group_slot_by_pair_slot[candidate_slots]], distances - self._target_group_distances[self._group_slot_by_pair_slot[candidate_slots]])
        return certified_margins[inverse]

    def nonlinear_feasibility_velocity_indices(self, configuration: mink.Configuration) -> tuple[Array, ...] | None:
        del configuration
        if not self.margin_specific_backtracking:
            return None
        return self._group_velocity_indices

    def project_nonlinear_feasible_configuration(self, configuration: mink.Configuration, *, limits, constraints=()) -> Array:
        """Take a minimum-norm common recovery step on the owner's exact tangent."""
        q_projected = np.asarray(configuration.q, dtype=float).copy()
        margins = self.margins(configuration)
        violating_rows = np.flatnonzero(margins < 0.0)
        if not violating_rows.size:
            return q_projected
        pair_slots = self._group_active_pair_slots[violating_rows]
        if np.any(pair_slots < 0):
            raise RuntimeError("Exact self-collision projection lacks an active mesh pair for a penetrating group")
        jacobian = np.asarray([self._distance_jacobian(configuration, int(slot)) for slot in pair_slots], dtype=float)
        problem = mink.build_ik(configuration, [], 1.0, 1.0, limits, constraints)
        previous_count = 0 if problem.h is None else len(problem.h)
        problem.G = -jacobian if problem.G is None else np.vstack((problem.G, -jacobian))
        problem.h = np.zeros(len(violating_rows)) if problem.h is None else np.r_[problem.h, np.zeros(len(violating_rows))]
        fixed_velocity_indices = []
        for limit in limits:
            if isinstance(limit, _StepLimit):
                h = limit.compute_qp_inequalities(configuration, 1.0).h
                fixed_velocity_indices.extend(np.flatnonzero((h[:limit.nv] == 0.) & (h[limit.nv:] == 0.)).tolist())
        problem = _apply_common_collision_recovery(problem, np.r_[np.zeros(previous_count), -margins[violating_rows]], fixed_velocity_indices)
        correction = solve_equality_reduced_qp(problem, "daqp")
        if correction is None:
            raise mink.NoSolutionFound("daqp initial collision recovery")
        if not np.all(np.isfinite(correction)):
            raise FloatingPointError("Initial collision recovery produced a non-finite tangent")
        mujoco.mj_integratePos(self.model, q_projected, correction, 1.0)
        return q_projected

    def minimum_margin(self, configuration: mink.Configuration) -> float:
        margins = self.margins(configuration)
        self._update_stats(self._candidate_groups, 0)
        return np.inf if margins.size == 0 else float(np.min(margins))

    def compute_qp_inequalities(self, configuration: mink.Configuration, dt: float) -> Constraint:
        del dt
        self._update_cache(configuration)
        rows, bounds, recovery = [], [], []
        if self.constrain_all_near_pairs:
            active_pair_slots = np.flatnonzero(self._evaluated & (self._distances < self.detection_distance))
        else:
            closest_pair_slots = self._group_active_pair_slots[np.flatnonzero(self._evaluated_groups & (self._group_distances < self.detection_distance))]
            working_pair_slots = np.asarray(sorted(pair_slot for pair_slot in self._working_pair_slots if self._evaluated[int(pair_slot)] and self._distances[int(pair_slot)] < self.detection_distance), dtype=int)
            active_pair_slots = np.unique(np.concatenate((closest_pair_slots, working_pair_slots)))
        self._update_pair_jacobians(configuration, active_pair_slots)
        for pair_slot_raw in active_pair_slots:
            pair_slot = int(pair_slot_raw)
            group_slot = int(self._group_slot_by_pair_slot[pair_slot])
            distance = float(self._distances[pair_slot])
            rows.append(-self._pair_jacobians[pair_slot])
            # Recover the physical group envelope, not every overlapping convex block at once.
            target_distance = min(float(self._target_group_distances[group_slot]), float(self._group_distances[group_slot]))
            bounds.append(float(self.gain * (distance - target_distance) + self.bound_relaxation))
            recovery.append(self.gain * max(float(self._target_group_distances[group_slot]) - target_distance, 0.0))
        self.linear_recovery_coefficients = np.asarray(recovery, dtype=float)
        self._update_stats(self._candidate_groups, len(rows))
        if not rows:
            return Constraint()
        return Constraint(G=np.asarray(rows, dtype=float).reshape(len(rows), self.model.nv), h=np.asarray(bounds, dtype=float))

    def margin_jacobian(self, configuration):
        margins = self.margins(configuration)
        jacobian = np.zeros((len(margins), self.model.nv))
        for row in np.flatnonzero(self._group_active_pair_slots >= 0): jacobian[row] = self._distance_jacobian(configuration, int(self._group_active_pair_slots[row]))
        return jacobian

    def linearized_feasibility_margins(self, configuration):
        self._update_cache(configuration)
        slots = np.flatnonzero(self._evaluated)
        rows = self._group_slot_by_pair_slot[slots]
        return self._distances[slots] - self._target_group_distances[rows], self.pair_margin_jacobian(configuration, slots), rows


class CollisionEnvelopeTask(MinkTask):
    """A maximum of signed clearances, linearized with every contributing row."""


class MujocoGeomSelfCollisionTask(CollisionEnvelopeTask):
    """Soft signed-distance recovery residual for a MuJoCo-posed collision limit."""

    def __init__(self, collision: MujocoGeomSelfCollisionLimit, *, distance_scale: float | None = None, target_margin: float = 0.0, physical_clearance: bool = False) -> None:
        self.collision = collision
        self.model = collision.model
        scale = float(collision.detection_distance if distance_scale is None else distance_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("MuJoCo self-collision task distance_scale must be positive")
        self.target_margin = max(0.0, float(target_margin))
        self.physical_clearance = bool(physical_clearance)
        super().__init__(cost=np.full((len(collision.group_pairs),), 1.0 / scale, dtype=float), gain=1.0, lm_damping=0.0)

    def compute_error(self, configuration: mink.Configuration) -> Array:
        margins = self.collision.physical_margins(configuration) if self.physical_clearance else self.collision.margins(configuration)
        return np.minimum(margins - self.target_margin, 0.0)

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        error = self.compute_error(configuration)
        jacobian = np.zeros((len(self.collision.group_pairs), self.model.nv), dtype=float)
        for group_slot_raw in np.flatnonzero(error < 0.0):
            group_slot = int(group_slot_raw)
            jacobian[group_slot] = self.collision._distance_jacobian(configuration, int(self.collision._group_active_pair_slots[group_slot]))
        return jacobian

    def linearized_clearance_envelope(self, configuration: mink.Configuration) -> tuple[Array, Array, Array, Array]:
        self.collision._update_cache(configuration)
        slots = np.flatnonzero(self.collision._evaluated)
        group_slots = self.collision._group_slot_by_pair_slot[slots]
        groups, rows = np.unique(group_slots, return_inverse=True)
        targets = self.collision._minimum_group_distances if self.physical_clearance else self.collision._target_group_distances
        margins = self.collision._distances[slots] - targets[group_slots] - self.target_margin
        jacobian = self.collision.pair_margin_jacobian(configuration, slots)
        return jacobian, margins, rows, np.asarray(self.cost)[groups]

    def compute_qp_objective(self, configuration: mink.Configuration) -> Objective:
        error = np.asarray(self.compute_error(configuration), dtype=float)
        jacobian = np.asarray(self.compute_jacobian(configuration), dtype=float)
        cost = np.asarray(self.cost, dtype=float)
        weighted_error = cost * (-float(self.gain) * error)
        weighted_jacobian = cost[:, None] * jacobian
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            H = weighted_jacobian.T @ weighted_jacobian
            c = -weighted_error @ weighted_jacobian
        if not np.all(np.isfinite(H)) or not np.all(np.isfinite(c)):
            raise FloatingPointError("MuJoCo self-collision QP objective is non-finite")
        return Objective(H, c)


def solve_equality_reduced_qp(problem, solver, **solver_options):
    """Solve on the exact affine equality manifold, retaining every inequality."""
    if problem.A is None or not len(problem.A):
        result = qpsolvers.solve_problem(problem, solver=solver, **solver_options)
        return result.x if result.found else None
    A, b = np.asarray(problem.A), np.asarray(problem.b)
    u, singular, vt = np.linalg.svd(A, full_matrices=True)
    rank = int(np.count_nonzero(singular > np.finfo(float).eps * max(A.shape) * singular[0])) if singular.size else 0
    origin = np.einsum('ij,j->i', vt[:rank].T, np.einsum('ij,i->j', u[:, :rank], b) / singular[:rank])
    if np.max(np.abs(np.einsum('ij,j->i', A, origin) - b), initial=0.) > COLLISION_FEASIBILITY_COMPARISON_EPSILON_M: return None
    tangent = vt[rank:].T
    G = None if problem.G is None else np.einsum('ij,jk->ik', problem.G, tangent)
    h = None if problem.h is None else problem.h - np.einsum('ij,j->i', problem.G, origin)
    if not tangent.shape[1]: return origin if h is None or np.min(h, initial=0.) >= -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M else None
    if G is not None:
        constant = np.linalg.norm(G, axis=1) <= np.finfo(float).eps * A.shape[1] * np.linalg.norm(problem.G, axis=1)
        if np.min(h[constant], initial=0.) < -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M: return None
        G, h = G[~constant], h[~constant]
    H = np.einsum('ij,ik->jk', tangent, np.einsum('ij,jk->ik', problem.P, tangent))
    c = np.einsum('ij,i->j', tangent, np.einsum('ij,j->i', problem.P, origin) + problem.q)
    result = qpsolvers.solve_problem(qpsolvers.Problem(H, c, G, h), solver=solver, **solver_options)
    return origin + np.einsum('ij,j->i', tangent, result.x) if result.found and result.x is not None else None


class _CollisionRecoveryInfeasible(mink.NoSolutionFound):
    """The declared local linear recovery problem has no feasible point."""


def _apply_common_collision_recovery(problem, recovery, fixed_velocity_indices):
    """Find the maximum shared recovery inside the declared linear solve manifold."""
    if np.any(recovery > COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
        if fixed_velocity_indices:
            # Zero-width bounds define the exact solve manifold, not two competing inequalities.
            fixed = np.eye(problem.P.shape[0])[np.unique(fixed_velocity_indices)]
            problem.A = fixed if problem.A is None else np.vstack((problem.A, fixed))
            problem.b = np.zeros(len(fixed)) if problem.b is None else np.r_[problem.b, np.zeros(len(fixed))]
        # Geometry determines the greatest simultaneous recovery; tracking chooses the step within it.
        nv = problem.P.shape[0]
        progress_G = np.vstack([np.c_[problem.G, recovery], np.r_[np.zeros(nv), 1.], np.r_[np.zeros(nv), -1.]])
        progress_A = None if problem.A is None else np.c_[problem.A, np.zeros(len(problem.b))]
        from scipy.optimize import linprog
        progress = linprog(np.r_[np.zeros(nv), -1.], A_ub=progress_G, b_ub=np.r_[problem.h, 1., 0.], A_eq=progress_A, b_eq=problem.b, bounds=[(None, None)] * (nv + 1), method="highs", options={"primal_feasibility_tolerance": COLLISION_FEASIBILITY_COMPARISON_EPSILON_M})
        if progress.status == 2: raise _CollisionRecoveryInfeasible("highs linear recovery")
        if not progress.success or not np.all(np.isfinite(progress.x)):
            raise mink.NoSolutionFound("highs linear recovery")
        fraction = float(np.clip(progress.x[-1], 0.0, 1.0))
        problem.h = np.asarray(problem.h) - fraction * recovery
        # Complementary slackness: nonzero LP dual rows are equalities on the maximum-recovery face.
        binding = np.flatnonzero(np.asarray(progress.ineqlin.marginals[:-2]) < 0.0)
        if binding.size:
            problem.A = problem.G[binding] if problem.A is None else np.vstack((problem.A, problem.G[binding]))
            problem.b = problem.h[binding] if problem.b is None else np.r_[problem.b, problem.h[binding]]
    return problem


def _solve_complete_envelope_qp(problem, solver, separators):
    """Solve a subset, adding violated rows until all complete envelopes certify it."""
    known = {row.tobytes()+bound.tobytes() for row,bound in zip(problem.G,problem.h)} if separators else set()
    while True:
        solution = solve_equality_reduced_qp(problem, solver)
        if solution is None: return None
        additions, bounds = [], []
        for separator in separators:
            G,h,groups = separator(solution)
            violation = np.einsum('ij,j->i',G,solution)-h
            for group in np.unique(groups):
                rows = np.flatnonzero((groups==group)&(violation>COLLISION_FEASIBILITY_COMPARISON_EPSILON_M))
                for row in rows[np.argsort(-violation[rows],kind='stable')]:
                    key = G[row].tobytes()+h[row].tobytes()
                    if key in known: continue
                    known.add(key);additions.append(G[row]);bounds.append(h[row]);break
        if not additions: return solution
        problem = qpsolvers.Problem(problem.P,problem.q,np.vstack((problem.G,additions)),np.r_[problem.h,bounds],problem.A,problem.b)


def solve_collision_envelope_ik(configuration, tasks, dt, solver, *, damping, limits, constraints=()):
    """Linearize max-of-clearances with one epigraph variable per semantic group.

    Minimize 1/2 * (cost * s)^2 subject to s >= 0 and s >= -d_i - J_i dq.
    This is exactly the existing group-maximum objective, including simultaneous contacts.
    """
    envelopes = [task for task in tasks if isinstance(task, CollisionEnvelopeTask)]
    regular_tasks = [task for task in tasks if not isinstance(task, CollisionEnvelopeTask)]
    configuration.check_limits(safety_break=False)
    problem = mink.build_ik(configuration, regular_tasks, dt, damping, limits, constraints)
    recovery_columns, fixed_velocity_indices = [], []
    for limit in limits:
        if isinstance(limit, MujocoGeomSelfCollisionLimit):
            recovery_columns.append(limit.linear_recovery_coefficients)
        else:
            constraint = limit.compute_qp_inequalities(configuration, dt)
            if constraint.G is not None:
                recovery_columns.append(np.zeros(len(constraint.h)))
                if isinstance(limit, _StepLimit):
                    fixed_velocity_indices.extend(np.flatnonzero((constraint.h[:limit.nv] == 0.) & (constraint.h[limit.nv:] == 0.)).tolist())
    recovery = np.concatenate(recovery_columns) if recovery_columns else np.zeros(0)
    problem = _apply_common_collision_recovery(problem, recovery, fixed_velocity_indices)
    if np.any(recovery > COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
        for limit in limits:
            if isinstance(limit, MujocoGeomSelfCollisionLimit):
                limit.linear_recovery_lp_count += 1
    complete = tuple(isinstance(task,ObjectCollisionEnvelopeTask) and not task.material_sdf_samples for task in envelopes)
    linearizations = [task.linearized_clearance_envelope(configuration, displacement=np.zeros(configuration.model.nv), allowance=np.zeros(len(task.groups))) if exact else task.linearized_clearance_envelope(configuration) for task,exact in zip(envelopes,complete)]
    slack_count = sum(len(costs) for _, _, _, costs in linearizations)
    if slack_count:
        nv = configuration.model.nv
        H = np.zeros((nv + slack_count, nv + slack_count)); H[:nv, :nv] = problem.P
        c = np.r_[problem.q, np.zeros(slack_count)]
        G = [] if problem.G is None else [np.pad(problem.G, ((0, 0), (0, slack_count)))]
        h = [] if problem.h is None else [problem.h]
        separators = []
        offset = nv
        for task, exact, (jacobian, margins, rows, costs) in zip(envelopes, complete, linearizations):
            count = len(costs)
            H[offset:offset+count, offset:offset+count] = np.diag(np.square(costs))
            if exact:
                def separator(solution,task=task,offset=offset,count=count):
                    J,d,owners,_ = task.linearized_clearance_envelope(configuration,displacement=solution[:nv],allowance=solution[offset:offset+count])
                    matrix = np.zeros((len(d),nv+slack_count));matrix[:,:nv] = -J;matrix[np.arange(len(d)),offset+owners] = -1.
                    return matrix,d,owners
                separators.append(separator)
                selected = np.asarray([indices[np.argmin(margins[indices])] for group in range(count) if len(indices:=np.flatnonzero(rows==group))],dtype=int)
                jacobian,margins,rows = jacobian[selected],margins[selected],rows[selected]
            inequalities = np.zeros((len(rows), nv+slack_count)); inequalities[:, :nv] = -jacobian
            inequalities[np.arange(len(rows)), offset+rows] = -1.
            G.append(inequalities); h.append(margins)
            offset += count
        G.append(np.c_[np.zeros((slack_count, nv)), -np.eye(slack_count)]); h.append(np.zeros(slack_count))
        A = None if problem.A is None else np.pad(problem.A, ((0, 0), (0, slack_count)))
        problem = qpsolvers.Problem(H, c, np.vstack(G), np.concatenate(h), A, problem.b)
    solution = _solve_complete_envelope_qp(problem, solver, separators) if slack_count else solve_equality_reduced_qp(problem, solver)
    if solution is None: raise mink.NoSolutionFound(solver)
    return np.asarray(solution[:configuration.model.nv], dtype=float) / dt


class SDFObjectCollisionLimit(Limit):
    nonlinear_feasibility_velocity_indices_configuration_independent = True

    def __init__(
        self,
        model: mujoco.MjModel,
        primitives: Sequence[PrimitiveCollisionShape],
        *,
        ignored_groups: Iterable[str] = (),
        minimum_distance: float = 0.006,
        detection_distance: float = OBJECT_SDF_QUERY_DISTANCE_M,
        gain: float = 0.85,
        bound_relaxation: float = 0.0,
        sample_count: int = 7,
        error_cap: float = 0.012,
        mesh_sample_count: int = 60000,
        mesh_query_parallel_threshold: int = 2048,
        max_recovery_step: float | None = None,
        blocked_v_indices: Iterable[int] = (),
        group_minimum_distances: dict[str, float] | None = None,
        use_signed_distance_for_open_meshes: bool = False,
        preserve_open_mesh_side: bool = False,
        use_humoto_object_sdf: bool = False,
        use_omomo_signed_sdf: bool = False,
        use_surface_sdf_broadphase: bool = False,
        contact_target_is_clearance: bool = False,
        retain_contact_patch_until_clearance: bool = False,
        nonlinear_feasibility_tolerance: float | None = None,
        soft_feasibility_recovery: bool = False,
        enforce_penetration_recovery: bool = False,
        closest_sample_constraint_per_primitive: bool = False,
        include_all_violated_samples: bool = False,
    ) -> None:
        self.model = model
        ignored = {str(group) for group in ignored_groups}
        self.primitives = tuple(
            p for p in primitives if str(p.group) not in ignored
        )
        self.ignored_groups = tuple(sorted(ignored))
        self.minimum_distance = float(minimum_distance)
        self.detection_distance = float(detection_distance)
        self.gain = float(gain)
        self.bound_relaxation = float(bound_relaxation)
        self.error_cap = max(0.0, float(error_cap))
        self.sample_count = int(max(1, sample_count))
        self.mesh_sample_count = int(max(4096, mesh_sample_count))
        self.mesh_query_parallel_threshold = int(mesh_query_parallel_threshold)
        if self.mesh_query_parallel_threshold < 1:
            raise ValueError("mesh_query_parallel_threshold must be positive")
        self.feature_sample_spacing = 0.003
        if max_recovery_step is None:
            max_recovery_step = 0.5 * float(self.minimum_distance)
        self.max_recovery_step = max(0.0, float(max_recovery_step))
        self.use_signed_distance_for_open_meshes = bool(
            use_signed_distance_for_open_meshes
        )
        self.preserve_open_mesh_side = bool(preserve_open_mesh_side)
        self.use_humoto_object_sdf = bool(use_humoto_object_sdf)
        self.use_omomo_signed_sdf = bool(use_omomo_signed_sdf)
        self.use_surface_sdf_broadphase = bool(use_surface_sdf_broadphase)
        self.use_surface_component_bounds_broadphase = False
        self.contact_target_is_clearance = bool(contact_target_is_clearance)
        self.retain_contact_patch_until_clearance = bool(retain_contact_patch_until_clearance)
        self.nonlinear_feasibility_tolerance = None if nonlinear_feasibility_tolerance is None else max(0.0, float(nonlinear_feasibility_tolerance))
        self.soft_feasibility_recovery = bool(soft_feasibility_recovery)
        self.enforce_penetration_recovery = bool(enforce_penetration_recovery)
        self.closest_sample_constraint_per_primitive = bool(closest_sample_constraint_per_primitive)
        self.include_all_violated_samples = bool(include_all_violated_samples)
        if self.use_humoto_object_sdf and self.use_omomo_signed_sdf:
            raise ValueError("HUMOTO and OMOMO object SDF contracts are mutually exclusive")
        if self.use_omomo_signed_sdf and self.preserve_open_mesh_side:
            raise ValueError("OMOMO signed SDF and open-mesh side preservation are mutually exclusive")
        self.allow_initial_infeasibility = bool(self.use_omomo_signed_sdf)
        self._body_ids = np.asarray([int(p.body_id) for p in self.primitives], dtype=int)
        self._local_a = np.asarray([np.asarray(p.local_a, dtype=float).reshape(3) for p in self.primitives], dtype=float)
        self._local_b = np.asarray([np.asarray(p.local_b, dtype=float).reshape(3) for p in self.primitives], dtype=float)
        self._radii = np.asarray([float(p.radius) for p in self.primitives], dtype=float)
        group_minimum_distances = {
            str(group): float(distance)
            for group, distance in dict(group_minimum_distances or {}).items()
        }
        self._base_allowed_distances = np.asarray(
            [
                group_minimum_distances.get(str(primitive.group), float(self.minimum_distance))
                for primitive in self.primitives
            ],
            dtype=float,
        )
        self._allowed_distances = self._base_allowed_distances.copy()
        self._jac = np.zeros((3, model.nv), dtype=float)
        self._zero_jacr = np.zeros((3, model.nv), dtype=float)
        blocked = np.asarray([int(v) for v in blocked_v_indices], dtype=int).reshape(-1)
        self._blocked_v_indices = blocked[(blocked >= 0) & (blocked < int(model.nv))]
        self.configuration_velocity_indices = np.setdiff1d(
            _body_ancestor_velocity_indices(model, self._body_ids),
            self._blocked_v_indices,
            assume_unique=False,
        )
        self._primitive_velocity_indices = tuple(np.setdiff1d(_body_ancestor_velocity_indices(model, (int(body_id),)), self._blocked_v_indices, assume_unique=False) for body_id in self._body_ids)
        self._disabled_primitives = np.zeros((len(self.primitives),), dtype=bool)
        self._contact_primitives = np.zeros((len(self.primitives),), dtype=bool)
        self._surface_target_objects = np.zeros((0, len(self.primitives)), dtype=bool)
        self._surface_target_distances = np.zeros((len(self.primitives),), dtype=float)
        self._surface_target_activations = np.zeros((len(self.primitives),), dtype=float)
        self._surface_target_sample_indices = np.full((len(self.primitives),), -1, dtype=int)
        self._object_mesh_path: str | None = None
        self._object_sdf = None
        self._objects: list[dict] = []
        self._object_cache: dict[object, object] = {}
        self._sample_query_cache_qpos: Array | None = None
        self._sample_query_cache: tuple[Array, Array, Array, Array, int, int] | None = None
        self._last_sample_indices = np.full((len(self.primitives),), -1, dtype=int)
        self._last_sample_object_indices = np.full((len(self.primitives),), -1, dtype=int)
        self._last_robot_points = np.zeros((len(self.primitives), 3), dtype=float)
        self._last_normals = np.zeros((len(self.primitives), 3), dtype=float)
        self._last_query_sample_count = 0
        self._last_invalid_query_sample_count = 0
        self._last_illegal_penetration_count = 0
        self._last_min_illegal_distance_m = np.nan
        self._last_legal_contact_violation_count = 0
        self._last_min_legal_contact_margin_m = np.nan
        self._last_constraint_violation_count = 0
        self._last_min_constraint_margin_m = np.nan
        self._sample_prim_idx, self._sample_body_ids, self._sample_local_points, self._sample_radii = (
            self._build_fixed_samples()
        )
        self._primitive_sample_indices = tuple(np.flatnonzero(self._sample_prim_idx == primitive_idx) for primitive_idx in range(len(self.primitives)))
        self._sample_velocity_indices = tuple(self._primitive_velocity_indices[int(primitive_idx)] for primitive_idx in self._sample_prim_idx)
        self._sample_group_local_centers = np.zeros((len(self.primitives), 3), dtype=float)
        self._sample_group_bounding_radii = np.zeros((len(self.primitives),), dtype=float)
        for prim_idx in range(len(self.primitives)):
            sample_mask = self._sample_prim_idx == prim_idx
            if not np.any(sample_mask):
                continue
            local_points = self._sample_local_points[sample_mask]
            local_center = np.mean(local_points, axis=0)
            self._sample_group_local_centers[prim_idx] = local_center
            self._sample_group_bounding_radii[prim_idx] = float(np.max(np.linalg.norm(local_points - local_center, axis=1) + self._sample_radii[sample_mask]))
        self._reset_open_mesh_side_reference(0)
        self._base_sample_allowed_distances = self._allowed_distances[self._sample_prim_idx].copy()
        self._sample_allowed_distances = np.zeros((0, self._sample_prim_idx.size), dtype=float)
        self._last_material_clearances = np.zeros(
            (0, self._sample_prim_idx.size),
            dtype=float,
        )
        self._last_object_sample_distances = np.zeros((0, self._sample_prim_idx.size), dtype=float)
        self._last_object_sample_normals = np.zeros((0, self._sample_prim_idx.size, 3), dtype=float)
        self._last_sample_points_world = np.zeros((self._sample_prim_idx.size, 3), dtype=float)
        self._contact_samples = np.zeros((0, self._sample_prim_idx.size), dtype=bool)
        self._contact_localization_samples = np.zeros((0, self._sample_prim_idx.size), dtype=bool)
        self._localized_contact_samples_by_pair: dict[tuple[str, str], np.ndarray] = {}
        self._localized_contact_frame_token: int | None = None
        self._localized_contact_releasing_pairs: set[tuple[str, str]] = set()
        self._surface_target_objects = np.zeros((0, len(self.primitives)), dtype=bool)
        self._surface_target_distances[:] = 0.0
        self._zero_clearance_object_samples = np.zeros(
            (0, self._sample_prim_idx.size),
            dtype=bool,
        )
        self._last_allowed_distances = np.full(
            len(self.primitives),
            0.0,
            dtype=float,
        )
        self._last_allowed_distances[:] = self._allowed_distances
        self.last_stats = self._empty_stats()

    def _invalidate_sample_query_cache(self) -> None:
        self._sample_query_cache_qpos = None
        self._sample_query_cache = None

    def _reset_open_mesh_side_reference(self, object_count: int) -> None:
        self._invalidate_sample_query_cache()
        shape = (int(object_count), self._sample_prim_idx.size)
        self._open_mesh_side_plane_points = np.zeros(shape + (3,), dtype=float)
        self._open_mesh_side_normals = np.zeros(shape + (3,), dtype=float)
        self._open_mesh_side_valid = np.zeros(shape, dtype=bool)
        self._last_open_mesh_side_reference_count = 0

    def _build_fixed_samples(self) -> tuple[Array, Array, Array, Array]:
        prim_indices: list[int] = []
        body_ids: list[int] = []
        local_points: list[Array] = []
        radii: list[float] = []
        if not self.primitives:
            return (
                np.zeros((0,), dtype=int),
                np.zeros((0,), dtype=int),
                np.zeros((0, 3), dtype=float),
                np.zeros((0,), dtype=float),
            )
        ts = np.linspace(0.0, 1.0, self.sample_count, dtype=float)
        if self.sample_count == 1:
            ts = np.asarray([0.5], dtype=float)
        for prim_idx, primitive in enumerate(self.primitives):
            point_cloud = getattr(primitive, "sample_points_local", None)
            if point_cloud is not None:
                pts = np.asarray(point_cloud, dtype=float).reshape(-1, 3)
                if pts.shape[0] == 0 or not np.all(np.isfinite(pts)):
                    raise ValueError(
                        f"Collision primitive {primitive.name!r} has invalid sample points"
                    )
            else:
                a = np.asarray(self._local_a[prim_idx], dtype=float).reshape(3)
                b = np.asarray(self._local_b[prim_idx], dtype=float).reshape(3)
                pts = (0.5 * (a + b)).reshape(1, 3) if float(np.linalg.norm(b - a)) <= 1e-9 else (1.0 - ts[:, None]) * a.reshape(1, 3) + ts[:, None] * b.reshape(1, 3)
            for p in pts:
                prim_indices.append(int(prim_idx))
                body_ids.append(int(primitive.body_id))
                local_points.append(np.asarray(p, dtype=float).reshape(3))
                radii.append(float(self._radii[prim_idx]))
        return (
            np.asarray(prim_indices, dtype=int),
            np.asarray(body_ids, dtype=int),
            np.asarray(local_points, dtype=float).reshape(-1, 3),
            np.asarray(radii, dtype=float).reshape(-1),
        )

    def _empty_stats(self) -> dict:
        return {
            "primitive_count": int(len(self.primitives)),
            "active_count": 0,
            "min_distance_m": np.nan,
            "closest_primitive": None,
            "closest_object_sample": None,
            "closest_object_name": None,
            "object_active": False,
            "object_count": int(len(self._objects)),
            "ignored_groups": self.ignored_groups,
            "geometry_mode": "mesh_sdf",
            "object_mesh_path": self._object_mesh_path,
            "object_mesh_paths": tuple(str(obj.get("mesh_path", "")) for obj in self._objects),
            "object_scales": tuple(float(obj.get("scale", 1.0)) for obj in self._objects),
            "distance_mode": "approx_mesh_sdf_capsule_samples",
            "use_signed_distance_for_open_meshes": bool(
                self.use_signed_distance_for_open_meshes
            ),
            "preserve_open_mesh_side": bool(self.preserve_open_mesh_side),
            "use_omomo_signed_sdf": bool(self.use_omomo_signed_sdf),
            "use_surface_sdf_broadphase": bool(self.use_surface_sdf_broadphase),
            "contact_target_is_clearance": bool(self.contact_target_is_clearance),
            "nonlinear_feasibility_tolerance_m": np.nan if self.nonlinear_feasibility_tolerance is None else float(self.nonlinear_feasibility_tolerance),
            "closest_sample_constraint_per_primitive": bool(self.closest_sample_constraint_per_primitive),
            "include_all_violated_samples": bool(self.include_all_violated_samples),
            "open_mesh_side_reference_count": int(
                self._last_open_mesh_side_reference_count
            ),
            "object_is_watertight": bool(
                getattr(getattr(self._object_sdf, "mesh", None), "is_watertight", False)
            ),
            "sdf_sample_count": int(self.mesh_sample_count),
            "capsule_sample_count": int(self.sample_count),
            "sdf_query_sample_count": int(self._last_query_sample_count),
            "invalid_query_sample_count": int(self._last_invalid_query_sample_count),
            "minimum_distance_m": float(self.minimum_distance),
            "detection_distance_m": float(self.detection_distance),
            "gain": float(self.gain),
            "min_allowed_distance_m": (
                float(np.min(self._sample_allowed_distances))
                if self._sample_allowed_distances.size
                else float(np.min(self._allowed_distances)) if self._allowed_distances.size else np.nan
            ),
            "error_cap_m": float(self.error_cap),
            "max_recovery_step_m": float(self.max_recovery_step),
            "blocked_v_indices": self._blocked_v_indices.tolist(),
            "preserve_seed_distances": False,
            "seed_disabled_count": 0,
            "disabled_primitive_count": int(np.count_nonzero(self._disabled_primitives)),
            "contact_primitive_count": int(np.count_nonzero(self._contact_primitives)),
            "contact_sample_count": int(np.count_nonzero(self._contact_samples)),
            "zero_clearance_object_sample_count": int(
                np.count_nonzero(self._zero_clearance_object_samples)
            ),
            "illegal_penetration_count": int(self._last_illegal_penetration_count),
            "min_illegal_distance_m": float(self._last_min_illegal_distance_m),
            "legal_contact_violation_count": int(self._last_legal_contact_violation_count),
            "min_legal_contact_margin_m": float(self._last_min_legal_contact_margin_m),
            "constraint_violation_count": int(self._last_constraint_violation_count),
            "min_constraint_margin_m": float(self._last_min_constraint_margin_m),
        }

    def _load_object_sdf(
        self,
        mesh_path: str,
        cache_key=None,
        *,
        auto_unit_scale: bool = True,
    ):
        key = (
            str(mesh_path),
            None if cache_key is None else str(cache_key),
            bool(auto_unit_scale),
            bool(self.use_humoto_object_sdf),
        )
        cached = self._object_cache.get(key)
        if cached is not None:
            return cached
        from geometry.humoto_object_sdf import ApproxMeshSDF, HumotoMeshSDF

        sdf_type = HumotoMeshSDF if self.use_humoto_object_sdf else ApproxMeshSDF
        sdf = sdf_type(
            mesh_path,
            auto_unit_scale=bool(auto_unit_scale),
            n_samples=int(self.mesh_sample_count),
            feature_sample_spacing=float(self.feature_sample_spacing),
            parallel_query_threshold=int(self.mesh_query_parallel_threshold),
        )
        self._object_cache[key] = sdf
        return sdf

    def _reset_objects(self) -> None:
        self._invalidate_sample_query_cache()
        self._object_mesh_path = None
        self._object_sdf = None
        self._objects = []
        self._allowed_distances[:] = self._base_allowed_distances
        self._disabled_primitives[:] = False
        self._contact_primitives[:] = False
        self._base_sample_allowed_distances = self._allowed_distances[self._sample_prim_idx].copy()
        self._sample_allowed_distances = np.zeros((0, self._sample_prim_idx.size), dtype=float)
        self._last_material_clearances = np.zeros(
            (0, self._sample_prim_idx.size),
            dtype=float,
        )
        self._last_object_sample_distances = np.zeros((0, self._sample_prim_idx.size), dtype=float)
        self._last_object_sample_normals = np.zeros((0, self._sample_prim_idx.size, 3), dtype=float)
        self._last_sample_points_world = np.zeros((self._sample_prim_idx.size, 3), dtype=float)
        self._contact_samples = np.zeros((0, self._sample_prim_idx.size), dtype=bool)
        self._contact_localization_samples = np.zeros((0, self._sample_prim_idx.size), dtype=bool)
        self._surface_target_objects = np.zeros((0, len(self.primitives)), dtype=bool)
        self._surface_target_distances[:] = 0.0
        self._zero_clearance_object_samples = np.zeros(
            (0, self._sample_prim_idx.size),
            dtype=bool,
        )
        self._last_allowed_distances[:] = self._allowed_distances
        self._last_sample_indices[:] = -1
        self._last_sample_object_indices[:] = -1
        self._last_query_sample_count = 0
        self._last_invalid_query_sample_count = 0
        self._last_illegal_penetration_count = 0
        self._last_min_illegal_distance_m = np.nan
        self._last_legal_contact_violation_count = 0
        self._last_min_legal_contact_margin_m = np.nan
        self._last_constraint_violation_count = 0
        self._last_min_constraint_margin_m = np.nan
        self._reset_open_mesh_side_reference(0)


    def set_objects(self, objects: Sequence[dict]) -> None:
        self._reset_objects()
        active_objects: list[dict] = []
        for object_idx, entry in enumerate(objects or ()):
            pose_raw = entry.get("pose", None)
            if pose_raw is None:
                continue
            pose = np.asarray(pose_raw, dtype=float)
            mesh_path = _coerce_optional_text(entry.get("mesh_path", None))
            if (
                mesh_path is None
                or not self.is_rigid_object_pose(pose)
            ):
                continue
            if not Path(mesh_path).exists():
                raise FileNotFoundError(f"Object mesh file not found for SDF collision: {mesh_path}")
            scale = float(entry.get("scale", 1.0))
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError(
                    f"Object mesh scale must be finite and positive: "
                    f"name={entry.get('name', object_idx)!r}, scale={scale}"
                )
            auto_unit_scale = bool(entry.get("auto_unit_scale", True))
            cache_name = entry.get("name", object_idx)
            sdf = entry.get("sdf", None)
            if sdf is None:
                try:
                    sdf = self._load_object_sdf(
                        mesh_path,
                        cache_key=f"{object_idx}:{cache_name}",
                        auto_unit_scale=auto_unit_scale,
                    )
                except Exception as exc:
                    raise RuntimeError(f"Failed to load object mesh SDF: {mesh_path}") from exc
            elif (
                not hasattr(sdf, "mesh")
                or not callable(getattr(sdf, "update_pose", None))
                or not callable(getattr(sdf, "surface_query_world", None))
                or not callable(getattr(sdf, "unsigned_surface_query_world", None))
            ):
                raise TypeError(
                    f"Prebuilt object SDF is invalid for {cache_name!r}"
                )
            if self.use_omomo_signed_sdf:
                if auto_unit_scale:
                    raise ValueError("OMOMO signed SDF requires an explicit physical mesh scale")
                sdf.prepare_omomo_signed_sdf()
            pose = pose.copy()
            scaled_pose = pose.copy()
            scaled_pose[:3, :3] *= scale
            sdf.update_pose(scaled_pose)
            if self.use_omomo_signed_sdf:
                local_bounds = np.stack(
                    (
                        np.asarray(sdf._omomo_sdf_grid_min, dtype=float),
                        np.asarray(sdf._omomo_sdf_grid_max, dtype=float),
                    ),
                    axis=0,
                )
                if local_bounds.shape != (2, 3) or not np.all(np.isfinite(local_bounds)) or np.any(local_bounds[1] <= local_bounds[0]):
                    raise ValueError(f"OMOMO material SDF has invalid grid bounds: {cache_name!r}")
                bounds = _transform_local_bounds(local_bounds, scaled_pose)
            else:
                try:
                    bounds = _transform_local_bounds(np.asarray(sdf.mesh.bounds, dtype=float), scaled_pose)
                except Exception:
                    bounds = None
            active_objects.append({
                "pose": pose,
                "scaled_pose": scaled_pose,
                "scale": scale,
                "mesh_path": str(mesh_path),
                "name": str(entry.get("name", f"object_{object_idx}")),
                "sdf": sdf,
                "is_watertight": bool(getattr(sdf.mesh, "is_watertight", False)),
                "bounds": bounds,
            })
        self._objects = active_objects
        object_count = int(len(self._objects))
        self._sample_allowed_distances = np.broadcast_to(
            self._base_sample_allowed_distances.reshape(1, -1),
            (object_count, self._sample_prim_idx.size),
        ).copy()
        self._last_material_clearances = np.full(
            (object_count, self._sample_prim_idx.size),
            np.inf,
            dtype=float,
        )
        self._contact_samples = np.zeros(
            (object_count, self._sample_prim_idx.size),
            dtype=bool,
        )
        self._contact_localization_samples = np.zeros(
            (object_count, self._sample_prim_idx.size),
            dtype=bool,
        )
        self._surface_target_objects = np.zeros(
            (object_count, len(self.primitives)),
            dtype=bool,
        )
        self._surface_target_distances[:] = 0.0
        self._zero_clearance_object_samples = np.zeros(
            (object_count, self._sample_prim_idx.size),
            dtype=bool,
        )
        self._reset_open_mesh_side_reference(object_count)
        if self._objects:
            first = self._objects[0]
            self._object_mesh_path = str(first["mesh_path"])
            self._object_sdf = first["sdf"]
        self.last_stats = self._empty_stats()

    @staticmethod
    def _object_key(entry: dict) -> tuple[str, str]:
        name = str(entry.get("name", "")).strip()
        mesh_path = _coerce_optional_text(entry.get("mesh_path", None))
        if mesh_path is None:
            return name, ""
        return name, str(mesh_path)

    @staticmethod
    def is_rigid_object_pose(object_pose: Array) -> bool:
        pose = np.asarray(object_pose, dtype=float)
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            return False
        rotation = pose[:3, :3]
        return bool(
            np.allclose(
                rotation.T @ rotation,
                np.eye(3),
                atol=1e-4,
                rtol=1e-4,
            )
            and abs(float(np.linalg.det(rotation)) - 1.0) <= 1e-3
            and np.allclose(
                pose[3],
                np.asarray([0.0, 0.0, 0.0, 1.0]),
                atol=1e-6,
                rtol=0.0,
            )
        )

    def set_open_mesh_side_reference(
        self,
        previous_sample_points_world: Array | None,
        previous_objects: Sequence[dict],
        *,
        contact_references: Iterable[dict] = (),
        orient_by_group: bool = False,
    ) -> None:
        self._open_mesh_side_plane_points[:] = 0.0
        self._open_mesh_side_normals[:] = 0.0
        self._open_mesh_side_valid[:] = False
        self._last_open_mesh_side_reference_count = 0
        if (
            not self.preserve_open_mesh_side
            or previous_sample_points_world is None
            or not self._objects
        ):
            return

        previous_points = np.asarray(previous_sample_points_world, dtype=float).reshape(-1, 3)
        sample_count = int(self._sample_prim_idx.size)
        if previous_points.shape != (sample_count, 3):
            raise ValueError(
                "Open-mesh side reference must match the fixed collision sample count"
            )

        previous_by_key = {
            self._object_key(dict(entry)): dict(entry)
            for entry in tuple(previous_objects or ())
        }
        enabled_samples = ~self._disabled_primitives[self._sample_prim_idx]
        sample_groups = np.asarray([str(self.primitives[int(primitive_idx)].group) for primitive_idx in self._sample_prim_idx], dtype=object)
        explicit_group_normals = {}
        for spec in tuple(contact_references or ()):
            reference_point = np.asarray(spec.get("side_reference_point", None), dtype=float).reshape(3)
            reference_normal = _unit(np.asarray(spec.get("side_reference_normal", None), dtype=float).reshape(3))
            if not np.all(np.isfinite(reference_point)) or reference_normal is None:
                raise ValueError(f"Open-mesh contact side reference is invalid for group={str(spec.get('group', '')).strip()!r}, object={str(spec.get('object_name', '')).strip()!r}")
            explicit_group_normals[(str(spec.get("group", "")).strip(), str(spec.get("object_name", "")).strip())] = reference_normal

        for object_idx, obj in enumerate(self._objects):
            if bool(obj.get("is_watertight", False)):
                continue
            previous_entry = previous_by_key.get(self._object_key(obj), None)
            if previous_entry is None:
                continue
            previous_pose_raw = previous_entry.get("pose", None)
            if previous_pose_raw is None:
                continue
            previous_pose = np.asarray(previous_pose_raw, dtype=float)
            previous_scale = float(previous_entry.get("scale", 1.0))
            if not np.isfinite(previous_scale) or previous_scale <= 0.0:
                continue
            if not self.is_rigid_object_pose(previous_pose):
                continue
            current_scaled_pose = np.asarray(obj["scaled_pose"], dtype=float)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                previous_object_points = (
                    (previous_points - previous_pose[:3, 3].reshape(1, 3))
                    @ previous_pose[:3, :3]
                    / previous_scale
                )
                previous_in_current_world = (
                    previous_object_points @ current_scaled_pose[:3, :3].T
                    + current_scaled_pose[:3, 3].reshape(1, 3)
                )
            valid = (
                enabled_samples
                & np.all(np.isfinite(previous_in_current_world), axis=1)
            )
            nearby = self._candidate_samples(
                previous_in_current_world,
                obj.get("bounds", None),
            )
            nearby_mask = np.zeros((sample_count,), dtype=bool)
            nearby_mask[nearby] = True
            sample_indices = np.flatnonzero(valid & nearby_mask)
            if sample_indices.size == 0:
                continue
            reference_points = previous_in_current_world[sample_indices]
            feature_band = (
                float(self.detection_distance + self.minimum_distance + 0.01)
                + self._sample_radii[sample_indices]
            )
            _, _, nearest_world, _ = obj["sdf"].surface_query_world(
                reference_points,
                need_nearest=True,
                feature_query_distance=feature_band,
            )
            nearest = np.asarray(nearest_world, dtype=float).reshape(-1, 3)
            side_vectors = reference_points - nearest
            side_norms = np.linalg.norm(side_vectors, axis=1)
            side_valid = (
                np.all(np.isfinite(nearest), axis=1)
                & np.all(np.isfinite(side_vectors), axis=1)
                & (side_norms > 1e-7)
            )
            if not np.any(side_valid):
                continue
            valid_indices = sample_indices[side_valid]
            self._open_mesh_side_plane_points[object_idx, valid_indices] = (
                nearest[side_valid]
            )
            self._open_mesh_side_normals[object_idx, valid_indices] = (
                side_vectors[side_valid] / side_norms[side_valid, None]
            )
            self._open_mesh_side_valid[object_idx, valid_indices] = True
            if bool(orient_by_group):
                object_name = str(obj.get("name", "")).strip()
                for group in tuple(dict.fromkeys(sample_groups[valid_indices].tolist())):
                    group_indices = valid_indices[sample_groups[valid_indices] == group]
                    desired_normal = explicit_group_normals.get((str(group), object_name), None)
                    if desired_normal is None:
                        group_reference = np.mean(previous_in_current_world[group_indices], axis=0)
                        _, _, group_nearest_raw, group_surface_normal_raw = obj["sdf"].surface_query_world(group_reference.reshape(1, 3), need_nearest=True, feature_query_distance=np.inf)
                        group_nearest = np.asarray(group_nearest_raw, dtype=float).reshape(3)
                        desired_normal = _unit(group_reference - group_nearest)
                        if desired_normal is None:
                            desired_normal = _unit(np.asarray(group_surface_normal_raw, dtype=float).reshape(3))
                    if desired_normal is None:
                        raise FloatingPointError(f"Open-mesh group side reference is undefined for group={group!r}, object={object_name!r}")
                    group_normals = self._open_mesh_side_normals[object_idx, group_indices]
                    flip = np.einsum("ij,j->i", group_normals, desired_normal) < 0.0
                    self._open_mesh_side_normals[object_idx, group_indices[flip]] *= -1.0

        self._last_open_mesh_side_reference_count = int(
            np.count_nonzero(self._open_mesh_side_valid)
        )


    def set_disabled_groups(self, groups: Iterable[str]) -> None:
        self._invalidate_sample_query_cache()
        disabled = {str(group) for group in groups}
        self._disabled_primitives[:] = np.asarray(
            [
                str(primitive.group) in disabled
                for primitive in self.primitives
            ],
            dtype=bool,
        )

    def set_surface_targets(self, targets: Iterable[dict]) -> None:
        self._invalidate_sample_query_cache()
        self._surface_target_objects[:] = False
        self._surface_target_distances[:] = 0.0
        self._surface_target_activations[:] = 0.0
        self._surface_target_sample_indices[:] = -1
        object_indices_by_name: dict[str, list[int]] = {}
        for object_idx, obj in enumerate(self._objects):
            name = str(obj.get("name", "")).strip()
            if name:
                object_indices_by_name.setdefault(name, []).append(int(object_idx))
        for spec in tuple(targets or ()):
            primitive_index = int(spec["primitive_index"])
            if primitive_index < 0 or primitive_index >= len(self.primitives):
                raise ValueError(f"Surface target primitive index is out of range: {primitive_index}")
            object_names = tuple(dict.fromkeys(str(name).strip() for name in spec.get("object_names", ()) if str(name).strip()))
            missing = tuple(name for name in object_names if name not in object_indices_by_name)
            if missing:
                raise ValueError(f"Surface target references unknown object(s): {missing}")
            object_indices = tuple(index for name in object_names for index in object_indices_by_name[name])
            if not object_indices:
                raise ValueError(f"Surface target for {self.primitives[primitive_index].name!r} has no object")
            target_distance = float(spec.get("target_distance", 0.0))
            if not np.isfinite(target_distance):
                raise ValueError("Surface target distance must be finite")
            activation = float(spec.get("activation", 1.0))
            sample_index = int(spec["sample_index"])
            if sample_index not in self._primitive_sample_indices[primitive_index]:
                raise ValueError("Surface target sample does not belong to its primitive")
            if not np.isfinite(activation) or activation < 0.0 or activation > 1.0:
                raise ValueError("Surface target activation must be within [0, 1]")
            self._surface_target_objects[np.asarray(object_indices, dtype=int), primitive_index] = True
            self._surface_target_distances[primitive_index] = target_distance
            self._surface_target_activations[primitive_index] = activation
            self._surface_target_sample_indices[primitive_index] = sample_index

    def set_contact_points(self, contact_points: Iterable[dict], *, target_distance: float = 0.0, reset: bool = True) -> None:
        if reset:
            self._invalidate_sample_query_cache()
            self._contact_primitives[:] = False
            self._contact_samples[:] = False
            self._zero_clearance_object_samples[:] = False
            if self._sample_allowed_distances.size:
                self._sample_allowed_distances[:] = self._base_sample_allowed_distances.reshape(1, -1)
        object_indices_by_name: dict[str, list[int]] = {}
        for object_idx, obj in enumerate(self._objects):
            name = str(obj.get("name", "")).strip()
            if name:
                object_indices_by_name.setdefault(name, []).append(int(object_idx))
        target = float(target_distance)
        for spec in tuple(contact_points or ()):
            body_name = str(spec.get("frame_name", spec.get("body_name", ""))).strip()
            object_names = tuple(
                str(name).strip()
                for name in spec.get("object_names", ())
                if str(name).strip()
            )
            object_indices = sorted({
                object_idx
                for name in object_names
                for object_idx in object_indices_by_name.get(name, ())
            })
            if not object_indices:
                continue
            alpha = float(np.clip(spec.get("alpha", 1.0), 0.0, 1.0))
            if alpha <= 1e-12:
                continue

            point_patch: list[int] = []
            try:
                body_id = int(self.model.body(body_name).id)
                local_point = np.asarray(spec["local_point"], dtype=float).reshape(3)
            except (KeyError, TypeError, ValueError):
                body_id = -1
                local_point = None
            if body_id >= 0 and local_point is not None:
                candidates = np.flatnonzero(self._sample_body_ids == body_id)
                if candidates.size:
                    distances = np.linalg.norm(
                        self._sample_local_points[candidates] - local_point,
                        axis=1,
                    )
                    nearest_distance = float(np.min(distances))
                    point_patch.extend(
                        candidates[
                            distances
                            <= nearest_distance + self._sample_radii[candidates] + 1e-12
                        ].tolist()
                    )
            patch = np.asarray(sorted(set(int(v) for v in point_patch)), dtype=int)
            for sample_idx_raw in patch:
                sample_idx = int(sample_idx_raw)
                prim_idx = int(self._sample_prim_idx[sample_idx])
                self._contact_primitives[prim_idx] = True
                default_allowed = float(self._allowed_distances[prim_idx])
                contact_allowed = (
                    target
                    if self.contact_target_is_clearance
                    else target - float(self._sample_radii[sample_idx])
                )
                allowed = (1.0 - alpha) * default_allowed + alpha * contact_allowed
                for object_idx in object_indices:
                    self._contact_samples[object_idx, sample_idx] = True
                    self._sample_allowed_distances[object_idx, sample_idx] = min(float(self._sample_allowed_distances[object_idx, sample_idx]), allowed)

    def set_localized_group_object_contacts(
        self,
        pairs: Iterable[dict],
        configuration: mink.Configuration,
        frame_token: int,
        *,
        reset: bool = True,
    ) -> None:
        self._invalidate_sample_query_cache()
        if reset:
            self._contact_primitives[:] = False
            self._zero_clearance_object_samples[:] = False
            self._contact_samples[:] = False
            if self._sample_allowed_distances.size:
                self._sample_allowed_distances[:] = self._base_sample_allowed_distances.reshape(1, -1)
        object_indices_by_name: dict[str, list[int]] = {}
        for object_idx, obj in enumerate(self._objects):
            name = str(obj.get("name", "")).strip()
            if name:
                object_indices_by_name.setdefault(name, []).append(
                    int(object_idx)
                )
        sample_indices_by_group: dict[str, np.ndarray] = {}
        for group in tuple(dict.fromkeys(str(primitive.group) for primitive in self.primitives)):
            primitive_indices = np.asarray([primitive_idx for primitive_idx, primitive in enumerate(self.primitives) if str(primitive.group) == group], dtype=int)
            sample_indices_by_group[group] = np.flatnonzero(np.isin(self._sample_prim_idx, primitive_indices))
        pair_keys: set[tuple[str, str]] = set()
        for spec in tuple(pairs or ()):
            group = str(spec.get("group", "")).strip()
            if group not in sample_indices_by_group:
                raise ValueError(
                    f"Unknown body-object contact group: {group!r}"
                )
            object_name = str(spec.get("object_name", "")).strip()
            if object_name not in object_indices_by_name:
                raise ValueError(
                    "Body-object contact references unknown scene object: "
                    f"{object_name!r}"
                )
            alpha = float(np.clip(spec.get("alpha", 1.0), 0.0, 1.0))
            if alpha <= 0.0:
                continue
            pair_key = (group, object_name)
            if pair_key in pair_keys:
                raise ValueError(f"Duplicate body-object contact pair: {pair_key}")
            pair_keys.add(pair_key)

        token = int(frame_token)
        continuous_next_frame = self._localized_contact_frame_token is not None and token == int(self._localized_contact_frame_token) + 1
        retained_samples = dict(self._localized_contact_samples_by_pair) if continuous_next_frame else {}
        releasing_keys = set()
        release_candidates = set(retained_samples) - pair_keys if self.retain_contact_patch_until_clearance else set()
        if release_candidates:
            self._contact_localization_samples[:] = False
            for group, object_name in release_candidates:
                for object_idx in object_indices_by_name[object_name]:
                    self._contact_localization_samples[int(object_idx), retained_samples[(group, object_name)]] = True
            self._invalidate_sample_query_cache()
            distances, _, _ = self._sample_object_distances_and_normals(configuration.data)
            self._contact_localization_samples[:] = False
            for group, object_name in release_candidates:
                patch_samples = retained_samples[(group, object_name)]
                patch_distances = np.min(distances[np.asarray(object_indices_by_name[object_name], dtype=int)[:, None], patch_samples[None, :]], axis=0)
                patch_targets = self._base_sample_allowed_distances[patch_samples]
                if not np.all(np.isfinite(patch_distances) & (patch_distances >= patch_targets - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)):
                    releasing_keys.add((group, object_name))
        active_keys = pair_keys | releasing_keys
        self._localized_contact_samples_by_pair = {key: samples for key, samples in retained_samples.items() if key in active_keys}
        self._localized_contact_releasing_pairs = releasing_keys
        keys_to_localize = active_keys - set(self._localized_contact_samples_by_pair) if continuous_next_frame else active_keys
        if keys_to_localize:
            self._contact_localization_samples[:] = False
            for group, object_name in keys_to_localize:
                for object_idx in object_indices_by_name[object_name]:
                    self._contact_localization_samples[int(object_idx), sample_indices_by_group[group]] = True
            self._invalidate_sample_query_cache()
            distances, _, _ = self._sample_object_distances_and_normals(configuration.data)
            self._contact_localization_samples[:] = False
            for group, object_name in keys_to_localize:
                group_samples = sample_indices_by_group[group]
                object_distances = distances[np.asarray(object_indices_by_name[object_name], dtype=int)[:, None], group_samples[None, :]]
                nearest_distance = np.min(np.abs(object_distances), axis=0)
                finite = np.isfinite(nearest_distance)
                if not np.any(finite):
                    raise RuntimeError(f"Body-object contact pair {(group, object_name)} has no finite robot surface distance")
                minimum_distance = float(np.min(nearest_distance[finite]))
                patch_band = float(np.max(self._base_sample_allowed_distances[group_samples]))
                patch_samples = group_samples[finite & (nearest_distance <= minimum_distance + patch_band + 1e-12)]
                if patch_samples.size == 0:
                    raise RuntimeError(f"Body-object contact pair {(group, object_name)} selected no robot surface samples")
                self._localized_contact_samples_by_pair[(group, object_name)] = patch_samples

        for group, object_name in active_keys:
            patch_samples = self._localized_contact_samples_by_pair[(group, object_name)]
            patch_primitives = np.unique(self._sample_prim_idx[patch_samples])
            self._contact_primitives[patch_primitives] = True
            for object_idx in object_indices_by_name[object_name]:
                self._zero_clearance_object_samples[int(object_idx), patch_samples] = True
                self._contact_samples[int(object_idx), patch_samples] = True
                self._sample_allowed_distances[int(object_idx), patch_samples] = 0.0
        self._localized_contact_frame_token = token


    def _sample_points_world(self, data: mujoco.MjData) -> Array:
        if self._sample_local_points.size == 0:
            return np.zeros((0, 3), dtype=float)
        xpos = np.asarray(data.xpos[self._sample_body_ids], dtype=float).reshape(-1, 3)
        xmat = np.asarray(data.xmat[self._sample_body_ids], dtype=float).reshape(-1, 3, 3)
        return xpos + np.einsum("nij,nj->ni", xmat, self._sample_local_points)

    def _candidate_samples(self, sample_points: Array, obj_world_bounds: Array | None, *, include_disabled: bool = False) -> Array:
        if not sample_points.size: return np.zeros(0, dtype=int)
        enabled = np.arange(self._sample_prim_idx.size) if include_disabled else np.flatnonzero(~self._disabled_primitives[self._sample_prim_idx])
        if not enabled.size or obj_world_bounds is None: return enabled
        points = sample_points[enabled]
        sep = np.maximum(np.maximum(np.asarray(obj_world_bounds[0]).reshape(1, 3) - points, points - np.asarray(obj_world_bounds[1]).reshape(1, 3)), 0.0)
        lower_bound = np.linalg.norm(sep, axis=1) - self._sample_radii[enabled]
        margins = np.maximum(float(self.detection_distance), self._allowed_distances[self._sample_prim_idx[enabled]])
        return enabled[lower_bound <= margins]

    def _surface_sdf_candidate_samples(self, data: mujoco.MjData, object_idx: int, obj: dict, candidate_indices: Array) -> Array:
        candidate_indices = np.asarray(candidate_indices, dtype=int).reshape(-1)
        if candidate_indices.size == 0:
            return candidate_indices
        primitive_indices = np.unique(self._sample_prim_idx[candidate_indices])
        body_ids = self._body_ids[primitive_indices]
        center_world = np.asarray(data.xpos[body_ids], dtype=float) + np.einsum("nij,nj->ni", np.asarray(data.xmat[body_ids], dtype=float).reshape(-1, 3, 3), self._sample_group_local_centers[primitive_indices])
        group_radii = self._sample_group_bounding_radii[primitive_indices]
        group_detection = np.asarray([max(float(self.detection_distance), float(np.max(self._sample_allowed_distances[int(object_idx), self._primitive_sample_indices[int(prim_idx)]]))) for prim_idx in primitive_indices], dtype=float)
        surface_distance = np.asarray(obj["sdf"].unsigned_surface_query_world(center_world, need_nearest=False, feature_query_distance=np.inf)[0], dtype=float).reshape(-1)
        if not np.all(np.isfinite(surface_distance)):
            raise FloatingPointError("Surface-SDF link broadphase returned non-finite distances")
        keep = (surface_distance - group_radii) <= group_detection
        if bool(obj.get("is_watertight", False)) and self.use_surface_component_bounds_broadphase:
            component_bounds = np.asarray(obj["sdf"].surface_component_bounds_obj(), dtype=float).reshape(-1, 2, 3)
            centers_obj = np.asarray(obj["sdf"]._to_obj(center_world), dtype=float).reshape(-1, 3)
            separation = np.maximum(np.maximum(component_bounds[None, :, 0] - centers_obj[:, None], centers_obj[:, None] - component_bounds[None, :, 1]), 0.0)
            keep |= np.any(np.linalg.norm(separation, axis=2) <= ((group_radii + group_detection) / float(obj.get("scale", 1.0)))[:, None], axis=1)
        elif bool(obj.get("is_watertight", False)) and obj.get("bounds", None) is not None:
            bounds = np.asarray(obj["bounds"], dtype=float).reshape(2, 3)
            keep |= np.all((center_world >= bounds[0]) & (center_world <= bounds[1]), axis=1)
        keep_primitive_mask = np.zeros((len(self.primitives),), dtype=bool)
        keep_primitive_mask[primitive_indices[keep]] = True
        return candidate_indices[keep_primitive_mask[self._sample_prim_idx[candidate_indices]]]

    def _sample_object_distances_and_normals(self, data: mujoco.MjData) -> tuple[Array, Array, Array]:
        qpos = np.asarray(data.qpos, dtype=float).reshape(-1)
        if self._sample_query_cache_qpos is not None and self._sample_query_cache is not None and np.array_equal(qpos, self._sample_query_cache_qpos):
            distances, sample_points, normals, material_clearances, query_count, invalid_count = self._sample_query_cache
            self._last_material_clearances = material_clearances.copy()
            self._last_query_sample_count = int(query_count)
            self._last_invalid_query_sample_count = int(invalid_count)
            return distances.copy(), sample_points.copy(), normals.copy()
        distances, sample_points, normals = self._compute_sample_object_distances_and_normals(data)
        self._sample_query_cache_qpos = qpos.copy()
        self._sample_query_cache = (
            distances.copy(),
            sample_points.copy(),
            normals.copy(),
            self._last_material_clearances.copy(),
            int(self._last_query_sample_count),
            int(self._last_invalid_query_sample_count),
        )
        return distances, sample_points, normals

    def _compute_sample_object_distances_and_normals(self, data: mujoco.MjData) -> tuple[Array, Array, Array]:
        sample_points = self._sample_points_world(data)
        distances = np.full((len(self._objects), self._sample_prim_idx.size), np.inf, dtype=float)
        self._last_material_clearances = np.full_like(distances, np.inf)
        normals = np.zeros((len(self._objects), self._sample_prim_idx.size, 3), dtype=float)
        self._last_query_sample_count = 0
        self._last_invalid_query_sample_count = 0
        if not self._objects or sample_points.size == 0:
            return distances, sample_points, normals

        for object_idx, obj in enumerate(self._objects):
            candidate_indices = self._candidate_samples(sample_points, obj.get("bounds", None))
            if self._surface_target_objects.shape == (
                len(self._objects),
                len(self.primitives),
            ):
                target_primitives = np.flatnonzero(
                    self._surface_target_objects[int(object_idx)]
                )
                if target_primitives.size:
                    candidate_indices = np.union1d(
                        candidate_indices,
                        np.flatnonzero(
                            np.isin(
                                self._sample_prim_idx,
                                target_primitives,
                            )
                            & ~self._disabled_primitives[
                                self._sample_prim_idx
                            ]
                        ),
                    )
            if not self.use_omomo_signed_sdf and self.use_surface_sdf_broadphase:
                candidate_indices = self._surface_sdf_candidate_samples(data, object_idx, obj, candidate_indices)
            if self._contact_localization_samples.shape == (len(self._objects), self._sample_prim_idx.size):
                candidate_indices = np.union1d(candidate_indices, np.flatnonzero(self._contact_localization_samples[int(object_idx)] & ~self._disabled_primitives[self._sample_prim_idx]))
            self._last_query_sample_count += int(candidate_indices.size)
            if candidate_indices.size == 0:
                continue

            query_points = sample_points[candidate_indices]
            query_radii = self._sample_radii[candidate_indices]
            material_signed_distance = bool(getattr(obj["sdf"], "material_signed_distance_available", False))
            if self.use_omomo_signed_sdf:
                material_distance, query_normals = (
                    obj["sdf"].omomo_signed_distance_world(
                        query_points,
                        need_gradient=True,
                        distance_upper_bound_world=(
                            query_radii
                            + np.maximum(
                                float(self.detection_distance),
                                self._sample_allowed_distances[
                                    object_idx,
                                    candidate_indices,
                                ],
                            )
                        ),
                    )
                )
                clearance = (
                    np.asarray(material_distance, dtype=float).reshape(-1)
                    - query_radii
                )
                material_clearance = clearance.copy()
            else:
                if material_signed_distance:
                    signed, query_normals = obj["sdf"].material_signed_distance_query_world(query_points)
                    signed = np.asarray(signed, dtype=float).reshape(-1)
                    query_normals = np.asarray(query_normals, dtype=float).reshape(-1, 3)
                    surface = np.abs(signed)
                    nearest = np.zeros_like(query_points)
                    sdf_normals = query_normals
                else:
                    query_feature_band = float(self.detection_distance + self.minimum_distance + 0.01) + query_radii
                    surface_d, signed_d, nearest_world, sdf_normals = obj["sdf"].surface_query_world(query_points, need_nearest=True, feature_query_distance=query_feature_band)
                    surface = np.asarray(surface_d, dtype=float).reshape(-1)
                    signed = np.asarray(signed_d, dtype=float).reshape(-1)
                    nearest = np.asarray(nearest_world, dtype=float).reshape(-1, 3)
                    query_normals = np.asarray(sdf_normals, dtype=float).reshape(-1, 3)
                use_signed_distance = bool(obj.get("is_watertight", False)) or self.use_signed_distance_for_open_meshes or material_signed_distance
                if use_signed_distance:
                    signed_sdf = np.where(
                        signed >= 0.0,
                        surface,
                        -surface,
                    )
                    clearance = signed_sdf - query_radii
                    material_clearance = clearance.copy()
                else:
                    clearance = surface - query_radii
                    material_clearance = clearance.copy()
                # Differentiate the queried surface distance, not its sampled face normal.
                if not material_signed_distance:
                    query_normals = query_points - nearest
                    normal_norms = np.linalg.norm(query_normals, axis=1)
                    fallback = normal_norms <= 1e-12
                    if np.any(~fallback):
                        query_normals[~fallback] /= normal_norms[
                            ~fallback,
                            None,
                        ]
                        if use_signed_distance: query_normals[~fallback] *= np.where(signed[~fallback] >= 0.0, 1.0, -1.0)[:, None]
                    if np.any(fallback):
                        query_normals[fallback] = np.asarray(
                            sdf_normals,
                            dtype=float,
                        ).reshape(-1, 3)[fallback]

            if (
                not bool(obj.get("is_watertight", False))
                and not bool(getattr(obj["sdf"], "material_signed_distance_available", False))
                and self.preserve_open_mesh_side
                and self._open_mesh_side_valid.shape
                == (len(self._objects), self._sample_prim_idx.size)
            ):
                reference = self._open_mesh_side_valid[
                    int(object_idx), candidate_indices
                ]
                if np.any(reference):
                    reference_local = np.flatnonzero(reference)
                    reference_samples = candidate_indices[reference_local]
                    reference_normals = self._open_mesh_side_normals[
                        int(object_idx), reference_samples
                    ]
                    reference_planes = self._open_mesh_side_plane_points[
                        int(object_idx), reference_samples
                    ]
                    side_clearance = (
                        np.einsum(
                            "ij,ij->i",
                            query_points[reference_local] - reference_planes,
                            reference_normals,
                        )
                        - query_radii[reference_local]
                    )
                    unsigned_clearance = clearance[reference_local]
                    side_activation_distance = self._sample_allowed_distances[int(object_idx), reference_samples] + self.max_recovery_step
                    replace = (unsigned_clearance <= side_activation_distance) & (side_clearance < unsigned_clearance)
                    if np.any(replace):
                        replace_local = reference_local[replace]
                        clearance[replace_local] = side_clearance[replace]
                        query_normals[replace_local] = reference_normals[replace]

            finite = np.isfinite(clearance)
            self._last_invalid_query_sample_count += int(np.count_nonzero(~finite))
            material_finite = np.isfinite(material_clearance)
            if np.any(material_finite):
                self._last_material_clearances[
                    int(object_idx),
                    candidate_indices[material_finite],
                ] = np.asarray(
                    material_clearance[material_finite],
                    dtype=float,
                )
            finite_idx = np.flatnonzero(finite)
            if finite_idx.size == 0:
                continue
            sample_idx = candidate_indices[finite_idx]
            query_normals = np.asarray(query_normals[finite_idx], dtype=float)
            normal_norms = np.linalg.norm(query_normals, axis=1)
            valid_normals = normal_norms > 1e-12
            if material_signed_distance or self.use_omomo_signed_sdf:
                # OMOMO already validates gradients within the requested distance band.
                if not self.use_omomo_signed_sdf and np.any(~valid_normals):
                    raise FloatingPointError("Material SDF scalar has an undefined gradient")
            else:
                if np.any(valid_normals):
                    query_normals[valid_normals] /= normal_norms[valid_normals, None]
                if np.any(~valid_normals):
                    query_normals[~valid_normals] = np.asarray([0.0, 0.0, 1.0], dtype=float)
            distances[int(object_idx), sample_idx] = np.asarray(clearance[finite_idx], dtype=float)
            normals[int(object_idx), sample_idx] = query_normals
        return distances, sample_points, normals

    def clearances(self, configuration: mink.Configuration) -> Array:
        """Return raw object-to-primitive clearances for the fixed samples.

        Rows follow the active objects and columns follow the fixed primitive
        samples. Samples outside the detection region remain ``inf``.
        """
        distances, _, _ = self._sample_object_distances_and_normals(
            configuration.data
        )
        return np.asarray(distances, dtype=float).copy()

    def clearances_with_material_sdf(
        self,
        configuration: mink.Configuration,
    ) -> tuple[Array, Array]:
        distances, _, _ = self._sample_object_distances_and_normals(
            configuration.data
        )
        return (
            np.asarray(distances, dtype=float).copy(),
            np.asarray(self._last_material_clearances, dtype=float).copy(),
        )

    def margins(self, configuration: mink.Configuration) -> Array:
        if self.use_omomo_signed_sdf:
            min_distances, _, _ = self._sdf_distances_and_normals(
                configuration.data
            )
            margins = min_distances - self._last_allowed_distances
            if self._disabled_primitives.size == margins.size:
                margins[self._disabled_primitives] = np.inf
            return np.asarray(margins, dtype=float)
        distances = self.clearances(configuration)
        if distances.size == 0:
            return np.zeros((0,), dtype=float)
        margins = distances - np.asarray(
            self._sample_allowed_distances,
            dtype=float,
        )
        if self._disabled_primitives.size:
            margins[:, self._disabled_primitives[self._sample_prim_idx]] = np.inf
        return np.asarray(margins, dtype=float).reshape(-1)

    def nonlinear_feasibility_margins(
        self,
        configuration: mink.Configuration,
    ) -> Array:
        if not self.use_omomo_signed_sdf:
            return self.margins(configuration)
        min_distances, _, _ = self._sdf_distances_and_normals(
            configuration.data
        )
        margins = min_distances - self._last_allowed_distances
        if self._disabled_primitives.size == margins.size:
            margins[self._disabled_primitives] = np.inf
        return np.asarray(margins, dtype=float)

    def nonlinear_feasibility_selected_margins(self, configuration: mink.Configuration, row_indices: Array) -> Array:
        rows = np.asarray(row_indices, dtype=int).reshape(-1)
        row_count = len(self.primitives) if self.use_omomo_signed_sdf else len(self._objects) * self._sample_prim_idx.size
        if np.any((rows < 0) | (rows >= row_count)):
            raise IndexError("SDF object selected margin row is out of range")
        if not rows.size:
            return np.zeros((0,), dtype=float)
        if not self.use_omomo_signed_sdf:
            return np.asarray(self.margins(configuration), dtype=float).reshape(-1)[rows]
        unique_rows, inverse = np.unique(rows, return_inverse=True)
        selected_margins = np.full((unique_rows.size,), np.inf, dtype=float)
        if not self._objects:
            return selected_margins[inverse]
        sample_points = self._sample_points_world(configuration.data)
        selected_samples = np.concatenate(tuple(self._primitive_sample_indices[int(row)] for row in unique_rows if not self._disabled_primitives[int(row)])) if np.any(~self._disabled_primitives[unique_rows]) else np.zeros((0,), dtype=int)
        selected_sample_mask = np.zeros((self._sample_prim_idx.size,), dtype=bool)
        selected_sample_mask[selected_samples] = True
        primitive_to_selected = np.full((len(self.primitives),), -1, dtype=int)
        primitive_to_selected[unique_rows] = np.arange(unique_rows.size, dtype=int)
        for object_idx, obj in enumerate(self._objects):
            candidate_indices = self._candidate_samples(sample_points, obj.get("bounds", None))
            candidate_indices = candidate_indices[selected_sample_mask[candidate_indices]]
            if self._surface_target_objects.shape == (len(self._objects), len(self.primitives)):
                target_samples = selected_samples[self._surface_target_objects[int(object_idx), self._sample_prim_idx[selected_samples]]]
                if target_samples.size:
                    candidate_mask = np.zeros_like(selected_sample_mask)
                    candidate_mask[candidate_indices] = True
                    candidate_mask[target_samples] = True
                    candidate_indices = np.flatnonzero(candidate_mask)
            if not candidate_indices.size:
                continue
            clearance = np.asarray(obj["sdf"].omomo_signed_distance_world(sample_points[candidate_indices], distance_upper_bound_world=self._sample_radii[candidate_indices] + np.maximum(float(self.detection_distance), self._sample_allowed_distances[object_idx, candidate_indices])), dtype=float).reshape(-1) - self._sample_radii[candidate_indices]
            if not np.all(np.isfinite(clearance)):
                raise FloatingPointError("OMOMO material SDF selected-margin query returned non-finite distances")
            np.minimum.at(selected_margins, primitive_to_selected[self._sample_prim_idx[candidate_indices]], clearance - self._sample_allowed_distances[object_idx, candidate_indices])
        return selected_margins[inverse]

    def nonlinear_feasibility_velocity_indices(self, configuration: mink.Configuration) -> tuple[Array, ...]:
        del configuration
        return self._primitive_velocity_indices if self.use_omomo_signed_sdf else self._sample_velocity_indices * len(self._objects)

    def minimum_margin(self, configuration: mink.Configuration) -> float:
        margins = self.margins(configuration)
        finite = margins[np.isfinite(margins)]
        return np.inf if finite.size == 0 else float(np.min(finite))

    @property
    def fixed_sample_count(self) -> int:
        return int(self._sample_prim_idx.size)

    def _sdf_distances_and_normals(self, data: mujoco.MjData) -> tuple[Array, Array, Array]:
        min_distances = np.full((len(self.primitives),), np.inf, dtype=float)
        min_margins = np.full((len(self.primitives),), np.inf, dtype=float)
        points = np.zeros((len(self.primitives), 3), dtype=float)
        normals = np.zeros((len(self.primitives), 3), dtype=float)
        self._last_allowed_distances = self._allowed_distances.copy()
        self._last_sample_indices = np.full((len(self.primitives),), -1, dtype=int)
        self._last_sample_object_indices = np.full((len(self.primitives),), -1, dtype=int)
        object_distances, sample_points, object_normals = self._sample_object_distances_and_normals(data)
        self._last_object_sample_distances = object_distances
        self._last_object_sample_normals = object_normals
        self._last_sample_points_world = sample_points
        if object_distances.size == 0:
            self._last_illegal_penetration_count = 0
            self._last_min_illegal_distance_m = np.nan
            self._last_legal_contact_violation_count = 0
            self._last_min_legal_contact_margin_m = np.nan
            self._last_constraint_violation_count = 0
            self._last_min_constraint_margin_m = np.nan
            return min_distances, points, normals

        finite_object_samples = np.isfinite(object_distances)
        constraint_samples = finite_object_samples.copy()
        if self._disabled_primitives.size:
            constraint_samples &= ~self._disabled_primitives[self._sample_prim_idx].reshape(1, -1)
        if np.any(constraint_samples):
            constraint_margins = (
                object_distances[constraint_samples]
                - self._sample_allowed_distances[constraint_samples]
            )
            self._last_min_constraint_margin_m = float(np.min(constraint_margins))
            self._last_constraint_violation_count = int(
                np.count_nonzero(constraint_margins < 0.0)
            )
        else:
            self._last_min_constraint_margin_m = np.nan
            self._last_constraint_violation_count = 0
        if self._contact_samples.shape == object_distances.shape:
            illegal_samples = finite_object_samples & ~self._contact_samples
            legal_contact_samples = finite_object_samples & self._contact_samples
        else:
            illegal_samples = finite_object_samples
            legal_contact_samples = np.zeros_like(finite_object_samples, dtype=bool)
        if np.any(illegal_samples):
            illegal_distances = object_distances[illegal_samples]
            self._last_min_illegal_distance_m = float(np.min(illegal_distances))
            self._last_illegal_penetration_count = int(
                np.count_nonzero(illegal_distances < -1e-6)
            )
        else:
            self._last_min_illegal_distance_m = np.nan
            self._last_illegal_penetration_count = 0
        if np.any(legal_contact_samples):
            contact_margins = (
                object_distances[legal_contact_samples]
                - self._sample_allowed_distances[legal_contact_samples]
            )
            self._last_min_legal_contact_margin_m = float(np.min(contact_margins))
            self._last_legal_contact_violation_count = int(
                np.count_nonzero(contact_margins < -1e-6)
            )
        else:
            self._last_min_legal_contact_margin_m = np.nan
            self._last_legal_contact_violation_count = 0

        for prim_idx in range(len(self.primitives)):
            sample_indices = self._primitive_sample_indices[prim_idx]
            primitive_distances = object_distances[:, sample_indices]
            finite = np.isfinite(primitive_distances)
            if not np.any(finite):
                continue
            primitive_margins = primitive_distances - self._sample_allowed_distances[:, sample_indices]
            flat_index = int(np.argmin(np.where(finite, primitive_margins, np.inf)))
            object_idx, sample_slot = np.unravel_index(flat_index, primitive_margins.shape)
            sample_idx = int(sample_indices[int(sample_slot)])
            min_margins[prim_idx] = float(primitive_margins[object_idx, sample_slot])
            min_distances[prim_idx] = float(primitive_distances[object_idx, sample_slot])
            self._last_allowed_distances[prim_idx] = float(self._sample_allowed_distances[object_idx, sample_idx])
            points[prim_idx] = sample_points[sample_idx]
            normals[prim_idx] = object_normals[object_idx, sample_idx]
            self._last_sample_indices[prim_idx] = sample_idx
            self._last_sample_object_indices[prim_idx] = int(object_idx)
        self._last_robot_points = points
        self._last_normals = normals
        return min_distances, points, normals

    def _active_constraint_sample_pairs(self) -> tuple[tuple[int, int, float], ...]:
        distances = np.asarray(self._last_object_sample_distances, dtype=float)
        if distances.shape != self._sample_allowed_distances.shape:
            return ()
        selected = []
        for primitive_index in range(len(self.primitives)):
            if bool(self._disabled_primitives[primitive_index]):
                continue
            sample_indices = self._primitive_sample_indices[primitive_index]
            if sample_indices.size == 0:
                continue
            primitive_distances = distances[:, sample_indices]
            primitive_allowed = self._sample_allowed_distances[:, sample_indices]
            finite = np.isfinite(primitive_distances)
            if not np.any(finite):
                continue
            margins = primitive_distances - primitive_allowed
            active = finite & (primitive_distances < np.maximum(float(self.detection_distance), primitive_allowed))
            if not np.any(active):
                continue
            tolerance = 0.0 if self.nonlinear_feasibility_tolerance is None else float(self.nonlinear_feasibility_tolerance)
            if self.soft_feasibility_recovery and not self.enforce_penetration_recovery and float(np.min(margins[finite])) < -tolerance:
                continue
            active_pairs = np.argwhere(active)
            if self.closest_sample_constraint_per_primitive:
                active_margins = margins[active]
                closest_pair = active_pairs[[int(np.argmin(active_margins))]]
                active_pairs = np.unique(np.vstack((closest_pair, np.argwhere(active & (margins < -tolerance)))), axis=0) if self.include_all_violated_samples else closest_pair
            for object_local, sample_local in active_pairs.tolist():
                selected.append((int(object_local), int(sample_indices[int(sample_local)]), float(margins[object_local, sample_local])))
        return tuple(selected)

    def _point_jacobian(self, data: mujoco.MjData, body_id: int, point_world: Array) -> Array:
        self._jac.fill(0.0)
        self._zero_jacr.fill(0.0)
        mujoco.mj_jac(
            self.model,
            data,
            self._jac,
            self._zero_jacr,
            np.asarray(point_world, dtype=float).reshape(3),
            int(body_id),
        )
        return self._jac

    def _stats_from_distances(self, min_distances: Array, active_count: int) -> None:
        min_distances = np.asarray(min_distances, dtype=float).reshape(-1)
        stats = self._empty_stats()
        stats["object_active"] = bool(self._objects)
        stats["object_count"] = int(len(self._objects))
        stats["active_count"] = int(active_count)
        stats["min_allowed_distance_m"] = float(np.min(self._allowed_distances)) if self._allowed_distances.size else np.nan
        stats["sdf_query_sample_count"] = int(self._last_query_sample_count)
        finite = np.isfinite(min_distances)
        if self._disabled_primitives.size == finite.size:
            finite &= ~self._disabled_primitives
        if np.any(finite):
            finite_idx = np.flatnonzero(finite)
            local_min = int(np.argmin(min_distances[finite]))
            min_idx = int(finite_idx[local_min])
            stats["min_distance_m"] = float(min_distances[min_idx])
            stats["closest_primitive"] = self.primitives[min_idx].name
            sample_idx = int(self._last_sample_indices[min_idx]) if min_idx < self._last_sample_indices.size else -1
            stats["closest_object_sample"] = f"sdf_sample_{sample_idx}" if sample_idx >= 0 else None
            object_idx = int(self._last_sample_object_indices[min_idx]) if min_idx < self._last_sample_object_indices.size else -1
            if 0 <= object_idx < len(self._objects):
                stats["closest_object_name"] = self._objects[object_idx].get("name", None)
        self.last_stats = stats

    def compute_error(self, configuration: mink.Configuration) -> Array:
        if not self._objects or len(self.primitives) == 0:
            self.last_stats = self._empty_stats()
            return np.zeros((len(self.primitives),), dtype=float)

        min_distances, _, _ = self._sdf_distances_and_normals(configuration.data)
        raw_error = self._last_allowed_distances - min_distances
        errors = np.where(np.isfinite(raw_error), np.maximum(raw_error, 0.0), 0.0)
        if self._disabled_primitives.size == errors.size:
            errors[self._disabled_primitives] = 0.0
        if self.error_cap > 0.0:
            errors = np.minimum(errors, self.error_cap)
        active = errors > 0.0
        self._stats_from_distances(min_distances, int(np.count_nonzero(active)))
        return errors.astype(float, copy=False)

    def compute_qp_inequalities(self, configuration: mink.Configuration, dt: float) -> Constraint:
        if not self._objects or len(self.primitives) == 0:
            self.last_stats = self._empty_stats()
            return Constraint()
        del dt

        data = configuration.data
        min_distances, points, normals = self._sdf_distances_and_normals(data)
        active_margin = np.maximum(float(self.detection_distance), self._last_allowed_distances)
        active_mask = np.isfinite(min_distances) & (min_distances < active_margin)
        if self._disabled_primitives.size == active_mask.size:
            active_mask &= ~self._disabled_primitives
        active_primitives = np.flatnonzero(active_mask)

        rows: list[Array] = []
        bounds: list[float] = []
        gain = float(self.gain)
        relaxation = float(self.bound_relaxation)
        if self.use_omomo_signed_sdf:
            solver_tolerance = 0.0 if self.nonlinear_feasibility_tolerance is None else float(self.nonlinear_feasibility_tolerance)
            active_pairs = self._active_constraint_sample_pairs()
            for object_idx, sample_idx, margin in active_pairs:
                normal_world = np.asarray(self._last_object_sample_normals[object_idx, sample_idx], dtype=float).reshape(3)
                normal_norm = float(np.linalg.norm(normal_world))
                if not np.isfinite(normal_norm) or normal_norm <= 1e-12:
                    raise FloatingPointError("OMOMO material SDF returned an invalid active-set normal")
                jac = self._point_jacobian(data, int(self._sample_body_ids[sample_idx]), self._last_sample_points_world[sample_idx])
                distance_jacobian = normal_world.reshape(1, 3) @ jac
                if self._blocked_v_indices.size:
                    distance_jacobian[:, self._blocked_v_indices] = 0.0
                rows.append(-distance_jacobian.reshape(self.model.nv))
                solver_margin = float(margin) + solver_tolerance
                bound = float(gain * solver_margin + relaxation)
                if solver_margin <= 0.0:
                    bound = max(bound, -float(self.max_recovery_step)) if self.max_recovery_step > 0.0 else relaxation
                bounds.append(bound)
            self._stats_from_distances(min_distances, len(rows))
            if not rows:
                return Constraint()
            return Constraint(
                G=np.asarray(rows, dtype=float).reshape(len(rows), self.model.nv),
                h=np.asarray(bounds, dtype=float).reshape(len(bounds)),
            )
        for prim_idx_raw in active_primitives:
            prim_idx = int(prim_idx_raw)
            primitive = self.primitives[prim_idx]
            normal_world = np.asarray(normals[prim_idx], dtype=float).reshape(3)
            n = float(np.linalg.norm(normal_world))
            if n <= 1e-12:
                continue
            normal_world = normal_world / n
            jac = self._point_jacobian(data, int(primitive.body_id), points[prim_idx])
            distance_jacobian = normal_world.reshape(1, 3) @ jac
            if self._blocked_v_indices.size:
                distance_jacobian[:, self._blocked_v_indices] = 0.0
            rows.append(-distance_jacobian.reshape(self.model.nv))
            target_distance = float(self._last_allowed_distances[prim_idx])
            distance = float(min_distances[prim_idx])
            bound = float(
                gain
                * (distance - target_distance)
                + relaxation
            )
            if distance <= target_distance and self.max_recovery_step > 0.0:
                bound = max(
                    bound,
                    -float(self.max_recovery_step),
                )
            bounds.append(bound)

        self._stats_from_distances(min_distances, len(rows))
        if not rows:
            return Constraint()
        return Constraint(
            G=np.asarray(rows, dtype=float).reshape(len(rows), self.model.nv),
            h=np.asarray(bounds, dtype=float).reshape(len(bounds)),
        )

    def margin_jacobian(self, configuration):
        margins = self.margins(configuration)
        jacobian = np.zeros((len(margins), self.model.nv))
        for row in np.flatnonzero(margins < self.detection_distance):
            sample = int(self._last_sample_indices[row])
            jacobian[row] = self._last_normals[row] @ self._point_jacobian(configuration.data, int(self._sample_body_ids[sample]), self._last_robot_points[row])
        return jacobian

    def linearized_feasibility_margins(self, configuration):
        margins = self.margins(configuration)
        return margins, self.margin_jacobian(configuration), np.arange(len(margins), dtype=int)


class MujocoGeomObjectCollisionLimit(Limit):
    """Exact robot-object distance from MuJoCo's URDF collision convexes and the original object triangles."""

    nonlinear_feasibility_velocity_indices_configuration_independent = True

    def __init__(
        self,
        model: mujoco.MjModel,
        geom_groups: Mapping[int, str],
        object_source: SDFObjectCollisionLimit,
        *,
        detection_distance: float = 0.035,
        gain: float = 0.85,
        bound_relaxation: float = 0.0,
        max_recovery_step: float = 0.035,
        margin_specific_backtracking: bool = True,
        nonlinear_feasibility_tolerance: float | None = None,
        distance_tolerance: float = COLLISION_QUERY_TOLERANCE_M,
    ) -> None:
        self.model = model
        if object_source.model is not model:
            raise ValueError("Exact robot-object collision and its object SDF source must share one MuJoCo model")
        self.object_source = object_source
        self.geom_groups = {int(geom_id): str(group) for geom_id, group in geom_groups.items()}
        if any(geom_id < 0 or geom_id >= int(model.ngeom) for geom_id in self.geom_groups):
            raise IndexError("Exact robot-object collision contains an invalid MuJoCo geom")
        self.groups = tuple(sorted(set(self.geom_groups.values())))
        self._geom_ids_by_group = {group: np.asarray(sorted(geom_id for geom_id, observed_group in self.geom_groups.items() if observed_group == group), dtype=int) for group in self.groups}
        if any(not geom_ids.size for geom_ids in self._geom_ids_by_group.values()):
            raise ValueError("Every exact robot-object group must own at least one URDF collision geom")
        self.detection_distance = float(detection_distance)
        self.distance_tolerance = float(distance_tolerance)
        if not np.isfinite(self.distance_tolerance) or self.distance_tolerance <= 0.0: raise ValueError("Exact robot-object query tolerance must be positive")
        self.minimum_distance = 0.0
        self.gain = float(gain)
        self.bound_relaxation = float(bound_relaxation)
        self.max_recovery_step = max(0.0, float(max_recovery_step))
        self.margin_specific_backtracking = bool(margin_specific_backtracking)
        self.nonlinear_feasibility_tolerance = None if nonlinear_feasibility_tolerance is None else max(0., float(nonlinear_feasibility_tolerance))
        if not np.isfinite(self.detection_distance) or self.detection_distance <= 0.0:
            raise ValueError("Exact robot-object detection distance must be positive")
        self._robot_shapes = {geom_id: self._build_robot_shape(geom_id) for geom_id in self.geom_groups}
        for shape in self._robot_shapes.values():
            shape.computeLocalAABB()
        self._robot_local_aabb_centers = {geom_id: 0.5 * (np.asarray(shape.aabb_local.min_, dtype=float) + np.asarray(shape.aabb_local.max_, dtype=float)) for geom_id, shape in self._robot_shapes.items()}
        self._robot_local_aabb_half_extents = {geom_id: 0.5 * (np.asarray(shape.aabb_local.max_, dtype=float) - np.asarray(shape.aabb_local.min_, dtype=float)) for geom_id, shape in self._robot_shapes.items()}
        self._geom_velocity_indices = {geom_id: _body_ancestor_velocity_indices(model, (int(model.geom_bodyid[geom_id]),)) for geom_id in self.geom_groups}
        self.configuration_velocity_indices = np.unique(np.concatenate(tuple(self._geom_velocity_indices.values()))) if self._geom_velocity_indices else np.zeros((0,), dtype=int)
        self._enabled_groups: set[str] = set()
        self._enabled_pairs: set[tuple[str, int]] = set()
        self._object_bvh_cache: dict[tuple[int, float], dict] = {}
        self._pose_distance_cache = {}
        self._envelope_pose_cache = {}
        self._empty_contact_arrays = (np.empty(0), np.empty((0, 3)), np.empty((0, 3)))
        self._empty_witness = np.zeros(3)
        for values in (*self._empty_contact_arrays, self._empty_witness): values.setflags(write=False)
        self._objects: list[dict] = []
        self.pair_keys: tuple[tuple[int, int], ...] = ()
        self._pair_geom_ids = np.zeros((0,), dtype=int)
        self._pair_object_indices = np.zeros((0,), dtype=int)
        self._pair_local_aabb_centers = np.zeros((0, 3), dtype=float)
        self._pair_local_aabb_half_extents = np.zeros((0, 3), dtype=float)
        self._object_bounds_lower = np.zeros((0, 3), dtype=float)
        self._object_bounds_upper = np.zeros((0, 3), dtype=float)
        self._object_bounds_valid = np.zeros((0,), dtype=bool)
        self._enabled_row_mask = np.zeros((0,), dtype=bool)
        self._enabled_row_indices = np.zeros((0,), dtype=int)
        self._pair_velocity_indices: tuple[Array, ...] = ()
        self._distances = np.zeros((0,), dtype=float)
        self._active_geom_ids = np.zeros((0,), dtype=int)
        self._robot_witnesses = np.zeros((0, 3), dtype=float)
        self._distance_gradients = np.zeros((0, 3), dtype=float)
        self._cache_q: Array | None = None
        self._jac = np.zeros((3, model.nv), dtype=float)
        self._zero_jacr = np.zeros((3, model.nv), dtype=float)
        self._collision_result = hppfcl.CollisionResult()
        self._robot_transform = hppfcl.Transform3f()
        self._last_distance_query_count = 0
        self._last_collision_query_count = 0
        self._last_triangle_query_count = 0
        self.last_stats = self._empty_stats()
        self.allow_initial_infeasibility = True

    def _build_robot_shape(self, geom_id: int):
        from geometry.material_geometry import mujoco_collision_shape
        return mujoco_collision_shape(self.model, geom_id)

    def _object_geometry(self, obj: dict) -> dict:
        sdf = obj["sdf"]
        scale = float(obj.get("scale", 1.0))
        key = (id(sdf), scale)
        cached = self._object_bvh_cache.get(key)
        if cached is not None:
            return cached
        vertices = np.ascontiguousarray(np.asarray(sdf.mesh.vertices, dtype=float).reshape(-1, 3) * scale, dtype=float)
        faces = np.ascontiguousarray(np.asarray(sdf.mesh.faces, dtype=np.int32).reshape(-1, 3), dtype=np.int32)
        if vertices.shape[0] < 3 or faces.shape[0] < 1 or not np.all(np.isfinite(vertices)):
            raise ValueError(f"Exact object collision mesh is invalid: {obj.get('mesh_path', '')}")
        bvh = hppfcl.BVHModelOBBRSS()
        bvh.beginModel(int(faces.shape[0]), int(vertices.shape[0]))
        bvh.addVertices(vertices)
        bvh.addTriangles(faces)
        if int(bvh.endModel()) != 0:
            raise RuntimeError(f"HPP-FCL failed to build the original object triangle BVH: {obj.get('mesh_path', '')}")
        collision_request, boundary_request, envelope_request = hppfcl.CollisionRequest(), hppfcl.CollisionRequest(), hppfcl.CollisionRequest()
        for request in (collision_request, boundary_request, envelope_request):
            request.enable_contact = True
            request.security_margin = self.detection_distance
            request.gjk_tolerance = request.epa_tolerance = self.distance_tolerance
            request.num_max_contacts = int(faces.shape[0])
        envelope_request.security_margin = 0.0
        cached = {"bvh": bvh, "vertices": vertices, "faces": faces, "collision_request": collision_request, "boundary_request": boundary_request, "envelope_request": envelope_request}
        self._object_bvh_cache[key] = cached
        return cached

    def sync_objects(self) -> None:
        self._pose_distance_cache.clear()
        self._envelope_pose_cache.clear()
        self._objects = [{**obj, "exact_geometry": self._object_geometry(obj), "exact_transform": self._transform(np.asarray(obj["pose"], dtype=float)[:3, :3], np.asarray(obj["pose"], dtype=float)[:3, 3])} for obj in self.object_source._objects]
        self._enabled_groups = set()
        self._enabled_pairs = set()
        self.pair_keys = tuple((geom_id, object_idx) for geom_id in sorted(self.geom_groups) for object_idx in range(len(self._objects)))
        self._pair_geom_ids = np.asarray([geom_id for geom_id, _ in self.pair_keys], dtype=int)
        self._pair_object_indices = np.asarray([object_idx for _, object_idx in self.pair_keys], dtype=int)
        self._pair_local_aabb_centers = np.asarray([self._robot_local_aabb_centers[int(geom_id)] for geom_id in self._pair_geom_ids], dtype=float).reshape(-1, 3)
        self._pair_local_aabb_half_extents = np.asarray([self._robot_local_aabb_half_extents[int(geom_id)] for geom_id in self._pair_geom_ids], dtype=float).reshape(-1, 3)
        object_bounds = [obj.get("bounds", None) for obj in self._objects]
        self._object_bounds_valid = np.asarray([bounds is not None for bounds in object_bounds], dtype=bool)
        self._object_bounds_lower = np.asarray([np.zeros((3,), dtype=float) if bounds is None else np.asarray(bounds, dtype=float).reshape(2, 3)[0] for bounds in object_bounds], dtype=float).reshape(-1, 3)
        self._object_bounds_upper = np.asarray([np.zeros((3,), dtype=float) if bounds is None else np.asarray(bounds, dtype=float).reshape(2, 3)[1] for bounds in object_bounds], dtype=float).reshape(-1, 3)
        self._refresh_enabled_rows()
        self._pair_velocity_indices = tuple(self._geom_velocity_indices[geom_id] for geom_id, _ in self.pair_keys)
        row_count = len(self.pair_keys)
        self._distances = np.full((row_count,), self.detection_distance, dtype=float)
        self._active_geom_ids = np.full((row_count,), -1, dtype=int)
        self._robot_witnesses = np.zeros((row_count, 3), dtype=float)
        self._distance_gradients = np.zeros((row_count, 3), dtype=float)
        self._cache_q = None
        self.last_stats = self._empty_stats()

    def _refresh_enabled_rows(self) -> None:
        self._enabled_row_mask = np.asarray([(self.geom_groups[int(geom_id)], int(object_idx)) in self._enabled_pairs for geom_id, object_idx in self.pair_keys], dtype=bool)
        self._enabled_row_indices = np.flatnonzero(self._enabled_row_mask)

    def set_enabled_groups(self, groups: Iterable[str]) -> None:
        enabled = {str(group) for group in groups}
        unknown = enabled - set(self.groups)
        if unknown:
            raise ValueError(f"Exact robot-object broad phase selected unknown groups: {sorted(unknown)}")
        enabled_pairs = {(group, object_idx) for group in enabled for object_idx in range(len(self._objects))}
        if enabled_pairs != self._enabled_pairs:
            self._enabled_groups = enabled
            self._enabled_pairs = enabled_pairs
            self._refresh_enabled_rows()
            self._cache_q = None


    def set_enabled_rows(self, row_indices: Iterable[int]) -> None:
        rows = np.unique(np.asarray(tuple(row_indices), dtype=int).reshape(-1))
        if np.any((rows < 0) | (rows >= len(self.pair_keys))):
            raise IndexError("Exact robot-object collision selected an invalid row")
        enabled_mask = np.zeros((len(self.pair_keys),), dtype=bool)
        enabled_mask[rows] = True
        if not np.array_equal(enabled_mask, self._enabled_row_mask):
            self._enabled_row_mask = enabled_mask
            self._enabled_row_indices = rows
            self._enabled_pairs = {(self.geom_groups[int(self._pair_geom_ids[row])], int(self._pair_object_indices[row])) for row in rows.tolist()}
            self._enabled_groups = {group for group, _ in self._enabled_pairs}
            self._cache_q = None


    def violating_group_object_pairs(self, configuration: mink.Configuration, tolerance: float = 0.0) -> tuple[tuple[str, int], ...]:
        tolerance = max(0.0, float(tolerance))
        margins = self.margins(configuration)
        violating_rows = self._enabled_row_indices[margins[self._enabled_row_indices] < -tolerance]
        return tuple(sorted({(self.geom_groups[int(self._pair_geom_ids[int(row)])], int(self._pair_object_indices[int(row)])) for row in violating_rows.tolist()}))

    def violating_rows(self, configuration: mink.Configuration, tolerance: float = 0.0) -> tuple[int, ...]:
        tolerance = max(0.0, float(tolerance))
        margins = self.margins(configuration)
        return tuple(int(row) for row in self._enabled_row_indices[margins[self._enabled_row_indices] < -tolerance].tolist())

    def row_label(self, row: int) -> str:
        row = int(row)
        if row < 0 or row >= len(self.pair_keys):
            raise IndexError("Exact robot-object collision row label is out of range")
        geom_id, object_idx = self.pair_keys[row]
        return f"{self.geom_groups[int(geom_id)]}:{self._geom_label(int(geom_id))}:{self._objects[int(object_idx)].get('name', f'object_{int(object_idx)}')}"

    def row_key(self, row: int) -> tuple[int, str]:
        row = int(row)
        if row < 0 or row >= len(self.pair_keys):
            raise IndexError("Exact robot-object collision row key is out of range")
        geom_id, object_idx = self.pair_keys[row]
        return int(geom_id), str(self._objects[int(object_idx)].get("name", f"object_{int(object_idx)}"))

    def rows_for_keys(self, keys: Iterable[tuple[int, str]]) -> tuple[int, ...]:
        requested = {(int(geom_id), str(object_name)) for geom_id, object_name in keys}
        return tuple(row for row in range(len(self.pair_keys)) if self.row_key(row) in requested)

    def closest_rows_per_group_object(self, configuration: mink.Configuration, upper_bound: float | None = None) -> tuple[int, ...]:
        margins = self.margins(configuration)
        selected = []
        for group, object_idx in sorted(self._enabled_pairs):
            rows = self._enabled_row_indices[(np.asarray([self.geom_groups[int(self._pair_geom_ids[row])] for row in self._enabled_row_indices], dtype=object) == group) & (self._pair_object_indices[self._enabled_row_indices] == int(object_idx))]
            if not rows.size:
                continue
            row = int(rows[int(np.argmin(margins[rows]))])
            if upper_bound is None or float(margins[row]) < float(upper_bound):
                selected.append(row)
        return tuple(selected)

    def closest_rows_per_body_object(self, configuration: mink.Configuration, upper_bound: float | None = None) -> tuple[int, ...]:
        margins = self.margins(configuration)
        selected = []
        body_object_keys = sorted({(int(self.model.geom_bodyid[int(self._pair_geom_ids[row])]), int(self._pair_object_indices[row])) for row in self._enabled_row_indices.tolist()})
        for body_id, object_idx in body_object_keys:
            rows = self._enabled_row_indices[(self.model.geom_bodyid[self._pair_geom_ids[self._enabled_row_indices]] == body_id) & (self._pair_object_indices[self._enabled_row_indices] == object_idx)]
            row = int(rows[int(np.argmin(margins[rows]))])
            if upper_bound is None or float(margins[row]) < float(upper_bound):
                selected.append(row)
        return tuple(selected)

    @staticmethod
    def _transform(rotation: Array, translation: Array):
        return hppfcl.Transform3f(np.asarray(rotation, dtype=float).reshape(3, 3), np.asarray(translation, dtype=float).reshape(3))

    def _geom_object_distance(self, configuration: mink.Configuration, geom_id: int, object_idx: int, obj: dict) -> tuple[float, Array, Array, bool, int, tuple]:
        # Exact world transforms only; the cache retains one pose per pair and resets with the scene.
        key = (int(geom_id), int(object_idx))
        pose = (configuration.data.geom_xpos[geom_id].tobytes(), configuration.data.geom_xmat[geom_id].tobytes())
        cached = self._pose_distance_cache.get(key)
        if cached is not None and cached[0] is obj and cached[1] == pose: return cached[2]
        result = self._compute_geom_object_distance(configuration, geom_id, object_idx, obj)
        self._pose_distance_cache[key] = (obj, pose, result)
        return result

    def _compute_geom_object_distance(self, configuration: mink.Configuration, geom_id: int, object_idx: int, obj: dict, *, request=None) -> tuple[float, Array, Array, bool, int, tuple]:
        geometry = obj["exact_geometry"]
        robot_transform = self._robot_transform
        robot_transform.setTransform(np.asarray(configuration.data.geom_xmat[int(geom_id)], dtype=float).reshape(3, 3), np.asarray(configuration.data.geom_xpos[int(geom_id)], dtype=float).reshape(3))
        object_transform = obj["exact_transform"]
        collision_result = self._collision_result
        collision_result.clear()
        hppfcl.collide(self._robot_shapes[int(geom_id)], robot_transform, geometry["bvh"], object_transform, geometry["collision_request"] if request is None else request, collision_result)
        if not collision_result.numContacts(): return self.detection_distance, self._empty_witness, self._empty_witness, False, 0, self._empty_contact_arrays
        faces, distances, points, normals = contact_arrays(collision_result)
        if np.any((faces < 0) | (faces >= len(geometry["faces"]))) or not np.all(np.isfinite(distances)): raise FloatingPointError('Exact robot-object near-field contact is invalid')
        # Batched three-vector dot products retain the original scalar norm arithmetic.
        normals = -normals / np.sqrt((normals[:, None, :] @ normals[:, :, None])[:, 0, 0])[:, None]
        if not np.all(np.isfinite(points)) or not np.all(np.isfinite(normals)): raise FloatingPointError('Exact robot-object near-field witness is nonfinite')
        features = distances, points, normals
        for values in features: values.setflags(write=False)
        closest = int(np.argmin(distances))
        return float(distances[closest]), points[closest], normals[closest], bool(distances[closest] < 0.), len(np.unique(faces[distances < 0.])), features

    def _empty_stats(self) -> dict:
        return {
            "geometry_mode": "exact_urdf_collision_convex_vs_original_object_triangles",
            "robot_geom_count": int(len(self.geom_groups)),
            "group_count": int(len(self.groups)),
            "object_count": int(len(self._objects)),
            "pair_count": int(len(self.pair_keys)),
            "enabled_groups": tuple(sorted(self._enabled_groups)),
            "distance_query_count": int(self._last_distance_query_count),
            "collision_query_count": int(self._last_collision_query_count),
            "triangle_query_count": int(self._last_triangle_query_count),
            "active_count": 0,
            "violation_count": 0,
            "min_distance_m": float(self.detection_distance),
            "min_margin_m": float(self.detection_distance),
            "closest_pair": None,
            "minimum_distance_m": 0.0,
            "detection_distance_m": float(self.detection_distance),
        }

    def _geom_label(self, geom_id: int) -> str:
        geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id))
        body_id = int(self.model.geom_bodyid[int(geom_id)])
        body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        return f"{body_name}:{geom_name or f'geom_{int(geom_id)}'}"

    def _broadphase_rows(self, configuration: mink.Configuration, row_indices: Array) -> Array:
        rows = np.asarray(row_indices, dtype=int).reshape(-1)
        if np.any((rows < 0) | (rows >= len(self.pair_keys))):
            raise IndexError("Exact robot-object broadphase row is out of range")
        rows = rows[self._enabled_row_mask[rows]]
        if not rows.size:
            return rows
        geom_ids = self._pair_geom_ids[rows]
        object_indices = self._pair_object_indices[rows]
        bounded = self._object_bounds_valid[object_indices]
        if not np.any(bounded):
            return rows
        bounded_rows = rows[bounded]
        bounded_geom_ids = geom_ids[bounded]
        bounded_object_indices = object_indices[bounded]
        rotations = np.asarray(configuration.data.geom_xmat[bounded_geom_ids], dtype=float).reshape(-1, 3, 3)
        world_centers = np.asarray(configuration.data.geom_xpos[bounded_geom_ids], dtype=float).reshape(-1, 3) + np.einsum("nij,nj->ni", rotations, self._pair_local_aabb_centers[bounded_rows])
        world_half_extents = np.einsum("nij,nj->ni", np.abs(rotations), self._pair_local_aabb_half_extents[bounded_rows])
        robot_lower = world_centers - world_half_extents
        robot_upper = world_centers + world_half_extents
        separation = np.maximum(np.maximum(self._object_bounds_lower[bounded_object_indices] - robot_upper, robot_lower - self._object_bounds_upper[bounded_object_indices]), 0.0)
        keep = np.ones((rows.size,), dtype=bool)
        keep[bounded] = np.linalg.norm(separation, axis=1) < self.detection_distance
        return rows[keep]

    def _update_stats(self, active_count: int) -> None:
        stats = self._empty_stats()
        stats["distance_query_count"] = int(self._last_distance_query_count)
        stats["collision_query_count"] = int(self._last_collision_query_count)
        stats["triangle_query_count"] = int(self._last_triangle_query_count)
        stats["active_count"] = int(active_count)
        if self._enabled_row_indices.size:
            row_indices = self._enabled_row_indices
            row = int(row_indices[int(np.argmin(self._distances[row_indices]))])
            stats["min_distance_m"] = float(self._distances[row])
            stats["min_margin_m"] = float(self._distances[row])
            stats["violation_count"] = int(np.count_nonzero(self._distances[row_indices] < 0.0))
            geom_id, object_idx = self.pair_keys[row]
            stats["closest_pair"] = (self._geom_label(geom_id), str(self._objects[int(object_idx)].get("name", f"object_{int(object_idx)}")))
        self.last_stats = stats

    def _update_cache(self, configuration: mink.Configuration) -> None:
        q = np.asarray(configuration.q, dtype=float)
        if self._cache_q is not None and np.array_equal(q, self._cache_q):
            return
        self._distances.fill(self.detection_distance)
        self._active_geom_ids.fill(-1)
        self._robot_witnesses.fill(0.0)
        self._distance_gradients.fill(0.0)
        self._last_distance_query_count = 0
        self._last_collision_query_count = 0
        self._last_triangle_query_count = 0
        self._contact_features = {}
        self._feature_jacobians = {}
        for row in self._broadphase_rows(configuration, self._enabled_row_indices).tolist():
            geom_id = int(self._pair_geom_ids[int(row)])
            object_idx = int(self._pair_object_indices[int(row)])
            distance, point, gradient, collided, triangle_queries, features = self._geom_object_distance(configuration, geom_id, object_idx, self._objects[object_idx])
            self._last_distance_query_count += 1
            self._last_collision_query_count += int(collided)
            self._last_triangle_query_count += int(triangle_queries)
            if distance < self.detection_distance:
                self._distances[row] = float(distance)
                self._active_geom_ids[row] = geom_id
                self._robot_witnesses[row] = point
                self._distance_gradients[row] = gradient
                self._contact_features[row] = features
        self._cache_q = q.copy()

    def margins(self, configuration: mink.Configuration) -> Array:
        self._update_cache(configuration)
        return self._distances.copy()

    nonlinear_feasibility_margins = margins

    def _envelope_geom_object_distance(self, configuration, geom, object_idx, distance):
        obj = self._objects[object_idx];key = (geom,object_idx)
        pose = (configuration.data.geom_xpos[geom].tobytes(),configuration.data.geom_xmat[geom].tobytes())
        cached = self._pose_distance_cache.get(key)
        if cached is not None and cached[0] is obj and cached[1]==pose: return cached[2]
        cached = self._envelope_pose_cache.get(key)
        if cached is None or cached[0] is not obj or cached[1]!=pose or cached[3]<distance:
            request = obj['exact_geometry']['envelope_request'];request.security_margin = distance
            result = self._compute_geom_object_distance(configuration,geom,object_idx,obj,request=request)
            cached = (obj,pose,result,distance);self._envelope_pose_cache[key] = cached
        return cached[2]

    def penetration_margins(self, configuration):
        """The zero-clipped value needs intersecting triangles, not separated features."""
        if self._cache_q is not None and np.array_equal(configuration.q, self._cache_q): return np.minimum(self._distances, 0.0)
        margins = np.zeros(len(self.pair_keys))
        for row in self._broadphase_rows(configuration, self._enabled_row_indices):
            geom, object_idx = self.pair_keys[row]
            margins[row] = min(0.0,self._envelope_geom_object_distance(configuration,geom,object_idx,0.0)[0])
        return margins

    def motion_contact_features(self, configuration, displacement, allowances):
        """A point moves at most |v(center)| + radius*|omega| in the linear QP.

        Features beyond that bound minus group slack cannot violate this solution.
        The original detection band remains the outer limit; always keep penetration.
        """
        features = {}
        for row in self._broadphase_rows(configuration,self._enabled_row_indices):
            geom,object_idx = self.pair_keys[row];group = self.geom_groups[geom]
            if group not in allowances: continue
            center = configuration.data.geom_xpos[geom]+configuration.data.geom_xmat[geom].reshape(3,3)@self._robot_local_aabb_centers[geom]
            linear,angular = np.zeros((3,self.model.nv)),np.zeros((3,self.model.nv))
            mujoco.mj_jac(self.model,configuration.data,linear,angular,center,int(self.model.geom_bodyid[geom]))
            motion = np.linalg.norm(linear@displacement)+np.linalg.norm(self._robot_local_aabb_half_extents[geom])*np.linalg.norm(angular@displacement)
            band = min(self.detection_distance,max(0.0,float(motion)-max(0.0,float(allowances[group]))+COLLISION_QUERY_TOLERANCE_M))
            values = self._envelope_geom_object_distance(configuration,geom,object_idx,band)[5]
            if len(values[0]): features[int(row)] = values
        return features

    def nonlinear_feasibility_selected_margins(self, configuration: mink.Configuration, row_indices: Array) -> Array:
        rows = np.asarray(row_indices, dtype=int).reshape(-1)
        if np.any((rows < 0) | (rows >= len(self.pair_keys))):
            raise IndexError("Exact robot-object selected margin row is out of range")
        q = np.asarray(configuration.q, dtype=float)
        if self._cache_q is not None and np.array_equal(q, self._cache_q):
            return self._distances[rows].copy()
        margins = np.full(rows.shape, self.detection_distance, dtype=float)
        broadphase_rows = self._broadphase_rows(configuration, rows)
        for output_index in np.flatnonzero(np.isin(rows, broadphase_rows)).tolist():
            row = int(rows[int(output_index)])
            geom_id = int(self._pair_geom_ids[row])
            object_idx = int(self._pair_object_indices[row])
            distance = float(self._geom_object_distance(configuration, geom_id, object_idx, self._objects[object_idx])[0])
            if distance < self.detection_distance:
                margins[int(output_index)] = distance
        return margins

    def nonlinear_feasibility_selected_margins_for_bounds(self, configuration, row_indices, required_margins):
        """Query exact violations without collecting irrelevant separated triangles."""
        rows = np.asarray(row_indices, dtype=int).reshape(-1)
        required = np.asarray(required_margins, dtype=float).reshape(-1)
        if required.shape != rows.shape or not np.all(np.isfinite(required)): raise ValueError("Object boundary rows and finite required margins must match")
        if np.any(required > self.detection_distance): raise ValueError("Object boundary exceeds the declared detection distance")
        broadphase_rows = self._broadphase_rows(configuration, rows)
        certified = required.copy()
        for output_index in np.flatnonzero(np.isin(rows, broadphase_rows)):
            row = int(rows[output_index]); geom, object_idx = self.pair_keys[row]; obj = self._objects[object_idx]
            pose = (configuration.data.geom_xpos[geom].tobytes(), configuration.data.geom_xmat[geom].tobytes())
            cached = self._pose_distance_cache.get((geom, object_idx))
            if cached is not None and cached[0] is obj and cached[1] == pose:
                distance = cached[2][0]
            else:
                request = obj["exact_geometry"]["boundary_request"]
                request.security_margin = max(self.distance_tolerance, float(required[output_index]) + self.distance_tolerance)
                distance = self._compute_geom_object_distance(configuration, geom, object_idx, obj, request=request)[0]
            certified[output_index] = min(float(required[output_index]), float(distance))
        return certified

    def nonlinear_feasibility_velocity_indices(self, configuration: mink.Configuration) -> tuple[Array, ...] | None:
        del configuration
        return self._pair_velocity_indices if self.margin_specific_backtracking else None

    def _distance_jacobian(self, configuration: mink.Configuration, row: int) -> Array:
        geom_id = int(self._active_geom_ids[int(row)])
        if geom_id < 0:
            return np.zeros((self.model.nv,), dtype=float)
        gradient = np.asarray(self._distance_gradients[int(row)], dtype=float)
        if float(np.linalg.norm(gradient)) <= 1e-12:
            return np.zeros((self.model.nv,), dtype=float)
        return self._witness_distance_jacobian(configuration, geom_id, self._robot_witnesses[int(row)], gradient)

    def _witness_distance_jacobian(self, configuration: mink.Configuration, geom_id: int, point: Array, gradient: Array) -> Array:
        self._jac.fill(0.0)
        self._zero_jacr.fill(0.0)
        mujoco.mj_jac(self.model, configuration.data, self._jac, self._zero_jacr, point, int(self.model.geom_bodyid[geom_id]))
        return (gradient.reshape(1, 3) @ self._jac).reshape(self.model.nv)

    def minimum_margin(self, configuration: mink.Configuration) -> float:
        margins = self.margins(configuration)
        self._update_stats(0)
        return np.inf if not self._enabled_row_indices.size else float(np.min(margins[self._enabled_row_indices]))

    def feature_margin_jacobian(self, configuration, row_indices):
        self._update_cache(configuration)
        rows = [int(row) for row in np.asarray(row_indices, dtype=int) if int(row) in self._contact_features]
        for row in rows:
            if row in self._feature_jacobians: continue
            _, points, normals = self._contact_features[row]
            body_id = int(self.model.geom_bodyid[self._pair_geom_ids[row]])
            jacobians = point_jacobians(self.model, configuration.data, points, np.full(len(points), body_id, dtype=np.int64))
            self._feature_jacobians[row] = (normals[:, None, :] @ jacobians)[:, 0, :]
        if not rows: return np.empty(0), np.empty((0, self.model.nv)), np.empty(0, dtype=int)
        margins = np.concatenate([self._contact_features[row][0] for row in rows])
        return margins, np.concatenate([self._feature_jacobians[row] for row in rows]), np.repeat(rows, [len(self._contact_features[row][0]) for row in rows])

    def compute_qp_inequalities(self, configuration: mink.Configuration, dt: float) -> Constraint:
        distances, jacobian, _ = self.feature_margin_jacobian(configuration, self._enabled_row_indices)
        active = (distances < self.detection_distance) & np.any(jacobian != 0., axis=1)
        distances, jacobian = distances[active], jacobian[active]
        solver_margins = distances + (0. if self.nonlinear_feasibility_tolerance is None else self.nonlinear_feasibility_tolerance)
        bounds = self.gain * solver_margins + self.bound_relaxation
        if self.max_recovery_step > 0.: bounds = np.where(solver_margins <= 0., np.maximum(bounds, -self.max_recovery_step), bounds)
        self._update_stats(len(distances))
        return Constraint(G=-jacobian, h=bounds) if len(distances) else Constraint()

    def margin_jacobian(self, configuration):
        margins = self.margins(configuration)
        jacobian = np.zeros((len(margins), self.model.nv))
        for row in np.flatnonzero(self._active_geom_ids >= 0): jacobian[row] = self._distance_jacobian(configuration, int(row))
        return jacobian

    def linearized_feasibility_margins(self, configuration):
        return self.feature_margin_jacobian(configuration, self._enabled_row_indices)


class MujocoGeomObjectCollisionTask(MinkTask):
    """Exact URDF clearance for watertight objects with one residual per body/object."""

    def __init__(self, collision: MujocoGeomObjectCollisionLimit, *, penetration_tolerance: float, transition_distance: float, distance_scale: float | None = None, surface_broadphase: SDFObjectCollisionLimit | None = None) -> None:
        self.collision = collision
        self.model = collision.model
        scale = float(collision.detection_distance if distance_scale is None else distance_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("Exact robot-object task distance_scale must be positive")
        self.penetration_tolerance = float(penetration_tolerance)
        self.transition_distance = float(transition_distance)
        if not np.isfinite(self.penetration_tolerance) or self.penetration_tolerance < 0.0:
            raise ValueError("Exact robot-object task penetration_tolerance must be finite and non-negative")
        if not np.isfinite(self.transition_distance) or self.transition_distance <= 0.0:
            raise ValueError("Exact robot-object task transition_distance must be finite and positive")
        self.surface_broadphase = surface_broadphase
        self._surface_primitive_by_geom_id = {}
        self._surface_broadphase_q: Array | None = None
        self._surface_broadphase_rows = np.zeros((0,), dtype=int)
        self._material_excluded_row_mask = np.zeros((len(collision.pair_keys),), dtype=bool)
        self._error_slopes = np.zeros((len(collision.pair_keys),), dtype=float)
        rows_by_body_object: dict[tuple[int, int], list[int]] = {}
        for row, (geom_id, object_idx) in enumerate(collision.pair_keys):
            rows_by_body_object.setdefault((int(self.model.geom_bodyid[int(geom_id)]), int(object_idx)), []).append(int(row))
        self._rows_by_body_object = tuple(np.asarray(rows, dtype=int) for _, rows in sorted(rows_by_body_object.items()))
        self._body_object_group_by_row = np.empty(len(collision.pair_keys), dtype=int)
        for group, rows in enumerate(self._rows_by_body_object): self._body_object_group_by_row[rows] = group
        self._active_distance_jacobians: dict[int, Array] = {}
        if surface_broadphase is not None:
            if surface_broadphase.model is not collision.model:
                raise ValueError("Exact robot-object task and surface broadphase must share one MuJoCo model")
            self._surface_primitive_by_geom_id = {int(primitive.source_geom_id): primitive_idx for primitive_idx, primitive in enumerate(surface_broadphase.primitives) if primitive.source_geom_id is not None}
            missing_geom_ids = set(collision.geom_groups) - set(self._surface_primitive_by_geom_id)
            if missing_geom_ids:
                raise ValueError(f"Exact robot-object surface broadphase is missing MuJoCo geoms: {sorted(missing_geom_ids)}")
            surface_object_names = tuple(str(obj.get("name", "")) for obj in surface_broadphase._objects)
            exact_object_names = tuple(str(obj.get("name", "")) for obj in collision._objects)
            if surface_object_names != exact_object_names:
                raise ValueError("Exact robot-object task and surface broadphase must use the same ordered objects")
        super().__init__(cost=np.full((len(collision.pair_keys),), 1.0 / scale, dtype=float), gain=1.0, lm_damping=0.0)

    def set_material_excluded_rows(self, row_indices: Iterable[int]) -> None:
        rows = np.unique(np.asarray(tuple(row_indices), dtype=int).reshape(-1))
        if np.any((rows < 0) | (rows >= len(self.collision.pair_keys))):
            raise IndexError("Exact-soft material partition references an invalid row")
        mask = np.zeros((len(self.collision.pair_keys),), dtype=bool)
        mask[rows] = True
        if not np.array_equal(mask, self._material_excluded_row_mask):
            self._material_excluded_row_mask = mask
            self._surface_broadphase_q = None

    def _update_surface_broadphase(self, configuration: mink.Configuration) -> None:
        if self.surface_broadphase is None:
            return
        q = np.asarray(configuration.q, dtype=float)
        if self._surface_broadphase_q is not None and np.array_equal(q, self._surface_broadphase_q):
            self.collision.set_enabled_rows(self._surface_broadphase_rows)
            return
        geom_ids = np.asarray(sorted(geom_id for geom_id, primitive_idx in self._surface_primitive_by_geom_id.items() if not self.surface_broadphase._disabled_primitives[int(primitive_idx)]), dtype=int)
        enabled_rows = []
        if geom_ids.size:
            rotations = np.asarray(configuration.data.geom_xmat[geom_ids], dtype=float).reshape(-1, 3, 3)
            centers = np.asarray(configuration.data.geom_xpos[geom_ids], dtype=float).reshape(-1, 3) + np.einsum("nij,nj->ni", rotations, np.asarray([self.collision._robot_local_aabb_centers[int(geom_id)] for geom_id in geom_ids], dtype=float))
            radii = np.asarray([np.linalg.norm(self.collision._robot_local_aabb_half_extents[int(geom_id)]) for geom_id in geom_ids], dtype=float)
            row_by_pair = {pair: row for row, pair in enumerate(self.collision.pair_keys)}
            for object_idx, obj in enumerate(self.collision._objects):
                if not bool(obj.get("is_watertight", False)):
                    continue
                query_band = radii + self.collision.detection_distance
                surface_distance = np.asarray(obj["sdf"].unsigned_surface_query_world(centers, need_nearest=False, feature_query_distance=query_band)[0], dtype=float).reshape(-1)
                near = np.flatnonzero(np.isfinite(surface_distance) & (surface_distance < radii + self.collision.detection_distance))
                enabled_rows.extend(row_by_pair[(int(geom_ids[index]), int(object_idx))] for index in near.tolist())
        candidate_rows = np.unique(np.asarray(enabled_rows, dtype=int))
        self._surface_broadphase_rows = candidate_rows[~self._material_excluded_row_mask[candidate_rows]]
        self.collision.set_enabled_rows(self._surface_broadphase_rows)
        self._surface_broadphase_q = q.copy()

    def compute_error(self, configuration: mink.Configuration) -> Array:
        self._update_surface_broadphase(configuration)
        margins = self.collision.margins(configuration)
        error = np.zeros_like(margins)
        self._error_slopes.fill(0.0)
        self._active_distance_jacobians = {}
        active_rows = np.flatnonzero((margins + self.penetration_tolerance < self.transition_distance) & ~self._material_excluded_row_mask)
        for group in np.unique(self._body_object_group_by_row[active_rows]):
            rows = self._rows_by_body_object[group]
            owned_rows = rows[~self._material_excluded_row_mask[rows]]
            if not owned_rows.size:
                continue
            owner_row = int(owned_rows[int(np.argmin(margins[owned_rows]))])
            owner_margin = float(margins[owner_row])
            activation = -(owner_margin + self.penetration_tolerance)
            if activation <= -self.transition_distance:
                continue
            output_row = int(owned_rows[0])
            if activation >= self.transition_distance:
                error[output_row], self._error_slopes[output_row] = -activation, 1.0
            else:
                shifted = activation + self.transition_distance
                error[output_row], self._error_slopes[output_row] = -(shifted * shifted) / (4.0 * self.transition_distance), shifted / (2.0 * self.transition_distance)
            self._active_distance_jacobians[output_row] = self.collision._distance_jacobian(configuration, owner_row)
        return error

    def _jacobian_from_current_error(self) -> Array:
        jacobian = np.zeros((len(self.collision.pair_keys), self.model.nv), dtype=float)
        for row, distance_jacobian in self._active_distance_jacobians.items():
            jacobian[int(row)] = self._error_slopes[int(row)] * distance_jacobian
        return jacobian

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        self.compute_error(configuration)
        return self._jacobian_from_current_error()


class SDFObjectCollisionTask(MinkTask):
    """Continuous soft collision residuals over fixed geometry samples."""

    def __init__(
        self,
        collision: SDFObjectCollisionLimit,
        primitive_weights: Array,
        *,
        aggregate_per_primitive: bool = False,
        normalize_groups: bool = False,
        penalize_surface_crossing: bool = False,
        target_margin: float = 0.0,
        objective_mode: str = "clearance",
        row_blocked_v_indices: dict[int, Iterable[int]] | None = None,
    ) -> None:
        self.collision = collision
        self.model = collision.model
        self.object_count = int(len(collision._objects))
        self.sample_count = int(collision._sample_prim_idx.size)
        self.aggregate_per_primitive = bool(aggregate_per_primitive)
        self.normalize_groups = bool(normalize_groups)
        self.penalize_surface_crossing = bool(penalize_surface_crossing)
        self.target_margin = max(0.0, float(target_margin))
        self.objective_mode = str(objective_mode).strip().lower()
        if self.objective_mode not in {"clearance", "surface"}:
            raise ValueError("SDF collision task objective_mode must be 'clearance' or 'surface'")
        if self.objective_mode == "surface" and not self.aggregate_per_primitive:
            raise ValueError("SDF surface targets require aggregate_per_primitive=True")
        self.row_blocked_v_indices = {
            int(row): np.unique(np.asarray(tuple(indices), dtype=int).reshape(-1))
            for row, indices in dict(row_blocked_v_indices or {}).items()
        }
        if any(row < 0 or row >= len(collision.primitives) or np.any((indices < 0) | (indices >= int(self.model.nv))) for row, indices in self.row_blocked_v_indices.items()):
            raise ValueError("SDF task row-blocked velocity indices are out of range")
        self.feasibility_recovery = self.objective_mode == "clearance"
        primitive_weights = np.asarray(primitive_weights, dtype=float).reshape(-1)
        if primitive_weights.size != len(collision.primitives):
            raise ValueError(
                f"primitive_weights has {primitive_weights.size} entries, expected {len(collision.primitives)}"
            )
        if not np.all(np.isfinite(primitive_weights)) or np.any(primitive_weights < 0.0):
            raise ValueError("SDF collision task weights must be finite and non-negative")
        if self.aggregate_per_primitive:
            self._row_base_weights = primitive_weights.copy()
            self._row_group_weights = primitive_weights.copy()
            self._row_groups = np.asarray(
                [str(primitive.group) for primitive in collision.primitives],
                dtype=object,
            )
        else:
            per_primitive_samples = np.bincount(collision._sample_prim_idx, minlength=len(collision.primitives)).astype(float)
            sample_denominator = per_primitive_samples[collision._sample_prim_idx]
            sample_weights = np.divide(primitive_weights[collision._sample_prim_idx], sample_denominator, out=np.zeros((self.sample_count,), dtype=float), where=sample_denominator > 0.0)
            self._row_base_weights = np.tile(sample_weights, self.object_count)
            self._row_group_weights = np.tile(primitive_weights[collision._sample_prim_idx], self.object_count)
            sample_groups = np.asarray([str(collision.primitives[int(primitive_idx)].group) for primitive_idx in collision._sample_prim_idx], dtype=object)
            # Preserve the budget owner: normalized semantic group or independent primitive-object pair.
            self._row_groups = np.tile(sample_groups, self.object_count) if self.normalize_groups else (np.arange(self.object_count)[:, None] * len(collision.primitives) + collision._sample_prim_idx).reshape(-1)
        if self.normalize_groups:
            # Fixed quadrature preserves each group's budget without an active-count discontinuity.
            for group in dict.fromkeys(self._row_groups.tolist()):
                rows = (self._row_groups == group) & (self._row_base_weights > 0.0)
                if np.any(rows):
                    self._row_base_weights[rows] *= float(np.max(self._row_group_weights[rows])) / float(np.sum(self._row_base_weights[rows]))
        costs = np.sqrt(2.0 * self._row_base_weights)
        super().__init__(cost=costs, gain=1.0, lm_damping=0.0)
        self._cache_q: Array | None = None
        row_count = len(collision.primitives) if self.aggregate_per_primitive else self.object_count * self.sample_count
        self._cache_error = np.zeros((row_count,), dtype=float)
        self._cache_error_slope = np.ones_like(self._cache_error)
        self._cache_active_rows = np.zeros((row_count,), dtype=bool)
        self._cache_jacobian: Array | None = None
        self._cache_points = np.zeros((row_count, 3), dtype=float)
        self._cache_normals = np.zeros((row_count, 3), dtype=float)

    def _update_cache(self, configuration: mink.Configuration) -> None:
        q = np.asarray(configuration.q, dtype=float)
        if self._cache_q is not None and np.array_equal(q, self._cache_q):
            return
        if int(len(self.collision._objects)) != self.object_count:
            raise RuntimeError("SDF collision objects changed while solving one frame")
        if self.aggregate_per_primitive:
            if self.objective_mode == "surface":
                count = len(self.collision.primitives)
                flat_distances = np.full(count, np.inf)
                points = np.zeros((count, 3))
                normals = np.zeros((count, 3))
                allowed = np.zeros(count)
                surface_target_rows = np.any(self.collision._surface_target_objects, axis=0)
                samples_world = self.collision._sample_points_world(configuration.data)
                for object_index, obj in enumerate(self.collision._objects):
                    rows = np.flatnonzero(self.collision._surface_target_objects[object_index])
                    if not rows.size:
                        continue
                    sample_indices = self.collision._surface_target_sample_indices[rows]
                    points[rows] = samples_world[sample_indices]
                    # Desired contact is an unbounded attraction, separate from the 20 mm collision broad phase.
                    flat_distances[rows], normals[rows] = obj["sdf"].omomo_signed_distance_world(points[rows], need_gradient=True)
            else:
                distances, points, normals = self.collision._sdf_distances_and_normals(configuration.data)
                flat_distances = np.asarray(distances, dtype=float).reshape(-1).copy()
                points = np.asarray(points, dtype=float).reshape(-1, 3).copy()
                normals = np.asarray(normals, dtype=float).reshape(-1, 3).copy()
                allowed = np.asarray(self.collision._last_allowed_distances, dtype=float).reshape(-1)
                surface_target_rows = np.zeros_like(flat_distances, dtype=bool)
                if bool(getattr(self.collision, "use_omomo_signed_sdf", False)):
                    selected_object_indices = np.asarray(self.collision._last_sample_object_indices, dtype=int)
                    for object_index in sorted(set(int(value) for value in selected_object_indices if int(value) >= 0)):
                        rows = np.flatnonzero(selected_object_indices == object_index)
                        normals[rows] = self.collision._objects[object_index]["sdf"].omomo_collision_gradient_world(points[rows])
        else:
            distances, points, normals = self.collision._sample_object_distances_and_normals(configuration.data)
            flat_distances = np.asarray(distances, dtype=float).reshape(-1)
            allowed = np.asarray(self.collision._sample_allowed_distances, dtype=float).reshape(-1)
            points = np.tile(np.asarray(points, dtype=float).reshape(self.sample_count, 3), (self.object_count, 1))
            normals = np.asarray(normals, dtype=float).reshape(self.object_count * self.sample_count, 3)
            surface_target_rows = np.zeros_like(flat_distances, dtype=bool)
        if allowed.size != flat_distances.size:
            raise RuntimeError(
                "SDF collision allowed-distance matrix does not match object/sample distances"
            )
        error = np.zeros_like(flat_distances)
        finite = np.isfinite(flat_distances)
        if self.objective_mode == "clearance":
            error[finite] = np.minimum(
                flat_distances[finite] - allowed[finite] - self.target_margin,
                0.0,
            )
        elif np.any(surface_target_rows):
            target_distances = np.asarray(
                getattr(
                    self.collision,
                    "_surface_target_distances",
                    np.zeros_like(flat_distances),
                ),
                dtype=float,
            ).reshape(-1)
            error[surface_target_rows] = (
                flat_distances[surface_target_rows]
                - target_distances[surface_target_rows]
            )
        error_slope = np.ones_like(error)
        if self.objective_mode == "clearance" and self.penalize_surface_crossing:
            penetrating = finite & ~surface_target_rows & (flat_distances < 0.0)
            penetration_distances = flat_distances[penetrating]
            error[penetrating] += penetration_distances
            error_slope[penetrating] = 2.0
        self._cache_q = q.copy()
        self._cache_error = error
        self._cache_error_slope = error_slope
        self._cache_active_rows = finite & (
            (error < 0.0) | surface_target_rows
        )
        self._cache_jacobian = None
        self._cache_points = np.asarray(points, dtype=float)
        self._cache_normals = np.asarray(normals, dtype=float)

    def compute_error(self, configuration: mink.Configuration) -> Array:
        self._update_cache(configuration)
        return self._cache_error

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        self._update_cache(configuration)
        if self._cache_jacobian is not None:
            return self._cache_jacobian
        active_rows = np.flatnonzero(self._cache_active_rows & (self.cost > 0.0))
        jacobian = np.zeros((self._cache_error.size, self.model.nv), dtype=float)
        jacobian[active_rows] = self._active_jacobian(configuration, active_rows)
        self._cache_jacobian = jacobian
        return jacobian

    def _active_jacobian(self, configuration, active_rows):
        jacobian = np.zeros((len(active_rows), self.model.nv), dtype=float)
        slots = []
        for output_row, row in enumerate(active_rows.tolist()):
            normal = np.asarray(self._cache_normals[row], dtype=float).reshape(3)
            n = float(np.linalg.norm(normal))
            if n <= 1e-12: continue
            object_idx = int(self.collision._last_sample_object_indices[row]) if self.aggregate_per_primitive else row // self.sample_count
            if not (self.collision.use_omomo_signed_sdf or (0 <= object_idx < len(self.collision._objects) and bool(getattr(self.collision._objects[object_idx]["sdf"], "material_signed_distance_available", False)))): normal /= n
            slots.append(output_row)
        if not slots: return jacobian
        rows = active_rows[slots]
        body_ids = np.asarray([self.collision.primitives[row].body_id for row in rows], dtype=np.int64) if self.aggregate_per_primitive else np.asarray(self.collision._sample_body_ids[rows % self.sample_count], dtype=np.int64)
        point_derivatives = point_jacobians(self.model, configuration.data, self._cache_points[rows], body_ids)
        projected = (self._cache_normals[rows, None, :] @ point_derivatives)[:, 0, :]
        if self.collision._blocked_v_indices.size: projected[:, self.collision._blocked_v_indices] = 0.0
        for slot, row in enumerate(rows.tolist()):
            if row in self.row_blocked_v_indices: projected[slot, self.row_blocked_v_indices[row]] = 0.0
        jacobian[slots] = self._cache_error_slope[rows, None] * projected
        return jacobian

    def compute_qp_objective(self, configuration: mink.Configuration) -> Objective:
        error = self.compute_error(configuration)
        active_rows = np.flatnonzero(self._cache_active_rows & (self.cost > 0.0))
        jacobian = self._active_jacobian(configuration, active_rows)
        weighted_error = self.cost[active_rows] * (-error[active_rows])
        weighted_jacobian = self.cost[active_rows, None] * jacobian
        if not np.all(np.isfinite(weighted_error)) or not np.all(
            np.isfinite(weighted_jacobian)
        ):
            raise RuntimeError(
                "SDF collision task produced a non-finite residual or Jacobian"
            )
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            H = weighted_jacobian.T @ weighted_jacobian
            c = -weighted_error @ weighted_jacobian
        if not np.all(np.isfinite(H)) or not np.all(np.isfinite(c)):
            raise RuntimeError("SDF collision task produced a non-finite QP objective")
        return Objective(H, c)


class ObjectCollisionEnvelopeTask(CollisionEnvelopeTask):
    """One group budget for sampled clearance and material penetration.

    Each fixed budget owns the maximum of its sampled norm and worst clearance.
    Material SDF features retain the sampled contact margin and crossing penalty;
    complete convex/material features use their physical signed contact margins.
    Feature margins stay signed so inactive samples keep their available clearance.
    """

    def __init__(self, sampled: SDFObjectCollisionTask, geometry: MujocoGeomObjectCollisionLimit | SDFObjectCollisionLimit):
        self.sampled, self.geometry, self.model = sampled, geometry, geometry.model
        if sampled.model is not geometry.model or sampled.aggregate_per_primitive: raise ValueError('Hand collision envelope requires fixed surface samples')
        self.material_sdf_samples = isinstance(geometry, SDFObjectCollisionLimit)
        if self.material_sdf_samples and (geometry is not sampled.collision or not geometry.use_omomo_signed_sdf): raise ValueError('Material sample envelope requires the same authoritative OMOMO SDF geometry')
        if not self.material_sdf_samples and not sampled.normalize_groups: raise ValueError('Complete hand collision requires the fixed normalized sample budget')
        geometry._cache_q = None
        self.groups = tuple(group for group in dict.fromkeys(sampled._row_groups.tolist()) if np.any(np.asarray(sampled.cost)[sampled._row_groups == group] > 0.0))
        self.sample_rows = tuple(np.flatnonzero(sampled._row_groups == group) for group in self.groups)
        self.group_costs = np.asarray([np.linalg.norm(np.asarray(sampled.cost)[rows]) for rows in self.sample_rows])
        self.group_indices = {group:index for index,group in enumerate(self.groups)}
        self._cache_q, self._cache_jacobian = None, None
        super().__init__(cost=np.ones(len(self.groups)), gain=1.0, lm_damping=0.0)

    def _update_cache(self, configuration):
        if self._cache_q is not None and np.array_equal(self._cache_q, configuration.q): return
        self._sample_error = self.sampled.compute_error(configuration).copy()
        self._sample_norms = np.asarray([np.linalg.norm(np.asarray(self.sampled.cost)[rows]*self._sample_error[rows]) for rows in self.sample_rows])
        margins, groups, feature_rows = [-self._sample_norms], [np.arange(len(self.groups))], []
        if self.material_sdf_samples:
            distances = self.geometry._sample_object_distances_and_normals(configuration.data)[0].reshape(-1)
            self._material_rows = np.flatnonzero(np.isfinite(distances) & (distances < self.geometry.detection_distance) & (np.asarray(self.sampled.cost) > 0.0))
            selected_groups = np.asarray([self.group_indices[self.sampled._row_groups[row]] for row in self._material_rows], dtype=int)
            material_margins = distances[self._material_rows] - self.geometry._sample_allowed_distances.reshape(-1)[self._material_rows] - self.sampled.target_margin
            if self.sampled.penalize_surface_crossing: material_margins += np.minimum(distances[self._material_rows], 0.0)
            margins.append(self.group_costs[selected_groups] * material_margins); groups.append(selected_groups)
        else:
            self.geometry._update_cache(configuration)
            for row, contacts in self.geometry._contact_features.items():
                group_name = self.geometry.geom_groups[int(self.geometry._pair_geom_ids[row])]
                if group_name not in self.group_indices: continue
                group = self.group_indices[group_name]
                margins.append(self.group_costs[group]*contacts[0]); groups.append(np.full(len(contacts[0]), group, dtype=int)); feature_rows.append(row)
        self._margins, self._rows, self._feature_rows = np.concatenate(margins), np.concatenate(groups), feature_rows
        self._cache_q, self._cache_jacobian = np.asarray(configuration.q).copy(), None

    def linearized_clearance_envelope(self, configuration, *, displacement=None, allowance=None):
        if displacement is not None:
            if self.material_sdf_samples: raise ValueError('Motion-separated features require complete convex/triangle geometry')
            sampled = self.sampled.compute_error(configuration);sample_jacobian = self.sampled.compute_jacobian(configuration)
            norms = np.asarray([np.linalg.norm(np.asarray(self.sampled.cost)[rows]*sampled[rows]) for rows in self.sample_rows])
            jacobian = np.zeros((len(self.groups),self.model.nv))
            for group,rows in enumerate(self.sample_rows):
                if norms[group]>0.: jacobian[group] = -np.einsum('i,ij->j',np.square(np.asarray(self.sampled.cost)[rows])*sampled[rows],sample_jacobian[rows])/norms[group]
            matrices,margins,groups = [jacobian],[-norms],[np.arange(len(self.groups))]
            features = self.geometry.motion_contact_features(configuration,displacement,{name:allowance[group]/self.group_costs[group] for group,name in enumerate(self.groups)})
            for row,(distances,points,normals) in features.items():
                geom = int(self.geometry._pair_geom_ids[row]);group = self.group_indices[self.geometry.geom_groups[geom]]
                derivatives = point_jacobians(self.model,configuration.data,points,np.full(len(points),self.model.geom_bodyid[geom],dtype=np.int64))
                matrices.append(self.group_costs[group]*(normals[:,None,:]@derivatives)[:,0,:]);margins.append(self.group_costs[group]*distances);groups.append(np.full(len(distances),group,dtype=int))
            return np.vstack(matrices),np.concatenate(margins),np.concatenate(groups),np.ones(len(self.groups))
        self._update_cache(configuration)
        if self._cache_jacobian is None:
            jacobian = np.zeros((len(self._margins), self.model.nv))
            sampled_jacobian = self.sampled.compute_jacobian(configuration)
            for group, rows in enumerate(self.sample_rows):
                if self._sample_norms[group] > 0.: jacobian[group] = -np.einsum('i,ij->j', np.square(np.asarray(self.sampled.cost)[rows])*self._sample_error[rows], sampled_jacobian[rows])/self._sample_norms[group]
            if self.material_sdf_samples:
                feature_jacobian = sampled_jacobian[self._material_rows].copy()
                missing = ~self.sampled._cache_active_rows[self._material_rows]
                feature_jacobian[missing] = self.sampled._active_jacobian(configuration, self._material_rows[missing])
            else:
                feature_jacobian = self.geometry.feature_margin_jacobian(configuration, self._feature_rows)[1]
            jacobian[len(self.groups):] = self.group_costs[self._rows[len(self.groups):], None] * feature_jacobian
            self._cache_jacobian = jacobian
        return self._cache_jacobian, self._margins, self._rows, np.ones(len(self.groups))

    def compute_error(self, configuration):
        if not self.material_sdf_samples:
            sampled = self.sampled.compute_error(configuration)
            error = -np.asarray([np.linalg.norm(np.asarray(self.sampled.cost)[rows]*sampled[rows]) for rows in self.sample_rows])
            margins = self.geometry.penetration_margins(configuration)
            for row in np.flatnonzero(margins < 0.0):
                group = self.group_indices.get(self.geometry.geom_groups[int(self.geometry._pair_geom_ids[row])])
                if group is not None: error[group] = min(error[group], self.group_costs[group]*margins[row])
            return error
        self._update_cache(configuration)
        error = np.zeros(len(self.groups)); np.minimum.at(error, self._rows, self._margins)
        return error

    def compute_jacobian(self, configuration):
        jacobian, margins, groups, _ = self.linearized_clearance_envelope(configuration)
        output = np.zeros((len(self.groups), self.model.nv))
        for group in range(len(self.groups)):
            rows = np.flatnonzero(groups == group); row = rows[np.argmin(margins[rows])]
            if margins[row] < 0.: output[group] = jacobian[row]
        return output


class _StepLimit(Limit):
    def __init__(
        self,
        nv: int,
        *,
        active_v: Array,
        max_step: Array,
        mj_v_to_q: Array,
        q_lower: Array,
        q_upper: Array,
    ) -> None:
        self.nv = int(nv)
        self.active_v = np.asarray(active_v, dtype=int).reshape(-1)
        self.max_delta = np.zeros((self.nv,), dtype=float)
        self.max_delta[self.active_v] = np.asarray(max_step, dtype=float).reshape(-1)
        self.mj_v_to_q = np.asarray(mj_v_to_q, dtype=int).reshape(-1)
        self.q_lower = np.asarray(q_lower, dtype=float).reshape(-1)
        self.q_upper = np.asarray(q_upper, dtype=float).reshape(-1)
        self._eye = np.eye(self.nv)

    def compute_qp_inequalities(self, configuration: mink.Configuration, dt: float) -> Constraint:
        del dt
        q = np.asarray(configuration.q, dtype=float)
        lo = -self.max_delta.copy()
        hi = self.max_delta.copy()
        for v_idx in range(self.nv):
            q_idx = int(self.mj_v_to_q[v_idx]) if v_idx < self.mj_v_to_q.size else -1
            if q_idx < 0 or q_idx >= q.size:
                continue
            if np.isfinite(self.q_lower[q_idx]):
                lo[v_idx] = max(float(lo[v_idx]), float(self.q_lower[q_idx] - q[q_idx]))
            if np.isfinite(self.q_upper[q_idx]):
                hi[v_idx] = min(float(hi[v_idx]), float(self.q_upper[q_idx] - q[q_idx]))
            if lo[v_idx] > hi[v_idx]:
                midpoint = 0.5 * (lo[v_idx] + hi[v_idx])
                lo[v_idx] = midpoint
                hi[v_idx] = midpoint
        return Constraint(G=np.vstack([self._eye, -self._eye]), h=np.concatenate([hi, -lo]))


def _qp_limit_feasibility_diagnostic(
    configuration: mink.Configuration,
    limits: Sequence[Limit],
    dt: float,
) -> str:
    """Describe which hard-limit intersection is empty after a QP failure."""
    try:
        from scipy.optimize import linprog
    except Exception as exc:  # pragma: no cover - diagnostic-only dependency failure.
        return f"constraint_diagnostic_unavailable={type(exc).__name__}"

    names: list[str] = []
    limit_objects: list[Limit] = []
    matrices: list[np.ndarray] = []
    bounds: list[np.ndarray] = []
    for limit in limits:
        constraint = limit.compute_qp_inequalities(configuration, dt)
        G = getattr(constraint, "G", None)
        h = getattr(constraint, "h", None)
        if G is None or h is None:
            continue
        G = np.asarray(G, dtype=float).reshape(-1, configuration.model.nv)
        h = np.asarray(h, dtype=float).reshape(-1)
        if G.shape[0] == 0:
            continue
        names.append(type(limit).__name__)
        limit_objects.append(limit)
        matrices.append(G)
        bounds.append(h)

    if not matrices:
        return "constraint_diagnostic=no_inequalities"

    results: list[str] = []
    cumulative_G: list[np.ndarray] = []
    cumulative_h: list[np.ndarray] = []
    for limit, name, G, h in zip(limit_objects, names, matrices, bounds):
        cumulative_G.append(G)
        cumulative_h.append(h)
        G_all = np.vstack(cumulative_G)
        h_all = np.concatenate(cumulative_h)
        feasibility = linprog(
            np.zeros((configuration.model.nv,), dtype=float),
            A_ub=G_all,
            b_ub=h_all,
            bounds=[(None, None)] * configuration.model.nv,
            method="highs",
        )
        results.append(
            f"{'+'.join(names[:len(cumulative_G)])}="
            f"{'feasible' if feasibility.success else 'infeasible'}"
            f"(rows={G_all.shape[0]},min_h={float(np.min(h_all)):.3e})"
        )
        if isinstance(limit, (PrimitiveSelfCollisionLimit, MujocoGeomSelfCollisionLimit)):
            results.append(
                "self_collision="
                f"{limit.last_stats.get('closest_violation_pair', None)}"
                f"(min_margin={float(limit.last_stats.get('min_margin_m', np.nan)):.3e},"
                f"active={int(limit.last_stats.get('active_count', 0))})"
            )
    return "constraint_diagnostic=" + ";".join(results)


class _AxisTask(MinkTask):
    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        frame_name: str,
        frame_type: str,
        local_axis: Array,
        target_axis: Array,
        cost: float,
        blocked_v_indices: Array | None = None,
        antipodal_axis: Array | None = None,
    ) -> None:
        super().__init__(cost=np.full((3,), float(cost), dtype=float), gain=1.0, lm_damping=0.0)
        self._cache_axis = None
        self.model = model
        self.frame_name = str(frame_name)
        self.frame_type = str(frame_type)
        local = _unit(local_axis)
        target = _unit(target_axis)
        if local is None or target is None:
            raise ValueError("Axis task requires non-zero local and target axes")
        self.local_axis = local
        self.target_axis = target
        self.antipodal_axis = None if antipodal_axis is None else np.asarray(antipodal_axis, dtype=float).reshape(3)
        self.blocked_v_indices = np.asarray([] if blocked_v_indices is None else blocked_v_indices, dtype=int).reshape(-1)
        if self.frame_type == "body":
            self.frame_id = model.body(self.frame_name).id
        elif self.frame_type == "site":
            self.frame_id = model.site(self.frame_name).id
        else:
            raise ValueError(f"Unsupported axis frame type: {self.frame_type}")

    def _xmat(self, configuration: mink.Configuration) -> Array:
        if self.frame_type == "body":
            return np.asarray(configuration.data.xmat[self.frame_id], dtype=float).reshape(3, 3)
        return np.asarray(configuration.data.site_xmat[self.frame_id], dtype=float).reshape(3, 3)

    def _axis_and_jacobian(self, configuration: mink.Configuration) -> tuple[Array, Array]:
        axis = self._xmat(configuration) @ self.local_axis
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        if self.frame_type == "body":
            mujoco.mj_jacBody(self.model, configuration.data, jacp, jacr, self.frame_id)
        else:
            mujoco.mj_jacSite(self.model, configuration.data, jacp, jacr, self.frame_id)
        jacobian = -_skew(axis) @ jacr
        if self.blocked_v_indices.size:
            jacobian[:, self.blocked_v_indices] = 0.0
        return axis, jacobian

    def _axis_error_and_jacobian(self, axis):
        if self._cache_axis is None or not np.array_equal(axis, self._cache_axis):
            self._cache_axis = axis.copy()
            self._cache_axis_error, self._cache_axis_jacobian = axis_geodesic_error_jacobian(axis, self.target_axis, self.antipodal_axis)
        return self._cache_axis_error, self._cache_axis_jacobian

    def compute_error(self, configuration: mink.Configuration) -> Array:
        axis = self._xmat(configuration) @ self.local_axis
        return self._axis_error_and_jacobian(axis)[0].copy()

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        axis, axis_jacobian = self._axis_and_jacobian(configuration)
        return self._axis_error_and_jacobian(axis)[1] @ axis_jacobian


class _AxisLineTask(_AxisTask):
    def compute_error(self, configuration: mink.Configuration) -> Array:
        axis = self._xmat(configuration) @ self.local_axis
        return np.cross(axis, self.target_axis)

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        _, axis_jacobian = self._axis_and_jacobian(configuration)
        return -_skew(self.target_axis) @ axis_jacobian


class _BendDirectionTask(MinkTask):
    def __init__(self, model: mujoco.MjModel, *, shoulder_body_id: int, shoulder_local_point: Array, elbow_body_id: int, elbow_local_point: Array, endpoint_body_id: int, endpoint_local_point: Array, target_direction: Array, cost: float, blocked_v_indices: Array | None = None, antipodal_axis: Array | None = None) -> None:
        super().__init__(cost=np.full((3,), float(cost), dtype=float), gain=1.0, lm_damping=0.0)
        self.model = model
        self.body_ids = (int(shoulder_body_id), int(elbow_body_id), int(endpoint_body_id))
        self.local_points = tuple(np.asarray(point, dtype=float).reshape(3) for point in (shoulder_local_point, elbow_local_point, endpoint_local_point))
        target = _unit(target_direction)
        if target is None:
            raise ValueError("Bend-direction task requires a non-zero target direction")
        self.target_direction = target
        self.antipodal_axis = None if antipodal_axis is None else np.asarray(antipodal_axis, dtype=float).reshape(3)
        self.blocked_v_indices = np.asarray([] if blocked_v_indices is None else blocked_v_indices, dtype=int).reshape(-1)

    def _point_and_jacobian(self, configuration: mink.Configuration, body_id: int, local_point: Array) -> tuple[Array, Array]:
        position = np.asarray(configuration.data.xpos[body_id], dtype=float).reshape(3) + np.asarray(configuration.data.xmat[body_id], dtype=float).reshape(3, 3) @ np.asarray(local_point, dtype=float).reshape(3)
        jacobian = np.zeros((3, self.model.nv), dtype=float)
        angular_jacobian = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jac(self.model, configuration.data, jacobian, angular_jacobian, position, body_id)
        return position, jacobian

    def _direction_and_jacobian(self, configuration: mink.Configuration) -> tuple[Array, Array]:
        values = tuple(self._point_and_jacobian(configuration, body_id, local_point) for body_id, local_point in zip(self.body_ids, self.local_points))
        positions = tuple(value[0] for value in values)
        jacobians = tuple(value[1] for value in values)
        direction, jacobian = FrameBendDirectionTask._direction_and_jacobian(*positions, *jacobians)
        if self.blocked_v_indices.size:
            jacobian[:, self.blocked_v_indices] = 0.0
        return direction, jacobian

    def compute_error(self, configuration: mink.Configuration) -> Array:
        direction, _ = self._direction_and_jacobian(configuration)
        return axis_geodesic_error_jacobian(direction, self.target_direction, self.antipodal_axis)[0]

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        direction, jacobian = self._direction_and_jacobian(configuration)
        return axis_geodesic_error_jacobian(direction, self.target_direction, self.antipodal_axis)[1] @ jacobian


class _BendBranchTask(MinkTask):
    def __init__(self, model: mujoco.MjModel, *, shoulder_body_id: int, shoulder_local_point: Array, elbow_body_id: int, elbow_local_point: Array, endpoint_body_id: int, endpoint_local_point: Array, target_leg_axis: Array, target_bend_direction: Array, cost: float, blocked_v_indices: Array | None = None, branch_only: bool = False, elbow_bend_axis: Array | None = None) -> None:
        super().__init__(cost=np.full((1,), float(cost), dtype=float), gain=1.0, lm_damping=0.0)
        self.model = model
        self._cache_q = None
        self.body_ids = (int(shoulder_body_id), int(elbow_body_id), int(endpoint_body_id))
        self.local_points = tuple(np.asarray(point, dtype=float).reshape(3) for point in (shoulder_local_point, elbow_local_point, endpoint_local_point))
        target_axis = _unit(target_leg_axis)
        if target_axis is None:
            raise ValueError("Bend-branch task requires a non-zero target leg axis")
        target_bend = np.asarray(target_bend_direction, dtype=float).reshape(3).copy()
        target_bend -= float(np.dot(target_bend, target_axis)) * target_axis
        target_bend = _unit(target_bend)
        if target_bend is None:
            raise ValueError("Bend-branch task requires a target bend direction transverse to the target leg axis")
        self.target_leg_axis = target_axis
        self.target_bend_direction = target_bend
        self.blocked_v_indices = np.asarray([] if blocked_v_indices is None else blocked_v_indices, dtype=int).reshape(-1)
        self.branch_only = bool(branch_only)
        self.elbow_bend_axis = None if elbow_bend_axis is None else np.asarray(elbow_bend_axis, dtype=float).reshape(3)

    def _point_and_jacobian(self, configuration: mink.Configuration, body_id: int, local_point: Array) -> tuple[Array, Array]:
        position = np.asarray(configuration.data.xpos[body_id], dtype=float).reshape(3) + np.asarray(configuration.data.xmat[body_id], dtype=float).reshape(3, 3) @ np.asarray(local_point, dtype=float).reshape(3)
        jacobian = np.zeros((3, self.model.nv), dtype=float)
        angular_jacobian = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jac(self.model, configuration.data, jacobian, angular_jacobian, position, body_id)
        return position, jacobian

    def _error_and_jacobian(self, configuration: mink.Configuration) -> tuple[Array, Array]:
        q = configuration.q
        if self._cache_q is not None and np.array_equal(q, self._cache_q): return tuple(value.copy() for value in self._cache_values)
        values = tuple(self._point_and_jacobian(configuration, body_id, local_point) for body_id, local_point in zip(self.body_ids, self.local_points))
        positions = tuple(value[0] for value in values)
        jacobians = tuple(value[1] for value in values)
        residual = FrameBendBranchTask._branch_error_and_jacobian if self.branch_only else FrameBendBranchTask._error_and_jacobian
        bend, bend_jacobian = None, None
        if self.elbow_bend_axis is not None:
            bend = np.asarray(configuration.data.xmat[self.body_ids[1]], dtype=float).reshape(3, 3) @ self.elbow_bend_axis
            linear, angular = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, configuration.data, linear, angular, self.body_ids[1])
            bend_jacobian = -pin.skew(bend) @ angular
        error, jacobian = residual(self.target_leg_axis, self.target_bend_direction, *positions, *jacobians, bend, bend_jacobian)
        if self.blocked_v_indices.size:
            jacobian[:, self.blocked_v_indices] = 0.0
        self._cache_q, self._cache_values = q.copy(), (error.copy(), jacobian.copy())
        return error, jacobian

    def compute_error(self, configuration: mink.Configuration) -> Array:
        return self._error_and_jacobian(configuration)[0]

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        return self._error_and_jacobian(configuration)[1]


class _RelativeAxisTask(MinkTask):
    def __init__(self, model: mujoco.MjModel, *, body_id: int, body_local_rotation: Array, reference_body_id: int, reference_local_rotation: Array, local_axis: Array, target_axis_local: Array, cost: float, blocked_v_indices: Array | None = None, antipodal_axis_local: Array | None = None) -> None:
        super().__init__(cost=np.full((3,), float(cost), dtype=float), gain=1.0, lm_damping=0.0)
        self.model = model
        self.body_id = int(body_id)
        self.body_local_rotation = np.asarray(body_local_rotation, dtype=float).reshape(3, 3)
        self.reference_body_id = int(reference_body_id)
        self.reference_local_rotation = np.asarray(reference_local_rotation, dtype=float).reshape(3, 3)
        local = _unit(local_axis)
        target = _unit(target_axis_local)
        if local is None or target is None:
            raise ValueError("Relative axis task requires non-zero local and target axes")
        self.local_axis = local
        self.target_axis_local = target
        self.antipodal_axis_local = None if antipodal_axis_local is None else np.asarray(antipodal_axis_local, dtype=float).reshape(3)
        self.blocked_v_indices = np.asarray([] if blocked_v_indices is None else blocked_v_indices, dtype=int).reshape(-1)

    def _frame_rotation(self, configuration: mink.Configuration, body_id: int, local_rotation: Array) -> Array:
        return np.asarray(configuration.data.xmat[int(body_id)], dtype=float).reshape(3, 3) @ np.asarray(local_rotation, dtype=float).reshape(3, 3)

    def _angular_jacobian(self, configuration: mink.Configuration, body_id: int) -> Array:
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jacBody(self.model, configuration.data, jacp, jacr, int(body_id))
        return jacr

    def compute_error(self, configuration: mink.Configuration) -> Array:
        moving_R = self._frame_rotation(configuration, self.body_id, self.body_local_rotation)
        reference_R = self._frame_rotation(configuration, self.reference_body_id, self.reference_local_rotation)
        axis_local = reference_R.T @ (moving_R @ self.local_axis)
        return axis_geodesic_error_jacobian(axis_local, self.target_axis_local, self.antipodal_axis_local)[0]

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        moving_R = self._frame_rotation(configuration, self.body_id, self.body_local_rotation)
        reference_R = self._frame_rotation(configuration, self.reference_body_id, self.reference_local_rotation)
        axis_world = moving_R @ self.local_axis
        axis_local = reference_R.T @ axis_world
        axis_jacobian = reference_R.T @ _skew(axis_world) @ (self._angular_jacobian(configuration, self.reference_body_id) - self._angular_jacobian(configuration, self.body_id))
        jacobian = axis_geodesic_error_jacobian(axis_local, self.target_axis_local, self.antipodal_axis_local)[1] @ axis_jacobian
        if self.blocked_v_indices.size:
            jacobian[:, self.blocked_v_indices] = 0.0
        return jacobian


class _PointTask(MinkTask):
    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        body_id: int,
        local_point: Array,
        target: Array,
        cost: float,
        blocked_v_indices: Array | None = None,
        lm_damping: float = 0.0,
    ) -> None:
        super().__init__(
            cost=np.full((3,), float(cost), dtype=float),
            gain=1.0,
            lm_damping=float(lm_damping),
        )
        self.model = model
        self.body_id = int(body_id)
        self.local_point = np.asarray(local_point, dtype=float).reshape(3)
        self.target = np.asarray(target, dtype=float).reshape(3)
        self.blocked_v_indices = (
            np.zeros((0,), dtype=int)
            if blocked_v_indices is None
            else np.asarray(blocked_v_indices, dtype=int).reshape(-1)
        )

    def _point_world(self, configuration: mink.Configuration) -> Array:
        xpos = np.asarray(configuration.data.xpos[self.body_id], dtype=float).reshape(3)
        xmat = np.asarray(configuration.data.xmat[self.body_id], dtype=float).reshape(3, 3)
        return xpos + xmat @ self.local_point

    def compute_error(self, configuration: mink.Configuration) -> Array:
        return self._point_world(configuration) - self.target

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jac(
            self.model,
            configuration.data,
            jacp,
            jacr,
            self._point_world(configuration),
            self.body_id,
        )
        if self.blocked_v_indices.size:
            jacp[:, self.blocked_v_indices] = 0.0
        return jacp


class _PointXYTask(MinkTask):
    """Exact world-XY task for one fixed point on a MuJoCo body."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        body_id: int,
        local_point: Array,
        target_xy: Array,
    ) -> None:
        super().__init__(
            cost=np.ones((2,), dtype=float),
            gain=1.0,
            lm_damping=0.0,
        )
        self.model = model
        self.body_id = int(body_id)
        self.local_point = np.asarray(local_point, dtype=float).reshape(3)
        self.target_xy = np.asarray(target_xy, dtype=float).reshape(2)
        self.configuration_velocity_indices = (
            _body_ancestor_velocity_indices(
                model,
                (self.body_id,),
            )
        )

    def _point_world(self, configuration: mink.Configuration) -> Array:
        xpos = np.asarray(
            configuration.data.xpos[self.body_id],
            dtype=float,
        ).reshape(3)
        xmat = np.asarray(
            configuration.data.xmat[self.body_id],
            dtype=float,
        ).reshape(3, 3)
        return xpos + xmat @ self.local_point

    def compute_error(self, configuration: mink.Configuration) -> Array:
        return self._point_world(configuration)[:2] - self.target_xy

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jac(
            self.model,
            configuration.data,
            jacp,
            jacr,
            self._point_world(configuration),
            self.body_id,
        )
        return jacp[:2]


class _FramePlanarTask(MinkTask):
    """Exact world-XY position and yaw task for one body-fixed frame point."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        body_id: int,
        local_point: Array,
        frame_local_rotation: Array,
        target_xy: Array,
        target_yaw: float,
    ) -> None:
        super().__init__(
            cost=np.ones((3,), dtype=float),
            gain=1.0,
            lm_damping=0.0,
        )
        self.model = model
        self.body_id = int(body_id)
        self.local_point = np.asarray(local_point, dtype=float).reshape(3)
        self.frame_local_rotation = np.asarray(
            frame_local_rotation,
            dtype=float,
        ).reshape(3, 3)
        self.target_xy = np.asarray(target_xy, dtype=float).reshape(2)
        self.target_yaw = float(target_yaw)
        self.configuration_velocity_indices = (
            _body_ancestor_velocity_indices(
                model,
                (self.body_id,),
            )
        )

    def _point_world(self, configuration: mink.Configuration) -> Array:
        xpos = np.asarray(
            configuration.data.xpos[self.body_id],
            dtype=float,
        ).reshape(3)
        xmat = np.asarray(
            configuration.data.xmat[self.body_id],
            dtype=float,
        ).reshape(3, 3)
        return xpos + xmat @ self.local_point

    def _frame_rotation(self, configuration: mink.Configuration) -> Array:
        body_rotation = np.asarray(
            configuration.data.xmat[self.body_id],
            dtype=float,
        ).reshape(3, 3)
        return body_rotation @ self.frame_local_rotation

    @staticmethod
    def _yaw(rotation: Array) -> float:
        matrix = np.asarray(rotation, dtype=float).reshape(3, 3)
        return float(np.arctan2(matrix[1, 0] - matrix[0, 1], matrix[0, 0] + matrix[1, 1]))

    def compute_error(self, configuration: mink.Configuration) -> Array:
        point_error = self._point_world(configuration)[:2] - self.target_xy
        yaw_error = (
            self._yaw(self._frame_rotation(configuration))
            - self.target_yaw
        )
        yaw_error = float(np.arctan2(np.sin(yaw_error), np.cos(yaw_error)))
        return np.asarray(
            [point_error[0], point_error[1], yaw_error],
            dtype=float,
        )

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jac(
            self.model,
            configuration.data,
            jacp,
            jacr,
            self._point_world(configuration),
            self.body_id,
        )
        rotation = self._frame_rotation(configuration)
        cosine_coordinate = float(rotation[0, 0] + rotation[1, 1])
        sine_coordinate = float(rotation[1, 0] - rotation[0, 1])
        coordinate_norm_sq = float(cosine_coordinate * cosine_coordinate + sine_coordinate * sine_coordinate)
        if coordinate_norm_sq <= 1e-12:
            raise ValueError(
                "Planar frame twist yaw is undefined at a 180-degree horizontal-axis rotation"
            )
        yaw_from_angular_velocity = np.asarray(
            [
                (-cosine_coordinate * rotation[2, 0] + sine_coordinate * rotation[2, 1]) / coordinate_norm_sq,
                (-cosine_coordinate * rotation[2, 1] - sine_coordinate * rotation[2, 0]) / coordinate_norm_sq,
                1.0,
            ],
            dtype=float,
        )
        return np.vstack(
            (
                jacp[:2],
                yaw_from_angular_velocity.reshape(1, 3) @ jacr,
            )
        )


class _HeightTask(MinkTask):
    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        body_id: int,
        local_point: Array,
        target_z: float,
        cost: float,
        minimum: bool = False,
        blocked_v_indices: Array | None = None,
    ) -> None:
        super().__init__(cost=np.full((1,), float(cost), dtype=float), gain=1.0, lm_damping=0.0)
        self.model = model
        self.body_id = int(body_id)
        self.local_point = np.asarray(local_point, dtype=float).reshape(3)
        self.target_z = float(target_z)
        self.minimum = bool(minimum)
        self.blocked_v_indices = np.asarray([] if blocked_v_indices is None else blocked_v_indices, dtype=int).reshape(-1)

    def _point_world(self, configuration: mink.Configuration) -> Array:
        xpos = np.asarray(configuration.data.xpos[self.body_id], dtype=float).reshape(3)
        xmat = np.asarray(configuration.data.xmat[self.body_id], dtype=float).reshape(3, 3)
        return xpos + xmat @ self.local_point

    def compute_error(self, configuration: mink.Configuration) -> Array:
        error = float(self._point_world(configuration)[2]) - self.target_z
        return np.asarray([min(error, 0.0) if self.minimum else error], dtype=float)

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        if self.minimum and float(self._point_world(configuration)[2]) >= self.target_z:
            return np.zeros((1, self.model.nv), dtype=float)
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jac(
            self.model,
            configuration.data,
            jacp,
            jacr,
            self._point_world(configuration),
            self.body_id,
        )
        if self.blocked_v_indices.size:
            jacp[:, self.blocked_v_indices] = 0.0
        return jacp[2:3, :]


class _RelativePointTask(MinkTask):
    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        body_id: int,
        reference_body_id: int,
        local_point: Array,
        reference_local_point: Array,
        reference_local_rotation: Array,
        target_local: Array,
        cost: float,
    ) -> None:
        super().__init__(
            cost=np.full((3,), float(cost), dtype=float),
            gain=1.0,
            lm_damping=0.0,
        )
        self.model = model
        self.body_id = int(body_id)
        self.reference_body_id = int(reference_body_id)
        self.local_point = np.asarray(local_point, dtype=float).reshape(3)
        self.reference_local_point = np.asarray(
            reference_local_point,
            dtype=float,
        ).reshape(3)
        self.reference_local_rotation = np.asarray(
            reference_local_rotation,
            dtype=float,
        ).reshape(3, 3)
        self.target_local = np.asarray(target_local, dtype=float).reshape(3)

    def _point_world(
        self,
        configuration: mink.Configuration,
        body_id: int,
        local_point: Array,
    ) -> Array:
        xpos = np.asarray(
            configuration.data.xpos[int(body_id)],
            dtype=float,
        ).reshape(3)
        xmat = np.asarray(
            configuration.data.xmat[int(body_id)],
            dtype=float,
        ).reshape(3, 3)
        return xpos + xmat @ np.asarray(local_point, dtype=float).reshape(3)

    def _reference_rotation(self, configuration: mink.Configuration) -> Array:
        body_rotation = np.asarray(
            configuration.data.xmat[self.reference_body_id],
            dtype=float,
        ).reshape(3, 3)
        return body_rotation @ self.reference_local_rotation

    def compute_error(self, configuration: mink.Configuration) -> Array:
        moving = self._point_world(
            configuration,
            self.body_id,
            self.local_point,
        )
        reference = self._point_world(
            configuration,
            self.reference_body_id,
            self.reference_local_point,
        )
        return (
            self._reference_rotation(configuration).T @ (moving - reference)
            - self.target_local
        )

    def _point_jacobians(
        self,
        configuration: mink.Configuration,
        body_id: int,
        point_world: Array,
    ) -> tuple[Array, Array]:
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jac(
            self.model,
            configuration.data,
            jacp,
            jacr,
            np.asarray(point_world, dtype=float).reshape(3),
            int(body_id),
        )
        return jacp, jacr

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        moving = self._point_world(
            configuration,
            self.body_id,
            self.local_point,
        )
        reference = self._point_world(
            configuration,
            self.reference_body_id,
            self.reference_local_point,
        )
        moving_jac, _ = self._point_jacobians(
            configuration,
            self.body_id,
            moving,
        )
        reference_jac, reference_jacr = self._point_jacobians(
            configuration,
            self.reference_body_id,
            reference,
        )
        delta = moving - reference
        return self._reference_rotation(configuration).T @ (
            moving_jac
            - reference_jac
            + _skew(delta) @ reference_jacr
        )


class _JointCouplingMinkTask(MinkTask):
    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        source_q: int,
        target_q: int,
        source_v: int,
        target_v: int,
        multiplier: float,
        offset: float,
        cost: float,
    ) -> None:
        super().__init__(cost=np.full((1,), float(cost), dtype=float), gain=1.0, lm_damping=0.0)
        self.model = model
        self.source_q = int(source_q)
        self.target_q = int(target_q)
        self.source_v = int(source_v)
        self.target_v = int(target_v)
        self.multiplier = float(multiplier)
        self.offset = float(offset)
        self._jacobian = np.zeros((1, self.model.nv), dtype=float)
        self._jacobian[0, self.target_v] = 1.0
        self._jacobian[0, self.source_v] = -self.multiplier

    def compute_error(self, configuration: mink.Configuration) -> Array:
        q = np.asarray(configuration.q, dtype=float)
        return np.asarray(
            [q[self.target_q] - (self.multiplier * q[self.source_q] + self.offset)],
            dtype=float,
        )

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        del configuration
        return self._jacobian


class _SubsetPostureTask(MinkTask):
    def __init__(self, model: mujoco.MjModel, *, target_q: Array, v_indices: Array, costs: Array, wrap: bool = False) -> None:
        v_indices = np.asarray(v_indices, dtype=int).reshape(-1)
        costs = np.asarray(costs, dtype=float).reshape(-1)
        if v_indices.size != costs.size:
            raise ValueError("Subset posture task indices and costs must have the same size")
        super().__init__(cost=costs, gain=1.0, lm_damping=0.0)
        self.model = model
        self.target_q = np.asarray(target_q, dtype=float).reshape(model.nq).copy()
        self.v_indices = v_indices
        self.wrap = bool(wrap)
        self._jacobian = np.eye(self.model.nv, dtype=float)[self.v_indices]

    def compute_error(self, configuration: mink.Configuration) -> Array:
        qvel = np.zeros((self.model.nv,), dtype=float)
        mujoco.mj_differentiatePos(
            self.model,
            qvel,
            1.0,
            self.target_q,
            np.asarray(configuration.q, dtype=float),
        )
        error = qvel[self.v_indices]
        return (error + np.pi) % (2.0 * np.pi) - np.pi if self.wrap else error

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        del configuration
        return self._jacobian

    def compute_qp_objective(self, configuration: mink.Configuration) -> Objective:
        error = self.compute_error(configuration)
        jacobian = self.compute_jacobian(configuration)
        weighted_error = self.cost * (-self.gain * error)
        weighted_jacobian = self.cost[:, None] * jacobian
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            H = weighted_jacobian.T @ weighted_jacobian
            c = -weighted_error @ weighted_jacobian
        return Objective(np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0))


class _LinearVelocityMinkTask(MinkTask):
    def __init__(self, model: mujoco.MjModel, *, v_indices: Array, target_delta: Array, costs: Array) -> None:
        v_indices = np.asarray(v_indices, dtype=int).reshape(-1)
        target_delta = np.asarray(target_delta, dtype=float).reshape(-1)
        costs = np.asarray(costs, dtype=float).reshape(-1)
        if v_indices.size != target_delta.size or v_indices.size != costs.size:
            raise ValueError("Linear velocity task indices, target, and costs must have the same size")
        if np.any(v_indices < 0) or np.any(v_indices >= model.nv):
            raise ValueError("Linear velocity task index outside MuJoCo velocity range")
        if not np.all(np.isfinite(target_delta)) or not np.all(np.isfinite(costs)):
            raise ValueError("Linear velocity task target and costs must be finite")
        if np.any(costs <= 0.0):
            raise ValueError("Linear velocity task costs must be positive")
        super().__init__(cost=costs, gain=1.0, lm_damping=0.0)
        self.model = model
        self.v_indices = v_indices
        self.target_delta = target_delta
        self._jacobian = np.zeros((v_indices.size, model.nv), dtype=float)
        self._jacobian[np.arange(v_indices.size), v_indices] = 1.0

    def compute_error(self, configuration: mink.Configuration) -> Array:
        del configuration
        return -self.target_delta

    def compute_jacobian(self, configuration: mink.Configuration) -> Array:
        del configuration
        return self._jacobian

    def compute_qp_objective(self, configuration: mink.Configuration) -> Objective:
        error = self.compute_error(configuration)
        jacobian = self.compute_jacobian(configuration)
        weighted_error = self.cost * (-self.gain * error)
        weighted_jacobian = self.cost[:, None] * jacobian
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            H = weighted_jacobian.T @ weighted_jacobian
            c = -weighted_error @ weighted_jacobian
        return Objective(np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0))


def nonlinear_feasibility_tolerance(limit, default):
    """An unset tolerance inherits the same solve-wide physical collision residual."""
    tolerance = getattr(limit, "nonlinear_feasibility_tolerance", None)
    return max(0., float(default if tolerance is None else tolerance))

class MujocoMinkStage12Solver:
    def __init__(self, pin_model, urdf_path: str, mjcf_path: str | None = None) -> None:
        if "daqp" not in qpsolvers.available_solvers:
            raise RuntimeError("stage12 MuJoCo/mink backend requires qpsolvers solver 'daqp'")

        urdf = Path(urdf_path).resolve()
        if mjcf_path is None:
            mjcf = urdf.with_name(f"{urdf.stem}_mujoco.xml")
        else:
            mjcf = Path(mjcf_path).resolve()
        if not mjcf.exists():
            raise FileNotFoundError(f"stage12 MuJoCo model not found: {mjcf}")

        self.pin_model = pin_model
        self.model = mujoco.MjModel.from_xml_path(str(mjcf))
        validate_stage12_mujoco_model(urdf, self.model)
        self.configuration = mink.Configuration(self.model)
        self.dt = 1.0
        self.use_world_position_tasks = False

        self.pin_q_to_mj_q = np.full((pin_model.nq,), -1, dtype=int)
        self.pin_v_to_mj_v = np.full((pin_model.nv,), -1, dtype=int)
        self.mj_q_to_pin_q = np.full((self.model.nq,), -1, dtype=int)
        self.mj_v_to_pin_v = np.full((self.model.nv,), -1, dtype=int)
        self.mj_v_to_q = np.full((self.model.nv,), -1, dtype=int)
        self._build_joint_maps()

    def _build_joint_maps(self) -> None:
        self.pin_q_to_mj_q[:3] = np.arange(3)
        self.pin_q_to_mj_q[3:7] = np.asarray([4, 5, 6, 3], dtype=int)
        self.mj_q_to_pin_q[:3] = np.arange(3)
        self.mj_q_to_pin_q[3:7] = np.asarray([6, 3, 4, 5], dtype=int)
        self.pin_v_to_mj_v[:6] = np.arange(6)
        self.mj_v_to_pin_v[:6] = np.arange(6)
        self.mj_v_to_q[:3] = np.arange(3)
        self.mj_v_to_q[3:6] = -1

        for mj_jid in range(self.model.njnt):
            qadr = int(self.model.jnt_qposadr[mj_jid])
            dadr = int(self.model.jnt_dofadr[mj_jid])
            jtype = int(self.model.jnt_type[mj_jid])
            if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                self.mj_v_to_q[dadr] = qadr

        for pin_jid in range(1, self.pin_model.njoints):
            joint = self.pin_model.joints[pin_jid]
            pin_q = int(joint.idx_q)
            pin_v = int(joint.idx_v)
            if pin_q < 7 or int(joint.nq) != 1 or int(joint.nv) != 1:
                continue
            name = str(self.pin_model.names[pin_jid])
            try:
                mj_joint = self.model.joint(name)
            except KeyError as exc:
                raise KeyError(f"MuJoCo model is missing joint '{name}'") from exc
            mj_q = int(self.model.jnt_qposadr[mj_joint.id])
            mj_v = int(self.model.jnt_dofadr[mj_joint.id])
            self.pin_q_to_mj_q[pin_q] = mj_q
            self.pin_v_to_mj_v[pin_v] = mj_v
            self.mj_q_to_pin_q[mj_q] = pin_q
            self.mj_v_to_pin_v[mj_v] = pin_v

        missing_q = np.flatnonzero(self.pin_q_to_mj_q < 0)
        missing_v = np.flatnonzero(self.pin_v_to_mj_v < 0)
        if missing_q.size or missing_v.size:
            raise RuntimeError(
                f"incomplete Pinocchio <-> MuJoCo map: missing q={missing_q.tolist()} v={missing_v.tolist()}"
            )


    def pin_to_mj_q(self, q_pin_raw: Array) -> Array:
        q_pin = np.asarray(q_pin_raw, dtype=float)
        q_mj = np.zeros((self.model.nq,), dtype=float)
        q_mj[0:3] = q_pin[0:3]
        q_mj[3:7] = np.asarray([q_pin[6], q_pin[3], q_pin[4], q_pin[5]], dtype=float)
        for pin_q, mj_q in enumerate(self.pin_q_to_mj_q):
            if pin_q < 7:
                continue
            q_mj[int(mj_q)] = q_pin[pin_q]
        return q_mj

    def mj_to_pin_q(self, q_mj_raw: Array, q_template: Array | None = None) -> Array:
        q_mj = np.asarray(q_mj_raw, dtype=float)
        q_pin = (
            np.zeros((self.pin_model.nq,), dtype=float)
            if q_template is None
            else np.asarray(q_template, dtype=float).copy()
        )
        q_pin[0:3] = q_mj[0:3]
        q_pin[3:7] = np.asarray([q_mj[4], q_mj[5], q_mj[6], q_mj[3]], dtype=float)
        for mj_q, pin_q in enumerate(self.mj_q_to_pin_q):
            if pin_q < 7:
                continue
            q_pin[int(pin_q)] = q_mj[mj_q]
        return q_pin

    def _pin_bounds_to_mj(self, q_lower: Array | None, q_upper: Array | None) -> tuple[Array, Array]:
        lo_mj = np.full((self.model.nq,), -np.inf, dtype=float)
        hi_mj = np.full((self.model.nq,), np.inf, dtype=float)
        if q_lower is None or q_upper is None:
            return lo_mj, hi_mj
        q_lower = np.asarray(q_lower, dtype=float)
        q_upper = np.asarray(q_upper, dtype=float)
        lo_mj[:3] = q_lower[:3]
        hi_mj[:3] = q_upper[:3]
        for pin_q, mj_q in enumerate(self.pin_q_to_mj_q):
            if pin_q < 7:
                continue
            lo_mj[int(mj_q)] = q_lower[pin_q]
            hi_mj[int(mj_q)] = q_upper[pin_q]
        return lo_mj, hi_mj

    def _frame_spec(self, frame_id: int) -> tuple[str, str, int, Array, Array]:
        frame_name = str(self.pin_model.frames[int(frame_id)].name)
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, frame_name)
        if body_id >= 0:
            return frame_name, "body", int(body_id), np.zeros(3), np.asarray([1.0, 0.0, 0.0, 0.0])
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, frame_name)
        if site_id >= 0:
            return (
                frame_name,
                "site",
                int(self.model.site_bodyid[site_id]),
                np.asarray(self.model.site_pos[site_id], dtype=float).copy(),
                np.asarray(self.model.site_quat[site_id], dtype=float).copy(),
            )
        raise KeyError(f"MuJoCo stage12 model has no body/site for frame '{frame_name}'")

    def _body_local_point(self, frame_id: int, local_offset: Array | None) -> tuple[int, Array]:
        frame_name, frame_type, body_id, frame_pos, frame_quat = self._frame_spec(frame_id)
        del frame_name, frame_type
        offset = np.zeros(3, dtype=float) if local_offset is None else np.asarray(local_offset, dtype=float).reshape(3)
        return int(body_id), np.asarray(frame_pos, dtype=float).reshape(3) + _quat_wxyz_to_matrix(frame_quat) @ offset

    def frame_points_world(
        self,
        q_pin: Array,
        frame_id: int,
        local_offsets: Sequence[Array],
    ) -> Array:
        body_ids = []
        body_points = []
        for local_offset in local_offsets:
            body_id, body_point = self._body_local_point(frame_id, local_offset)
            body_ids.append(int(body_id))
            body_points.append(np.asarray(body_point, dtype=float).reshape(3))
        self.configuration.update(self.pin_to_mj_q(q_pin))
        xpos = np.asarray(
            self.configuration.data.xpos[np.asarray(body_ids, dtype=int)],
            dtype=float,
        ).reshape(-1, 3)
        xmat = np.asarray(
            self.configuration.data.xmat[np.asarray(body_ids, dtype=int)],
            dtype=float,
        ).reshape(-1, 3, 3)
        return xpos + np.einsum(
            "nij,nj->ni",
            xmat,
            np.asarray(body_points, dtype=float).reshape(-1, 3),
        )

    def frame_yaw_world(
        self,
        q_pin: Array,
        frame_id: int,
    ) -> float:
        body_id, _, frame_rotation = self._body_local_point_and_rotation(
            frame_id,
            None,
        )
        self.configuration.update(self.pin_to_mj_q(q_pin))
        body_rotation = np.asarray(
            self.configuration.data.xmat[int(body_id)],
            dtype=float,
        ).reshape(3, 3)
        world_rotation = body_rotation @ frame_rotation
        return _FramePlanarTask._yaw(world_rotation)

    def make_frame_point_xy_constraint(
        self,
        *,
        frame_id: int,
        local_offset: Array,
        target_xy: Array,
    ) -> MinkTask:
        body_id, body_point = self._body_local_point(
            frame_id,
            local_offset,
        )
        return _PointXYTask(
            self.model,
            body_id=body_id,
            local_point=body_point,
            target_xy=target_xy,
        )

    def make_frame_planar_constraint(
        self,
        *,
        frame_id: int,
        local_offset: Array,
        target_xy: Array,
        target_yaw: float,
    ) -> MinkTask:
        (
            body_id,
            body_point,
            frame_rotation,
        ) = self._body_local_point_and_rotation(
            frame_id,
            local_offset,
        )
        return _FramePlanarTask(
            self.model,
            body_id=body_id,
            local_point=body_point,
            frame_local_rotation=frame_rotation,
            target_xy=target_xy,
            target_yaw=target_yaw,
        )

    def _body_local_point_and_rotation(
        self,
        frame_id: int,
        local_offset: Array | None,
    ) -> tuple[int, Array, Array]:
        frame_name, frame_type, body_id, frame_pos, frame_quat = self._frame_spec(
            frame_id
        )
        del frame_name, frame_type
        frame_rotation = _quat_wxyz_to_matrix(frame_quat)
        offset = (
            np.zeros(3, dtype=float)
            if local_offset is None
            else np.asarray(local_offset, dtype=float).reshape(3)
        )
        return (
            int(body_id),
            np.asarray(frame_pos, dtype=float).reshape(3)
            + frame_rotation @ offset,
            frame_rotation,
        )

    def _target_se3(self, translation: Array) -> mink.SE3:
        return mink.SE3.from_rotation_and_translation(
            mink.SO3.identity(),
            np.asarray(translation, dtype=float).reshape(3),
        )

    def _frame_task(self, frame_name: str, frame_type: str, target: Array, cost: float) -> mink.FrameTask:
        task = mink.FrameTask(
            frame_name=frame_name,
            frame_type=frame_type,
            position_cost=float(cost),
            orientation_cost=0.0,
            lm_damping=1.0,
        )
        task.set_target(self._target_se3(target))
        return task


    def _convert_tasks(
        self,
        tasks: Sequence[object],
        q_mj: Array,
    ) -> list[MinkTask]:
        out: list[MinkTask] = []
        for task in tasks:
            if isinstance(task, MinkTask):
                out.append(task)
            elif isinstance(task, FramePositionTask):
                if task.weight <= 0.0:
                    continue
                if task.blocked_v_indices is None and not self.use_world_position_tasks:
                    frame_name, frame_type, _, _, _ = self._frame_spec(task.frame_id)
                    out.append(self._frame_task(frame_name, frame_type, task.target, np.sqrt(2.0 * float(task.weight))))
                else:
                    body_id, local_point = self._body_local_point(task.frame_id, None)
                    out.append(
                        _PointTask(
                            self.model,
                            body_id=body_id,
                            local_point=local_point,
                            target=task.target,
                            cost=np.sqrt(2.0 * float(task.weight)),
                            blocked_v_indices=None if task.blocked_v_indices is None else self.pin_v_to_mj_v[np.asarray(task.blocked_v_indices, dtype=int).reshape(-1)],
                            lm_damping=1.0,
                        )
                    )
            elif isinstance(task, FramePointTask):
                if task.weight <= 0.0:
                    continue
                body_id, local_point = self._body_local_point(task.frame_id, task.local_offset)
                out.append(
                    _PointTask(
                        self.model,
                        body_id=body_id,
                        local_point=local_point,
                        target=task.target,
                        cost=np.sqrt(2.0 * float(task.weight)),
                        blocked_v_indices=(None if task.blocked_v_indices is None else self.pin_v_to_mj_v[np.asarray(task.blocked_v_indices, dtype=int).reshape(-1)]),
                    )
                )
            elif isinstance(task, FrameHeightTask):
                if task.weight <= 0.0:
                    continue
                body_id, local_point = self._body_local_point(task.frame_id, task.local_offset)
                out.append(
                    _HeightTask(
                        self.model,
                        body_id=body_id,
                        local_point=local_point,
                        target_z=float(task.target_z),
                        cost=np.sqrt(2.0 * float(task.weight)),
                        minimum=bool(task.minimum),
                        blocked_v_indices=(None if task.blocked_v_indices is None else self.pin_v_to_mj_v[np.asarray(task.blocked_v_indices, dtype=int).reshape(-1)]),
                    )
                )
            elif isinstance(task, FrameRelativePointTask):
                if task.weight <= 0.0:
                    continue
                body_id, local_point = self._body_local_point(
                    task.frame_id,
                    task.local_offset,
                )
                (
                    reference_body_id,
                    reference_local_point,
                    reference_local_rotation,
                ) = self._body_local_point_and_rotation(
                    task.reference_frame_id,
                    task.reference_local_offset,
                )
                out.append(
                    _RelativePointTask(
                        self.model,
                        body_id=body_id,
                        reference_body_id=reference_body_id,
                        local_point=local_point,
                        reference_local_point=reference_local_point,
                        reference_local_rotation=reference_local_rotation,
                        target_local=task.target_local,
                        cost=np.sqrt(2.0 * float(task.weight)),
                    )
                )
            elif isinstance(task, FrameRelativeAxisTask):
                if task.weight <= 0.0:
                    continue
                body_id, _, body_local_rotation = self._body_local_point_and_rotation(task.frame_id, None)
                reference_body_id, _, reference_local_rotation = self._body_local_point_and_rotation(task.reference_frame_id, None)
                out.append(_RelativeAxisTask(self.model, body_id=body_id, body_local_rotation=body_local_rotation, reference_body_id=reference_body_id, reference_local_rotation=reference_local_rotation, local_axis=task.local_axis, target_axis_local=task.target_axis_local, cost=np.sqrt(float(task.weight)), blocked_v_indices=(None if task.blocked_v_indices is None else self.pin_v_to_mj_v[np.asarray(task.blocked_v_indices, dtype=int).reshape(-1)]), antipodal_axis_local=task.antipodal_axis_local))
            elif isinstance(task, FrameAxisLineTask):
                if task.weight <= 0.0:
                    continue
                frame_name, frame_type, _, _, _ = self._frame_spec(task.frame_id)
                out.append(
                    _AxisLineTask(
                        self.model,
                        frame_name=frame_name,
                        frame_type=frame_type,
                        local_axis=task.local_axis,
                        target_axis=task.target_axis,
                        cost=np.sqrt(float(task.weight)),
                        blocked_v_indices=(None if task.blocked_v_indices is None else self.pin_v_to_mj_v[np.asarray(task.blocked_v_indices, dtype=int).reshape(-1)]),
                    )
                )
            elif isinstance(task, FrameAxisTask):
                if task.weight <= 0.0:
                    continue
                frame_name, frame_type, _, _, _ = self._frame_spec(task.frame_id)
                out.append(
                    _AxisTask(
                        self.model,
                        frame_name=frame_name,
                        frame_type=frame_type,
                        local_axis=task.local_axis,
                        target_axis=task.target_axis,
                        cost=np.sqrt(float(task.weight)),
                        blocked_v_indices=(None if task.blocked_v_indices is None else self.pin_v_to_mj_v[np.asarray(task.blocked_v_indices, dtype=int).reshape(-1)]),
                        antipodal_axis=task.antipodal_axis,
                    )
                )
            elif isinstance(task, FrameBendBranchTask):
                if task.weight <= 0.0:
                    continue
                shoulder_body_id, shoulder_local_point = self._body_local_point(task.shoulder_frame_id, None)
                elbow_body_id, elbow_local_point = self._body_local_point(task.elbow_frame_id, None)
                endpoint_body_id, endpoint_local_point = self._body_local_point(task.endpoint_frame_id, None)
                out.append(_BendBranchTask(self.model, shoulder_body_id=shoulder_body_id, shoulder_local_point=shoulder_local_point, elbow_body_id=elbow_body_id, elbow_local_point=elbow_local_point, endpoint_body_id=endpoint_body_id, endpoint_local_point=endpoint_local_point, target_leg_axis=task.target_leg_axis, target_bend_direction=task.target_bend_direction, cost=np.sqrt(float(task.weight)), blocked_v_indices=(None if task.blocked_v_indices is None else self.pin_v_to_mj_v[np.asarray(task.blocked_v_indices, dtype=int).reshape(-1)]), branch_only=bool(task.branch_only), elbow_bend_axis=None if task.bend_local_axis is None else _quat_wxyz_to_matrix(self._frame_spec(task.elbow_frame_id)[4]) @ np.asarray(task.bend_local_axis, dtype=float)))
            elif isinstance(task, FrameBendDirectionTask):
                if task.weight <= 0.0:
                    continue
                shoulder_body_id, shoulder_local_point = self._body_local_point(task.shoulder_frame_id, None)
                elbow_body_id, elbow_local_point = self._body_local_point(task.elbow_frame_id, None)
                endpoint_body_id, endpoint_local_point = self._body_local_point(task.endpoint_frame_id, None)
                out.append(_BendDirectionTask(self.model, shoulder_body_id=shoulder_body_id, shoulder_local_point=shoulder_local_point, elbow_body_id=elbow_body_id, elbow_local_point=elbow_local_point, endpoint_body_id=endpoint_body_id, endpoint_local_point=endpoint_local_point, target_direction=task.target_direction, cost=np.sqrt(float(task.weight)), blocked_v_indices=(None if task.blocked_v_indices is None else self.pin_v_to_mj_v[np.asarray(task.blocked_v_indices, dtype=int).reshape(-1)]), antipodal_axis=task.antipodal_axis))
            elif isinstance(task, JointPostureTask):
                q_idx = np.asarray(task.q_indices, dtype=int).reshape(-1)
                if q_idx.size == 0:
                    continue
                weights = np.asarray(task.weights, dtype=float).reshape(-1)
                if weights.size == 1:
                    weights = np.full((q_idx.size,), float(weights[0]), dtype=float)
                active = weights > 0.0
                if not np.any(active):
                    continue
                q_idx = q_idx[active]
                weights = weights[active]
                target_pin = self.mj_to_pin_q(q_mj)
                target_vals = np.asarray(task.target, dtype=float).reshape(-1)[active]
                target_pin[q_idx] = target_vals
                target_mj = self.pin_to_mj_q(target_pin)
                v_ids = []
                costs = []
                for pin_q, w in zip(q_idx, weights):
                    pin_v = -1
                    if int(pin_q) < len(task.q_to_v):
                        pin_v = int(np.asarray(task.q_to_v, dtype=int)[int(pin_q)])
                    if pin_v < 0:
                        continue
                    mj_v = int(self.pin_v_to_mj_v[pin_v])
                    v_ids.append(mj_v)
                    costs.append(float(np.sqrt(2.0 * w)))
                if v_ids:
                    out.append(
                        _SubsetPostureTask(
                            self.model,
                            target_q=target_mj,
                            v_indices=np.asarray(v_ids, dtype=int),
                            costs=np.asarray(costs, dtype=float),
                            wrap=bool(getattr(task, "wrap", False)),
                        )
                    )
            elif isinstance(task, JointCouplingTask):
                if task.weight <= 0.0:
                    continue
                src_pin_q = int(task.source_q_idx)
                tgt_pin_q = int(task.target_q_idx)
                if src_pin_q < 0 or tgt_pin_q < 0:
                    continue
                src_pin_v = int(np.asarray(task.q_to_v, dtype=int)[src_pin_q])
                tgt_pin_v = int(np.asarray(task.q_to_v, dtype=int)[tgt_pin_q])
                if src_pin_v < 0 or tgt_pin_v < 0:
                    continue
                out.append(
                    _JointCouplingMinkTask(
                        self.model,
                        source_q=int(self.pin_q_to_mj_q[src_pin_q]),
                        target_q=int(self.pin_q_to_mj_q[tgt_pin_q]),
                        source_v=int(self.pin_v_to_mj_v[src_pin_v]),
                        target_v=int(self.pin_v_to_mj_v[tgt_pin_v]),
                        multiplier=float(task.multiplier),
                        offset=float(task.offset),
                        cost=np.sqrt(2.0 * float(task.weight)),
                    )
                )
            elif isinstance(task, LinearVelocityTask):
                pin_v_idx = np.asarray(task.v_indices, dtype=int).reshape(-1)
                if pin_v_idx.size == 0:
                    continue
                weights = np.asarray(task.weights, dtype=float).reshape(-1)
                target = np.asarray(task.target_delta, dtype=float).reshape(-1)
                if weights.size == 1:
                    weights = np.full((pin_v_idx.size,), float(weights[0]), dtype=float)
                if target.size == 1:
                    target = np.full((pin_v_idx.size,), float(target[0]), dtype=float)
                if weights.size != pin_v_idx.size or target.size != pin_v_idx.size:
                    raise ValueError("LinearVelocityTask weights and target_delta must match v_indices")
                active = weights > 0.0
                if not np.any(active):
                    continue
                pin_v_idx = pin_v_idx[active]
                weights = weights[active]
                target = target[active]
                mj_v_idx = np.asarray([int(self.pin_v_to_mj_v[int(v)]) for v in pin_v_idx], dtype=int)
                valid = mj_v_idx >= 0
                if not np.any(valid):
                    continue
                out.append(
                    _LinearVelocityMinkTask(
                        self.model,
                        v_indices=mj_v_idx[valid],
                        target_delta=target[valid],
                        costs=np.sqrt(2.0 * weights[valid]),
                    )
                )
            else:
                raise TypeError(f"Unsupported stage12 task type for mink backend: {type(task).__name__}")
        return out

    def _weighted_cost(self, tasks: Sequence[MinkTask]) -> float:
        total = 0.0
        for task in tasks:
            err = np.asarray(task.compute_error(self.configuration), dtype=float).reshape(-1)
            cost = np.asarray(task.cost, dtype=float).reshape(-1)
            if cost.size == 1:
                cost = np.full_like(err, float(cost[0]))
            total += 0.5 * float(np.dot(cost * err, cost * err))
        return float(total)

    def solve(
        self,
        q_seed: Array,
        tasks: Sequence[object],
        *,
        active_v_indices: Iterable[int] | None = None,
        q_lower: Array | None = None,
        q_upper: Array | None = None,
        max_iters: int | None = 10,
        damping: float = 5e-1,
        max_step=0.10,
        ftol: float = 1e-6,
        solver: str = "daqp",
        extra_limits: Sequence[Limit] | None = None,
        feasibility_limits: Sequence[Limit] | None = None,
        termination_feasibility_limits: Sequence[Limit] | None = None,
        feasibility_tolerance: float = 0.0,
        equality_constraints: Sequence[MinkTask] | None = None,
        equality_tolerance: float = 0.0,
        configuration_manifolds: Sequence[object] | None = None,
        nonlinear_collision_step_resolution: float = 1e-8,
        reuse_converted_tasks: bool = False,
        require_cost_decrease: bool = False,
        trial_configuration_retraction=None,
        project_initial_configuration: bool = True,
    ) -> MinkIKResult:
        if solver != "daqp":
            raise RuntimeError("stage12 MuJoCo/mink backend is configured to use daqp only")
        if "daqp" not in qpsolvers.available_solvers:
            raise RuntimeError("stage12 MuJoCo/mink backend requires qpsolvers solver 'daqp'")

        q_template = np.asarray(q_seed, dtype=float).reshape(self.pin_model.nq).copy()
        if not np.all(np.isfinite(q_template)):
            raise ValueError("Stage12 seed configuration must be finite")
        q_mj = self.pin_to_mj_q(q_template)
        q_lower_mj, q_upper_mj = self._pin_bounds_to_mj(q_lower, q_upper)
        bounded = np.isfinite(q_lower_mj) | np.isfinite(q_upper_mj)
        q_mj[bounded] = np.minimum(np.maximum(q_mj[bounded], q_lower_mj[bounded]), q_upper_mj[bounded])

        if active_v_indices is None:
            active_pin_v = np.arange(self.pin_model.nv, dtype=int)
        else:
            active_pin_v = np.asarray(list(active_v_indices), dtype=int).reshape(-1)
        active_mj_v = np.asarray([self.pin_v_to_mj_v[int(v)] for v in active_pin_v], dtype=int)
        if np.unique(active_mj_v).size != active_mj_v.size:
            raise ValueError("active_v_indices contains duplicate velocity coordinates")
        active_velocity_mask = np.zeros((self.model.nv,), dtype=bool)
        active_velocity_mask[active_mj_v] = True
        manifolds = tuple(configuration_manifolds or ())
        for manifold in manifolds:
            project_configuration = getattr(manifold, "project_configuration", None)
            project_velocity = getattr(manifold, "project_velocity", None)
            if not callable(project_configuration) or not callable(project_velocity):
                raise TypeError("Configuration manifolds must project both configurations and tangent velocities")
            validate_active = getattr(manifold, "validate_active_velocity_indices", None)
            if callable(validate_active):
                validate_active(active_mj_v)
            q_mj = np.asarray(project_configuration(q_mj), dtype=float).reshape(self.model.nq)
        if np.any(q_mj[bounded] < q_lower_mj[bounded]) or np.any(q_mj[bounded] > q_upper_mj[bounded]):
            raise ValueError("Configuration manifold projection violates a joint position bound")

        accepted_state_tasks = tuple(task for task in tasks if bool(getattr(task, "is_accepted_state_material_soft_task", False)))
        for task in accepted_state_tasks:
            provider = getattr(task, "provider", None)
            if any(limit is provider for values in (extra_limits, feasibility_limits, termination_feasibility_limits) for limit in tuple(values or ())):
                raise RuntimeError("Material-soft geometry provider entered a hard-limit path")
            same_provider_tasks = tuple(other for other in tasks if other is not task and getattr(other, "collision", None) is provider)
            if any(not isinstance(other, MujocoGeomObjectCollisionTask) or getattr(other, "surface_broadphase", None) is None for other in same_provider_tasks):
                raise RuntimeError("Material-soft solve contains a non-partitioned same-provider collision task")
            task.partition_legacy_tasks(same_provider_tasks)
            task.begin_solve(active_mj_v)

        def _admissible_velocity(velocity_raw: Array) -> Array:
            velocity = np.asarray(velocity_raw, dtype=float).reshape(self.model.nv).copy()
            velocity[~active_velocity_mask] = 0.0
            for manifold in manifolds:
                velocity = np.asarray(manifold.project_velocity(velocity), dtype=float).reshape(self.model.nv)
            if np.any(velocity[~active_velocity_mask] != 0.0):
                raise RuntimeError("Configuration manifold changed an inactive velocity")
            return velocity

        def _active_projection(q_reference_raw: Array, q_projected_raw: Array) -> Array:
            q_reference = np.asarray(q_reference_raw, dtype=float).reshape(self.model.nq)
            q_projected = np.asarray(q_projected_raw, dtype=float).reshape(self.model.nq)
            projection_velocity = np.empty((self.model.nv,), dtype=float)
            mujoco.mj_differentiatePos(self.model, projection_velocity, 1.0, q_reference, q_projected)
            projection_velocity = _admissible_velocity(projection_velocity)
            active_projection = q_reference.copy()
            mujoco.mj_integratePos(self.model, active_projection, projection_velocity, 1.0)
            for joint_id in range(int(self.model.njnt)):
                joint_type, q_address, v_address = int(self.model.jnt_type[joint_id]), int(self.model.jnt_qposadr[joint_id]), int(self.model.jnt_dofadr[joint_id])
                if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
                    if not np.any(active_velocity_mask[v_address:v_address + 3]):
                        active_projection[q_address:q_address + 3] = q_reference[q_address:q_address + 3]
                    if not np.any(active_velocity_mask[v_address + 3:v_address + 6]):
                        active_projection[q_address + 3:q_address + 7] = q_reference[q_address + 3:q_address + 7]
                elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
                    if not np.any(active_velocity_mask[v_address:v_address + 3]):
                        active_projection[q_address:q_address + 4] = q_reference[q_address:q_address + 4]
                elif not active_velocity_mask[v_address]:
                    active_projection[q_address] = q_reference[q_address]
            for manifold in manifolds:
                active_projection = np.asarray(manifold.project_configuration(active_projection), dtype=float).reshape(self.model.nq)
            return active_projection

        if np.isscalar(max_step):
            max_step_active = np.full((active_mj_v.size,), float(max_step), dtype=float)
        else:
            max_step_active = np.asarray(max_step, dtype=float).reshape(-1)
            if max_step_active.size != active_mj_v.size:
                raise ValueError("max_step vector must match active_v_indices")
        history: list[dict] = []
        message = ""
        success = True
        cost = np.inf
        strict_limits = tuple(feasibility_limits or ())
        first_feasible_step = any(getattr(limit, "use_first_verified_feasible_backtracking", False) for limit in strict_limits)
        strict_limit_row_counts: tuple[int, ...] = ()
        strict_limit_dependency_matrices: tuple[Array | None, ...] = ()
        strict_limit_dependencies_static: tuple[bool, ...] = ()
        termination_limits = tuple(termination_feasibility_limits or ())
        if termination_limits: termination_limits += tuple(limit for limit in strict_limits if not any(limit is existing for existing in termination_limits))
        if max_iters is None and not termination_limits:
            raise ValueError("Unbounded Phase-I requires explicit termination feasibility limits")
        feasibility_tolerance = max(0.0, float(feasibility_tolerance))
        nonlinear_collision_step_resolution = float(nonlinear_collision_step_resolution)
        if not np.isfinite(nonlinear_collision_step_resolution) or nonlinear_collision_step_resolution <= 0.0:
            raise ValueError("nonlinear_collision_step_resolution must be finite and positive")
        strict_velocity_indices = np.zeros((0,), dtype=int)
        if strict_limits:
            certified_indices: list[Array] = []
            for limit in strict_limits:
                indices = getattr(
                    limit,
                    "configuration_velocity_indices",
                    None,
                )
                if indices is None:
                    certified_indices = [
                        np.arange(self.model.nv, dtype=int)
                    ]
                    break
                indices = np.asarray(indices, dtype=int).reshape(-1)
                if np.any((indices < 0) | (indices >= int(self.model.nv))):
                    raise IndexError(
                        "Strict collision limit contains an invalid "
                        "configuration velocity index"
                    )
                certified_indices.append(indices)
            if certified_indices:
                strict_velocity_indices = np.unique(
                    np.concatenate(certified_indices)
                )
        equality_velocity_indices = np.zeros((0,), dtype=int)
        if equality_constraints:
            certified_indices = []
            for constraint in equality_constraints:
                indices = getattr(
                    constraint,
                    "configuration_velocity_indices",
                    None,
                )
                if indices is None:
                    certified_indices = [
                        np.arange(self.model.nv, dtype=int)
                    ]
                    break
                indices = np.asarray(indices, dtype=int).reshape(-1)
                if np.any(
                    (indices < 0)
                    | (indices >= int(self.model.nv))
                ):
                    raise IndexError(
                        "Equality constraint contains an invalid "
                        "configuration velocity index"
                    )
                certified_indices.append(indices)
            if certified_indices:
                equality_velocity_indices = np.unique(
                    np.concatenate(certified_indices)
                )
        nonlinear_sensitive_velocity_indices = np.unique(
            np.concatenate(
                (
                    strict_velocity_indices,
                    equality_velocity_indices,
                )
            )
        )
        strict_configuration_projectors = tuple((limit, projector) for limit in strict_limits if (project_initial_configuration or not bool(getattr(limit, "allow_initial_infeasibility", False))) and callable(projector := getattr(limit, "project_nonlinear_feasible_configuration", None)))
        for limit in strict_limits:
            begin_nonlinear_solve = getattr(limit, "begin_nonlinear_solve", None)
            if callable(begin_nonlinear_solve):
                begin_nonlinear_solve()

        def _limit_margin_state(
            q_eval: Array,
            limits: Sequence[Limit] = strict_limits,
        ) -> tuple[Array, Array, Array]:
            self.configuration.update(np.asarray(q_eval, dtype=float))
            values = []
            initially_recoverable = []
            tolerances = []
            for limit in limits:
                margin_fn = getattr(
                    limit,
                    "nonlinear_feasibility_margins",
                    limit.margins,
                )
                margins = np.asarray(
                    margin_fn(self.configuration),
                    dtype=float,
                )
                values.append(margins)
                initially_recoverable.append(np.full(margins.shape, bool(getattr(limit, "allow_initial_infeasibility", False)), dtype=bool))
                limit_tolerance = getattr(limit, "nonlinear_feasibility_tolerance", None)
                tolerances.append(np.full(margins.shape, max(0.0, float(feasibility_tolerance if limit_tolerance is None else limit_tolerance)), dtype=float))
            return (np.concatenate(values), np.concatenate(initially_recoverable), np.concatenate(tolerances)) if values else (np.zeros((0,), dtype=float), np.zeros((0,), dtype=bool), np.zeros((0,), dtype=float))

        def _limit_margins(q_eval: Array) -> Array:
            return _limit_margin_state(q_eval)[0]

        def _register_nonlinear_trial_violations(q_eval: Array, required_margins: Array) -> bool:
            self.configuration.update(np.asarray(q_eval, dtype=float))
            required = np.asarray(required_margins, dtype=float).reshape(-1)
            added = False
            row_offset = 0
            for limit, row_count in zip(strict_limits, strict_limit_row_counts):
                register = getattr(limit, "register_nonlinear_trial_violations", None)
                if callable(register):
                    added = bool(register(self.configuration, required[row_offset:row_offset + row_count])) or added
                row_offset += row_count
            if row_offset != required.size:
                raise ValueError("Strict collision margin count changed while registering nonlinear trial constraints")
            return added

        def _selected_limit_margins(q_eval: Array, selected_rows: Array, baseline_margins: Array, required_margins: Array) -> Array:
            selected = np.asarray(selected_rows, dtype=int).reshape(-1)
            output = np.asarray(baseline_margins, dtype=float).copy()
            required = np.asarray(required_margins, dtype=float).reshape(-1)
            if required.shape != output.shape:
                raise ValueError("Selected nonlinear margins and required margins must have the same shape")
            if not selected.size:
                return output
            self.configuration.update(np.asarray(q_eval, dtype=float))
            row_offset = 0
            for limit, row_count in zip(strict_limits, strict_limit_row_counts):
                selected_global = selected[(selected >= row_offset) & (selected < row_offset + row_count)]
                if selected_global.size:
                    selected_local = selected_global - row_offset
                    selected_bounds_fn = getattr(limit, "nonlinear_feasibility_selected_margins_for_bounds", None)
                    selected_fn = getattr(limit, "nonlinear_feasibility_selected_margins", None)
                    if callable(selected_bounds_fn):
                        selected_values = np.asarray(selected_bounds_fn(self.configuration, selected_local, required[selected_global]), dtype=float).reshape(-1)
                    elif callable(selected_fn):
                        selected_values = np.asarray(selected_fn(self.configuration, selected_local), dtype=float).reshape(-1)
                    else:
                        margin_fn = getattr(limit, "nonlinear_feasibility_margins", limit.margins)
                        selected_values = np.asarray(margin_fn(self.configuration), dtype=float).reshape(-1)[selected_local]
                    if selected_values.shape != selected_local.shape:
                        raise ValueError(f"{type(limit).__name__} selected collision margins changed row count")
                    output[selected_global] = selected_values
                row_offset += row_count
            if row_offset != output.size:
                raise ValueError("Strict collision margin count changed during selected nonlinear backtracking")
            return output

        def _margin_rows_affected_by_velocity(q_eval: Array, velocity_indices: Array) -> Array:
            velocity_indices = np.asarray(velocity_indices, dtype=int).reshape(-1)
            velocity_mask = np.zeros((self.model.nv,), dtype=bool)
            velocity_mask[velocity_indices] = True
            selected_rows = []
            row_offset = 0
            configuration_updated = False
            for limit_index, (limit, row_count) in enumerate(zip(strict_limits, strict_limit_row_counts)):
                if strict_limit_dependencies_static[limit_index]:
                    dependency_matrix = strict_limit_dependency_matrices[limit_index]
                    local_rows = np.arange(row_count, dtype=int) if dependency_matrix is None else np.flatnonzero(np.any(dependency_matrix[:, velocity_indices], axis=1))
                else:
                    if not configuration_updated:
                        self.configuration.update(np.asarray(q_eval, dtype=float))
                        configuration_updated = True
                    row_dependencies = getattr(limit, "nonlinear_feasibility_velocity_indices", None)
                    if callable(row_dependencies):
                        row_dependencies = row_dependencies(self.configuration)
                    if row_dependencies is None:
                        local_rows = np.arange(row_count, dtype=int)
                    else:
                        row_dependencies = tuple(row_dependencies)
                        if len(row_dependencies) != row_count:
                            raise ValueError(f"{type(limit).__name__} nonlinear margin dependencies do not match its margin rows")
                        local_rows = np.asarray([row for row, dependencies in enumerate(row_dependencies) if np.any(velocity_mask[np.asarray(dependencies, dtype=int).reshape(-1)])], dtype=int)
                selected_rows.extend((row_offset + local_rows).tolist())
                row_offset += row_count
            return np.asarray(selected_rows, dtype=int)

        def _violating_limit_velocity_indices(
            q_eval: Array,
            required: Array,
        ) -> Array:
            self.configuration.update(np.asarray(q_eval, dtype=float))
            required = np.asarray(required, dtype=float).reshape(-1)
            selected: list[Array] = []
            row_offset = 0
            for limit_index, limit in enumerate(strict_limits):
                margin_fn = getattr(
                    limit,
                    "nonlinear_feasibility_margins",
                    limit.margins,
                )
                margins = np.asarray(
                    margin_fn(self.configuration),
                    dtype=float,
                ).reshape(-1)
                row_required = required[row_offset:row_offset + margins.size]
                if row_required.size != margins.size:
                    raise ValueError(
                        "Strict collision margin count changed during nonlinear backtracking"
                    )
                violating_rows = np.flatnonzero(
                    margins
                    < row_required
                    - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                )
                dependency_matrix = strict_limit_dependency_matrices[limit_index] if strict_limit_dependencies_static[limit_index] else None
                row_dependencies = None if strict_limit_dependencies_static[limit_index] else getattr(limit, "nonlinear_feasibility_velocity_indices", None)
                if callable(row_dependencies):
                    row_dependencies = row_dependencies(self.configuration)
                if strict_limit_dependencies_static[limit_index] and dependency_matrix is not None:
                    if violating_rows.size:
                        selected.append(np.flatnonzero(np.any(dependency_matrix[violating_rows], axis=0)))
                elif row_dependencies is None:
                    dependencies = getattr(
                        limit,
                        "configuration_velocity_indices",
                        None,
                    )
                    dependencies = (
                        np.arange(self.model.nv, dtype=int)
                        if dependencies is None
                        else np.asarray(dependencies, dtype=int).reshape(-1)
                    )
                    if violating_rows.size:
                        selected.append(dependencies)
                else:
                    row_dependencies = tuple(row_dependencies)
                    if len(row_dependencies) != margins.size:
                        raise ValueError(
                            f"{type(limit).__name__} nonlinear margin dependencies "
                            "do not match its margin rows"
                        )
                    selected.extend(
                        np.asarray(row_dependencies[int(row)], dtype=int).reshape(-1)
                        for row in violating_rows
                    )
                row_offset += margins.size
            if row_offset != required.size:
                raise ValueError(
                    "Strict collision margin count changed during nonlinear backtracking"
                )
            if equality_velocity_indices.size:
                selected.append(equality_velocity_indices)
            if not selected:
                return np.zeros((0,), dtype=int)
            indices = np.unique(np.concatenate(selected))
            if np.any((indices < 0) | (indices >= int(self.model.nv))):
                raise IndexError(
                    "Strict collision margin contains an invalid velocity dependency"
                )
            return indices

        def _limits_feasible(q_eval: Array, limits: Sequence[Limit]) -> bool:
            margins, _, tolerances = _limit_margin_state(q_eval, limits)
            return bool(np.all(margins >= -(tolerances + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)))

        def _equality_error(q_eval: Array) -> float:
            self.configuration.update(np.asarray(q_eval, dtype=float))
            return float(
                max(
                    (
                        np.max(np.abs(np.asarray(
                            constraint.compute_error(self.configuration),
                            dtype=float,
                        )))
                        for constraint in (
                            equality_constraints or ()
                        )
                    ),
                    default=0.0,
                )
            )

        # The initial state and trial steps use the same joint retraction when supplied.
        def _project_nonlinear_feasible_configuration(q_eval: Array, required_margins: Array, required_equality_error: float) -> Array:
            q_projected = np.asarray(q_eval, dtype=float).copy()
            required = np.asarray(required_margins, dtype=float).reshape(-1)
            if trial_configuration_retraction is not None:
                return np.asarray(trial_configuration_retraction(q_projected, required, required_equality_error), dtype=float).reshape(self.model.nq)
            for _ in range(NONLINEAR_FEASIBILITY_PROJECTION_MAX_ITERS):
                q_before_projection = q_projected.copy()
                for limit, projector in strict_configuration_projectors:
                    self.configuration.update(q_projected)
                    if isinstance(limit, MujocoGeomSelfCollisionLimit):
                        owner_bounds = _StepLimit(self.model.nv, active_v=active_mj_v, max_step=max_step_active, mj_v_to_q=self.mj_v_to_q, q_lower=q_lower_mj, q_upper=q_upper_mj)
                        owner_limits = (owner_bounds,) + tuple(other for other in (extra_limits or ()) if not isinstance(other, MujocoGeomSelfCollisionLimit))
                        q_trial = projector(self.configuration, limits=owner_limits, constraints=equality_constraints)
                    else:
                        q_trial = projector(self.configuration)
                    q_trial[bounded] = np.minimum(np.maximum(q_trial[bounded], q_lower_mj[bounded]), q_upper_mj[bounded])
                    q_projected = _active_projection(q_projected, q_trial)
                projected_margins = _limit_margins(q_projected)
                if np.all(projected_margins >= required - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M) and (not equality_constraints or _equality_error(q_projected) <= required_equality_error + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
                    break
                if np.array_equal(q_projected, q_before_projection):
                    break
            self.configuration.update(q_projected)
            return q_projected

        if strict_limits:
            initial_margins, initial_recoverable, initial_tolerances = _limit_margin_state(q_mj)
            self.configuration.update(q_mj)
            strict_limit_row_counts = tuple(int(np.asarray(getattr(limit, "nonlinear_feasibility_margins", limit.margins)(self.configuration), dtype=float).size) for limit in strict_limits)
            if sum(strict_limit_row_counts) != initial_margins.size:
                raise ValueError("Strict collision margin count changed during solver initialization")
            dependency_matrices = []
            dependency_static = []
            for limit, row_count in zip(strict_limits, strict_limit_row_counts):
                is_static = bool(getattr(limit, "nonlinear_feasibility_velocity_indices_configuration_independent", False))
                dependency_static.append(is_static)
                if not is_static:
                    dependency_matrices.append(None)
                    continue
                row_dependencies = getattr(limit, "nonlinear_feasibility_velocity_indices", None)
                row_dependencies = row_dependencies(self.configuration) if callable(row_dependencies) else None
                if row_dependencies is None:
                    dependency_matrices.append(None)
                    continue
                row_dependencies = tuple(row_dependencies)
                if len(row_dependencies) != row_count:
                    raise ValueError(f"{type(limit).__name__} nonlinear margin dependencies do not match its margin rows")
                dependency_matrix = np.zeros((row_count, self.model.nv), dtype=bool)
                for row, dependencies in enumerate(row_dependencies):
                    dependency_matrix[row, np.asarray(dependencies, dtype=int).reshape(-1)] = True
                dependency_matrices.append(dependency_matrix)
            strict_limit_dependency_matrices = tuple(dependency_matrices)
            strict_limit_dependencies_static = tuple(dependency_static)
            if (strict_configuration_projectors or (project_initial_configuration and trial_configuration_retraction is not None)) and np.any(initial_margins < -(initial_tolerances + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)):
                try:
                    projected_initial = _project_nonlinear_feasible_configuration(q_mj, -initial_tolerances, max(0.0, float(equality_tolerance)))
                except mink.NoSolutionFound as exc:
                    success = False
                    message = f"Initial collision recovery failed: {exc}"
                    cost = self._weighted_cost(self._convert_tasks(tasks, q_mj))
                else:
                    projected_initial_margins, projected_initial_recoverable, projected_initial_tolerances = _limit_margin_state(projected_initial)
                    if np.all(projected_initial_margins >= -(projected_initial_tolerances + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)) and (not equality_constraints or _equality_error(projected_initial) <= max(0.0, float(equality_tolerance)) + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
                        q_mj = projected_initial
                        initial_margins, initial_recoverable, initial_tolerances = projected_initial_margins, projected_initial_recoverable, projected_initial_tolerances
            if np.any(
                initial_margins[~initial_recoverable]
                < -(initial_tolerances[~initial_recoverable] + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
            ):
                raise ValueError(
                    "Nonlinear collision feasibility requires an initial configuration "
                    f"within tolerance, "
                    f"min_margin={float(np.min(initial_margins[~initial_recoverable])):.9f} m"
                )
        fixed_mink_tasks = None
        if reuse_converted_tasks:
            fixed_mink_tasks = self._convert_tasks(tasks, q_mj)
        step_limit = _StepLimit(self.model.nv, active_v=active_mj_v, max_step=max_step_active, mj_v_to_q=self.mj_v_to_q, q_lower=q_lower_mj, q_upper=q_upper_mj)
        require_cost_decrease = bool(require_cost_decrease or max_iters is None)
        accepted_iterations = 0
        qp_evaluations = 0
        while success and (max_iters is None or accepted_iterations < max(0, int(max_iters))):
            it = accepted_iterations
            mink_tasks = fixed_mink_tasks if fixed_mink_tasks is not None else self._convert_tasks(tasks, q_mj)
            if not mink_tasks and not equality_constraints:
                message = "no active mink tasks"
                cost = 0.0
                break
            self.configuration.update(q_mj)
            for task in accepted_state_tasks:
                task.refresh_accepted_state(self.configuration)
            cost_before = self._weighted_cost(mink_tasks)
            if termination_limits and _limits_feasible(q_mj, termination_limits):
                cost = cost_before
                message = "termination feasibility reached"
                break
            recovery_gradient = sum(((np.asarray(task.cost) ** 2 * task.compute_error(self.configuration)) @ task.compute_jacobian(self.configuration) for task in mink_tasks), np.zeros(self.model.nv)) if max_iters is None else None
            # Nonmonotone Armijo: a bounded history permits temporary rises across competing contacts.
            recovery_reference = max([cost_before] + [row["cost_before"] for row in history[-max(1, active_mj_v.size):]]) if max_iters is None else cost_before
            limits: list[Limit] = [step_limit]
            if extra_limits:
                limits.extend(extra_limits)
            try:
                qp_evaluations += 1
                velocity = solve_collision_envelope_ik(
                    self.configuration,
                    mink_tasks,
                    self.dt,
                    solver,
                    damping=float(damping),
                    limits=limits,
                    constraints=equality_constraints,
                )
                velocity = _admissible_velocity(velocity)
            except Exception as exc:
                success = False
                diagnostic = _qp_limit_feasibility_diagnostic(
                    self.configuration,
                    limits,
                    self.dt,
                )
                message = f"{type(exc).__name__}: {exc}; {diagnostic}"
                cost = cost_before
                break

            delta = np.asarray(velocity, dtype=float) * self.dt
            full_step_inf = float(np.linalg.norm(delta, ord=np.inf))
            if full_step_inf < 1e-8:
                message = "step below tolerance"
                cost = cost_before
                break

            q_before = np.asarray(q_mj, dtype=float).copy()
            margins_before, _, tolerances_before = (
                _limit_margin_state(q_before)
                if strict_limits
                else (
                    np.zeros((0,), dtype=float),
                    np.zeros((0,), dtype=bool),
                    np.zeros((0,), dtype=float),
                )
            )
            required_margins = np.where(margins_before >= -(tolerances_before + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M), -tolerances_before, margins_before) if strict_limits else np.zeros((0,), dtype=float)
            def _integrated_configuration(
                trial_velocity: Array,
                *, retract: bool = True,
            ) -> Array:
                trial_velocity = _admissible_velocity(trial_velocity)
                q_trial = integrate_configuration(self.model, q_before, trial_velocity, self.dt)
                q_trial[bounded] = np.minimum(
                    np.maximum(q_trial[bounded], q_lower_mj[bounded]),
                    q_upper_mj[bounded],
                )
                for manifold in manifolds:
                    q_trial = np.asarray(manifold.project_configuration(q_trial), dtype=float).reshape(self.model.nq)
                if retract and trial_configuration_retraction is not None:
                    q_trial = np.asarray(trial_configuration_retraction(q_trial, required_margins, required_equality_error), dtype=float).reshape(self.model.nq)
                if np.any(q_trial[bounded] < q_lower_mj[bounded]) or np.any(q_trial[bounded] > q_upper_mj[bounded]):
                    raise RuntimeError("Integrated configuration manifold violates a joint position bound")
                self.configuration.update(q_trial)
                return q_trial

            equality_error_before = _equality_error(q_before)
            required_equality_error = max(
                max(0.0, float(equality_tolerance)),
                equality_error_before,
            )
            equality_step_scale = 1.0
            collision_step_scale = 1.0
            accepted_velocity = np.asarray(velocity, dtype=float)
            q_trial = _integrated_configuration(accepted_velocity, retract=False)
            if trial_configuration_retraction is not None:
                # Complete the linearized feasible set before any second-order correction can hide a missing pair.
                if strict_limits and _register_nonlinear_trial_violations(q_trial, required_margins):
                    q_mj = q_before
                    self.configuration.update(q_mj)
                    continue
                q_trial = _integrated_configuration(accepted_velocity)
            if (
                equality_constraints
                and _equality_error(q_trial)
                > (
                    required_equality_error
                    + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                )
            ):
                equality_sensitive_velocity = np.zeros_like(
                    accepted_velocity,
                    dtype=float,
                )
                equality_sensitive_velocity[
                    nonlinear_sensitive_velocity_indices
                ] = accepted_velocity[nonlinear_sensitive_velocity_indices]
                equality_neutral_velocity = (
                    accepted_velocity - equality_sensitive_velocity
                )
                q_neutral = _integrated_configuration(
                    equality_neutral_velocity
                )
                if _equality_error(q_neutral) > (
                    required_equality_error
                    + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                ):
                    raise RuntimeError(
                        "A certified foot-neutral velocity changed a "
                        "stationary-foot equality"
                    )
                sensitive_step_inf = float(
                    np.linalg.norm(
                        self.dt * equality_sensitive_velocity,
                        ord=np.inf,
                    )
                )
                feasible_scale = 0.0
                infeasible_scale = 1.0
                while (
                    (infeasible_scale - feasible_scale)
                    * sensitive_step_inf
                    >= 1e-8
                ):
                    candidate_scale = 0.5 * (
                        feasible_scale + infeasible_scale
                    )
                    candidate = _integrated_configuration(
                        equality_neutral_velocity
                        + candidate_scale
                        * equality_sensitive_velocity
                    )
                    if _equality_error(candidate) <= (
                        required_equality_error
                        + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                    ):
                        feasible_scale = candidate_scale
                    else:
                        infeasible_scale = candidate_scale
                equality_step_scale = feasible_scale
                accepted_velocity = (
                    equality_neutral_velocity
                    + equality_step_scale
                    * equality_sensitive_velocity
                )
                q_trial = _integrated_configuration(accepted_velocity)

            trial_margins = (
                _limit_margins(q_trial)
                if strict_limits
                else np.zeros((0,), dtype=float)
            )
            if strict_limits and np.any(
                trial_margins
                < required_margins
                - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
            ):
                if _register_nonlinear_trial_violations(q_trial, required_margins):
                    q_mj = q_before
                    self.configuration.update(q_mj)
                    continue
                collision_sensitive_indices = _violating_limit_velocity_indices(
                    q_trial,
                    required_margins,
                )
                collision_required_margins = np.asarray(required_margins, dtype=float).copy()
                while True:
                    sensitive_velocity = np.zeros_like(
                        accepted_velocity,
                        dtype=float,
                    )
                    sensitive_velocity[collision_sensitive_indices] = (
                        accepted_velocity[collision_sensitive_indices]
                    )
                    neutral_velocity = accepted_velocity - sensitive_velocity
                    q_neutral = _integrated_configuration(neutral_velocity)
                    neutral_margins = _limit_margins(q_neutral)
                    if np.all(
                        neutral_margins
                        >= collision_required_margins
                        - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                    ):
                        break
                    expanded_indices = np.unique(
                        np.concatenate(
                            (
                                collision_sensitive_indices,
                                _violating_limit_velocity_indices(
                                    q_neutral,
                                    collision_required_margins,
                                ),
                            )
                        )
                    )
                    if np.array_equal(
                        expanded_indices,
                        collision_sensitive_indices,
                    ):
                        remaining_rows = np.flatnonzero(neutral_margins < collision_required_margins - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
                        collision_required_margins[remaining_rows] = neutral_margins[remaining_rows]
                        break
                    collision_sensitive_indices = expanded_indices
                collision_sensitive_margin_rows = _margin_rows_affected_by_velocity(q_neutral, collision_sensitive_indices)
                if (
                    equality_constraints
                    and _equality_error(q_neutral)
                    > (
                        required_equality_error
                        + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                    )
                ):
                    raise RuntimeError(
                        "A certified nonlinear-neutral velocity changed a "
                        "stationary-foot equality"
                    )
                sensitive_step_inf = float(
                    np.linalg.norm(
                        self.dt * sensitive_velocity,
                        ord=np.inf,
                    )
                )
                feasible_scale = 0.0
                infeasible_scale = 1.0
                infeasible_margins = np.asarray(trial_margins, dtype=float)
                boundary = collision_required_margins - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                crossing = infeasible_margins < boundary
                denominator = neutral_margins[crossing] - infeasible_margins[crossing]
                candidate_scale = 0.0
                # Boundary interpolation requires interior clearance; a boundary origin must use verified intermediate steps.
                if np.any(crossing) and np.all(denominator > 0.0) and np.all(neutral_margins[crossing] > collision_required_margins[crossing] + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M):
                    candidate_scale = float(np.nextafter(float(np.min(np.clip((neutral_margins[crossing] - boundary[crossing]) / denominator, 0.0, 1.0))), 0.0))
                if candidate_scale > 0.0:
                    candidate = _integrated_configuration(
                        neutral_velocity
                        + candidate_scale * sensitive_velocity
                    )
                    candidate_margins = _selected_limit_margins(candidate, collision_sensitive_margin_rows, neutral_margins, collision_required_margins)
                    limits_ok = np.all(candidate_margins >= collision_required_margins - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
                    equality_ok = (
                        not equality_constraints
                        or _equality_error(candidate)
                        <= (
                            required_equality_error
                            + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                        )
                    )
                    if limits_ok and equality_ok:
                        feasible_scale = candidate_scale
                    else:
                        infeasible_scale = candidate_scale
                # During recovery the search boundary is the old violation. Refining
                # to that boundary can discard an interior step which reduces it.
                recovering = np.any(margins_before < -tolerances_before - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
                while (infeasible_scale - feasible_scale) * sensitive_step_inf >= nonlinear_collision_step_resolution:
                    if feasible_scale > 0.0 and (first_feasible_step or recovering):
                        break
                    candidate_scale = 0.5 * (feasible_scale + infeasible_scale)
                    candidate = _integrated_configuration(neutral_velocity + candidate_scale * sensitive_velocity)
                    candidate_margins = _selected_limit_margins(candidate, collision_sensitive_margin_rows, neutral_margins, collision_required_margins)
                    limits_ok = np.all(candidate_margins >= collision_required_margins - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
                    equality_ok = not equality_constraints or _equality_error(candidate) <= required_equality_error + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                    if limits_ok and equality_ok:
                        feasible_scale = candidate_scale
                    else:
                        infeasible_scale = candidate_scale
                collision_step_scale = feasible_scale
                accepted_velocity = (
                    neutral_velocity
                    + collision_step_scale * sensitive_velocity
                )
                q_trial = _integrated_configuration(accepted_velocity)

            actual_delta = np.empty((self.model.nv,), dtype=float)
            mujoco.mj_differentiatePos(self.model, actual_delta, 1.0, q_before, q_trial)
            actual_step_inf = float(np.linalg.norm(actual_delta, ord=np.inf))
            self.configuration.update(q_trial)
            cost_after = self._weighted_cost(mink_tasks)
            remaining_before = np.maximum(-margins_before - tolerances_before, 0.)
            violation_before = float(np.sum(remaining_before)) + max(0.0, equality_error_before - max(0.0, float(equality_tolerance)))
            # Recovery must resolve the requested hard margin even below the default progress threshold.
            progress_resolution = np.clip(tolerances_before, COLLISION_FEASIBILITY_COMPARISON_EPSILON_M, COLLISION_RECOVERY_PROGRESS_TOLERANCE_M)
            def _merit_admissible(q_eval, objective):
                if recovery_gradient is None:
                    if objective <= cost_before: return True
                else:
                    trial_delta = np.empty(self.model.nv)
                    mujoco.mj_differentiatePos(self.model, trial_delta, 1.0, q_before, q_eval)
                    required_decrease = max(0.0, -1e-4 * float(recovery_gradient @ trial_delta))
                    if objective < recovery_reference and recovery_reference - objective >= required_decrease: return True
                if max(float(np.max(-margins_before-tolerances_before, initial=0.)), max(0., equality_error_before-float(equality_tolerance))) <= COLLISION_FEASIBILITY_COMPARISON_EPSILON_M:
                    return False
                margins, _, tolerances = _limit_margin_state(q_eval)
                remaining = np.maximum(-margins-tolerances, 0.)
                equality_remaining = max(0., _equality_error(q_eval)-float(equality_tolerance))
                if max(float(np.max(remaining, initial=0.)), equality_remaining) <= COLLISION_FEASIBILITY_COMPARISON_EPSILON_M: return True
                # Preserve coordinated contact progress; a subresolution change cannot buy worse tracking.
                resolved_progress = np.any(remaining_before - remaining > progress_resolution) or max(0., equality_error_before-float(equality_tolerance))-equality_remaining > COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                return resolved_progress and float(np.sum(remaining)) + equality_remaining < violation_before-COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
            if require_cost_decrease and not _merit_admissible(q_trial, cost_after):
                accepted_merit_step = False
                merit_scale = 1.0
                while 0.5 * merit_scale * actual_step_inf >= nonlinear_collision_step_resolution:
                    merit_scale *= 0.5
                    candidate = _integrated_configuration(merit_scale * accepted_velocity)
                    candidate_limits_ok = True
                    if strict_limits:
                        candidate_limits_ok = bool(np.all(_selected_limit_margins(candidate, np.arange(len(required_margins)), required_margins, required_margins) >= required_margins - COLLISION_FEASIBILITY_COMPARISON_EPSILON_M))
                    candidate_equality_ok = not equality_constraints or _equality_error(candidate) <= required_equality_error + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                    if candidate_limits_ok and candidate_equality_ok:
                        self.configuration.update(candidate)
                        candidate_cost = self._weighted_cost(mink_tasks)
                        if _merit_admissible(candidate, candidate_cost):
                            q_trial = candidate
                            cost_after = candidate_cost
                            accepted_velocity = merit_scale * accepted_velocity
                            collision_step_scale *= merit_scale
                            accepted_merit_step = True
                            break
                if not accepted_merit_step:
                    q_trial = q_before
                    cost_after = cost_before
                    accepted_velocity = np.zeros_like(accepted_velocity)
                    collision_step_scale = 0.0
                mujoco.mj_differentiatePos(self.model, actual_delta, 1.0, q_before, q_trial)
                actual_step_inf = float(np.linalg.norm(actual_delta, ord=np.inf))
                self.configuration.update(q_trial)
            q_mj = q_trial
            decrease = float(cost_before - cost_after)
            strict_min_margin_before = (
                float(np.min(margins_before))
                if margins_before.size
                else np.inf
            )
            strict_margins_after, _, strict_tolerances_after = (_limit_margin_state(q_mj) if strict_limits else (np.zeros((0,), dtype=float), np.zeros((0,), dtype=bool), np.zeros((0,), dtype=float)))
            strict_min_margin_after = (
                float(np.min(strict_margins_after))
                if strict_margins_after.size
                else np.inf
            )
            history.append(
                {
                    "iter": int(it),
                    "cost_before": float(cost_before),
                    "recovery_reference": float(recovery_reference),
                    "cost": float(cost_after),
                    "decrease": decrease,
                    "step_inf": actual_step_inf,
                    "step_scale": float(min(
                        equality_step_scale,
                        collision_step_scale,
                    )),
                    "equality_step_scale": float(
                        equality_step_scale
                    ),
                    "collision_step_scale": float(
                        collision_step_scale
                    ),
                    "strict_min_margin_before": (
                        strict_min_margin_before
                    ),
                    "strict_min_margin_after": (
                        strict_min_margin_after
                    ),
                    "equality_error_max": float(
                        max(
                            (
                                np.max(np.abs(np.asarray(
                                    constraint.compute_error(
                                        self.configuration
                                    ),
                                    dtype=float,
                                )))
                                for constraint in (
                                    equality_constraints or ()
                                )
                            ),
                            default=0.0,
                        )
                    ),
                }
            )
            if termination_limits:
                recovery_margins, _, recovery_tolerances = _limit_margin_state(q_mj, termination_limits)
                history[-1]["collision_recovery_residual_m"] = float(np.max(-recovery_margins-recovery_tolerances, initial=0.))
            accepted_iterations += 1
            cost = cost_after
            if termination_limits and _limits_feasible(q_mj, termination_limits):
                message = "termination feasibility reached"
                break
            if actual_step_inf < 1e-8:
                message = "nonlinear feasible step below tolerance"
                break
            if strict_limits:
                remaining_after = np.maximum(-strict_margins_after - strict_tolerances_after, 0.)
                still_recovering = np.any(remaining_before - remaining_after > progress_resolution)
            else:
                still_recovering = False
            if equality_constraints:
                equality_error_max = max(
                    (
                        float(np.max(np.abs(np.asarray(
                            constraint.compute_error(self.configuration),
                            dtype=float,
                        ))))
                        for constraint in equality_constraints
                    ),
                    default=0.0,
                )
                still_recovering = bool(
                    still_recovering
                    or max(0., equality_error_before-float(equality_tolerance)) - max(0., equality_error_max-float(equality_tolerance)) > max(float(equality_tolerance), COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)
                )
            # Global physical progress, independent of weighted task units and contact count.
            recovery_span = max(1, active_mj_v.size) + 1
            if termination_limits and len(history) > recovery_span:
                recovery_progress = (history[-recovery_span-1]["collision_recovery_residual_m"] - history[-1]["collision_recovery_residual_m"]) / recovery_span
                if -COLLISION_FEASIBILITY_COMPARISON_EPSILON_M <= recovery_progress <= COLLISION_RECOVERY_PROGRESS_TOLERANCE_M:
                    message = "global collision recovery progress below tolerance"
                    break
            if (
                not still_recovering
                and (decrease >= 0.0 or require_cost_decrease)
                and abs(decrease) < max(float(ftol), 1e-12) * max(1.0, cost_before)
            ):
                message = "relative cost tolerance"
                break

        final_feasible = True
        if strict_limits:
            final_margins, _, final_tolerances = _limit_margin_state(q_mj)
            final_feasible = bool(np.all(
                final_margins
                >= -(
                    final_tolerances
                    + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
                )
            ))
            if not final_feasible:
                message = (
                    f"{message}; " if message else ""
                ) + (
                    "strict nonlinear collision infeasible: "
                    f"min_margin={float(np.min(final_margins)):.9f} m"
                )
        if termination_limits:
            termination_margins, _, termination_tolerances = _limit_margin_state(q_mj, termination_limits)
            termination_feasible = bool(np.all(termination_margins >= -(termination_tolerances + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M)))
            final_feasible = bool(final_feasible and termination_feasible)
            if not termination_feasible:
                message = (f"{message}; " if message else "") + f"termination feasibility not reached: min_margin={float(np.min(termination_margins)):.9f} m"
        if equality_constraints:
            final_equality_error = _equality_error(q_mj)
            equality_feasible = bool(
                final_equality_error
                <= max(0.0, float(equality_tolerance))
                + COLLISION_FEASIBILITY_COMPARISON_EPSILON_M
            )
            final_feasible = bool(final_feasible and equality_feasible)
            if not equality_feasible:
                message = (
                    f"{message}; " if message else ""
                ) + (
                    "equality constraint infeasible: "
                    f"max_error={final_equality_error:.9e}"
                )
        if not message:
            message = "maximum iterations reached"

        return MinkIKResult(
            x=self.mj_to_pin_q(q_mj, q_template),
            success=bool(
                success
                and np.isfinite(cost)
                and final_feasible
            ),
            cost=float(cost),
            nfev=qp_evaluations + 1,
            nit=len(history),
            message=message,
            history=history,
        )


__all__ = [
    "COLLISION_FEASIBILITY_COMPARISON_EPSILON_M",
    "JointMimicCouplingLimit",
    "MinkIKResult",
    "MujocoMinkStage12Solver",
    "MujocoGeomSelfCollisionLimit",
    "MujocoGeomSelfCollisionTask",
    "MujocoGeomGroundCollisionLimit",
    "MujocoGeomObjectCollisionLimit",
    "MujocoGeomObjectCollisionTask",
    "PrimitiveGroundCollisionLimit",
    "PrimitiveGroundCollisionTask",
    "PrimitiveSelfCollisionTask",
]
