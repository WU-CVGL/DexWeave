"""HUMOTO accepted-state soft material crossing over compiled robot convexes.

The corrected object SDF owns fixed-sample 3 mm/0 mm clearance.  This module
adds one exact material-surface residual per convex/object pair: one BVH query
at each accepted outer state discovers finite contact faces, and all QP and
backtracking evaluations use the resulting frozen smooth-max local model.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Iterable, Sequence

import numpy as np

import geometry.material_geometry as geometry_module
import solvers.mujoco_mink_ik_solver as solver_module
from geometry.material_geometry import CompiledConvex, mujoco_compiled_convex


Array = np.ndarray
_COMPILED_SHAPE_CACHE: dict[int, tuple[object, dict[int, CompiledConvex]]] = {}
_COMPILED_VERTEX_CACHE: dict[int, tuple[object, dict[int, Array]]] = {}

def _readonly(values: Array, dtype: np.dtype, shape: tuple[int, ...]) -> Array:
    output = np.array(values, dtype=dtype, copy=True).reshape(shape)
    output.setflags(write=False)
    return output


def _empty_readonly(dtype: np.dtype, shape: tuple[int, ...]) -> Array:
    return _readonly(np.zeros(shape, dtype=dtype), dtype, shape)


def _clear_floating_flags(context: str) -> None:
    if geometry_module._FENV.feclearexcept(geometry_module.FE_FATAL) != 0:
        raise RuntimeError(f"Unable to clear floating-point flags before {context}")


def _check_floating_flags(context: str) -> None:
    flags = int(geometry_module._FENV.fetestexcept(geometry_module.FE_FATAL))
    geometry_module._FENV.feclearexcept(geometry_module.FE_FATAL)
    if flags:
        raise FloatingPointError(f"{context} raised floating-point flags 0x{flags:x}")


def _compiled_mesh_graph_vertices(model, geom_id: int) -> Array:
    """Read only MuJoCo's compiled collision-graph vertices for broad phase."""

    model_key, geom_id = id(model), int(geom_id)
    model_entry = _COMPILED_VERTEX_CACHE.get(model_key)
    if model_entry is None:
        model_entry = (model, {})
        _COMPILED_VERTEX_CACHE[model_key] = model_entry
    elif model_entry[0] is not model:
        raise RuntimeError("Material-soft compiled-vertex model identity changed")
    cached = model_entry[1].get(geom_id)
    if cached is not None:
        return cached
    mesh_id = int(model.geom_dataid[geom_id])
    vertex_start, vertex_count = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    graph_address = int(model.mesh_graphadr[mesh_id])
    graph = np.asarray(model.mesh_graph, dtype=np.int64).reshape(-1)
    if mesh_id < 0 or vertex_count < 4 or graph_address < 0 or graph_address + 2 > graph.size:
        raise ValueError(f"Material-soft geom {geom_id} has no valid MuJoCo compiled collision graph")
    hull_vertex_count, hull_face_count = (int(value) for value in graph[graph_address : graph_address + 2])
    graph_end = graph_address + 2 + 3 * hull_vertex_count + 6 * hull_face_count
    if hull_vertex_count < 4 or hull_face_count < 4 or graph_end > graph.size:
        raise ValueError(f"Material-soft geom {geom_id} has an invalid MuJoCo compiled collision graph")
    vertex_global_ids = graph[graph_address + 2 + hull_vertex_count : graph_address + 2 + 2 * hull_vertex_count]
    if np.unique(vertex_global_ids).size != hull_vertex_count or np.any(vertex_global_ids < 0) or np.any(vertex_global_ids >= vertex_count):
        raise ValueError(f"Material-soft geom {geom_id} has invalid compiled collision vertex ids")
    vertices = np.asarray(model.mesh_vert[vertex_start : vertex_start + vertex_count], dtype=float).reshape(vertex_count, 3)[vertex_global_ids]
    if not np.all(np.isfinite(vertices)):
        raise FloatingPointError(f"Material-soft geom {geom_id} has non-finite compiled collision vertices")
    compiled_vertices = _readonly(vertices, float, (hull_vertex_count, 3))
    model_entry[1][geom_id] = compiled_vertices
    return compiled_vertices


def _compiled_robot_shape(provider, geom_id: int) -> tuple[CompiledConvex, bool]:
    """Lazily cache the exact compiled mesh shape by live model identity."""

    model_key, geom_id = id(provider.model), int(geom_id)
    model_entry = _COMPILED_SHAPE_CACHE.get(model_key)
    if model_entry is None:
        model_entry = (provider.model, {})
        _COMPILED_SHAPE_CACHE[model_key] = model_entry
    elif model_entry[0] is not provider.model:
        raise RuntimeError("Material-soft compiled-shape model identity changed")
    cached = model_entry[1].get(geom_id)
    if cached is not None:
        return cached, True
    geom_type = int(provider.model.geom_type[geom_id])
    if geom_type == int(solver_module.mujoco.mjtGeom.mjGEOM_MESH):
        compiled = mujoco_compiled_convex(provider.model, geom_id)
    else:
        shape = provider._robot_shapes[geom_id]
        local_com = np.asarray(shape.computeCOM(), dtype=float).reshape(3)
        if not np.all(np.isfinite(local_com)):
            raise FloatingPointError(f"Material-soft primitive collision shape {geom_id} has a non-finite COM")
        compiled = CompiledConvex(geom_id=geom_id, vertices=_empty_readonly(float, (0, 3)), faces=_empty_readonly(np.int64, (0, 3)), shape=shape, local_com=_readonly(local_com, float, (3,)), geom_type=geom_type, primitive_size=_readonly(np.asarray(provider.model.geom_size[geom_id], dtype=float), float, (3,)))
    model_entry[1][geom_id] = compiled
    return compiled, False


class _AcceptedStateMaterialSoftTaskBase(solver_module.MinkTask):
    """One zero-anchored smooth-max penetration row per convex/object pair."""

    is_accepted_state_material_soft_task = True

    def __init__(self, provider, *, material_distance_scale: float, material_priority: float) -> None:
        if not isinstance(provider, solver_module.MujocoGeomObjectCollisionLimit):
            raise TypeError("Accepted-state material soft task requires a MuJoCo geometry provider")
        if not provider._objects or not provider.pair_keys:
            raise ValueError("Accepted-state material soft task requires synchronized objects")
        tau, distance_scale, priority = float(provider.object_source.minimum_distance), float(material_distance_scale), float(material_priority)
        if not np.isfinite(tau) or tau <= 0.0:
            raise ValueError("Material-soft temperature must come from a positive SDF clearance")
        if not np.isfinite(distance_scale) or distance_scale <= 0.0:
            raise ValueError("Material-soft distance scale must be finite and positive")
        if not np.isfinite(priority) or priority <= 0.0:
            raise ValueError("Material-soft priority must be finite and positive")
        self.provider, self.model, self.tau = provider, provider.model, tau
        self.material_distance_scale, self.material_priority = distance_scale, priority
        self.pair_keys = tuple((int(geom_id), int(object_idx)) for geom_id, object_idx in provider.pair_keys)
        local_bounds_by_geom, local_radius_by_geom = {}, {}
        for geom_id in sorted(set(geom_id for geom_id, _ in self.pair_keys)):
            if int(provider.model.geom_type[geom_id]) == int(solver_module.mujoco.mjtGeom.mjGEOM_MESH):
                vertices = _compiled_mesh_graph_vertices(provider.model, geom_id)
                lower, upper = np.min(vertices, axis=0), np.max(vertices, axis=0)
            else:
                shape = provider._robot_shapes[geom_id]
                shape.computeLocalAABB()
                lower, upper = np.asarray(shape.aabb_local.min_, dtype=float).reshape(3), np.asarray(shape.aabb_local.max_, dtype=float).reshape(3)
                vertices = _empty_readonly(float, (0, 3))
            if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(lower > upper):
                raise FloatingPointError(f"Material-soft geom {geom_id} has an invalid local AABB")
            center = (lower + upper) * 0.5
            radius = float(np.max(np.linalg.norm(vertices - center, axis=1))) if len(vertices) else float(np.linalg.norm((upper - lower) * 0.5))
            if not np.isfinite(radius) or radius <= 0.0:
                raise FloatingPointError(f"Material-soft geom {geom_id} has an invalid bounding sphere")
            local_bounds_by_geom[geom_id] = (lower, upper)
            local_radius_by_geom[geom_id] = radius
        local_bounds = tuple(local_bounds_by_geom[geom_id] for geom_id, _ in self.pair_keys)
        self._pair_local_aabb_centers = np.asarray([(lower + upper) * 0.5 for lower, upper in local_bounds], dtype=float)
        self._pair_local_aabb_half_extents = np.asarray([(upper - lower) * 0.5 for lower, upper in local_bounds], dtype=float)
        self._pair_local_bounding_sphere_radii = np.asarray([local_radius_by_geom[geom_id] for geom_id, _ in self.pair_keys], dtype=float)
        component_bounds = []
        for object_idx, obj in enumerate(provider._objects):
            sdf = obj.get("sdf", None)
            component_query, unsigned_query = getattr(sdf, "surface_component_bounds_obj", None), getattr(sdf, "unsigned_surface_query_world", None)
            if not callable(component_query) or not callable(unsigned_query):
                raise TypeError(f"Material-soft object {object_idx} does not expose the current ApproxMeshSDF surface contract")
            bounds = np.asarray(component_query(), dtype=float).reshape(-1, 2, 3)
            if not bounds.size or not np.all(np.isfinite(bounds)) or np.any(bounds[:, 0] > bounds[:, 1]):
                raise FloatingPointError(f"Material-soft object {object_idx} has invalid surface-component bounds")
            component_bounds.append(_readonly(bounds, float, bounds.shape))
        self._object_component_bounds_obj = tuple(component_bounds)
        self._compiled_shapes: dict[int, CompiledConvex] = {}
        self._active_mj_v = np.arange(int(self.model.nv), dtype=int)
        self._context_rows = np.arange(len(self.pair_keys), dtype=int)
        self._context_signature = tuple(int(value) for value in self._active_mj_v.tolist())
        self._prepared_key: tuple[tuple[int, ...], bytes] | None = None
        self._anchor_q: Array | None = None
        self._pair_linearizations: dict[int, object] = {}
        self._anchor_pair_error = np.zeros((len(self.pair_keys),), dtype=float)
        self._anchor_pair_jacobian = np.zeros((len(self.pair_keys), int(self.model.nv)), dtype=float)
        self._eval_cache_q: Array | None = None
        self._eval_cache_error = np.zeros((len(self.pair_keys),), dtype=float)
        self._eval_cache_jacobian = np.zeros((len(self.pair_keys), int(self.model.nv)), dtype=float)
        policy_cost = np.full((len(self.pair_keys),), np.sqrt(2.0 * priority) / distance_scale, dtype=float)
        if not np.all(np.isfinite(policy_cost)):
            raise FloatingPointError("Material-soft production policy cost is non-finite")
        self._policy_cost = _readonly(policy_cost, float, policy_cost.shape)
        self._stats = {"prepare_calls": 0, "prepare_cache_hits": 0, "accepted_state_refresh_calls": 0, "outer_state_preparations": 0, "outer_geometry_s": 0.0, "world_aabb_pair_tests": 0, "world_aabb_pairs_culled": 0, "component_aabb_pair_tests": 0, "component_aabb_pairs_culled": 0, "near_pair_bvh_traversals": 0, "contact_bearing_pairs": 0, "face_features": 0, "penetrating_face_features": 0, "raw_contacts": 0, "duplicate_contacts": 0, "contact_capacity_saturated_traversals": 0, "hppfcl_internal_flagged_traversals": 0, "hppfcl_internal_floating_flags_or": 0, "max_faces_per_pair": 0, "max_axes_per_pair": 0, "axis_bank_entries": 0, "axis_bank_persistent_bytes": 0, "max_anchor_penetration_m": 0.0, "max_anchor_face_penetration_m": 0.0, "max_hpp_anchor_difference_m": 0.0, "compiled_shape_builds": 0, "compiled_shape_cache_hits": 0, "local_model_evaluations": 0, "local_model_cache_hits": 0, "local_model_s": 0.0, "trial_state_evaluations": 0}
        super().__init__(cost=self._policy_cost.copy(), gain=1.0, lm_damping=0.0)
        self.cost.setflags(write=False)

    def begin_solve(self, active_mj_v: Iterable[int]) -> None:
        active = np.unique(np.asarray(tuple(active_mj_v), dtype=int).reshape(-1))
        if np.any((active < 0) | (active >= int(self.model.nv))):
            raise IndexError("Material-soft solve context contains an invalid MuJoCo velocity index")
        active_mask = np.zeros((int(self.model.nv),), dtype=bool)
        active_mask[active] = True
        rows = np.asarray([row for row, (geom_id, _) in enumerate(self.pair_keys) if np.any(active_mask[np.asarray(self.provider._geom_velocity_indices[geom_id], dtype=int)])], dtype=int)
        signature = tuple(int(value) for value in active.tolist())
        self._prepared_key, self._anchor_q, self._pair_linearizations, self._eval_cache_q = None, None, {}, None
        self._active_mj_v, self._context_rows, self._context_signature = active, rows, signature


    def _near_rows(self, configuration) -> Array:
        rows = self._context_rows
        if not rows.size:
            return rows.copy()
        if not np.all(self.provider._object_bounds_valid):
            raise RuntimeError("Material-soft world AABB requires finite object bounds")
        geom_ids, object_indices = self.provider._pair_geom_ids[rows], self.provider._pair_object_indices[rows]
        rotations = np.asarray(configuration.data.geom_xmat[geom_ids], dtype=float).reshape(-1, 3, 3)
        translations = np.asarray(configuration.data.geom_xpos[geom_ids], dtype=float).reshape(-1, 3)
        centers = translations + np.einsum("nij,nj->ni", rotations, self._pair_local_aabb_centers[rows], optimize=False)
        half_extents = np.einsum("nij,nj->ni", np.abs(rotations), self._pair_local_aabb_half_extents[rows], optimize=False)
        robot_lower, robot_upper = centers - half_extents, centers + half_extents
        object_lower, object_upper = self.provider._object_bounds_lower[object_indices], self.provider._object_bounds_upper[object_indices]
        if not all(np.all(np.isfinite(values)) for values in (robot_lower, robot_upper, object_lower, object_upper)):
            raise FloatingPointError("Material-soft world AABB broad phase is non-finite")
        gaps = np.maximum(np.maximum(object_lower - robot_upper, robot_lower - object_upper), 0.0)
        keep = np.linalg.norm(gaps, axis=1) <= np.nextafter(self.tau, np.inf)
        self._stats["world_aabb_pair_tests"] += int(rows.size)
        self._stats["world_aabb_pairs_culled"] += int(rows.size - np.count_nonzero(keep))
        near_rows, near_centers, near_radii, near_object_indices = rows[keep], centers[keep], self._pair_local_bounding_sphere_radii[rows[keep]], object_indices[keep]
        if not near_rows.size:
            return near_rows
        component_keep = np.zeros((len(near_rows),), dtype=bool)
        for object_idx in np.unique(near_object_indices).tolist():
            mask = near_object_indices == int(object_idx)
            obj = self.provider._objects[int(object_idx)]
            pose, scale = np.asarray(obj["pose"], dtype=float).reshape(4, 4), float(obj.get("scale", 1.0))
            if not np.all(np.isfinite(pose)) or not np.isfinite(scale) or scale <= 0.0:
                raise FloatingPointError(f"Material-soft object {object_idx} has an invalid pose or scale")
            centers_obj = np.einsum("ni,ij->nj", near_centers[mask] - pose[:3, 3], pose[:3, :3], optimize=False) / scale
            bounds = self._object_component_bounds_obj[int(object_idx)]
            separation = np.maximum(np.maximum(bounds[None, :, 0] - centers_obj[:, None], centers_obj[:, None] - bounds[None, :, 1]), 0.0)
            lower_bound_world = scale * np.min(np.linalg.norm(separation, axis=2), axis=1)
            component_keep[mask] = lower_bound_world <= np.nextafter(near_radii[mask] + self.tau, np.inf)
        self._stats["component_aabb_pair_tests"] += int(len(near_rows))
        self._stats["component_aabb_pairs_culled"] += int(len(near_rows) - np.count_nonzero(component_keep))
        return near_rows[component_keep]

    def _rigid_jacobian_basis(self, configuration, geom_id: int) -> tuple[Array, Array, Array]:
        self.provider._jac.fill(0.0)
        self.provider._zero_jacr.fill(0.0)
        origin = np.asarray(configuration.data.geom_xpos[int(geom_id)], dtype=float).reshape(3).copy()
        solver_module.mujoco.mj_jac(self.model, configuration.data, self.provider._jac, self.provider._zero_jacr, origin, int(self.model.geom_bodyid[int(geom_id)]))
        return origin, np.asarray(self.provider._jac, dtype=float).copy(), np.asarray(self.provider._zero_jacr, dtype=float).copy()


    def refresh_accepted_state(self, configuration) -> None:
        self._stats["accepted_state_refresh_calls"] += 1
        self.prepare_outer_state(configuration)


    def compute_error(self, configuration) -> Array:
        return self._evaluate_local_model(configuration)[0]

    def compute_jacobian(self, configuration) -> Array:
        return self._evaluate_local_model(configuration)[1]

    def compute_qp_objective(self, configuration):
        error, jacobian = self._evaluate_local_model(configuration)
        active = np.flatnonzero(error != 0.0)
        if not active.size:
            return solver_module.Objective(np.zeros((int(self.model.nv), int(self.model.nv)), dtype=float), np.zeros((int(self.model.nv),), dtype=float))
        with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
            weighted_error = self.cost[active] * (-self.gain * error[active])
            weighted_jacobian = self.cost[active, None] * jacobian[active]
            hessian = np.einsum("ri,rj->ij", weighted_jacobian, weighted_jacobian, optimize=False)
            linear = -np.einsum("r,ri->i", weighted_error, weighted_jacobian, optimize=False)
        if not np.all(np.isfinite(hessian)) or not np.all(np.isfinite(linear)):
            raise FloatingPointError("Material-soft QP objective is non-finite")
        return solver_module.Objective(hessian, linear)

    def summary(self) -> dict[str, int | float]:
        return dict(self._stats)

def material_surface_pair_mask(provider) -> Array:
    """Return the single HUMOTO material-crossing ownership partition."""

    if not isinstance(provider, solver_module.MujocoGeomObjectCollisionLimit):
        raise TypeError("Material-surface ownership requires a MuJoCo geometry provider")
    source = provider.object_source
    object_count, sample_count = len(provider._objects), int(np.asarray(source._sample_prim_idx, dtype=np.int64).size)
    if tuple(str(obj.get("name", "")) for obj in provider._objects) != tuple(str(obj.get("name", "")) for obj in source._objects):
        raise ValueError("Material-surface provider and SDF source object ordering differ")
    zero_clearance = np.asarray(source._zero_clearance_object_samples, dtype=bool)
    sample_primitive_indices = np.asarray(source._sample_prim_idx, dtype=np.int64).reshape(-1)
    if zero_clearance.shape != (object_count, sample_count) or sample_primitive_indices.shape != (sample_count,):
        raise ValueError("Material-surface contact ownership has an invalid object/sample shape")
    primitive_groups = np.asarray([str(primitive.group) for primitive in source.primitives], dtype=object)
    if np.any((sample_primitive_indices < 0) | (sample_primitive_indices >= primitive_groups.size)):
        raise IndexError("Material-surface contact ownership references an invalid SDF primitive")
    sample_groups = primitive_groups[sample_primitive_indices]
    provider_groups = set(str(group) for group in provider.geom_groups.values())
    missing_groups = provider_groups - set(str(group) for group in sample_groups.tolist())
    if missing_groups:
        raise ValueError(f"Material-surface SDF source is missing exact-geometry groups: {sorted(missing_groups)}")
    open_objects = np.asarray([bool(getattr(obj.get("sdf", None), "material_surface_collision_required", False)) for obj in provider._objects], dtype=bool)
    legal_object_indices, legal_sample_indices = np.nonzero(zero_clearance)
    legal_group_objects = {(str(sample_groups[int(sample_idx)]), int(object_idx)) for object_idx, sample_idx in zip(legal_object_indices.tolist(), legal_sample_indices.tolist())}
    mask = np.asarray([bool(open_objects[int(object_idx)] or (str(provider.geom_groups[int(geom_id)]), int(object_idx)) in legal_group_objects) for geom_id, object_idx in provider.pair_keys], dtype=bool)
    if mask.shape != (len(provider.pair_keys),):
        raise RuntimeError("Material-surface pair partition has an invalid row count")
    return _readonly(mask, bool, mask.shape)


def has_material_surface_pairs(provider) -> bool:
    return bool(np.any(material_surface_pair_mask(provider)))


@dataclass(frozen=True)
class SurfaceWitnessPairEvaluation:
    error: float
    error_jacobian: Array
    penetration: float
    represented_point_count: int


@dataclass(frozen=True)
class SurfaceWitnessPairLinearization:
    base_signed_distances: Array
    distance_jacobians: Array
    support_normals_world: Array
    robot_witness_points_world: Array
    tau: float
    candidate_point_count: int
    near_point_count: int
    penetrating_point_count: int
    exact_face_count: int
    exact_anchor_penetration_m: float
    persistent_bytes: int
    target_clearance: float = 0.0

    def evaluate(self, tangent_delta: Array | None = None) -> SurfaceWitnessPairEvaluation:
        target_clearance = float(self.target_clearance)
        if not np.isfinite(target_clearance) or target_clearance < 0.0:
            raise ValueError("Surface-witness target clearance must be finite and non-negative")
        if tangent_delta is None:
            signed = np.asarray(self.base_signed_distances, dtype=float) - target_clearance
        else:
            delta = np.asarray(tangent_delta, dtype=float).reshape(self.distance_jacobians.shape[1])
            signed = np.asarray(self.base_signed_distances, dtype=float) - target_clearance + np.einsum("ij,j->i", np.asarray(self.distance_jacobians, dtype=float), delta, optimize=False)
        penetrations = np.maximum(-signed, 0.0)
        penetration, weights = geometry_module._zero_anchored_smooth_max_arrays(penetrations, float(self.tau))
        represented = np.flatnonzero(weights > 0.0)
        jacobian = np.zeros((self.distance_jacobians.shape[1],), dtype=float)
        if represented.size:
            jacobian = np.einsum("i,ij->j", weights[represented], np.asarray(self.distance_jacobians, dtype=float)[represented], optimize=False)
        if not np.isfinite(penetration) or not np.all(np.isfinite(jacobian)):
            raise FloatingPointError("Surface-witness material pair evaluation is non-finite")
        return SurfaceWitnessPairEvaluation(error=-float(penetration), error_jacobian=jacobian, penetration=float(penetration), represented_point_count=int(represented.size))


@dataclass(frozen=True)
class PairSeparationCertificate:
    robot_rotation: Array
    robot_translation: Array
    object_rotation: Array
    object_translation: Array
    object_bvh_identity: int
    distance_lower_bound: float


_COMPILED_COLLISION_GRAPH_SHAPE_CACHE: dict[int, tuple[object, dict[int, geometry_module.CompiledConvex]]] = {}


def _compiled_surface_shape(provider, geom_id: int) -> tuple[geometry_module.CompiledConvex, bool]:
    """Cache only the compiled graph fields consumed by this witness path."""

    geom_id = int(geom_id)
    if int(provider.model.geom_type[geom_id]) != int(solver_module.mujoco.mjtGeom.mjGEOM_MESH):
        return _compiled_robot_shape(provider, geom_id)
    model_key = id(provider.model)
    model_entry = _COMPILED_COLLISION_GRAPH_SHAPE_CACHE.get(model_key)
    if model_entry is None:
        model_entry = (provider.model, {})
        _COMPILED_COLLISION_GRAPH_SHAPE_CACHE[model_key] = model_entry
    elif model_entry[0] is not provider.model:
        raise RuntimeError("Surface-witness compiled-shape model identity changed")
    cached = model_entry[1].get(geom_id)
    if cached is not None:
        return cached, True
    compiled = mujoco_compiled_convex(provider.model, geom_id)
    model_entry[1][geom_id] = compiled
    return compiled, False


def _material_collision_request(object_face_count: int, security_margin: float):
    object_face_count, margin = int(object_face_count), float(security_margin)
    if object_face_count < 1 or not np.isfinite(margin) or margin < 0.0:
        raise ValueError("Surface-witness collision request is invalid")
    request = solver_module.hppfcl.CollisionRequest()
    request.gjk_tolerance = request.epa_tolerance = geometry_module.COLLISION_QUERY_TOLERANCE_M
    request.enable_contact = True
    request.num_max_contacts = object_face_count
    request.security_margin = margin
    request.break_distance = margin
    request.distance_upper_bound = np.nextafter(margin, np.inf)
    return request


def _material_contacts_within_margin(result, security_margin: float) -> tuple:
    """Coal may report separated tolerance contacts without a defined contact axis."""
    contacts = tuple(result.getContacts())
    distances = np.asarray([float(contact.penetration_depth) for contact in contacts])
    if not np.all(np.isfinite(distances)): raise FloatingPointError("Material collision query returned a non-finite distance")
    return tuple(contact for contact, distance in zip(contacts, distances) if distance <= np.nextafter(float(security_margin), np.inf))


def _resolved_contact_mask(signed_distances: Array, request) -> Array:
    signed = np.asarray(signed_distances, dtype=float).reshape(-1)
    uncertainty = max(float(request.gjk_tolerance), float(request.epa_tolerance))
    if not np.isfinite(uncertainty) or uncertainty <= 0.0:
        raise ValueError("Surface-witness collision precision is invalid")
    return np.abs(signed) > uncertainty


def _finite_face_witness_mask(obj: dict, face_indices: Array, robot_witnesses: Array, normals: Array, signed_distances: Array, request) -> Array:
    """Certify that each BVH contact witness belongs to its reported finite face."""

    face_indices = np.asarray(face_indices, dtype=np.int64).reshape(-1)
    robot_witnesses = np.asarray(robot_witnesses, dtype=float).reshape(-1, 3)
    normals = np.asarray(normals, dtype=float).reshape(-1, 3)
    signed_distances = np.asarray(signed_distances, dtype=float).reshape(-1)
    if robot_witnesses.shape[0] != face_indices.size or normals.shape[0] != face_indices.size or signed_distances.size != face_indices.size:
        raise ValueError("Surface-witness finite-face certification has inconsistent contact arrays")
    if not face_indices.size:
        return np.zeros((0,), dtype=bool)
    geometry = obj["exact_geometry"]
    vertices = np.asarray(geometry["vertices"], dtype=float).reshape(-1, 3)
    faces = np.asarray(geometry["faces"], dtype=np.int64).reshape(-1, 3)
    transform = obj["exact_transform"]
    object_rotation = np.asarray(transform.getRotation(), dtype=float).reshape(3, 3)
    object_translation = np.asarray(transform.getTranslation(), dtype=float).reshape(3)
    triangles = np.einsum("fvi,ji->fvj", vertices[faces[face_indices]], object_rotation, optimize=False) + object_translation
    first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    object_witnesses = robot_witnesses + signed_distances[:, None] * normals
    rhs = object_witnesses - triangles[:, 0]
    d00, d01, d11 = np.einsum("ni,ni->n", first, first), np.einsum("ni,ni->n", first, second), np.einsum("ni,ni->n", second, second)
    d20, d21 = np.einsum("ni,ni->n", rhs, first), np.einsum("ni,ni->n", rhs, second)
    denominator = d00 * d11 - d01 * d01
    nondegenerate = denominator > 0.0
    u, v = np.zeros_like(denominator), np.zeros_like(denominator)
    u[nondegenerate] = (d11[nondegenerate] * d20[nondegenerate] - d01[nondegenerate] * d21[nondegenerate]) / denominator[nondegenerate]
    v[nondegenerate] = (d00[nondegenerate] * d21[nondegenerate] - d01[nondegenerate] * d20[nondegenerate]) / denominator[nondegenerate]
    projection = triangles[:, 0] + u[:, None] * first + v[:, None] * second
    edge_lengths = np.column_stack((np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=1), np.linalg.norm(triangles[:, 2] - triangles[:, 1], axis=1)))
    uncertainty = max(float(request.gjk_tolerance), float(request.epa_tolerance))
    coordinate_scale = max(1.0, float(np.max(np.abs(np.concatenate((robot_witnesses, object_witnesses, triangles.reshape(-1, 3)), axis=0)), initial=0.0)))
    absolute_tolerance = max(uncertainty, 2048.0 * np.finfo(float).eps * coordinate_scale)
    minimum_altitudes = np.zeros_like(denominator)
    minimum_altitudes[nondegenerate] = np.linalg.norm(np.cross(first[nondegenerate], second[nondegenerate]), axis=1) / np.max(edge_lengths[nondegenerate], axis=1)
    barycentric_minimum = np.minimum(np.minimum(1.0 - u - v, u), v)
    return nondegenerate & (np.linalg.norm(object_witnesses - projection, axis=1) <= absolute_tolerance) & (barycentric_minimum >= -(absolute_tolerance / np.maximum(minimum_altitudes, absolute_tolerance)))


def _material_surface_contact_mask(obj: dict, robot_witnesses: Array, normals: Array, signed_distances: Array) -> Array:
    """Map raw component contacts onto the authoritative material surface."""

    witnesses = np.asarray(robot_witnesses, dtype=float).reshape(-1, 3)
    axes = np.asarray(normals, dtype=float).reshape(-1, 3)
    signed = np.asarray(signed_distances, dtype=float).reshape(-1)
    if axes.shape != witnesses.shape or signed.shape != (len(witnesses),):
        raise ValueError("Material-surface contact arrays are inconsistent")
    if not len(witnesses):
        return np.zeros((0,), dtype=bool)
    sdf = obj.get("sdf")
    if not bool(getattr(sdf, "_component_union_winding", False)):
        return np.ones((len(witnesses),), dtype=bool)
    object_witnesses = witnesses + signed[:, None] * axes
    mask = np.asarray(sdf.voxel_union_material_boundary_mask_world(object_witnesses), dtype=bool).reshape(-1)
    if mask.shape != signed.shape:
        raise RuntimeError("Occupied-union material boundary returned an invalid contact mask")
    return mask


def _refine_unresolved_faces(compiled, rotation: Array, translation: Array, obj: dict, face_indices: Array, security_margin: float, *, failed_face_indices: Sequence[int] = ()) -> tuple[Array, Array, Array, Array, int, int]:
    object_geometry = obj["exact_geometry"]
    vertices = np.asarray(object_geometry["vertices"], dtype=float).reshape(-1, 3)
    faces = np.asarray(object_geometry["faces"], dtype=np.int64).reshape(-1, 3)
    refined_faces, refined_witnesses, refined_normals, refined_distances = [], [], [], []
    dropped = flags_or = 0
    for face_index in np.unique(np.asarray(face_indices, dtype=np.int64)).tolist():
        triangle_vertices = vertices[faces[int(face_index)]]
        triangle = solver_module.hppfcl.TriangleP(*(np.asarray(vertex, dtype=float) for vertex in triangle_vertices))
        request = _material_collision_request(1, security_margin)
        if int(face_index) in failed_face_indices:
            # Resolve a finite face along its geometric normal, not the same arbitrary axis as the BVH query.
            face_normal = np.cross(triangle_vertices[1] - triangle_vertices[0], triangle_vertices[2] - triangle_vertices[0])
            if not np.all(np.isfinite(face_normal)) or not np.any(face_normal): raise ValueError("Surface-witness refinement requires a nondegenerate triangle")
            request.gjk_initial_guess = solver_module.hppfcl.GJKInitialGuess.CachedGuess
            request.cached_gjk_guess = rotation.T @ np.asarray(obj["exact_transform"].getRotation()) @ face_normal
        result = solver_module.hppfcl.CollisionResult()
        _clear_floating_flags("surface-witness unresolved-face refinement")
        solver_module.hppfcl.collide(compiled.shape, solver_module.hppfcl.Transform3f(rotation, translation), triangle, obj["exact_transform"], request, result)
        flags_or |= int(geometry_module._FENV.fetestexcept(geometry_module.FE_FATAL))
        geometry_module._FENV.feclearexcept(geometry_module.FE_FATAL)
        contacts = _material_contacts_within_margin(result, security_margin)
        if not contacts:
            dropped += 1
            continue
        contact = min(contacts, key=lambda value: float(value.penetration_depth))
        normal = np.asarray(contact.normal, dtype=float).reshape(3)
        normal_norm = float(np.linalg.norm(normal))
        signed_distance = float(contact.penetration_depth)
        witness = np.asarray(contact.getNearestPoint1(), dtype=float).reshape(3)
        if signed_distance == -np.finfo(float).max or not np.isfinite(signed_distance) or signed_distance > np.nextafter(float(security_margin), np.inf) or not np.isfinite(normal_norm) or normal_norm <= 0.0 or not np.all(np.isfinite(witness)):
            raise FloatingPointError("Surface-witness face refinement returned an invalid contact")
        refined_faces.append(int(face_index))
        refined_witnesses.append(witness)
        refined_normals.append(normal / normal_norm)
        refined_distances.append(signed_distance)
    count = len(refined_faces)
    return np.asarray(refined_faces, dtype=np.int64), np.asarray(refined_witnesses, dtype=float).reshape(count, 3), np.asarray(refined_normals, dtype=float).reshape(count, 3), np.asarray(refined_distances, dtype=float), int(dropped), int(flags_or)


def _discover_exact_faces_with_lower_bound(compiled, rotation: Array, translation: Array, obj: dict, *, security_margin: float) -> tuple[Array, Array, Array, Array, int, int, int, bool, int, float]:
    object_geometry = obj["exact_geometry"]
    margin = float(security_margin)
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError("Surface-witness discovery margin must be finite and nonnegative")
    request = _material_collision_request(int(np.asarray(object_geometry["faces"]).shape[0]), margin)
    result = solver_module.hppfcl.CollisionResult()
    _clear_floating_flags("surface-witness exact intersection discovery")
    solver_module.hppfcl.collide(compiled.shape, solver_module.hppfcl.Transform3f(rotation, translation), object_geometry["bvh"], obj["exact_transform"], request, result)
    internal_flags = int(geometry_module._FENV.fetestexcept(geometry_module.FE_FATAL))
    geometry_module._FENV.feclearexcept(geometry_module.FE_FATAL)
    distance_lower_bound = float(result.distance_lower_bound)
    if not np.isfinite(distance_lower_bound):
        raise FloatingPointError("Surface-witness discovery returned a non-finite distance lower bound")
    contacts = _material_contacts_within_margin(result, security_margin)
    object_face_count = int(np.asarray(object_geometry["faces"]).shape[0])
    if contacts:
        raw_faces = np.fromiter((int(contact.b2) for contact in contacts), dtype=np.int64, count=len(contacts))
        raw_depths = np.fromiter((float(contact.penetration_depth) for contact in contacts), dtype=float, count=len(contacts))
        raw_normals = np.asarray([np.asarray(contact.normal, dtype=float).reshape(3) for contact in contacts], dtype=float).reshape(-1, 3)
        raw_robot_witnesses = np.asarray([np.asarray(contact.getNearestPoint1(), dtype=float).reshape(3) for contact in contacts], dtype=float).reshape(-1, 3)
        normal_norms = np.linalg.norm(raw_normals, axis=1)
        if np.any((raw_faces < 0) | (raw_faces >= object_face_count)) or not np.all(np.isfinite(raw_depths)) or np.any(raw_depths > np.nextafter(margin, np.inf)):
            raise RuntimeError("Surface-witness discovery returned an invalid near object face")
        valid = raw_depths != -np.finfo(float).max
        if not np.all(np.isfinite(raw_normals[valid])) or np.any(normal_norms[valid] <= 0.0) or not np.all(np.isfinite(raw_robot_witnesses[valid])):
            raise FloatingPointError("Surface-witness discovery returned a non-finite contact axis or robot witness")
        resolved = np.zeros(raw_depths.shape, dtype=bool)
        resolved[valid] = _resolved_contact_mask(raw_depths[valid], request) & _finite_face_witness_mask(obj, raw_faces[valid], raw_robot_witnesses[valid], raw_normals[valid] / normal_norms[valid, None], raw_depths[valid], request)
        unresolved_faces = raw_faces[~resolved]
        refined_faces, refined_witnesses, refined_normals, refined_depths, dropped_refinements, refinement_flags = _refine_unresolved_faces(compiled, rotation, translation, obj, unresolved_faces, margin, failed_face_indices=raw_faces[~valid]) if unresolved_faces.size else (np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float), 0, 0)
        refinement_count = int(np.unique(unresolved_faces).size)
        raw_faces = np.concatenate((raw_faces[resolved], refined_faces))
        raw_depths = np.concatenate((raw_depths[resolved], refined_depths))
        raw_normals = np.concatenate((raw_normals[resolved], refined_normals), axis=0)
        raw_robot_witnesses = np.concatenate((raw_robot_witnesses[resolved], refined_witnesses), axis=0)
        normal_norms = np.linalg.norm(raw_normals, axis=1)
        raw_normals /= normal_norms[:, None]
        order = np.lexsort((raw_depths, raw_faces))
        first = np.concatenate((np.ones((1,), dtype=bool), raw_faces[order][1:] != raw_faces[order][:-1])) if order.size else np.zeros((0,), dtype=bool)
        selected = order[first]
        face_indices, signed_depths, contact_normals, selected_robot_witnesses = raw_faces[selected], raw_depths[selected], raw_normals[selected], raw_robot_witnesses[selected]
    else:
        face_indices, signed_depths = np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=float)
        contact_normals, selected_robot_witnesses = np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=float)
        refinement_count = dropped_refinements = refinement_flags = 0
    extraction_flags = int(geometry_module._FENV.fetestexcept(geometry_module.FE_FATAL))
    geometry_module._FENV.feclearexcept(geometry_module.FE_FATAL)
    return face_indices, selected_robot_witnesses, contact_normals, signed_depths, int(len(raw_faces) - len(face_indices)) if contacts else 0, refinement_count, dropped_refinements, bool(len(contacts) >= object_face_count), int(internal_flags | extraction_flags | refinement_flags), distance_lower_bound


def _contact_witness_pair_linearization(robot_witnesses_world: Array, contact_normals_world: Array, rigid_basis, face_indices: Array, exact_signed_depths: Array, *, smoothmax_temperature: float, target_clearance: float = 0.0) -> SurfaceWitnessPairLinearization | None:
    """Build the O(K) derivative of the K exact finite-face separations."""

    faces = np.asarray(face_indices, dtype=np.int64).reshape(-1)
    signed = np.asarray(exact_signed_depths, dtype=float).reshape(-1)
    witnesses = np.asarray(robot_witnesses_world, dtype=float).reshape(-1, 3)
    contact_normals = np.asarray(contact_normals_world, dtype=float).reshape(-1, 3)
    if faces.shape != signed.shape or witnesses.shape != (len(faces), 3) or contact_normals.shape != witnesses.shape or not all(np.all(np.isfinite(values)) for values in (signed, witnesses, contact_normals)):
        raise ValueError("Contact-witness material inputs are inconsistent")
    if not faces.size:
        return None
    normal_norms = np.linalg.norm(contact_normals, axis=1)
    if np.any(normal_norms <= np.finfo(float).eps):
        raise FloatingPointError("Contact-witness material separation has an undefined normal")
    distance_gradients = -contact_normals / normal_norms[:, None]
    origin, position_jacobian, angular_jacobian = rigid_basis
    angular_gradients = np.cross(witnesses - np.asarray(origin, dtype=float).reshape(1, 3), distance_gradients)
    distance_jacobians = np.einsum("fi,ij->fj", distance_gradients, np.asarray(position_jacobian, dtype=float), optimize=False) + np.einsum("fi,ij->fj", angular_gradients, np.asarray(angular_jacobian, dtype=float), optimize=False)
    if not np.all(np.isfinite(distance_jacobians)):
        raise FloatingPointError("Contact-witness material Jacobian is non-finite")
    exact_penetration = float(np.max(np.maximum(-signed, 0.0), initial=0.0))
    persistent_bytes = int(signed.nbytes + distance_jacobians.nbytes + distance_gradients.nbytes + witnesses.nbytes)
    return SurfaceWitnessPairLinearization(base_signed_distances=_readonly(signed, float, signed.shape), distance_jacobians=_readonly(distance_jacobians, float, distance_jacobians.shape), support_normals_world=_readonly(distance_gradients, float, distance_gradients.shape), robot_witness_points_world=_readonly(witnesses, float, witnesses.shape), tau=float(smoothmax_temperature), candidate_point_count=int(faces.size), near_point_count=int(faces.size), penetrating_point_count=int(np.count_nonzero(signed < 0.0)), exact_face_count=int(faces.size), exact_anchor_penetration_m=exact_penetration, persistent_bytes=persistent_bytes, target_clearance=float(target_clearance))


class AcceptedStateMaterialSoftTask(_AcceptedStateMaterialSoftTaskBase):
    """One continuous exact surface-witness penetration envelope per pair."""

    def __init__(self, provider, *, material_distance_scale: float, material_priority: float, material_pair_costs: Array | None = None) -> None:
        super().__init__(provider, material_distance_scale=material_distance_scale, material_priority=material_priority)
        smoothmax_temperature = float(getattr(provider, "material_smoothmax_temperature", np.nan))
        if not np.isfinite(smoothmax_temperature) or smoothmax_temperature <= 0.0:
            raise ValueError("Surface-witness material provider has no positive smooth-max temperature")
        self.smoothmax_temperature = smoothmax_temperature
        if material_pair_costs is not None:
            pair_costs = np.asarray(material_pair_costs, dtype=float).reshape(-1)
            if pair_costs.shape != self._policy_cost.shape or not np.all(np.isfinite(pair_costs)) or np.any(pair_costs < 0.0) or not np.any(pair_costs > 0.0):
                raise ValueError("Surface-witness material pair costs are invalid")
            self._policy_cost = _readonly(pair_costs, float, pair_costs.shape)
        self._material_row_mask = material_surface_pair_mask(provider)
        if not np.any(self._material_row_mask):
            raise ValueError("Surface-witness material task requires an open surface or a legal contact pair")
        pair_object_indices = np.asarray([object_idx for _, object_idx in self.pair_keys], dtype=np.int64)
        material_object_indices = np.unique(pair_object_indices[self._material_row_mask])
        self._material_object_indices = _readonly(material_object_indices, np.int64, material_object_indices.shape)
        self._separation_certificates: dict[int, PairSeparationCertificate] = {}
        self._material_reference_cost = np.asarray(self._policy_cost, dtype=float).copy()
        self._policy_cost = _readonly(np.where(self._material_row_mask, self._material_reference_cost, 0.0), float, self._material_reference_cost.shape)
        self.cost = self._policy_cost.copy()
        self.cost.setflags(write=False)
        self._context_rows = np.flatnonzero(self._material_row_mask)
        self._pair_target_clearances = _readonly(np.zeros((len(self.pair_keys),), dtype=float), float, (len(self.pair_keys),))
        material_target_rows = np.flatnonzero(self._material_row_mask)
        self.material_discovery_margin = float(np.max(self._pair_target_clearances[material_target_rows], initial=0.0))
        if not np.isfinite(self.material_discovery_margin) or self.material_discovery_margin < 0.0:
            raise ValueError("Surface-witness material discovery margin is invalid")
        self.tau = self.material_discovery_margin
        zero_target_rows = np.flatnonzero(self._material_row_mask & (self._pair_target_clearances == 0.0))
        self._last_near_rows = np.zeros((0,), dtype=np.int64)
        watertight_rows = np.asarray([bool(provider._objects[int(object_idx)].get("is_watertight", False)) for _, object_idx in self.pair_keys], dtype=bool)
        self._stats.update(material_object_count=int(material_object_indices.size), material_pair_count=int(material_target_rows.size), material_open_surface_pair_count=int(np.count_nonzero(self._material_row_mask & ~watertight_rows)), material_legal_contact_pair_count=int(np.count_nonzero(self._material_row_mask & watertight_rows)), material_target_rows=tuple(int(row) for row in material_target_rows.tolist()), material_target_clearances_m=tuple(float(self._pair_target_clearances[row]) for row in material_target_rows.tolist()), material_zero_target_pair_count=int(zero_target_rows.size), material_clearance_target_pair_count=int(np.count_nonzero(self._material_row_mask & (self._pair_target_clearances > 0.0))), material_distance_scale_m=float(self.material_distance_scale), material_discovery_margin_m=float(self.material_discovery_margin), material_smoothmax_temperature_m=float(self.smoothmax_temperature), material_candidate_witnesses=0, material_near_witnesses=0, material_penetrating_witnesses=0, material_represented_witnesses=0, material_union_boundary_contacts=0, material_internal_contacts_filtered=0, separation_certificate_tests=0, separation_certificate_hits=0, separation_certificate_bvh_traversals_avoided=0, numerically_refined_contacts=0, numerically_refined_faces_dropped=0, witness_local_model_persistent_bytes=0, max_witness_anchor_difference_m=0.0, voxel_sdf_broadphase_calls=0, voxel_sdf_broadphase_pair_tests=0, voxel_sdf_broadphase_pairs_culled=0, voxel_sdf_broadphase_points=0, voxel_sdf_broadphase_s=0.0, voxel_sdf_broadphase_max_error_m=0.0, qp_objective_evaluations=0)

    def begin_solve(self, active_mj_v) -> None:
        super().begin_solve(active_mj_v)
        self._context_rows = self._context_rows[self._material_row_mask[self._context_rows] & (self.cost[self._context_rows] > 0.0)]

    def audit_legacy_cost(self, legacy_tasks) -> None:
        tasks = tuple(legacy_tasks)
        if len(tasks) > 1:
            raise RuntimeError("Material-soft solve has multiple same-provider legacy exact tasks")
        if not np.array_equal(np.asarray(self.cost, dtype=float), self._policy_cost):
            raise RuntimeError("Material-soft task cost changed after construction")
        if tasks:
            values = np.asarray(getattr(tasks[0], "cost", None), dtype=float)
            if values.shape != self._material_reference_cost.shape or not np.all(np.isfinite(values)):
                raise ValueError("Legacy exact task has an invalid pair-cost contract")

    def partition_legacy_tasks(self, legacy_tasks) -> None:
        self.audit_legacy_cost(legacy_tasks)
        for task in tuple(legacy_tasks):
            task.set_material_excluded_rows(np.flatnonzero(self._material_row_mask))
            if not np.array_equal(np.asarray(task._material_excluded_row_mask, dtype=bool), self._material_row_mask):
                raise RuntimeError("Legacy exact task did not accept the material pair partition")

    def _near_rows(self, configuration) -> Array:
        rows = np.asarray(super()._near_rows(configuration), dtype=np.int64)
        if not rows.size:
            return rows
        geom_ids, object_indices = self.provider._pair_geom_ids[rows], self.provider._pair_object_indices[rows]
        rotations = np.asarray(configuration.data.geom_xmat[geom_ids], dtype=float).reshape(-1, 3, 3)
        translations = np.asarray(configuration.data.geom_xpos[geom_ids], dtype=float).reshape(-1, 3)
        centers = translations + np.einsum("nij,nj->ni", rotations, self._pair_local_aabb_centers[rows], optimize=False)
        radii, keep = self._pair_local_bounding_sphere_radii[rows], np.ones((len(rows),), dtype=bool)
        for object_idx in np.unique(object_indices).tolist():
            mask = object_indices == int(object_idx)
            sdf = self.provider._objects[int(object_idx)]["sdf"]
            if not bool(getattr(sdf, "_component_union_winding", False)):
                continue
            started = time.perf_counter()
            signed_clearance, grid_error = sdf.voxel_union_surface_broadphase_world(centers[mask])
            if np.asarray(signed_clearance).shape != (int(np.count_nonzero(mask)),):
                raise RuntimeError("Voxel-union broad phase returned an invalid signed-clearance shape")
            keep[mask] = np.asarray(signed_clearance, dtype=float) <= np.nextafter(radii[mask] + self.material_discovery_margin + float(grid_error), np.inf)
            self._stats["voxel_sdf_broadphase_calls"] += 1
            self._stats["voxel_sdf_broadphase_pair_tests"] += int(np.count_nonzero(mask))
            self._stats["voxel_sdf_broadphase_points"] += int(np.count_nonzero(mask))
            self._stats["voxel_sdf_broadphase_s"] += float(time.perf_counter() - started)
            self._stats["voxel_sdf_broadphase_max_error_m"] = max(float(self._stats["voxel_sdf_broadphase_max_error_m"]), float(grid_error))
        self._stats["voxel_sdf_broadphase_pairs_culled"] += int(len(rows) - np.count_nonzero(keep))
        return rows[keep]

    def _linearize_pair(self, configuration, row: int, compiled, rigid_basis) -> SurfaceWitnessPairLinearization | None:
        geom_id, object_idx = self.pair_keys[int(row)]
        obj = self.provider._objects[int(object_idx)]
        rotation = np.asarray(configuration.data.geom_xmat[int(geom_id)], dtype=float).reshape(3, 3)
        translation = np.asarray(configuration.data.geom_xpos[int(geom_id)], dtype=float).reshape(3)
        target_clearance = float(self._pair_target_clearances[int(row)])
        face_indices, robot_witnesses_world, contact_normals_world, exact_signed_depths, duplicate_contacts, refined_contacts, dropped_refinements, contact_capacity_saturated, internal_flags, distance_lower_bound = _discover_exact_faces_with_lower_bound(compiled, rotation, translation, obj, security_margin=max(float(self.material_discovery_margin), target_clearance))
        object_transform = obj["exact_transform"]
        if not face_indices.size and distance_lower_bound > 0.0:
            self._separation_certificates[int(row)] = PairSeparationCertificate(_readonly(rotation, float, (3, 3)), _readonly(translation, float, (3,)), _readonly(np.asarray(object_transform.getRotation(), dtype=float), float, (3, 3)), _readonly(np.asarray(object_transform.getTranslation(), dtype=float), float, (3,)), id(obj["exact_geometry"]["bvh"]), float(distance_lower_bound))
        else:
            self._separation_certificates.pop(int(row), None)
        raw_face_count = int(face_indices.size)
        material_surface = _material_surface_contact_mask(obj, robot_witnesses_world, contact_normals_world, exact_signed_depths)
        face_indices, robot_witnesses_world, contact_normals_world, exact_signed_depths = face_indices[material_surface], robot_witnesses_world[material_surface], contact_normals_world[material_surface], exact_signed_depths[material_surface]
        exact_penetration = float(np.max(np.maximum(-exact_signed_depths, 0.0), initial=0.0))
        self._stats["near_pair_bvh_traversals"] += 1
        self._stats["contact_bearing_pairs"] += int(face_indices.size > 0)
        self._stats["face_features"] += int(face_indices.size)
        self._stats["raw_contacts"] += int(raw_face_count + duplicate_contacts)
        self._stats["duplicate_contacts"] += duplicate_contacts
        self._stats["numerically_refined_contacts"] += refined_contacts
        self._stats["numerically_refined_faces_dropped"] += dropped_refinements
        self._stats["contact_capacity_saturated_traversals"] += int(contact_capacity_saturated)
        self._stats["hppfcl_internal_flagged_traversals"] += int(internal_flags != 0)
        self._stats["hppfcl_internal_floating_flags_or"] = int(self._stats["hppfcl_internal_floating_flags_or"]) | internal_flags
        self._stats["material_union_boundary_contacts"] += int(face_indices.size) if bool(getattr(obj.get("sdf"), "_component_union_winding", False)) else 0
        self._stats["material_internal_contacts_filtered"] += int(raw_face_count - face_indices.size)
        self._stats["max_faces_per_pair"] = max(int(self._stats["max_faces_per_pair"]), int(face_indices.size))
        self._stats["max_anchor_face_penetration_m"] = max(float(self._stats["max_anchor_face_penetration_m"]), exact_penetration)
        self._stats["penetrating_face_features"] += int(np.count_nonzero(exact_signed_depths < 0.0))
        if not face_indices.size:
            return None
        signed = np.asarray(exact_signed_depths, dtype=float)
        candidate_count = int(len(signed))
        pair = _contact_witness_pair_linearization(robot_witnesses_world, contact_normals_world, rigid_basis, face_indices, signed, smoothmax_temperature=float(self.smoothmax_temperature), target_clearance=target_clearance)
        if pair is None:
            raise RuntimeError("Contact-witness linearization lost a non-empty exact face set")
        penetrating_count = int(np.count_nonzero(signed < 0.0))
        persistent_bytes = int(pair.persistent_bytes)
        self._stats["material_candidate_witnesses"] += candidate_count
        self._stats["material_near_witnesses"] += int(len(signed))
        self._stats["material_penetrating_witnesses"] += penetrating_count
        self._stats["witness_local_model_persistent_bytes"] += persistent_bytes
        maximum_witness_depth = float(np.max(np.maximum(-signed, 0.0), initial=0.0))
        self._stats["max_witness_anchor_difference_m"] = max(float(self._stats["max_witness_anchor_difference_m"]), abs(maximum_witness_depth - exact_penetration))
        return pair

    def _certificate_keeps_pair_separated(self, configuration, row: int) -> bool:
        certificate = self._separation_certificates.get(int(row))
        if certificate is None:
            return False
        self._stats["separation_certificate_tests"] += 1
        geom_id, object_idx = self.pair_keys[int(row)]
        obj, transform = self.provider._objects[int(object_idx)], self.provider._objects[int(object_idx)]["exact_transform"]
        object_rotation, object_translation = np.asarray(transform.getRotation(), dtype=float).reshape(3, 3), np.asarray(transform.getTranslation(), dtype=float).reshape(3)
        if id(obj["exact_geometry"]["bvh"]) != certificate.object_bvh_identity or not np.array_equal(object_rotation, certificate.object_rotation) or not np.array_equal(object_translation, certificate.object_translation):
            self._separation_certificates.pop(int(row), None)
            return False
        rotation = np.asarray(configuration.data.geom_xmat[int(geom_id)], dtype=float).reshape(3, 3)
        translation = np.asarray(configuration.data.geom_xpos[int(geom_id)], dtype=float).reshape(3)
        local_center, radius = self._pair_local_aabb_centers[int(row)], float(self._pair_local_bounding_sphere_radii[int(row)])
        previous_center = certificate.robot_rotation @ local_center + certificate.robot_translation
        current_center = rotation @ local_center + translation
        displacement_bound = float(np.linalg.norm(current_center - previous_center) + radius * np.linalg.norm(rotation - certificate.robot_rotation))
        if not np.isfinite(displacement_bound):
            raise FloatingPointError("Material separation-certificate motion bound is non-finite")
        separated = bool(displacement_bound < certificate.distance_lower_bound)
        if separated:
            self._stats["separation_certificate_hits"] += 1
            self._stats["separation_certificate_bvh_traversals_avoided"] += 1
        else:
            self._separation_certificates.pop(int(row), None)
        return separated

    def prepare_outer_state(self, configuration) -> None:
        q = np.asarray(configuration.q, dtype=float).reshape(int(self.model.nq))
        if not np.all(np.isfinite(q)):
            raise FloatingPointError("Surface-witness accepted outer configuration is non-finite")
        key = (self._context_signature, q.tobytes())
        self._stats["prepare_calls"] += 1
        if key == self._prepared_key:
            self._stats["prepare_cache_hits"] += 1
            return
        started = time.perf_counter()
        _clear_floating_flags("surface-witness accepted-state broad phase")
        near_rows = self._near_rows(configuration)
        _check_floating_flags("Surface-witness accepted-state broad phase")
        self._last_near_rows = np.asarray(near_rows, dtype=np.int64).copy()
        pairs, rigid_bases = {}, {}
        for row in near_rows.tolist():
            if self._certificate_keeps_pair_separated(configuration, int(row)):
                continue
            geom_id, _ = self.pair_keys[int(row)]
            compiled = self._compiled_shapes.get(int(geom_id))
            if compiled is None:
                compiled, cache_hit = _compiled_surface_shape(self.provider, int(geom_id))
                self._compiled_shapes[int(geom_id)] = compiled
                self._stats["compiled_shape_cache_hits" if cache_hit else "compiled_shape_builds"] += 1
            if geom_id not in rigid_bases:
                rigid_bases[geom_id] = self._rigid_jacobian_basis(configuration, int(geom_id))
            pair = self._linearize_pair(configuration, int(row), compiled, rigid_bases[geom_id])
            if pair is not None:
                pairs[int(row)] = pair
        error = np.zeros((len(self.pair_keys),), dtype=float)
        jacobian = np.zeros((len(self.pair_keys), int(self.model.nv)), dtype=float)
        for row, pair in pairs.items():
            evaluation = pair.evaluate()
            error[int(row)], jacobian[int(row)] = evaluation.error, evaluation.error_jacobian
            self._stats["material_represented_witnesses"] += int(evaluation.represented_point_count)
            self._stats["max_anchor_penetration_m"] = max(float(self._stats["max_anchor_penetration_m"]), evaluation.penetration)
        if not np.all(np.isfinite(error)) or not np.all(np.isfinite(jacobian)):
            raise FloatingPointError("Surface-witness anchor local model is non-finite")
        self._pair_linearizations, self._anchor_pair_error, self._anchor_pair_jacobian = pairs, error, jacobian
        self._anchor_q, self._prepared_key, self._eval_cache_q = q.copy(), key, None
        self._stats["outer_state_preparations"] += 1
        self._stats["outer_geometry_s"] += float(time.perf_counter() - started)

    def _evaluate_local_model(self, configuration) -> tuple[Array, Array]:
        if self._anchor_q is None:
            self.prepare_outer_state(configuration)
        q = np.asarray(configuration.q, dtype=float).reshape(int(self.model.nq))
        if self._eval_cache_q is not None and np.array_equal(q, self._eval_cache_q):
            self._stats["local_model_cache_hits"] += 1
            return self._eval_cache_error.copy(), self._eval_cache_jacobian.copy()
        started = time.perf_counter()
        delta = np.empty((int(self.model.nv),), dtype=float)
        solver_module.mujoco.mj_differentiatePos(self.model, delta, 1.0, self._anchor_q, q)
        if not np.all(np.isfinite(delta)):
            raise FloatingPointError("Surface-witness tangent displacement is non-finite")
        error = np.zeros((len(self.pair_keys),), dtype=float)
        jacobian = np.zeros((len(self.pair_keys), int(self.model.nv)), dtype=float)
        for row, pair in self._pair_linearizations.items():
            evaluation = pair.evaluate(delta)
            error[int(row)], jacobian[int(row)] = evaluation.error, evaluation.error_jacobian
        if not np.all(np.isfinite(error)) or not np.all(np.isfinite(jacobian)):
            raise FloatingPointError("Surface-witness frozen local model is non-finite")
        self._eval_cache_q, self._eval_cache_error, self._eval_cache_jacobian = q.copy(), error, jacobian
        self._stats["local_model_evaluations"] += 1
        self._stats["local_model_s"] += float(time.perf_counter() - started)
        self._stats["trial_state_evaluations"] += int(not np.array_equal(q, self._anchor_q))
        return error.copy(), jacobian.copy()

    def compute_qp_objective(self, configuration):
        self._stats["qp_objective_evaluations"] += 1
        return super().compute_qp_objective(configuration)


__all__ = ("AcceptedStateMaterialSoftTask", "SurfaceWitnessPairLinearization", "has_material_surface_pairs", "material_surface_pair_mask")
