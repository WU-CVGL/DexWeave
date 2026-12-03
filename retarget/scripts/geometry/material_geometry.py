"""Geometry decoded from MuJoCo's compiled robot collision hulls.

Material queries use convex--triangle BVH traversal; self-collision queries
retain signed convex distance and contact normal from the same query.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import hppfcl
from geometry._collision_batch import convex_distances
import mujoco
import numpy as np


Array = np.ndarray
COLLISION_QUERY_TOLERANCE_M = 1e-5  # Geometric iteration accuracy; independent of boundary comparison epsilon.

FE_INVALID = 0x01
FE_DIVBYZERO = 0x04
FE_OVERFLOW = 0x08
FE_FATAL = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW
_FENV = ctypes.CDLL(None)
_FENV.feclearexcept.argtypes = (ctypes.c_int,)
_FENV.feclearexcept.restype = ctypes.c_int
_FENV.fetestexcept.argtypes = (ctypes.c_int,)
_FENV.fetestexcept.restype = ctypes.c_int


def _readonly(values: Array, dtype: np.dtype, shape: tuple[int, ...]) -> Array:
    output = np.array(values, dtype=dtype, copy=True).reshape(shape)
    output.setflags(write=False)
    return output


@dataclass(frozen=True)
class CompiledConvex:
    """An HPP-FCL convex decoded from MuJoCo's compiled collision graph."""

    geom_id: int
    vertices: Array
    faces: Array
    shape: hppfcl.Convex
    local_face_normals: Array | None = None
    edge_vertex_indices: Array | None = None
    local_com: Array | None = None
    local_bounding_radius: float | None = None
    geom_type: int = -1
    primitive_size: Array | None = None


@dataclass(frozen=True)
class SmoothMaxEnvelope:
    penetration: float
    penetration_weights: Array


def mujoco_compiled_convex(model: mujoco.MjModel, geom_id: int) -> CompiledConvex:
    """Decode MuJoCo's compiled collision hull without rebuilding a hull.

    ``mesh_vert`` and ``mesh_face`` retain the compiled render/input mesh and
    are not necessarily convex.  MuJoCo stores the QHull topology used by its
    runtime convex collision support function in ``mesh_graph``.  The graph's
    ``vert_globalid`` and ``face_globalid`` arrays are decoded here verbatim;
    only their indices are compacted for HPP-FCL.
    """

    geom_id = int(geom_id)
    if geom_id < 0 or geom_id >= int(model.ngeom):
        raise IndexError("MuJoCo geom id is out of range")
    if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
        raise TypeError("Material soft geometry requires a MuJoCo compiled mesh geom")
    mesh_id = int(model.geom_dataid[geom_id])
    if mesh_id < 0 or mesh_id >= int(model.nmesh):
        raise ValueError("MuJoCo mesh geom has an invalid mesh id")
    vertex_start, vertex_count = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    raw_vertices = np.asarray(model.mesh_vert[vertex_start : vertex_start + vertex_count], dtype=float).reshape(vertex_count, 3)
    graph_address = int(model.mesh_graphadr[mesh_id])
    graph = np.asarray(model.mesh_graph, dtype=np.int64).reshape(-1)
    if vertex_count < 4 or not np.all(np.isfinite(raw_vertices)):
        raise ValueError("MuJoCo compiled mesh vertices are invalid")
    if graph_address < 0 or graph_address + 2 > graph.size:
        raise ValueError("MuJoCo mesh has no valid compiled collision graph")
    hull_vertex_count, hull_face_count = (int(value) for value in graph[graph_address : graph_address + 2])
    if hull_vertex_count < 4 or hull_face_count < 4:
        raise ValueError("MuJoCo compiled collision graph is not a three-dimensional convex hull")
    graph_length = 2 + 3 * hull_vertex_count + 6 * hull_face_count
    graph_end = graph_address + graph_length
    if graph_end > graph.size:
        raise ValueError("MuJoCo compiled collision graph is truncated")
    later_addresses = np.asarray(model.mesh_graphadr, dtype=np.int64).reshape(-1)
    later_addresses = later_addresses[later_addresses > graph_address]
    stored_graph_end = int(np.min(later_addresses)) if later_addresses.size else int(graph.size)
    if graph_end != stored_graph_end:
        raise ValueError("MuJoCo compiled collision graph length does not match its stored segment")
    segment = graph[graph_address:graph_end]
    vertex_edge_addresses = segment[2 : 2 + hull_vertex_count]
    vertex_global_ids = segment[2 + hull_vertex_count : 2 + 2 * hull_vertex_count]
    edge_local_ids = segment[2 + 2 * hull_vertex_count : 2 + 3 * hull_vertex_count + 3 * hull_face_count]
    face_global_ids = segment[2 + 3 * hull_vertex_count + 3 * hull_face_count :].reshape(hull_face_count, 3)
    if vertex_edge_addresses[0] != 0 or np.any(np.diff(vertex_edge_addresses) <= 0) or np.any(vertex_edge_addresses < 0) or np.any(vertex_edge_addresses >= edge_local_ids.size):
        raise ValueError("MuJoCo compiled collision graph has invalid vertex-edge addresses")
    edge_ends = np.concatenate((vertex_edge_addresses[1:], np.asarray((edge_local_ids.size,), dtype=np.int64)))
    graph_neighbours = []
    for vertex_index, (edge_start, edge_end) in enumerate(zip(vertex_edge_addresses.tolist(), edge_ends.tolist())):
        neighbours = edge_local_ids[int(edge_start) : int(edge_end)]
        if neighbours.size < 2 or int(neighbours[-1]) != -1 or np.any(neighbours[:-1] < 0) or np.any(neighbours[:-1] >= hull_vertex_count) or np.any(neighbours[:-1] == vertex_index) or np.unique(neighbours[:-1]).size != neighbours.size - 1:
            raise ValueError("MuJoCo compiled collision graph has an invalid hull adjacency list")
        graph_neighbours.append(frozenset(int(value) for value in neighbours[:-1]))
    if any(vertex_index not in graph_neighbours[neighbour] for vertex_index, neighbours in enumerate(graph_neighbours) for neighbour in neighbours):
        raise ValueError("MuJoCo compiled collision graph adjacency is not symmetric")
    if np.unique(vertex_global_ids).size != hull_vertex_count or np.any(vertex_global_ids < 0) or np.any(vertex_global_ids >= vertex_count):
        raise ValueError("MuJoCo compiled collision graph has invalid hull vertex ids")
    if np.any(face_global_ids < 0) or np.any(face_global_ids >= vertex_count):
        raise ValueError("MuJoCo compiled collision graph has out-of-range hull face ids")
    inverse_vertex_ids = np.full((vertex_count,), -1, dtype=np.int64)
    inverse_vertex_ids[vertex_global_ids] = np.arange(hull_vertex_count, dtype=np.int64)
    faces = inverse_vertex_ids[face_global_ids]
    vertices = raw_vertices[vertex_global_ids]
    if np.any(faces < 0) or np.unique(face_global_ids).size != hull_vertex_count or np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0):
        raise ValueError("MuJoCo compiled collision graph has invalid hull faces")
    directed_edges = np.concatenate((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]), axis=0)
    edge_incidence: dict[tuple[int, int], list[tuple[int, int]]] = {}
    face_neighbours = [set() for _ in range(hull_vertex_count)]
    for first, second in directed_edges.tolist():
        first, second = int(first), int(second)
        edge_incidence.setdefault(tuple(sorted((first, second))), []).append((first, second))
        face_neighbours[first].add(second)
        face_neighbours[second].add(first)
    if any(len(orientations) != 2 or orientations[0] != orientations[1][::-1] for orientations in edge_incidence.values()):
        raise ValueError("MuJoCo compiled collision graph faces are not a closed oriented two-manifold")
    if hull_vertex_count - len(edge_incidence) + hull_face_count != 2 or any(frozenset(neighbours) != graph_neighbours[index] for index, neighbours in enumerate(face_neighbours)):
        raise ValueError("MuJoCo compiled collision graph topology is inconsistent")
    vertices = _readonly(vertices, float, (hull_vertex_count, 3))
    faces = _readonly(faces, np.int64, (hull_face_count, 3))
    points, triangles = hppfcl.StdVec_Vec3s(), hppfcl.StdVec_Triangle()
    for vertex in vertices:
        points.append(np.asarray(vertex, dtype=float))
    for face in faces:
        triangles.append(hppfcl.Triangle(int(face[0]), int(face[1]), int(face[2])))
    shape = hppfcl.Convex(points, triangles)
    shape.computeLocalAABB()
    shape_lower = np.asarray(shape.aabb_local.min_, dtype=float).reshape(3)
    shape_upper = np.asarray(shape.aabb_local.max_, dtype=float).reshape(3)
    shape_volume = float(shape.computeVolume())
    shape_center = np.asarray(shape.computeCOM(), dtype=float).reshape(3)
    if not np.all(np.isfinite(shape_lower)) or not np.all(np.isfinite(shape_upper)) or np.any(shape_lower > shape_upper) or not np.isfinite(shape_volume) or shape_volume <= 0.0 or not np.all(np.isfinite(shape_center)):
        raise ValueError("HPP-FCL rejected the compiled collision graph's finite convex volume contract")
    if any(frozenset(int(value) for value in shape.neighbors(vertex_index)) != graph_neighbours[vertex_index] for vertex_index in range(hull_vertex_count)):
        raise ValueError("HPP-FCL convex adjacency does not preserve MuJoCo's compiled collision graph")
    face_crosses = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    face_norms = np.linalg.norm(face_crosses, axis=1)
    valid_face_normals = face_norms > 0.0
    local_face_normals = np.zeros(face_crosses.shape, dtype=float)
    local_face_normals[valid_face_normals] = face_crosses[valid_face_normals] / face_norms[valid_face_normals, None]
    face_indices_by_edge: dict[tuple[int, int], list[int]] = {}
    for face_index, face in enumerate(faces.tolist()):
        for first, second in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            face_indices_by_edge.setdefault(tuple(sorted((int(first), int(second)))), []).append(int(face_index))
    true_edges = []
    for edge, incident_faces in face_indices_by_edge.items():
        if len(incident_faces) != 2:
            raise ValueError("MuJoCo compiled collision graph edge has invalid face incidence")
        first_normal, second_normal = local_face_normals[np.asarray(incident_faces, dtype=int)]
        if not np.any(first_normal) or not np.any(second_normal) or 1.0 - abs(float(np.dot(first_normal, second_normal))) > np.sqrt(np.finfo(float).eps):
            true_edges.append(edge)
    edge_vertex_indices = np.asarray(true_edges, dtype=np.int64).reshape(-1, 2)
    return CompiledConvex(
        geom_id=geom_id,
        vertices=vertices,
        faces=faces,
        shape=shape,
        local_face_normals=_readonly(local_face_normals, float, local_face_normals.shape),
        edge_vertex_indices=_readonly(edge_vertex_indices, np.int64, edge_vertex_indices.shape),
        local_com=_readonly(shape_center, float, (3,)),
        local_bounding_radius=float(np.max(np.linalg.norm(vertices - shape_center, axis=1))),
        geom_type=int(mujoco.mjtGeom.mjGEOM_MESH),
    )


def _zero_anchored_smooth_max_arrays(penetrations: Array, tau: float) -> tuple[float, Array]:
    values = np.asarray(penetrations, dtype=float).reshape(-1)
    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError("Smooth-max temperature must be finite and positive")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("Face penetrations must be finite and non-negative")
    weights = np.zeros(values.shape, dtype=float)
    positive = values > 0.0
    if not np.any(positive):
        return 0.0, weights
    if int(np.count_nonzero(positive)) == 1:
        weights[positive] = 1.0
        return float(values[positive][0]), weights
    scaled = values[positive] / tau
    log_lifted = scaled + np.log(-np.expm1(-scaled))
    maximum = float(np.max(log_lifted))
    log_norm = maximum + 0.5 * float(np.log(np.sum(np.exp(2.0 * (log_lifted - maximum)))))
    log_one_plus_norm = max(0.0, log_norm) + float(np.log1p(np.exp(-abs(log_norm))))
    penetration = tau * log_one_plus_norm
    log_weights = (log_lifted - log_norm) + (scaled - log_one_plus_norm)
    representable = log_weights >= float(np.log(np.finfo(float).tiny))
    positive_indices = np.flatnonzero(positive)
    weights[positive_indices[representable]] = np.exp(log_weights[representable])
    if not np.isfinite(penetration) or not np.all(np.isfinite(weights)):
        raise FloatingPointError("Smooth-max envelope is non-finite")
    return float(penetration), weights


def zero_anchored_smooth_max(penetrations: Array, tau: float) -> SmoothMaxEnvelope:
    """Evaluate the zero-anchored lifted-L2 envelope in the log domain.

    For ``r_i = expm1(p_i / tau)`` this is
    ``P = tau * log1p(||r||_2)`` with
    ``dP/dp_i = r_i * exp(p_i / tau) / (||r||_2 * (1 + ||r||_2))``.
    """

    penetration, weights = _zero_anchored_smooth_max_arrays(penetrations, tau)
    return SmoothMaxEnvelope(penetration=penetration, penetration_weights=_readonly(weights, float, weights.shape))


__all__ = ("CompiledConvex", "mujoco_compiled_convex", "mujoco_collision_shape", "CompiledRobotContactGeometry", "zero_anchored_smooth_max")


def mujoco_collision_shape(model, geom_id: int):
    geom_type = int(model.geom_type[int(geom_id)])
    size = np.asarray(model.geom_size[int(geom_id)], dtype=float)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
        return mujoco_compiled_convex(model, geom_id).shape
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return hppfcl.Sphere(float(size[0]))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        return hppfcl.Box(2.0 * np.asarray(size[:3], dtype=float))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return hppfcl.Capsule(float(size[0]), 2.0 * float(size[1]))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return hppfcl.Cylinder(float(size[0]), 2.0 * float(size[1]))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return hppfcl.Ellipsoid(np.asarray(size[:3], dtype=float))
    geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id)) or f"geom_{int(geom_id)}"
    raise ValueError(f"Compiled robot collision does not support URDF geom {geom_name!r} of MuJoCo type {geom_type}")


_ROBOT_CONTACT_SHAPES = WeakKeyDictionary()


class CompiledRobotContactGeometry:
    """Signed distance and its normal on MuJoCo's compiled robot convexes."""
    def __init__(self, model, geom_ids, *, distance_tolerance):
        # The compiled URDF model is immutable; only shapes are shared, never query state.
        shapes = _ROBOT_CONTACT_SHAPES.setdefault(model, {})
        geom_ids = tuple(int(geom_id) for geom_id in geom_ids)
        for geom_id in geom_ids:
            if geom_id not in shapes: shapes[geom_id] = mujoco_collision_shape(model, geom_id)
        self.shapes = {geom_id: shapes[geom_id] for geom_id in geom_ids}
        self.request = hppfcl.DistanceRequest()
        self.request.enable_signed_distance = True
        self.request.gjk_tolerance = self.request.epa_tolerance = float(distance_tolerance)
        self.result = hppfcl.DistanceResult()
        self.query_count, self.internal_flags_or = 0, 0

    def query_many(self, data, pairs, distance_max):
        """Batch identical convex queries with one transform per participating geom."""
        pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        transforms = {int(geom): hppfcl.Transform3f(np.asarray(data.geom_xmat[geom]).reshape(3, 3), np.asarray(data.geom_xpos[geom])) for geom in np.unique(pairs)}
        _FENV.feclearexcept(FE_FATAL)
        distances, points, normals = convex_distances(self.shapes, transforms, pairs, self.request, self.result)
        self.internal_flags_or |= int(_FENV.fetestexcept(FE_FATAL))
        _FENV.feclearexcept(FE_FATAL)
        self.query_count += len(pairs)
        invalid = (distances == -np.finfo(float).max) | ~np.isfinite(distances) | ~np.isfinite(points).all(axis=1) | ~np.isfinite(normals).all(axis=1)
        if np.any(invalid): raise FloatingPointError(f'Compiled robot collision query failed for geom pairs {pairs[invalid].tolist()}: distances={distances[invalid].tolist()}')
        return np.minimum(distances, float(distance_max)), points, normals

    def query(self, data, left, right, distance_max, fromto, normal):
        distances, points, normals = self.query_many(data, ((left, right),), distance_max)
        fromto[:], normal[:] = points[0], normals[0]
        return float(distances[0])
