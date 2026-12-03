from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from robot.robot_semantics import RobotSemantics, load_robot_semantics


G1_OFFICIAL_TOE_POINT_LOCAL_M = (0.14, 0.0, -0.03)
LAFAN1_HARD_CONTACT_POINT_CONTRACT = "lafan1.scaled_toebase_source_heading_g1_official_toe_v1"


def _rx(angle: float) -> np.ndarray:
    c, s = np.cos(float(angle)), np.sin(float(angle))
    return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _ry(angle: float) -> np.ndarray:
    c, s = np.cos(float(angle)), np.sin(float(angle))
    return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rz(angle: float) -> np.ndarray:
    c, s = np.cos(float(angle)), np.sin(float(angle))
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _parse_vec(text: str | None, n: int, default: float = 0.0) -> np.ndarray:
    if not text:
        return np.full((n,), float(default), dtype=float)
    vals = [float(v) for v in str(text).split()]
    if len(vals) == 1 and n == 3:
        vals = vals * 3
    if len(vals) != n:
        raise ValueError(f"Expected {n} numeric values, got {text!r}")
    return np.asarray(vals, dtype=float)


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    r, p, y = [float(v) for v in np.asarray(rpy, dtype=float).reshape(3)]
    return _rz(y) @ _ry(p) @ _rx(r)


def _origin_transform(node: ET.Element | None) -> tuple[np.ndarray, np.ndarray]:
    if node is None:
        return np.zeros(3, dtype=float), np.eye(3, dtype=float)
    xyz = _parse_vec(node.get("xyz"), 3, default=0.0)
    rpy = _parse_vec(node.get("rpy"), 3, default=0.0)
    return xyz, _rpy_to_matrix(rpy)


def _transform_points(points: np.ndarray, origin: ET.Element | None) -> np.ndarray:
    xyz, rot = _origin_transform(origin)
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    return xyz[None, :] + pts @ rot.T


def _box_points(size_text: str) -> np.ndarray:
    sx, sy, sz = _parse_vec(size_text, 3)
    corners = []
    for x in (-0.5 * sx, 0.5 * sx):
        for y in (-0.5 * sy, 0.5 * sy):
            for z in (-0.5 * sz, 0.5 * sz):
                corners.append((x, y, z))
    return np.asarray(corners, dtype=float)


def _sphere_points(radius_text: str) -> np.ndarray:
    r = float(radius_text)
    return np.asarray(
        [
            (-r, 0.0, 0.0),
            (r, 0.0, 0.0),
            (0.0, -r, 0.0),
            (0.0, r, 0.0),
            (0.0, 0.0, -r),
            (0.0, 0.0, r),
        ],
        dtype=float,
    )


def _cylinder_points(radius_text: str, length_text: str) -> np.ndarray:
    r = float(radius_text)
    half = 0.5 * float(length_text)
    points = []
    for x in (-r, r):
        for y in (-r, r):
            for z in (-half, half):
                points.append((x, y, z))
    return np.asarray(points, dtype=float)


def _resolve_mesh_path(urdf_path: str, filename: str) -> str:
    if filename.startswith("package://"):
        package_rel = filename[len("package://") :]
        package, _, rest = package_rel.partition("/")
        if not package or not rest:
            raise ValueError(f"Unsupported mesh URI in {urdf_path}: {filename}")
        cur = os.path.abspath(os.path.dirname(urdf_path))
        candidates = []
        while True:
            candidates.append(os.path.join(cur, rest))
            if os.path.basename(cur) == package:
                candidates.append(os.path.join(cur, rest))
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
        for cand in candidates:
            if os.path.exists(cand):
                return cand
        raise ValueError(f"Cannot resolve package mesh URI in {urdf_path}: {filename}")
    if os.path.isabs(filename):
        if os.path.exists(filename):
            return filename
        raise ValueError(f"Mesh file does not exist: {filename}")
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(urdf_path)), filename))
    if not os.path.exists(path):
        raise ValueError(f"Mesh file does not exist: {path}")
    return path


def _mesh_points(urdf_path: str, mesh_node: ET.Element) -> np.ndarray:
    filename = mesh_node.get("filename")
    if not filename:
        raise ValueError("URDF mesh collision is missing filename")
    try:
        import trimesh
    except Exception as exc:
        raise ValueError("Cannot infer foot geometry from mesh collision because trimesh is unavailable") from exc
    mesh_path = _resolve_mesh_path(urdf_path, filename)
    mesh = trimesh.load(mesh_path, force="mesh")
    if hasattr(mesh, "geometry"):
        mesh = mesh.dump(concatenate=True)
    if not hasattr(mesh, "vertices") or len(mesh.vertices) == 0:
        raise ValueError(f"Mesh collision has no vertices: {mesh_path}")
    vertices = np.asarray(mesh.vertices, dtype=float)
    scale = _parse_vec(mesh_node.get("scale"), 3, default=1.0)
    vertices = vertices * scale[None, :]
    lo = np.min(vertices, axis=0)
    hi = np.max(vertices, axis=0)
    corners = []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                corners.append((x, y, z))
    return np.asarray(corners, dtype=float)


def _collision_points(urdf_path: str, collision: ET.Element) -> np.ndarray:
    geometry = collision.find("geometry")
    if geometry is None:
        raise ValueError("URDF collision is missing geometry")
    origin = collision.find("origin")
    box = geometry.find("box")
    if box is not None:
        return _transform_points(_box_points(box.get("size")), origin)
    sphere = geometry.find("sphere")
    if sphere is not None:
        return _transform_points(_sphere_points(sphere.get("radius")), origin)
    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        return _transform_points(_cylinder_points(cylinder.get("radius"), cylinder.get("length")), origin)
    mesh = geometry.find("mesh")
    if mesh is not None:
        return _transform_points(_mesh_points(urdf_path, mesh), origin)
    raise ValueError("Unsupported URDF collision geometry for foot inference")


@dataclass(frozen=True)
class FootGeometry:
    side: str
    link_name: str
    sole_center: np.ndarray
    toe: np.ndarray
    heel: np.ndarray
    sole_corners: tuple[np.ndarray, ...]
    bounds_min: np.ndarray
    bounds_max: np.ndarray


def _infer_link_foot_geometry(urdf_path: str, side: str, link_name: str, root: ET.Element) -> FootGeometry:
    link = next((node for node in root.findall("link") if node.get("name") == link_name), None)
    if link is None:
        raise ValueError(f"Foot geometry: link not found in URDF: {link_name}")
    collisions = link.findall("collision")
    if not collisions:
        raise ValueError(f"Foot geometry: semantic foot link has no collision geometry: {link_name}")
    point_sets = [_collision_points(urdf_path, collision) for collision in collisions]
    points = np.concatenate(point_sets, axis=0)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
        raise ValueError(f"Foot geometry: no usable collision points for {link_name}")

    lo = np.min(points, axis=0)
    hi = np.max(points, axis=0)
    length = float(hi[0] - lo[0])
    width = float(hi[1] - lo[1])
    if length <= 1e-5 or width <= 1e-5:
        raise ValueError(f"Foot geometry: degenerate footprint for {link_name}: length={length}, width={width}")

    x_mid = 0.5 * float(lo[0] + hi[0])
    y_mid = 0.5 * float(lo[1] + hi[1])
    z_floor = float(lo[2])
    sole_center = np.asarray([x_mid, y_mid, z_floor], dtype=float)
    toe = np.asarray([float(hi[0]), y_mid, z_floor], dtype=float)
    heel = np.asarray([float(lo[0]), y_mid, z_floor], dtype=float)
    corners = (
        np.asarray([float(hi[0]), float(hi[1]), z_floor], dtype=float),
        np.asarray([float(hi[0]), float(lo[1]), z_floor], dtype=float),
        np.asarray([float(lo[0]), float(hi[1]), z_floor], dtype=float),
        np.asarray([float(lo[0]), float(lo[1]), z_floor], dtype=float),
    )
    return FootGeometry(
        side=str(side),
        link_name=str(link_name),
        sole_center=sole_center,
        toe=toe,
        heel=heel,
        sole_corners=corners,
        bounds_min=np.asarray(lo, dtype=float),
        bounds_max=np.asarray(hi, dtype=float),
    )


@lru_cache(maxsize=16)
def _infer_robot_foot_geometries_cached(urdf_path: str) -> dict[str, FootGeometry]:
    urdf_abs = os.path.abspath(urdf_path)
    model = pin.buildModelFromUrdf(urdf_abs, pin.JointModelFreeFlyer())
    semantics = load_robot_semantics(urdf_abs, model=model)
    root = ET.parse(urdf_abs).getroot()
    out: dict[str, FootGeometry] = {}
    for side in ("l", "r"):
        link_name = semantics.require_frame(f"{side}_foot")
        out[side] = _infer_link_foot_geometry(urdf_abs, side, link_name, root)
    return out


def infer_robot_foot_geometries(
    urdf_path: str,
    *,
    model: pin.Model | None = None,
    semantics: RobotSemantics | None = None,
) -> dict[str, FootGeometry]:
    if model is None and semantics is None:
        return _infer_robot_foot_geometries_cached(os.path.abspath(urdf_path))
    urdf_abs = os.path.abspath(urdf_path)
    if semantics is None:
        semantics = load_robot_semantics(urdf_abs, model=model)
    root = ET.parse(urdf_abs).getroot()
    return {
        side: _infer_link_foot_geometry(urdf_abs, side, semantics.require_frame(f"{side}_foot"), root)
        for side in ("l", "r")
    }
