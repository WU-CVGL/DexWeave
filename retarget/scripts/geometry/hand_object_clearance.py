from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional

import numpy as np

from robot.robot_semantics import load_robot_semantics

try:
    import trimesh
except Exception:
    trimesh = None


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    rr, rp, ry = np.asarray(rpy, dtype=float).reshape(3)
    cr, sr = np.cos(rr), np.sin(rr)
    cp, sp = np.cos(rp), np.sin(rp)
    cy, sy = np.cos(ry), np.sin(ry)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    ry_m = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rz @ ry_m @ rx


def _origin_transform(origin_tag) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    if origin_tag is None:
        return transform
    xyz = origin_tag.get("xyz", "").split()
    if len(xyz) == 3:
        try:
            transform[:3, 3] = np.asarray([float(v) for v in xyz], dtype=float)
        except Exception:
            pass
    rpy = origin_tag.get("rpy", "").split()
    if len(rpy) == 3:
        try:
            transform[:3, :3] = _rpy_to_matrix(np.asarray([float(v) for v in rpy], dtype=float))
        except Exception:
            pass
    return transform


def _as_trimesh(mesh_like):
    if trimesh is None or mesh_like is None:
        return None
    if isinstance(mesh_like, trimesh.Trimesh):
        return mesh_like
    if isinstance(mesh_like, trimesh.Scene):
        try:
            dumped = mesh_like.dump(concatenate=True)
            if isinstance(dumped, trimesh.Trimesh):
                return dumped
            if isinstance(dumped, list):
                geoms = [
                    g for g in dumped
                    if isinstance(g, trimesh.Trimesh) and g.faces is not None and len(g.faces) > 0
                ]
                return trimesh.util.concatenate(geoms) if geoms else None
        except Exception:
            pass
        geoms = [
            g for g in mesh_like.geometry.values()
            if isinstance(g, trimesh.Trimesh) and g.faces is not None and len(g.faces) > 0
        ]
        return trimesh.util.concatenate(geoms) if geoms else None
    return None


@dataclass
class _HandLinkSamples:
    side: str
    link_name: str
    frame_id: int
    points_local: np.ndarray
    surface_barrier: bool


class HandObjectClearanceSDF:
    """Fixed URDF hand surface samples reused by Final contact geometry."""

    def __init__(
        self,
        urdf_path: str,
        model,
        object_sdf,
        *,
        margin_m: float = 0.0015,
        surface_gap_m: float = 0.00035,
        contact_epsilon_m: float = 0.00025,
        samples_per_link: int = 96,
        vertex_samples_per_link: int = 96,
        collision_sample_spacing_m: float = 0.00125,
        surface_barrier_link_tokens: tuple[str, ...] = (),
        ignored_link_tokens: tuple[str, ...] = (),
        seed: int = 23,
        precomputed_link_samples: dict[str, tuple[_HandLinkSamples, ...]] | None = None,
    ):
        if trimesh is None:
            raise ImportError("trimesh is required for hand-object SDF clearance")
        self.urdf_path = str(urdf_path)
        self.urdf_dir = os.path.dirname(os.path.abspath(self.urdf_path))
        self.model = model
        self.object_sdf = object_sdf
        self.margin_m = float(margin_m)
        self.surface_gap_m = float(max(0.0, surface_gap_m))
        self.contact_epsilon_m = float(max(0.0, contact_epsilon_m))
        self.samples_per_link = int(max(16, samples_per_link))
        self.vertex_samples_per_link = int(max(0, vertex_samples_per_link))
        self.collision_sample_spacing_m = float(max(1e-5, collision_sample_spacing_m))
        self.surface_barrier_link_tokens = tuple(str(tok).lower() for tok in surface_barrier_link_tokens if str(tok).strip())
        self.ignored_link_tokens = tuple(str(tok).lower() for tok in ignored_link_tokens if str(tok).strip())
        self.rng = np.random.default_rng(int(seed))
        self._mesh_dirs = self._build_mesh_dirs()
        if precomputed_link_samples is None:
            self._samples_by_side = {"L": [], "R": []}
            self._load_hand_link_samples()
        else:
            if set(precomputed_link_samples) != {"L", "R"}:
                raise ValueError("precomputed hand-link samples must contain exactly L and R")
            self._samples_by_side = {side: list(precomputed_link_samples[side]) for side in ("L", "R")}

    def _build_mesh_dirs(self) -> list[str]:
        dirs = [self.urdf_dir]
        try:
            root = ET.parse(self.urdf_path).getroot()
            compiler = root.find("compiler")
            meshdir = None if compiler is None else compiler.get("meshdir", None)
            if meshdir:
                dirs.append(os.path.normpath(os.path.join(self.urdf_dir, meshdir)))
        except Exception:
            pass
        for rel in ("meshes", "../meshes", "assets/meshes", "../assets/meshes"):
            cand = os.path.normpath(os.path.join(self.urdf_dir, rel))
            if os.path.isdir(cand):
                dirs.append(cand)
        out = []
        for d in dirs:
            d = os.path.abspath(d)
            if d not in out:
                out.append(d)
        return out

    def _resolve_mesh_path(self, mesh_path: str) -> Optional[str]:
        raw = str(mesh_path or "").strip()
        if not raw:
            return None
        clean = raw.replace("file://", "")
        if clean.startswith("package://"):
            clean = clean[len("package://"):]
            parts = clean.split("/", 1)
            if len(parts) == 2:
                clean = parts[1]
        candidates = []
        if os.path.isabs(clean):
            candidates.append(clean)
        for base in self._mesh_dirs:
            candidates.append(os.path.join(base, clean))
            candidates.append(os.path.join(base, os.path.basename(clean)))
        for cand in candidates:
            if os.path.exists(cand):
                return cand
        return None

    def _load_mesh_from_geometry(self, geom_tag, origin_tag):
        if geom_tag is None:
            return None
        mesh_tag = geom_tag.find("mesh")
        if mesh_tag is None:
            return None
        mesh_path = self._resolve_mesh_path(mesh_tag.get("filename", ""))
        if mesh_path is None:
            return None
        try:
            mesh = _as_trimesh(trimesh.load(mesh_path, force="mesh", process=False))
        except Exception:
            return None
        if mesh is None or mesh.faces is None or len(mesh.faces) == 0:
            return None
        mesh = mesh.copy()
        scale_attr = mesh_tag.get("scale", "").split()
        if len(scale_attr) == 3:
            try:
                mesh.apply_scale(np.asarray([float(v) for v in scale_attr], dtype=float))
            except Exception:
                pass
        try:
            if np.linalg.norm(np.asarray(mesh.extents, dtype=float)) > 5.0:
                mesh.apply_scale(0.001)
        except Exception:
            pass
        mesh.apply_transform(_origin_transform(origin_tag))
        try:
            mesh.remove_degenerate_faces()
            mesh.remove_duplicate_faces()
            mesh.remove_unreferenced_vertices()
            mesh.fix_normals()
        except Exception:
            pass
        return mesh

    def _link_mesh(self, link_tag):
        for tag_name in ("collision", "visual"):
            for body_tag in link_tag.findall(tag_name):
                geom_tag = body_tag.find("geometry")
                mesh = self._load_mesh_from_geometry(geom_tag, body_tag.find("origin"))
                if mesh is not None:
                    return mesh
        return None

    @staticmethod
    def _farthest_point_subset(points: np.ndarray, count: int) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        n = int(pts.shape[0])
        k = int(count)
        if k <= 0 or n == 0:
            return np.zeros((0, 3), dtype=float)
        if n <= k:
            return pts
        chosen = np.empty((k,), dtype=np.int64)
        center = np.mean(pts, axis=0)
        chosen[0] = int(np.argmax(np.sum((pts - center) ** 2, axis=1)))
        min_d2 = np.sum((pts - pts[chosen[0]]) ** 2, axis=1)
        for i in range(1, k):
            chosen[i] = int(np.argmax(min_d2))
            d2 = np.sum((pts - pts[chosen[i]]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2)
        return pts[chosen]

    def _sample_mesh_points(self, mesh, sample_budget: int | None = None) -> np.ndarray:
        pts_parts: list[np.ndarray] = []
        verts = np.asarray(mesh.vertices, dtype=float).reshape(-1, 3)
        faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3) if mesh.faces is not None else np.zeros((0, 3), dtype=np.int64)
        if verts.size > 0:
            pts_parts.append(verts)
        if verts.size > 0 and faces.size > 0:
            tri = verts[faces]
            pts_parts.append(np.mean(tri, axis=1))
            pts_parts.append(0.5 * (tri[:, 0] + tri[:, 1]))
            pts_parts.append(0.5 * (tri[:, 1] + tri[:, 2]))
            pts_parts.append(0.5 * (tri[:, 2] + tri[:, 0]))

        if not pts_parts:
            return np.zeros((0, 3), dtype=float)
        pts = np.vstack(pts_parts).astype(float, copy=False)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if pts.shape[0] > 1:
            quant = np.round(pts / self.collision_sample_spacing_m).astype(np.int64)
            _, uniq = np.unique(quant, axis=0, return_index=True)
            pts = pts[np.sort(uniq)]
        sample_budget = int(max(16, int(self.samples_per_link) + int(self.vertex_samples_per_link))) if sample_budget is None else int(max(16, sample_budget))
        if pts.shape[0] > sample_budget:
            pts = self._farthest_point_subset(pts, sample_budget)
        return pts

    def link_samples_by_name(
        self,
        link_names,
        *,
        samples_per_link: int,
    ) -> tuple[_HandLinkSamples, ...]:
        requested = tuple(dict.fromkeys(str(name).strip() for name in link_names if str(name).strip()))
        links = {str(link.get("name", "")): link for link in ET.parse(self.urdf_path).getroot().findall("link")}
        missing = tuple(name for name in requested if name not in links)
        if missing:
            raise ValueError(f"URDF surface links are missing: {missing}")
        samples = []
        for link_name in requested:
            frame_id = self.model.getFrameId(link_name)
            if frame_id == self.model.nframes:
                raise ValueError(f"URDF surface link does not map to a model frame: {link_name}")
            mesh = self._link_mesh(links[link_name])
            if mesh is None:
                raise ValueError(f"URDF surface link has no collision or visual mesh: {link_name}")
            points = self._sample_mesh_points(mesh, sample_budget=int(samples_per_link))
            if points.shape[0] == 0:
                raise ValueError(f"URDF surface link has no finite mesh samples: {link_name}")
            name_lower = link_name.lower()
            side = "L" if name_lower.startswith(("l_", "left_")) else "R" if name_lower.startswith(("r_", "right_")) else ""
            samples.append(_HandLinkSamples(side=side, link_name=link_name, frame_id=int(frame_id), points_local=np.asarray(points, dtype=float), surface_barrier=True))
        return tuple(samples)

    def _load_hand_link_samples(self) -> None:
        root = ET.parse(self.urdf_path).getroot()
        links = {str(link.get("name", "")): link for link in root.findall("link")}
        children: dict[str, list[str]] = {}
        for joint in root.findall("joint"):
            parent_tag, child_tag = joint.find("parent"), joint.find("child")
            if parent_tag is None or child_tag is None:
                raise ValueError("URDF hand subtree joint is missing parent or child")
            children.setdefault(str(parent_tag.get("link", "")), []).append(str(child_tag.get("link", "")))
        semantics = load_robot_semantics(self.urdf_path, model=self.model)
        side_by_link = {}
        for side, semantic_key in (("L", "l_hand"), ("R", "r_hand")):
            pending = [str(semantics.require_frame(semantic_key))]
            while pending:
                link_name = pending.pop()
                owner = side_by_link.get(link_name, None)
                if owner is not None and owner != side:
                    raise ValueError(f"Semantic hand subtrees overlap at {link_name!r}")
                side_by_link[link_name] = side
                pending.extend(children.get(link_name, ()))
        for link_name, link_tag in links.items():
            side = side_by_link.get(link_name, None)
            if side is None:
                continue
            link_name_lower = str(link_name).lower()
            if any(tok in link_name_lower for tok in self.ignored_link_tokens):
                continue
            frame_id = self.model.getFrameId(link_name)
            if frame_id == self.model.nframes:
                raise ValueError(f"Semantic hand link does not map to a model frame: {link_name}")
            mesh = self._link_mesh(link_tag)
            if mesh is None:
                continue
            points = self._sample_mesh_points(mesh)
            if points.shape[0] == 0:
                raise ValueError(f"Semantic hand link has no finite surface samples: {link_name}")
            self._samples_by_side[side].append(
                _HandLinkSamples(
                    side=side,
                    link_name=str(link_name),
                    frame_id=int(frame_id),
                    points_local=np.asarray(points, dtype=float),
                    surface_barrier=(
                        True
                        if not self.surface_barrier_link_tokens
                        else any(tok in link_name_lower for tok in self.surface_barrier_link_tokens)
                    ),
                )
            )

    def sample_count(self, side: str | None = None, *, hard_only: bool = False) -> int:
        def _count(entries) -> int:
            return int(
                sum(
                    s.points_local.shape[0]
                    for s in entries
                    if (not hard_only or bool(s.surface_barrier))
                )
            )

        if side is None:
            return int(sum(_count(entries) for entries in self._samples_by_side.values()))
        side_key = str(side).upper()
        return _count(self._samples_by_side.get(side_key, []))
