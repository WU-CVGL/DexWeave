import os
import re
import glob
import time
import json
import hashlib
# Sequence workers already run in parallel; avoid libigl spawning another CPU-sized pool per query.
os.environ.setdefault("IGL_NUM_THREADS", "1")
import igl
import mujoco  # Load the packaged runtime used by the native geometry bridge.
from geometry._collision_batch import WindingCache
import numpy as np
from dataclasses import dataclass
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

try:
    import trimesh
except Exception:
    trimesh = None

from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt, map_coordinates


OMOMO_MATERIAL_SDF_RESOLUTION = 256
OMOMO_MATERIAL_SDF_CONTRACT = "official_material_sdf_256"
_OMOMO_MATERIAL_SDF_CACHE = {}
_PREPARED_MESH_CACHE = OrderedDict()
_WATERTIGHT_RAY_RETRY_IDS = np.arange(1.0, 9.0, dtype=np.float64)
_WATERTIGHT_RAY_RETRY_DIRECTIONS = np.column_stack((np.sin(np.sqrt(2.0) * _WATERTIGHT_RAY_RETRY_IDS), np.cos(np.sqrt(3.0) * _WATERTIGHT_RAY_RETRY_IDS), np.sin(np.sqrt(5.0) * _WATERTIGHT_RAY_RETRY_IDS + 0.5)))
_WATERTIGHT_RAY_DIRECTIONS = np.vstack((np.asarray((0.4395064455, 0.617598629942, 0.652231566745), dtype=np.float64), _WATERTIGHT_RAY_RETRY_DIRECTIONS))
_WATERTIGHT_RAY_DIRECTIONS /= np.linalg.norm(_WATERTIGHT_RAY_DIRECTIONS, axis=1, keepdims=True)
_WATERTIGHT_RAY_HIT_MERGE_TOLERANCE = 1.0e-8
_WATERTIGHT_SURFACE_TOLERANCE = 1.0e-12
UNION_SIGN_CACHE_DIR = Path(__file__).resolve().parents[2] / "tmp" / "humoto_object_sdf_cache"
_UNION_SIGN_FIELD_CACHE: dict[str, dict] = {}
_UNION_SDF_FIELD_CACHE: dict[str, dict] = {}
_UNION_SDF_CACHE_SUFFIX = "union_edt_feature_normals_v2"
_UNION_NORMAL_QUANTIZATION = 127.0


def omomo_material_sdf_grid_contract(metadata: dict, dims, source_path: str) -> dict:
    """Resolve either official OMOMO SDF metadata schema to one physical cube."""
    dims = np.asarray(dims, dtype=np.int64).reshape(-1)
    expected_dims = np.full(3, OMOMO_MATERIAL_SDF_RESOLUTION, dtype=np.int64)
    try:
        if dims.shape != (3,) or not np.array_equal(dims, expected_dims):
            raise ValueError
        if "coord_center" in metadata:
            center = np.asarray(metadata["coord_center"], dtype=np.float64).reshape(-1)
            coord_min = float(metadata["coord_min"])
            coord_max = float(metadata["coord_max"])
            if center.shape != (3,) or not np.all(np.isfinite(center)) or not np.isfinite(coord_min) or not np.isfinite(coord_max) or coord_max <= coord_min:
                raise ValueError
            grid_min = center + coord_min
            grid_max = center + coord_max
            metadata_schema = "coord_center_bounds"
        else:
            center = np.asarray(metadata["centroid"], dtype=np.float64).reshape(-1)
            extents = np.asarray(metadata["extents"], dtype=np.float64).reshape(-1)
            grid_dim = float(metadata["grid_dim"])
            if center.shape != (3,) or extents.shape != (3,) or not np.all(np.isfinite(center)) or not np.all(np.isfinite(extents)) or np.any(extents <= 0.0) or not np.isfinite(grid_dim) or grid_dim != float(OMOMO_MATERIAL_SDF_RESOLUTION):
                raise ValueError
            half_extent = 0.5 * float(np.max(extents))
            grid_min = center - half_extent
            grid_max = center + half_extent
            metadata_schema = "centroid_extents"
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError(f"OMOMO official material SDF contract is invalid: {source_path}") from None
    spacing = (grid_max - grid_min) / (dims - 1)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0.0) or float(np.max(spacing) - np.min(spacing)) > 1e-9:
        raise ValueError(f"OMOMO official material SDF grid must be isotropic: {source_path}")
    return {"metadata_schema": metadata_schema, "dims": dims, "grid_min": grid_min, "grid_max": grid_max, "spacing": spacing, "distance_scale_object": 0.5 * float(grid_max[0] - grid_min[0])}


def _sanitize_name(name: str) -> str:
    """Best-effort normalize blender/asset names into a folder/file-friendly key."""
    name = str(name or "")
    name = name.strip()
    # drop blender suffix ".001"
    name = re.sub(r"\.\d+$", "", name)
    name = name.lower()

    name = name.replace(" ", "_")
    name = re.sub(r"[^a-z0-9_\-]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def resolve_object_mesh_path(
    data_root: str,
    object_name: str,
    seq_name: Optional[str] = None,
    exts: Sequence[str] = ("obj", "glb", "gltf", "fbx"),
) -> Optional[str]:
    """
    Resolve mesh path under:
      data/humoto/objects/<xxx>/<xxx>.<ext>  (or any mesh file under that folder)

    Strategy:
      1) Try direct folder/file by sanitized object_name.
      2) Fuzzy scan all objects/** for closest filename match to object_name or seq_name.
    """
    objects_root = os.path.join(data_root, "objects")

    if not os.path.isdir(objects_root):
        return None

    raw = (object_name or "").strip()
    key = _sanitize_name(raw)

    def try_folder(folder_key: str) -> Optional[str]:
        if not folder_key:
            return None
        folder = os.path.join(objects_root, folder_key)
        if not os.path.isdir(folder):
            return None

        for ext in exts:
            cand = os.path.join(folder, f"{folder_key}.{ext}")
            if os.path.exists(cand):
                return cand

        for ext in exts:
            cands = glob.glob(os.path.join(folder, f"*.{ext}"))
            if cands:
                return sorted(cands)[0]
        return None


    p = try_folder(key)
    if p:
        return p


    try:
        import difflib
        query = key
        if seq_name:
            query = f"{query} {_sanitize_name(seq_name)}".strip()
        best = (0.0, None)
        mesh_files = []
        for ext in exts:
            mesh_files.extend(glob.glob(os.path.join(objects_root, "*", f"*.{ext}")))
        for f in mesh_files:
            base = _sanitize_name(os.path.splitext(os.path.basename(f))[0])
            folder = _sanitize_name(os.path.basename(os.path.dirname(f)))
            cand_key = f"{folder} {base}".strip()
            s = difflib.SequenceMatcher(None, query, cand_key).ratio()
            if s > best[0]:
                best = (s, f)
        return best[1]
    except Exception:
        return None


@dataclass
class ApproxMeshSDF:
    """
    Approximate distance + projection using:
      - trimesh loading
      - surface point sampling
      - KDTree NN query
      - a prebuilt libigl AABB for watertight-mesh sign queries

    Open-mesh sign is approximated by:
      sign = sign( dot(p - p_surf, n_surf) )
    Watertight meshes use deterministic bidirectional ray parity.
    """
    mesh_path: str
    mesh_scale: float = 1.0
    auto_unit_scale: bool = True
    n_samples: int = 60000
    seed: int = 13
    feature_sample_spacing: float = 0.0
    feature_edge_angle_deg: float = 30.0
    query_workers: int = -1
    parallel_query_threshold: int = 2048
    use_exact_triangle_surface = False

    def _prepare_mesh_geometry(self):
        self.mesh = trimesh.load(self.mesh_path, force="mesh", process=False)

        # trimesh may return a Scene. We want a single Trimesh with node transforms applied.
        if hasattr(self.mesh, "geometry"):
            try:
                dumped = self.mesh.dump(concatenate=True)
                if isinstance(dumped, list):
                    geoms = [g for g in dumped if hasattr(g, "vertices") and hasattr(g, "faces") and g.faces is not None and len(g.faces) > 0]
                    self.mesh = trimesh.util.concatenate(geoms) if geoms else None
                else:
                    self.mesh = dumped
            except Exception:
                # fallback: concatenate raw geometries (may miss per-node transforms)
                geoms = []
                for g in self.mesh.geometry.values():
                    if hasattr(g, "vertices") and hasattr(g, "faces") and g.faces is not None and len(g.faces) > 0:
                        geoms.append(g)
                self.mesh = trimesh.util.concatenate(geoms) if geoms else None

        if self.mesh is None:
            raise ValueError(f"Failed to load mesh from: {self.mesh_path}")

        # Some datasets store millimeter meshes, while OMOMO stores a large
        # canonical mesh together with an explicit per-frame object scale.
        if bool(self.auto_unit_scale):
            try:
                if np.linalg.norm(np.asarray(self.mesh.extents, dtype=float)) > 5.0:
                    self.mesh.apply_scale(0.001)
            except Exception:
                pass

        # User-provided scale (applied after unit heuristic)
        if self.mesh_scale and abs(self.mesh_scale - 1.0) > 1e-12:
            self.mesh.apply_scale(float(self.mesh_scale))

        collision_vertices = np.asarray(self.mesh.vertices, dtype=np.float64).reshape(-1, 3)
        collision_faces = np.asarray(self.mesh.faces, dtype=np.int64).reshape(-1, 3)
        unique_vertices, inverse_vertices = np.unique(collision_vertices, axis=0, return_inverse=True)
        self.mesh = trimesh.Trimesh(vertices=unique_vertices, faces=inverse_vertices[collision_faces], process=False)
        face_mask = np.asarray(self.mesh.nondegenerate_faces(), dtype=bool) & np.asarray(self.mesh.unique_faces(), dtype=bool)
        self.mesh.update_faces(face_mask)
        self.mesh.remove_unreferenced_vertices()
        self._query_mesh = self._prepare_surface_query_mesh()
        self.mesh.fix_normals(multibody=True)

    def _prepare_surface_query_mesh(self):
        return self.mesh

    def __post_init__(self):
        self.parallel_query_threshold = int(self.parallel_query_threshold)
        if self.parallel_query_threshold < 1:
            raise ValueError("parallel_query_threshold must be positive")
        if trimesh is None:
            raise ImportError(
                "trimesh is required for mesh loading. Install: pip install trimesh"
            )
        mesh_path = Path(self.mesh_path).resolve()
        mesh_stat = mesh_path.stat()
        mesh_key = (type(self), str(mesh_path), mesh_stat.st_mtime_ns, mesh_stat.st_size, float(self.mesh_scale), bool(self.auto_unit_scale))
        prepared = _PREPARED_MESH_CACHE.get(mesh_key)
        if prepared is None:
            self._prepare_mesh_geometry()
            cached_mesh = self.mesh.copy()
            prepared = (cached_mesh, cached_mesh if self._query_mesh is self.mesh else self._query_mesh.copy())
            _PREPARED_MESH_CACHE[mesh_key] = prepared
            if len(_PREPARED_MESH_CACHE) > 16: _PREPARED_MESH_CACHE.popitem(last=False)
        else:
            _PREPARED_MESH_CACHE.move_to_end(mesh_key)
            self.mesh = prepared[0].copy()
            self._query_mesh = self.mesh if prepared[1] is prepared[0] else prepared[1].copy()
        self._surface_component_bounds_obj_cache = None
        self._watertight_ray_tree = None
        self._watertight_ray_vertices = None
        self._watertight_ray_faces = None
        self._watertight_ray_center = None
        self._watertight_ray_scale = np.nan
        self._watertight_ray_bounds = None
        if bool(self.mesh.is_watertight):
            ray_center = np.mean(np.asarray(self._query_mesh.bounds, dtype=np.float64), axis=0)
            ray_scale = float(np.max(np.asarray(self._query_mesh.extents, dtype=np.float64)))
            if not np.all(np.isfinite(ray_center)) or not np.isfinite(ray_scale) or ray_scale <= 0.0:
                raise ValueError(f"Watertight mesh has invalid bounds: {self.mesh_path}")
            ray_vertices = np.ascontiguousarray((np.asarray(self._query_mesh.vertices, dtype=np.float64) - ray_center) / ray_scale)
            ray_faces = np.ascontiguousarray(self._query_mesh.faces, dtype=np.int64)
            ray_tree = igl.AABB()
            ray_tree.init(ray_vertices, ray_faces)
            self._watertight_ray_tree = ray_tree
            self._watertight_ray_vertices = ray_vertices
            self._watertight_ray_faces = ray_faces
            self._watertight_ray_center = ray_center
            self._watertight_ray_scale = ray_scale
            self._watertight_ray_bounds = np.stack((np.min(ray_vertices, axis=0), np.max(ray_vertices, axis=0)), axis=0)

        if self.use_exact_triangle_surface:
            self.face_sample_count = 0
            self.feature_sample_count = 0
            self._face_samples = np.empty((0, 3), dtype=np.float64)
            self._face_normals = np.empty((0, 3), dtype=np.float64)
            self._feature_samples = np.empty((0, 3), dtype=np.float64)
            self._feature_normals = np.empty((0, 3), dtype=np.float64)
            self._samples = np.empty((0, 3), dtype=np.float64)
            self._normals = np.empty((0, 3), dtype=np.float64)
            self._face_kdt = None
            self._feature_kdt = None
            self._kdt = None
        else:
            rng = np.random.default_rng(self.seed)
            pts, face_idx = trimesh.sample.sample_surface(self.mesh, self.n_samples, seed=rng)
            face_idx = np.asarray(face_idx, dtype=np.int64).reshape(-1)
            sample_parts = [np.asarray(pts, dtype=np.float64)]
            normal_parts = [np.asarray(self.mesh.face_normals[face_idx], dtype=np.float64)]
            feature_pts, feature_normals = self._feature_samples()
            self.face_sample_count = int(sample_parts[0].shape[0])
            self.feature_sample_count = int(feature_pts.shape[0])
            if feature_pts.shape[0] > 0:
                sample_parts.append(feature_pts)
                normal_parts.append(feature_normals)
            self._face_samples = sample_parts[0]
            self._face_normals = normal_parts[0]
            self._feature_samples = feature_pts
            self._feature_normals = feature_normals
            self._samples = np.vstack(sample_parts)
            self._normals = np.vstack(normal_parts)
            normal_norm = np.linalg.norm(self._normals, axis=1)
            valid = normal_norm > 1e-12
            self._normals[valid] /= normal_norm[valid, None]
            self._normals[~valid] = 0.0
            self._face_kdt = cKDTree(self._face_samples)
            self._feature_kdt = cKDTree(self._feature_samples) if self._feature_samples.shape[0] > 0 else None
            self._kdt = self._face_kdt
        self._grid_ready = False
        self._grid_origin = None
        self._grid_dims = None
        self._grid_voxel_m = np.nan
        self._grid_exact_band_m = np.nan
        self._grid_unsigned = None
        self._grid_signed = None
        self._grid_normals = None
        self.query_grid_build_s = 0.0
        self.query_grid_points = 0
        self._omomo_sdf_ready = False
        self._omomo_sdf_grid = None
        self._omomo_sdf_grid_min = None
        self._omomo_sdf_grid_max = None
        self._omomo_sdf_grid_spacing = None
        self._omomo_sdf_dims = None
        self._omomo_sdf_distance_scale_object = np.nan
        self._omomo_sdf_path = None
        self._omomo_sdf_metadata_path = None
        self._omomo_sdf_zero_surface_path = None
        self._omomo_sdf_surface_offset_object = 0.0
        self._omomo_sdf_last_query_count = 0
        self._omomo_sdf_last_exact_count = 0
        self._omomo_sdf_last_new_cell_count = 0


        self.T_world_obj = np.eye(4, dtype=np.float64)
        self.T_obj_world = np.eye(4, dtype=np.float64)
        self._omomo_pose_scale = 1.0
        self._omomo_pose_rotation = np.eye(3, dtype=np.float64)
        self._omomo_pose_uniform = True
        self._omomo_pose_rigid = True

    def _feature_samples(self) -> tuple[np.ndarray, np.ndarray]:
        spacing = float(self.feature_sample_spacing)
        vertices = np.asarray(getattr(self.mesh, "vertices", np.empty((0, 3))), dtype=np.float64).reshape(-1, 3)
        if vertices.shape[0] == 0 or not np.isfinite(spacing) or spacing <= 0.0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

        normals = np.asarray(getattr(self.mesh, "vertex_normals", np.zeros_like(vertices)), dtype=np.float64).reshape(-1, 3)
        if normals.shape != vertices.shape:
            normals = np.zeros_like(vertices)

        sample_parts = [vertices]
        normal_parts = [normals]
        try:
            unique_edges = np.asarray(self.mesh.edges_unique, dtype=np.int64).reshape(-1, 2)
            inverse = np.asarray(self.mesh.edges_unique_inverse, dtype=np.int64).reshape(-1)
            edge_counts = np.bincount(inverse, minlength=unique_edges.shape[0])
            feature_mask = edge_counts <= 1
            adjacency_edges = np.asarray(getattr(self.mesh, "face_adjacency_edges", np.empty((0, 2))), dtype=np.int64).reshape(-1, 2)
            adjacency_angles = np.asarray(getattr(self.mesh, "face_adjacency_angles", np.empty((0,))), dtype=np.float64).reshape(-1)
            if adjacency_edges.shape[0] and adjacency_angles.shape[0] == adjacency_edges.shape[0]:
                sorted_unique = np.sort(unique_edges, axis=1)
                edge_to_idx = {tuple(edge): idx for idx, edge in enumerate(sorted_unique.tolist())}
                sharp = adjacency_angles >= np.deg2rad(float(self.feature_edge_angle_deg))
                for edge in np.sort(adjacency_edges[sharp], axis=1).tolist():
                    idx = edge_to_idx.get(tuple(edge), None)
                    if idx is not None:
                        feature_mask[int(idx)] = True

            edge_indices = np.flatnonzero(feature_mask)
            for edge_idx in edge_indices:
                a_idx, b_idx = (int(v) for v in unique_edges[int(edge_idx)])
                a = vertices[a_idx]
                b = vertices[b_idx]
                length = float(np.linalg.norm(b - a))
                count = int(max(0, np.ceil(length / spacing) - 1))
                if count <= 0:
                    continue
                ts = np.linspace(0.0, 1.0, count + 2, dtype=np.float64)[1:-1]
                edge_pts = a[None, :] * (1.0 - ts[:, None]) + b[None, :] * ts[:, None]
                na = normals[a_idx] if 0 <= a_idx < normals.shape[0] else np.zeros(3, dtype=np.float64)
                nb = normals[b_idx] if 0 <= b_idx < normals.shape[0] else np.zeros(3, dtype=np.float64)
                edge_normals = na[None, :] * (1.0 - ts[:, None]) + nb[None, :] * ts[:, None]
                sample_parts.append(edge_pts)
                normal_parts.append(edge_normals)
        except Exception:
            pass

        return np.vstack(sample_parts), np.vstack(normal_parts)

    def update_pose(self, T_world_obj: np.ndarray):
        T = np.asarray(T_world_obj, dtype=np.float64)
        self.T_world_obj = T
        self.T_obj_world = np.linalg.inv(T)
        linear = np.asarray(T[:3, :3], dtype=np.float64)
        axis_scales = np.linalg.norm(linear, axis=0)
        scale = float(np.mean(axis_scales))
        uniform = bool(np.all(np.isfinite(axis_scales)) and scale > 0.0 and float(np.max(np.abs(axis_scales - scale))) <= 1e-8 * max(1.0, scale))
        rotation = linear / scale if uniform else np.full((3, 3), np.nan, dtype=np.float64)
        rigid = bool(uniform and np.all(np.isfinite(rotation)) and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=1e-7))
        self._omomo_pose_scale = scale
        self._omomo_pose_rotation = rotation
        self._omomo_pose_uniform = uniform
        self._omomo_pose_rigid = rigid

    def prepare_omomo_signed_sdf(self) -> dict:
        """Load the official OMOMO material SDF without changing its zero surface."""
        mesh_path = os.path.abspath(self.mesh_path)
        dataset_root = os.path.dirname(os.path.dirname(mesh_path))
        sdf_root = os.path.join(dataset_root, "rest_object_sdf_256_npy_files")
        sdf_stem = os.path.basename(mesh_path)
        grid_path = os.path.join(sdf_root, f"{sdf_stem}.npy")
        metadata_path = os.path.join(sdf_root, f"{sdf_stem}.json")
        if not os.path.isfile(grid_path) or not os.path.isfile(metadata_path):
            raise FileNotFoundError(
                f"OMOMO material SDF requires {grid_path} and {metadata_path}"
            )
        grid_stat = os.stat(grid_path)
        metadata_stat = os.stat(metadata_path)
        cache_key = (
            grid_path,
            int(grid_stat.st_mtime_ns),
            int(grid_stat.st_size),
            metadata_path,
            int(metadata_stat.st_mtime_ns),
            int(metadata_stat.st_size),
            OMOMO_MATERIAL_SDF_RESOLUTION,
        )
        if self._omomo_sdf_ready and self._omomo_sdf_path == cache_key:
            return dict(self._omomo_sdf_report)
        cached = _OMOMO_MATERIAL_SDF_CACHE.get(cache_key, None)
        if cached is None:
            source_grid = np.asarray(np.load(grid_path), dtype=np.float32)
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            expected_shape = (OMOMO_MATERIAL_SDF_RESOLUTION,) * 3
            if source_grid.shape != expected_shape or not np.all(np.isfinite(source_grid)):
                raise ValueError(f"OMOMO official material SDF contract is invalid: {grid_path}")
            contract = omomo_material_sdf_grid_contract(metadata, source_grid.shape, grid_path)
            dims = contract["dims"]
            grid_min = contract["grid_min"]
            grid_max = contract["grid_max"]
            spacing = contract["spacing"]
            distance_scale_object = contract["distance_scale_object"]
            report = {
                "enabled": True,
                "source": OMOMO_MATERIAL_SDF_CONTRACT,
                "path": grid_path,
                "metadata_path": metadata_path,
                "metadata_schema": contract["metadata_schema"],
                "zero_surface_path": "official_material_sdf_grid",
                "dims": tuple(int(value) for value in dims),
                "spacing_object": tuple(float(value) for value in spacing),
                "distance_scale_object": distance_scale_object,
            }
            cached = {
                "grid": source_grid,
                "grid_min": grid_min,
                "grid_max": grid_max,
                "spacing": spacing,
                "dims": dims,
                "distance_scale_object": distance_scale_object,
                "report": report,
            }
            _OMOMO_MATERIAL_SDF_CACHE[cache_key] = cached
        self._omomo_sdf_grid = cached["grid"]
        self._omomo_sdf_grid_min = cached["grid_min"]
        self._omomo_sdf_grid_max = cached["grid_max"]
        self._omomo_sdf_grid_spacing = cached["spacing"]
        self._omomo_sdf_dims = cached["dims"]
        self._omomo_sdf_distance_scale_object = cached["distance_scale_object"]
        self._omomo_sdf_surface_offset_object = 0.0
        self._omomo_sdf_path = cache_key
        self._omomo_sdf_metadata_path = cached["report"]["metadata_path"]
        self._omomo_sdf_zero_surface_path = "official_material_sdf_grid"
        self._omomo_sdf_report = dict(cached["report"])
        self._omomo_sdf_ready = True
        return dict(self._omomo_sdf_report)

    def omomo_signed_distance_world(
        self,
        points_world: Union[np.ndarray, Sequence[float]],
        *,
        need_gradient: bool = False,
        distance_upper_bound_world=None,
    ):
        """Query OMOMO material SDF; negative values are inside object material."""
        if not self._omomo_sdf_ready:
            raise RuntimeError("OMOMO signed SDF must be loaded before material queries")
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        distance_upper_bound = None
        if distance_upper_bound_world is not None:
            distance_upper_bound = np.broadcast_to(np.asarray(distance_upper_bound_world, dtype=np.float64), (points.shape[0],)).copy()
            if np.any(np.isnan(distance_upper_bound)) or np.any(distance_upper_bound < 0.0):
                raise ValueError("OMOMO distance upper bounds must be nonnegative and not NaN")
        distances = np.full(points.shape[0], np.inf, dtype=np.float64)
        gradients_world = (
            np.zeros((points.shape[0], 3), dtype=np.float64)
            if need_gradient
            else None
        )
        scale = float(self._omomo_pose_scale)
        if not bool(self._omomo_pose_uniform):
            raise ValueError("OMOMO signed SDF requires a finite uniform object scale")
        rotation = np.asarray(self._omomo_pose_rotation, dtype=np.float64)
        if not bool(self._omomo_pose_rigid):
            raise ValueError("OMOMO signed SDF requires a finite rigid object rotation")
        points_object = self._to_obj(points)
        spacing = np.asarray(self._omomo_sdf_grid_spacing, dtype=np.float64)
        coordinates = (
            points_object
            - np.asarray(self._omomo_sdf_grid_min, dtype=np.float64)
        ) / spacing
        dims = np.asarray(self._omomo_sdf_dims, dtype=np.int64)
        finite = np.all(np.isfinite(coordinates), axis=1)
        if not np.any(finite):
            return (distances, gradients_world) if need_gradient else distances
        valid_indices = np.flatnonzero(finite)
        finite_coordinates = coordinates[finite]
        valid_coordinates = np.clip(
            finite_coordinates,
            0.0,
            (dims - 1).reshape(1, 3),
        )
        inside_grid = np.all(
            finite_coordinates == valid_coordinates,
            axis=1,
        )
        lower = np.floor(valid_coordinates).astype(np.int64)
        lower = np.minimum(lower, (dims - 2).reshape(1, 3))
        fraction = valid_coordinates - lower
        x0, y0, z0 = lower.T
        x1, y1, z1 = (lower + 1).T
        fx, fy, fz = fraction.T
        grid = self._omomo_sdf_grid
        c000 = np.asarray(grid[x0, y0, z0], dtype=np.float64)
        c001 = np.asarray(grid[x0, y0, z1], dtype=np.float64)
        c010 = np.asarray(grid[x0, y1, z0], dtype=np.float64)
        c011 = np.asarray(grid[x0, y1, z1], dtype=np.float64)
        c100 = np.asarray(grid[x1, y0, z0], dtype=np.float64)
        c101 = np.asarray(grid[x1, y0, z1], dtype=np.float64)
        c110 = np.asarray(grid[x1, y1, z0], dtype=np.float64)
        c111 = np.asarray(grid[x1, y1, z1], dtype=np.float64)
        values_object = (
            (1.0 - fx) * (1.0 - fy) * (1.0 - fz) * c000
            + (1.0 - fx) * (1.0 - fy) * fz * c001
            + (1.0 - fx) * fy * (1.0 - fz) * c010
            + (1.0 - fx) * fy * fz * c011
            + fx * (1.0 - fy) * (1.0 - fz) * c100
            + fx * (1.0 - fy) * fz * c101
            + fx * fy * (1.0 - fz) * c110
            + fx * fy * fz * c111
        ) * float(self._omomo_sdf_distance_scale_object)
        valid_points_object = points_object[valid_indices]
        self._omomo_sdf_last_query_count = int(valid_indices.size)
        self._omomo_sdf_last_exact_count = 0
        self._omomo_sdf_last_new_cell_count = 0
        outside_grid = ~inside_grid
        outside_delta = np.zeros_like(valid_points_object, dtype=np.float64)
        outside_norm = np.zeros(valid_indices.size, dtype=np.float64)
        if np.any(outside_grid):
            clipped_points = np.asarray(self._omomo_sdf_grid_min, dtype=np.float64) + valid_coordinates[outside_grid] * spacing
            outside_delta[outside_grid] = valid_points_object[outside_grid] - clipped_points
            outside_norm[outside_grid] = np.linalg.norm(outside_delta[outside_grid], axis=1)
            values_object[outside_grid] += outside_norm[outside_grid]
        if not np.all(np.isfinite(values_object)):
            raise FloatingPointError("OMOMO material SDF returned non-finite distances")
        distances[valid_indices] = values_object * scale
        if need_gradient:
            grid_gradient_object = np.stack((
                (
                    (1.0 - fy) * (1.0 - fz) * (c100 - c000)
                    + (1.0 - fy) * fz * (c101 - c001)
                    + fy * (1.0 - fz) * (c110 - c010)
                    + fy * fz * (c111 - c011)
                ) / spacing[0],
                (
                    (1.0 - fx) * (1.0 - fz) * (c010 - c000)
                    + (1.0 - fx) * fz * (c011 - c001)
                    + fx * (1.0 - fz) * (c110 - c100)
                    + fx * fz * (c111 - c101)
                ) / spacing[1],
                (
                    (1.0 - fx) * (1.0 - fy) * (c001 - c000)
                    + (1.0 - fx) * fy * (c011 - c010)
                    + fx * (1.0 - fy) * (c101 - c100)
                    + fx * fy * (c111 - c110)
                ) / spacing[2],
            ), axis=1) * float(self._omomo_sdf_distance_scale_object)
            gradient_object = grid_gradient_object
            if np.any(outside_grid):
                gradient_object = gradient_object.copy()
                gradient_object[finite_coordinates != valid_coordinates] = 0.0
                gradient_object[outside_grid] += outside_delta[outside_grid] / outside_norm[outside_grid, None]
            gradient_norm_object = np.linalg.norm(gradient_object, axis=1)
            undefined = ~np.all(np.isfinite(gradient_object), axis=1) | (gradient_norm_object <= 1e-12)
            gradient_required = (
                np.ones(valid_indices.size, dtype=bool)
                if distance_upper_bound is None
                else distances[valid_indices] <= distance_upper_bound[valid_indices]
            )
            if np.any(undefined & gradient_required):
                raise FloatingPointError("OMOMO material SDF query returned an undefined gradient")
            gradient_world = np.zeros_like(gradient_object)
            defined = ~undefined
            if np.any(defined):
                defined_gradient_world = np.einsum(
                    "ni,ji->nj",
                    gradient_object[defined],
                    rotation,
                )
                gradient_norm = np.linalg.norm(defined_gradient_world, axis=1)
                gradient_valid = np.all(np.isfinite(defined_gradient_world), axis=1) & (gradient_norm > 1e-12)
                if np.any(~gradient_valid & gradient_required[defined]):
                    raise FloatingPointError("OMOMO signed SDF zero-surface query returned an undefined normal")
                if np.any(gradient_valid):
                    # A trilinearly interpolated SDF need not have unit gradient.
                    gradient_world[np.flatnonzero(defined)[gradient_valid]] = defined_gradient_world[gradient_valid]
            gradients_world[valid_indices] = gradient_world
        return (distances, gradients_world) if need_gradient else distances

    def omomo_collision_gradient_world(
        self,
        points_world: Union[np.ndarray, Sequence[float]],
    ) -> np.ndarray:
        if not self._omomo_sdf_ready:
            raise RuntimeError("OMOMO signed SDF must be loaded before collision-gradient queries")
        _, gradients = self.omomo_signed_distance_world(points_world, need_gradient=True)
        return np.asarray(gradients, dtype=np.float64)

    def _to_obj(self, p_world: np.ndarray) -> np.ndarray:
        p = np.asarray(p_world, dtype=np.float64).reshape(-1, 3)
        R = self.T_obj_world[:3, :3]
        t = self.T_obj_world[:3, 3]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return p @ R.T + t

    def _to_world(self, p_obj: np.ndarray) -> np.ndarray:
        p = np.asarray(p_obj, dtype=np.float64).reshape(-1, 3)
        R = self.T_world_obj[:3, :3]
        t = self.T_world_obj[:3, 3]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return p @ R.T + t

    def surface_component_bounds_obj(self) -> np.ndarray:
        """Exact per-component object-frame AABBs for conservative broad phase."""
        if self._surface_component_bounds_obj_cache is None:
            faces = np.asarray(self.mesh.faces, dtype=np.int64).reshape(-1, 3)
            vertices = np.asarray(self.mesh.vertices, dtype=np.float64).reshape(-1, 3)
            components = trimesh.graph.connected_components(np.asarray(self.mesh.face_adjacency, dtype=np.int64).reshape(-1, 2), nodes=np.arange(faces.shape[0], dtype=np.int64), engine="scipy")
            if not components:
                raise ValueError(f"Object mesh has no connected surface component: {self.mesh_path}")
            self._surface_component_bounds_obj_cache = np.asarray([np.stack((np.min(component_vertices, axis=0), np.max(component_vertices, axis=0)), axis=0) for component in components for component_vertices in (vertices[np.unique(faces[np.asarray(component, dtype=np.int64)].reshape(-1))],)], dtype=np.float64).reshape(-1, 2, 3)
        return self._surface_component_bounds_obj_cache

    def _watertight_ray_crossing_counts(self, points_normalized: np.ndarray, direction: np.ndarray) -> np.ndarray:
        points = np.ascontiguousarray(points_normalized, dtype=np.float64)
        ray_directions = np.repeat(np.asarray(direction, dtype=np.float64).reshape(1, 3), points.shape[0], axis=0)
        hit_batches = self._watertight_ray_tree.intersect_ray(self._watertight_ray_vertices, self._watertight_ray_faces, points, ray_directions)
        counts = np.zeros(points.shape[0], dtype=np.int64)
        for point_index, hits in enumerate(hit_batches):
            parameters = np.sort(np.asarray([hit[1] for hit in hits], dtype=np.float64))
            if parameters.size:
                counts[point_index] = 1 + np.count_nonzero(np.diff(parameters) > _WATERTIGHT_RAY_HIT_MERGE_TOLERANCE)
        return counts

    def _watertight_contains_obj(self, points_obj: np.ndarray) -> np.ndarray:
        if self._watertight_ray_tree is None:
            raise ValueError("Watertight containment requires a watertight mesh")
        points = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        points_normalized = np.ascontiguousarray((points - self._watertight_ray_center) / self._watertight_ray_scale)
        inside = np.zeros(points.shape[0], dtype=bool)
        unresolved = np.flatnonzero(np.all((points_normalized >= self._watertight_ray_bounds[0]) & (points_normalized <= self._watertight_ray_bounds[1]), axis=1))
        for direction in _WATERTIGHT_RAY_DIRECTIONS:
            if not unresolved.size:
                break
            forward_inside = (self._watertight_ray_crossing_counts(points_normalized[unresolved], direction) & 1).astype(bool)
            inside[unresolved[forward_inside]] = True
            unresolved = unresolved[~forward_inside]
            if unresolved.size:
                backward_inside = (self._watertight_ray_crossing_counts(points_normalized[unresolved], -direction) & 1).astype(bool)
                unresolved = unresolved[backward_inside]
        if unresolved.size:
            squared_distance = np.asarray(self._watertight_ray_tree.squared_distance(self._watertight_ray_vertices, self._watertight_ray_faces, points_normalized[unresolved])[0], dtype=np.float64)
            unresolved = unresolved[squared_distance > _WATERTIGHT_SURFACE_TOLERANCE ** 2]
        if unresolved.size:
            raise RuntimeError(f"Forward-confirmed ray parity remained ambiguous for {unresolved.size} off-surface watertight-mesh query points")
        return inside

    def _unsigned_surface_query_obj(
        self,
        points_obj: np.ndarray,
        *,
        need_nearest: bool = False,
        feature_query_distance=None,
    ):
        points_obj = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        query_workers = (
            int(self.query_workers)
            if int(self.query_workers) > 0
            else -1
        )
        if points_obj.shape[0] >= self.parallel_query_threshold:
            d, idx = self._face_kdt.query(
                points_obj,
                k=1,
                workers=query_workers,
            )
        else:
            d, idx = self._face_kdt.query(points_obj, k=1)
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        nearest_obj = np.asarray(self._face_samples[idx], dtype=np.float64).reshape(-1, 3)
        normals_obj = np.asarray(self._face_normals[idx], dtype=np.float64).reshape(-1, 3)
        unsigned = np.asarray(d, dtype=np.float64).reshape(-1)
        if self._feature_kdt is not None and self._feature_samples.shape[0] > 0:
            if feature_query_distance is None:
                query_mask = np.ones(points_obj.shape[0], dtype=bool)
                query_limit = np.inf
                query_limits = None
            else:
                query_limits = np.asarray(feature_query_distance, dtype=np.float64)
                if query_limits.ndim == 0:
                    query_limit = float(query_limits)
                    query_mask = unsigned <= query_limit
                    query_limits = None
                else:
                    query_limits = query_limits.reshape(-1)
                    if query_limits.shape[0] != points_obj.shape[0]:
                        raise ValueError("feature_query_distance must be scalar or match points")
                    query_mask = unsigned <= query_limits
                    query_limit = float(np.max(query_limits[query_mask])) if np.any(query_mask) else 0.0
            if np.any(query_mask):
                query_points = points_obj[query_mask]
                if query_points.shape[0] >= self.parallel_query_threshold:
                    fd, fidx = self._feature_kdt.query(
                        query_points,
                        k=1,
                        distance_upper_bound=query_limit,
                        workers=query_workers,
                    )
                else:
                    fd, fidx = self._feature_kdt.query(query_points, k=1, distance_upper_bound=query_limit)
                fd = np.asarray(fd, dtype=np.float64).reshape(-1)
                fidx = np.asarray(fidx, dtype=np.int64).reshape(-1)
                valid = np.isfinite(fd) & (fidx >= 0) & (fidx < self._feature_samples.shape[0])
                if query_limits is not None:
                    valid &= fd <= query_limits[query_mask]
                replace = valid & (fd < unsigned[query_mask])
                if np.any(replace):
                    query_indices = np.flatnonzero(query_mask)
                    replace_indices = query_indices[replace]
                    feature_indices = fidx[replace]
                    unsigned[replace_indices] = fd[replace]
                    nearest_obj[replace_indices] = self._feature_samples[feature_indices]
                    normals_obj[replace_indices] = self._feature_normals[feature_indices]
        if need_nearest:
            return unsigned, nearest_obj, normals_obj
        return unsigned, None, None

    def _exact_surface_query_obj(
        self,
        points_obj: np.ndarray,
        *,
        need_nearest: bool = False,
        feature_query_distance=None,
    ):
        points_obj = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        unsigned, nearest_obj, normals_obj = self._unsigned_surface_query_obj(points_obj, need_nearest=True, feature_query_distance=feature_query_distance)
        signed = np.einsum("ij,ij->i", points_obj - nearest_obj, normals_obj)
        if bool(self.mesh.is_watertight):
            surface = unsigned <= _WATERTIGHT_SURFACE_TOLERANCE
            inside_candidates = np.flatnonzero((signed < 0.0) & ~surface)
            inside = np.zeros((points_obj.shape[0],), dtype=bool)
            if inside_candidates.size:
                inside[inside_candidates] = self._watertight_contains_obj(points_obj[inside_candidates])
            signed = np.where(surface, 0.0, np.where(inside, -unsigned, unsigned))
        if need_nearest:
            return unsigned, signed, nearest_obj, normals_obj
        return unsigned, signed, None, None

    def prepare_query_grid(
        self,
        voxel_size_m: float = 0.002,
        padding_m: float = 0.012,
        exact_band_m: float = 0.002,
        max_grid_points: int = 2_000_000,
    ) -> dict:
        voxel = float(voxel_size_m)
        padding = float(max(0.0, padding_m))
        exact_band = float(max(0.0, exact_band_m))
        if not np.isfinite(voxel) or voxel <= 0.0:
            raise ValueError("voxel_size_m must be positive")
        bounds = np.asarray(self.mesh.bounds, dtype=np.float64).reshape(2, 3)
        origin = bounds[0] - padding
        extent = np.maximum(bounds[1] - bounds[0] + 2.0 * padding, voxel)

        def _dims_for(v: float) -> np.ndarray:
            return np.ceil(extent / float(v)).astype(np.int64) + 1

        dims = _dims_for(voxel)
        total = int(np.prod(dims))
        if max_grid_points is not None and int(max_grid_points) > 0 and total > int(max_grid_points):
            scale = float(total / int(max_grid_points)) ** (1.0 / 3.0)
            voxel = voxel * scale
            dims = _dims_for(voxel)
            total = int(np.prod(dims))

        if (
            self._grid_ready
            and self._grid_dims is not None
            and np.array_equal(self._grid_dims, dims)
            and abs(float(self._grid_voxel_m) - voxel) <= 1e-12
            and abs(float(self._grid_exact_band_m) - exact_band) <= 1e-12
            and np.allclose(np.asarray(self._grid_origin, dtype=np.float64), origin)
        ):
            return {
                "enabled": True,
                "voxel_size_m": float(self._grid_voxel_m),
                "exact_band_m": float(self._grid_exact_band_m),
                "grid_points": int(self.query_grid_points),
                "dims": tuple(int(v) for v in self._grid_dims),
                "build_s": float(self.query_grid_build_s),
            }

        t0 = time.perf_counter()
        nx, ny, nz = (int(v) for v in dims)
        unsigned_flat = np.empty(total, dtype=np.float32)
        signed_flat = np.empty(total, dtype=np.float32)
        normals_flat = np.empty((total, 3), dtype=np.float32)
        ys = origin[1] + voxel * np.arange(ny, dtype=np.float64)
        zs = origin[2] + voxel * np.arange(nz, dtype=np.float64)
        yz = np.stack(np.meshgrid(ys, zs, indexing="ij"), axis=-1).reshape(-1, 2)
        block = int(yz.shape[0])
        chunk_x = max(1, min(nx, max(1, 250_000 // max(block, 1))))
        for ix0 in range(0, nx, chunk_x):
            ix1 = min(nx, ix0 + chunk_x)
            x_vals = origin[0] + voxel * np.arange(ix0, ix1, dtype=np.float64)
            pts = np.empty(((ix1 - ix0) * block, 3), dtype=np.float64)
            pts[:, 0] = np.repeat(x_vals, block)
            pts[:, 1:] = np.tile(yz, (ix1 - ix0, 1))
            unsigned, signed, _, normals = self._exact_surface_query_obj(pts, need_nearest=True)
            start = ix0 * block
            end = ix1 * block
            unsigned_flat[start:end] = unsigned.astype(np.float32)
            signed_flat[start:end] = signed.astype(np.float32)
            normals_flat[start:end] = normals.astype(np.float32)

        shape = (nx, ny, nz)
        self._grid_origin = np.asarray(origin, dtype=np.float64)
        self._grid_dims = np.asarray(dims, dtype=np.int64)
        self._grid_voxel_m = float(voxel)
        self._grid_exact_band_m = float(exact_band)
        self._grid_unsigned = unsigned_flat.reshape(shape)
        self._grid_signed = signed_flat.reshape(shape)
        self._grid_normals = normals_flat.reshape(shape + (3,))
        self._grid_ready = True
        self.query_grid_points = int(total)
        self.query_grid_build_s = float(time.perf_counter() - t0)
        return {
            "enabled": True,
            "voxel_size_m": float(self._grid_voxel_m),
            "exact_band_m": float(self._grid_exact_band_m),
            "grid_points": int(self.query_grid_points),
            "dims": tuple(int(v) for v in self._grid_dims),
            "build_s": float(self.query_grid_build_s),
        }

    def _grid_sample_obj(self, points_obj: np.ndarray, *, need_nearest: bool = False, feature_query_distance=None):
        points_obj = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        n = points_obj.shape[0]
        unsigned = np.empty(n, dtype=np.float64)
        signed = np.empty(n, dtype=np.float64)
        nearest_obj = np.empty((n, 3), dtype=np.float64) if need_nearest else None
        normals_obj = np.empty((n, 3), dtype=np.float64) if need_nearest else None
        coords = (points_obj - np.asarray(self._grid_origin, dtype=np.float64)) / float(self._grid_voxel_m)
        dims = np.asarray(self._grid_dims, dtype=np.float64)
        inside = np.all((coords >= 0.0) & (coords <= (dims - 1.0)), axis=1)
        exact_mask = ~inside
        if np.any(inside):
            inside_idx = np.where(inside)[0]
            c = coords[inside_idx].T
            unsigned_i = map_coordinates(self._grid_unsigned, c, order=1, mode="nearest")
            signed_i = map_coordinates(self._grid_signed, c, order=1, mode="nearest")
            unsigned[inside_idx] = np.asarray(unsigned_i, dtype=np.float64)
            signed[inside_idx] = np.asarray(signed_i, dtype=np.float64)
            exact_mask[inside_idx] |= unsigned[inside_idx] <= float(self._grid_exact_band_m)
            if need_nearest:
                normal_i = np.stack(
                    [
                        map_coordinates(self._grid_normals[..., j], c, order=1, mode="nearest")
                        for j in range(3)
                    ],
                    axis=1,
                ).astype(np.float64)
                n_norm = np.linalg.norm(normal_i, axis=1)
                valid = n_norm > 1e-12
                normal_i[valid] = normal_i[valid] / n_norm[valid, None]
                normal_i[~valid] = 0.0
                normals_obj[inside_idx] = normal_i
                nearest_obj[inside_idx] = points_obj[inside_idx] - signed[inside_idx, None] * normal_i
        if np.any(exact_mask):
            exact_idx = np.where(exact_mask)[0]
            exact_feature_query_distance = None
            if feature_query_distance is not None:
                query_limits = np.asarray(feature_query_distance, dtype=np.float64)
                exact_feature_query_distance = query_limits if query_limits.ndim == 0 else query_limits.reshape(-1)[exact_idx]
            ex_unsigned, ex_signed, ex_nearest, ex_normals = self._exact_surface_query_obj(
                points_obj[exact_idx],
                need_nearest=need_nearest,
                feature_query_distance=exact_feature_query_distance,
            )
            unsigned[exact_idx] = ex_unsigned
            signed[exact_idx] = ex_signed
            if need_nearest:
                nearest_obj[exact_idx] = ex_nearest
                normals_obj[exact_idx] = ex_normals
        return unsigned, signed, nearest_obj, normals_obj

    def unsigned_surface_query_world(
        self,
        points_world: Union[np.ndarray, Sequence[float]],
        *,
        need_nearest: bool = False,
        feature_query_distance=None,
    ):
        """Query unsigned sampled-surface distance without mesh containment work."""
        points_world = np.asarray(points_world, dtype=np.float64)
        points_world_2d = points_world.reshape(-1, 3)
        finite_mask = np.all(np.isfinite(points_world_2d), axis=1)
        unsigned = np.full(points_world_2d.shape[0], np.nan, dtype=np.float64)
        nearest_world = np.full((points_world_2d.shape[0], 3), np.nan, dtype=np.float64) if need_nearest else None
        normals_world = np.full((points_world_2d.shape[0], 3), np.nan, dtype=np.float64) if need_nearest else None
        if not np.any(finite_mask):
            return unsigned, nearest_world, normals_world
        points_obj = self._to_obj(points_world_2d[finite_mask])
        finite_feature_query_distance = None
        if feature_query_distance is not None:
            query_limits = np.asarray(feature_query_distance, dtype=np.float64)
            finite_feature_query_distance = query_limits if query_limits.ndim == 0 else query_limits.reshape(-1)[finite_mask]
        if self._grid_ready:
            q_unsigned, _, nearest_obj, normals_obj = self._grid_sample_obj(points_obj, need_nearest=need_nearest, feature_query_distance=finite_feature_query_distance)
        else:
            q_unsigned, nearest_obj, normals_obj = self._unsigned_surface_query_obj(points_obj, need_nearest=need_nearest, feature_query_distance=finite_feature_query_distance)
        unsigned[finite_mask] = q_unsigned
        if not need_nearest:
            return unsigned, None, None
        q_nearest_world = self._to_world(nearest_obj).reshape(-1, 3)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            q_normals_world = normals_obj @ np.asarray(self.T_world_obj[:3, :3], dtype=np.float64).T
        n_norm = np.linalg.norm(q_normals_world, axis=1)
        valid = n_norm > 1e-12
        q_normals_world[valid] = q_normals_world[valid] / n_norm[valid, None]
        q_normals_world[~valid] = 0.0
        nearest_world[finite_mask] = q_nearest_world
        normals_world[finite_mask] = q_normals_world
        return unsigned, nearest_world, normals_world

    def surface_query_world(
        self,
        points_world: Union[np.ndarray, Sequence[float]],
        *,
        need_nearest: bool = False,
        feature_query_distance=None,
    ):
        points_world = np.asarray(points_world, dtype=np.float64)
        points_world_2d = points_world.reshape(-1, 3)
        finite_mask = np.all(np.isfinite(points_world_2d), axis=1)
        unsigned = np.full(points_world_2d.shape[0], np.nan, dtype=np.float64)
        signed = np.full(points_world_2d.shape[0], np.nan, dtype=np.float64)
        nearest_world = np.full((points_world_2d.shape[0], 3), np.nan, dtype=np.float64) if need_nearest else None
        normals_world = np.full((points_world_2d.shape[0], 3), np.nan, dtype=np.float64) if need_nearest else None
        if not np.any(finite_mask):
            return unsigned, signed, nearest_world, normals_world
        points_obj = self._to_obj(points_world_2d[finite_mask])
        finite_feature_query_distance = None
        if feature_query_distance is not None:
            query_limits = np.asarray(feature_query_distance, dtype=np.float64)
            finite_feature_query_distance = query_limits if query_limits.ndim == 0 else query_limits.reshape(-1)[finite_mask]
        if self._grid_ready:
            q_unsigned, q_signed, nearest_obj, normals_obj = self._grid_sample_obj(
                points_obj,
                need_nearest=need_nearest,
                feature_query_distance=finite_feature_query_distance,
            )
        else:
            q_unsigned, q_signed, nearest_obj, normals_obj = self._exact_surface_query_obj(
                points_obj,
                need_nearest=need_nearest,
                feature_query_distance=finite_feature_query_distance,
            )
        unsigned[finite_mask] = q_unsigned
        signed[finite_mask] = q_signed
        if not need_nearest:
            return unsigned, signed, None, None
        q_nearest_world = self._to_world(nearest_obj).reshape(-1, 3)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            q_normals_world = normals_obj @ np.asarray(self.T_world_obj[:3, :3], dtype=np.float64).T
        n_norm = np.linalg.norm(q_normals_world, axis=1)
        valid = n_norm > 1e-12
        q_normals_world[valid] = q_normals_world[valid] / n_norm[valid, None]
        q_normals_world[~valid] = 0.0
        nearest_world[finite_mask] = q_nearest_world
        normals_world[finite_mask] = q_normals_world
        return unsigned, signed, nearest_world, normals_world

    def signed_distance(self, p_world: Union[np.ndarray, Sequence[float]]) -> Union[float, np.ndarray]:
        _, sd, _, _ = self.surface_query_world(p_world, need_nearest=False)
        sd = np.asarray(sd, dtype=np.float64)
        if np.asarray(p_world).ndim == 1:
            return float(sd[0])
        return sd

    def closest_surface_obj(self, p_obj: Union[np.ndarray, Sequence[float]]) -> Tuple[np.ndarray, np.ndarray, float]:
        """Nearest sampled surface point and outward normal in object coordinates."""
        p = np.asarray(p_obj, dtype=np.float64).reshape(3)
        _, _, nearest, normals = self._exact_surface_query_obj(
            p.reshape(1, 3),
            need_nearest=True,
            feature_query_distance=np.inf,
        )
        ps = np.asarray(nearest, dtype=np.float64).reshape(3)
        ns = np.asarray(normals, dtype=np.float64).reshape(3)
        ns_norm = float(np.linalg.norm(ns))
        if ns_norm > 1e-12:
            ns = ns / ns_norm
        sd = float(np.dot(p - ps, ns))
        return ps, ns, sd

    def closest_surface_world(self, p_world: Union[np.ndarray, Sequence[float]]) -> Tuple[np.ndarray, np.ndarray, float]:
        """Nearest sampled surface point and outward normal in world coordinates."""
        p_obj = self._to_obj(p_world).reshape(3)
        ps_obj, ns_obj, sd = self.closest_surface_obj(p_obj)
        ps_world = self._to_world(ps_obj).reshape(3)
        ns_world = self.T_world_obj[:3, :3] @ ns_obj
        ns_norm = float(np.linalg.norm(ns_world))
        if ns_norm > 1e-12:
            ns_world = ns_world / ns_norm
        return ps_world, ns_world, sd


    def sdf(self, p_world):
        return self.signed_distance(p_world)

    def distance(self, p_world):
        d, _, _, _ = self.surface_query_world(p_world, need_nearest=False)
        d = np.asarray(d, dtype=np.float64)
        if np.asarray(p_world).ndim == 1:
            return float(d[0])
        return d

_SampledApproxMeshSDF = ApproxMeshSDF
EXACT_SURFACE_QUERY_INSTANCES = []


class _ExactTriangleApproxMeshSDF(_SampledApproxMeshSDF):
    """Production ApproxMeshSDF with exact triangle-surface proximity."""

    use_exact_triangle_surface = True

    def __post_init__(self):
        super().__post_init__()
        self._exact_surface_tree = None
        self._exact_surface_vertices = None
        self._exact_surface_faces = None
        self._exact_surface_face_normals = None
        self.exact_surface_aabb_build_s = 0.0
        self.exact_surface_query_calls = 0
        self.exact_surface_query_points = 0
        self.exact_surface_triangle_query_s = 0.0
        self.exact_surface_containment_s = 0.0
        EXACT_SURFACE_QUERY_INSTANCES.append(self)

    def _ensure_exact_surface_tree(self) -> None:
        if self._exact_surface_tree is not None:
            return
        started = time.perf_counter()
        self._exact_surface_vertices = np.ascontiguousarray(self._query_mesh.vertices, dtype=np.float64)
        self._exact_surface_faces = np.ascontiguousarray(self._query_mesh.faces, dtype=np.int64)
        if self._exact_surface_vertices.ndim != 2 or self._exact_surface_vertices.shape[1] != 3 or self._exact_surface_faces.ndim != 2 or self._exact_surface_faces.shape[1] != 3 or not len(self._exact_surface_faces):
            raise ValueError(f"Postprocessed object mesh has no triangle surface: {self.mesh_path}")
        triangle_cross = np.cross(self._exact_surface_vertices[self._exact_surface_faces[:, 1]] - self._exact_surface_vertices[self._exact_surface_faces[:, 0]], self._exact_surface_vertices[self._exact_surface_faces[:, 2]] - self._exact_surface_vertices[self._exact_surface_faces[:, 0]])
        triangle_area2 = np.linalg.norm(triangle_cross, axis=1)
        if not np.all(np.isfinite(triangle_area2)) or not np.any(triangle_area2 > 0.0):
            raise ValueError(f"Postprocessed object mesh has no finite triangle surface: {self.mesh_path}")
        # Exact Boolean intersections can export collinear triangles; zero-area faces carry no material surface.
        positive_area = triangle_area2 > 0.0
        self._exact_surface_faces, triangle_cross, triangle_area2 = self._exact_surface_faces[positive_area], triangle_cross[positive_area], triangle_area2[positive_area]
        self._exact_surface_face_normals = np.ascontiguousarray(triangle_cross / triangle_area2[:, None], dtype=np.float64)
        self._exact_surface_tree = igl.AABB()
        self._exact_surface_tree.init(self._exact_surface_vertices, self._exact_surface_faces)
        self.exact_surface_aabb_build_s = float(time.perf_counter() - started)

    def _triangle_surface_query_obj(self, points_obj: np.ndarray):
        points = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        if not np.all(np.isfinite(points)):
            raise ValueError("Object-frame surface query points must be finite")
        if not len(points):
            return np.empty((0,), dtype=np.float64), np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.int64)
        self._ensure_exact_surface_tree()
        self.exact_surface_query_calls += 1
        self.exact_surface_query_points += int(len(points))
        query_started = time.perf_counter()
        _, face_index, closest = self._exact_surface_tree.squared_distance(self._exact_surface_vertices, self._exact_surface_faces, np.ascontiguousarray(points))
        face_index = np.asarray(face_index, dtype=np.int64).reshape(-1)
        closest = np.asarray(closest, dtype=np.float64).reshape(-1, 3)
        if face_index.shape != (len(points),) or np.any(face_index < 0) or np.any(face_index >= len(self._exact_surface_faces)) or not np.all(np.isfinite(closest)):
            raise RuntimeError("Exact triangle AABB returned an invalid surface witness")
        displacement = points - closest
        unsigned = np.linalg.norm(displacement, axis=1)
        surface = unsigned <= _WATERTIGHT_SURFACE_TOLERANCE
        unsigned[surface] = 0.0
        unsigned_gradient = np.empty_like(displacement)
        off_surface = ~surface
        unsigned_gradient[off_surface] = displacement[off_surface] / unsigned[off_surface, None]
        unsigned_gradient[surface] = self._exact_surface_face_normals[face_index[surface]]
        if not np.all(np.isfinite(unsigned)) or not np.all(np.isfinite(unsigned_gradient)):
            raise FloatingPointError("Exact triangle surface query returned a non-finite value or gradient")
        self.exact_surface_triangle_query_s += float(time.perf_counter() - query_started)
        return unsigned, closest, unsigned_gradient, face_index

    @staticmethod
    def _validate_feature_query_distance(feature_query_distance, point_count: int) -> None:
        if feature_query_distance is None:
            return
        query_limits = np.asarray(feature_query_distance, dtype=np.float64)
        if query_limits.ndim > 0 and query_limits.reshape(-1).shape != (int(point_count),):
            raise ValueError("feature_query_distance must be scalar or match points")

    def _unsigned_surface_query_obj(self, points_obj: np.ndarray, *, need_nearest: bool = False, feature_query_distance=None):
        points = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        self._validate_feature_query_distance(feature_query_distance, len(points))
        unsigned, nearest_obj, unsigned_gradient, _ = self._triangle_surface_query_obj(points)
        return (unsigned, nearest_obj, unsigned_gradient) if need_nearest else (unsigned, None, None)

    def _exact_surface_query_obj(self, points_obj: np.ndarray, *, need_nearest: bool = False, feature_query_distance=None):
        points = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        self._validate_feature_query_distance(feature_query_distance, len(points))
        unsigned, nearest_obj, unsigned_gradient, face_index = self._triangle_surface_query_obj(points)
        face_normals = self._exact_surface_face_normals[face_index]
        oriented = np.einsum("ij,ij->i", points - nearest_obj, face_normals)
        surface = unsigned <= _WATERTIGHT_SURFACE_TOLERANCE
        negative = (oriented < 0.0) & ~surface
        if bool(self.mesh.is_watertight):
            inside_candidates = np.flatnonzero(~surface)
            inside = np.zeros((len(points),), dtype=bool)
            if inside_candidates.size:
                containment_started = time.perf_counter()
                inside[inside_candidates] = self._watertight_contains_obj(points[inside_candidates])
                self.exact_surface_containment_s += float(time.perf_counter() - containment_started)
            negative = inside
        sign = np.where(negative, -1.0, 1.0)
        signed = np.where(surface, 0.0, sign * unsigned)
        signed_gradient = sign[:, None] * unsigned_gradient
        signed_gradient[surface] = face_normals[surface]
        if not np.all(np.isfinite(signed)) or not np.all(np.isfinite(signed_gradient)):
            raise FloatingPointError("Exact signed surface query returned a non-finite value or gradient")
        return (unsigned, signed, nearest_obj, signed_gradient) if need_nearest else (unsigned, signed, None, None)

    def _surface_world_scale(self) -> float:
        if not bool(self._omomo_pose_uniform) or not bool(self._omomo_pose_rigid) or not np.isfinite(self._omomo_pose_scale) or float(self._omomo_pose_scale) <= 0.0:
            raise ValueError("Triangle-surface world queries require a rigid pose with positive uniform scale")
        return float(self._omomo_pose_scale)


    def _direct_surface_query_world(self, points_world, *, signed: bool, need_nearest: bool, feature_query_distance):
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        finite = np.all(np.isfinite(points), axis=1)
        unsigned_world = np.full((len(points),), np.nan, dtype=np.float64)
        signed_world = np.full((len(points),), np.nan, dtype=np.float64) if signed else None
        nearest_world = np.full((len(points), 3), np.nan, dtype=np.float64) if need_nearest else None
        normals_world = np.full((len(points), 3), np.nan, dtype=np.float64) if need_nearest else None
        if not np.any(finite):
            return (unsigned_world, signed_world, nearest_world, normals_world) if signed else (unsigned_world, nearest_world, normals_world)
        scale = self._surface_world_scale()
        finite_feature_distance = None
        if feature_query_distance is not None:
            query_limits = np.asarray(feature_query_distance, dtype=np.float64)
            if query_limits.ndim == 0:
                finite_feature_distance = query_limits / scale
            else:
                query_limits = query_limits.reshape(-1)
                if query_limits.shape != (len(points),):
                    raise ValueError("feature_query_distance must be scalar or match points")
                finite_feature_distance = query_limits[finite] / scale
        points_obj = self._to_obj(points[finite])
        if signed:
            unsigned_obj, signed_obj, nearest_obj, normals_obj = self._exact_surface_query_obj(points_obj, need_nearest=need_nearest, feature_query_distance=finite_feature_distance)
            signed_world[finite] = np.asarray(signed_obj, dtype=np.float64) * scale
        else:
            unsigned_obj, nearest_obj, normals_obj = self._unsigned_surface_query_obj(points_obj, need_nearest=need_nearest, feature_query_distance=finite_feature_distance)
        unsigned_world[finite] = np.asarray(unsigned_obj, dtype=np.float64) * scale
        if not need_nearest:
            return (unsigned_world, signed_world, None, None) if signed else (unsigned_world, None, None)
        query_nearest_world = self._to_world(nearest_obj).reshape(-1, 3)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            query_normals_world = np.asarray(normals_obj, dtype=np.float64).reshape(-1, 3) @ np.asarray(self.T_world_obj[:3, :3], dtype=np.float64).T
        normal_norm = np.linalg.norm(query_normals_world, axis=1)
        valid_normal = normal_norm > 1e-12
        query_normals_world[valid_normal] /= normal_norm[valid_normal, None]
        query_normals_world[~valid_normal] = 0.0
        nearest_world[finite] = query_nearest_world
        normals_world[finite] = query_normals_world
        return (unsigned_world, signed_world, nearest_world, normals_world) if signed else (unsigned_world, nearest_world, normals_world)

    def unsigned_surface_query_world(self, points_world, *, need_nearest: bool = False, feature_query_distance=None):
        return self._direct_surface_query_world(points_world, signed=False, need_nearest=need_nearest, feature_query_distance=feature_query_distance)

    def surface_query_world(self, points_world, *, need_nearest: bool = False, feature_query_distance=None):
        return self._direct_surface_query_world(points_world, signed=True, need_nearest=need_nearest, feature_query_distance=feature_query_distance)

    def closest_surface_world(self, p_world):
        point, normal, signed_object = super().closest_surface_world(p_world)
        return point, normal, float(signed_object) * self._surface_world_scale()

EXACT_BOUNDARY_SDF_INSTANCES = []
VOXEL_MATERIAL_SDF_INSTANCES = EXACT_BOUNDARY_SDF_INSTANCES


class HumotoMeshSDF(_ExactTriangleApproxMeshSDF):
    """ApproxMeshSDF with exact triangle geometry and cached union sign."""

    def _watertight_contains_obj(self, points_obj):
        points = np.ascontiguousarray(points_obj, dtype=np.float64).reshape(-1, 3)
        inside = np.zeros(len(points), dtype=bool)
        selected = np.flatnonzero(np.all((points >= self._query_mesh.bounds[0]) & (points <= self._query_mesh.bounds[1]), axis=1))
        if selected.size:
            if self._winding_number_tree is None: self._winding_number_tree = WindingCache(np.ascontiguousarray(self._query_mesh.vertices), np.ascontiguousarray(self._query_mesh.faces))
            winding = self._winding_number_tree.query(points[selected])
            if not np.all(np.isfinite(winding)): raise FloatingPointError(f"Nonfinite HUMOTO material winding: {self.mesh_path}")
            inside[selected] = winding > 0.5
        return inside

    def _prepare_surface_query_mesh(self):
        if not self.mesh.is_watertight or self.mesh.body_count <= 1:
            return self.mesh
        from igl.copyleft.cgal import mesh_boolean
        # Signed shell orientation distinguishes material overlap from a cavity.
        oriented = self.mesh.copy()
        oriented.fix_normals(multibody=False)
        vertices, faces, _ = mesh_boolean(np.ascontiguousarray(oriented.vertices), np.ascontiguousarray(oriented.faces), np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), "union")
        # Exact intersections can map to identical float vertices on export.
        vertices, inverse = np.unique(vertices, axis=0, return_inverse=True)
        faces = inverse[faces]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])]
        boundary = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        # Touching solids can share an edge with four incident faces; their oriented boundary is still closed.
        edge_balance = np.bincount(boundary.edges_unique_inverse, weights=np.where(boundary.edges[:, 0] < boundary.edges[:, 1], 1, -1), minlength=len(boundary.edges_unique))
        if not len(faces) or not np.all(np.isfinite(vertices)) or np.any(edge_balance) or not boundary.is_winding_consistent:
            raise ValueError(f"HUMOTO material union has an invalid closed boundary: {self.mesh_path}")
        return boundary

    def __post_init__(self):
        super().__post_init__()
        self._winding_number_tree = None
        self.exact_boundary_query_calls = 0
        self.exact_boundary_query_points = 0
        self.exact_boundary_query_s = 0.0
        self.exact_boundary_prepare_calls = 0
        edge_incidence = np.bincount(np.asarray(self.mesh.edges_unique_inverse, dtype=np.int64), minlength=len(self.mesh.edges_unique))
        self.surface_boundary_edge_count = int(np.count_nonzero(edge_incidence == 1))
        self.surface_nonmanifold_edge_count = int(np.count_nonzero(edge_incidence > 2))
        surface_components = trimesh.graph.connected_components(np.asarray(self.mesh.face_adjacency, dtype=np.int64).reshape(-1, 2), nodes=np.arange(len(self.mesh.faces), dtype=np.int64), engine="scipy")
        self.surface_component_count = int(len(surface_components))
        self._component_union_winding = bool(not self.mesh.is_watertight and self.surface_boundary_edge_count == 0 and self.mesh.is_winding_consistent)
        self.material_signed_distance_available = bool(self._component_union_winding)
        self.material_surface_collision_required = bool(not self.mesh.is_watertight)
        self._union_sign_field = None
        self._union_sdf_field = None
        self.union_sdf_query_calls = 0
        self.union_sdf_query_points = 0
        self.union_sdf_query_s = 0.0
        self.union_sdf_undefined_gradient_points = 0
        self.winding_query_calls = 0
        self.winding_query_points = 0
        self.winding_query_s = 0.0
        EXACT_BOUNDARY_SDF_INSTANCES.append(self)

    def _triangle_surface_query_obj(self, points_obj: np.ndarray):
        points = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        started = time.perf_counter()
        result = super()._triangle_surface_query_obj(points)
        self.exact_boundary_query_calls += 1
        self.exact_boundary_query_points += int(len(points))
        self.exact_boundary_query_s += float(time.perf_counter() - started)
        return result


    def _union_field_identity(self, voxel: float, padding: float) -> str:
        self._ensure_exact_surface_tree()
        digest = hashlib.sha256()
        digest.update(b"humoto_union_sign_v1")
        digest.update(np.asarray((voxel, padding), dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(self._exact_surface_vertices, dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(self._exact_surface_faces, dtype=np.int64).tobytes())
        return digest.hexdigest()

    @staticmethod
    def _validate_union_field(field: dict, identity: str, origin: np.ndarray, dims: np.ndarray, voxel: float, total: int) -> dict:
        packed = np.asarray(field["packed_inside"], dtype=np.uint8).reshape(-1)
        if str(field["identity"]) != identity or not np.array_equal(np.asarray(field["dims"], dtype=np.int64), dims) or not np.allclose(np.asarray(field["origin"], dtype=np.float64), origin, rtol=0.0, atol=0.0) or float(field["voxel_size_m"]) != voxel or packed.size != (total + 7) // 8:
            raise ValueError("Cached HUMOTO union sign field does not match its exact mesh contract")
        return {**field, "identity": identity, "origin": np.asarray(origin, dtype=np.float64), "dims": np.asarray(dims, dtype=np.int64), "voxel_size_m": float(voxel), "grid_points": int(total), "packed_inside": packed}

    def _ensure_union_sign_field(self, voxel: float, padding: float, chunk_points: int) -> dict:
        identity = self._union_field_identity(voxel, padding)
        bounds = np.asarray(self.mesh.bounds, dtype=np.float64).reshape(2, 3)
        origin = bounds[0] - padding
        dims = np.ceil((bounds[1] - bounds[0] + 2.0 * padding) / voxel).astype(np.int64) + 1
        total = int(np.prod(dims))
        cached = _UNION_SIGN_FIELD_CACHE.get(identity)
        if cached is not None:
            return self._validate_union_field(cached, identity, origin, dims, voxel, total)
        cache_path = UNION_SIGN_CACHE_DIR / f"{identity}.npz"
        load_started = time.perf_counter()
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as data:
                field = {"identity": str(np.asarray(data["identity"]).item()), "origin": np.asarray(data["origin"], dtype=np.float64), "dims": np.asarray(data["dims"], dtype=np.int64), "voxel_size_m": float(np.asarray(data["voxel_size_m"]).item()), "packed_inside": np.asarray(data["packed_inside"], dtype=np.uint8), "build_s": float(np.asarray(data["build_s"]).item()), "build_winding_calls": int(np.asarray(data["build_winding_calls"]).item()), "build_winding_points": int(np.asarray(data["build_winding_points"]).item()), "build_winding_s": float(np.asarray(data["build_winding_s"]).item()), "cache_path": str(cache_path), "cache_source": "disk", "load_s": float(time.perf_counter() - load_started)}
            field = self._validate_union_field(field, identity, origin, dims, voxel, total)
            _UNION_SIGN_FIELD_CACHE[identity] = field
            return field
        build_started = time.perf_counter()
        inside = np.empty((total,), dtype=bool)
        ny, nz = int(dims[1]), int(dims[2])
        yz_count = ny * nz
        chunk_x = max(1, min(int(dims[0]), int(chunk_points) // yz_count))
        ys = origin[1] + voxel * np.arange(ny, dtype=np.float64)
        zs = origin[2] + voxel * np.arange(nz, dtype=np.float64)
        yz = np.stack(np.meshgrid(ys, zs, indexing="ij"), axis=-1).reshape(-1, 2)
        winding_calls, winding_points, winding_seconds = 0, 0, 0.0
        for first_x in range(0, int(dims[0]), chunk_x):
            last_x = min(int(dims[0]), first_x + chunk_x)
            xs = origin[0] + voxel * np.arange(first_x, last_x, dtype=np.float64)
            points = np.empty(((last_x - first_x) * yz_count, 3), dtype=np.float64)
            points[:, 0] = np.repeat(xs, yz_count)
            points[:, 1:] = np.tile(yz, (last_x - first_x, 1))
            winding_started = time.perf_counter()
            winding = np.asarray(igl.fast_winding_number(self._exact_surface_vertices, self._exact_surface_faces, np.ascontiguousarray(points)), dtype=np.float64).reshape(-1)
            winding_seconds += float(time.perf_counter() - winding_started)
            winding_calls += 1
            winding_points += int(len(points))
            if winding.shape != (len(points),) or not np.all(np.isfinite(winding)):
                raise FloatingPointError("HUMOTO union sign field construction returned non-finite winding numbers")
            inside[first_x * yz_count:last_x * yz_count] = winding > 0.5
        packed = np.packbits(inside, bitorder="little")
        field = self._validate_union_field({"identity": identity, "origin": origin, "dims": dims, "voxel_size_m": voxel, "packed_inside": packed, "build_s": float(time.perf_counter() - build_started), "build_winding_calls": winding_calls, "build_winding_points": winding_points, "build_winding_s": winding_seconds, "cache_path": str(cache_path), "cache_source": "built", "load_s": 0.0}, identity, origin, dims, voxel, total)
        UNION_SIGN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary_path, identity=np.asarray(identity), origin=origin, dims=dims, voxel_size_m=np.asarray(voxel), packed_inside=packed, build_s=np.asarray(field["build_s"]), build_winding_calls=np.asarray(winding_calls), build_winding_points=np.asarray(winding_points), build_winding_s=np.asarray(winding_seconds))
        temporary_path.replace(cache_path)
        _UNION_SIGN_FIELD_CACHE[identity] = field
        return field

    @staticmethod
    def _validate_union_sdf_field(field: dict, sign_field: dict) -> dict:
        signed = np.asarray(field["signed_distance"], dtype=np.float32)
        normals = np.asarray(field["normal_q"], dtype=np.int8)
        dims = np.asarray(sign_field["dims"], dtype=np.int64)
        if str(field["identity"]) != str(sign_field["identity"]) or signed.shape != tuple(dims.tolist()) or normals.shape != tuple(dims.tolist()) + (3,) or not np.all(np.isfinite(signed)) or np.any(np.all(normals == 0, axis=3)):
            raise ValueError("Cached HUMOTO union SDF does not match its occupied-union contract")
        signed.setflags(write=False)
        normals.setflags(write=False)
        return {**field, "identity": str(sign_field["identity"]), "origin": np.asarray(sign_field["origin"], dtype=np.float64), "dims": dims, "voxel_size_m": float(sign_field["voxel_size_m"]), "grid_points": int(sign_field["grid_points"]), "signed_distance": signed, "normal_q": normals}

    @staticmethod
    def _write_feature_normals(normal_q: np.ndarray, inside: np.ndarray, nearest_opposite: np.ndarray, *, write_inside: bool) -> None:
        ny, nz = int(inside.shape[1]), int(inside.shape[2])
        ys, zs = np.arange(ny, dtype=np.int32)[:, None], np.arange(nz, dtype=np.int32)[None, :]
        for x in range(int(inside.shape[0])):
            mask = inside[x] if write_inside else ~inside[x]
            if not np.any(mask):
                continue
            sign = 1 if write_inside else -1
            differences = (sign * (nearest_opposite[0, x] - x), sign * (nearest_opposite[1, x] - ys), sign * (nearest_opposite[2, x] - zs))
            norms = np.sqrt(np.square(differences[0], dtype=np.float64) + np.square(differences[1], dtype=np.float64) + np.square(differences[2], dtype=np.float64))
            if np.any(norms[mask] <= 0.0):
                raise ValueError("Occupied-union feature normal has no opposing lattice node")
            for axis, difference in enumerate(differences):
                channel = normal_q[x, :, :, axis]
                channel[mask] = np.rint(_UNION_NORMAL_QUANTIZATION * difference[mask] / norms[mask]).astype(np.int8)

    def _ensure_union_sdf_field(self, sign_field: dict) -> dict:
        identity = str(sign_field["identity"])
        cached = _UNION_SDF_FIELD_CACHE.get(identity)
        if cached is not None:
            return self._validate_union_sdf_field(cached, sign_field)
        cache_path = UNION_SIGN_CACHE_DIR / f"{identity}.{_UNION_SDF_CACHE_SUFFIX}.npz"
        load_started = time.perf_counter()
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as data:
                field = {"identity": str(np.asarray(data["identity"]).item()), "signed_distance": np.asarray(data["signed_distance"], dtype=np.float32), "normal_q": np.asarray(data["normal_q"], dtype=np.int8), "cache_path": str(cache_path), "cache_source": "disk", "load_s": float(time.perf_counter() - load_started), "build_s": 0.0}
            field = self._validate_union_sdf_field(field, sign_field)
            _UNION_SDF_FIELD_CACHE[identity] = field
            return field
        build_started = time.perf_counter()
        dims = tuple(np.asarray(sign_field["dims"], dtype=np.int64).tolist())
        inside = np.unpackbits(np.asarray(sign_field["packed_inside"], dtype=np.uint8), bitorder="little")[: int(sign_field["grid_points"])].reshape(dims).astype(bool, copy=False)
        voxel = float(sign_field["voxel_size_m"])
        normal_q = np.empty(dims + (3,), dtype=np.int8)
        outside_distance, nearest_inside = distance_transform_edt(~inside, sampling=voxel, return_indices=True)
        signed = outside_distance.astype(np.float32)
        signed[~inside] -= np.float32(0.5 * voxel)
        signed[inside] = 0.0
        self._write_feature_normals(normal_q, inside, nearest_inside, write_inside=False)
        del outside_distance, nearest_inside
        inside_distance, nearest_outside = distance_transform_edt(inside, sampling=voxel, return_indices=True)
        signed[inside] = -(inside_distance[inside].astype(np.float32) - np.float32(0.5 * voxel))
        self._write_feature_normals(normal_q, inside, nearest_outside, write_inside=True)
        del inside_distance, nearest_outside
        field = self._validate_union_sdf_field({"identity": identity, "signed_distance": signed, "normal_q": normal_q, "cache_path": str(cache_path), "cache_source": "built", "load_s": 0.0, "build_s": float(time.perf_counter() - build_started)}, sign_field)
        UNION_SIGN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary_path, identity=np.asarray(identity), origin=field["origin"], dims=field["dims"], voxel_size_m=np.asarray(voxel), signed_distance=signed, normal_q=normal_q)
        temporary_path.replace(cache_path)
        _UNION_SDF_FIELD_CACHE[identity] = field
        return field

    def _union_sdf_query_obj(self, points_obj: np.ndarray, *, need_gradient: bool, boundary_direction: bool = False, normalize_gradient: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        if self._union_sdf_field is None:
            self.prepare_query_grid()
        started = time.perf_counter()
        points = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        field = self._union_sdf_field
        signed_grid = np.asarray(field["signed_distance"], dtype=np.float32)
        dims = np.asarray(field["dims"], dtype=np.int64)
        origin, voxel = np.asarray(field["origin"], dtype=np.float64), float(field["voxel_size_m"])
        coordinates = (points - origin) / voxel
        clamped = np.minimum(np.maximum(coordinates, 0.0), dims - 1.0)
        lower = np.floor(clamped).astype(np.int64)
        upper = np.minimum(lower + 1, dims - 1)
        fraction = clamped - lower
        flat = signed_grid.reshape(-1)
        ny, nz = int(dims[1]), int(dims[2])

        def corner(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
            return np.asarray(flat[(ix * ny + iy) * nz + iz], dtype=np.float64)

        x0, y0, z0 = lower.T
        x1, y1, z1 = upper.T
        fx, fy, fz = fraction.T
        c000, c001, c010, c011 = corner(x0, y0, z0), corner(x0, y0, z1), corner(x0, y1, z0), corner(x0, y1, z1)
        c100, c101, c110, c111 = corner(x1, y0, z0), corner(x1, y0, z1), corner(x1, y1, z0), corner(x1, y1, z1)
        x00, x01 = c000 + fx * (c100 - c000), c001 + fx * (c101 - c001)
        x10, x11 = c010 + fx * (c110 - c010), c011 + fx * (c111 - c011)
        xy0, xy1 = x00 + fy * (x10 - x00), x01 + fy * (x11 - x01)
        signed = xy0 + fz * (xy1 - xy0)
        outside_delta = points - (origin + voxel * clamped)
        outside_norm = np.linalg.norm(outside_delta, axis=1)
        outside = np.any((coordinates < 0.0) | (coordinates > dims - 1.0), axis=1)
        if np.any(outside):
            signed[outside] += outside_norm[outside]
        gradients = None
        if need_gradient:
            normal_grid = np.asarray(field["normal_q"], dtype=np.int8)
            if boundary_direction:
                gradients = np.zeros((len(points), 3), dtype=np.float64)
                for x_index, x_weight in ((x0, 1.0 - fx), (x1, fx)):
                    for y_index, y_weight in ((y0, 1.0 - fy), (y1, fy)):
                        for z_index, z_weight in ((z0, 1.0 - fz), (z1, fz)):
                            gradients += (x_weight * y_weight * z_weight)[:, None] * (np.asarray(normal_grid[x_index, y_index, z_index], dtype=np.float64) / _UNION_NORMAL_QUANTIZATION)
            else:
                gradients = np.column_stack((
                    ((1.0 - fy) * ((1.0 - fz) * (c100 - c000) + fz * (c101 - c001)) + fy * ((1.0 - fz) * (c110 - c010) + fz * (c111 - c011))) / voxel,
                    ((1.0 - fx) * ((1.0 - fz) * (c010 - c000) + fz * (c011 - c001)) + fx * ((1.0 - fz) * (c110 - c100) + fz * (c111 - c101))) / voxel,
                    ((1.0 - fx) * ((1.0 - fy) * (c001 - c000) + fy * (c011 - c010)) + fx * ((1.0 - fy) * (c101 - c100) + fy * (c111 - c110))) / voxel,
                ))
            if np.any(outside):
                if not boundary_direction:
                    gradients[coordinates != clamped] = 0.0
                gradients[outside] += outside_delta[outside] / outside_norm[outside, None]
            gradient_norm = np.linalg.norm(gradients, axis=1)
            undefined = gradient_norm <= 1.0e-12
            self.union_sdf_undefined_gradient_points += int(np.count_nonzero(undefined))
            if np.any(undefined):
                nearest_node = np.minimum(lower + (fraction >= 0.5), dims - 1)
                gradients[undefined] = np.asarray(normal_grid[tuple(nearest_node[undefined].T)], dtype=np.float64) / _UNION_NORMAL_QUANTIZATION
                gradient_norm[undefined] = np.linalg.norm(gradients[undefined], axis=1)
            if np.any(gradient_norm <= 1.0e-12):
                raise FloatingPointError("Occupied-union SDF has no deterministic medial-axis subgradient")
            if normalize_gradient:
                gradients /= gradient_norm[:, None]
        if not np.all(np.isfinite(signed)) or gradients is not None and not np.all(np.isfinite(gradients)):
            raise FloatingPointError("Occupied-union SDF query returned a non-finite value or gradient")
        self.union_sdf_query_calls += 1
        self.union_sdf_query_points += int(len(points))
        self.union_sdf_query_s += float(time.perf_counter() - started)
        return signed, gradients


    def _exact_surface_query_obj(self, points_obj: np.ndarray, *, need_nearest: bool = False, feature_query_distance=None):
        points = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        self._validate_feature_query_distance(feature_query_distance, len(points))
        if not self._component_union_winding:
            return super()._exact_surface_query_obj(points, need_nearest=need_nearest, feature_query_distance=feature_query_distance)
        signed, signed_gradient = self._union_sdf_query_obj(points, need_gradient=need_nearest)
        unsigned = np.abs(signed)
        nearest = points - signed[:, None] * signed_gradient if need_nearest else None
        return (unsigned, signed, nearest, signed_gradient) if need_nearest else (unsigned, signed, None, None)

    def _unsigned_surface_query_obj(self, points_obj: np.ndarray, *, need_nearest: bool = False, feature_query_distance=None):
        points = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
        self._validate_feature_query_distance(feature_query_distance, len(points))
        if not self._component_union_winding:
            return super()._unsigned_surface_query_obj(points, need_nearest=need_nearest, feature_query_distance=feature_query_distance)
        signed, signed_gradient = self._union_sdf_query_obj(points, need_gradient=need_nearest, boundary_direction=True)
        unsigned = np.abs(signed)
        if not need_nearest:
            return unsigned, None, None
        unsigned_gradient = np.where((signed < 0.0)[:, None], -signed_gradient, signed_gradient)
        nearest = points - unsigned[:, None] * unsigned_gradient
        return unsigned, nearest, unsigned_gradient

    def voxel_union_surface_broadphase_world(self, points_world: np.ndarray) -> tuple[np.ndarray, float]:
        """Return BVH-free signed center clearances and their grid-localization radius."""
        if not self._component_union_winding:
            raise TypeError("Voxel-union broad phase requires the occupied-union SDF representation")
        if self._union_sdf_field is None:
            self.prepare_query_grid()
        signed_obj, _ = self._union_sdf_query_obj(self._to_obj(np.asarray(points_world, dtype=np.float64).reshape(-1, 3)), need_gradient=False)
        distance = self._surface_world_scale() * np.asarray(signed_obj, dtype=np.float64).reshape(-1)
        cell_diagonal_world = float(np.sqrt(3.0) * float(self._union_sdf_field["voxel_size_m"]) * self._surface_world_scale())
        if not np.all(np.isfinite(distance)) or not np.isfinite(cell_diagonal_world) or cell_diagonal_world <= 0.0:
            raise FloatingPointError("Voxel-union broad phase returned a non-finite signed clearance or grid radius")
        return distance, cell_diagonal_world

    def voxel_union_material_boundary_mask_world(self, points_world: np.ndarray) -> np.ndarray:
        """Keep raw component witnesses only where the occupied union has material boundary."""
        signed_distance, localization_radius = self.voxel_union_surface_broadphase_world(points_world)
        return np.abs(signed_distance) <= np.nextafter(float(localization_radius), np.inf)

    def material_signed_distance_query_world(self, points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.material_signed_distance_available:
            raise TypeError("Material signed-distance gradients require an occupied-union SDF")
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        if not np.all(np.isfinite(points)):
            raise FloatingPointError("Material signed-distance query points are non-finite")
        scale = self._surface_world_scale()
        signed_obj, gradient_obj = self._union_sdf_query_obj(self._to_obj(points), need_gradient=True, normalize_gradient=False)
        rotation = np.asarray(self._omomo_pose_rotation, dtype=np.float64)
        signed_world, gradient_world = scale * signed_obj, sum(np.asarray(gradient_obj, dtype=np.float64)[:, axis, None] * rotation[:, axis][None, :] for axis in range(3))
        if not np.all(np.isfinite(signed_world)) or not np.all(np.isfinite(gradient_world)):
            raise FloatingPointError("Material signed-distance query returned a non-finite value or gradient")
        return signed_world, gradient_world

    def prepare_query_grid(self, voxel_size_m: float = 0.002, padding_m: float = 0.012, exact_band_m: float = 0.002, max_grid_points: int = 2_000_000) -> dict:
        voxel, padding, exact_band, chunk_points = float(voxel_size_m), float(padding_m), float(exact_band_m), int(max_grid_points)
        if not np.isfinite(voxel) or voxel <= 0.0 or not np.isfinite(padding) or padding < 0.0 or not np.isfinite(exact_band) or exact_band < 0.0 or chunk_points <= 0:
            raise ValueError("voxel_size_m and chunk size must be finite and positive; padding and exact band must be finite and nonnegative")
        started = time.perf_counter()
        self._ensure_exact_surface_tree()
        self._grid_voxel_m = voxel
        self._grid_exact_band_m = 0.0
        if self._component_union_winding:
            self._union_sign_field = self._ensure_union_sign_field(voxel, padding, chunk_points)
            self._union_sdf_field = self._ensure_union_sdf_field(self._union_sign_field)
            self._grid_ready = True
            self._grid_origin = self._union_sign_field["origin"]
            self._grid_dims = self._union_sign_field["dims"]
            self._grid_signed = self._union_sdf_field["signed_distance"]
            self.query_grid_points = int(self._union_sign_field["grid_points"])
            representation = "occupied_union_edt_feature_normal_sdf"
        else:
            self._grid_ready = False
            self._grid_origin = None
            self._grid_dims = None
            self._grid_signed = None
            self.query_grid_points = 0
            representation = "exact_triangle_boundary"
        self.query_grid_build_s = float(time.perf_counter() - started)
        self.exact_boundary_prepare_calls += 1
        report = {"enabled": True, "representation": representation, "voxel_size_m": voxel, "exact_band_m": 0.0, "grid_points": int(self.query_grid_points), "dims": tuple(int(value) for value in self._grid_dims) if self._grid_dims is not None else (0, 0, 0), "build_s": float(self.query_grid_build_s)}
        if self._union_sign_field is not None:
            report.update({key: self._union_sign_field[key] for key in ("build_winding_calls", "build_winding_points", "build_winding_s", "cache_path", "cache_source", "load_s")})
            report["packed_bytes"] = int(self._union_sign_field["packed_inside"].nbytes)
            report.update({f"sdf_{key}": self._union_sdf_field[key] for key in ("cache_path", "cache_source", "load_s", "build_s")})
            report["signed_bytes"] = int(self._union_sdf_field["signed_distance"].nbytes)
            report["normal_bytes"] = int(self._union_sdf_field["normal_q"].nbytes)
        return report


__all__ = ("ApproxMeshSDF", "HumotoMeshSDF", "EXACT_BOUNDARY_SDF_INSTANCES", "EXACT_SURFACE_QUERY_INSTANCES", "OMOMO_MATERIAL_SDF_CONTRACT", "VOXEL_MATERIAL_SDF_INSTANCES", "resolve_object_mesh_path", "omomo_material_sdf_grid_contract")
