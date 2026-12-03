#!/usr/bin/env python3
"""Rebuild OMOMO 256^3 material SDF assets from captured material meshes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]

import igl
import numpy as np
import trimesh
from scipy.ndimage import map_coordinates
from skimage.measure import marching_cubes

from utils.dataset_paths import SOURCE_ROOTS
from geometry.humoto_object_sdf import OMOMO_MATERIAL_SDF_RESOLUTION, omomo_material_sdf_grid_contract


GRID_MARGIN_POINTS = 2
GRID_BLOCK_X = 8
MATERIAL_METHOD = "source_triangle_exact_distance_with_filled_surface_voxel_material"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_mesh(path: Path, *, unique_faces: bool) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.faces is None or len(mesh.faces) == 0:
        raise ValueError(f"OMOMO material source mesh is invalid: {path}")
    face_mask = np.asarray(mesh.nondegenerate_faces(), dtype=bool)
    if unique_faces:
        face_mask &= np.asarray(mesh.unique_faces(), dtype=bool)
    mesh.update_faces(face_mask)
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0 or not np.all(np.isfinite(mesh.vertices)):
        raise ValueError(f"OMOMO material source mesh is invalid after cleaning: {path}")
    return mesh


def _grid_from_mesh(mesh: trimesh.Trimesh) -> tuple[np.ndarray, float, np.ndarray, float]:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    center = np.mean(bounds, axis=0)
    max_extent = float(np.max(bounds[1] - bounds[0]))
    usable_intervals = (OMOMO_MATERIAL_SDF_RESOLUTION - 1) - 2 * GRID_MARGIN_POINTS
    if not np.isfinite(max_extent) or max_extent <= 0.0 or usable_intervals <= 0:
        raise ValueError("OMOMO material source mesh has invalid bounds")
    side = max_extent * float(OMOMO_MATERIAL_SDF_RESOLUTION - 1) / float(usable_intervals)
    grid_min = center - 0.5 * side
    spacing = side / float(OMOMO_MATERIAL_SDF_RESOLUTION - 1)
    return center, side, grid_min, spacing


def _material_occupancy(mesh: trimesh.Trimesh, grid_min: np.ndarray, spacing: float) -> np.ndarray:
    grid_mesh = mesh.copy()
    grid_mesh.vertices = (np.asarray(grid_mesh.vertices, dtype=np.float64) - grid_min) / spacing
    voxel_grid = grid_mesh.voxelized(pitch=1.0, method="subdivide").fill(method="holes")
    indices = np.rint(np.asarray(voxel_grid.points, dtype=np.float64)).astype(np.int64)
    valid = np.all((indices >= 0) & (indices < OMOMO_MATERIAL_SDF_RESOLUTION), axis=1)
    if not np.all(valid):
        raise ValueError("OMOMO material voxelization exceeded the padded SDF domain")
    occupancy = np.zeros((OMOMO_MATERIAL_SDF_RESOLUTION,) * 3, dtype=bool)
    occupancy[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    boundary = np.concatenate((occupancy[0].ravel(), occupancy[-1].ravel(), occupancy[:, 0].ravel(), occupancy[:, -1].ravel(), occupancy[:, :, 0].ravel(), occupancy[:, :, -1].ravel()))
    if not np.any(occupancy) or np.any(boundary):
        raise ValueError("OMOMO material occupancy must be nonempty and separated from the SDF boundary")
    return occupancy


def _write_grid(path: Path, mesh: trimesh.Trimesh, occupancy: np.ndarray, grid_min: np.ndarray, spacing: float, side: float) -> None:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    axis = np.arange(OMOMO_MATERIAL_SDF_RESOLUTION, dtype=np.float64)
    coordinates = tuple(grid_min[i] + spacing * axis for i in range(3))
    grid = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(OMOMO_MATERIAL_SDF_RESOLUTION,) * 3)
    for x0 in range(0, OMOMO_MATERIAL_SDF_RESOLUTION, GRID_BLOCK_X):
        x1 = min(OMOMO_MATERIAL_SDF_RESOLUTION, x0 + GRID_BLOCK_X)
        x, y, z = np.meshgrid(coordinates[0][x0:x1], coordinates[1], coordinates[2], indexing="ij")
        points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        unsigned, _, _, _ = igl.signed_distance(points, vertices, faces, igl.SIGNED_DISTANCE_TYPE_UNSIGNED)
        signed = np.where(occupancy[x0:x1].ravel(), -unsigned, unsigned)
        grid[x0:x1] = (signed.reshape(x1 - x0, OMOMO_MATERIAL_SDF_RESOLUTION, OMOMO_MATERIAL_SDF_RESOLUTION) / (0.5 * side)).astype(np.float32)
    grid.flush()


def _metadata(original: dict, source_path: Path, center: np.ndarray, side: float) -> dict:
    if "coord_center" in original:
        result = {"coord_center": center.tolist(), "coord_min": -0.5 * side, "coord_max": 0.5 * side}
    else:
        result = {"centroid": center.tolist(), "extents": [side, side, side], "grid_dim": OMOMO_MATERIAL_SDF_RESOLUTION}
    result["material_sdf_rebuild"] = {"method": MATERIAL_METHOD, "source_mesh": f"captured_objects/{source_path.name}", "source_mesh_sha256": _sha256(source_path), "resolution": OMOMO_MATERIAL_SDF_RESOLUTION, "surface_grid_margin_points": GRID_MARGIN_POINTS}
    return result


def _surface_extension(source_sdf_dir: Path, stem: str) -> str:
    surfaces = [path for path in (source_sdf_dir / f"{stem}.ply", source_sdf_dir / f"{stem}.obj") if path.is_file()]
    if len(surfaces) != 1:
        raise FileNotFoundError(f"OMOMO material SDF requires exactly one source zero-surface asset for {stem}: {surfaces}")
    return surfaces[0].suffix


def _write_zero_surface(path: Path, grid: np.ndarray, extension: str) -> None:
    vertices, faces, _, _ = marching_cubes(np.array(grid, dtype=np.float32, copy=True), level=0.0, spacing=(1.0, 1.0, 1.0), allow_degenerate=False)
    if extension == ".ply":
        vertices = 2.0 * vertices / float(OMOMO_MATERIAL_SDF_RESOLUTION - 1) - 1.0
    elif extension != ".obj":
        raise ValueError(f"Unsupported OMOMO zero-surface extension: {extension}")
    trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(path)


def _sign_crossing_points(grid: np.ndarray, grid_min: np.ndarray, spacing: float) -> np.ndarray:
    points = []
    for axis in range(3):
        lower_slice = [slice(None)] * 3
        upper_slice = [slice(None)] * 3
        lower_slice[axis] = slice(0, OMOMO_MATERIAL_SDF_RESOLUTION - 1)
        upper_slice[axis] = slice(1, OMOMO_MATERIAL_SDF_RESOLUTION)
        lower = np.asarray(grid[tuple(lower_slice)], dtype=np.float32)
        upper = np.asarray(grid[tuple(upper_slice)], dtype=np.float32)
        indices = np.argwhere(lower * upper < 0.0).astype(np.float64)
        indices[:, axis] += 0.5
        points.append(grid_min + indices * spacing)
    return np.vstack(points) if points else np.empty((0, 3), dtype=np.float64)


def _exact_unsigned(points: np.ndarray, mesh: trimesh.Trimesh, block: int = 300000) -> np.ndarray:
    parts = []
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    for start in range(0, len(points), block):
        unsigned, _, _, _ = igl.signed_distance(points[start:start + block], vertices, faces, igl.SIGNED_DISTANCE_TYPE_UNSIGNED)
        parts.append(unsigned)
    return np.concatenate(parts) if parts else np.empty((0,), dtype=np.float64)


def _validate(grid_path: Path, metadata_path: Path, surface_path: Path, source_mesh: trimesh.Trimesh) -> dict:
    grid = np.load(grid_path, mmap_mode="r")
    with metadata_path.open("r", encoding="utf-8") as handle:
        contract = omomo_material_sdf_grid_contract(json.load(handle), grid.shape, str(metadata_path))
    if grid.shape != (OMOMO_MATERIAL_SDF_RESOLUTION,) * 3 or not np.all(np.isfinite(grid)):
        raise ValueError(f"Rebuilt OMOMO material SDF grid is invalid: {grid_path}")
    grid_min = np.asarray(contract["grid_min"], dtype=np.float64)
    spacing = float(contract["spacing"][0])
    distance_scale = float(contract["distance_scale_object"])
    boundary = np.concatenate((grid[0].ravel(), grid[-1].ravel(), grid[:, 0].ravel(), grid[:, -1].ravel(), grid[:, :, 0].ravel(), grid[:, :, -1].ravel())).astype(np.float64) * distance_scale
    if float(np.min(boundary)) <= 0.0:
        raise ValueError(f"Rebuilt OMOMO material SDF has nonpositive boundary values: {grid_path}")
    source_points, _ = trimesh.sample.sample_surface(source_mesh, max(30000, min(100000, 2 * len(source_mesh.faces))), seed=13)
    source_coordinates = (np.asarray(source_points, dtype=np.float64) - grid_min) / spacing
    if np.any(source_coordinates < 0.0) or np.any(source_coordinates > float(OMOMO_MATERIAL_SDF_RESOLUTION - 1)):
        raise ValueError(f"Rebuilt OMOMO material SDF does not contain its source mesh: {grid_path}")
    source_values = map_coordinates(grid, source_coordinates.T, order=1, mode="nearest") * distance_scale
    source_surface_max_vox = float(np.max(np.abs(source_values)) / spacing)
    if source_surface_max_vox > 1.0:
        raise ValueError(f"Rebuilt OMOMO material SDF source-surface error exceeds one voxel: {grid_path}")
    crossing_points = _sign_crossing_points(grid, grid_min, spacing)
    crossing_unsigned = _exact_unsigned(crossing_points, source_mesh)
    crossing_max_vox = float(np.max(crossing_unsigned) / spacing) if crossing_unsigned.size else 0.0
    if crossing_max_vox > 2.0:
        raise ValueError(f"Rebuilt OMOMO material SDF contains a sign change farther than two voxels from its source mesh: {grid_path}")
    surface = trimesh.load(surface_path, force="mesh", process=False)
    if not isinstance(surface, trimesh.Trimesh) or surface.faces is None or len(surface.faces) == 0:
        raise ValueError(f"Rebuilt OMOMO material zero surface is invalid: {surface_path}")
    surface_vertices = np.asarray(surface.vertices, dtype=np.float64)
    if surface_path.suffix == ".ply":
        if np.any(surface_vertices < -1.000001) or np.any(surface_vertices > 1.000001):
            raise ValueError(f"Rebuilt OMOMO normalized zero surface is invalid: {surface_path}")
        surface_vertices = grid_min + 0.5 * (surface_vertices + 1.0) * (spacing * (OMOMO_MATERIAL_SDF_RESOLUTION - 1))
    else:
        if np.any(surface_vertices < -0.000001) or np.any(surface_vertices > float(OMOMO_MATERIAL_SDF_RESOLUTION - 1) + 0.000001):
            raise ValueError(f"Rebuilt OMOMO index zero surface is invalid: {surface_path}")
        surface_vertices = grid_min + surface_vertices * spacing
    sample_indices = np.linspace(0, len(surface_vertices) - 1, min(100000, len(surface_vertices)), dtype=np.int64)
    zero_surface_max_vox = float(np.max(_exact_unsigned(surface_vertices[sample_indices], source_mesh)) / spacing)
    if zero_surface_max_vox > 2.0:
        raise ValueError(f"Rebuilt OMOMO zero-surface mesh is farther than two voxels from its source mesh: {surface_path}")
    return {"grid_path": str(grid_path), "metadata_path": str(metadata_path), "surface_path": str(surface_path), "grid_sha256": _sha256(grid_path), "metadata_sha256": _sha256(metadata_path), "surface_sha256": _sha256(surface_path), "spacing_object": spacing, "boundary_min_vox": float(np.min(boundary) / spacing), "source_surface_max_abs_vox": source_surface_max_vox, "sign_crossing_count": int(len(crossing_points)), "sign_crossing_max_source_distance_vox": crossing_max_vox, "zero_surface_max_source_distance_vox": zero_surface_max_vox, "negative_fraction": float(np.mean(grid < 0.0))}


def rebuild_one(dataset_root: Path, output_dir: Path, object_name: str, *, overwrite: bool) -> dict:
    source_path = dataset_root / "captured_objects" / f"{object_name}_cleaned_simplified.obj"
    source_sdf_dir = dataset_root / "rest_object_sdf_256_npy_files"
    stem = source_path.name
    original_metadata_path = source_sdf_dir / f"{stem}.json"
    original_grid_path = source_sdf_dir / f"{stem}.npy"
    if not source_path.is_file() or not original_metadata_path.is_file() or not original_grid_path.is_file():
        raise FileNotFoundError(f"OMOMO material source assets are incomplete for {object_name}")
    extension = _surface_extension(source_sdf_dir, stem)
    grid_path = output_dir / f"{stem}.npy"
    metadata_path = output_dir / f"{stem}.json"
    surface_path = output_dir / f"{stem}{extension}"
    existing = [path for path in (grid_path, metadata_path, surface_path) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Refusing to overwrite rebuilt OMOMO assets without --overwrite: {existing}")
    voxel_mesh = _load_mesh(source_path, unique_faces=False)
    distance_mesh = _load_mesh(source_path, unique_faces=True)
    center, side, grid_min, spacing = _grid_from_mesh(voxel_mesh)
    occupancy = _material_occupancy(voxel_mesh, grid_min, spacing)
    _write_grid(grid_path, distance_mesh, occupancy, grid_min, spacing, side)
    with original_metadata_path.open("r", encoding="utf-8") as handle:
        metadata = _metadata(json.load(handle), source_path, center, side)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    _write_zero_surface(surface_path, np.load(grid_path, mmap_mode="r"), extension)
    report = _validate(grid_path, metadata_path, surface_path, distance_mesh)
    report.update({"object_name": object_name, "source_mesh": str(source_path), "source_mesh_sha256": _sha256(source_path), "material_voxel_count": int(np.count_nonzero(occupancy))})
    return report


def _active_objects(dataset_root: Path) -> list[str]:
    return sorted(path.name[:-len("_cleaned_simplified.obj")] for path in (dataset_root / "captured_objects").glob("*_cleaned_simplified.obj") if not path.name.startswith("._") and not path.name.endswith("_top.obj") and not path.name.endswith("_bottom.obj"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(SOURCE_ROOTS["omomo"]))
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--objects", nargs="*")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    dataset_root = Path(args.root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    objects = list(args.objects) if args.objects else _active_objects(dataset_root)
    if not objects:
        raise ValueError("No OMOMO material objects were selected")
    reports = []
    for index, object_name in enumerate(objects, start=1):
        print(f"[{index}/{len(objects)}] rebuilding {object_name}", flush=True)
        report = rebuild_one(dataset_root, output_dir, object_name, overwrite=bool(args.overwrite))
        reports.append(report)
        print(f"  boundary={report['boundary_min_vox']:.3f} vox  source={report['source_surface_max_abs_vox']:.3f} vox  crossings={report['sign_crossing_count']} max={report['sign_crossing_max_source_distance_vox']:.3f} vox", flush=True)
    report_path = output_dir / "material_sdf_rebuild_report.json"
    report_path.write_text(json.dumps({"method": MATERIAL_METHOD, "resolution": OMOMO_MATERIAL_SDF_RESOLUTION, "surface_grid_margin_points": GRID_MARGIN_POINTS, "objects": reports}, indent=2) + "\n", encoding="utf-8")
    print(f"validated {len(reports)} OMOMO material SDF assets: {report_path}", flush=True)


if __name__ == "__main__":
    main()
