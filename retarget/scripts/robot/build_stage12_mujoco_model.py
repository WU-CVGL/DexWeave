from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pinocchio as pin

from robot.robot_semantics import DEFAULT_G1_DEXTEROUS_URDF, dexterous_finger_identity, load_inspire_mimic_rules


_COLLISION_CONTRACT_TEXT_NAME = "stage12_collision_geometry_contract"
_COLLISION_CONTRACT_SCHEMA = "urdf_convex_decomposition_v1"
_COACD_OPTIONS = {
    "threshold": 0.1,
    "max_convex_hull": -1,
    "preprocess_mode": "auto",
    "preprocess_resolution": 30,
    "resolution": 1000,
    "mcts_nodes": 10,
    "mcts_iterations": 50,
    "mcts_max_depth": 3,
    "pca": False,
    "merge": True,
    "decimate": True,
    "max_ch_vertex": 64,
    "seed": 0,
}


def _root_link_name(urdf_path: Path) -> str:
    root = ET.parse(urdf_path).getroot()
    links = {str(link.get("name", "")) for link in root.findall("link") if str(link.get("name", ""))}
    child_links = {str(child.get("link", "")) for joint in root.findall("joint") for child in (joint.find("child"),) if child is not None and str(child.get("link", ""))}
    root_links = sorted(links - child_links)
    if len(root_links) != 1:
        raise ValueError(f"URDF must contain exactly one root link, found {root_links}")
    return root_links[0]


def _urdf_sha256(urdf_path: Path) -> str:
    return hashlib.sha256(urdf_path.read_bytes()).hexdigest()


def _model_text(model: mujoco.MjModel, name: str) -> str | None:
    text_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, str(name)))
    if text_id < 0:
        return None
    start = int(model.text_adr[text_id])
    raw = bytes(model.text_data[start:])
    return raw.split(b"\0", 1)[0].decode("utf-8")


def _dexterous_hand_subtree_links(urdf_root: ET.Element) -> set[str]:
    links = {str(link.get("name", "")) for link in urdf_root.findall("link") if str(link.get("name", ""))}
    parent_by_child = {}
    children_by_parent: dict[str, list[str]] = {}
    for joint in urdf_root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is None or child is None or not parent.get("link") or not child.get("link"):
            continue
        parent_name, child_name = str(parent.get("link")), str(child.get("link"))
        parent_by_child[child_name] = parent_name
        children_by_parent.setdefault(parent_name, []).append(child_name)

    excluded: set[str] = set()
    for side in ("left", "right"):
        finger_links = sorted(link for link in links if dexterous_finger_identity(link) is not None and dexterous_finger_identity(link)[0] == ("L" if side == "left" else "R"))
        if not finger_links:
            continue
        root_paths = []
        for link in finger_links:
            path = []
            current = link
            while current:
                path.append(current)
                current = parent_by_child.get(current, "")
            root_paths.append(tuple(reversed(path)))
        common_root = ""
        for names in zip(*root_paths):
            if len(set(names)) != 1:
                break
            common_root = str(names[0])
        if not common_root or common_root not in parent_by_child:
            raise ValueError(f"Cannot isolate the {side} dexterous-hand subtree from the URDF topology")
        pending = [common_root]
        while pending:
            current = pending.pop()
            if current in excluded:
                continue
            excluded.add(current)
            pending.extend(children_by_parent.get(current, ()))
    return excluded


def _load_collision_mesh(mesh_path: Path, scale: np.ndarray):
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("Building Stage12 convex collision geometry requires trimesh") from exc
    loaded = trimesh.load_mesh(mesh_path, process=True)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_geometry()
    if not isinstance(loaded, trimesh.Trimesh) or loaded.faces is None or len(loaded.faces) == 0:
        raise ValueError(f"URDF collision mesh is not a non-empty triangle mesh: {mesh_path}")
    loaded.remove_unreferenced_vertices()
    loaded.vertices = np.asarray(loaded.vertices, dtype=float) * np.asarray(scale, dtype=float).reshape(1, 3)
    if len(loaded.vertices) < 4 or not np.all(np.isfinite(loaded.vertices)):
        raise ValueError(f"URDF collision mesh is not a finite three-dimensional surface: {mesh_path}")
    return loaded


def _convex_decompose_collision_mesh(mesh) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    try:
        import coacd
        from scipy.spatial import ConvexHull
    except ImportError as exc:
        raise RuntimeError("Building Stage12 convex collision geometry requires coacd, scipy, and trimesh") from exc
    def convex_hull(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.unique(np.asarray(points, dtype=float).reshape(-1, 3), axis=0)
        hull = ConvexHull(points, qhull_options="Qt Qx")
        faces = np.asarray(hull.simplices, dtype=int).copy()
        face_normals = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        flipped = np.einsum("ij,ij->i", face_normals, np.asarray(hull.equations[:, :3], dtype=float)) < 0.0
        faces[flipped, 1], faces[flipped, 2] = faces[flipped, 2].copy(), faces[flipped, 1].copy()
        vertex_ids = np.asarray(hull.vertices, dtype=int)
        remap = np.full((points.shape[0],), -1, dtype=int)
        remap[vertex_ids] = np.arange(vertex_ids.size, dtype=int)
        faces = remap[faces]
        if vertex_ids.size < 4 or faces.shape[0] < 4 or np.any(faces < 0):
            raise ValueError("Convex hull construction produced a degenerate component")
        return np.asarray(points[vertex_ids], dtype=float), np.asarray(faces, dtype=np.int32)

    if bool(mesh.is_convex):
        return (convex_hull(np.asarray(mesh.vertices, dtype=float)),)
    coacd.set_log_level("error")
    raw_parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)), **_COACD_OPTIONS)
    if not raw_parts:
        raise ValueError("CoACD returned no convex component for a non-convex URDF collision mesh")
    component_vertices = [vertices for raw_vertices, _ in raw_parts if (vertices := np.asarray(raw_vertices, dtype=float).reshape(-1, 3)).shape[0] >= 4 and np.all(np.isfinite(vertices)) and np.linalg.matrix_rank(vertices - np.mean(vertices, axis=0)) == 3]
    if not component_vertices:
        raise ValueError("CoACD returned no finite three-dimensional convex component")
    return tuple(convex_hull(vertices) for vertices in component_vertices)


def _add_collision_mesh_components(spec: mujoco.MjSpec, urdf_path: Path) -> dict[str, int]:
    urdf_root = ET.parse(urdf_path).getroot()
    excluded_links = _dexterous_hand_subtree_links(urdf_root)
    source_meshes = {str(mesh.name): mesh for mesh in spec.meshes}
    active_mesh_geoms = [geom for geom in spec.geoms if int(geom.type) == int(mujoco.mjtGeom.mjGEOM_MESH) and (int(geom.contype) != 0 or int(geom.conaffinity) != 0) and str(geom.parent.name) not in excluded_links]
    mesh_names = sorted({str(geom.meshname) for geom in active_mesh_geoms})
    components_by_mesh: dict[str, tuple[str, ...]] = {}
    source_vertex_count = 0
    component_vertex_count = 0
    oversized_source_meshes: set[str] = set()
    for mesh_name in mesh_names:
        source = source_meshes.get(mesh_name)
        if source is None or not str(source.file):
            raise ValueError(f"Active URDF collision mesh has no file-backed mesh asset: {mesh_name!r}")
        mesh_path = (urdf_path.parent / str(source.file)).resolve()
        if not mesh_path.is_file():
            raise FileNotFoundError(f"URDF collision mesh does not exist: {mesh_path}")
        collision_mesh = _load_collision_mesh(mesh_path, np.asarray(source.scale, dtype=float))
        if int(len(collision_mesh.faces)) > 200000:
            oversized_source_meshes.add(mesh_name)
        try:
            parts = _convex_decompose_collision_mesh(collision_mesh)
        except Exception as exc:
            raise ValueError(f"Failed to build convex collision components for {mesh_name!r} from {mesh_path}") from exc
        source_vertex_count += int(len(collision_mesh.vertices))
        part_names = []
        for part_index, (vertices, faces) in enumerate(parts):
            part_name = f"{mesh_name}__collision_convex_{part_index:03d}"
            spec.add_mesh(name=part_name, refpos=np.asarray(source.refpos, dtype=float), refquat=np.asarray(source.refquat, dtype=float), uservert=np.asarray(vertices, dtype=float).reshape(-1), userface=np.asarray(faces, dtype=np.int32).reshape(-1))
            part_names.append(part_name)
            component_vertex_count += int(len(vertices))
        components_by_mesh[mesh_name] = tuple(part_names)

    for geom in tuple(active_mesh_geoms):
        part_names = components_by_mesh[str(geom.meshname)]
        geom.meshname = part_names[0]
        if not geom.name:
            geom.name = f"{geom.parent.name}__collision_convex_000"
        for part_index, part_name in enumerate(part_names[1:], start=1):
            geom.parent.add_geom(name=f"{geom.parent.name}__collision_convex_{part_index:03d}", type=mujoco.mjtGeom.mjGEOM_MESH, pos=np.asarray(geom.pos, dtype=float), quat=np.asarray(geom.quat, dtype=float), contype=int(geom.contype), conaffinity=int(geom.conaffinity), condim=int(geom.condim), priority=int(geom.priority), friction=np.asarray(geom.friction, dtype=float), solmix=float(geom.solmix), solref=np.asarray(geom.solref, dtype=float), solimp=np.asarray(geom.solimp, dtype=float), margin=float(geom.margin), gap=float(geom.gap), mass=float(geom.mass), density=float(geom.density), material=str(geom.material), rgba=np.asarray(geom.rgba, dtype=float), group=int(geom.group), meshname=part_name)
    dropped_oversized_visual_geoms = 0
    for geom in tuple(spec.geoms):
        if int(geom.type) == int(mujoco.mjtGeom.mjGEOM_MESH) and str(geom.meshname) in oversized_source_meshes and int(geom.contype) == 0 and int(geom.conaffinity) == 0:
            spec.delete(geom)
            dropped_oversized_visual_geoms += 1
    referenced_meshes = {str(geom.meshname) for geom in spec.geoms if int(geom.type) == int(mujoco.mjtGeom.mjGEOM_MESH)}
    for mesh_name in oversized_source_meshes:
        if mesh_name in referenced_meshes:
            raise ValueError(f"Oversized source mesh {mesh_name!r} remains referenced after collision decomposition")
        spec.delete(source_meshes[mesh_name])
    return {
        "source_mesh_count": int(len(mesh_names)),
        "convex_component_count": int(sum(len(parts) for parts in components_by_mesh.values())),
        "source_vertex_count": int(source_vertex_count),
        "convex_component_vertex_count": int(component_vertex_count),
        "excluded_dexterous_hand_link_count": int(len(excluded_links)),
        "dropped_oversized_visual_geom_count": int(dropped_oversized_visual_geoms),
    }


def validate_stage12_mujoco_model(urdf: str | Path, model: mujoco.MjModel) -> None:
    urdf_path = Path(urdf).expanduser().resolve()
    root_link = _root_link_name(urdf_path)
    free_joint_ids = np.flatnonzero(np.asarray(model.jnt_type, dtype=int) == int(mujoco.mjtJoint.mjJNT_FREE))
    if free_joint_ids.tolist() != [0] or str(model.joint(0).name) != "root_joint" or int(model.jnt_bodyid[0]) != int(model.body(root_link).id) or int(model.jnt_qposadr[0]) != 0 or int(model.jnt_dofadr[0]) != 0:
        raise ValueError("Stage12 MuJoCo model must contain one root_joint free joint on the URDF root body")
    pin_model = pin.buildModelFromUrdf(str(urdf_path), pin.JointModelFreeFlyer())
    if (int(model.nq), int(model.nv)) != (int(pin_model.nq), int(pin_model.nv)):
        raise ValueError(f"Pinocchio/MuJoCo dimensions differ: pin=({pin_model.nq},{pin_model.nv}) mujoco=({model.nq},{model.nv})")
    pin_joint_names = {str(pin_model.names[joint_id]) for joint_id in range(2, pin_model.njoints) if int(pin_model.joints[joint_id].nq) == 1 and int(pin_model.joints[joint_id].nv) == 1}
    mujoco_joint_names = {str(model.joint(joint_id).name) for joint_id in range(model.njnt) if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_HINGE)}
    if pin_joint_names != mujoco_joint_names:
        raise ValueError(f"Pinocchio/MuJoCo scalar joint sets differ: missing_in_mujoco={sorted(pin_joint_names - mujoco_joint_names)}, missing_in_pinocchio={sorted(mujoco_joint_names - pin_joint_names)}")
    urdf_root = ET.parse(urdf_path).getroot()
    # Mimic joints stay explicit generalized coordinates because Micro/Final impose the same URDF relations in their QP; duplicating them as MuJoCo equalities would create two constraint owners.
    invalid_mimics = [
        (dependent, source) for dependent, source, _, _ in load_inspire_mimic_rules(urdf_path)
        if dependent not in mujoco_joint_names or source not in mujoco_joint_names
    ]
    if invalid_mimics:
        raise ValueError(f"URDF mimic relations do not map to MuJoCo scalar joints: {invalid_mimics}")
    urdf_link_names = {str(link.get("name", "")) for link in urdf_root.findall("link") if str(link.get("name", ""))}
    mujoco_body_names = {str(model.body(body_id).name) for body_id in range(1, int(model.nbody))}
    if urdf_link_names != mujoco_body_names:
        raise ValueError(f"Stage12 MuJoCo model must preserve every URDF link as a body: missing={sorted(urdf_link_names - mujoco_body_names)}, extra={sorted(mujoco_body_names - urdf_link_names)}")
    collision_geom_ids = [geom_id for geom_id in range(model.ngeom) if int(model.geom_contype[geom_id]) != 0 or int(model.geom_conaffinity[geom_id]) != 0]
    if not collision_geom_ids:
        raise ValueError("Stage12 MuJoCo model contains no active collision geometry")
    contract_raw = _model_text(model, _COLLISION_CONTRACT_TEXT_NAME)
    if contract_raw is None:
        raise ValueError("Stage12 MuJoCo model is missing its URDF collision-geometry contract")
    try:
        contract = json.loads(contract_raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Stage12 MuJoCo collision-geometry contract is not valid JSON") from exc
    if contract.get("schema") != _COLLISION_CONTRACT_SCHEMA:
        raise ValueError(f"Unsupported Stage12 collision-geometry contract: {contract.get('schema')!r}")
    if contract.get("urdf_sha256") != _urdf_sha256(urdf_path):
        raise ValueError("Stage12 MuJoCo model was not built from the current URDF")
    active_mesh_names = {str(model.mesh(int(model.geom_dataid[geom_id])).name) for geom_id in collision_geom_ids if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH)}
    expected_component_count = int(contract.get("convex_component_count", -1))
    observed_component_count = sum("__collision_convex_" in mesh_name for mesh_name in active_mesh_names)
    if expected_component_count != observed_component_count:
        raise ValueError(f"Stage12 convex collision component count differs from its build contract: expected={expected_component_count}, observed={observed_component_count}")


def build_stage12_mujoco_model(urdf: str | Path, output: str | Path | None = None) -> Path:
    urdf_path = Path(urdf).expanduser().resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF does not exist: {urdf_path}")
    output_path = urdf_path.with_name(f"{urdf_path.stem}_mujoco.xml") if output is None else Path(output).expanduser().resolve()
    if output_path.parent != urdf_path.parent:
        raise ValueError("Stage12 MuJoCo output must stay beside its URDF so relative mesh assets retain their URDF meaning")
    root_link = _root_link_name(urdf_path)
    spec = mujoco.MjSpec.from_file(str(urdf_path))
    spec.compiler.fusestatic = False
    root_body = spec.worldbody.first_body()
    if root_body is None or str(root_body.name) != root_link:
        raise ValueError(f"MuJoCo URDF import did not preserve root body {root_link!r}")
    if len(root_body.joints) != 0:
        raise ValueError(f"URDF root body {root_link!r} unexpectedly already contains a joint")
    root_body.add_freejoint(name="root_joint")
    decomposition_stats = _add_collision_mesh_components(spec, urdf_path)
    spec.add_text(name=_COLLISION_CONTRACT_TEXT_NAME, data=json.dumps({"schema": _COLLISION_CONTRACT_SCHEMA, "urdf_sha256": _urdf_sha256(urdf_path), "algorithm": "coacd", "algorithm_options": _COACD_OPTIONS, **decomposition_stats}, sort_keys=True, separators=(",", ":")))
    model = spec.compile()
    validate_stage12_mujoco_model(urdf_path, model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(spec.to_xml(), encoding="utf-8")
    reloaded = mujoco.MjModel.from_xml_path(str(output_path))
    validate_stage12_mujoco_model(urdf_path, reloaded)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the strict Stage12 MuJoCo model from a robot URDF")
    parser.add_argument("urdf", nargs="?", default=DEFAULT_G1_DEXTEROUS_URDF)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    output = build_stage12_mujoco_model(args.urdf, args.output)
    model = mujoco.MjModel.from_xml_path(str(output))
    print(f"Saved {output} (nq={model.nq}, nv={model.nv}, bodies={model.nbody}, collision_geoms={sum(int(model.geom_contype[i]) != 0 or int(model.geom_conaffinity[i]) != 0 for i in range(model.ngeom))})")


if __name__ == "__main__":
    main()
