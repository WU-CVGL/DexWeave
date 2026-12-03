from __future__ import annotations

import hashlib
import importlib
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path



PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: str | os.PathLike[str]) -> str | None:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.exists():
        return None
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_snapshot(name: str) -> dict:
    module = importlib.import_module(name)
    file_path = Path(getattr(module, "__file__", "") or "").resolve()
    version = getattr(module, "__version__", None)
    try:
        from importlib import metadata

        version = metadata.version(name)
    except Exception:
        pass
    return {
        "version": version,
        "file": str(file_path) if str(file_path) else None,
    }


def collect_environment_manifest(
    *,
    root: Path,
    robot_key: str,
    urdf: Path,
    runner_path: Path,
) -> dict:
    prefix = Path(sys.prefix).resolve()
    modules = {}
    bad_paths = []
    for name in (
        "numpy",
        "scipy",
        "trimesh",
        "mujoco",
        "mink",
        "qpsolvers",
        "daqp",
        "tqdm",
    ):
        snapshot = _module_snapshot(name)
        modules[name] = snapshot
        file_text = snapshot.get("file") or ""
        if "site-packages" in file_text and not file_text.startswith(str(prefix)):
            bad_paths.append({"module": name, "file": file_text})

    source_files = {
        "run_all_g1_sequences": runner_path,
        "main_pipeline": PROJECT_ROOT / "scripts" / "main_pipeline.py",
        "dataset_paths": PROJECT_ROOT / "scripts" / "utils/dataset_paths.py",
        "robot_semantics": PROJECT_ROOT / "scripts" / "robot/robot_semantics.py",
        "generate_humoto_training_opt_npz": PROJECT_ROOT / "scripts" / "utils/generate_humoto_training_opt_npz.py",
        "macro_whole_body": PROJECT_ROOT / "scripts" / "retargeting/body_retargeting.py",
        "body_object_motion": PROJECT_ROOT / "scripts" / "solvers/body_object_motion.py",
        "nonlinear_feasible_step": PROJECT_ROOT / "scripts" / "solvers/nonlinear_feasible_step.py",
        "micro_hand_tdrj": PROJECT_ROOT / "scripts" / "retargeting/hand_retargeting.py",
        "final_target_closure": PROJECT_ROOT / "scripts" / "retargeting/upper_body_refinement.py",
        "humoto_object_sdf": PROJECT_ROOT / "scripts" / "geometry/humoto_object_sdf.py",
        "hand_object_clearance": PROJECT_ROOT / "scripts" / "geometry/hand_object_clearance.py",
        "mujoco_mink_ik_solver": PROJECT_ROOT / "scripts" / "solvers/mujoco_mink_ik_solver.py",
        "task_ik_solver": PROJECT_ROOT / "scripts" / "solvers/task_ik_solver.py",
        "batch_progress": PROJECT_ROOT / "scripts" / "utils" / "batch_progress.py",
    }
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "prefix": str(prefix),
            "base_prefix": sys.base_prefix,
            "platform": platform.platform(),
        },
        "environment": {
            "PYTHONNOUSERSITE": os.environ.get("PYTHONNOUSERSITE"),
            "PYTHONPATH": os.environ.get("PYTHONPATH"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
        "dataset": {
            "root": str(root),
            "robot_key": robot_key,
        },
        "modules": modules,
        "source_sha256": {
            name: sha256_file(path) for name, path in source_files.items()
        },
        "assets_sha256": {
            "urdf": sha256_file(urdf),
            "mujoco_xml": sha256_file(
                urdf.with_name(f"{urdf.stem}_mujoco.xml")
            ),
        },
    }
    if bad_paths:
        details = ", ".join(f"{item['module']}={item['file']}" for item in bad_paths)
        raise RuntimeError(f"Mixed Python dependency paths: {details}")
    return payload
