from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from utils import rerun_visualizer as viewer
from utils.dataset_paths import OUTPUT_ROOTS, SOURCE_ROOTS
from utils.macro_artifact import sha256_file


class SourceRead(BaseException):
    """Stop before constructing a graphical scene after checking its source input."""


@pytest.mark.parametrize("dataset", SOURCE_ROOTS)
def test_default_artifacts_are_repository_anchored(dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root, _, path = viewer._resolve_rerun_cli_contract(dataset, "sequence")
    assert Path(root) == OUTPUT_ROOTS[dataset]
    assert Path(path).is_relative_to(OUTPUT_ROOTS[dataset])


@pytest.mark.parametrize("stage", ("refine", "decouple"))
def test_metadata_comes_from_same_archive_not_sidecars(stage, tmp_path):
    trajectory = tmp_path / f"{stage}.npz"
    np.savez(trajectory, source_dataset=np.asarray("HUMOTO"))
    np.save(tmp_path / f"{stage}_meta.npy", {"source_dataset": "GRAB"})
    assert viewer._load_saved_object_meta(str(trajectory)) == {"source_dataset": "HUMOTO"}
    np.savez(trajectory)
    assert viewer._load_saved_object_meta(str(trajectory)) == {}


def test_fingertip_tracking_reads_and_trims_embedded_diagnostics(tmp_path):
    trajectory = tmp_path / "refine.npz"
    debug = {"finger_tracking_stage": np.asarray("Final")}
    for side in ("L", "R"):
        debug[f"finger_target_alpha_{side}"] = np.asarray([0.0, 0.5, 1.0])
        for finger in ("thumb", "index"):
            for offset, kind in enumerate(("tgt", "local_tgt", "act")):
                debug[f"{finger}_{kind}_{side}"] = np.arange(9, dtype=float).reshape(3, 3) + offset
    np.savez(trajectory, source_dataset=np.asarray("HUMOTO"), **{f"debug__{key}": value for key, value in debug.items()})
    embedded = viewer.load_trajectory_debug(str(trajectory))
    assert "finger_tracking_trajectory_sha256" not in embedded
    assert viewer._debug_data_time_length(embedded) == 3
    tracking = viewer._validated_finger_tracking(viewer._trim_debug_data_to_view(embedded, 3, 1, 3))
    points = list(viewer._finger_tracking_points(tracking, 0))
    assert len(points) == 8
    for side, finger, space, target, actual, weight in points:
        np.testing.assert_array_equal(target, debug[f"{finger}_{'tgt' if space == 'world' else 'local_tgt'}_{side}"][1])
        np.testing.assert_array_equal(actual, debug[f"{finger}_act_{side}"][1])
        assert weight == 0.25
    assert viewer._validated_finger_tracking({**embedded, "finger_tracking_stage": np.asarray("Decouple")}) is None
    del embedded["thumb_tgt_L"]
    assert viewer._validated_finger_tracking(embedded) is None


@pytest.mark.parametrize("dataset", ("HUMOTO", "GRAB", "OMOMO"))
@pytest.mark.parametrize("stage", ("decouple", "refine"))
def test_embedded_scene_representation_is_owned_by_saved_stage(dataset, stage, tmp_path):
    raw_auto_scale = not (dataset == "GRAB" and stage == "decouple")
    raw = dict(scene_object_names=np.asarray(["raw"]), scene_object_mesh_paths=np.asarray(["raw.obj"]), scene_object_pos=np.ones((1, 3, 3)), scene_object_quat=np.tile([0., 0., 0., 1.], (1, 3, 1)), scene_object_quat_order=np.asarray("xyzw"), scene_object_scale=np.ones((1, 3)), scene_object_demo_scale=np.ones((1, 3)), scene_object_active=np.ones((1, 3), dtype=bool), scene_object_auto_unit_scale=np.asarray([raw_auto_scale]))
    generalized = dict(object_names=np.asarray(["generalized"]), object_mesh_paths=np.asarray(["generalized.obj"]), object_pos=np.zeros((3, 1, 3)), object_quat=np.tile([1., 0., 0., 0.], (3, 1, 1)), object_quat_order=np.asarray("wxyz"), object_scale=np.full((3, 1), 0.5), object_demo_scale=np.full((3, 1), 0.5), object_active=np.zeros((3, 1), dtype=bool))
    payload = {**raw, **generalized, "artifact_stage": np.asarray(stage), "grab_scene_object_mesh_paths": np.asarray(["decoder.obj"])}
    path = tmp_path / f"{stage}.npz"
    np.savez(path, **payload)
    metadata = viewer._load_saved_object_meta(str(path))
    assert metadata["artifact_stage"] == stage
    normalized = viewer._normalize_scene_object_meta(metadata, label=stage, dataset=dataset)
    for key in ("pos", "quat", "scale", "demo_scale", "active"):
        expected = raw[f"scene_object_{key}"] if stage == "decouple" else np.swapaxes(generalized[f"object_{key}"], 0, 1)
        np.testing.assert_array_equal(normalized[f"scene_object_{key}"], expected)
    assert normalized["scene_object_quat_order"] == ("xyzw" if stage == "decouple" else "wxyz")
    assert bool(normalized["scene_object_auto_unit_scale"][0]) == (raw_auto_scale if stage == "decouple" else False)
    assert normalized["scene_object_names"].tolist() == ["raw" if stage == "decouple" else "generalized"]
    missing_key = "scene_object_pos" if stage == "decouple" else "object_pos"
    with pytest.raises(ValueError, match=f"incomplete {stage} object metadata"):
        viewer._normalize_scene_object_meta({key: value for key, value in metadata.items() if key != missing_key}, label=stage, dataset=dataset)
    if dataset == "GRAB" and stage == "decouple":
        with pytest.raises(ValueError, match="must not apply automatic mesh unit scaling"):
            viewer._normalize_scene_object_meta({**metadata, "scene_object_auto_unit_scale": np.asarray([True])}, label=stage, dataset=dataset)


def _prepare_viewer(tmp_path, monkeypatch, dataset):
    artifact = tmp_path / "results" / "motion.npz"
    artifact.parent.mkdir()
    artifact.touch()
    meta = {"source_dataset": dataset.upper(), "source_seq_name": "sequence", "source_path": "/old/source.bvh", "omomo_split": "train"}
    monkeypatch.setattr(viewer, "detect_robot_key", lambda _: "g1")
    monkeypatch.setattr(viewer, "_resolve_rerun_trajectory_path", lambda *a, **kw: str(artifact))
    monkeypatch.setattr(viewer, "_load_saved_object_meta", lambda _: meta)
    monkeypatch.setattr(viewer, "_normalize_scene_object_meta", lambda data, **kw: data)
    monkeypatch.setattr(viewer, "_rerun_scene_scaled_contract", lambda *a, **kw: False)
    monkeypatch.setattr(viewer, "_require_current_omomo_hand_contract", lambda _: None)
    monkeypatch.setattr(viewer, "validate_macro_artifact", lambda *a, **kw: None)
    return SimpleNamespace(urdf_path=str(artifact)), artifact.parent, meta


@pytest.mark.parametrize("dataset", ("humoto", "omomo", "grab"))
@pytest.mark.parametrize("override", (False, True))
def test_source_loading_is_independent_of_artifact_root(dataset, override, tmp_path, monkeypatch):
    visualizer, artifacts, _ = _prepare_viewer(tmp_path, monkeypatch, dataset)
    source = tmp_path / "source" if override else SOURCE_ROOTS[dataset]
    loader = Mock(side_effect=SourceRead)
    if dataset == "humoto":
        constructor = Mock(return_value=SimpleNamespace(load_sequence=loader))
        monkeypatch.setattr(viewer, "HumotoDataLoader", constructor)
    else:
        monkeypatch.setattr(viewer, f"load_{dataset}_sequence", loader)
    with pytest.raises(SourceRead):
        viewer.RerunVisualizer.run(visualizer, "sequence", str(artifacts), None, source_root=str(source) if override else None)
    if dataset == "humoto":
        constructor.assert_called_once_with(str(source))
    else:
        assert loader.call_args.args[0] == str(source)
        key, auxiliary = ("intermimic_root", source / "intermimic") if dataset == "omomo" else ("model_path", source / "smplx_models")
        assert loader.call_args.kwargs[key] == str(auxiliary)


def test_lafan_source_uses_explicit_root_and_saved_hash(tmp_path, monkeypatch):
    visualizer, artifacts, meta = _prepare_viewer(tmp_path, monkeypatch, "lafan1")
    source = tmp_path / "source"
    bvh = source / "bvh" / "sequence.bvh"
    bvh.parent.mkdir(parents=True)
    bvh.write_text("source motion")
    meta["source_sha256"] = sha256_file(bvh)
    loader = Mock(side_effect=SourceRead)
    monkeypatch.setattr(viewer, "load_lafan1_bvh_file", loader)
    with pytest.raises(SourceRead):
        viewer.RerunVisualizer.run(visualizer, "sequence", str(artifacts), None, source_root=str(source))
    loader.assert_called_once_with(str(bvh))
    bvh.write_text("changed motion")
    with pytest.raises(ValueError, match="source does not match"):
        viewer.RerunVisualizer.run(visualizer, "sequence", str(artifacts), None, source_root=str(source))


def test_missing_lafan_source_does_not_use_existing_saved_path(tmp_path, monkeypatch):
    visualizer, artifacts, meta = _prepare_viewer(tmp_path, monkeypatch, "lafan1")
    old_source = tmp_path / "previous.bvh"
    old_source.write_text("old source")
    meta.update(source_path=str(old_source), source_sha256=sha256_file(old_source))
    with pytest.raises(FileNotFoundError, match="LAFAN1 source does not exist"):
        viewer.RerunVisualizer.run(visualizer, "sequence", str(artifacts), None, source_root=str(tmp_path / "selected"))


def test_omomo_saved_relative_mesh_is_repository_relative(tmp_path, monkeypatch):
    mesh = tmp_path / "data" / "OMOMO" / "captured_objects" / "object.obj"
    mesh.parent.mkdir(parents=True)
    mesh.touch()
    monkeypatch.setattr(viewer, "PROJECT_ROOT", tmp_path)
    loader = Mock(side_effect=SourceRead)
    monkeypatch.setattr(viewer, "_load_omomo_material_sdf_zero_surface", loader)
    meta = {"scene_object_names": ["object"], "scene_object_mesh_paths": [str(mesh.relative_to(tmp_path))], "scene_object_demo_scale": np.ones((1, 1)), "scene_object_active": np.ones((1, 1), dtype=bool)}
    with pytest.raises(SourceRead):
        viewer.RerunVisualizer.log_omomo_object_parts_static(SimpleNamespace(), meta, meta)
    loader.assert_called_once_with(str(mesh))
