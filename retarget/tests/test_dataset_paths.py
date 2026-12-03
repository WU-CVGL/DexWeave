from pathlib import Path
import runpy
import subprocess
from unittest.mock import patch

import numpy as np
import pytest

import main_pipeline
from dataset_loader import grab_loader, humoto_loader
from utils import dataset_paths, generate_humoto_training_opt_npz as exporter, macro_artifact, rerun_visualizer as viewer, trajectory_io


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class OptimizationNotStarted(Exception):
    pass


def _pipeline_artifact_root(dataset, source, output):
    with patch.object(main_pipeline.os.path, "abspath", wraps=main_pipeline.os.path.abspath) as absolute, patch.object(main_pipeline, "detect_robot_key", return_value="g1"), patch.object(main_pipeline, "BodyRetargeter", side_effect=OptimizationNotStarted), patch.object(main_pipeline, "_run_lafan1_stage1", side_effect=OptimizationNotStarted):
        with pytest.raises(OptimizationNotStarted):
            main_pipeline.run("sequence", str(source), "unused.urdf", dataset=dataset, output_root=output)
    return Path(absolute.call_args_list[0].args[0])


@pytest.mark.parametrize("dataset,source_relative", [("humoto", "HUMOTO"), ("grab", "GRAB"), ("omomo", "OMOMO"), ("lafan1", "LAFAN1/lafan1")])
def test_dataset_paths_drive_pipeline_independently_of_cwd(dataset, source_relative, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = runpy.run_path(dataset_paths.__file__)
    source = PROJECT_ROOT / "data" / source_relative
    output = PROJECT_ROOT / "data" / dataset.upper() / "optimized_result"
    assert paths["PROJECT_ROOT"] == PROJECT_ROOT
    assert paths["SOURCE_ROOTS"][dataset] == source
    assert paths["OUTPUT_ROOTS"][dataset] == output

    with patch("sys.argv", ["main_pipeline.py", "--dataset", dataset, "--seq", "sequence"]), patch.object(main_pipeline, "run") as run:
        main_pipeline.main()
    assert Path(run.call_args.args[1]) == source
    assert run.call_args.kwargs["dataset"] == dataset
    assert run.call_args.kwargs["output_root"] is None

    external_source, explicit_output = tmp_path / "source", tmp_path / "outputs"
    assert _pipeline_artifact_root(dataset, external_source, None) == output
    assert _pipeline_artifact_root(dataset, external_source, str(explicit_output)) == explicit_output


@pytest.mark.parametrize("stage", ["decouple", "refine"])
def test_interaction_archive_preserves_stage_precision_and_embeds_diagnostics(stage, tmp_path):
    source_precision = np.asarray([1.1234567891234567], dtype=np.float64)
    raw = {"solver_world_from_source": source_precision, "scene_object_pos": np.ones((1, 2, 3))}
    training = {"solver_world_from_source": source_precision.astype(np.float32), "object_pos": np.ones((2, 1, 3))}
    diagnostics = {"final_target_frame_solver_success": np.asarray([True, False])}
    with patch.object(exporter, "build_trajectory_payload", return_value=raw), patch.object(exporter, "build_training_payload_from_traj", return_value=training), patch.object(exporter, "validate_generalized_payload") as validate:
        path = exporter.save_interaction_trajectory(tmp_path, "s1/sample", "g1", np.empty((0, 0)), None, 50, {}, diagnostics, stage=stage, motion_source="test")
    assert Path(path) == tmp_path / "interactions_opt/g1/s1/sample" / f"{stage}.npz"
    assert [file.name for file in Path(path).parent.iterdir()] == [f"{stage}.npz"]
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["solver_world_from_source"], (raw if stage == "decouple" else training)["solver_world_from_source"])
        assert {"scene_object_pos", "object_pos", "artifact_stage", "debug__final_target_frame_solver_success"} <= set(saved.files)
    assert set(validate.call_args.args[0]) == set(training)
    np.testing.assert_array_equal(trajectory_io.load_trajectory_debug(path)["final_target_frame_solver_success"], diagnostics["final_target_frame_solver_success"])


def test_dataset_path_changes_invalidate_macro_artifact_provenance():
    settings = dict(dataset="LAFAN1", wrist_axis_map={side: np.eye(3) for side in ("l", "r")}, body_axis_map=np.eye(3))
    with patch.object(macro_artifact, "sha256_file", return_value="unchanged"):
        before = macro_artifact.macro_config_sha256(**settings)
    with patch.object(macro_artifact, "sha256_file", side_effect=lambda path: "changed" if Path(path).resolve() == Path(dataset_paths.__file__).resolve() else "unchanged"):
        after = macro_artifact.macro_config_sha256(**settings)
    assert after != before


def test_humoto_nested_source_layout_loads_yaml_and_scene(tmp_path, monkeypatch):
    sequence = "sample"
    source = tmp_path / "sequence_npz" / sequence / f"{sequence}.npz"
    scene = tmp_path / "sequence" / sequence / f"{sequence}.glb"
    source.parent.mkdir(parents=True)
    scene.parent.mkdir(parents=True)
    poses = np.eye(4)[None]
    np.savez(source, LeftFoot_matrix=poses, RightFoot_matrix=poses, Pelvis_matrix=poses)
    scene.with_suffix(".yaml").write_text("objects:\n  - basket\n  - chair\n")
    scene.touch()
    data = humoto_loader.HumotoDataLoader(str(tmp_path)).load_sequence(sequence)
    assert data["source_path"] == str(source)
    assert data["scene_object_names"] == ["basket", "chair"]
    assert viewer._interaction_glb_path(str(tmp_path), sequence) == str(scene)
    import trimesh
    with patch.object(trimesh, "load", return_value=trimesh.Scene()) as load:
        assert main_pipeline._load_static_scene_object_poses(str(tmp_path), sequence, 1.0, np.zeros(3)) == ([], str(scene))
    load.assert_called_once_with(str(scene), force="scene")


@pytest.mark.parametrize("dataset,old_relative", [("humoto", "interactions_npz/sample/sample.npz"), ("grab", "grab/s1/sample.npz")])
def test_loaders_reject_previous_input_layout(dataset, old_relative, tmp_path):
    old_source = tmp_path / old_relative
    old_source.parent.mkdir(parents=True)
    old_source.touch()
    with pytest.raises(FileNotFoundError, match="sequence_npz"):
        if dataset == "humoto":
            humoto_loader.HumotoDataLoader(str(tmp_path)).load_sequence("sample")
        else:
            grab_loader._resolve_sequence_path(tmp_path, "s1/sample")


def test_humoto_preprocessor_uses_new_default_layout(tmp_path, monkeypatch):
    source = tmp_path / "sequence" / "sample" / "sample.fbx"
    source.parent.mkdir(parents=True)
    source.touch()
    monkeypatch.setitem(dataset_paths.SOURCE_ROOTS, "humoto", tmp_path)
    with patch("sys.argv", ["batch_process_humoto.py", "--blender_path", "blender-test"]), patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as run:
        runpy.run_path(str(PROJECT_ROOT / "data/preprocess/batch_process_humoto.py"), run_name="__main__")
    command = run.call_args.args[0]
    assert command[0] == "blender-test"
    assert command[command.index("--input") + 1] == str(source)
    assert command[command.index("--output") + 1] == str(tmp_path / "sequence_npz/sample/sample.npz")


def test_output_resolvers_do_not_search_source_directories(tmp_path):
    for directory in ("interactions_npz", "sequence_npz"):
        source = tmp_path / directory / "sample"
        source.mkdir(parents=True)
        for name in ("refine.npz", "decouple.npz"):
            (source / name).touch()
    for resolver, builder in ((trajectory_io.resolve_trajectory_path, trajectory_io.trajectory_npz_path), (trajectory_io.resolve_decouple_trajectory_path, trajectory_io.decouple_trajectory_npz_path)):
        assert resolver(str(tmp_path), "sample") == builder(str(tmp_path), "sample")
