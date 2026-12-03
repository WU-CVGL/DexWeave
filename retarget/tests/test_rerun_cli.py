from pathlib import Path
import re
from unittest.mock import Mock

import pytest

from utils import rerun_visualizer as viewer
from utils.dataset_paths import OUTPUT_ROOTS


@pytest.fixture
def visualizer(monkeypatch):
    constructor = Mock()
    monkeypatch.setattr(viewer, "RerunVisualizer", constructor)
    monkeypatch.setattr(viewer.os.path, "isfile", lambda _: True)
    monkeypatch.setattr(viewer, "_resolve_rerun_robot_urdf", lambda *a, **kw: "/robot/model.urdf")
    return constructor


@pytest.mark.parametrize("dataset,kind", [("humoto", "opt"), ("grab", "opt"), ("omomo", "opt"), ("lafan1", "macro")])
def test_dataset_selector_dispatches_complete_refined_trajectory(dataset, kind, visualizer, monkeypatch):
    monkeypatch.setattr(viewer, "_load_saved_object_meta", lambda _: {"source_dataset": dataset.upper()})
    arguments = ["--dataset", dataset, "--seq", "s1/sequence" if dataset == "grab" else "sequence"]
    viewer.main(arguments)
    call = visualizer.return_value.run.call_args
    assert call.args == (arguments[-1], str(OUTPUT_ROOTS[dataset]), None)
    assert call.kwargs["trajectory_kind"] == kind
    assert call.kwargs["grab"] == (dataset == "grab")
    assert call.kwargs["source_root"] is None
    assert call.kwargs["start_frame"] == 0
    assert call.kwargs["max_frames"] is None
    assert not call.kwargs["presentation_mode"]


def test_paths_and_display_options_reach_viewer_unchanged(tmp_path, visualizer, monkeypatch):
    monkeypatch.setattr(viewer, "_load_saved_object_meta", lambda _: {"source_dataset": "GRAB"})
    robot = Mock(return_value="/robot/custom.urdf")
    monkeypatch.setattr(viewer, "_resolve_rerun_robot_urdf", robot)
    outputs, source = tmp_path / "outputs", tmp_path / "sources"
    viewer.main(["--dataset", "grab", "--seq", "s1/mug_drink_1", "--root", str(outputs), "--source_root", str(source), "--urdf", "custom.urdf", "--presentation_mode"])
    call = visualizer.return_value.run.call_args
    assert call.args == ("s1/mug_drink_1", str(outputs), None)
    assert robot.call_args.args == ("custom.urdf",)
    assert call.kwargs == dict(traj_override=None, max_frames=None, start_frame=0, presentation_mode=True, source_root=str(source), omomo_split=None, grab=True, trajectory_kind="opt", save_rrd=None)


@pytest.mark.parametrize("arguments", [[], ["--seq", "sequence"], ["--dataset", "humoto"], ["--dataset", "unknown", "--seq", "sequence"]] + [["--dataset", "humoto", "--seq", "sequence", f"--{dataset}"] for dataset in ("humoto", "grab", "omomo", "lafan1")])
def test_invalid_selectors_are_cli_errors(arguments, visualizer, capsys):
    with pytest.raises(SystemExit) as error:
        viewer.main(arguments)
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
    visualizer.assert_not_called()


@pytest.mark.parametrize("removed", [["--rerun_mode", "final"], ["--rerun_mode", "body"], ["--rerun_mode", "macro"], ["--start_frame", "0"], ["--max_frames", "1"], ["--camera_mode", "fixed"], ["--camera_distance", "2.2"], ["--camera_height_offset", "0.35"], ["--camera_azimuth_deg", "0"], ["--export_mp4"], ["--keep_video_frames"], ["--export_frame_delay", "0.06"], ["--export_start_delay", "1"], ["--export_first_frame_timeout", "6"], ["--export_frame_timeout", "1.5"], ["--recording_layout"]])
def test_removed_viewer_arguments_are_rejected(removed, visualizer, capsys):
    with pytest.raises(SystemExit) as error:
        viewer.main(["--dataset", "humoto", "--seq", "sequence", *removed])
    assert error.value.code == 2
    assert "unrecognized arguments:" in capsys.readouterr().err
    visualizer.assert_not_called()


def test_help_explains_source_output_roots_and_full_refine_replay(capsys):
    with pytest.raises(SystemExit) as error:
        viewer.main(["--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "--dataset {humoto,grab,omomo,lafan1}" in help_text
    for phrase in ("Sequence:", "Paths:", "Display:", "Examples (run from the repository root):", "--root selects saved outputs", "--source_root selects source data", "full refined trajectory is always displayed"):
        assert phrase in help_text
    assert set(re.findall(r"--[a-z_]+", help_text)) == {"--dataset", "--seq", "--root", "--source_root", "--urdf", "--presentation_mode", "--help"}
    assert str(Path.home()) not in help_text


def test_artifact_dataset_mismatch_still_prevents_viewer_start(visualizer, monkeypatch):
    monkeypatch.setattr(viewer, "_load_saved_object_meta", lambda _: {"source_dataset": "OMOMO"})
    with pytest.raises(ValueError, match="selector=HUMOTO, artifact='OMOMO'"):
        viewer.main(["--dataset", "humoto", "--seq", "sequence"])
    visualizer.assert_not_called()
