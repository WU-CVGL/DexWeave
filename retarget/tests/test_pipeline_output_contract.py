from unittest.mock import patch

import pytest

import main_pipeline


@pytest.mark.parametrize("dataset", ["humoto", "grab", "omomo", "lafan1"])
def test_common_output_argument_reaches_pipeline(dataset, tmp_path):
    source, output = tmp_path / "source", tmp_path / "results"
    argv = ["main_pipeline.py", "--dataset", dataset, "--seq", "sequence", "--root", str(source), "--output_root", str(output)]
    with patch("sys.argv", argv), patch.object(main_pipeline, "run") as run:
        main_pipeline.main()
    assert run.call_args.args[1] == str(source)
    assert run.call_args.kwargs["output_root"] == str(output)
    assert run.call_args.kwargs["dataset"] == dataset


@pytest.mark.parametrize("option", ["--humoto", "--grab", "--omomo", "--lafan1", "--start_frame", "--max_frames", "--no_save", "--hand_position_track_policy", "--scene_scaled", "--stage12_only", "--final_only", "--stage12_in"])
def test_removed_pipeline_options_are_rejected(option, capsys):
    with patch.object(main_pipeline, "run") as run, pytest.raises(SystemExit) as error:
        main_pipeline.main(["--dataset", "humoto", "--seq", "sequence", option])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    run.assert_not_called()


@pytest.mark.parametrize("arguments,message", [
    (["--seq", "sequence"], "--dataset"),
    (["--dataset", "unknown", "--seq", "sequence"], "invalid choice"),
    (["--dataset", "humoto", "--seq", "sequence", "--decouple_in", "input.npz"], "requires --refine_only"),
    (["--dataset", "humoto", "--seq", "sequence", "--refine_only", "--decouple_only"], "not allowed"),
    (["--dataset", "lafan1", "--seq", "sequence", "--refine_only"], "LAFAN1 requires the complete pipeline"),
    (["--dataset", "grab", "--seq", "s1/sequence", "--omomo_record_npz", "record.npz"], "requires --dataset omomo"),
])
def test_pipeline_reports_invalid_combinations_before_loading(arguments, message, capsys):
    with patch.object(main_pipeline, "run") as run, pytest.raises(SystemExit) as error:
        main_pipeline.main(arguments)
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    run.assert_not_called()


def test_pipeline_help_describes_fixed_behavior_and_examples(capsys):
    with pytest.raises(SystemExit) as result:
        main_pipeline.main(["--help"])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    for section in ("Required inputs", "Paths", "Stages", "GRAB inputs", "OMOMO inputs", "Automatic behavior", "Examples"):
        assert section in help_text
    assert "Every command processes and saves the complete sequence" in help_text
    assert "--dataset grab --seq s1/mug_drink_1" in help_text
    assert "--omomo_record_npz" not in help_text


def test_internal_omomo_record_argument_reaches_pipeline(tmp_path):
    record = str(tmp_path / "record.npz")
    with patch.object(main_pipeline, "run") as run:
        main_pipeline.main(["--dataset", "omomo", "--seq", "sequence", "--omomo_record_npz", record])
    assert run.call_args.kwargs["omomo_record_npz"] == record
    assert run.call_args.kwargs["dataset"] == "omomo"
