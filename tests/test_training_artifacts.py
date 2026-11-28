"""Regression tests for training artifacts."""

import tempfile
import yaml
import sys
import torch
import contextlib
import csv
import io
import json
import time
import pytest
import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from src.engine.state import (
    create_run_directories,
    config_archive_directory,
    save_training_snapshot,
    TrainingState,
    checkpoint_directory,
    prepare_training_config,
    tensorboard_mirror_directory,
    print_training_summaries,
    model_specific_training_config,
    prepare_pimeshonet_training_config,
)
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from src.engine.training_comparison import ensure_training_comparison


class TestConfigArchive:
    def test_changed_surface_contract_prevents_old_training_reuse(self, tmp_path):
        from src.engine.state import model_specific_training_config, _matches_saved_settings

        dataset = tmp_path / "dataset"
        dataset.mkdir()
        config = {"model": {"name": "hmonet"}, "training": {}}
        old = model_specific_training_config(config, "hmonet", dataset, "extrapolation")
        metadata = {
            "boundary_type": "sidewall_deformed_block",
            "geometry_revision": 3,
            "cap_parameterization": "planar_winslow_coons_cubic_v1",
            "side_parameterization": "original_surface_chart_tfi",
        }
        (dataset / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        current = model_specific_training_config(config, "hmonet", dataset, "extrapolation")
        assert current["dataset_geometry"] == metadata
        assert not _matches_saved_settings(current, old)
        assert _matches_saved_settings(current, current)
        metadata["geometry_revision"] = 4
        (dataset / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        revised = model_specific_training_config(config, "hmonet", dataset, "extrapolation")
        assert not _matches_saved_settings(revised, current)

    def test_resolved_dataset_and_collision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(
                output_root=root / "training",
                checkpoint_root=root / "checkpoints",
                config_archive_root=root / "configs/2D",
                dataset_name="sample",
                mode="interpolation",
            )
            config = {
                "datasets": {"interpolation": "old", "extrapolation": "other"},
                "training": {"dataset": "both", "learning_rate": 0.0007},
                "model": {
                    "name": "hmonet",
                    "hmonet": {"hmonet_mapping_mode": "rational_affine"},
                },
            }
            with patch("src.engine.state.datetime") as clock:
                clock.now.return_value.strftime.return_value = "20260920_1200"
                for expected in ("20260920_1200", "20260920_1200_02"):
                    run, output, checkpoint = create_run_directories(
                        args, config, "interpolation", "hmonet", "2D"
                    )
                    assert (run) == (expected)
                    directory = config_archive_directory(args, config, "hmonet", run)
                    assert (directory) == (
                        root / "configs/2D/sample/HMONet/RAP" / run
                    )
                    path = save_training_snapshot(
                        directory, config, root / "data/sample", "interpolation"
                    )
                    restored = yaml.safe_load(path.read_text(encoding="utf-8"))
                    assert (restored["datasets"]) == (
                        {"interpolation": str((root / "data/sample").resolve())}
                    )
                    assert (restored["hmonet_training"]["learning_rate"]) == (0.0007)
                    assert (restored["training"]["dataset"]) == ("interpolation")
                    with pytest.raises(FileExistsError):
                        save_training_snapshot(
                            directory, config, root / "data/sample", "interpolation"
                        )
            assert (config["training"]["dataset"]) == ("both")
            assert (len(config["datasets"])) == (2)


ROOT = Path(__file__).resolve().parents[1]


if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TestTrainingRunDirectory:
    def test_separate_tensorboard_runs_share_checkpoint_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("src.engine.state.datetime") as clock:
                clock.now.return_value.strftime.return_value = "20260915_0807"
                for dimension in (2, 3):
                    for name, mapping in (
                        ("hmonet", "rational_affine"),
                        ("hmonet", "coons_residual"),
                        ("meshonet", "rational_affine"),
                    ):
                        args = SimpleNamespace(
                            output_root=root / "training" / f"{dimension}D" / "sample",
                            checkpoint_root=root / "checkpoints",
                            dataset_name="sample",
                            mode="interpolation",
                        )
                        locations = []
                        for repeat in range(2):
                            config = prepare_training_config(
                                {
                                    "model": {
                                        "hmonet": {"hmonet_mapping_mode": mapping}
                                    },
                                    "training": {"tensorboard_enabled": True},
                                },
                                name,
                                args,
                            )
                            model = torch.nn.Linear(dimension, dimension)
                            optimizer = torch.optim.Adam(model.parameters())
                            dataset = SimpleNamespace(grid_shape=(3,) * dimension)
                            state = TrainingState(
                                model,
                                optimizer,
                                [dataset],
                                config,
                                "interpolation",
                                args,
                                "cpu",
                            )
                            try:
                                state._measure = lambda: {"mse": 0.125}
                                state.end_epoch(1, {"loss": 0.25}, 0.001)
                                state.writer.flush()
                            finally:
                                state.writer.close()
                            expected = "20260915_0807" + ("_02" if repeat else "")
                            assert (state.output.name) == (expected)
                            assert (state.checkpoint.name) == (expected)
                            assert (args.run_id) == (expected)
                            assert (Path(args.training_output_dir)) == (state.output)
                            if name == "hmonet":
                                from src.models.mapping_modes import mapping_mode_path_name
                                assert state.output.parent.name == mapping_mode_path_name(mapping)
                                assert state.checkpoint.parent.name == mapping_mode_path_name(mapping)
                            event = next(
                                (state.output / "tensorboard").glob("events.out*")
                            )
                            events = EventAccumulator(str(event)).Reload()
                            mirror_dir = state.tensorboard_mirror
                            assert (mirror_dir.name) == (expected)
                            assert (mirror_dir.relative_to(root / "tensorboard")) == (
                                state.output.relative_to(root / "training")
                            )
                            mirror = EventAccumulator(str(mirror_dir)).Reload()
                            assert (events.Tags()) == (mirror.Tags())
                            for tag in events.Tags()["scalars"]:
                                assert (events.Scalars(tag)) == (mirror.Scalars(tag))
                            for tag in events.Tags()["tensors"]:
                                assert (events.Tensors(tag)) == (mirror.Tensors(tag))
                            assert (
                                events.Scalars("loss/training")[0].value
                            ) == pytest.approx(0.25, abs=1e-7)
                            assert (
                                events.Scalars("metrics/mse")[0].value
                            ) == pytest.approx(0.125, abs=1e-7)
                            assert (
                                events.Scalars("optimizer/learning_rate")[0].value
                            ) == pytest.approx(0.001, abs=1e-7)
                            locations.append(event)
                        assert (locations[0].parent) != (locations[1].parent)
                        assert all(path.is_file() for path in locations)

    def test_checkpoint_only_collision_does_not_reuse_or_overwrite_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(
                output_root=Path(temporary) / "training",
                checkpoint_root=Path(temporary) / "checkpoints",
                dataset_name="sample",
                mode="interpolation",
            )
            config = {"model": {"hmonet": {"hmonet_mapping_mode": "rational_affine"}}}
            with patch("src.engine.state.datetime") as clock:
                clock.now.return_value.strftime.return_value = "20260915_0807"
                old = checkpoint_directory(args, config, "hmonet", "2D")
                old.mkdir(parents=True)
                marker = old / "keep.txt"
                marker.write_text("existing checkpoint", encoding="utf-8")
                run_id, output, checkpoint = create_run_directories(
                    args, config, "interpolation", "hmonet", "2D"
                )
                assert (run_id) == ("20260915_0807_02")
                assert (output.name) == (checkpoint.name)
                assert (marker.read_text(encoding="utf-8")) == ("existing checkpoint")
                assert not (output.parent / "20260915_0807").exists()

    def test_mirror_only_collision_and_disabled_tensorboard(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(
                output_root=root / "training" / "2D" / "sample",
                checkpoint_root=root / "checkpoints",
                dataset_name="sample",
                mode="interpolation",
            )
            config = {"training": {"tensorboard_enabled": True}}
            with patch("src.engine.state.datetime") as clock:
                clock.now.return_value.strftime.return_value = "20260915_0807"
                mirror = tensorboard_mirror_directory(
                    args, config, "interpolation", "meshonet", "2D", "20260915_0807"
                )
                mirror.mkdir(parents=True)
                marker = mirror / "keep.txt"
                marker.write_text("old mirror", encoding="utf-8")
                run_id, output, checkpoint = create_run_directories(
                    args, config, "interpolation", "meshonet", "2D"
                )
                assert (run_id) == ("20260915_0807_02")
                assert (output.name) == (checkpoint.name)
                assert (mirror.parent / run_id).is_dir()
                assert (marker.read_text(encoding="utf-8")) == ("old mirror")
                assert not (output.parent / "20260915_0807").exists()
                config["training"]["tensorboard_enabled"] = False
                run_id, output, checkpoint = create_run_directories(
                    args, config, "extrapolation", "meshonet", "2D"
                )
                disabled = tensorboard_mirror_directory(
                    args, config, "extrapolation", "meshonet", "2D", run_id
                )
                assert (disabled) == (mirror)
                assert (marker.read_text(encoding="utf-8")) == ("old mirror")


class TestTrainingSummary:
    def test_best_checkpoint_loss_and_global_minimum_are_reported_separately(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for dimension in (2, 3):
                for name in ("hmonet", "meshonet"):
                    for selection in ("dataset_mse", "training_loss"):
                        args = SimpleNamespace(
                            output_root=root / "training" / f"{dimension}D" / name,
                            checkpoint_root=root / "checkpoints",
                            dataset_name="sample",
                            mode="interpolation",
                        )
                        config = prepare_training_config(
                            {
                                "training": {
                                    "num_epochs": 9,
                                    "best_model_metric": selection,
                                }
                            },
                            name,
                            args,
                        )
                        model = torch.nn.Linear(dimension, dimension)
                        state = TrainingState(
                            model,
                            torch.optim.Adam(model.parameters()),
                            [
                                SimpleNamespace(
                                    grid_shape=(3,) * dimension,
                                    root=root / "sample",
                                )
                            ],
                            config,
                            "interpolation",
                            args,
                            "cpu",
                        )
                        mses = {1: 0.2, 2: 0.1, 3: 0.3}
                        state._measure = lambda: {
                            "mse": mses[int(model.bias[0].item())]
                        }
                        output = io.StringIO()
                        with contextlib.redirect_stdout(output):
                            for epoch, loss in enumerate((0.4, 0.5, 0.1), start=1):
                                with torch.no_grad():
                                    model.bias.fill_(epoch)
                                state.end_epoch(epoch, {"loss": loss}, 0.0004)
                            state.reason = "training_loss_convergence"
                            state.started = time.perf_counter() - 65.5
                            with (
                                patch(
                                    "src.engine.state.write_loss_outputs"
                                ),
                                patch("src.engine.state.write_mse_outputs"),
                            ):
                                history = state.finish()
                        summary = json.loads(
                            (state.output / "training_summary.json").read_text(
                                encoding="utf-8"
                            )
                        )
                        expected_epoch = 2 if selection == "dataset_mse" else 3
                        assert (summary["completed_epochs"]) == (3)
                        assert (summary["requested_epochs"]) == (9)
                        assert (summary["best_epoch"]) == (expected_epoch)
                        assert (summary["best_training_loss"]) == (
                            0.5 if expected_epoch == 2 else 0.1
                        )
                        assert (summary["minimum_training_loss"]) == (0.1)
                        assert (summary["minimum_training_loss_epoch"]) == (3)
                        assert (summary["best_model_dataset_mse"]) == (
                            mses[expected_epoch]
                        )
                        assert (summary["final_dataset_mse"]) == (0.3)
                        assert (summary["training_time_seconds"]) >= (65.5)
                        assert (summary["convergence_epoch"]) == (len(history))
                        assert (summary["dimension"]) == (dimension)
                        saved = torch.load(
                            state.checkpoint / "best.pt", weights_only=True
                        )
                        assert (saved["epoch"]) == (expected_epoch)
                        assert (saved["model_state_dict"]["bias"][0].item()) == (
                            expected_epoch
                        )
                        assert (model.bias[0].item()) == (3)
                        with (state.output / "training_summary.csv").open(
                            newline="", encoding="utf-8"
                        ) as stream:
                            row = next(csv.DictReader(stream))
                        assert (int(row["best_epoch"])) == (expected_epoch)
                        assert (float(row["best_training_loss"])) == (
                            summary["best_training_loss"]
                        )
                        assert (
                            json.loads(
                                (state.checkpoint / "training_summary.json").read_text(
                                    encoding="utf-8"
                                )
                            )
                        ) == (summary)
                        assert (f"{dimension}-D TRAINING RUN COMPLETED") in (
                            output.getvalue()
                        )
                        for label in (
                            "completed epochs",
                            "training time",
                            "best epoch",
                            "best metric",
                            "best model train loss",
                            "best model dataset MSE",
                            "minimum train loss",
                            "stop reason",
                        ):
                            assert (label) in (output.getvalue())
                        assert ("(epoch=3)") in (output.getvalue())
                        batch_output = io.StringIO()
                        with contextlib.redirect_stdout(batch_output):
                            print_training_summaries([summary], 70, dimension=dimension)
                        assert (f"{dimension}-D TRAINING SUMMARY") in (
                            batch_output.getvalue()
                        )
                        assert ("total wall time       : 70.000s") in (
                            batch_output.getvalue()
                        )


def _run(root, model, epoch=10, *, dimension=2, dataset="sample"):
    path = root / f"{dimension}D" / dataset / model / "run"
    path.mkdir(parents=True)
    (path / "training_summary.json").write_text(json.dumps({
        "completed_epochs": epoch,
        "training_time_seconds": float(epoch),
        "best_epoch": epoch - 1,
        "best_model_dataset_mse": 1.0e-3,
        "final_dataset_mse": 1.2e-3,
    }), encoding="utf-8")
    with (path / "mse_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "dataset_mse"))
        writer.writerows(((1, 1.0e-2), (epoch, 1.0e-3)))


def test_training_comparison_waits_then_reuses(tmp_path):
    _run(tmp_path, "hmonet")
    assert ensure_training_comparison(tmp_path, 2, "sample")["status"] == "waiting_for_models"
    _run(tmp_path, "meshonet")
    _run(tmp_path, "pimeshonet")
    first = ensure_training_comparison(tmp_path, 2, "sample")
    assert first["status"] == "created"
    root = tmp_path / "2D" / "sample" / "comparison"
    assert (root / "mse_comparison.png").is_file()
    assert (root / "relative_mse_comparison.png").is_file()
    assert (root / "training_cost_comparison.png").is_file()
    assert ensure_training_comparison(tmp_path, 2, "sample")["status"] == "reused"


def test_comparison_cli_handles_multiple_datasets(tmp_path, capsys):
    from scripts.train.compare_training import main

    for model in ("hmonet", "meshonet", "PI-MeshONet"):
        _run(tmp_path, model, dimension=3, dataset="complete")
    args = ["--dimension", "3", "--training-root", str(tmp_path), "--dataset"]

    assert main([*args, "missing", "complete"]) == 1
    assert (tmp_path / "3D" / "complete" / "comparison" / "mse_comparison.png").is_file()
    output = capsys.readouterr().out
    assert "missing completed MSE history for MeshONet, PI-MeshONet, HMONet" in output
    assert "complete | created" in output
    assert main([*args, "complete"]) == 0
    assert "complete | reused" in capsys.readouterr().out


@pytest.mark.parametrize("dimension", [2, 3])
def test_formal_training_backfills_comparison_without_retraining(tmp_path, monkeypatch, dimension):
    module = importlib.import_module(f"scripts.train.train_{dimension}d")
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs" / f"{dimension}D" / "train.yaml").read_text(encoding="utf-8"))
    dataset = tmp_path / "sample_ext"
    dataset.mkdir()
    output = tmp_path / "outputs" / "training" / f"{dimension}D"
    checkpoint_root = tmp_path / "outputs" / "checkpoints"
    args = SimpleNamespace(output_root=str(output))
    shape = (5,) * dimension
    config["grid"] = dict(zip(("nx", "ny", "nz"), shape))
    monkeypatch.setattr(
        module, f"ParametricDataset{dimension}D",
        lambda *a, **kw: SimpleNamespace(root=dataset, grid_shape=shape),
    )
    monkeypatch.setattr(module, "print_training_summaries", lambda *a, **kw: None)

    def unexpected_training(*args, **kwargs):
        pytest.fail("A compatible completed run must not train again")

    names = ("hmonet", "meshonet", "pimeshonet")
    for name, directory in zip(names, ("hmonet/CCAP", "meshonet", "PI-MeshONet")):
        monkeypatch.setattr(module, "train_" + name, unexpected_training)
        run = output / dataset.name / directory / "run"
        run.mkdir(parents=True)
        effective = (
            prepare_pimeshonet_training_config(config, args, shape)
            if name == "pimeshonet" else prepare_training_config(config, name, args)
        )
        saved = model_specific_training_config(effective, name, dataset, "extrapolation")
        saved["training"]["device"] = "cuda:3"
        (run / "config.json").write_text(json.dumps(saved), encoding="utf-8")
        (run / "training_summary.json").write_text(json.dumps({
            "model": name,
            "dataset_name": dataset.name,
            "completed_epochs": 3,
            "stop_reason": "converged_near_best_plateau",
            "dataset_mse_epochs": [1, 2, 3],
            "dataset_mse_history": [0.1, 0.02, 0.003],
            "training_time_seconds": 10,
        }), encoding="utf-8")
        checkpoint = checkpoint_directory(
            SimpleNamespace(checkpoint_root=checkpoint_root, dataset_name=dataset.name),
            config, name, f"{dimension}D", "run",
        )
        checkpoint.mkdir(parents=True)
        for filename in ("best.pt", "final.pt"):
            (checkpoint / filename).write_bytes(b"checkpoint fixture")

    comparison = output / dataset.name / "comparison"
    for _ in range(2):
        summaries = module.train_models(names, [dataset], config, "extrapolation", args, "cpu")
        assert all(summary["training_reused"] for summary in summaries)
        assert all(Path(summary["best_checkpoint"]).is_file() for summary in summaries)
        assert (comparison / "mse_comparison.png").is_file()
        assert (comparison / "training_comparison.json").is_file()
        (comparison / "mse_comparison.png").unlink()
