"""Check that a failed adaptation preserves unrelated evaluation results."""

import json
from types import SimpleNamespace

import pytest

from scripts.evaluate import evaluate_3d, evaluation_common
from scripts.train import run_formal_batch, train_evaluate
from src.evaluation import resmetamesh


@pytest.mark.parametrize("shapes", [((11, 11), (21, 21)), ((11, 11, 11), (21, 21, 11))])
def test_failed_adaptation_is_attempted_once_for_all_output_grids(monkeypatch, tmp_path, shapes):
    checkpoint = tmp_path / "final.pt"
    runtime = {("resmetamesh-model", str(checkpoint), "digest", "cpu"): (object(), {}, 1, {})}
    geometry = SimpleNamespace(to_dict=lambda: {"value": 0.2})
    calls = []

    def fail(*args):
        calls.append(args)
        raise FloatingPointError("Non-finite residual")

    monkeypatch.setattr(resmetamesh, "adapt_shape", fail)
    for shape in shapes:
        with pytest.raises(resmetamesh.ResMetaMeshAdaptationError, match="Non-finite residual"):
            resmetamesh.generate_resmetamesh(
                geometry, shape, checkpoint, "digest", "cpu", {}, runtime
            )
    assert len(calls) == 1


@pytest.mark.parametrize(("dimension", "shape"), [(2, (11, 21)), (3, (11, 21, 11))])
def test_evaluation_logs_failed_case_and_completes_remaining_jobs(monkeypatch, tmp_path, dimension, shape):
    jobs = [
        ("sample", {}, tag, shape, None, {}) for tag in ("0.1", "0.2", "0.3")
    ]
    options = {
        "inference_batch_size": 1,
        "analysis_only": False,
        "output_root": tmp_path,
        "generation_only": True,
    }
    calls = []

    def evaluate(name, case, tag, *args):
        calls.append(tag)
        if tag == "0.1":
            raise resmetamesh.ResMetaMeshAdaptationError("final.pt", "Non-finite residual")
        return {"parameter": tag}

    monkeypatch.setattr(evaluation_common, "jobs", lambda *args: jobs)
    monkeypatch.setattr(evaluation_common, "evaluation_options", lambda *args: options)
    monkeypatch.setattr(evaluation_common, "mapping_combinations", lambda opt: [("mapping", opt)])
    monkeypatch.setattr(evaluation_common, "execute_prediction_batches", lambda *args: None)
    monkeypatch.setattr(evaluation_common, "implementation_version", lambda: "test")
    monkeypatch.setattr(evaluation_common, "evaluate_object", evaluate)
    with pytest.raises(evaluation_common.EvaluationTasksFailed) as caught:
        evaluation_common.run_evaluation(dimension, None, {"stop_on_error": True})

    assert calls == ["0.1", "0.2", "0.3"]
    assert caught.value.records == [{"parameter": "0.2"}, {"parameter": "0.3"}]
    grid = "x".join(map(str, shape))
    report = tmp_path / f"{dimension}D/sample/{grid}/0.1/ResMetaMesh/raw/adaptation_failure.json"
    assert json.loads(report.read_text(encoding="utf-8"))["stage"] == "adaptation"


def test_batch_compares_successful_cases_before_reporting_failure(monkeypatch, tmp_path):
    checkpoint = tmp_path / "final.pt"
    checkpoint.touch()
    failure = {
        "case": "sample", "parameter": "0.1", "shape": (11, 21, 11),
        "stage": "adaptation", "checkpoint": str(checkpoint),
    }
    staged_records = [{"parameter": "0.2", "method_order": ["ResMetaMesh"]}]
    calls = []

    def train_and_evaluate(args):
        raise evaluation_common.EvaluationTasksFailed([failure], staged_records)

    def compare(args, *, excluded_jobs):
        calls.append(excluded_jobs)
        assert "--analysis-only" in args
        return [{"parameter": "0.2", "method_order": ["ResMetaMesh", "TFI"]}]

    monkeypatch.setattr(train_evaluate, "main", train_and_evaluate)
    monkeypatch.setattr(train_evaluate, "existing_evaluation_commands", lambda *args, **kwargs: [["--methods", "tfi"]])
    monkeypatch.setattr(evaluate_3d, "main", compare)
    with pytest.raises(evaluation_common.EvaluationTasksFailed) as caught:
        run_formal_batch.run_resmetamesh_case(3, "sample", 1, "v1", "cpu", "config.yaml", {})
    assert calls == [{("sample", "0.1", (11, 21, 11))}]
    assert caught.value.failures == [failure]
    assert len(caught.value.records) == 2


def test_resume_reuses_verified_meshes_and_compares_successes(monkeypatch, tmp_path):
    from src.evaluation import configuration

    shape = (11, 21, 11)
    checkpoint = tmp_path / "final.pt"
    checkpoint.touch()
    config = {
        "cases": {"sample": {"values": [0.1, 0.2, 0.3, 0.4], "grid_shapes": [shape]}},
        "evaluation": {"output_root": str(tmp_path)},
    }
    for value in ("0.1", "0.2", "0.4"):
        raw = tmp_path / "3D" / "sample" / "11x21x11" / value / "ResMetaMesh" / "raw"
        raw.mkdir(parents=True)
        (raw / "mesh.npy").touch()
        if value == "0.2":
            (raw / "adaptation_failure.json").write_text(
                json.dumps({"checkpoint": str(checkpoint)}), encoding="utf-8"
            )

    def existing(dim, names, config_path, settings, models, kind, methods, *, run_tag):
        assert run_tag == "v1"
        if kind == "final":
            return [["--methods", "resmetamesh", "--resmetamesh-checkpoint", str(checkpoint)]]
        return [["--methods", methods]]

    def unexpected(*args):
        pytest.fail("The evaluation-only worker must not invoke training")

    calls = []
    tags = {"0.1", "0.2", "0.3", "0.4"}

    def run(dimension, args, settings, *, excluded_jobs):
        selected = tags - {job[1] for job in excluded_jobs}
        assert settings["stop_on_error"] is False
        calls.append((args, selected))
        if "--force-regenerate" in args:
            failed = "0.2"
        elif args[args.index("--methods") + 1] == "resmetamesh":
            failed = "0.4"
        else:
            return [{"parameter": tag} for tag in selected]
        failure = {"case": "sample", "parameter": failed, "shape": shape}
        raise evaluation_common.EvaluationTasksFailed(
            [failure], [{"parameter": tag} for tag in selected - {failed}]
        )

    monkeypatch.setattr(run_formal_batch, "resume_checkpoint", lambda *args: checkpoint)
    monkeypatch.setattr(train_evaluate, "main", unexpected)
    monkeypatch.setattr(train_evaluate, "existing_evaluation_commands", existing)
    monkeypatch.setattr(configuration, "load_configuration", lambda dim, args: (args, config))
    monkeypatch.setattr(configuration, "evaluation_options", lambda *args: {
        "output_root": tmp_path, "output_layout": "standard"
    })
    monkeypatch.setattr(evaluation_common, "run_evaluation", run)

    with pytest.raises(evaluation_common.EvaluationTasksFailed) as caught:
        run_formal_batch.resume_resmetamesh_case("sample", "cpu", "evaluate.yaml", config)

    assert [selected for _, selected in calls] == [
        {"0.1", "0.4"}, {"0.2", "0.3", "0.4"}, {"0.1", "0.3", "0.4"}
    ]
    assert "--analysis-only" in calls[0][0] and "--analysis-only" in calls[2][0]
    assert run_formal_batch.METHODS in calls[2][0]
    assert caught.value.failures[0]["parameter"] == "0.2"


def test_resume_cli_dispatches_nine_gpu_jobs(monkeypatch):
    queued = []

    def queue(tasks, gpu_ids, **options):
        queued.extend(tasks)
        assert gpu_ids == [0, 1, 2, 3]
        assert options["continue_on_error"]
        assert options["dry_run"]
        assert options["log_root"].name == "resume"

    monkeypatch.setattr(run_formal_batch, "run_gpu_queue", queue)
    previews = []

    def preview(dataset, device, config_path, config, **kwargs):
        assert kwargs["dry_run"] and device == "cuda:0"
        previews.append(dataset)
        if len(previews) == 1:
            raise ValueError("ambiguous final.pt")
        return 0

    monkeypatch.setattr(run_formal_batch, "resume_resmetamesh_case", preview)
    assert run_formal_batch.main([
        "--dimension", "3", "--resmetamesh-only", "--evaluate-only",
        "--gpus", "0", "1", "2", "3", "--dry-run",
    ]) == 1
    assert len(previews) == len(queued) == 9
    assert len({task.name for task in queued}) == 9
    assert all("--evaluate-only" in task.command for task in queued)



def test_resume_pins_the_checkpoint_recorded_by_the_mesh(monkeypatch, tmp_path):
    from src.evaluation.artifacts import file_digest

    monkeypatch.setattr(run_formal_batch, "ROOT", tmp_path)
    base = tmp_path / "outputs/checkpoints/3D/sample/ResMetaMesh"
    older = base / "20261030_0900" / "final.pt"
    newer = base / "20261129_1100" / "final.pt"
    for checkpoint, payload in ((older, b"old weights"), (newer, b"new weights")):
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(payload)

    saved = {"checkpoint": str(older), "checkpoint_sha256": file_digest(older)}
    assert run_formal_batch.resume_checkpoint("sample", [saved], None) == older.resolve()
    with pytest.raises(ValueError, match="ambiguous final.pt"):
        run_formal_batch.resume_checkpoint("sample", [], None)
    assert run_formal_batch.resume_checkpoint("sample", [], newer) == newer.resolve()
    with pytest.raises(ValueError, match="differs from saved"):
        run_formal_batch.resume_checkpoint("sample", [saved], newer)
    with pytest.raises(ValueError, match="different checkpoints"):
        run_formal_batch.resume_checkpoint(
            "sample", [saved, {"checkpoint_sha256": file_digest(newer)}], None
        )


def test_resume_only_trusts_provenance_from_verified_mesh(tmp_path):
    from src.evaluation.artifacts import file_digest

    mesh = tmp_path / "mesh.npy"
    mesh.write_bytes(b"saved grid")
    inputs = {"method": "ResMetaMesh", "checkpoint_sha256": "checkpoint hash"}
    (tmp_path / "generation_metadata.json").write_text(
        json.dumps({"inputs": inputs, "file_sha256": file_digest(mesh)}), encoding="utf-8"
    )
    assert run_formal_batch.archived_resmetamesh_checkpoint(tmp_path, mesh.name) == inputs
    mesh.write_bytes(b"changed grid")
    assert run_formal_batch.archived_resmetamesh_checkpoint(tmp_path, mesh.name) is None


def test_resume_preview_never_starts_evaluation(monkeypatch, tmp_path, capsys):
    from src.evaluation import configuration
    from src.evaluation.artifacts import file_digest
    from src.evaluation.generation import generation_inputs

    path = tmp_path / "final.pt"
    path.touch()
    shape = (11, 21, 11)
    geometry = SimpleNamespace(to_dict=lambda: {"geometry": "sample"})
    config = {
        "cases": {"sample": {"values": [0.1, 0.2], "grid_shapes": [shape]}},
        "evaluation": {"output_root": str(tmp_path)},
    }
    options = {
        "output_root": tmp_path, "output_layout": "standard", "reuse_generated_results": True,
        "inference_warmup_runs": 3, "inference_timing_repeats": 10,
        "query_batch_size": 65536, "inference_batch_size": 1,
    }
    train_config = tmp_path / "train.yaml"
    train_config.touch()
    monkeypatch.setattr(configuration, "load_configuration", lambda *args: (
        SimpleNamespace(train_config=train_config), config
    ))
    monkeypatch.setattr(configuration, "evaluation_options", lambda *args: options)
    monkeypatch.setattr(configuration, "jobs", lambda *args: [
        ("sample", {}, "0.1", shape, geometry, {}), ("sample", {}, "0.2", shape, geometry, {})
    ])
    raw = tmp_path / "3D/sample/11x21x11/0.1/ResMetaMesh/raw"
    raw.mkdir(parents=True)
    mesh = raw / "mesh.npy"
    mesh.write_bytes(b"archived mesh")
    inputs = generation_inputs("ResMetaMesh", geometry, shape, None, options, path, train_config, "old")
    (raw / "generation_metadata.json").write_text(
        json.dumps({"inputs": inputs, "file_sha256": file_digest(mesh)}), encoding="utf-8"
    )
    monkeypatch.setattr(evaluation_common, "run_evaluation", lambda *args, **kwargs: pytest.fail(
        "A dry run must not evaluate or generate meshes"
    ))
    assert run_formal_batch.resume_resmetamesh_case(
        "sample", "cpu", "evaluate.yaml", config, explicit_checkpoint=path, dry_run=True
    ) == 0
    output = capsys.readouterr().out
    assert str(path) in output and "显式指定" in output
    assert "0.1 | 11x21x11 | 复用已保存网格" in output
    assert "0.2 | 11x21x11 | 重新适配" in output
    assert mesh.read_bytes() == b"archived mesh"
    assert not (raw.parents[1].parent / "0.2").exists()
