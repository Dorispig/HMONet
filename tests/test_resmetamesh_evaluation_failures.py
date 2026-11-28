"""Check that a failed 3-D adaptation preserves unrelated evaluation results."""

import json
from types import SimpleNamespace

import pytest

from scripts.evaluate import evaluate_3d, evaluation_common
from scripts.train import run_formal_batch, train_evaluate
from src.evaluation import resmetamesh


def test_failed_adaptation_is_attempted_once_for_all_output_grids(monkeypatch, tmp_path):
    checkpoint = tmp_path / "final.pt"
    runtime = {("resmetamesh-model", str(checkpoint), "digest", "cpu"): (object(), {}, 1, {})}
    geometry = SimpleNamespace(to_dict=lambda: {"value": 0.2})
    calls = []

    def fail(*args):
        calls.append(args)
        raise FloatingPointError("Non-finite residual")

    monkeypatch.setattr(resmetamesh, "adapt_shape", fail)
    for size in (11, 21):
        with pytest.raises(resmetamesh.ResMetaMeshAdaptationError, match="Non-finite residual"):
            resmetamesh.generate_resmetamesh(
                geometry, (size, size, 11), checkpoint, "digest", "cpu", {}, runtime
            )
    assert len(calls) == 1


def test_3d_evaluation_logs_failed_case_and_completes_remaining_jobs(monkeypatch, tmp_path):
    shape = (11, 21, 11)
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
        evaluation_common.run_evaluation(3, None, {"stop_on_error": True})

    assert calls == ["0.1", "0.2", "0.3"]
    assert caught.value.records == [{"parameter": "0.2"}, {"parameter": "0.3"}]
    report = tmp_path / "3D/sample/11x21x11/0.1/ResMetaMesh/raw/adaptation_failure.json"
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
    monkeypatch.setattr(train_evaluate, "existing_evaluation_commands", lambda *args: [["--methods", "tfi"]])
    monkeypatch.setattr(evaluate_3d, "main", compare)
    with pytest.raises(evaluation_common.EvaluationTasksFailed) as caught:
        run_formal_batch.run_resmetamesh_case(3, "sample", 1, "v1", "cpu", "config.yaml", {})
    assert calls == [{("sample", "0.1", (11, 21, 11))}]
    assert caught.value.failures == [failure]
    assert len(caught.value.records) == 2
