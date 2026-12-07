import json

from scripts.train import migrate_hmonet_runs


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_move_hmonet_archive_preserves_shared_and_distinct_files(tmp_path, monkeypatch):
    monkeypatch.setattr(migrate_hmonet_runs, "ROOT", tmp_path)
    case = tmp_path / "outputs/results/2D/example/101x101/0.1"
    original_mesh = put(case / "HMONet/CCAP/raw/mesh.npy", "old mesh")
    v1_mesh = put(case / "v1/HMONet/CCAP/raw/mesh.npy", "tagged mesh")
    v2_mesh = put(case / "v2/HMONet/CCAP/raw/mesh.npy", "v2 mesh")
    pde = put(case / "PDE/mesh.npy", "reference")
    group = case / "comparisons/CCAP/H_raw__M_raw/TFI_PDE_H"
    joint = put(group / "mesh.png", "five views")
    joint_v1 = put(case / "v1" / joint.relative_to(case), "five views")
    put(group / "evaluation_result.json", json.dumps({
        "method_order": ["TFI", "PDE_Winslow", "HMONet"],
        "comparison_directory": str(group),
    }))
    unindexed = put(case / "comparisons/CCAP/H_raw__M_direct/TFI_PDE_M_H/legacy.png", "legacy view")
    non_h = put(case / "comparisons/M_direct/TFI_M/mesh.png", "two views")
    marker = put(case / "results.json", json.dumps({"method_order": ["HMONet"]}))
    weight = tmp_path / "outputs/checkpoints/2D/example/HMONet/CCAP/20261120_1030/best.pt"
    put(weight, "weights")
    migrated = put(weight.parent.parent / "v1" / weight.parent.name / "best.pt", "weights")

    migrate_hmonet_runs.migrate_v1(2)
    migrate_hmonet_runs.migrate_v1(2)

    assert not original_mesh.exists()
    assert v1_mesh.read_text() == "tagged mesh"
    assert (case / "v1/history/legacy/HMONet/CCAP/raw/mesh.npy").read_text() == "old mesh"
    assert v2_mesh.read_text() == "v2 mesh"
    assert pde.read_text() == "reference"
    assert not joint.exists() and joint_v1.read_text() == "five views"
    assert not unindexed.exists() and (case / "v1" / unindexed.relative_to(case)).is_file()
    assert non_h.is_file() and marker.is_file()
    assert not weight.exists() and migrated.read_text() == "weights"



def test_formal_evaluation_uses_the_explicit_checkpoint_tag():
    import pytest
    from src.evaluation.configuration import ROOT, build_parser, evaluation_options

    checkpoint = ROOT / "outputs/checkpoints/2D/example/HMONet/CCAP/v2/202612071230/best.pt"
    command = ["--methods", "hmonet", "--hmonet-checkpoint", str(checkpoint)]
    parser = build_parser(2)
    assert evaluation_options({}, {}, parser.parse_args(command))["hmonet_run_tag"] == "v2"
    with pytest.raises(ValueError, match="checkpoint belongs to"):
        evaluation_options({}, {}, parser.parse_args([*command, "--hmonet-run-tag", "v1"]))


def test_compact_summary_reuse_only_ignores_execution_device(tmp_path):
    from scripts.evaluate.evaluation_common import _reusable_compact_record
    from src.evaluation.artifacts import digest

    current = {"checkpoint_sha256": {"HMONet": "original"}, "evaluation": {"winslow_max_iter": 100}}
    archived = {**current, "evaluation": {**current["evaluation"], "device": "cuda:0"}}
    options = {"compact_outputs": True}
    put(tmp_path / "results.json", json.dumps({
        "evaluation_fingerprint": digest(archived), "evaluation_identity": archived,
        "checkpoints": {"HMONet": "best.pt"},
        "timings": {"HMONet": {"checkpoint_sha256": "original"}},
    }))
    assert _reusable_compact_record(tmp_path, current, options)
    changed = {**current, "checkpoint_sha256": {"HMONet": "other weights"}}
    assert _reusable_compact_record(tmp_path, changed, options) is None
