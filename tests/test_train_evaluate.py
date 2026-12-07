"""Ensure pipeline evaluation uses this run's models and dataset cases."""

import tempfile
from pathlib import Path
from scripts.train.train_evaluate import (
    _formal_queue_fingerprint,
    _without_value_options,
    evaluation_commands,
    existing_evaluation_commands,
    promote_worker_evaluation_caches,
    remove_worker_evaluation_staging_roots,
    validate_formal_run_tag,
)
from src.evaluation.configuration import load_configuration
import pytest


class TestPipeline:
    def test_formal_run_tag_is_portable_and_bounded(self):
        assert validate_formal_run_tag("physics_v1") == "physics_v1"
        with pytest.raises(ValueError):
            validate_formal_run_tag("bad/tag")
        assert validate_formal_run_tag("x" * 64) == ("x" * 64)

    def test_formal_queue_fingerprint_is_stable_and_configuration_sensitive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "dataset.npy").write_bytes(b"dataset")
            train = root / "train.yaml"
            evaluate = root / "evaluate.yaml"
            train.write_text("training: {}\n", encoding="utf-8")
            evaluate.write_text("cases: {}\n", encoding="utf-8")
            arguments = dict(
                dimension=2,
                dataset=dataset,
                models=["hmonet"],
                train_config=train,
                evaluate_config=evaluate,
                train_arguments=["--model", "hmonet"],
                evaluate_arguments=["--device", "cuda:0"],
                evaluate_methods=["tfi", "hmonet"],
                checkpoint="best",
            )
            first = _formal_queue_fingerprint(**arguments)
            assert (first) == (_formal_queue_fingerprint(**arguments))
            changed = dict(arguments, checkpoint="final")
            assert (first) != (_formal_queue_fingerprint(**changed))

    def test_queue_worker_overrides_remove_parent_task_selectors(self):
        assert (
            _without_value_options(
                [
                    "--model=all",
                    "--dataset",
                    "old",
                    "--device",
                    "cuda:3",
                    "--epochs",
                    "10",
                ],
                {"--model", "--dataset", "--device"},
            )
        ) == (["--epochs", "10"])

    def test_worker_generation_caches_are_promoted_without_overwrite(self):
        """The post-queue comparison must reuse private worker generations."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staging = root / "w"
            cache = staging / "3D/a/1/1/.cache/H/x"
            cache.mkdir(parents=True)
            (cache / "generation.npz").write_bytes(b"mesh")
            (cache / "generation_metadata.json").write_text(
                '{"signature": "same-mesh"}', encoding="utf-8"
            )
            # Worker discovery intentionally relies on a completed evaluation record.
            result = cache.parents[2] / "results.json"
            result.write_text("{}", encoding="utf-8")
            analysis = result.parent / "H/x/raw"
            analysis.mkdir(parents=True)
            (analysis / "mesh.npy").write_bytes(b"quality-input")
            (analysis / "analysis_metadata.json").write_text(
                '{"signature": "same-analysis", "files": {}}', encoding="utf-8"
            )
            canonical = root / "outputs/results/3D"
            details = promote_worker_evaluation_caches(3, [staging], canonical)
            target = (
                canonical / "a/1/1/.cache/H/x"
            )
            assert details["generation_copied"] == 1
            assert details["analysis_copied"] == 1
            assert (target / "generation.npz").read_bytes() == b"mesh"
            assert (canonical / "a/1/1/H/x/raw/mesh.npy").read_bytes() == b"quality-input"

            # A conflicting destination cache is never overwritten silently.
            (target / "generation_metadata.json").write_text(
                '{"signature": "different"}', encoding="utf-8"
            )
            details = promote_worker_evaluation_caches(3, [staging], canonical)
            assert details["generation_conflicts"] == 1
            assert (target / "generation_metadata.json").read_text(encoding="utf-8") == (
                '{"signature": "different"}'
            )

    def test_worker_evaluation_scratch_is_removed_only_under_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "queue"
            workspace = root / ".evaluate"
            worker = workspace / "3D/cah_t_ext_1_500_11_21_11/hmonet/20261030/v1"
            worker.mkdir(parents=True)
            (worker / "artifact.txt").write_text("scratch", encoding="utf-8")
            retained = root / "logs/keep.txt"
            retained.parent.mkdir(parents=True)
            retained.write_text("log", encoding="utf-8")
            assert remove_worker_evaluation_staging_roots([worker], workspace) == 1
            assert not worker.exists()
            assert retained.read_text(encoding="utf-8") == "log"

    def test_scoped_worker_cache_promotion_strips_temporary_model_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scope = (
                root
                / "queue/.evaluate/3D/cah_t_ext_1_500_11_21_11/hmonet/20261030/v1"
            )
            cache = scope / "11x21x11/0.38/.cache/HMONet/CCAP"
            cache.mkdir(parents=True)
            (cache / "generation.npz").write_bytes(b"mesh")
            (cache / "generation_metadata.json").write_text(
                '{"signature": "worker-mesh"}', encoding="utf-8"
            )
            (scope / "11x21x11/0.38/results.json").write_text(
                "{}", encoding="utf-8"
            )
            canonical = root / "outputs/results/3D"
            details = promote_worker_evaluation_caches(
                3, [scope], canonical, scoped_case_roots=True
            )
            assert details["generation_copied"] == 1
            assert (
                canonical
                / "cah_t_ext_1_500_11_21_11/11x21x11/0.38/.cache/HMONet/CCAP/generation.npz"
            ).read_bytes() == b"mesh"

    def test_tagged_worker_analysis_promotion_uses_method_first_path(self, tmp_path):
        stage = tmp_path / ".evaluate/3D/example/hmonet/20261030/v2"
        case = stage / "41x41x11/0.1"
        method = case / "HMONet/CCAP/raw"
        (case / ".cache").mkdir(parents=True)
        method.mkdir(parents=True)
        (case / "results.json").write_text("{}", encoding="utf-8")
        (method / "analysis_metadata.json").write_text('{"signature": "quality"}', encoding="utf-8")
        (method / "mesh.npy").write_bytes(b"mesh")
        published = tmp_path / "results/3D"
        details = promote_worker_evaluation_caches(
            3, [stage], published, scoped_case_roots=True, hmonet_run_tag="v2",
        )
        assert details["analysis_copied"] == 1
        expected = published / "example/41x41x11/0.1"
        assert (expected / "HMONet/v2/CCAP/raw/mesh.npy").read_bytes() == b"mesh"
        assert not (expected / "v2/HMONet").exists()

    def test_formal_hmonet_case_tag_does_not_move_shared_methods(self):
        from scripts.evaluate.evaluation_common import _job_method_directory, _job_root

        for dimension, shape in ((2, (101, 101)), (3, (41, 41, 11))):
            options = {"output_root": "outputs/results", "hmonet_run_tag": "v2",
                       "methods": ["PDE_Winslow", "HMONet"]}
            shared = _job_root(dimension, "air", shape, "0.62", options, shared=True)
            joint = _job_root(dimension, "air", shape, "0.62", options)
            assert joint == shared / "v2"
            hmonet = _job_method_directory(joint, shared, "HMONet", "CCAP", "raw")
            assert hmonet == shared / "HMONet/v2/CCAP/raw"
            assert _job_method_directory(shared, shared, "HMONet", "CCAP", "raw") == shared / "HMONet/CCAP/raw"
            assert _job_method_directory(shared, shared, "MeshONet", "CCAP", "raw") == shared / "MeshONet/raw"
            options["methods"] = ["PDE_Winslow", "MeshONet"]
            assert _job_root(dimension, "air", shape, "0.62", options) == shared

    def test_evaluate_only_pins_existing_best_checkpoints(self, monkeypatch):
        import scripts.train.train_evaluate as train_evaluate

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hmonet = (
                root
                / "outputs/checkpoints/2D/air/HMONet/CCAP/20261125_2349/best.pt"
            )
            meshonet = root / "outputs/checkpoints/2D/air/MeshONet/run/best.pt"
            hmonet.parent.mkdir(parents=True)
            meshonet.parent.mkdir(parents=True)
            hmonet.touch()
            meshonet.touch()
            monkeypatch.setattr(train_evaluate, "ROOT", root)
            command = existing_evaluation_commands(
                2,
                ["air"],
                "configs/2D/evaluate.yaml",
                {"evaluation": {"hmonet_mapping_mode": "CCAP"}},
                ["hmonet", "meshonet"],
                "best",
            )[0]
            assert command[command.index("--methods") + 1] == "tfi,pde,hmonet,meshonet"
            assert command[command.index("--hmonet-checkpoint") + 1] == str(hmonet.resolve())
            assert command[command.index("--meshonet-checkpoint") + 1] == str(meshonet.resolve())
            v2 = hmonet.parent.parent / "v2/20261207_1232/best.pt"
            v2.parent.mkdir(parents=True)
            v2.touch()
            assert train_evaluate._find_existing_checkpoint(2, "air", "HMONet", "CCAP", "best", "v1") == hmonet
            assert train_evaluate._find_existing_checkpoint(2, "air", "HMONet", "CCAP", "best", "v2") == v2
            assert train_evaluate._find_existing_checkpoint(2, "air", "HMONet", "CCAP", "best", "v3") is None


    def test_pairing_and_explicit_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            summaries = []
            for name in ("esa_1_500_21_21", "esa_2_500_21_21"):
                for model in ("hmonet", "meshonet"):
                    path = Path(directory) / f"{name}_{model}.pt"
                    path.touch()
                    summaries.append(
                        dict(
                            dataset_name=name,
                            model=model,
                            best_checkpoint=str(path),
                            hmonet_mapping_mode="rational_affine",
                        )
                    )
            cases = {item["dataset_name"]: {} for item in summaries}
            commands = evaluation_commands(
                summaries, "configs/2D/evaluate.yaml", cases, "best"
            )
            assert (len(commands)) == (2)
            for command in commands:
                args, config = load_configuration(2, command)
                assert (args.hmonet_checkpoint.name) == (f"{args.case[0]}_hmonet.pt")
                assert (args.meshonet_checkpoint.name) == (
                    f"{args.case[0]}_meshonet.pt"
                )
                assert (args.methods) == ("tfi,pde,hmonet,meshonet")

    def test_missing_case_fails(self):
        with pytest.raises(ValueError):
            evaluation_commands([dict(dataset_name="missing")], "unused", {}, "best")

    def test_missing_checkpoint_fails(self):
        with pytest.raises(FileNotFoundError):
            evaluation_commands(
                [
                    dict(
                        dataset_name="case",
                        model="hmonet",
                        best_checkpoint="nonexistent.pt",
                    )
                ],
                "unused",
                {"case": {}},
                "best",
            )


class TestEvaluationSubset:
    def test_all_training_with_four_method_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            path.touch()
            summaries = [
                dict(
                    dataset_name="air",
                    model=model,
                    best_checkpoint=str(path),
                    hmonet_mapping_mode="rational_affine",
                )
                for model in ("hmonet", "meshonet", "pimeshonet", "qghmonet")
            ]
            command = evaluation_commands(
                summaries, "eval.yaml", {"air": {}}, "best", "tfi,pde,meshonet,hmonet"
            )[0]
            assert (command[command.index("--methods") + 1]) == (
                "tfi,pde,meshonet,hmonet"
            )
            assert ("--hmonet-checkpoint") in (command)
            assert ("--meshonet-checkpoint") in (command)
            assert ("--pimeshonet-checkpoint") not in (command)
            assert ("--qghmonet-checkpoint") not in (command)
            unresolved = evaluation_commands(
                summaries[:1], "eval.yaml", {"air": {}}, "best", "qghmonet"
            )[0]
            assert (unresolved[unresolved.index("--methods") + 1]) == ("qghmonet")
            assert ("--qghmonet-checkpoint") not in (unresolved)


class TestEvaluationModelSelector:
    def test_model_selector_and_remaining_overrides(self):
        from scripts.train.train_evaluate import extract_evaluation_model

        methods, remaining = extract_evaluation_model(
            ["--model", "both", "--device", "cpu"]
        )
        assert (methods) == (["tfi", "pde", "meshonet", "hmonet"])
        assert (remaining) == (["--device", "cpu"])
        assert (len(extract_evaluation_model(["--model=all"])[0])) == (6)
        with pytest.raises(ValueError):
            extract_evaluation_model(["--model", "both"], "tfi,pde")
