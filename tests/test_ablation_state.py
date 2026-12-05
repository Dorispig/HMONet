"""Regression tests for ablation state."""

import json
import pytest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from scripts.experiments.run_ablation_2d import (
    aggregate_experiment,
    compact_evaluation_result_directory,
    find_reusable_evaluation,
    migrate_evaluation_image_paths,
    read_results,
    Variant,
    execute,
    find_reusable_training,
    organize_evaluation_results,
)
from scripts.experiments.evaluation_paths import (
    EvaluationStagingBusyError,
    exclusive_evaluation_staging_root,
    evaluation_result_root,
)
from unittest.mock import patch
from src.utils.run_status import ablation_process_status


class TestGridIsolation:
    def test_identical_staging_evaluations_are_exclusive(self):
        with TemporaryDirectory() as temporary:
            staging = Path(temporary) / ".eval_work/dataset/e1_1/seed_1/v1/101x101"
            with exclusive_evaluation_staging_root(staging):
                with pytest.raises(EvaluationStagingBusyError, match="already owns"):
                    with exclusive_evaluation_staging_root(staging):
                        pass
            # The normal completion path releases the lock for a later retry.
            with exclusive_evaluation_staging_root(staging):
                pass

    def test_compaction_keeps_summary_and_images_only(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "results.json").write_text("{}", encoding="utf-8")
            (root / "per_cell.csv").write_text("cell,value\n0,1\n", encoding="utf-8")
            (root / "mesh_comparison.png").write_bytes(b"png")
            quality = root / "grid_quality"
            quality.mkdir()
            (quality / "quality_scaled_jacobian.pdf").write_bytes(b"pdf")
            (quality / "quality_data.npz").write_bytes(b"npz")

            result = compact_evaluation_result_directory(root)

            assert (result) == (root / "results.json")
            assert result.is_file()
            assert (root / "plots/mesh_comparison.png").is_file()
            assert (root / "plots/quality/quality_scaled_jacobian.pdf").is_file()
            assert not (root / "per_cell.csv").exists()
            assert not (quality / "quality_data.npz").exists()

    def test_image_only_migration_preserves_nonimage_artifacts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / "plots/comparison/TFI_PDE_HMONet/quality"
            legacy.mkdir(parents=True)
            image = legacy / "quality_scaled_jacobian.png"
            image.write_bytes(b"png")
            detail = root / "details.csv"
            detail.write_text("metric,value\n", encoding="utf-8")

            assert migrate_evaluation_image_paths(root) == 1
            assert (
                root
                / "plots/comparison/TFI_PDE_Winslow_HMONet/quality/quality_scaled_jacobian.png"
            ).is_file()
            assert detail.is_file()

    def test_per_grid_manifest_entries_are_reused_independently(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "rational_affine/dataset/rap/seed_1/paper"
            result_51 = root / "raw/51x51/results.json"
            result_101 = root / "raw/101x101/results.json"
            result_51.parent.mkdir(parents=True)
            result_101.parent.mkdir(parents=True)
            result_51.write_text(json.dumps({"grid_shape": [51, 51]}), encoding="utf-8")
            result_101.write_text(
                json.dumps({"grid_shape": [101, 101]}), encoding="utf-8"
            )
            run.mkdir(parents=True)
            manifest = {
                "status": "completed",
                "evaluations": {
                    "51x51": {
                        "status": "completed",
                        "fingerprint": "fingerprint-51",
                        "result_files": [str(result_51)],
                    },
                    "101x101": {
                        "status": "completed",
                        "fingerprint": "fingerprint-101",
                        "result_files": [str(result_101)],
                    },
                },
            }
            manifest_path = run / "run_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            reuse_51 = find_reusable_evaluation(root, "fingerprint-51")
            reuse_101 = find_reusable_evaluation(root, "fingerprint-101")

            assert (reuse_51["grid_shape"]) == ("51x51")
            assert (reuse_51["result_files"]) == ([result_51])
            assert (reuse_101["grid_shape"]) == ("101x101")
            assert (reuse_101["result_files"]) == ([result_101])
            assert (read_results(run, "51x51")) == ([result_51])
            assert (read_results(run, "101x101")) == ([result_101])

    def test_reuse_rejects_stale_geometry_parameter_results(self):
        """A rewritten identity must not relabel old parameter directories."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "baseline/dataset/seed_1/v1"
            old_result = root / "eval/101x101/0.62/results.json"
            old_result.parent.mkdir(parents=True)
            old_result.write_text(
                json.dumps({"grid_shape": [101, 101], "value": 0.62}),
                encoding="utf-8",
            )
            identity = run / "evaluation_identities/101x101.json"
            identity.parent.mkdir(parents=True)
            # This models the former bug: the current identity was written
            # before checking a manifest whose result files are still old.
            identity.write_text(
                json.dumps({"values": [1.52, 1.55]}), encoding="utf-8"
            )
            run_manifest = {
                "status": "completed",
                "evaluations": {
                    "101x101": {
                        "status": "completed",
                        "fingerprint": "new-values-fingerprint",
                        "identity_file": str(identity),
                        "result_files": [str(old_result)],
                    }
                },
            }
            (run / "run_manifest.json").write_text(
                json.dumps(run_manifest), encoding="utf-8"
            )

            expected = {"values": [1.52, 1.55]}
            assert (
                find_reusable_evaluation(root, "new-values-fingerprint", expected)
                is None
            )

            new_results = []
            for value in (1.52, 1.55):
                result = root / f"eval/101x101/{value}/results.json"
                result.parent.mkdir(parents=True)
                result.write_text(
                    json.dumps({"grid_shape": [101, 101], "value": value}),
                    encoding="utf-8",
                )
                new_results.append(result)
            run_manifest["evaluations"]["101x101"]["result_files"] = [
                str(old_result),
                *map(str, new_results),
            ]
            (run / "run_manifest.json").write_text(
                json.dumps(run_manifest), encoding="utf-8"
            )

            reusable = find_reusable_evaluation(
                root, "new-values-fingerprint", expected
            )
            assert reusable is not None
            assert reusable["result_files"] == new_results

    def test_aggregate_outputs_are_separated_by_grid(self):
        with TemporaryDirectory() as temporary:
            experiment = Path(temporary) / "baseline"
            run = experiment / "dataset/seed_1/paper"
            training = run / "training"
            training.mkdir(parents=True)
            summary_path = training / "training_summary.json"
            summary_path.write_text(
                json.dumps(
                    {
                        "completed_epochs": 10,
                        "training_time_seconds": 1.0,
                        "training_loss_history": [1.0, 0.5],
                        "dataset_mse_epochs": [1, 2],
                        "dataset_mse_history": [1.0, 0.4],
                    }
                ),
                encoding="utf-8",
            )
            evaluations = {}
            for size in (51, 101):
                grid = f"{size}x{size}"
                result = (
                    experiment
                    / f"dataset/_evaluation/0.5/seed_1/baseline/paper/{grid}/results.json"
                )
                result.parent.mkdir(parents=True)
                result.write_text(
                    json.dumps(
                        {
                            "parameter": "t",
                            "value": 0.5,
                            "grid_shape": [size, size],
                            "metrics": {
                                "HMONet": {
                                    "invalid_cells": {"count": 0, "fraction": 0.0},
                                    "jacobian": {"minimum": 0.1},
                                }
                            },
                            "timings": {"HMONet": {"network_inference_seconds": 0.01}},
                            "boundary_errors": [],
                        }
                    ),
                    encoding="utf-8",
                )
                evaluations[grid] = {
                    "status": "completed",
                    "fingerprint": f"fingerprint-{grid}",
                    "result_files": [str(result)],
                }
            manifest = {
                "ablation": "baseline",
                "dataset": "dataset",
                "variant": "baseline",
                "variant_value": "baseline",
                "seed": 1,
                "run_tag": "paper",
                "status": "completed",
                "training_summary": str(summary_path),
                "evaluations": evaluations,
            }
            (run / "run_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            aggregate_experiment(experiment, "paper")

            root = experiment / "dataset/aggregate/paper"
            assert (root / "51x51/per_case_metrics.csv").is_file()
            assert (root / "101x101/per_case_metrics.csv").is_file()
            assert (root / "evaluation_index.json").is_file()
            assert not (root / "per_case_metrics.csv").exists()
            figures = experiment / "dataset/figures/paper"
            assert (figures / "training/training_loss_comparison.png").is_file()
            assert (figures / "51x51").is_dir()
            assert (figures / "101x101").is_dir()


TEST_TEMP_ROOT = Path.home() / ".hmonet_test_tmp"
TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)


class TestAblationTrainingReuse:
    def args(self, root, tag):
        project = Path(__file__).resolve().parents[1]
        return SimpleNamespace(
            experiment_root=Path(root),
            ablation="rational_affine",
            dataset=["air_t_ext_1_500_21_21"],
            seeds=[7],
            run_tag=tag,
            dry_run=False,
            force=False,
            evaluate_only=False,
            train_only=True,
            continue_on_error=False,
            train_config=project / "configs/2D/train.yaml",
            evaluate_config=project / "configs/2D/evaluate.yaml",
            device=None,
        )

    @staticmethod
    def fake_train(args, dataset, variant, seed, destination):
        training = destination / "training"
        checkpoint = destination / "checkpoints/best.pt"
        final_checkpoint = destination / "checkpoints/final.pt"
        training.mkdir(parents=True)
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"checkpoint")
        final_checkpoint.write_bytes(b"checkpoint")
        summary = {
            "best_checkpoint": str(checkpoint.resolve()),
            "final_checkpoint": str(final_checkpoint.resolve()),
            "completed_epochs": 2,
            "stop_reason": "max_epochs",
            "training_time_seconds": 1.0,
            "training_loss_history": [1.0, 0.5],
            "dataset_mse_epochs": [1, 2],
            "dataset_mse_history": [2.0, 1.0],
            "hmonet_mapping_mode": "rational_affine",
        }
        (training / "training_summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
        return summary, ["fake-train"]

    def test_same_training_is_reused_across_tags_and_changes_retrain(self):
        config = {"datasets": [], "seeds": [7]}
        base = Variant("samples", 100, ("--global-random-count", "100"))
        changed = Variant("samples", 300, ("--global-random-count", "300"))
        with TemporaryDirectory(dir=TEST_TEMP_ROOT) as temporary, patch(
            "scripts.experiments.run_ablation_2d.train_one",
            side_effect=self.fake_train,
        ) as train, patch(
            "scripts.experiments.run_ablation_2d.check_trained_baseline_identity",
            return_value=None,
        ):
            execute(self.args(temporary, "first"), config, [base])
            assert (train.call_count) == (1)
            execute(self.args(temporary, "second"), config, [base])
            assert (train.call_count) == (1)
            second = (
                Path(temporary)
                / "rational_affine/air_t_ext_1_500_21_21/samples/seed_7/second/run_manifest.json"
            )
            manifest = json.loads(second.read_text(encoding="utf-8"))
            assert manifest["training_reused"]
            assert ("first") in (manifest["training_source_directory"])
            execute(self.args(temporary, "second"), config, [changed])
            assert (train.call_count) == (2)
            replaced = json.loads(second.read_text(encoding="utf-8"))
            assert not replaced["training_reused"]

    def test_alias_manifest_resolves_to_physical_training_directory(self):
        with TemporaryDirectory(dir=TEST_TEMP_ROOT) as temporary:
            root = Path(temporary)
            physical = root / "baseline/dataset/seed_7/paper"
            training = physical / "training"
            checkpoint = physical / "checkpoints/best.pt"
            final_checkpoint = physical / "checkpoints/final.pt"
            training.mkdir(parents=True)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            final_checkpoint.write_bytes(b"checkpoint")
            summary = {
                "best_checkpoint": str(checkpoint.resolve()),
                "final_checkpoint": str(final_checkpoint.resolve()),
                "completed_epochs": 2,
                "stop_reason": "max_epochs",
            }
            summary_path = training / "training_summary.json"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            physical_manifest = physical / "run_manifest.json"
            physical_manifest.write_text(
                json.dumps(
                    {
                        "training_fingerprint": "training-sha256",
                        "training_summary": str(summary_path.resolve()),
                    }
                ),
                encoding="utf-8",
            )

            alias = root / "rational_affine/dataset/rap/seed_7/paper"
            alias.mkdir(parents=True)
            alias_manifest = alias / "run_manifest.json"
            alias_manifest.write_text(
                json.dumps(
                    {
                        "training_fingerprint": "training-sha256",
                        "training_summary": str(summary_path.resolve()),
                    }
                ),
                encoding="utf-8",
            )

            reusable = find_reusable_training(root, "training-sha256")

            assert (reusable) is not None
            assert (reusable["directory"]) == (physical.resolve())
            assert (reusable["manifest_path"]) == (physical_manifest)

    def test_baseline_mismatch_finishes_variant_training_and_evaluation_then_errors(
        self,
    ):
        with TemporaryDirectory(dir=TEST_TEMP_ROOT) as temporary:
            root = Path(temporary)
            dataset = root / "air_t_ext_1_500_21_21"
            dataset.mkdir()
            baseline = root / "baseline/air_t_ext_1_500_21_21/seed_7/paper"
            baseline_training = baseline / "training"
            baseline_checkpoint = baseline / "checkpoints/best.pt"
            baseline_final_checkpoint = baseline / "checkpoints/final.pt"
            baseline_training.mkdir(parents=True)
            baseline_checkpoint.parent.mkdir(parents=True)
            baseline_checkpoint.write_bytes(b"baseline-must-not-change")
            baseline_final_checkpoint.write_bytes(b"baseline-must-not-change")
            baseline_summary = baseline_training / "training_summary.json"
            baseline_summary.write_text(
                json.dumps(
                    {
                        "best_checkpoint": str(baseline_checkpoint.resolve()),
                        "final_checkpoint": str(baseline_final_checkpoint.resolve()),
                        "completed_epochs": 2,
                        "stop_reason": "max_epochs",
                    }
                ),
                encoding="utf-8",
            )
            baseline_identity = baseline / "training_identity.json"
            baseline_identity.write_text(
                json.dumps({"effective_training_config": {"learning_rate": 1e-3}}),
                encoding="utf-8",
            )
            baseline_manifest = baseline / "run_manifest.json"
            baseline_manifest.write_text(
                json.dumps(
                    {
                        "training_fingerprint": "old-baseline",
                        "training_summary": str(baseline_summary.resolve()),
                        "training_identity_file": str(baseline_identity.resolve()),
                    }
                ),
                encoding="utf-8",
            )
            baseline_before = {
                item.relative_to(baseline): item.read_bytes()
                for item in baseline.rglob("*")
                if item.is_file()
            }
            args = self.args(root, "paper")
            args.ablation = "rational_affine"
            args.dataset = [str(dataset)]
            args.train_only = False
            variants = [
                Variant("rap_a", 0.0, ("--no-jacobian-loss-enabled",)),
                Variant("rap_b", 0.01, ("--jacobian-loss-enabled",)),
            ]

            def fake_identity(args, dataset, variant, seed):
                if variant.name == "baseline":
                    return (
                        "new-baseline",
                        {"effective_training_config": {"learning_rate": 2e-3}},
                    )
                return f"training-{variant.name}", {"variant": variant.name}

            def fake_evaluation_identity(args, dataset, summary, fingerprint):
                return f"evaluation-{fingerprint}", {
                    "training_fingerprint": fingerprint
                }

            def fake_evaluate(args, dataset, summary, evaluation_root):
                output = evaluation_root / "case" / "51x51"
                output.mkdir(parents=True)
                (output / "results.json").write_text(
                    json.dumps({"value": 0.5, "grid_shape": [51, 51]}),
                    encoding="utf-8",
                )
                return ["fake-evaluate"]

            with patch(
                "scripts.experiments.run_ablation_2d.effective_training_identity",
                side_effect=fake_identity,
            ), patch(
                "scripts.experiments.run_ablation_2d.effective_evaluation_identity",
                side_effect=fake_evaluation_identity,
            ), patch(
                "scripts.experiments.run_ablation_2d.train_one",
                side_effect=self.fake_train,
            ) as train, patch(
                "scripts.experiments.run_ablation_2d.evaluate_one",
                side_effect=fake_evaluate,
            ) as evaluate, patch(
                "scripts.experiments.run_ablation_2d.aggregate_experiment"
            ) as aggregate, patch(
                "scripts.experiments.run_ablation_2d.plot_training_histories"
            ) as histories:
                with pytest.raises(RuntimeError, match="Baseline compatibility"):
                    execute(args, {"datasets": [], "seeds": [7]}, variants)

            assert (train.call_count) == (2)
            assert (evaluate.call_count) == (2)
            aggregate.assert_not_called()
            histories.assert_called_once()
            baseline_after = {
                item.relative_to(baseline): item.read_bytes()
                for item in baseline.rglob("*")
                if item.is_file()
            }
            assert (baseline_after) == (baseline_before)
            report = root / "rational_affine/baseline_compatibility_errors.json"
            assert report.is_file()
            issue = json.loads(report.read_text(encoding="utf-8"))[0]
            assert (issue["status"]) == ("baseline_parameter_mismatch")
            assert issue["differences"]

    def test_existing_evaluation_is_protected_without_force(self):
        with TemporaryDirectory(dir=TEST_TEMP_ROOT) as temporary:
            root = Path(temporary)
            staging = root / "staging"
            generated = staging / "case" / "51x51"
            generated.mkdir(parents=True)
            (generated / "results.json").write_text(
                json.dumps({"value": 0.5, "grid_shape": [51, 51]}),
                encoding="utf-8",
            )
            target = root / "eval/dataset/seed_7/paper/baseline/51x51/0.5"
            target.mkdir(parents=True)
            sentinel = target / "keep.txt"
            sentinel.write_text("preserve", encoding="utf-8")

            with pytest.raises(FileExistsError):
                organize_evaluation_results(
                    staging,
                    root / "baseline/dataset",
                    "baseline",
                    7,
                    "paper",
                )

            assert (sentinel.read_text(encoding="utf-8")) == ("preserve")

    def test_force_evaluate_only_preserves_baseline_training(self):
        with TemporaryDirectory(dir=TEST_TEMP_ROOT) as temporary:
            root = Path(temporary)
            dataset = root / "air_t_ext_1_500_21_21"
            dataset.mkdir()
            destination = root / "baseline/air_t_ext_1_500_21_21/seed_7/paper"
            training = destination / "training"
            checkpoint = destination / "checkpoints/best.pt"
            final_checkpoint = destination / "checkpoints/final.pt"
            training.mkdir(parents=True)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"preserve-checkpoint")
            final_checkpoint.write_bytes(b"preserve-checkpoint")
            summary = {
                "best_checkpoint": str(checkpoint.resolve()),
                "final_checkpoint": str(final_checkpoint.resolve()),
                "completed_epochs": 2,
                "stop_reason": "max_epochs",
                "hmonet_mapping_mode": "rational_affine",
            }
            summary_path = training / "training_summary.json"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            (destination / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "training_fingerprint": "training-sha256",
                        "training_summary": str(summary_path.resolve()),
                    }
                ),
                encoding="utf-8",
            )
            args = self.args(root, "paper")
            args.ablation = "baseline"
            args.dataset = [str(dataset)]
            args.train_only = False
            args.evaluate_only = True
            args.force = True

            def fake_evaluate(args, dataset, summary, evaluation_root):
                output = evaluation_root / "case" / "51x51"
                output.mkdir(parents=True)
                (output / "results.json").write_text(
                    json.dumps({"value": 0.5, "grid_shape": [51, 51]}),
                    encoding="utf-8",
                )
                return ["fake-evaluate"]

            with patch(
                "scripts.experiments.run_ablation_2d.effective_training_identity",
                return_value=("training-sha256", {}),
            ), patch(
                "scripts.experiments.run_ablation_2d.effective_evaluation_identity",
                return_value=("evaluation-sha256", {}),
            ), patch(
                "scripts.experiments.run_ablation_2d.evaluate_one",
                side_effect=fake_evaluate,
            ), patch(
                "scripts.experiments.run_ablation_2d.train_one"
            ) as train, patch(
                "scripts.experiments.run_ablation_2d.aggregate_experiment"
            ):
                execute(
                    args,
                    {"datasets": [], "seeds": [7]},
                    [Variant("baseline", "baseline", ())],
                )

            train.assert_not_called()
            assert (checkpoint.read_bytes()) == (b"preserve-checkpoint")
            result = (
                evaluation_result_root(
                    root / "baseline" / dataset.name,
                    "baseline",
                    7,
                    "paper",
                    "51x51",
                    0.5,
                )
                / "results.json"
            )
            assert result.is_file()

    def test_existing_baseline_training_is_not_deleted_without_force(self):
        with TemporaryDirectory(dir=TEST_TEMP_ROOT) as temporary:
            root = Path(temporary)
            dataset = root / "air_t_ext_1_500_21_21"
            dataset.mkdir()
            destination = root / "baseline/air_t_ext_1_500_21_21/seed_7/paper"
            destination.mkdir(parents=True)
            sentinel = destination / "keep.pt"
            sentinel.write_bytes(b"preserve")
            args = self.args(root, "paper")
            args.ablation = "baseline"
            args.dataset = [str(dataset)]

            with patch(
                "scripts.experiments.run_ablation_2d.effective_training_identity",
                return_value=("requested-fingerprint", {}),
            ), patch(
                "scripts.experiments.run_ablation_2d.find_reusable_training",
                return_value=None,
            ), patch(
                "scripts.experiments.run_ablation_2d.train_one"
            ) as train:
                with pytest.raises(FileExistsError):
                    execute(
                        args,
                        {"datasets": [], "seeds": [7]},
                        [Variant("baseline", "baseline", ())],
                    )

            train.assert_not_called()
            assert (sentinel.read_bytes()) == (b"preserve")

    @pytest.mark.parametrize("complete", [False, True])
    def test_baseline_restarts_interrupted_run_but_protects_completed_run(self, tmp_path, complete):
        root = tmp_path / "ex11"
        dataset = tmp_path / "scc_ext_1_500_41_41"
        dataset.mkdir()
        destination = root / "baseline" / dataset.name / "seed_7/v1"
        old_checkpoint = destination / "checkpoints/best.pt"
        old_checkpoint.parent.mkdir(parents=True)
        old_checkpoint.write_bytes(b"interrupted checkpoint")
        if complete:
            (destination / "training_completed.json").write_text("{}", encoding="utf-8")
        args = self.args(root, "v1")
        args.ablation = "baseline"
        args.dataset = [str(dataset)]
        args.defer_finalization = True
        config = {"seeds": [7]}
        variants = [Variant("baseline", "baseline", ())]

        with patch(
            "scripts.experiments.run_ablation_2d.effective_training_identity",
            return_value=("requested-fingerprint", {}),
        ), patch(
            "scripts.experiments.run_ablation_2d.train_one", side_effect=self.fake_train
        ) as train:
            if complete:
                with pytest.raises(FileExistsError, match="Baseline content is protected"):
                    execute(args, config, variants)
                train.assert_not_called()
                assert old_checkpoint.read_bytes() == b"interrupted checkpoint"
            else:
                assert execute(args, config, variants) == [destination]
                assert execute(args, config, variants) == [destination]
                train.assert_called_once()
                archived, = (tmp_path / ".interrupted").rglob("best.pt")
                assert archived.read_bytes() == b"interrupted checkpoint"
                assert old_checkpoint.read_bytes() == b"checkpoint"

    def test_completed_evaluation_is_found_by_fingerprint(self):
        with TemporaryDirectory(dir=TEST_TEMP_ROOT) as temporary:
            root = Path(temporary)
            result = root / "evaluation/case/51x51/results.json"
            result.parent.mkdir(parents=True)
            result.write_text("{}", encoding="utf-8")
            run = root / "coons_residual/dataset/coons/seed_7/paper"
            run.mkdir(parents=True)
            manifest = {
                "status": "completed",
                "evaluation_fingerprint": "evaluation-sha256",
                "evaluation_result_files": [str(result)],
            }
            manifest_path = run / "run_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            reusable = find_reusable_evaluation(root, "evaluation-sha256")

            assert (reusable) is not None
            assert (reusable["manifest_path"]) == (manifest_path)
            assert (reusable["result_files"]) == ([result])

    def test_incomplete_or_missing_evaluation_is_not_reused(self):
        with TemporaryDirectory(dir=TEST_TEMP_ROOT) as temporary:
            root = Path(temporary)
            run = root / "coons_residual/dataset/coons/seed_7/paper"
            run.mkdir(parents=True)
            (run / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "status": "running",
                        "evaluation_fingerprint": "evaluation-sha256",
                        "evaluation_result_files": [str(root / "missing.json")],
                    }
                ),
                encoding="utf-8",
            )

            assert (find_reusable_evaluation(root, "evaluation-sha256")) is None


def _record(root: Path, *, status="completed"):
    return {
        "task": "e1__sample__e1_1__seed_7",
        "status": status,
        "metadata": {
            "dataset": "sample",
            "ablation": "ex1",
            "experiment": "e1_1",
            "seed": 7,
            "manifest_path": str(root / "run_manifest.json"),
            "failure_path": str(root / "failure.json"),
            "train_requested": True,
            "evaluation_requested": True,
        },
    }


def test_completed_ablation_process_reports_training_and_all_evaluations(tmp_path):
    (tmp_path / "run_manifest.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "training_summary": "training/training_summary.json",
                "training_reused": True,
                "evaluations": {
                    "101x101": {"status": "completed", "reused": True},
                    "201x201": {"status": "completed", "reused": True},
                },
            }
        ),
        encoding="utf-8",
    )
    row = ablation_process_status(_record(tmp_path))
    assert row["status"] == "completed"
    assert row["training"] == "reused"
    assert row["evaluation"] == "reused"


def test_failed_evaluation_keeps_completed_training_and_failure_reason(tmp_path):
    (tmp_path / "run_manifest.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "training_summary": "training/training_summary.json",
                "evaluations": {"101x101": {"status": "completed"}},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "failure.json").write_text(
        json.dumps({"error": "RuntimeError: evaluator failed"}), encoding="utf-8"
    )
    row = ablation_process_status(_record(tmp_path, status="failed"))
    assert row["training"] == "completed"
    assert row["evaluation"] == "failed (1/1 grids completed)"
    assert row["error"] == "RuntimeError: evaluator failed"


def test_current_failure_marker_overrides_a_preserved_old_completed_manifest(tmp_path):
    (tmp_path / "run_manifest.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "training_summary": "training/training_summary.json",
                "evaluations": {"101x101": {"status": "completed"}},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "failure.json").write_text(
        json.dumps({"error": "FileNotFoundError: fresh evaluation failed"}),
        encoding="utf-8",
    )
    row = ablation_process_status(_record(tmp_path))
    assert row["status"] == "failed"
    assert row["training"] == "completed"
    assert row["evaluation"].startswith("failed")


def test_dry_run_never_reports_old_manifest_as_an_executed_task(tmp_path):
    (tmp_path / "run_manifest.json").write_text(
        json.dumps({"status": "completed", "training_summary": "old.json"}),
        encoding="utf-8",
    )
    row = ablation_process_status(_record(tmp_path, status="dry_run"))
    assert row["training"] == "dry_run"
    assert row["evaluation"] == "dry_run"
