"""Register the archived formal 2-D AIR run as the ex6 v1_1 baseline."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments import run_ablation_2d as ab
from src.engine.state import _matches_saved_settings
from src.engine.training_comparison import completed_training_runs
from src.evaluation.artifacts import file_digest, read_json
from src.utils.hmonet_runs import formal_hmonet_artifact, matches_hmonet_tag
from src.utils.paths import portable_project_path, resolve_project_path


def checked_training(dataset, seed, checkpoint_hash, identity):
    archive = ROOT / "outputs/training/2D" / dataset.name
    for directory, summary in completed_training_runs(archive, "hmonet"):
        if summary.get("seed") != seed or not matches_hmonet_tag(directory, "v1"):
            continue
        if not ab._completed_training_summary(summary):
            continue
        checkpoint = resolve_project_path(summary["best_checkpoint"])
        if file_digest(checkpoint) != checkpoint_hash:
            continue
        recorded = ab._load_yaml_mapping(checkpoint.parent / "config.yaml")
        if resolve_project_path(recorded["datasets"]["extrapolation"]) != dataset:
            raise ValueError(f"Archived checkpoint used a different training dataset: {checkpoint}")
        saved = ab._normalize_training_snapshot(recorded, dataset)
        # Older v1 archives omit this explicit key. The model constructor defaults to full.
        saved["model"]["hmonet"].setdefault("projection_coefficient_mode", "full")
        expected = identity["effective_training_config"]
        if not _matches_saved_settings(expected, saved):
            raise ValueError(f"Formal v1 training settings are incompatible with ex6 v1_1: {checkpoint}")
        return directory / "training_summary.json", summary
    raise FileNotFoundError("No completed formal AIR v1 checkpoint matches the six archived evaluations.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    cli = parser.parse_args()
    suite = ROOT / "experiments/ex6"
    tag = "v1_1"
    config = ab._load_yaml_mapping(suite / "configs/v1_1.yaml")
    dataset = ab.resolve_dataset(config["datasets"][0])
    seed = config["seeds"][0]
    args = SimpleNamespace(
        baseline_config=suite / "baseline/experiment.yaml",
        evaluate_config=ROOT / "configs/2D/evaluate.yaml",
        evaluation_grid_shapes=None,
    )
    ab.apply_training_profile(args, config)
    ab.apply_suite_evaluation_grid_defaults(args, config)
    evaluation_config = ab._load_yaml_mapping(args.evaluate_config)
    args.evaluation_values = evaluation_config["cases"][dataset.name]["values"]
    shapes = ab.evaluation_grid_shapes(args)
    fingerprint, identity = ab.effective_training_identity(
        args, dataset, ab.Variant("baseline", "baseline", ()), seed,
    )
    destination = ab.baseline_directory(suite, dataset.name, seed, tag)
    archive = ROOT / "outputs/results/2D" / dataset.name
    records = {}
    hashes = set()
    for shape in shapes:
        grid = ab.grid_shape_name(shape)
        records[grid] = []
        for value in args.evaluation_values:
            case = archive / grid / f"{value:g}"
            source = formal_hmonet_artifact(case, "results.json", "v1")
            record = read_json(source, {})
            source_identity = record.get("evaluation_identity", {})
            eval_settings = source_identity.get("evaluation", {})
            if (
                (record.get("case"), record.get("grid_shape"), record.get("value"))
                != (dataset.name, list(shape), value)
                or record.get("generation_only")
                or record.get("boundary_projection", {}).get("HMONet") != "none"
                or any(eval_settings.get(key) != evaluation_config["evaluation"][key]
                       for key in ("winslow_max_iter", "winslow_tolerance", "require_pde_convergence"))
            ):
                raise ValueError(f"Incompatible formal evaluation: {source}")
            hashes.add(source_identity["checkpoint_sha256"]["HMONet"])
            raw = formal_hmonet_artifact(case, "HMONet/CCAP/raw/mesh.npy", "v1")
            coords = np.load(raw, allow_pickle=False).astype(np.float64).reshape(*shape, 2)
            pde = np.load(case / "PDE/mesh.npy", allow_pickle=False).astype(np.float64).reshape(*shape, 2)
            error = float(np.mean((coords[1:-1, 1:-1] - pde[1:-1, 1:-1]) ** 2))
            if not np.isfinite(error):
                raise ValueError(f"Nonfinite mesh coordinates: {raw}")
            record.setdefault("interior_mse_vs_pde", {})["HMONet"] = error
            record["imported_formal_result"] = portable_project_path(source)
            records[grid].append(record)
    if len(hashes) != 1:
        raise ValueError("The archived formal cases must use one shared HMONet checkpoint.")
    source_summary, summary = checked_training(dataset, seed, next(iter(hashes)), identity)
    print(f"Reuse {summary['best_checkpoint']} and {sum(map(len, records.values()))} formal cases.")
    if cli.dry_run:
        return
    manifest_path = destination / "run_manifest.json"
    existing = read_json(manifest_path, {}) if manifest_path.is_file() else {}
    if existing and (
        existing.get("training_fingerprint") != fingerprint
        or existing.get("training_summary") != portable_project_path(source_summary)
    ):
        raise FileExistsError(f"A different baseline is already registered: {manifest_path}")
    if not existing and destination.exists() and any(
        (destination / directory).exists() for directory in ("training", "checkpoints")
    ):
        raise FileExistsError(f"A local baseline training already exists: {destination}")

    result_root = ab.evaluation_experiment_root(
        suite / "baseline" / dataset.name, "baseline", seed, tag,
    )
    evaluations = {}
    for grid, group in records.items():
        grid_args = ab.single_grid_evaluation_args(args, grid)
        eval_hash, eval_identity = ab.effective_evaluation_identity(grid_args, dataset, summary, fingerprint)
        identity_path = destination / "evaluation_identities" / f"{grid}.json"
        ab.write_json(identity_path, eval_identity)
        result_files = []
        for record in group:
            result = result_root / grid / f"{record['value']:g}" / "results.json"
            previous = read_json(result, {}) if result.is_file() else {}
            if previous and previous.get("imported_formal_result") != record["imported_formal_result"]:
                raise FileExistsError(f"A different baseline evaluation already exists: {result}")
            ab.write_json(result, record)
            result_files.append(portable_project_path(result))
        evaluations[grid] = {
            "status": "completed", "grid_shape": grid, "checkpoint_stage": "best",
            "fingerprint": eval_hash, "identity_file": portable_project_path(identity_path),
            "result_files": result_files, "reused": True,
        }
    ab.write_json(destination / "training_identity.json", identity)
    ab.write_json(manifest_path, {
        "ablation": "baseline", "variant": "baseline", "variant_value": "baseline",
        "dataset": dataset.name, "seed": seed, "run_tag": tag, "status": "completed",
        "training_fingerprint": fingerprint, "training_reused": True,
        "training_summary": portable_project_path(source_summary),
        "best_checkpoint": summary["best_checkpoint"],
        "evaluation_directory": portable_project_path(result_root),
        "evaluations": evaluations,
    })
    print(f"Registered baseline under {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
