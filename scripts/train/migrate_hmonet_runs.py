"""Populate the tagged formal layout from existing HMONet artifacts."""

import argparse
from datetime import datetime, timedelta, timezone
import filecmp
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, BadZipFile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.hmonet_runs import (
    compact_training_timestamp, legacy_hmonet_run, legacy_training_timestamp,
)
from src.utils.paths import portable_project_path


def copy_missing(source, target):
    if source.is_dir():
        for child in source.iterdir():
            copy_missing(child, target / child.name)
    elif source.is_file() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, prefix=".copy-", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            shutil.copy2(source, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def update_case_record(path, case, tag):
    if not path.is_file():
        return
    record = json.loads(path.read_text(encoding="utf-8-sig"))

    def update(item):
        if not isinstance(item, dict) or item.get("hmonet_run_tag"):
            return False
        if "HMONet" not in (item.get("requested_methods") or item.get("method_order", [])):
            return False
        comparison = item.get("comparison_directory")
        if comparison:
            relative = str(comparison).replace(chr(92), "/").partition("/comparisons/")[2]
            if relative and (case / tag / "comparisons" / relative).is_dir():
                item["comparison_directory"] = portable_project_path(case / tag / "comparisons" / relative)
        item["hmonet_run_tag"] = tag
        return True

    records = record if isinstance(record, list) else [record]
    modified = [update(item) for item in records]
    if any(modified):
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def move_or_remove_verified_copy(source, target, root):
    """Rename a run in the output tree, or discard a byte-identical duplicate."""
    root = root.resolve(strict=True)
    source = source.resolve(strict=True)
    target = target.resolve()
    if not source.is_relative_to(root) or not target.is_relative_to(root):
        raise ValueError(f"Unsafe run migration from {source} to {target}")
    if source == root or target == root or source == target:
        raise ValueError(f"Invalid run migration from {source} to {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        source.rename(target)
        return 0
    files = [item for item in source.rglob("*") if item.is_file()]
    for item in files:
        destination = target / item.relative_to(source)
        if not destination.is_file() or not filecmp.cmp(item, destination, shallow=False):
            raise FileExistsError(f"Conflicting run content; source preserved: {item}")
    released_bytes = sum(item.stat().st_size for item in files)
    shutil.rmtree(source)
    return released_bytes


def update_training_summary(run, dimension, dataset, mapping, tag):
    root = ROOT / f"outputs/checkpoints/{dimension}/{dataset}/HMONet/{mapping}/{tag}"
    old_id = legacy_training_timestamp(run.name)
    candidates = [root / run.name, root / old_id]
    if tag == "v1":
        candidates.append(root.parent / old_id)
    weights = next(
        (folder for folder in candidates
         if (folder / "best.pt").is_file() and (folder / "final.pt").is_file()),
        None,
    )
    archive = run / "training_summary.json"
    if not archive.is_file():
        return
    original = archive.read_text(encoding="utf-8-sig")
    summary = json.loads(original)
    summary.update(
        hmonet_run_tag=tag, run_id=run.name,
        training_output_dir=portable_project_path(run),
        config_json=portable_project_path(run / "config.json"),
    )
    local_events = run / "tensorboard"
    mirror = ROOT / f"outputs/tensorboard/{dimension}/{dataset}/hmonet/{mapping}/{tag}" / run.name
    hint = str(summary.get("tensorboard_log_dir") or "").replace(chr(92), "/")
    candidates = (local_events, mirror) if "/training/" in "/" + hint else (mirror, local_events)
    for events in candidates:
        if any(events.glob("events.out.tfevents.*")):
            summary["tensorboard_log_dir"] = portable_project_path(events)
            break
    if weights is not None:
        summary.update(
            best_checkpoint=portable_project_path(weights / "best.pt"),
            final_checkpoint=portable_project_path(weights / "final.pt"),
            config_yaml=portable_project_path(weights / "config.yaml"),
        )
    updated = json.dumps(summary, ensure_ascii=False, indent=2)
    if updated != original:
        archive.write_text(updated, encoding="utf-8")


def migrate_training_layout(dimension):
    for kind in ("training", "tensorboard"):
        root = ROOT / f"outputs/{kind}/{dimension}"
        changed = released = 0
        for dataset in sorted(root.glob("*")):
            for mapping in sorted((dataset / "hmonet").glob("*")):
                if not mapping.is_dir():
                    continue
                # Move existing tagged timestamps first, then verify older copies.
                for tag in sorted(mapping.iterdir()):
                    if not tag.is_dir() or legacy_hmonet_run(tag):
                        continue
                    for source in sorted(tag.iterdir()):
                        compact = compact_training_timestamp(source.name)
                        if source.is_dir() and compact != source.name:
                            released += move_or_remove_verified_copy(source, tag / compact, root)
                            changed += 1
                for source in sorted(mapping.iterdir()):
                    if source.is_dir() and legacy_hmonet_run(source):
                        target = mapping / "v1" / compact_training_timestamp(source.name)
                        released += move_or_remove_verified_copy(source, target, root)
                        changed += 1
                if kind == "training":
                    for tag in sorted(mapping.iterdir()):
                        if not tag.is_dir():
                            continue
                        for run in sorted(tag.iterdir()):
                            if run.is_dir():
                                update_training_summary(run, dimension, dataset.name, mapping.name, tag.name)
        print(f"{root.relative_to(ROOT)}: {changed} directories migrated; {released:,} duplicate bytes released", flush=True)


def empty_parents(path, stop):
    while path != stop and path.is_dir() and not any(path.iterdir()):
        path.rmdir()
        path = path.parent


def normalized_case_record(record):
    if isinstance(record, dict):
        ignored = {"comparison_directory", "hmonet_run_tag"}
        return {key: normalized_case_record(value) for key, value in record.items() if key not in ignored}
    if isinstance(record, list):
        return [normalized_case_record(item) for item in record]
    return record


def equivalent(source, target):
    if filecmp.cmp(source, target, shallow=False):
        return True
    if source.name != "evaluation_result.json":
        return False
    try:
        return normalized_case_record(json.loads(source.read_text(encoding="utf-8-sig"))) == normalized_case_record(
            json.loads(target.read_text(encoding="utf-8-sig"))
        )
    except (OSError, ValueError):
        return False


def transfer_archive(source, target, root, history, counts):
    """Move unique files and free duplicate bytes, preserving conflicting revisions."""
    if not source.exists():
        return
    source = source.resolve(strict=True)
    target = target.resolve()
    history = history.resolve()
    if any(path == root or not path.is_relative_to(root) for path in (source, target, history)):
        raise ValueError(f"Unsafe archive migration: {source} -> {target}")
    if source == target or target.is_relative_to(source):
        raise ValueError(f"Invalid archive migration: {source} -> {target}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        counts["moved"] += 1
    elif source.is_dir() and target.is_dir():
        for child in sorted(source.iterdir()):
            transfer_archive(child, target / child.name, root, history / child.name, counts)
        source.rmdir()
    elif source.is_file() and target.is_file() and equivalent(source, target):
        counts["duplicate_bytes"] += source.stat().st_size
        source.unlink()
        counts["duplicates"] += 1
    else:
        alternate = history
        index = 1
        while alternate.exists():
            if source.is_file() and alternate.is_file() and equivalent(source, alternate):
                counts["duplicate_bytes"] += source.stat().st_size
                source.unlink()
                counts["duplicates"] += 1
                return
            index += 1
            alternate = history.with_name(f"{history.stem}-{index}{history.suffix}")
        alternate.parent.mkdir(parents=True, exist_ok=True)
        source.rename(alternate)
        counts["conflicts"] += 1


def contains_hmonet(record):
    return "HMONet" in (record.get("requested_methods") or record.get("method_order") or ())


def hmonet_joint(group):
    record = group / "evaluation_result.json"
    if record.is_file():
        return contains_hmonet(json.loads(record.read_text(encoding="utf-8-sig")))
    # Some legacy figure groups have no saved per-comparison record.
    return group.parent.parent.parent.name == "comparisons" and "H" in group.name.split("_")


def contains_hmonet_mesh(bundle):
    try:
        with ZipFile(bundle) as archive:
            return "HMONet.npy" in archive.namelist()
    except (OSError, BadZipFile):
        return False


def print_counts(root, counts):
    print(f"{root.relative_to(ROOT)}: {counts['moved']} archives moved, "
          f"{counts['duplicates']} verified duplicates removed, "
          f"{counts['duplicate_bytes']:,} bytes released, "
          f"{counts['conflicts']} distinct revisions preserved", flush=True)


def remove_duplicate_checkpoint_csv(dimension):
    """Keep the training CSV with its logs and the JSON with its checkpoints."""
    key = f"{dimension}D"
    root = (ROOT / f"outputs/checkpoints/{key}").resolve()
    training = ROOT / f"outputs/training/{key}"
    count = released = 0
    for path in root.rglob("training_summary.csv"):
        parts = path.relative_to(root).parts
        if len(parts) < 4:
            continue
        dataset, model, *relative = parts
        if model in ("HMONet", "MeshONet"):
            model = model.lower()
        current = training / dataset / model / Path(*relative)
        compact = current.parent.with_name(compact_training_timestamp(current.parent.name)) / path.name
        if not any(other.is_file() and filecmp.cmp(path, other, shallow=False)
                   for other in (current, compact)):
            continue
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError(f"Unsafe duplicate CSV cleanup: {path}")
        size = resolved.stat().st_size
        resolved.unlink()
        count += 1
        released += size
    print(f"outputs/checkpoints/{key}: {count} duplicated training CSVs removed, "
          f"{released:,} bytes released", flush=True)


def migrate_v1(dimension):
    """Consolidate legacy formal HMONet artefacts into v1."""
    from collections import Counter

    key = f"{dimension}D"
    checkpoints = (ROOT / f"outputs/checkpoints/{key}").resolve()
    counts = Counter()
    for source in sorted(checkpoints.glob("*/HMONet/*/*")):
        if source.is_dir() and legacy_hmonet_run(source):
            target = source.parent / "v1" / source.name
            transfer_archive(source, target, checkpoints, target.parent / "history" / source.name, counts)
    print_counts(checkpoints, counts)

    configs = (ROOT / f"configs/{key}").resolve()
    counts = Counter()
    for source in sorted(configs.glob("*/HMONet/*/*")):
        if source.is_dir() and legacy_hmonet_run(source):
            target = source.parent / "v1" / source.name
            transfer_archive(source, target, configs, target.parent / "history" / source.name, counts)
    print_counts(configs, counts)
    migrate_training_layout(key)
    training = (ROOT / f"outputs/training/{key}").resolve()
    counts = Counter()
    for comparison in training.glob("*/comparison"):
        for source in sorted(comparison.iterdir()):
            if source.is_file():
                transfer_archive(source, comparison / "v1" / source.name, training,
                                 comparison / "v1/history" / source.name, counts)
    print_counts(training, counts)

    results = (ROOT / f"outputs/results/{key}").resolve()
    counts = Counter()
    for leaf in sorted(results.glob("*/*x*/*")):
        if not leaf.is_dir():
            continue
        target = leaf / "v1"
        comparisons = leaf / "comparisons"
        groups = [group for group in comparisons.glob("*/*/*") if group.is_dir() and hmonet_joint(group)]
        if (leaf / "HMONet").is_dir() or groups:
            for source in leaf.iterdir():
                if source.is_file():
                    copy_missing(source, target / source.name)

        def archive(source):
            relative = source.relative_to(leaf)
            transfer_archive(source, target / relative, results, target / "history/legacy" / relative, counts)

        for source in (leaf / "HMONet", leaf / ".cache/HMONet", leaf / "summary_comparisons"):
            archive(source)
        for group in groups:
            relative = group.relative_to(leaf)
            archive(group)
            update_case_record(target / relative / "evaluation_result.json", leaf, "v1")
            empty_parents(group.parent, leaf)
        for name in ("results.json", "evaluation_parameters.json", "evaluation_summary.json"):
            update_case_record(target / name, leaf, "v1")
        for name in ("generated_meshes.npz", "generated_raw_model_meshes.npz"):
            bundle = leaf / name
            if contains_hmonet_mesh(bundle):
                archive(bundle)
        empty_parents(leaf / ".cache", leaf)
    print_counts(results, counts)


def import_e1(seed):
    """Copy completed ex11 2-D geometry-only training without touching original weights."""
    archive = ROOT / "experiments/ex11/2D/e1_geometry_only"
    for source in sorted(archive.glob(f"*/seed_{seed}/v1")):
        if not all((source / "checkpoints" / filename).is_file() for filename in ("best.pt", "final.pt")):
            continue
        summary_path = source / "training/training_summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        config = json.loads((source / "training/config.json").read_text(encoding="utf-8-sig"))
        if config["model"]["hmonet"]["projection_coefficient_mode"] != "geometry_only":
            raise ValueError(f"Expected geometry_only settings at {source}")
        dataset = source.parents[1].name
        stamp = re.search(r"tfevents[.]([0-9]+)", " ".join(p.name for p in (source / "tensorboard").glob("*")))
        prior_imports = sorted((ROOT / f"outputs/training/2D/{dataset}/hmonet/CCAP/v2").glob("*/imported_ex11.json"))
        prior_run = next((
            path.parent.name for path in prior_imports
            if json.loads(path.read_text(encoding="utf-8")).get("source") == source.relative_to(ROOT).as_posix()
        ), None)
        timestamp = int(stamp[1]) if stamp else summary_path.stat().st_mtime
        run = prior_run or datetime.fromtimestamp(timestamp, timezone(timedelta(hours=8))).strftime("%Y%m%d%H%M")
        run = compact_training_timestamp(run)
        storage_id = legacy_training_timestamp(run)
        training = ROOT / f"outputs/training/2D/{dataset}/hmonet/CCAP/v2/{run}"
        weights_root = ROOT / f"outputs/checkpoints/2D/{dataset}/HMONet/CCAP/v2"
        weights = weights_root / (storage_id if (weights_root / storage_id / "best.pt").is_file() else run)
        events = ROOT / f"outputs/tensorboard/2D/{dataset}/hmonet/CCAP/v2/{run}"
        config_root = ROOT / f"configs/2D/{dataset}/HMONet/CCAP/v2"
        config_dir = config_root / (storage_id if (config_root / storage_id).is_dir() else run)
        for old, new in (("training", training), ("checkpoints", weights),
                         ("tensorboard", events), ("effective_config", config_dir)):
            copy_missing(source / old, new)
        # Serialized checkpoints stay byte-identical. Update portable sidecar pointers.
        receipt = training / "imported_ex11.json"
        if not receipt.is_file() or json.loads(receipt.read_text(encoding="utf-8")).get("metadata_version", 0) < 2:
            import yaml

            config["datasets"]["extrapolation"] = f"data/raw/2D/{dataset}"
            summary.update(
                run_id=run, hmonet_run_tag="v2",
                training_output_dir=portable_project_path(training),
                best_checkpoint=portable_project_path(weights / "best.pt"),
                final_checkpoint=portable_project_path(weights / "final.pt"),
                config_json=portable_project_path(training / "config.json"),
                config_yaml=portable_project_path(weights / "config.yaml"),
            )
            for snapshot in (weights / "config.yaml", config_dir / "train.yaml"):
                if snapshot.is_file():
                    settings = yaml.safe_load(snapshot.read_text(encoding="utf-8-sig"))
                    if isinstance(settings.get("datasets"), dict):
                        settings["datasets"]["extrapolation"] = config["datasets"]["extrapolation"]
                        snapshot.write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True), encoding="utf-8")
            for directory in (training, weights):
                for name, data in (("training_summary.json", summary), ("config.json", config)):
                    (directory / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            receipt.write_text(
                json.dumps({"metadata_version": 2, "source": source.relative_to(ROOT).as_posix(), "seed": seed, "run_tag": "v2"}, indent=2),
                encoding="utf-8",
            )
        print(f"Imported {dataset}: {weights.relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", nargs="+", type=int, choices=(2, 3), default=(2, 3))
    parser.add_argument("--import-ex11-e1", action="store_true")
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args()
    for dimension in args.dimension:
        migrate_v1(dimension)
    cleanup_dimensions = set(args.dimension)
    if args.import_ex11_e1:
        import_e1(args.seed)
        cleanup_dimensions.add(2)
    for dimension in sorted(cleanup_dimensions):
        remove_duplicate_checkpoint_csv(dimension)


if __name__ == "__main__":
    main()
