"""Migrate existing local ex11 2-D results into the dimension-specific layout."""

from __future__ import annotations

import argparse
import filecmp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "experiments/ex11"
SECTIONS = (
    "baseline", "e1_geometry_only", "e2_location_only", "configs", "eval",
    "batch_runs", "queue_logs", "comparisons", "mesh_comparisons",
)
TEXT_SUFFIXES = {".json", ".yaml", ".yml", ".csv", ".md"}


def update_references(path, data):
    for separator in (b"/", b"\\", b"\\\\"):
        prefix = separator.join((b"experiments", b"ex11", b""))
        for section in SECTIONS:
            suffix = section.encode("ascii") + separator
            data = data.replace(prefix + suffix, prefix + b"2D" + separator + suffix)
    if path == Path("baseline/experiment.yaml"):
        data = data.replace(b"extends: ../../../configs/2D/train.yaml", b"extends: ../../../../configs/2D/train.yaml")
    return data


def check_location(path, root):
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Path escapes the ex11 suite or is a link: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = ROOT.resolve()
    destination = root / "2D"
    check_location(destination, root)
    moves, directories = [], []
    for section in SECTIONS:
        source = root / section
        if not source.exists():
            continue
        check_location(source, root)
        directories.append(source)
        for entry in source.rglob("*"):
            check_location(entry, root)
            if entry.is_dir():
                directories.append(entry)
                continue
            relative = entry.relative_to(root)
            target = destination / relative
            check_location(target, destination.resolve())
            duplicate = target.exists()
            if duplicate:
                identical = target.is_file() and (
                    filecmp.cmp(entry, target, shallow=False) if entry.suffix not in TEXT_SUFFIXES
                    else update_references(relative, entry.read_bytes())
                    == update_references(relative, target.read_bytes())
                )
                if not identical:
                    raise FileExistsError(f"Conflicting ex11 files: {entry} and {target}")
            moves.append((entry, target, duplicate))
    print(f"ex11 2D: {len(moves)} legacy files to migrate into {destination}")
    if args.dry_run:
        return
    for source, target, duplicate in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        if duplicate:
            source.unlink()
        else:
            source.rename(target)
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        if not any(directory.iterdir()):
            directory.rmdir()
    rewrites = 0
    for path in destination.rglob("*"):
        if path.suffix not in TEXT_SUFFIXES or not path.is_file():
            continue
        check_location(path, destination.resolve())
        data = path.read_bytes()
        updated = update_references(path.relative_to(destination), data)
        if updated != data:
            path.write_bytes(updated)
            rewrites += 1
    print(f"ex11 2D: updated path references in {rewrites} files")


if __name__ == "__main__":
    main()
