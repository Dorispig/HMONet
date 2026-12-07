"""Output namespace and compatibility rules for formal HMONet runs."""

from pathlib import Path
import re

from src.models.mapping_modes import normalize_mapping_mode


_WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{device}{number}" for device in ("COM", "LPT") for number in range(1, 10)
}
_SHARED_CASE_FOLDERS = {
    "hmonet", "meshonet", "pi-meshonet", "resmetamesh", "qg-hmonet",
    "tfi", "pde", "comparisons", "summary_comparisons", "plots", "history",
}


def validate_run_tag(value):
    tag = str(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", tag) or tag.endswith("."):
        raise ValueError("A run tag must start with a letter or digit and use only letters, digits, dots, underscores or hyphens.")
    if tag.split(".", 1)[0].upper() in _WINDOWS_DEVICES:
        raise ValueError(f"Reserved run tag: {tag}")
    if tag.casefold() in _SHARED_CASE_FOLDERS or tag.lower().endswith((".json", ".csv", ".npz", ".npy")):
        raise ValueError(f"Run tag conflicts with formal result names: {tag}")
    return tag


def compact_training_timestamp(run_id):
    """Keep timestamps and same-minute collision numbers readable."""
    match = re.fullmatch(r"(\d{8})_(\d{4})(?:_(\d+))?", run_id)
    if match is None:
        return run_id
    date, minute, sequence = match.groups()
    return date + minute + (f"-{sequence}" if sequence else "")


def legacy_training_timestamp(run_id):
    match = re.fullmatch(r"(\d{8})(\d{4})(?:-(\d+))?", run_id)
    if match is None:
        return run_id
    date, minute, sequence = match.groups()
    return f"{date}_{minute}" + (f"_{sequence}" if sequence else "")


def legacy_hmonet_run(directory):
    if not re.fullmatch(r"\d{8}_\d{4}(?:_\d+)?", directory.name):
        return False
    parent = directory.parent.name.lower()
    if parent in {"rap", "cr"}:
        return True
    try:
        normalize_mapping_mode(parent)
    except ValueError:
        return False
    return True


def matches_hmonet_tag(directory, tag):
    return directory.parent.name == tag or (tag == "v1" and legacy_hmonet_run(directory))



def formal_hmonet_artifact(case, relative, run_tag=None):
    """Resolve formal artifacts across the current and previous archive layouts."""
    relative = Path(relative)
    selected_tag = validate_run_tag(run_tag or "v1")
    tagged = case / selected_tag / relative
    if relative.parts[0] in {"HMONet", "comparisons"}:
        category, *suffix = relative.parts
        current = (case / category / selected_tag).joinpath(*suffix)
        if current.exists():
            return current
        if run_tag is None:
            # Plot readers sometimes receive the tagged comparison case instead
            # of the untagged parameter directory.
            sibling = (case.parent / category / case.name).joinpath(*suffix)
            if sibling.exists():
                return sibling
        if tagged.exists():
            return tagged
        legacy = case / relative
        return legacy if selected_tag == "v1" and legacy.exists() else current
    return case / relative if selected_tag == "v1" and not tagged.exists() else tagged


def formal_checkpoint_tag(path, project_root):
    """Identify tagged and legacy checkpoints in the formal HMONet archive."""
    if not path.is_relative_to(project_root):
        return None
    parts = path.relative_to(project_root).parts
    if len(parts) not in (8, 9) or parts[:2] != ("outputs", "checkpoints"):
        return None
    if parts[2] not in ("2D", "3D") or parts[4].casefold() != "hmonet":
        return None
    if len(parts) == 9:
        return parts[6]
    return "v1" if legacy_hmonet_run(path.parent) else None
