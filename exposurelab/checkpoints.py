"""Integrity and bounded retention for this experiment's local checkpoints."""

from pathlib import Path
import re
import shutil

from .io import file_digest, read_json


def model_files(path: Path) -> dict[str, str]:
    """Hash weights and loading configuration, excluding the enclosing manifest."""
    files = sorted(file for file in path.iterdir()
                   if file.is_file() and file.name != "experiment-provenance.json")
    if not any(file.suffix == ".safetensors" for file in files):
        raise ValueError("A completed model needs serialized safetensors weights.")
    if not any(file.name == "config.json" for file in files):
        raise ValueError("A completed model needs its loading configuration.")
    if any(file.is_symlink() for file in files):
        raise ValueError("Exported model files must be self-contained, not symlinks.")
    return {file.name: file_digest(file) for file in files}


def verify_model_files(path: Path, expected: dict[str, str]) -> None:
    if not expected or model_files(path) != expected:
        raise ValueError("Completed-model files differ from their recorded checksums.")


def prune_checkpoints(output: Path, keep: int = 2) -> list[str]:
    """Delete only older, complete checkpoint directories from this output's run."""
    if keep < 2:
        raise ValueError("Keep both the latest checkpoint and one preceding checkpoint.")
    latest = read_json(output / "latest.json")
    current = Path(latest["checkpoint"]).resolve()
    if current.parent != output.resolve():
        raise ValueError("Latest checkpoint is outside its training output.")
    config = read_json(current / "metadata.json")["training_config"]
    candidates = []
    for path in output.iterdir():
        if path.is_symlink() or not path.is_dir():
            continue
        if not re.fullmatch(r"step-\d{6,}-[0-9a-f]{8}", path.name):
            continue
        if not (path / "metadata.json").exists():
            continue
        metadata = read_json(path / "metadata.json")
        if metadata.get("training_config") == config:
            candidates.append(path)
    candidates.sort(key=lambda path: (int(path.name.split("-")[1]), path.stat().st_mtime_ns),
                    reverse=True)
    retained = {current}
    for path in candidates:
        if len(retained) >= keep:
            break
        retained.add(path.resolve())
    removed = []
    for path in candidates:
        if path.resolve() not in retained:
            shutil.rmtree(path)
            removed.append(path.name)
    return removed
