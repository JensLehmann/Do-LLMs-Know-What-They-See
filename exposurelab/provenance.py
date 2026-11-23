"""Source and environment records without credential or ambient-environment dumps."""

from importlib import metadata
from pathlib import Path
import platform

from .io import digest, file_digest


def source_snapshot() -> dict:
    root = Path(__file__).resolve().parent.parent
    paths = sorted((root / "exposurelab").glob("*.py"))
    paths += sorted((root / "configs").glob("*.json"))
    for name in ("requirements-gpu.txt", "pyproject.toml"):
        if (root / name).is_file():
            paths.append(root / name)
    files = {str(path.relative_to(root)): file_digest(path) for path in paths}
    return {"schema": 1, "files": files, "sha256": digest(files)}


def environment_record() -> dict:
    packages = {}
    for name in ("torch", "transformers", "huggingface-hub", "safetensors", "numpy",
                 "scipy", "scikit-learn", "datasets", "tokenizers", "pyarrow"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}
