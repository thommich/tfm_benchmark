"""Ship the package to workers through S3 so no custom container image (or ECR push) is needed."""

from __future__ import annotations

import importlib.metadata
import io
import zipfile
from pathlib import Path


def runtime_requirements() -> list[str]:
    """Runtime dependencies of this package (no extras), from the installed metadata."""
    requires = importlib.metadata.requires("tabtune-baseline") or []
    return sorted(r.split(";")[0].strip() for r in requires if "extra ==" not in r)


def build_code_archive() -> bytes:
    """Zip of the tabtune_baseline package plus requirements.txt for the worker bootstrap."""
    root = Path(__file__).resolve().parent
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                archive.write(path, f"tabtune_baseline/{path.relative_to(root).as_posix()}")
        archive.writestr("requirements.txt", "\n".join(runtime_requirements()) + "\n")
    return buffer.getvalue()
