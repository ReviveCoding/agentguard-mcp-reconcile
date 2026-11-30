"""Small, dependency-light safety helpers for destructive run-directory resets.

This module intentionally imports only the standard library so the multi-seed orchestration
process can validate its output path before importing numerical libraries.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable
from pathlib import Path


def _source_project_root() -> Path | None:
    """Return the editable/source project root when this code is running from a repository.

    Installed wheels do not carry ``pyproject.toml`` beside the package, so the function returns
    ``None`` there. Callers can still pass extra protected roots explicitly.
    """

    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return None


def safe_reset_output_dir(
    path: str | Path,
    *,
    working_directory: str | Path | None = None,
    protected_roots: Iterable[str | Path] = (),
) -> Path:
    """Create an empty, dedicated artifact directory without risking source deletion.

    Rerunnable pipelines must reset a prior output directory. This guard refuses filesystem
    roots, home directories, the current working directory, the discovered source repository,
    caller-specified protected roots, and ancestors of all of them. It also rejects aggregate
    ``artifacts`` and ``runs`` directories and non-directory existing targets.
    """

    target = Path(path).expanduser().resolve()
    cwd = Path(working_directory or Path.cwd()).resolve()
    root = Path(target.anchor).resolve() if target.anchor else Path("/").resolve()
    protected = {root, Path.home().resolve(), cwd}
    source_root = _source_project_root()
    if source_root is not None:
        protected.add(source_root)
    protected.update(Path(item).expanduser().resolve() for item in protected_roots)

    if target in protected or any(root_path.is_relative_to(target) for root_path in protected):
        raise ValueError(
            "refusing to clear unsafe output path: "
            f"{target}. Choose a dedicated run directory under artifacts/runs/."
        )
    if len(target.parts) < 3 or target.name in {"artifacts", "runs"}:
        raise ValueError(
            "refusing to clear non-dedicated output path: "
            f"{target}. Choose a dedicated run directory under artifacts/runs/."
        )
    if target.exists() and not target.is_dir():
        raise ValueError(f"refusing to replace non-directory output path: {target}")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=False)
    return target
