"""Identify the checkout or exported commit used for a benchmark run."""

from pathlib import Path
import re
import subprocess


def source_identity(root):
    root = Path(root).resolve()
    if (root / ".git").exists():
        head = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=root, text=True).strip()
        status = subprocess.check_output(["git", "--no-optional-locks", "status", "--short"], cwd=root, text=True)
        return {"head": head, "source_kind": "checkout", "working_state": status}

    stamp = root / "REVISION"
    commit = stamp.read_text(encoding="ascii").strip() if stamp.is_file() else ""
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise ValueError("Cannot identify this source. Use a Git checkout or an extracted release ZIP with REVISION.")
    return {"head": commit, "source_kind": "archive", "working_state": None}
