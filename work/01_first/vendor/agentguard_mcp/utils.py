from __future__ import annotations

import hashlib
import json
import os
import platform
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from .path_safety import safe_reset_output_dir

_THREAD_LIMITER: Any | None = None
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)

__all__ = ["safe_reset_output_dir"]


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_artifact_checksums(
    run_dir: str | Path,
    *,
    excluded_names: set[str] | None = None,
) -> dict[str, str]:
    """Hash final run artifacts while avoiding recursive/self-referential checksum files."""

    root = Path(run_dir).resolve()
    excluded = {"artifact_checksums.json", "final_evidence_checksums.json"}
    if excluded_names:
        excluded.update(excluded_names)
    checksums: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Artifact tree contains a symlink: {path}")
        if not path.is_file() or path.name in excluded:
            continue
        checksums[str(path.relative_to(root))] = file_sha256(path)
    return checksums


def verify_artifact_checksums(run_dir: str | Path, *, require_mcp: bool = True) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    manifest_path = root / "artifact_checksums.json"
    required = {
        "metrics.json",
        "candidate_comparison.csv",
        "slice_metrics.csv",
        "decision_scenarios.csv",
        "data_quality.json",
        "operational_metrics.json",
        "run_manifest.json",
        "project_creation_handoff.json",
        "artifact_checksums.json",
    }
    missing_required = sorted(name for name in required if not (root / name).is_file())
    if not manifest_path.is_file():
        return {
            "ok": False,
            "run_dir": str(root),
            "missing_required": missing_required,
            "missing_from_manifest": [],
            "mismatched": {},
            "checked": 0,
        }
    expected = read_json(manifest_path)
    missing_from_manifest: list[str] = []
    mismatched: dict[str, dict[str, str]] = {}
    for relative, digest in expected.items():
        candidate = root / relative
        if not candidate.is_file():
            missing_from_manifest.append(relative)
            continue
        observed = file_sha256(candidate)
        if observed != digest:
            mismatched[relative] = {"expected": digest, "observed": observed}
    mcp = (
        verify_mcp_evidence(root)
        if require_mcp
        else {
            "ok": True,
            "status": "NOT_REQUIRED_FOR_CHILD_RUN",
            "reason": "A top-level canonical run performs the transport validation once.",
        }
    )
    manifest_status_ok = False
    manifest_path_for_status = root / "run_manifest.json"
    if manifest_path_for_status.is_file():
        try:
            manifest = read_json(manifest_path_for_status)
            manifest_status_ok = bool(
                manifest.get("artifact_integrity", {}).get("status") == "VERIFIED"
                and (manifest.get("mcp_transport_validated") is True if require_mcp else True)
            )
        except (OSError, json.JSONDecodeError):
            manifest_status_ok = False
    return {
        "ok": not missing_required
        and not missing_from_manifest
        and not mismatched
        and mcp["ok"]
        and manifest_status_ok,
        "run_dir": str(root),
        "missing_required": missing_required,
        "missing_from_manifest": missing_from_manifest,
        "mismatched": mismatched,
        "checked": len(expected),
        "mcp_evidence": mcp,
        "run_manifest_status_ok": manifest_status_ok,
        "mcp_required": require_mcp,
    }


def _verify_checksum_manifest(
    root: Path,
    *,
    manifest_name: str,
    required: set[str],
) -> dict[str, Any]:
    manifest_path = root / manifest_name
    missing_required = sorted(name for name in required if not (root / name).is_file())
    if not manifest_path.is_file():
        return {
            "ok": False,
            "missing_required": missing_required,
            "missing_from_manifest": [],
            "mismatched": {},
            "checked": 0,
        }
    expected = read_json(manifest_path)
    missing_from_manifest: list[str] = []
    mismatched: dict[str, dict[str, str]] = {}
    for relative, digest in expected.items():
        candidate = root / relative
        if not candidate.is_file():
            missing_from_manifest.append(relative)
            continue
        observed = file_sha256(candidate)
        if observed != digest:
            mismatched[relative] = {"expected": digest, "observed": observed}
    return {
        "ok": not missing_required and not missing_from_manifest and not mismatched,
        "missing_required": missing_required,
        "missing_from_manifest": missing_from_manifest,
        "mismatched": mismatched,
        "checked": len(expected),
    }


def verify_improvement_artifacts(run_dir: str | Path) -> dict[str, Any]:
    """Verify aggregate multi-seed evidence and its one canonical MCP transport run."""

    root = Path(run_dir).resolve()
    required = {
        "candidate_comparison_by_seed.csv",
        "candidate_comparison_multiseed.csv",
        "multiseed_effects.csv",
        "improvement_release_decision.md",
        "improvement_manifest.json",
        "project_improvement_handoff.json",
        "mcp_integration.json",
        "mcp_evidence_provenance.json",
        "canonical_smoke_artifact_checksums.json",
        "canonical_smoke_run_manifest.json",
        "improvement_artifact_checksums.json",
    }
    checksum = _verify_checksum_manifest(
        root,
        manifest_name="improvement_artifact_checksums.json",
        required=required,
    )
    mcp = verify_mcp_evidence(root)
    provenance_path = root / "mcp_evidence_provenance.json"
    provenance: dict[str, Any]
    try:
        provenance = read_json(provenance_path)
        copied_digest = file_sha256(root / "mcp_integration.json")
        copied_checksums = root / "canonical_smoke_artifact_checksums.json"
        copied_manifest = root / "canonical_smoke_run_manifest.json"
        source_checksums = read_json(copied_checksums)
        source_manifest = read_json(copied_manifest)
        source_manifest_ok = bool(
            source_manifest.get("artifact_integrity", {}).get("status") == "VERIFIED"
            and source_manifest.get("mcp_transport_validated") is True
        )
        source_checksum_ok = bool(
            isinstance(source_checksums, dict)
            and source_checksums.get("mcp_integration.json") == copied_digest
            and provenance.get("source_artifact_checksums_sha256") == file_sha256(copied_checksums)
            and provenance.get("source_run_manifest_sha256") == file_sha256(copied_manifest)
        )
        provenance_ok = bool(
            provenance.get("source_path")
            and provenance.get("copied_path")
            and provenance.get("source_sha256") == copied_digest
            and isinstance(provenance.get("semantic_validation"), dict)
            and provenance["semantic_validation"].get("ok") is True
            and provenance.get("source_artifact_verification", {}).get("ok") is True
            and isinstance(provenance.get("source_run_source_fingerprint"), str)
            and bool(provenance.get("source_run_source_fingerprint"))
            and source_checksum_ok
            and source_manifest_ok
        )
    except (OSError, json.JSONDecodeError, TypeError):
        provenance = {"ok": False, "reason": "unreadable_or_incomplete_mcp_evidence_provenance"}
        provenance_ok = False
    seed_status: dict[str, Any] = {"ok": False, "reason": "improvement_manifest_missing"}
    manifest_path = root / "improvement_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path)
            seeds = manifest.get("seeds", [])
            source_runs = manifest.get("source_runs", [])
            child_verifications: list[dict[str, Any]] = []
            if isinstance(source_runs, list):
                for raw_path in source_runs:
                    candidate = Path(raw_path).resolve()
                    expected_parent = (root / "seeds").resolve()
                    if not candidate.is_relative_to(expected_parent):
                        child_verifications.append(
                            {
                                "run": str(candidate),
                                "ok": False,
                                "reason": "source_run_outside_improvement_seed_directory",
                            }
                        )
                        continue
                    child_verifications.append(
                        {
                            "run": str(candidate),
                            **verify_artifact_checksums(candidate, require_mcp=False),
                        }
                    )
            children_ok = bool(child_verifications) and all(
                item.get("ok") is True for item in child_verifications
            )
            child_source_fingerprints = {
                read_json(Path(raw_path).resolve() / "run_manifest.json").get("source_fingerprint")
                for raw_path in source_runs
                if (Path(raw_path).resolve() / "run_manifest.json").is_file()
            }
            source_fingerprint_ok = child_source_fingerprints == {
                provenance.get("source_run_source_fingerprint")
            }
            seed_status = {
                "ok": isinstance(seeds, list)
                and len(seeds) >= 3
                and isinstance(source_runs, list)
                and len(source_runs) == len(seeds)
                and children_ok
                and source_fingerprint_ok,
                "seed_count": len(seeds) if isinstance(seeds, list) else 0,
                "source_run_count": len(source_runs) if isinstance(source_runs, list) else 0,
                "child_verifications": child_verifications,
                "child_source_fingerprints": sorted(
                    str(value) for value in child_source_fingerprints
                ),
                "source_fingerprint_ok": source_fingerprint_ok,
            }
        except (OSError, json.JSONDecodeError) as exc:
            seed_status = {
                "ok": False,
                "reason": f"improvement_manifest_unreadable:{exc.__class__.__name__}",
            }
    return {
        "ok": bool(checksum["ok"] and mcp["ok"] and provenance_ok and seed_status["ok"]),
        "run_dir": str(root),
        **checksum,
        "mcp_evidence": mcp,
        "mcp_evidence_provenance": {"ok": provenance_ok, "value": provenance},
        "seed_status": seed_status,
    }


def source_tree_fingerprint(root: str | Path | None = None) -> str:
    """Fingerprint executable source and packaging metadata, excluding generated artifacts.

    The prior manifest fingerprint used only a package/version literal. This implementation
    records a stable SHA-256 over Python source and selected packaging files so a source edit
    changes the lineage even when the package version has not yet been bumped.
    """

    if root is None:
        here = Path(__file__).resolve()
        discovered = next(
            (parent for parent in here.parents if (parent / "pyproject.toml").is_file()), None
        )
        root_path = discovered or here.parent
    else:
        root_path = Path(root).resolve()
    candidates: list[Path] = []
    source_dir = root_path / "src" / "agentguard_mcp"
    if source_dir.is_dir():
        candidates.extend(sorted(source_dir.rglob("*.py")))
    elif root_path.name == "agentguard_mcp":
        candidates.extend(sorted(root_path.rglob("*.py")))
    for name in ("pyproject.toml", "requirements.txt", "constraints-dev.txt", "README.md"):
        candidate = root_path / name
        if candidate.is_file():
            candidates.append(candidate)
    payload = {
        str(
            path.relative_to(root_path) if path.is_relative_to(root_path) else path.name
        ): file_sha256(path)
        for path in sorted(set(candidates))
    }
    if not payload:
        raise RuntimeError(f"unable to fingerprint source tree under {root_path}")
    return fingerprint(payload)


def verify_mcp_evidence(run_dir: str | Path) -> dict[str, Any]:
    """Check that a canonical run includes a successful local MCP transport validation."""

    root = Path(run_dir).resolve()
    path = root / "mcp_integration.json"
    if not path.is_file():
        return {"ok": False, "reason": "mcp_integration.json_missing"}
    try:
        payload = read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "reason": f"mcp_integration_unreadable:{exc.__class__.__name__}"}
    if payload.get("ok") is not True:
        return {"ok": False, "reason": "mcp_validation_not_successful"}
    if int(payload.get("audit_count", 0)) < 3:
        return {"ok": False, "reason": "mcp_audit_count_below_expected"}
    if payload.get("public_fault_parameters") not in ({}, None):
        return {"ok": False, "reason": "mcp_public_fault_parameter_detected"}
    return {"ok": True, "audit_count": int(payload.get("audit_count", 0))}


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def configure_numerical_threads() -> int:
    """Apply one bounded native-thread policy to every in-process small-data run.

    The synthetic benchmark launches many short NumPy/scikit-learn operations. Unbounded BLAS
    pools can dominate wall-clock time or oversubscribe a CI worker even when the Python workload is
    small. The project defaults to one native thread and permits an explicit positive override through
    ``AGENTGUARD_NUMERICAL_THREADS``. ``threadpoolctl`` updates already-loaded BLAS libraries, while
    the environment variables are inherited by later subprocesses.
    """

    global _THREAD_LIMITER
    raw = os.environ.get("AGENTGUARD_NUMERICAL_THREADS", "1")
    try:
        workers = int(raw)
    except ValueError as exc:
        raise ValueError("AGENTGUARD_NUMERICAL_THREADS must be a positive integer") from exc
    if workers < 1:
        raise ValueError("AGENTGUARD_NUMERICAL_THREADS must be a positive integer")
    for variable in _THREAD_ENV_VARS:
        os.environ[variable] = str(workers)
    if _THREAD_LIMITER is not None:
        _THREAD_LIMITER.restore_original_limits()
    _THREAD_LIMITER = threadpool_limits(limits=workers)
    return workers


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def hardware_metadata() -> dict[str, str]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor() or "unknown",
    }
