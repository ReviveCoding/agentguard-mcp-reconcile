"""Explicit preparation boundary; importing this module performs no I/O."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
from types import ModuleType
import zipfile


ARCHIVE_SHA256 = "9d3f8bdc8f9aa7c9ebb741132e393f6df7b5b21a4c12b98107ede9f148f42bb0"
SCORING_SHA256 = "841b987abdbf4e80274b9e51db4a379a2b44ed34b7637712ec4c4af33be7df37"
CONTEXT_FIELDS = ("code", "data", "model", "environment", "hardware", "seed")
FORBIDDEN = frozenset({".git", "data", "results", "runs", "archive", "archives",
                       "models", "release", "kit", "evidence"})


def repository():
    return Path(__file__).resolve().parents[2]


def load_scoring(path=None):
    """Load only the pinned, pure historical scorer, without pycache or sys.path edits."""
    path = Path(path) if path is not None else repository() / "work/05_boundary/src/scoring.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SCORING_SHA256:
        raise ValueError("Historical scorer identity mismatch")
    module = ModuleType("g1_historical_scoring")
    module.__file__ = str(path.resolve())
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def _destination(path):
    raw = Path(path).absolute()
    resolved = raw.resolve()
    # This boundary deliberately requires external scratch space for new work.
    if (resolved.is_relative_to(repository()) or
            FORBIDDEN.intersection(raw.parts) or FORBIDDEN.intersection(resolved.parts)):
        raise ValueError("Use a fresh destination outside the repository and evidence directories")
    if raw.is_symlink() or resolved.exists():
        raise FileExistsError(raw)
    return resolved


class PreparedRuntime:
    """Paths only: preparation never imports the side-effectful experiment runtime."""

    def __init__(self, root):
        self.root = root
        self.source = root / "runtime"
        self.output = root / "output"

    def write_json(self, name, value):
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Output name must be a single filename")
        payload = json.dumps(value, sort_keys=True, indent=2) + "\n"
        with (self.output / name).open("x", encoding="utf-8") as stream:
            stream.write(payload)


def prepare_runtime(destination, *, context, archive=None, expected_sha256=ARCHIVE_SHA256):
    """Verify then extract src/inputs into an exclusive new external directory.

    Alternate archive identities must be supplied explicitly (e.g. synthetic tests).
    No archived module is imported or executed. Failures leave any partial directory
    in place for inspection; retry with a new destination.
    """
    dest = _destination(destination)
    if set(context) != set(CONTEXT_FIELDS):
        raise ValueError("Record code, data, model, environment, hardware, and seed")
    archive = Path(archive) if archive is not None else (
        repository() / "work/06_followup/inputs/calendar-runtime.zip")
    content = archive.read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected_sha256:
        raise ValueError("Frozen archive identity mismatch")
    members = {}
    with zipfile.ZipFile(io.BytesIO(content)) as pack:
        for info in pack.infolist():
            name = PurePosixPath(info.filename)
            if (name.is_absolute() or ".." in name.parts or "\\" in info.filename or
                    stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError("Unsafe archive member")
            if info.is_dir() or not name.parts or name.parts[0] not in {"src", "inputs"}:
                continue
            if str(name) in members:
                raise ValueError("Duplicate archive member")
            members[str(name)] = pack.read(info)
    if not members:
        raise ValueError("Archive contains no runtime source or inputs")
    manifest = dict(archive_path=str(archive.resolve()), archive_sha256=actual,
                    context=dict(context), output_path=str(dest / "output"), members={})
    # Validate JSON serializability before allocating the exclusive destination.
    json.dumps(manifest)
    dest.mkdir()
    run = PreparedRuntime(dest)
    run.output.mkdir()
    for name, content in members.items():
        path = run.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
        expected = hashlib.sha256(content).hexdigest()
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Prepared member identity mismatch")
        manifest["members"][name] = dict(path=str(path.resolve()), sha256=expected)
    with (dest / "runtime_identity.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return run
