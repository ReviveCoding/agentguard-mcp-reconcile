import subprocess
import tempfile
import unittest
from pathlib import Path

from work.provenance import source_identity


class ProvenanceTests(unittest.TestCase):
    def test_export_inside_unrelated_repository_uses_its_own_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            subprocess.run(["git", "init", "-q", str(parent)], check=True)
            root = parent / "download"
            root.mkdir()
            commit = "abcdef01" * 5
            (root / "REVISION").write_text(commit + "\n")
            self.assertEqual(source_identity(root), {"head": commit, "source_kind": "archive", "working_state": None})

    def test_unexpanded_or_missing_revision_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "release ZIP"):
                source_identity(root)
            (root / "REVISION").write_text("$Format:%H$")
            with self.assertRaisesRegex(ValueError, "release ZIP"):
                source_identity(root)
