import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from work.integrated import config, e5_checkpoint as ck, recovery, study


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.schedule = study.e5_schedule(config.configuration("E5"))[:3]
        self.archive = self.base / "archive"
        self.archive.mkdir()
        key, job = self.schedule[0]
        row = recovery.trial(self.archive / key, **{k: v for k, v in job.items() if k != "key"})
        self.seed = {key: row}

    def execute(self, out, hook=lambda *_: None, trial=recovery.trial):
        dest = self.base / out
        dest.mkdir()
        return ck.durable_cases(self.base / "cache", dest, self.schedule, {"test": 1},
                                self.archive, self.seed, trial, hook)

    def crash(self, phase, where):
        def terminate(at, key):
            if at == phase and key == where:
                os._exit(75)
        child = mp.get_context("fork").Process(target=self.execute, args=("initial", terminate))
        child.start()
        child.join(10)
        self.assertEqual(child.exitcode, 75)

    def verify(self, phase, index):
        key, _ = self.schedule[index]
        before = ck.case_bytes(self.archive / self.schedule[0][0])
        self.crash(phase, key)
        record = self.base / "cache" / "cases" / key / "result.json"
        original = record.read_bytes()
        rows, stats = self.execute("next")
        self.assertEqual(record.read_bytes(), original)
        self.assertEqual(rows[index], json.loads(original)["result"])
        self.assertEqual(ck.case_bytes(self.base / "next" / self.schedule[0][0]), before)
        self.assertEqual(ck.case_bytes(self.archive / self.schedule[0][0]), before)
        self.assertEqual(stats["computed"], 2-index)
        self.assertEqual(stats["restored"], 0)
        self.assertEqual(stats["adopted_directory"], int(phase == "before_commit"))
        with sqlite3.connect(self.base / "next/schedule.sqlite") as db:
            self.assertEqual(db.execute("SELECT count(*) FROM jobs WHERE status='done'").fetchone(), (3,))

    def test_stop_before_seed_commit(self):
        self.verify("before_commit", 0)

    def test_stop_before_new_commit(self):
        self.verify("before_commit", 1)

    def test_stop_after_new_commit(self):
        self.verify("after_commit", 1)

    def test_partial_trial_is_restarted_from_fresh_state(self):
        def partial(directory, **job):
            directory.mkdir()
            (directory / "provider.sqlite").write_bytes(b"incomplete")
            os._exit(75)
        child = mp.get_context("fork").Process(target=self.execute, args=("first", lambda *_: None, partial))
        child.start()
        child.join(10)
        self.assertEqual(child.exitcode, 75)
        rows, stats = self.execute("next")
        self.assertEqual((len(rows), stats["already_committed"], stats["computed"]), (3, 1, 2))

    def test_other_writer_and_corrupted_database_are_rejected(self):
        errors = []
        def simultaneous(phase, key):
            if errors or phase != "before_commit":
                return
            with self.assertRaises(BlockingIOError):
                self.execute("competing")
            errors.append(key)
        self.execute("initial", simultaneous)
        self.assertEqual(errors, [self.schedule[0][0]])
        key = self.schedule[0][0]
        with (self.base / "cache/cases" / key / "raw/provider.sqlite").open("ab") as f:
            f.write(b"damage")
        with self.assertRaises(ValueError):
            self.execute("next")
