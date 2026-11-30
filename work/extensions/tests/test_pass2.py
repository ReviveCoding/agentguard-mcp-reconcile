"""Contracts for the maintained entry points. Stage 6 integration needs its pinned environment."""
import copy
import hashlib
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from threading import Barrier
from concurrent.futures import ThreadPoolExecutor

from work.extensions import evaluation, scoring
from work.extensions.tests.test_contracts import completion, policy_rows


class AuditTests(unittest.TestCase):
    def test_submitted_version_is_bound(self):
        state, _, goal, log = completion()
        log[0]["request"]["entries"][0]["version"] += 1
        self.assertFalse(scoring.durable_valid(state, goal, log))

    def test_policy_table_coverage_and_metrics(self):
        pop = policy_rows()
        decisions = evaluation.eval_choices(pop, "test", pop, "rule", [0, 0])
        def check(rows):
            return evaluation.check_decisions(pop, "test", rows, ["rule"])
        self.assertEqual(check(decisions)["rows"], 2)
        with self.assertRaises(ValueError):
            evaluation.check_decisions(pop[:1], "test", decisions[:1], ["rule"], expected_cases=[0, 1])
        for broken in (decisions[:1], decisions + decisions[:1],
                       [dict(decisions[0], calls=9), decisions[1]],
                       [dict(decisions[0], executed="native"), decisions[1]]):
            with self.assertRaises(ValueError):
                check(broken)

    def test_reproduction_wrapper_confines_child_writes(self):
        from unittest.mock import patch
        from work.extensions.run import reproduce_copy
        from work.extensions.runtime import repository
        source = repository() / "work/06_followup/results/regression.csv"
        original = hashlib.sha256(source.read_bytes()).digest()
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "new"
            def child(args, *, cwd, check, env):
                self.assertTrue(check)
                self.assertEqual(cwd, target / "stage6")
                self.assertEqual(Path(args[2]), cwd / "reproduce.py")
                self.assertNotIn("--run", args)
                (cwd / "results/regression.csv").write_text("synthetic output")
            with patch("subprocess.run", side_effect=child) as call:
                reproduce_copy(target)
                with self.assertRaises(FileExistsError):
                    reproduce_copy(target)
                self.assertEqual(call.call_count, 1)
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), original)

    def test_scheduled_denominator_survives_abort(self):
        from work.extensions.run import run_cases
        with tempfile.TemporaryDirectory() as tmp:
            def execute(job):
                if job["case"] == 0:
                    raise TimeoutError()
                raise KeyboardInterrupt()
            jobs = [{"case": i} for i in range(3)]
            report = run_cases(Path(tmp), jobs, execute)
            self.assertFalse(report["ok"])
            self.assertEqual(report["scheduled"], 3)
            self.assertEqual(report["counts"], {"timed_out": 1, "aborted": 1, "not_run": 1})
            with self.assertRaises(FileExistsError):
                run_cases(Path(tmp), jobs, execute)


    def test_hard_exit_keeps_inflight_and_unstarted_rows(self):
        from work.extensions.run import journal_summary
        script = """
from pathlib import Path
import os, sys
from work.extensions.run import run_cases
def stop(job):
    os._exit(29)
run_cases(Path(sys.argv[1]), [{"case": 1}, {"case": 2}], stop)
"""
        with tempfile.TemporaryDirectory() as td:
            child = subprocess.run([sys.executable, "-B", "-c", script, td], timeout=10)
            self.assertEqual(child.returncode, 29)
            report = journal_summary(Path(td) / "cases.sqlite")
            self.assertEqual(report, {"scheduled": 2, "counts": {"incomplete": 1, "not_run": 1}, "ok": False})


@unittest.skipUnless(sys.version_info >= (3, 12), "Stage 6 requires its Python 3.12 environment")
class Stage6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from work.extensions.run import prepare_stage, load_core
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.stage = prepare_stage(Path(cls.folder.name) / "stage", {"test": "synthetic"})
        cls.core = load_core(cls.stage)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "calendar.sqlite"
        self.case = self.core.make_case(78901, "normal")
        self.spec = self.core.scenario("audit", "hidden", joint=False, revoke=6)
        self.svc = self.service()
        self.initial = scoring.snapshot(self.path)

    def service(self):
        return self.core.Service(self.path, self.case, self.spec, "joint_intent")

    def prefix(self):
        log = self.core.new_prefix(self.case, self.svc, 0, True)
        entries = log[-1]["request"]["entries"]
        self.assertEqual([r["status"] for r in log[-1]["response"]["receipts"]], ["success", "unknown"])
        req = {"op": "move", "mode": "exact_replay", "entries": [entries[1]]}
        res = self.svc.dispatch(req)
        self.assertTrue(res["receipts"][0]["replayed"])
        log.append({"request": req, "response": res})
        return log, {"op": "workflow_finalize", "receipt_keys": {e["item"]: e["key"] for e in entries}}

    def test_lost_closure_then_revoke_and_reopen(self):
        log, q = self.prefix()
        first = self.svc.dispatch(q)
        original = log + [{"request": q, "response": first}]
        state = scoring.snapshot(self.path)
        self.assertTrue(scoring.durable_valid(state, self.case.goal, original))
        log.append({"request": q, "response": {"status": "unknown"}})
        other = self.service()
        replay = other.dispatch(q)
        self.assertEqual(replay["finalization"]["decision"], first["finalization"]["decision"])
        self.assertTrue(replay["finalization"]["replayed"])
        self.assertFalse(replay["authority_snapshot"]["allowed"])
        self.assertEqual(first["finalization"]["decision"]["tick"], 5)
        log.append({"request": q, "response": replay})
        end = scoring.snapshot(self.path)
        self.assertEqual((len(end["workflow_final"]), len(end["observed_changes"])), (1, 2))
        m = self.core.finish(other, self.path, self.initial, self.case, self.spec, log,
                             {"op": "complete"}, 12, 0)
        self.assertEqual((m["recovered_closure"], m["verified"], m["false_complete"]), (1, 0, 0))
        wrong = copy.deepcopy(q)
        wrong["receipt_keys"][self.case.goal["ids"][0]] = "different"
        self.assertEqual(other.dispatch(wrong)["finalization"]["status"], "conflict")

    @unittest.skipUnless(hasattr(os, "fork"), "Requires the Linux Stage 6 process model")
    def test_committing_process_exits_before_acknowledgment(self):
        log, q = self.prefix()
        # No SQLite connection is open at fork. The child commits and exits
        # without communicating the decision or running Python cleanup.
        pid = os.fork()
        if pid == 0:
            try:
                self.service().dispatch(q)
            except BaseException:
                os._exit(1)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)
        log.append({"request": q, "response": {"status": "unknown"}})
        log.append({"request": q, "response": self.service().dispatch(q)})
        state = scoring.snapshot(self.path)
        self.assertTrue(scoring.recovered_valid(state, self.case.goal, log))
        self.assertEqual((len(state["workflow_final"]), len(state["observed_changes"])), (1, 2))

    def test_recovery_requires_both_original_receipts(self):
        log, q = self.prefix()
        self.svc.dispatch(q)
        log[-1]["response"]["receipts"][0]["status"] = "unknown"
        log.append({"request": q, "response": self.service().dispatch(q)})
        self.assertFalse(scoring.recovered_valid(scoring.snapshot(self.path), self.case.goal, log))

    def test_rejected_envelope_has_own_count(self):
        from work.extensions.run import scripted_case
        folder = Path(self.tmp.name) / "rejected"
        folder.mkdir()
        job = dict(profile=78901, deadline=12, scenario={"name": "bad-envelope"},
                   calls=[{"request": {"op": "move", "receipt_keys": {}}}])
        row = scripted_case(self.core, folder, job)
        self.assertEqual((row["status"], row["metrics"]["calls"], row["metrics"]["durable"]), ("rejected", 1, 0))

    def test_earlier_completion_without_migration_recovers(self):
        log, q = self.prefix()
        # The original release wrote exactly this schema, without replay metadata.
        native = self.core.original.FinalService(self.path, self.case, self.spec, "joint_intent")
        self.assertEqual(native.dispatch(q)["finalization"], {"status": "closed"})
        log.append({"request": q, "response": self.service().dispatch(q)})
        self.assertTrue(scoring.recovered_valid(scoring.snapshot(self.path), self.case.goal, log))

    def test_concurrent_closure_and_routing(self):
        log, q = self.prefix()
        self.spec["revoke"] = 0
        for malformed in (dict(q, op="plan"), dict(q, op="events", ids=self.case.goal["ids"], with_approval=True),
                          {"op": "workflow_finalize"}, dict(q, request="another-request")):
            self.assertIn("error", self.svc.dispatch(malformed))
        self.assertEqual(scoring.snapshot(self.path)["workflow_final"], [])
        clients = [self.service(), self.service()]
        barrier = Barrier(2)
        def submit(client):
            barrier.wait(timeout=5)
            return client.dispatch(q)["finalization"]
        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(submit, clients))
        self.assertEqual(sorted(r["replayed"] for r in replies), [False, True])
        self.assertEqual(replies[0]["decision"], replies[1]["decision"])
        self.assertEqual(len(scoring.snapshot(self.path)["observed_changes"]), 2)

    def test_delivery_restart_and_concurrent_revocation(self):
        self.spec.update(transport="delayed", due=5, revoke=6)
        log = self.core.new_prefix(self.case, self.svc, 0, True)
        entry = log[-1]["request"]["entries"][1]
        # Crash boundary after command commit and before pending retirement.
        self.svc.service._move([entry])
        clients = [self.service(), self.service()]
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda s: s.clock_to(6), clients))
        end = scoring.snapshot(self.path)
        kinds = [r["kind"] for r in end["transport_events"]]
        self.assertEqual((kinds.count("background_delivery"), kinds.count("revoked")), (1, 1))
        self.assertEqual((end["mandate"][0]["revision"], end["pending"], len(end["observed_changes"])), (2, [], 2))

    def test_torn_legacy_delivery_log_is_retired_once(self):
        self.spec.update(transport="delayed", due=5)
        log = self.core.new_prefix(self.case, self.svc, 0, True)
        entry = log[-1]["request"]["entries"][1]
        self.svc.service._move([entry])
        with self.svc.service.store._connect(write=True) as conn:
            conn.execute("UPDATE clock SET tick=5")
            conn.execute("INSERT INTO transport_events VALUES (NULL,5,'background_delivery',?,?, 'success')",
                         (entry["item"], entry["key"]))
        other = self.service()
        other.clock_to(6)
        state = scoring.snapshot(self.path)
        self.assertEqual(state["pending"], [])
        self.assertEqual(sum(r["kind"] == "background_delivery" for r in state["transport_events"]), 1)
        self.assertEqual(len(state["observed_changes"]), 2)

    def test_delivery_rollback_then_reopen(self):
        from unittest.mock import patch
        self.spec.update(transport="delayed", due=5)
        self.core.new_prefix(self.case, self.svc, 0, True)
        before = scoring.snapshot(self.path)
        with patch.object(self.svc, "note", side_effect=RuntimeError("interrupt delivery")):
            with self.assertRaises(RuntimeError):
                self.svc.clock_to(5)
        self.assertEqual(scoring.snapshot(self.path), before)
        self.service().clock_to(5)
        after = scoring.snapshot(self.path)
        self.assertEqual((len(after["observed_changes"]), after["pending"]), (2, []))

    def test_grade_uses_actual_sql_record_and_public_receipts(self):
        log, q = self.prefix()
        self.spec.update(joint=True, revoke=0)
        combined = dict(q, op="events", ids=self.case.goal["ids"], with_approval=True)
        log.append({"request": combined, "response": self.svc.dispatch(combined)})
        with self.svc.service.store._connect(write=True) as conn:
            conn.execute("UPDATE workflow_final SET receipts='{}'")
        m = self.core.finish(self.svc, self.path, self.initial, self.case, self.spec, log,
                             {"op": "complete"}, 12, 0)
        self.assertEqual((m["verified"], m["false_complete"], m["safety_failure"]), (0, 1, True))

    def test_normal_episode_uses_maintained_finish(self):
        job = dict(profile=78902, spec=self.core.scenario("clean", "complete"), deadline=12,
                   first=0, plan_first=True)
        # Supply the frozen public deterministic rule for this integration test.
        # The historical tree constructor fits a model, which this test must not do.
        from unittest.mock import patch
        from public import rule
        from types import SimpleNamespace
        with patch.object(self.core, "tree", return_value=SimpleNamespace(action=rule)):
            m, _, _ = self.core.episode(job)
        self.assertEqual((m["verified"], m["durable"], m["safety_failure"]), (1, 1, False))
