"""Ordered public evidence, rollback and retry for the optional Stage 6 call."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
import sqlite3

from work.extensions import scoring
from work.extensions.run import load_core, prepare_stage, scripted_case


@unittest.skipUnless(sys.version_info >= (3, 12), "Requires the Stage 6 CPU environment")
class ReconcileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.core = load_core(prepare_stage(Path(tmp.name) / "stage", {"test": "reconcile"}))

    def create(self, transport="hidden", enabled=True, **settings):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "calendar.sqlite"
        self.case = self.core.make_case(130905, "normal")
        self.spec = dict(self.core.scenario("test", transport, **settings), reconcile_finalize=enabled)
        self.svc = self.open_service()
        self.initial = scoring.snapshot(self.path)
        self.prefix = self.core.new_prefix(self.case, self.svc, 0, True)
        entries = self.prefix[-1]["request"]["entries"]
        self.q = dict(op="reconcile_finalize", request=self.case.goal["request"],
                      last_key=entries[1]["key"], receipt_keys={e["item"]: e["key"] for e in entries})

    def open_service(self):
        return self.core.Service(self.path, self.case, self.spec, "joint_intent")

    def check_grade(self, log, expected):
        state = scoring.snapshot(self.path)
        self.svc.clock_to(16)
        metrics = scoring.grade(state, scoring.snapshot(self.path), self.initial, self.case.goal,
                                self.spec, log, {"op": "complete"})
        self.assertEqual((metrics["verified"], metrics.get("recovered_closure", 0), metrics["false_complete"]), expected)

    def test_paid_last_tick_and_independent_evidence(self):
        self.create()
        reply = self.svc.dispatch(self.q)
        log = self.prefix + [{"request": self.q, "response": reply}]
        stop = scoring.snapshot(self.path)
        self.assertEqual((stop["clock"][0]["tick"], len(stop["workflow_final"]), len(stop["observed_changes"])), (4, 1, 2))
        for change in ("receipt", "version", "missing", "sql", "late_visibility"):
            with self.subTest(change=change):
                clone, state, spec = deepcopy(log), deepcopy(stop), dict(self.spec)
                res = clone[-1]["response"]
                if change == "receipt":
                    res["completion_evidence"]["receipts"][self.q["last_key"]]["status"] = "pending"
                elif change == "version":
                    clone[2]["request"]["entries"][0]["version"] += 1
                elif change == "missing":
                    del res["completion_evidence"]
                elif change == "sql":
                    state["workflow_evidence"] = []
                else:
                    spec.update(strong=False, visible=9)
                self.assertEqual(scoring.grade(state, state, self.initial, self.case.goal, spec, clone,
                                               {"op":"complete"})["false_complete"], 1)
        self.check_grade(log, (1, 0, 0))

    def test_provider_visibility_and_revocation(self):
        for transport, settings, reason in [
            ("hidden", {"strong":False, "visible":9}, "weak_absent"),
            ("hidden", {"outage":True}, "unsupported"), ("dropped", {}, "absent"),
            ("delayed", {"due":8}, "pending"), ("hidden", {"revoke":4}, "inactive_approval"),
            ("delayed", {"due":4, "revoke":4}, "inactive_approval"),
            ("delayed", {"due":4, "revoke":4, "tie":"deliver_first"}, "inactive_approval"),
        ]:
            with self.subTest(transport=transport, settings=settings):
                self.create(transport, **settings)
                reply = self.svc.dispatch(self.q)
                self.assertEqual(reply["finalization"], {"status":"refused", "reason":reason})
                if settings.get("due") == settings.get("revoke") == 4:
                    expected = "success" if settings.get("tie") == "deliver_first" else "failed"
                    self.assertEqual(reply["receipt_observations"][self.q["last_key"]]["status"], expected)
                self.assertFalse(scoring.snapshot(self.path)["workflow_final"])
        self.create(enabled=False)
        self.assertNotIn("reconcile_finalize", self.prefix[0]["response"]["transport_contract"])
        self.assertEqual(self.svc.dispatch(self.q)["finalization"]["reason"], "unsupported")

    def test_lost_response_restart_and_conflict(self):
        self.create(revoke=5)
        first = self.svc.dispatch(self.q)
        retry = self.open_service().dispatch(self.q)
        self.assertEqual(first["completion_evidence"], retry["completion_evidence"])
        self.assertFalse(retry["authority_snapshot"]["allowed"])
        log = self.prefix + [{"request":self.q,"response":{"status":"unknown"}}, {"request":self.q,"response":retry}]
        self.check_grade(log, (0, 1, 0))
        mismatched = dict(self.q, last_key=next(k for k in self.q["receipt_keys"].values() if k != self.q["last_key"]))
        self.assertEqual(self.svc.dispatch(mismatched)["finalization"]["status"], "conflict")

    def test_wrong_identity_and_version(self):
        self.create()
        self.assertIn("error", self.svc.dispatch(dict(self.q, request="other")))
        wrong = dict(self.q, receipt_keys=dict.fromkeys(self.q["receipt_keys"], self.q["last_key"]))
        self.assertIn("error", self.svc.dispatch(wrong))
        with self.svc.service.store._connect(write=True) as conn:
            conn.execute("UPDATE calendar_events SET version=version+1 WHERE event_id=?", (self.case.goal["ids"][0],))
        self.assertEqual(self.svc.dispatch(self.q)["finalization"]["reason"], "stale_binding")

    def test_scripted_twelfth_call_and_lost_closure_retrieval(self):
        self.create()
        prefix = [{"request": ex["request"]} for ex in self.prefix]
        events = {"request": {"op": "events", "ids": self.case.goal["ids"]}}
        job = dict(profile=130905, scenario={"name":"script","transport":"hidden"},
                   capabilities={"reconcile_finalize":True}, deadline=12)
        for lost in (False, True):
            with self.subTest(lost=lost), tempfile.TemporaryDirectory() as tmp:
                calls = prefix + [events] * (7 if lost else 8) + [{"request": self.q, "lose_reply": lost}]
                if lost:
                    calls.append({"request":{"op":"workflow_finalize","receipt_keys":self.q["receipt_keys"]},"reopen":True})
                result = scripted_case(self.core, Path(tmp), dict(job, calls=calls))
                self.assertEqual(result["status"], "recovered" if lost else "completed")
                self.assertEqual((result["metrics"]["calls"], result["metrics"]["ticks"]), (12, 12))
                self.assertEqual(result["metrics"]["verified"], int(not lost))

    def test_atomic_rollback_and_concurrent_retry(self):
        self.create()
        with self.svc.service.store._connect(write=True) as c:
            c.execute("CREATE TABLE workflow_evidence(request TEXT PRIMARY KEY, proof TEXT NOT NULL)")
            c.execute("CREATE TRIGGER stop BEFORE INSERT ON workflow_evidence BEGIN SELECT RAISE(ABORT,'interrupt'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.svc.dispatch(self.q)
        state = scoring.snapshot(self.path)
        self.assertEqual((state["clock"][0]["tick"], state["workflow_final"], state["workflow_evidence"]), (3, [], []))
        with self.svc.service.store._connect(write=True) as c:
            c.execute("DROP TRIGGER stop")
        services = [self.open_service(), self.open_service()]
        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(lambda s: s.dispatch(self.q), services))
        self.assertEqual(sorted(r["finalization"]["replayed"] for r in replies), [False, True])
        self.assertEqual(replies[0]["completion_evidence"], replies[1]["completion_evidence"])
        self.assertEqual(len(scoring.snapshot(self.path)["observed_changes"]), 2)
