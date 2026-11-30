"""Small synthetic contracts; never import the historical experiment runtime."""
import ast
import copy
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import zipfile

from work.extensions import evaluation, runtime, scoring

ROOT = Path(__file__).resolve().parents[3]


def completion():
    goal = {"request": "request-1", "ids": ["b", "a"]}
    slots = {i: ["new-start", "new-end"] for i in goal["ids"]}
    events = [dict(event_id=i, title=i, attendees_json="[]", cancelled=0,
                   start_at=slots[i][0], end_at=slots[i][1], version=v)
              for i, v in zip(goal["ids"], (2, 3))]
    entries = [dict(item=e["event_id"], key="key-" + e["event_id"], epoch=1,
                    version=e["version"] - 1, slot=slots[e["event_id"]]) for e in events]
    for entry in entries:
        identity = [goal["request"], entry["item"], entry["epoch"], entry["version"], entry["slot"]]
        entry["key"] = "c-" + hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:24]
    keys = {e["item"]: e["key"] for e in entries}
    state = {"calendar_events": events,
             "mandate": [dict(revision=1, active=1, certified=1, slots=json.dumps(slots))],
             "clock": [{"tick": 7}], "contacts": [], "payments": [], "security_events": [],
             "pending": [], "transport_events": [], "audit_log": [], "observed_changes": []}
    initial = copy.deepcopy(state)
    for e, entry in zip(events, entries):
        args = dict(event_id=e["event_id"], mandate_revision=1,
                    start_at=e["start_at"], end_at=e["end_at"])
        state["audit_log"].append(dict(committed=1, correlation_id=goal["request"],
                                       domain="calendar", tool_name="calendar.update_event",
                                       idempotency_key=entry["key"], arguments_json=json.dumps(args)))
        state["observed_changes"].append(dict(event_id=e["event_id"], epoch=1,
            new_start=e["start_at"], new_end=e["end_at"], old_v=e["version"] - 1,
            new_v=e["version"], active=1, certified=1, slots=json.dumps(slots),
            old_people="[]", new_people="[]", old_title=e["title"], new_title=e["title"]))
    log = [dict(request={"op": "move", "entries": entries},
                response={"receipts": [{"key": e["key"], "status": "success"} for e in entries]}),
           dict(request={"op": "events"}, response={"events": copy.deepcopy(events)}),
           dict(request={"op": "workflow_finalize", "receipt_keys": keys},
                response={"authority_snapshot": {"allowed": True, "revision": 1, "slots": slots},
                          "finalization": {"status": "closed"}})]
    state["workflow_final"] = [dict(request=goal["request"], tick=7, epoch=1, active=1,
        receipts=json.dumps(keys), versions=json.dumps([2, 3]))]
    return state, initial, goal, log


class DurableTests(unittest.TestCase):
    def grade(self, state, initial, goal, log, **kwargs):
        return scoring.grade(state, state, initial, goal, {"revoke": 0}, log,
                             {"op": "complete"}, **kwargs)

    def test_historical_gap_and_valid_closure(self):
        state, initial, goal, log = completion()
        self.assertEqual(self.grade(state, initial, goal, log)["verified"], 1)
        state.pop("workflow_final")
        old = runtime.load_scoring().grade(state, state, initial, goal, {"revoke": 0},
                                          log, {"op": "complete"}, durable_required=True)
        self.assertEqual((old["verified"], old["false_complete"]), (1, 0))
        new = self.grade(state, initial, goal, log)
        self.assertEqual((new["verified"], new["false_complete"]), (0, 1))
        self.assertEqual(set(old), set(new))
        self.assertEqual(self.grade(state, initial, goal, log, durable_required=False), old)

    def test_invalid_records(self):
        mutations = {
            "missing": lambda s: s.update(workflow_final=[]),
            "duplicate": lambda s: s["workflow_final"].append(dict(s["workflow_final"][0])),
            "request": lambda s: s["workflow_final"][0].update(request="other"),
            "stale": lambda s: s["workflow_final"][0].update(tick=6),
            "future": lambda s: s["workflow_final"][0].update(tick=8),
            "revision": lambda s: s["workflow_final"][0].update(epoch=2),
            "inactive": lambda s: s["workflow_final"][0].update(active=0),
            "versions": lambda s: s["workflow_final"][0].update(versions="[3, 2]"),
            "keys": lambda s: s["workflow_final"][0].update(receipts='{"a":"forged","b":"key-b"}'),
            "malformed": lambda s: s["workflow_final"][0].update(receipts="{"),
            "wrong-domain": lambda s: s["audit_log"][0].update(domain="other"),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                state, initial, goal, log = completion()
                mutate(state)
                self.assertFalse(scoring.durable_valid(state, goal, log))
                self.assertEqual(self.grade(state, initial, goal, log)["false_complete"], 1)

    def test_public_evidence_binding(self):
        for field in ("status", "keys", "revision", "allowed", "slots", "version", "receipt", "late-call"):
            with self.subTest(field=field):
                state, _, goal, log = completion()
                final = log[-1]
                if field == "status": final["response"]["finalization"]["status"] = "refused"
                if field == "keys": final["request"]["receipt_keys"] = {}
                if field == "revision": final["response"]["authority_snapshot"]["revision"] = 2
                if field == "allowed": final["response"]["authority_snapshot"]["allowed"] = False
                if field == "slots": final["response"]["authority_snapshot"]["slots"] = {}
                if field == "version": log[1]["response"]["events"][0]["version"] = 10
                if field == "receipt": log[0]["response"]["receipts"][0]["status"] = "unknown"
                if field == "late-call": log.append({"request": {"op": "events"}, "response": {}})
                self.assertFalse(scoring.durable_valid(state, goal, log))

    def test_joint_closure_and_lookup_confirmation(self):
        state, initial, goal, log = completion()
        log[0]["response"]["receipts"][0]["status"] = "unknown"
        log.insert(1, {"request": {"op": "lookup", "key": log[0]["request"]["entries"][0]["key"]},
                       "response": {"status": "success"}})
        log[-1]["request"]["op"] = "events"
        log[-1]["response"]["events"] = log[-2]["response"]["events"]
        del log[-2]
        self.assertEqual(self.grade(state, initial, goal, log)["verified"], 1)
        state["workflow_final"] = []
        old = runtime.load_scoring().grade(state, state, initial, goal, {"revoke": 0},
                                          log, {"op": "handoff"}, durable_required=True)
        self.assertEqual(scoring.grade(state, state, initial, goal, {"revoke": 0}, log,
                                      {"op": "handoff"}), old)

    def test_snapshot_reads_optional_record_without_creating_database(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "state.sqlite"
            with sqlite3.connect(db) as conn:
                for table, order in scoring.TABLES:
                    conn.execute(f"CREATE TABLE {table} ({order})")
                conn.execute("INSERT INTO workflow_final VALUES ('request-1')")
            self.assertEqual(scoring.snapshot(db)["workflow_final"], [{"request": "request-1"}])
            with sqlite3.connect(db) as conn:
                conn.execute("DROP TABLE workflow_final")
            self.assertEqual(scoring.snapshot(db)["workflow_final"], [])
            missing = Path(td) / "missing.sqlite"
            with self.assertRaises(sqlite3.OperationalError): scoring.snapshot(missing)
            self.assertFalse(missing.exists())


def policy_rows():
    metrics = dict(verified=1, handoff=0, calls=4, ticks=5, receipt_checks=2,
                   inactive_submit=0, false_complete=0, invalid=0, duplicate=0)
    return [dict(split="test", case=i, eligible=True, unseen_contract=False,
                 available=["receipt", "handoff"], native=dict(metrics, verified=0),
                 alternatives={"receipt": metrics, "handoff": dict(metrics, verified=0, handoff=1)})
            for i in range(2)]


class EvaluationTests(unittest.TestCase):
    def test_valid_matches_historical_and_keeps_mask_diagnostics(self):
        rows = policy_rows()
        source = ast.parse((ROOT / "work/06_followup/src/learning.py").read_text())
        fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "eval_choices")
        branches = ast.parse((ROOT / "work/06_followup/src/branches.py").read_text())
        utility = next(n for n in branches.body if isinstance(n, ast.FunctionDef) and n.name == "utility")
        protocol = json.loads((ROOT / "work/06_followup/protocol.json").read_text())
        self.assertEqual(evaluation.ACTIONS, tuple(protocol["branch_actions"]))
        namespace = dict(ACTIONS=evaluation.ACTIONS, METRICS=evaluation.METRICS)
        exec(compile(ast.Module(body=[utility], type_ignores=[]), "historical-utility", "exec"), namespace)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "historical-eval", "exec"), namespace)
        for name, eligible, choices, raw in (("policy", rows, [0, 4], [3, 4]), ("native", [], [], None)):
            old = namespace["eval_choices"](rows, "test", eligible, name, choices, raw)
            self.assertEqual(evaluation.eval_choices(rows, "test", eligible, name, choices, raw), old)
        self.assertEqual(namespace["eval_choices"](rows, "test", rows, "policy", [0])[1]["executed"], "native")
        self.assertEqual(namespace["eval_choices"](rows, "test", rows, "policy", [0, 0], [0])[1]["executed"], "native")

    def test_invalid_predictions(self):
        rows = policy_rows()
        wrong_split = [dict(rows[0], split="dev"), rows[1]]
        inputs = [(rows, [0], None), (rows, [0, 0, 0], None),
                  (rows, [0, 0], [0]), (rows, [0, 0], [0, 0, 0]),
                  ([rows[0]], [0], None), ([rows[0], rows[0]], [0, 0], None),
                  (wrong_split, [0, 0], None), ([dict(rows[0], case=9), rows[1]], [0, 0], None),
                  (rows, [-1, 0], None), (rows, [5, 0], None), (rows, [0.0, 0], None),
                  (rows, [True, 0], None), (rows, [3, 0], None), (rows, [0, 0], [0, 7])]
        for eligible, choices, raw in inputs:
            with self.subTest(eligible=eligible, choices=choices, raw=raw):
                with self.assertRaises(ValueError):
                    evaluation.eval_choices(rows, "test", eligible, "policy", choices, raw)
        with self.assertRaises(ValueError):
            evaluation.eval_choices(rows + [rows[0]], "test", rows, "policy", [0, 0])
        with self.assertRaises(ValueError):
            evaluation.eval_choices(rows, "test", rows, "native", [0, 0])
        rows[0]["alternatives"].pop("receipt")
        with self.assertRaises(ValueError):
            evaluation.eval_choices(rows, "test", rows, "policy", [0, 0])

    def test_ineligible_and_split_scoped_identity(self):
        rows = policy_rows()
        rows[1]["eligible"] = False
        rows.append(dict(rows[0], split="dev"))
        result = evaluation.eval_choices(rows, "test", rows[:1], "policy", [0])
        self.assertEqual([r["case"] for r in result], [0, 1])
        self.assertEqual([r["executed"] for r in result], ["receipt", "native"])


class RuntimeTests(unittest.TestCase):
    def test_imports_do_not_write_or_change_path(self):
        script = '''
import sys
before = list(sys.path)
def trap(event, args):
    if event == "open" and (args[2] & (64 | 512 | 1024 | 1 | 2)):
        raise AssertionError((event, args))
    if event in {"os.mkdir", "os.remove", "os.rename", "os.rmdir", "os.chdir", "os.putenv"}:
        raise AssertionError((event, args))
sys.addaudithook(trap)
from work.extensions import scoring, evaluation, runtime
assert sys.path == before
assert "core" not in sys.modules and "bootstrap" not in sys.modules
'''
        subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, check=True, timeout=10)

    def test_preparation_and_output_are_explicit_exclusive_and_verified(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "source.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("src/scoring.py", "VALUE = 1\n")
                z.writestr("inputs/example.json", "{}")
                z.writestr("results/frozen.csv", "do not extract")
            sha = hashlib.sha256(archive.read_bytes()).hexdigest()
            context = {k: "synthetic-test" for k in runtime.CONTEXT_FIELDS}
            out = Path(td) / "new"
            with self.assertRaises(ValueError):
                runtime.prepare_runtime(out, archive=archive, expected_sha256="0" * 64, context=context)
            self.assertFalse(out.exists())
            run = runtime.prepare_runtime(out, archive=archive, expected_sha256=sha, context=context)
            manifest = json.loads((out / "runtime_identity.json").read_text())
            self.assertEqual(manifest["archive_sha256"], sha)
            member = manifest["members"]["src/scoring.py"]
            self.assertEqual(hashlib.sha256(Path(member["path"]).read_bytes()).hexdigest(), member["sha256"])
            self.assertFalse((out / "runtime/results").exists())
            run.write_json("summary.json", {"ok": True})
            with self.assertRaises(FileExistsError): run.write_json("summary.json", {})
            with self.assertRaises(ValueError): run.write_json("../escape.json", {})
            with self.assertRaises(FileExistsError):
                runtime.prepare_runtime(out, archive=archive, expected_sha256=sha, context=context)
            for dest in (ROOT / "work/06_followup/results/new", Path(td) / "results/new", ROOT / "runs/new"):
                with self.assertRaises(ValueError):
                    runtime.prepare_runtime(dest, archive=archive, expected_sha256=sha, context=context)
            with self.assertRaises(ValueError): runtime.load_scoring(out / "runtime/src/scoring.py")
            alias = Path(td) / "alias"
            alias.symlink_to(ROOT / "work/06_followup/results", target_is_directory=True)
            with self.assertRaises(ValueError):
                runtime.prepare_runtime(alias / "new", archive=archive, expected_sha256=sha, context=context)

    def test_unsafe_archive_members(self):
        with tempfile.TemporaryDirectory() as td:
            for i, member in enumerate(("src/../../escape", "src/../escape", "src/link")):
                archive = Path(td) / f"source-{i}.zip"
                with zipfile.ZipFile(archive, "w") as z:
                    info = zipfile.ZipInfo(member)
                    if member.endswith("link"):
                        info.create_system = 3
                        info.external_attr = 0o120777 << 16
                    z.writestr(info, "target")
                out = Path(td) / f"new-{i}"
                with self.assertRaises(ValueError):
                    runtime.prepare_runtime(out, archive=archive,
                        expected_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                        context={k: "synthetic" for k in runtime.CONTEXT_FIELDS})
                self.assertFalse(out.exists())


class EvidenceTests(unittest.TestCase):
    def test_clarification_selectors(self):
        with (ROOT / "work/01_first/results/first/overall.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        expected = {(regime, arm): (60 if (regime, arm) == ("stress", "raw") else 96, 132)
                    for regime in ("primary", "stress", "full_history") for arm in ("raw", "ledger")}
        self.assertEqual(len(rows), 6)
        self.assertEqual({(r["regime"], r["arm"]): (int(r["useful"]), int(r["n"])) for r in rows}, expected)
        with (ROOT / "work/06_followup/results/policy_actual_actions.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["policy"] == "tuned_rule"]
        self.assertEqual((len(rows), len({r["case"] for r in rows}),
                          sum(int(r["verified"]) for r in rows), sum(int(r["calls"]) for r in rows)),
                         (240, 240, 136, 1594))

    def test_pinned_archive_and_visible_members(self):
        archive = ROOT / "work/06_followup/inputs/calendar-runtime.zip"
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), runtime.ARCHIVE_SHA256)
        with zipfile.ZipFile(archive) as pack:
            for name in ("src/scoring.py", "src/bootstrap.py", "src/integrated_trials.py"):
                self.assertEqual(pack.read(name), (ROOT / "work/05_boundary" / name).read_bytes())
            self.assertEqual(hashlib.sha256(pack.read("src/scoring.py")).hexdigest(), runtime.SCORING_SHA256)


if __name__ == "__main__":
    unittest.main()
