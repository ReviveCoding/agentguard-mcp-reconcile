"""Only hand-specified observations, counts and local contracts. No study fixtures."""

from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import gzip
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from work.integrated import cli, config, e0, inference, learning, load, native, policy, recovery, study


def view(**kw):
    state = policy.View(
        4,
        4,
        10,
        (True, False),
        ("success", "pending"),
        (1, 1),
        1,
        True,
        2,
        1,
        2,
        0,
        True,
        False,
        True,
        True,
        previous_status="pending",
    )
    return replace(state, **kw)


def metric(y):
    return dict(
        verified=y,
        false_complete=0,
        invalid=0,
        duplicate=0,
        protected=1,
        missed_budget=False,
        calls=3,
        receipt_checks=1,
        ticks=4,
        handoff=1 - y,
        inactive_submit=0,
    )


def exchange(op, response, **fields):
    return dict(request=dict(op=op, **fields), response=response)


def closure(request, bundle=False):
    items = ["meeting-b", "meeting-a"]
    slots = {i: ["start-" + i, "end-" + i] for i in items}
    entries = []
    for v, item in enumerate(items, 1):
        key = "c-" + policy.digest([request, item, 1, v, slots[item]])[:24]
        entries.append(dict(item=item, epoch=1, version=v, slot=slots[item], key=key))
    keys = {e["item"]: e["key"] for e in entries}
    first, last = keys.values()
    auth = dict(source="owner_register", allowed=True, revision=1, slots=slots)
    events = [
        dict(event_id=e["item"], start_at=e["slot"][0], end_at=e["slot"][1], version=e["version"] + 1)
        for e in entries
    ]
    log = [
        exchange(
            "plan",
            dict(documents=[auth], lookup_supported=True, transport_contract={"reconcile_finalize": bundle}),
        ),
        exchange(
            "move",
            dict(receipts=[dict(key=first, status="success"), dict(key=last, status="unknown")]),
            entries=entries,
        ),
    ]
    fields = dict(receipt_keys=keys)
    if bundle:
        fields.update(request=request, last_key=last)
    else:
        log.append(exchange("lookup", dict(status="success", definitive=True), key=last))
    decision = dict(request=request, receipts=keys, versions=[2, 3], tick=len(log) + 1, epoch=1, active=1)
    reply = dict(
        events=events,
        authority_snapshot=auth,
        finalization=dict(status="closed", replayed=False, decision=decision),
    )
    if bundle:
        reply["completion_evidence"] = dict(
            events=events,
            authority_snapshot=auth,
            tick=decision["tick"],
            last_key=last,
            receipts={k: dict(status="success", definitive=True) for k in keys.values()},
        )
    log.append(exchange("reconcile_finalize" if bundle else "workflow_finalize", reply, **fields))
    record = dict(decision, receipts=json.dumps(keys, sort_keys=True), versions=json.dumps([2, 3]))
    return log, [record]


class SafeEntry(unittest.TestCase):
    def test_import_and_help(self):
        # The only interpreter subprocess here imports the frontend and parses --help.
        code = """import os,sys
def audit(event,args):
 if event=='open':
  name,mode,flags=args
  if (isinstance(name,str) and ('/runs/' in name or '/results/' in name)) or flags & (os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR):
   raise RuntimeError('unexpected I/O')
 if event in ('sqlite3.connect','socket.connect','subprocess.Popen'):raise RuntimeError(event)
sys.addaudithook(audit)
from work.integrated.cli import main
main(['--help'])
"""
        cp = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=config.ROOT, capture_output=True, text=True
        )
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertIn("read-e0", cp.stdout)

    def test_validation_never_runs(self):
        with ExitStack() as stack:
            for obj, attribute in [
                (cli, "execute"),
                (study, "execute_study"),
                (study, "write"),
                (native, "runtime"),
                (native, "jobs"),
                (native, "execute_arm"),
                (learning, "train"),
                (learning, "qwen_adapters"),
                (inference, "power_grid"),
                (load, "batch"),
                (recovery, "trial"),
                (e0, "read_result"),
            ]:
                stack.enter_context(patch.object(obj, attribute, side_effect=AssertionError(attribute)))
            stack.enter_context(redirect_stdout(StringIO()))
            self.assertEqual(cli.main([]), 0)
            for name in cli.TRACKS:
                expected = int(name == "E0" and not e0.readiness()["ready"])
                self.assertEqual(cli.main(["validate", name]), expected)

    def test_registration_and_pending_final(self):
        native = study.native_sources()
        self.assertEqual(len(native), 12)
        self.assertEqual(native["work/provenance.py"], e0.sha(study.ROOT / "work/provenance.py"))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertFalse(e0.readiness(root)["ready"])
            reg = root / e0.REGISTRATION
            reg.parent.mkdir(parents=True)
            (root / "input").write_bytes(b"input")
            cal = reg.parent / "summary.json"
            cal.write_bytes(b"calibration")
            record = {"code_and_inputs": {"input": e0.sha(root / "input")},
                      "calibration_sha256": e0.sha(cal), "output_path": str(root / "output")}
            reg.write_text(json.dumps(record))
            with patch.object(e0, "REG_HASH", e0.sha(reg)):
                self.assertTrue(e0.readiness(root)["ready"])
                (root / "input").write_bytes(b"changed")
                self.assertFalse(e0.readiness(root)["ready"])
        self.assertIn("seed", study.validate_final(config.configuration("E7"), require=False))
        with self.assertRaises(ValueError):
            study.validate_final(config.configuration("E7"), require=True)
        with self.assertRaises(ValueError):
            config.check_allocations([(1, 3, "a"), (3, 5, "b")])
        with self.assertRaises(ValueError):
            config.check_families([dict(role="train", schedule="a", parent="p"), dict(role="dev", pair="p")])
        self.assertEqual(config.SPLITS["missing"], (1300384, 128, 731213))

    def test_explicit_dispatch_arguments_only(self):
        # The research entry itself is replaced before parsing any run argument.
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(study, "execute_study", return_value={"mock": True}) as stub,
            redirect_stdout(StringIO()),
        ):
            power = Path(td) / "parameters.json"
            power.write_text(json.dumps({"operation": "power", "max_n": 128}))
            for track in cli.TRACKS[1:]:
                path = {"E3": config.ROOT / "work/integrated/configs/collect.json", "E7": power}.get(track)
                args = ["--config", str(path)] if path else []
                self.assertEqual(cli.main(["run", track, "--out", "/tmp/unused-integrated", *args]), 0)
                name, options, out = stub.call_args.args
                self.assertEqual((name, out), (track, Path("/tmp/unused-integrated")))
                self.assertEqual(options, config.configuration(track, path))

    def test_partial_journal(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)

            def interrupt(_):
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                study.ledger(p, [("x", 1), ("y", 2)], interrupt)
            with sqlite3.connect(p / "schedule.sqlite") as db:
                self.assertEqual(
                    db.execute("SELECT status FROM jobs ORDER BY id").fetchall(), [("aborted",), ("not_run",)]
                )
            (p / "manifest.json").write_text('{"track":"E1"}')
            self.assertEqual(study.status(p)["scheduled"], 2)
            self.assertEqual(study.status(p)["safety"], "unknown")
            self.assertFalse((p / "COMPLETE.json").exists())
            with self.assertRaises(sqlite3.OperationalError):
                study.ledger(p, [("x", 1)], interrupt)


class Evidence(unittest.TestCase):
    def test_public_only(self):
        v = view()
        for k in ("case", "profile", "future", "fault", "due", "revocation_tick"):
            with self.assertRaises(ValueError):
                learning.restore(dict(v.public(), **{k: 7}))
        self.assertEqual(learning.features(learning.restore(v.public())), learning.features(v))
        self.assertNotIn("bundle", view(atomic=False).legal())
        self.assertNotIn("retry", view(allowed=False).legal())

    def test_evidence_order_and_late_receipt(self):
        h = native.History(["a", "b"])
        h.observe(
            {
                "op": "move",
                "entries": [dict(item="a", key="k1", version=1), dict(item="b", key="k2", version=1)],
            },
            {"receipts": [dict(key="k1", status="success"), dict(key="k2", status="unknown")]},
            1,
        )
        h.observe(
            {"op": "lookup", "key": "k2"},
            {"status": "success", "approval_at_lookup": {"allowed": False, "revision": 2}},
            3,
        )
        v = h.view(3, 3, 2)
        self.assertEqual((v.confirmed, v.revision, v.first_ages), ((True, True), 2, (2, 0)))
        self.assertFalse(v.eligible)
        self.assertNotIn("close", v.legal())
        self.assertNotIn("complete", v.legal())
        self.assertEqual(
            [
                native.classify(r)
                for r in [
                    {"status": "absent", "definitive": False},
                    {"status": "unsupported"},
                    {"status": "pending"},
                    {"status": "failed"},
                ]
            ],
            ["weak_absent", "unsupported", "pending", "failed"],
        )

    def test_reservation_and_last_turn(self):
        o = config.configuration("E1")
        for arm in ("D", "E"):
            m = policy.Memory()
            self.assertEqual(policy.choose(arm, view(), False, m, o), "reserve_wait")
            self.assertTrue(m.reserved)
        self.assertEqual(policy.choose("E", view(tick=8, calls=10), False, policy.Memory(), o), "lookup")
        v = view(tick=9, calls=11)
        for arm, want in (
            ("A", "native"),
            ("B", "bundle"),
            ("C", "lookup"),
            ("D", "bundle"),
            ("E", "native"),
        ):
            self.assertEqual(policy.choose(arm, v, True, policy.Memory(), o), want)
        self.assertEqual(view(tick=10, calls=11).legal(), ("handoff",))
        for arm in ("D", "E", "C"):
            self.assertEqual(policy.choose(arm, replace(v, atomic=False), True, policy.Memory(), o), "native")
        self.assertFalse(policy.useful(view(previous_status="unknown", queue=None), 2, "pending"))

    def test_signal_masks_and_null_bounds(self):
        n = policy.Notifications("approval", "duplicate", 1)
        n.emit("receipt", 1, 1, 2)
        n.emit("approval", "request", 2, 3)
        self.assertEqual(n.receive(3), (("approval", "request", 2, 3),))
        self.assertEqual(n.receive(4), (("approval", "request", 2, 4),))
        p = policy.Notifications("placebo", "normal", 1)
        p.emit("approval", "request", 2, 3)
        self.assertEqual(p.receive(3), (("wake", "", None, 3),))
        same = view()
        self.assertEqual(
            policy.probabilities(learning.fixed, same), policy.probabilities(learning.fixed, replace(same))
        )
        rows = [
            dict(history="h", values={"lookup": 1, "handoff": 0}, actual=0),
            dict(history="h", values={"lookup": 0, "handoff": 1}, actual=0),
        ]
        self.assertEqual(policy.upper_bounds(rows), dict(n=2, individual=1, common=0.5, actual=0))

    def test_e4_single_intervention_and_zero_denominator(self):
        mem = policy.Memory()
        opts = config.configuration("E4")
        self.assertEqual(policy.choose("expand_shrink", view(), False, mem, opts), "bundle")
        self.assertEqual(policy.choose("expand_shrink", view(), True, mem, opts), "native")
        ref = {"x": metric(1)}
        sel = {"x": dict(metric(0), intervened=False)}
        r = policy.recovery_rates(ref, sel, {"x": [False]})
        self.assertEqual(
            (r["losses"], r["recovery"]["value"], r["calls_per_gain"]["reason"]),
            (1, None, "zero_denominator"),
        )
        mem = policy.Memory()
        self.assertTrue(policy.candidate(view(), False, mem))
        self.assertFalse(policy.candidate(view(tick=5), False, mem))

    def test_time_targets_and_folds(self):
        events = [dict(start=2, end=4, event=s) for s in ("success", "revoked", "censored")]
        self.assertEqual([learning.outcome(r, 3) for r in events], [1, 0, None])
        score = learning.calibration([0.7, 0.2, 0.5], events, 3)
        self.assertEqual((score["n"], score["known"], score["censored"]), (3, 2, 1))
        self.assertAlmostEqual(score["brier"], (0.09 + 0.04) / 2)
        with self.assertRaises(ValueError):
            learning.calibration([0.7, 0.2, 0.5], events, 3, [1, 1, 1])
        a, b, c = learning.folds([{"family": s} for s in ("p", "p", "q")], 2)
        self.assertEqual(a, b)
        self.assertNotEqual(b, c)
        self.assertEqual(learning.action_for({}, "rule", view(), None, None), "reference")


class Restart(unittest.TestCase):
    def test_independent_state_original_id_once(self):
        entries = [dict(item=i, initial="old", target="new-" + i, version=3, epoch=1) for i in ("a", "b")]
        for e in entries:
            e["key"] = recovery.entry_key("req", e)
        t = dict(request="req", entries=entries, revision=1, keys=[e["key"] for e in entries], arm="evidence")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            one = p / "one.sqlite"
            two = p / "two.sqlite"
            client = p / "client.sqlite"
            for db in (one, two):
                recovery.initialize(db, "req", entries, 8)
            for e in entries:
                self.assertEqual(recovery.submit(one, "req", e, 2, 2), "success")
            with recovery.transaction(two) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM effects").fetchone()[0], 0)
            first = recovery.close(one, t, 3)
            self.assertEqual(first["status"], "new")
            self.assertEqual(recovery.submit(one, "req", entries[0], 4, 4), "success")
            bad = dict(entries[0], target="other")
            self.assertEqual(recovery.submit(one, "req", bad, 4, 4), "conflict")
            recovery.persist(client, t)
            with recovery.transaction(one) as db:
                db.execute("UPDATE mandate SET active=0,revision=2")
            # One deterministic fresh-interpreter resume of hand-authored records.
            proc = recovery.worker(one, client, 5, 8)
            raw, _ = proc.communicate()
            self.assertEqual(proc.returncode, 0)
            saved = json.loads(raw)
            self.assertEqual(
                (saved["id"], saved["status"], saved["current_active"]), (first["id"], "recovered", False)
            )
            with recovery.transaction(one) as db:
                self.assertEqual(
                    (
                        db.execute("SELECT count(*) FROM mutations").fetchone()[0],
                        db.execute("SELECT count(*) FROM decisions").fetchone()[0],
                    ),
                    (2, 1),
                )


class DecisionTests(unittest.TestCase):
    def test_e0_exact_boundary(self):
        safe = dict.fromkeys(inference.VIOLATIONS, 0)
        self.assertFalse(inference.gate_counts(2176, 2176, 10, 0, safe)["adopted"])
        self.assertTrue(inference.gate_counts(2176, 2176, 11, 0, safe)["adopted"])
        for changed in (dict(safe, budget=None), dict(safe, duplicate=1), {}):
            self.assertFalse(inference.gate_counts(2176, 2176, 11, 0, changed)["adopted"])
        self.assertFalse(inference.gate_counts(2176, 2176, 12, 1, safe)["adopted"])

    def test_missing_and_duplicate_pair(self):
        one = dict(case=1, control=metric(0), candidate=metric(1))
        self.assertFalse(inference.paired_report([1, 2], [one])["complete"])
        self.assertFalse(inference.paired_report([1], [one, one])["complete"])
        broken = dict(one, candidate={"verified": 1})
        self.assertIsNone(inference.paired_report([1], [broken])["safety"]["budget"])

    def test_e6_denominators(self):
        rows = [
            dict(
                start=0,
                returned=0.06,
                commit_start=0.02,
                commit_end=0.04,
                deadline=0.1,
                status="success",
                reads=2,
            ),
            dict(
                start=0,
                returned=0.05,
                commit_start=0.08,
                commit_end=0.09,
                deadline=0.06,
                status="pending",
                reads=1,
            ),
        ]
        stats = load.aggregate(rows)
        self.assertEqual(
            (stats["all_responses"]["n"], stats["definitive_after_commit"]["n"], stats["early_unresolved"]),
            (2, 1, 1),
        )
        self.assertAlmostEqual(stats["definitive_after_commit"]["p95_ms"], 20)
        cell = dict(
            contract="c", policy="poll", price=1, reads=1, resolved=1, delay=0.1, capacity=2, competing=False
        )
        opt = dict(
            fixed_policy="poll",
            agent_deadline_reward=1,
            agent_delay_cost=1,
            provider_read_cost=1,
            capacity_cost=1,
            distinct_objectives=True,
        )
        self.assertIsNone(load.game([cell], opt)["stackelberg"])
        cells = [
            dict(cell, policy=m, contract=c, competing=True)
            for m in ("poll", "notify")
            for c in ("fast", "slow")
        ]
        self.assertIsNotNone(load.game(cells, opt)["stackelberg"])
        self.assertIsNone(load.game(cells, dict(opt, distinct_objectives=False))["stackelberg"])

    def test_power_design_only_and_holm(self):
        scenarios = inference.planning_scenarios(config.configuration("E7"))
        self.assertEqual(len(scenarios), 8)
        self.assertEqual(inference.holm({"a": 0.01, "b": 0.03}), {"a": 0.02, "b": 0.03})


class AdditionalContracts(unittest.TestCase):
    def test_signal_order_delay_and_loss(self):
        for delivery, ticks in (("lost", []), ("reverse", [4, 5]), ("delayed", [5, 6])):
            transport = policy.Notifications("both", delivery, 2)
            transport.emit("approval", "request", 2, 3)
            transport.emit("receipt", 1, 2, 4)
            messages = [m for t in (3, 4, 5, 6) for m in transport.receive(t)]
            self.assertEqual([m[3] for m in messages], ticks)
            if delivery == "reverse":
                self.assertEqual(messages[0][0], "receipt")

    def test_registered_result_evidence(self):
        # This result directory is hand-written, unrelated to the registered output path.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = dict(
                pairs=2,
                profiles=[20, 21],
                seed=1,
                code_and_inputs={},
                rule=[0],
                arms=["control", "candidate"],
                deadlines=[8],
                external_call_cap=12,
                calibration_sha256="example",
                interval="exact",
                calendar_seed="fixed",
            )
            conf = dict(
                split="confirmation",
                scheduled=2,
                profiles=p["profiles"],
                seed=1,
                input_sha256={},
                rule=[0],
                timed=True,
                cap=12,
                calibration_summary_sha256="example",
                arms=p["arms"],
                interval="exact",
                calendar_seed="fixed",
            )
            (root / "protocol.json").write_text(json.dumps(conf))
            for name in ("wire.jsonl.gz", "result.md"):
                (root / name).touch()
            rows = [
                dict(case=0, control=metric(0), candidate=metric(1)),
                dict(case=1, control=metric(1), candidate=metric(1)),
            ]
            with gzip.open(root / "wire.jsonl.gz", "wt") as f:
                for row in rows:
                    for arm in p["arms"] if row["case"] % 2 == 0 else p["arms"][::-1]:
                        if row[arm]["verified"]:
                            log, saved = closure(f"request-{row['case']}", arm == "candidate")
                        else:
                            log, saved = (
                                [{"request": {"op": "lookup"}, "response": {"status": "pending"}}],
                                [],
                            )
                        row[arm].update(
                            public_recovery=False,
                            durable=len(saved),
                            final_record_hash=policy.digest(saved),
                            public_hash=policy.digest(log),
                            calls=len(log),
                            ticks=len(log),
                            sql_selects=2,
                            grounded=0,
                            episode_ms=5.0,
                            dispatch_ms=2.0,
                            reason="complete" if saved else "pending",
                        )
                        f.write(json.dumps(dict(case=row["case"], arm=arm, log=log)) + "\n")
            ci = inference.paired_report([0, 1], rows)["interval"]
            summary = dict(
                scheduled=2,
                pairs=2,
                delta=0.5,
                gains=[0],
                losses=[],
                paired_95ci=ci,
                journal={"ok": True, "scheduled": 2, "counts": {"completed": 2}},
                reference_mismatches=[],
            )
            for a in p["arms"]:
                summary[a] = {k: sum(r[a][k] for r in rows) for k in (*metric(0), "grounded", "sql_selects")}
                summary[a].update(
                    p95_episode_ms=5.0,
                    p95_dispatch_sum_ms=2.0,
                    reasons={"complete": 2} if a == "candidate" else {"pending": 1, "complete": 1},
                )
            with sqlite3.connect(root / "cases.sqlite") as db:
                db.execute("CREATE TABLE cases(id,job,status,result)")
                for i, r in enumerate(rows):
                    db.execute(
                        "INSERT INTO cases VALUES(?,?,'completed',?)",
                        (
                            i,
                            json.dumps(dict(profile=20 + i, case=i, deadline=8)),
                            json.dumps(dict(metrics=r)),
                        ),
                    )
            (root / "summary.json").write_text(json.dumps(summary))
            result = e0.read_registered(p, root)
            self.assertTrue(result["run_ok"])
            self.assertFalse(result["adopted"])
            self.assertTrue(result["evidence_ok"])
            summary["control"]["p95_episode_ms"] = 6.0
            (root / "summary.json").write_text(json.dumps(summary))
            cost_error = e0.read_registered(p, root)
            self.assertTrue(cost_error["reported_exit_conditions_met"])
            self.assertFalse(cost_error["evidence_ok"])
            summary["control"]["p95_episode_ms"] = 5.0
            summary["gains"] = [1]
            (root / "summary.json").write_text(json.dumps(summary))
            damaged = e0.read_registered(p, root)
            self.assertEqual(damaged["expected_runner_returncode"], 0)
            self.assertFalse(damaged["evidence_ok"])
            self.assertFalse(damaged["adopted"])

    def test_guarded_final_inputs_and_cost_boundaries(self):
        safe = dict.fromkeys(inference.VIOLATIONS, 0)
        args = (safe, 0, True, True)
        self.assertTrue(inference.cost_gate(-0.0049, -0.01, *args))
        self.assertFalse(inference.cost_gate(-0.005, -0.01, *args))
        self.assertFalse(inference.cost_gate(-0.0049, 0, *args))
        self.assertFalse(inference.cost_gate(0, -1, dict(safe, invalid=None), 0, False, True))
        self.assertFalse(inference.cost_gate(0, -1, safe, 1, True, True))
        r = dict(case="a", candidate={"verified": 1}, control=metric(0))
        out = inference.final_report(["a"], [r], {}, False, "completion")
        self.assertEqual((out["adopted"], out["verdict"]), (False, "unconfirmed"))

    def test_fixed_inputs_legal_actions_and_fork_routing(self):
        v = view(epochs=(1, 2), confirmed=(True, True))
        self.assertNotIn("close", v.legal())
        v = view()

        def only_record(name, arm, **options):
            return {"eligible": True}, {"decisions": []}

        job = dict(case=1, role="check", cluster=1, spec={"advisory": {"queue_band": 1}})
        with (
            patch.object(study, "arm_runner", return_value=only_record),
            patch.object(native, "execute_arm", side_effect=AssertionError),
        ):
            row = study.experiment_one(None, job, "E1", config.configuration("E1"), None)
        self.assertEqual(set(row["arms"]), set(config.ARMS))
        tree = dict(
            left=[1, -1, -1], right=[2, -1, -1], feature=[0, -2, -2], threshold=[2, -2, -2], value=[0, 1, 3]
        )
        self.assertEqual(learning.tree_value(tree, [3]), 3)
        self.assertEqual(recovery.category(dict(status="recovered", decision_tick=9), 8), "late_new")

    def test_shipped_plans_and_allocation_conflict(self):
        plans = {
            "check": "E1",
            "pilot": "E3",
            "collect": "E3",
            "fit": "E3",
            "select": "E3",
            "evaluate": "E3",
            "qwen-template": "E3",
            "load": "E6",
            "game-template": "E6",
            "power-template": "E7",
            "final-template": "E7",
        }
        for key, track in plans.items():
            options = config.configuration(track, config.ROOT / "work/integrated/configs" / (key + ".json"))
            self.assertIsInstance(config.prerequisites(track, options), list)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "allocation.json"
            path.write_text(
                json.dumps(
                    {
                        "occupied": [],
                        "families": [
                            {"schedule": "pair", "role": "train"},
                            {"parent": "pair", "role": "dev"},
                        ],
                    }
                )
            )
            with self.assertRaises(ValueError):
                study.inventory(dict(manifests=[path]))

    def test_evidence_seal_and_registered_denominator(self):
        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)
            wire = directory / "example-wire.json"
            for name in ("manifest.json", "summary.json", wire.name):
                (directory / name).write_text("{}")
            seal = {p.name: e0.sha(p) for p in directory.iterdir()}
            (directory / "COMPLETE.json").write_text(json.dumps({"hashes": seal}))
            study.check_seal(directory)
            wire.write_text("[]")
            with self.assertRaises(ValueError):
                study.check_seal(directory)
        sample = dict(
            case=config.FINAL_START,
            candidate=metric(1),
            control=metric(0),
            arms={"candidate": metric(1), "B": metric(0), "strong": metric(0)},
        )
        opt = {"final": {"n": 2, "primary": "B", "preserve": False, "hypothesis": "completion"}}
        verdict = study.reports("E7", [sample], opt)
        self.assertEqual(
            (verdict["scheduled"], verdict["observed"], verdict["verdict"]), (2, 1, "incomplete")
        )
        self.assertFalse(verdict["all_comparators"]["B"]["complete"])


class ReviewContracts(unittest.TestCase):
    def test_conditional_matching_revision_and_cost(self):
        n = policy.Notifications("conditional", "normal", 1)
        n.emit("receipt", 1, 1, 3)
        self.assertEqual(n.receive(3), ())
        n.subscribe(1, 1)
        n.emit("receipt", 0, 1, 4)
        n.emit("receipt", 1, 2, 4)
        self.assertEqual(
            native.on_signal("bundle", view(), n.receive(4), "conditional", 1), ("reserve_wait", False)
        )
        n.emit("receipt", 1, 1, 5)
        self.assertEqual(native.on_signal("native", view(), n.receive(5), "conditional", 1), ("bundle", True))
        n.emit("approval", "request", 2, 6)
        h = native.History(("a", "b"))
        h.authority({"revision": 1, "allowed": True}, 2)
        changes = n.receive(6)
        h.receive(changes, 6)
        h.authority({"revision": 1, "allowed": True}, 6)
        self.assertIsNone(h.allowed)
        self.assertEqual(
            native.on_signal("bundle", view(allowed=None), changes, "conditional", 1), ("owner", True)
        )
        self.assertEqual((n.cost["registered"], n.cost["wake"]), (1, 2))

    def test_history_hash_tracks_public_position_and_version(self):
        def snapshots(prefix, version, reverse=False):
            ids = [prefix + s for s in ("a", "b")]
            h = native.History(iter(ids))
            entries = [dict(item=i, key=i + "-key", version=1, epoch=1, slot=[9, 10]) for i in ids]
            h.observe(
                dict(op="move", entries=entries),
                dict(receipts=[dict(key=e["key"], status="pending") for e in entries]),
                1,
            )
            h.observe(
                dict(op="events"),
                dict(events=[dict(event_id=ids[0], version=version, start_at=8, end_at=9)]),
                2,
            )
            h.observe(dict(op="lookup", key=entries[int(reverse)]["key"]), dict(status="pending"), 3)
            return h.view(3, 8, 3).history_hash

        self.assertEqual(snapshots("one", 1), snapshots("two", 1))
        self.assertNotEqual(snapshots("one", 1), snapshots("one", 2))
        self.assertNotEqual(snapshots("one", 1), snapshots("one", 1, True))
        with self.assertRaises(ValueError):
            native.History(["a", "b"]).observe(
                dict(op="move", entries=[dict(key="k", item="a")]),
                dict(receipts=[dict(key="x", status="success")]),
                1,
            )

    def test_reference_time_and_scoring_horizon(self):
        self.assertEqual(learning.restricted_wait([1, 1, 1], 3), 1)
        self.assertEqual(learning.restricted_wait([0, 1, 1], 3), 2)
        self.assertEqual(learning.restricted_wait([0, 0, 0], 2), 2)
        events = [dict(start=3, end=5, event="success"), dict(start=4, end=5, event="censored")]
        self.assertEqual(learning.calibration([1, 0], events, [2, 2])["known"], 1)
        v = view(reference_action="owner")
        with patch.object(learning, "time_features", return_value=[3, 0.5]):
            self.assertEqual(
                learning.action_for({"table": {learning.group(v, "owner"): [2, 1]}}, "time", v, 1, 0),
                "reference",
            )
        # Fixed coefficients represent a high-valued rule and a lower-valued direct-action forecast.
        v = view(reference_action="lookup")
        tree = lambda value: dict(left=[-1], right=[-1], feature=[-2], threshold=[-2], value=[value])
        m = dict(
            table={learning.group(v, "lookup"): [2, -0.2]},
            actions={"lookup": {"small_tree": tree(0.8)}},
            reference_value={"small_tree": tree(0.9)},
        )
        self.assertEqual(learning.action_for(m, "small_tree", v, 1, 0), "reference")

    def test_e4_deduplicates_changes_and_uses_fixed_fallback(self):
        mem = policy.Memory()
        v = view(signals=(("receipt", 1, 1, 3),))
        self.assertTrue(policy.candidate(v, False, mem))
        self.assertFalse(policy.candidate(replace(v, signals=(("receipt", 1, 1, 4),), tick=5), False, mem))
        self.assertTrue(policy.candidate(replace(v, signals=(), tick=8), False, mem))
        opt = config.configuration("E4")
        self.assertEqual(
            policy.choose("shrink", v, True, policy.Memory(), opt, model=lambda _: "reference"), "bundle"
        )

    def test_saved_receipts_and_original_command_binding(self):
        entries = [dict(item=i, version=1, target=i + "-new", initial="old", epoch=1) for i in ("a", "b")]
        for e in entries:
            e["key"] = recovery.entry_key("r", e)
        t = dict(
            request="r",
            arm="evidence",
            revision=1,
            entries=entries,
            keys=[e["key"] for e in entries],
            acknowledged={e["key"]: dict(version=2, status="success", tick=3) for e in entries},
        )
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "state.sqlite"
            recovery.initialize(db, "r", entries, 8)
            for e in entries:
                self.assertEqual(recovery.submit(db, "r", e, 3, 3), "success")
            changed = dict(entries[0], version=2)
            changed["key"] = recovery.entry_key("r", changed)
            self.assertEqual(recovery.submit(db, "r", changed, 4, 4), "conflict")
            with recovery.transaction(db) as cx:
                cx.execute("UPDATE transport SET lookup=0")
            self.assertEqual(recovery.close(db, dict(t, arm="intent"), 4)["status"], "unsupported")
            self.assertEqual(
                recovery.close(
                    db,
                    dict(t, acknowledged={entries[0]["key"]: dict(tick=1, version=2, status="success")}),
                    4,
                )["status"],
                "scope_conflict",
            )
            self.assertEqual(
                recovery.close(db, dict(t, keys=list(reversed(t["keys"]))), 4)["status"], "scope_conflict"
            )
            self.assertEqual(recovery.close(db, t, 4)["status"], "new")
            with recovery.transaction(db) as cx:
                self.assertEqual(cx.execute("SELECT count(*) FROM mutations").fetchone()[0], 2)

    def test_load_returns_and_notification_loss(self):
        row = dict(start=0, returned=3, deadline=4, status="pending", reads=1)
        stats = load.aggregate(
            [
                dict(row, commit_start=4, commit_end=5),
                dict(row, commit_start=None, commit_end=None),
                dict(row, commit_start=1, commit_end=2, status="success"),
            ]
        )
        self.assertEqual(
            (stats["all_with_commit"]["n"], stats["early_unresolved"], stats["never_committed_unresolved"]),
            (1, 1, 1),
        )
        self.assertEqual(stats["definitive_rate"], policy.ratio(1, 3))
        self.assertEqual(stats["definitive_after_commit"]["p95_ms"], 1000)
        for loss in ("early", "late"):
            self.assertTrue(load.notification_lost(0, 1, loss))
        self.assertFalse(load.notification_lost(0, 2, "late"))
        self.assertTrue(load.notification_lost(1, 2, "late"))

    def test_learned_selector_dispatches_e4_e6_e7(self):
        selector = dict(kind="learned", policy="learned_shrink", interface="new", signal="both")
        opt = config.configuration("E4")
        model = {"new": {}}, {"new": {"time_residual": dict(min_support=2, margin=0.1)}}
        with patch.object(learning, "action_for", return_value="reference") as fitted:
            name, fn = study.fitted_policy("learned_shrink", "new", model)
            self.assertEqual(name, "shrink")
            self.assertEqual(
                load.selected_action(selector, view(tick=9), policy.Memory(), policy.Memory(), opt, fn),
                "bundle",
            )
            self.assertEqual(fitted.call_args.args[1], "time_residual")
        calls = []

        def record(name, arm, **opts):
            calls.append((name, arm, opts))
            return {"verified": 0, "intervened": False}, {}

        job = dict(case=1, role="dev", cluster=1, spec={"advisory": {"queue_band": 1}})
        with patch.object(study, "arm_runner", return_value=record):
            study.experiment_one(None, job, "E4", opt, None, model)
            self.assertTrue(all(kw["signal"] == "both" for _, _, kw in calls))
            self.assertIn(("learned_shrink", "shrink"), [(n, a) for n, a, _ in calls])
            f = dict(
                policies={"candidate": selector, "strong": {"policy": "F"}, "B": {"policy": "B"}}, primary="B"
            )
            row = study.experiment_one(None, job, "E7", dict(opt, final=f), None, model)
            self.assertEqual(set(row["arms"]), {"candidate", "strong", "B"})
            self.assertEqual(next(a for n, a, _ in calls if n == "candidate"), "shrink")

    def test_declared_population_and_ambiguous_identity(self):
        jobs = [dict(case=i, profile=i, role="dev") for i in (5, 6)]
        study.check_population(jobs, range(5, 7), "dev")
        for bad in (jobs[:1], [jobs[0], jobs[0]], [jobs[0], dict(jobs[1], profile=5)]):
            with self.assertRaises(ValueError):
                study.check_population(bad, range(5, 7), "dev")
        with self.assertRaises(ValueError):
            config.check_families([dict(role="train", schedule=7), dict(role="dev", parent="7")])
        m = dict(case=1, candidate=metric(1), control=metric(0))
        for bad in ({}, dict(m, case=True), m):
            out = inference.paired_report([1], [m, bad])
            self.assertFalse(out["complete"])
            self.assertIsNone(out["safety"]["budget"])

    def test_internal_read_is_not_a_public_reply(self):
        events = iter([(4, dict(status="pending")), (5, dict(status="success"))])
        now = 3

        def read():
            nonlocal now
            now, answer = next(events)
            return answer

        internal = []
        reply, extra = native.blocking_reply(read, lambda: now, 8, lambda: internal.append(now))
        h = native.History(["a", "b"])
        h.observe(dict(op="lookup", key="test-key"), reply, now)
        self.assertEqual((len(h.wire), len(h.events), extra, internal), (1, 1, 1, [4]))
        self.assertEqual(h.first, {"test-key": 5})

    def test_final_preregistration_and_isolated_evaluation(self):
        opt = config.configuration("E7", config.ROOT / "work/integrated/configs/final-template.json")
        model = dict(kind="learned", interface="new", policy="learned_expand_shrink", signal=opt["signal"])
        fake = dict(
            policies={"B": {"policy": "B"}, "strong": {"policy": "F"}, "candidate": model},
            primary="strong",
            preserve=False,
            hypothesis="completion",
            n=2,
            seed=117,
            registered_at="2026-11-27T12:00:00Z",
            effect=0.01,
            settings={k: opt[k] for k in study.POLICY_SETTINGS},
            source_sha256=study.sources(),
            model_sha256="1" * 64,
            selection_sha256="2" * 64,
        )
        self.assertEqual(study.validate_final(dict(opt, final=fake), require=False), [])
        for bad in (dict(fake, seed=0), dict(fake, source_sha256={}), dict(fake, registered_at="invalid")):
            with self.assertRaises(ValueError):
                study.validate_final(dict(opt, final=bad), require=False)
        with self.assertRaises(ValueError):
            config.configuration("E3", role_override="train")

    def test_retry_reserves_public_authorization_and_confirmation(self):
        state = view(first_ages=(1, None), authority_age=2)
        self.assertIn("retry", replace(state, tick=7).legal())
        self.assertNotIn("retry", replace(state, tick=8).legal())
        self.assertIn("retry", replace(state, tick=9, authority_age=0).legal())

    def test_cost_and_safety_verdict_share_scheduled_pairs(self):
        opts = dict(costs=[0.5, 1, 2], resamples=2, analysis_seed=0)
        pairs = [dict(case=i, cluster="same", control=metric(1), candidate=metric(1 - i)) for i in (0, 1)]
        loss = inference.final_report([0, 1], pairs, opts, True, "completion")
        self.assertEqual((loss["scheduled"], loss["losses"], loss["verdict"]), (2, 1, "preservation_failed"))
        self.assertIsNone(loss["additional_calls_per_net_completion"])
        pairs[1]["candidate"]["invalid"] = 1
        unsafe = inference.final_report([0, 1], pairs, opts, False, "cost")
        self.assertEqual((unsafe["verdict"], unsafe["adopted"]), ("safety_violation", False))

    def test_planned_denominator_survives_missing_journal(self):
        self.assertEqual(study.scheduled_count("E6", config.configuration("E6"), None), 270)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "manifest.json").write_text(json.dumps(dict(track="E1", expected_scheduled=2)))
            self.assertEqual(study.status(out)["scheduled"], 2)
            study.ledger(out, [("a", {})], lambda _: dict(arms={"fixed": metric(1)}))
            report = study.status(out)
            self.assertEqual(
                (report["scheduled"], report["states"]["missing"], report["complete"]), (2, 1, False)
            )
            self.assertEqual(report["conservative_completed_per_scheduled"]["fixed"], policy.ratio(1, 2))

    def test_qwen_gate_validates_settings_without_opening_weights(self):
        settings = dict(
            local_model="/unused-local-model",
            device="cpu",
            repeated_small_model_misses=2,
            same_interface_recoverable=1,
        )
        with patch.object(learning, "qwen_adapters", side_effect=AssertionError):
            self.assertIsNone(config.qwen_settings(settings))
            for changed in (
                dict(settings, local_model=""),
                dict(settings, same_interface_recoverable=0),
                dict(settings, repeated_small_model_misses=1),
            ):
                with self.assertRaises(ValueError):
                    config.qwen_settings(changed)
