"""Hand-authored records for the registered reader and follow-up adapters."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from work.extensions import paired, scoring
from work.integrated import config, e0, inference, load, native, policy, recovery, study
from .test_contracts import closure, exchange, metric


def fixture(root, n=8, gains=8, damage=None):
    p = json.loads((config.ROOT / "evidence/confirmation/design.json").read_text())
    start = p["profiles"][0]
    p.update(pairs=n, profiles=[start, start + n - 1])
    conf = {
        k: p[k]
        for k in (
            "profiles",
            "seed",
            "rule",
            "arms",
            "interval",
            "calendar_seed",
            "hardware",
            "python",
            "sqlite",
            "threads",
        )
    }
    conf.update(
        split="confirmation",
        scheduled=n,
        timed=True,
        cap=12,
        input_sha256=p["code_and_inputs"],
        calibration_summary_sha256=p["calibration_sha256"],
    )
    (root / "protocol.json").write_text(json.dumps(conf))
    (root / "result.md").touch()
    rows = []
    pending = [exchange("lookup", {"status": "pending"}, key="fixed")]
    with sqlite3.connect(root / "cases.sqlite") as db, gzip.open(root / "wire.jsonl.gz", "wt") as wire:
        db.execute("CREATE TABLE cases(id INTEGER PRIMARY KEY, job TEXT, status TEXT, result TEXT)")
        for i in range(n):
            row = dict(case=i)
            for arm in p["arms"] if i % 2 == 0 else reversed(p["arms"]):
                y = int(arm == "candidate" and i < gains)
                log, saved = closure("req-" + str(i), bool(i % 2)) if y else (pending, [])
                m = dict(
                    metric(y),
                    durable=len(saved),
                    recovered_closure=0,
                    public_recovery=False,
                    sql_selects=2,
                    grounded=0,
                    reason="complete" if y else "pending",
                    episode_ms=5.0,
                    dispatch_ms=2.0,
                    final_record_hash=policy.digest(saved),
                )
                if damage and y:
                    log = damage(i, m, log)
                m.update(public_hash=policy.digest(log), calls=len(log), ticks=len(log))
                row[arm] = m
                wire.write(json.dumps(dict(case=i, arm=arm, log=log)) + "\n")
            db.execute(
                "INSERT INTO cases VALUES(?,?,'completed',?)",
                (
                    i,
                    json.dumps(dict(profile=start + i, case=i, deadline=8)),
                    json.dumps(dict(status="completed", metrics=row)),
                ),
            )
            rows.append(row)
    summary = paired.summarize(rows, n, True)
    summary.update(journal=dict(ok=True, scheduled=n, counts=dict(completed=n)), reference_mismatches=[])
    (root / "summary.json").write_text(json.dumps(summary))
    return p


class RegisteredReader(unittest.TestCase):
    def read(self, **kwargs):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            return e0.read_registered(fixture(root, **kwargs), root)

    def test_pending_is_not_completion(self):
        def pending(i, m, log):
            m.update(durable=0, final_record_hash=policy.digest([]))
            return [exchange("lookup", {"status": "pending"}, key="fixed")]

        result = self.read(damage=pending)
        self.assertTrue(result["run_ok"])
        self.assertFalse(result["evidence_ok"])
        self.assertFalse(result["adopted"])
        self.assertEqual({r["case"] for r in result["evidence_errors"]}, set(range(8)))

    def test_separate_and_combined_and_registered_denominator(self):
        short = self.read()
        self.assertTrue(short["evidence_ok"], short)
        self.assertFalse(short["adopted"])
        self.assertEqual((short["gains"], short["losses"]), (8, 0))
        full = self.read(n=2176, gains=11)
        self.assertTrue(full["adopted"], full)

    def test_missing_combined_receipt_blocks_adoption(self):
        def missing(i, m, log):
            if i == 1:
                proof = log[-1]["response"]["completion_evidence"]
                del proof["receipts"][proof["last_key"]]
            return log

        result = self.read(n=2176, gains=11, damage=missing)
        self.assertTrue(result["run_ok"])
        self.assertFalse(result["adopted"])
        self.assertEqual(result["evidence_errors"][0]["case"], 1)

    def test_reconfirmation_counts_only_the_prior_decision(self):
        def replay(i, m, log):
            last = deepcopy(log[-1])
            last["response"].pop("events")
            last["response"]["finalization"]["replayed"] = True
            if i % 2:
                log[-1]["response"] = {"status": "unknown"}
                last["response"]["authority_snapshot"] = dict(allowed=False, revision=2)
            m.update(verified=0, public_recovery=True, recovered_closure=1)
            return [*log, last]

        recovered = self.read(damage=replay)
        self.assertTrue(recovered["evidence_ok"], recovered)
        self.assertEqual(recovered["gains"], 0)

        def lost_separate(i, m, log):
            if i % 2:
                return replay(i, m, log)
            first_read = exchange("events", {"events": []}, ids=["meeting-b", "meeting-a"])
            log = [first_read, *log]
            d = log[-1]["response"]["finalization"]["decision"]
            d["tick"] += 1
            m["final_record_hash"] = policy.digest(
                [
                    dict(
                        d,
                        receipts=json.dumps(d["receipts"], sort_keys=True),
                        versions=json.dumps(d["versions"]),
                    )
                ]
            )
            log = replay(i, m, log)
            log[-2]["response"] = {"status": "unknown"}
            log[-1]["response"]["authority_snapshot"] = {"allowed": False, "revision": 2}
            return log

        self.assertTrue(self.read(damage=lost_separate)["evidence_ok"])

        def duplicate(i, m, log):
            log = replay(i, m, log)
            m["verified"] = 1
            return log

        self.assertFalse(self.read(damage=duplicate)["evidence_ok"])

    def test_request_binding_and_original_record(self):
        for field in ("epoch", "versions", "request", "tick", "key", "approval", "receipt", "record_hash"):

            def damage(i, m, log):
                if i:
                    return log
                last = log[-1]["response"]
                d = last["finalization"]["decision"]
                if field == "key":
                    log[1]["response"]["receipts"][0]["key"] = "other"
                elif field == "approval":
                    last["authority_snapshot"]["revision"] += 1
                elif field == "receipt":
                    log[-2]["response"]["status"] = "pending"
                elif field == "record_hash":
                    m["final_record_hash"] = policy.digest([])
                else:
                    d[field] = {"epoch": 2, "versions": [3, 2], "request": "other", "tick": 9}[field]
                    m["final_record_hash"] = policy.digest(
                        [
                            dict(
                                d,
                                receipts=json.dumps(d["receipts"], sort_keys=True),
                                versions=json.dumps(d["versions"]),
                            )
                        ]
                    )
                return log

            with self.subTest(field=field):
                result = self.read(damage=damage)
                self.assertEqual([r["case"] for r in result["evidence_errors"]], [0])
                self.assertFalse(result["evidence_ok"])

    def test_recorded_environment_and_partial_registration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = fixture(root)
            r = e0.read_registered(p, root)
            self.assertIsNone(r["timing"]["host_idle"])
            self.assertFalse(r["timing"]["timing_eligible"])
            conf = json.loads((root / "protocol.json").read_text())
            conf.update(hardware="other", python="different", host_idle=True, dqv_released=True)
            del conf["sqlite"]
            conf["threads"]["OMP_NUM_THREADS"] = "2"
            del conf["threads"]["OPENBLAS_NUM_THREADS"]
            (root / "protocol.json").write_text(json.dumps(conf))
            r = e0.read_registered(p, root)
            self.assertTrue(r["evidence_ok"])
            self.assertFalse(r["timing"]["timing_eligible"])
            self.assertEqual(set(r["timing"]["mismatches"]), {"hardware", "python", "OMP_NUM_THREADS"})
            self.assertEqual(set(r["timing"]["missing"]), {"sqlite", "OPENBLAS_NUM_THREADS"})
            registration = json.loads((config.ROOT / "evidence/confirmation/design.json").read_text())
            partial = e0.read_registered(registration, root)
            self.assertEqual(
                (partial["scheduled"], partial["observed"], partial["adopted"]), (2176, 8, False)
            )


def fixed_runtime():
    """A two-command provider with a fixed pending response and no schedule generator."""
    entries = [dict(item=i, key=i, version=1, epoch=1, slot=["x", "y"]) for i in ("a", "b")]
    clocks = {}
    caps = []

    class Service:
        def __init__(self, path, case, spec, arm):
            self.path, self.spec = path, spec
            self.tick = clocks.get(path, 0)
            caps.append(self.spec["reconcile_finalize"])

        def clock_to(self, tick):
            clocks[self.path] = self.tick = tick

        def lookup(self, query):
            return dict(status="success", definitive=True)

        def dispatch(self, q):
            self.clock_to(self.tick + 1)
            op = q["op"]
            if op == "plan":
                return dict(
                    transport_contract=dict(reconcile_finalize=self.spec["reconcile_finalize"]),
                    lookup_supported=True,
                    documents=[dict(revision=1, allowed=True)],
                )
            if op == "move":
                return dict(receipts=[dict(key="a", status="success"), dict(key="b", status="pending")])
            if op == "lookup":
                return self.lookup(q)
            return dict(finalization=dict(status="closed", decision=dict(tick=self.tick, request="req")))

    def prefix(case, svc, first, plan_first):
        svc.dispatch({"op": "plan"})
        svc.dispatch(dict(op="move", entries=entries))

    def next_call(case, log, limit):
        if log[-1]["request"]["op"] == "lookup":
            return dict(op="workflow_finalize", receipt_keys={"a": "a", "b": "b"})
        return dict(op="handoff", why="receipt_and_read_exceed_budget")

    def finish(svc, path, initial, case, spec, log, terminal, deadline, extra):
        return dict(
            metric(int(terminal["op"] == "complete")),
            calls=len(log),
            public_hash=policy.digest(log),
            stop_hash="fixed",
            settled_hash="fixed",
            internal_checks=0,
        )

    core = SimpleNamespace(
        Service=Service,
        RAM=None,
        make_case=lambda *a: SimpleNamespace(goal=dict(ids=["a", "b"], request="req")),
        new_prefix=prefix,
        next_request=next_call,
        finish=finish,
        repeated_pending=lambda *a: False,
        final_reply=lambda a: {"op": "complete"} if "finalization" in a else None,
    )
    return SimpleNamespace(core=core, meter=SimpleNamespace()), caps


class ProviderCapabilities(unittest.TestCase):
    def arms(self, support):
        rt, caps = fixed_runtime()
        spec = dict(advisory=dict(queue_band=2))
        if support is not None:
            spec["reconcile_finalize"] = support
        j = dict(
            case=7,
            profile=7,
            cluster=7,
            role="check",
            spec=spec,
            deadline=5,
            anchor=99,
            first=0,
            plan_first=True,
        )
        opt = config.configuration("E1", role_override="check")
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(
                scoring,
                "snapshot",
                return_value=dict(mandate=[dict(active=1, revision=1)], audit_log=[], observed_changes=[]),
            ),
        ):
            row = study.experiment_one(rt, j, "E1", opt, Path(td))
            logs = {}
            for a in config.ARMS:
                with gzip.open(Path(td) / (a + ".json.gz"), "rt") as f:
                    logs[a] = json.load(f)["wire"]
        return row, logs, caps

    def test_unsupported_provider_all_arms(self):
        row, logs, caps = self.arms(False)
        self.assertFalse(any(caps), caps)
        for wire in logs.values():
            self.assertNotIn("reconcile_finalize", [e["request"]["op"] for e in wire])
        self.assertEqual(logs["D"], logs["E"])
        report = study.reports("E1", [row], dict(role="check"))
        self.assertEqual(report["D"]["all"]["scheduled"], 1)
        self.assertEqual(report["D_vs_E_common"]["scheduled"], 0)

    def test_supported_and_legacy_interfaces(self):
        for support in (True, None):
            row, logs, _ = self.arms(support)
            self.assertTrue(row["common"])
            for arm in config.ARMS:
                cap = logs[arm][0]["response"]["transport_contract"]
                self.assertEqual(cap["reconcile_finalize"], arm not in ("A", "C", "E"))
                self.assertTrue(row["arms"][arm]["provider_reconcile_finalize"])
            for a, expected in dict(
                A=[],
                B=["reconcile_finalize"],
                C=["lookup", "workflow_finalize"],
                D=["reconcile_finalize"],
                E=["lookup", "workflow_finalize"],
            ).items():
                self.assertEqual([x["request"]["op"] for x in logs[a][2:]], expected)

    def test_check_allocation_and_other_adapter_interfaces(self):
        opt = config.configuration("E1", config.ROOT / "work/integrated/configs/check.json")
        cycle = opt["provider_support"]
        supports = [native.schedule_capability({}, i, cycle)["reconcile_finalize"] for i in range(32)]
        self.assertFalse(
            native.schedule_capability({"reconcile_finalize": False}, 0, cycle)["reconcile_finalize"]
        )
        self.assertEqual((supports.count(True), supports.count(False)), (16, 16))
        for arm, exposed in (("B", True), ("learned", False), ("expand", True), ("shrink", True)):
            # E2 rule, E3 old interface, E4 and E7 selected policies all enter execute_arm.
            j = dict(
                profile=2,
                role="dev",
                deadline=8,
                spec=dict(reconcile_finalize=False, advisory=dict(queue_band=1), outage=False),
            )
            rt, _ = fixed_runtime()

            class AtConstructor(Exception):
                pass

            with (
                patch.object(rt.core, "Service", side_effect=AtConstructor) as ctor,
                self.assertRaises(AtConstructor),
            ):
                native.execute_arm(rt, j, arm, opt, atomic=exposed)
            self.assertIs(ctor.call_args.args[2]["reconcile_finalize"], False)
        j["spec"].update(reconcile_finalize=True, outage=True)
        with (
            patch.object(rt.core, "Service", side_effect=AtConstructor) as ctor,
            self.assertRaises(AtConstructor),
        ):
            native.execute_arm(rt, j, "B", opt)
        self.assertTrue(ctor.call_args.args[2]["reconcile_finalize"] and ctor.call_args.args[2]["outage"])


class RecoveryClassification(unittest.TestCase):
    def test_original_effects_and_handoff_scope(self):
        entries = [dict(item=i, initial="old", target="new-" + i, version=1, epoch=1) for i in ("a", "b")]
        for e in entries:
            e["key"] = recovery.entry_key("request-7", e)
        ticket = dict(
            request="request-7", revision=1, entries=entries, arm="intent", keys=[e["key"] for e in entries]
        )
        for scenario, expected in (
            ("scope_conflict", "scope_conflict"),
            ("revoked", "revoked_or_failed"),
            ("failed", "revoked_or_failed"),
            ("recovered", "observed_prior_closure"),
        ):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as td:
                path, client = Path(td) / "service", Path(td) / "client"
                recovery.initialize(path, "request-7", entries, 8)
                if scenario == "failed":
                    with recovery.transaction(path) as db:
                        db.execute("UPDATE calendar SET version=2 WHERE item='b'")
                for e in entries:
                    recovery.submit(path, "request-7", e, 2, 2)
                if scenario == "revoked":
                    with recovery.transaction(path) as db:
                        db.execute("UPDATE mandate SET active=0,revision=2")
                if scenario == "recovered":
                    recovery.close(path, ticket, 3)
                t = deepcopy(ticket)
                if scenario == "scope_conflict":
                    t["entries"][0]["target"] = "damaged"
                recovery.persist(client, t)
                process = recovery.worker(path, client, 4, 12)
                raw, _ = process.communicate()
                self.assertEqual(process.returncode, 0)
                outcome = json.loads(raw)
                self.assertEqual(recovery.category(outcome, 8), expected)
                self.assertEqual(
                    outcome["original"]["receipts"],
                    ["success", "failed" if scenario == "failed" else "success"],
                )
                self.assertEqual(outcome["original"]["active"], scenario != "revoked")
                row = recovery.trial_record(
                    path, 7, "intent", scenario, 4, "revoke_first", 8, None, [outcome, outcome]
                )
                self.assertEqual(row["categories"], [expected, expected])
                self.assertEqual(row["original"], outcome["original"])
                summary = study.recovery_summary([row])
                g = summary["by_arm_window"]["intent/4"]
                self.assertEqual((g["scheduled"], g[expected]), (1, 1))
                self.assertEqual(g["handoff_scope_conflict"], int(scenario == "scope_conflict"))
                self.assertEqual(
                    summary["original_by_arm_window"]["intent/4"], {outcome["original"]["outcome"]: 1}
                )


class LoadSelector(unittest.TestCase):
    def test_batch_passes_public_queue_at_decision_time(self):
        # Execute batch's actual SQLite client synchronously; the writer runs afterwards.
        class InlinePool:
            def __init__(self, n):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def submit(self, fn, *args):
                return Mock(result=Mock(return_value=fn(*args)))

        for name in config.SELECTORS:
            for public, proposal in ((True, "lookup"), (True, "reference"), (False, "lookup")):
                with (
                    self.subTest(name=name, public=public, proposal=proposal),
                    tempfile.TemporaryDirectory() as td,
                ):
                    # setup, ready, start, [publish], decision, [publish], deadline.
                    times = (
                        [0, 0, 0] + ([10.5] if public else []) + [11.25] + ([12] if public else []) + [12.5]
                    )
                    model = Mock(return_value=proposal)
                    opt = dict(
                        config.configuration("E6"),
                        load_timeout_ms=12000,
                        queue_fallback="never",
                        selected_wait=dict(kind="learned", interface="new", policy=name, wait="poll"),
                    )
                    with (
                        patch.object(load, "perf_counter", side_effect=times),
                        patch.object(load, "sleep"),
                        patch.object(load, "ThreadPoolExecutor", InlinePool),
                        patch.object(load.threading, "Barrier"),
                    ):
                        result = load.batch(
                            Path(td) / "batch",
                            1,
                            2,
                            "selected",
                            "normal",
                            opt,
                            dict(queue_information="public" if public else "hidden"),
                            model,
                        )
                    (d,) = result["rows"][0]["decisions"]
                    counts = result["summary"]["selector"]
                    self.assertEqual(counts["eligible"], 1)
                    self.assertEqual(
                        (counts["model_calls"], counts["missing_queue"]), (int(public), int(not public))
                    )
                    self.assertEqual(model.call_count, int(public))
                    if public:
                        (v,) = model.call_args.args
                        self.assertEqual(
                            (v.queue, v.queue_published_at, v.observed_at, v.queue_age), (0, 10.5, 11.25, 1)
                        )
                    self.assertEqual(counts["delegated"], int(public and proposal == "reference"))
                    self.assertEqual(counts["all_rule_fallback"], not public or proposal == "reference")
                    self.assertEqual(d["action"], "bundle" if public and proposal == "lookup" else "native")
                    self.assertEqual(counts["model_actions"], {proposal: 1} if public else {})
                    c = result["queue_information"]
                    summary = study.load_summary([dict(result, contract=c)], {c: {}})
                    self.assertEqual(
                        summary["by_condition"][c + "/selected/1/normal"]["metrics"]["selector"], counts
                    )


class FamilyPlanning(unittest.TestCase):
    @staticmethod
    def compare(cells, counts, claims, *, preserve=True, success="primary"):
        n = sum(counts)
        primary, hypothesis = claims[0].split("/")
        f = dict(
            primary=primary, hypothesis=hypothesis, family=claims, preserve=preserve, success=success, n=n
        )
        scenario = dict(name="fixed", cells=cells)
        if len(claims) == 1:
            scenario.update(
                hypothesis=hypothesis,
                preserve=preserve,
                cells=[dict(probability=c["probability"], **c["comparisons"][primary]) for c in cells],
            )
        opt = dict(config.DEFAULTS, final=f, scenarios=[scenario], resamples=1)
        scenario = next(s for s in inference.planning_scenarios(opt) if s["name"] == "fixed")
        planned = inference.planning_decision(opt, scenario, counts)
        rows = []
        for cell, count in zip(cells, counts):
            comp = cell["comparisons"]
            # Choose the common candidate bit consistent with every paired difference.
            candidate_bit = int(any(v["completion_difference"] == 1 for v in comp.values()))
            cand = dict(metric(candidate_bit), calls=4)
            arms = dict(candidate=cand)
            for name in ("strong", "B"):
                v = comp.get(name, comp[primary])
                arms[name] = dict(
                    metric(candidate_bit - v["completion_difference"]),
                    calls=4 - v["call_difference"],
                    invalid=v["violation"],
                )
            for _ in range(count):
                rows.append(
                    dict(
                        case=config.FINAL_START + len(rows),
                        cluster="fixed",
                        arms=arms,
                        control=arms[primary],
                        candidate=cand,
                    )
                )
        final = study.reports("E7", rows, opt)
        return planned, final

    @staticmethod
    def cell(probability, b, strong=None):
        def outcome(values):
            d, c, v = values
            return dict(completion_difference=d, call_difference=c, violation=v)

        comparisons = {"B": outcome(b)}
        if strong is not None:
            comparisons["strong"] = outcome(strong)
        return dict(probability=probability, comparisons=comparisons)

    def test_fixed_holm_boundaries_match_final(self):
        family = ["B/completion", "strong/completion"]
        for gains, expected, adjusted in ((11, False, 0.07206), (12, True, 0.04914)):
            counts = [gains, 2176 - gains]
            for claims in (family[:1], family):
                other = (1, 0, 0) if len(claims) == 2 else None
                ordinary = (0, 0, 0) if other else None
                cells = [self.cell(0.02, (1, 0, 0), other), self.cell(0.98, (0, 0, 0), ordinary)]
                plan, final = self.compare(cells, counts, claims)
                self.assertEqual(plan["claims"], final["holm"])
                self.assertEqual(plan["success"], final["adopted"])
                self.assertEqual(plan["success"], expected if other else True)
                self.assertAlmostEqual(
                    plan["claims"][claims[0]]["adjusted"], adjusted if other else adjusted / 2, places=5
                )

    def test_fixed_repetitions_use_joint_cell_counts(self):
        f = dict(
            primary="B",
            hypothesis="completion",
            family=["B/completion", "strong/completion"],
            preserve=True,
            success="all",
        )
        cells = [self.cell(0.02, (1, 0, 0), (1, 0, 0)), self.cell(0.98, (0, 0, 0), (0, 0, 0))]
        s = dict(name="same requests", cells=cells)
        plan = inference.planning_decision(dict(final=f), s, [[11, 2165], [12, 2164]], detail=False)
        for outcome in plan.values():
            self.assertEqual(outcome.tolist(), [False, True])

    def test_cost_safety_preservation_and_all_claims(self):
        family = ["B/cost", "strong/completion"]
        for delta, loss, violation, mode, expected_primary, expected_success in (
            (-1, 0, 0, "primary", True, True),
            (-1, 0, 0, "all", True, False),
            (0, 0, 0, "primary", False, False),
            (-1, 0, 1, "primary", False, False),
            (-1, -1, 0, "primary", False, False),
        ):
            cells = [
                self.cell(0.01, (loss, delta, violation), (0, 0, 0)),
                self.cell(0.99, (0, delta, 0), (0, 0, 0)),
            ]
            plan, final = self.compare(cells, [1, 2175], family, success=mode)
            self.assertEqual(
                (plan["primary_pass"], plan["success"], plan["all_pass"]),
                (expected_primary, expected_success, False),
            )
            self.assertEqual(final["holm"], plan["claims"])
            self.assertEqual(final["adopted"], expected_success)

    def test_missing_joint_distribution_defers_size(self):
        f = dict(
            primary="B",
            hypothesis="completion",
            family=["B/completion", "strong/completion"],
            preserve=True,
            success="primary",
        )
        opt = dict(config.DEFAULTS, final=f, max_n=128, operation="power")
        missing = config.prerequisites("E7", opt)
        self.assertIn("scenarios[].cells[].comparisons", missing)
        self.assertEqual(inference.planning_scenarios(opt), [])
        # Design preflight only. No draw can occur.
        with patch("numpy.random.default_rng", side_effect=AssertionError("unexpected draw")):
            result = inference.power_grid(opt)
        self.assertEqual(result["missing"], missing)
        self.assertIsNone(result["first_qualifying"])
