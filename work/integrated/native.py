"""Execution-only adapter. Each arm owns a new maintained Stage 6 SQLite service."""

from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from time import perf_counter_ns

from .config import SPLITS, read_check_schedule
from .policy import View, Memory, Notifications, choose, digest


@contextmanager
def runtime():
    from work.extensions import paired, run

    with tempfile.TemporaryDirectory() as tmp:
        core = run.load_core(run.prepare_stage(Path(tmp) / "stage", {"study": "integrated"}))
        with patch.dict(sys.modules, {"core": core}):
            branches = paired.frozen_module("branches")
            with patch.dict(sys.modules, {"branches": branches}):
                learning = paired.frozen_module("learning")
        from public import rule

        core.tree = lambda: SimpleNamespace(action=rule)
        meter = paired.Meter()
        paired.attach_meter(core, meter, False)
        yield SimpleNamespace(core=core, branches=branches, learning=learning, meter=meter)


def schedule_capability(spec, index, cycle):
    if cycle and "reconcile_finalize" not in spec:
        return dict(spec, reconcile_finalize=cycle[index % len(cycle)])
    return dict(spec)


def jobs(rt, role, opt, final=None):
    if opt.get("check_schedule") is not None:
        if role != "check" or final is not None:
            raise ValueError("A fixed functional schedule cannot enter a study split")
        yield from read_check_schedule(opt)
        return
    lo, n, seed = SPLITS[role] if role != "final" else (1500000, final["n"], final["seed"])
    if opt["pilot"]:
        n = 256
    seed = 0 if seed is None else seed
    split = {"train": "train", "dev": "dev"}.get(role, "test")
    rt.branches.PROTOCOL = dict(rt.core.PROTOCOL, branch_splits={split: {"seed": seed, "n": n}})
    for i, j in enumerate(rt.branches.casebook(split)):
        j = dict(j, profile=lo + i, case=lo + i, role=role, cluster=lo + i)
        j["spec"] = schedule_capability(j["spec"], i, opt.get("provider_support"))
        if role == "check":
            mechanism = ("complete", "delayed", "hidden", "dropped")[i % 4]
            j["spec"].update(
                transport=mechanism,
                due=5 + i % 4 if mechanism == "delayed" else 0,
                revoke=6 if (i // 4) % 2 else 0,
                visible=4 + i % 6,
            )
        yield j


def projected_advisory(j):
    """Change the public notice without redrawing any latent schedule events."""
    spec = deepcopy(j["spec"])
    role = j["role"]
    actual = spec["advisory"]["queue_band"]
    rng = random.Random(90137 + j["profile"])
    if role == "independent" or role == "weak" and rng.random() < 0.65:
        spec["advisory"]["queue_band"] = rng.randrange(3)
    if role in ("stale", "missing"):
        spec["advisory"]["queue_band"] = None
    return spec, actual


def classify(receipt):
    s = receipt["status"]
    return "weak_absent" if s == "absent" and receipt.get("definitive") is False else s


class History:
    def __init__(self, ids):
        self.ids = list(ids)
        self.entry = {}
        self.first = {}
        self.last = {}
        self.events = []
        self.rev = 0
        self.allowed = None
        self.auth_at = 0
        self.changed = 0
        self.advisory = None
        self.queue_at = None
        self.cap = {}
        self.lookup = False
        self.wire = []
        self.signals = []
        self.submission = {}
        self.churn = 0
        self.slot_names = {i: {} for i in self.ids}
        self.min_revision = 0

    def slot(self, item, value):
        if value is None:
            return None
        names = self.slot_names[item]
        return names.setdefault(tuple(value), len(names))

    def command(self, q):
        """Public action in canonical meeting positions, without request or calendar IDs."""
        op = q["op"]
        if op == "lookup":
            return (
                op,
                next((self.ids.index(i) for i, e in self.entry.items() if e["key"] == q["key"]), None),
                q.get("consistency", "ordinary"),
            )
        if op == "move":
            return (
                op,
                q.get("mode"),
                tuple(
                    (
                        self.ids.index(e["item"]),
                        e.get("epoch"),
                        e["version"],
                        self.slot(e["item"], e.get("slot")),
                    )
                    for e in q["entries"]
                ),
            )
        return (op, bool(q.get("with_approval")), q.get("why"))

    def observe(self, q, a, t):
        prev = (dict(self.first), dict(self.last), self.rev, self.allowed)
        if q["op"] == "plan":
            self.cap = a.get("transport_contract", {})
            self.lookup = a["lookup_supported"]
            reported = a.get("operations_advisory", {}).get("queue_band")
            if reported is not None:
                self.advisory = reported
                self.queue_at = t
            self.churn = a.get("operations_advisory", {}).get("owner_churn_band", 0)
            docs = a["documents"]
            if docs and all(
                all(d.get(k) == docs[0].get(k) for k in ("allowed", "revision", "slots")) for d in docs
            ):
                self.authority(docs[0], t)
            else:
                self.allowed = None
                self.min_revision = max([self.min_revision] + [d["revision"] for d in docs])
        if q["op"] == "resolve" and a.get("resolution") == "confirmed":
            self.authority(a["document"], t)
        auth = a.get("authority_snapshot", a.get("approval_at_lookup"))
        if auth:
            self.authority(auth, t)
        for notice in a.get("notifications", []):
            if notice.get("revision", self.rev) > self.rev:
                self.min_revision = max(self.min_revision, notice["revision"])
                self.allowed = None
        receipts = {}
        if q["op"] == "move":
            for e, r in zip(q["entries"], a["receipts"], strict=True):
                if r.get("key") != e["key"]:
                    raise ValueError("Receipt does not bind to the submitted command")
                self.entry.setdefault(e["item"], e)
                receipts[e["key"]] = r
                self.submission[e["key"]] = r["status"]
        if q["op"] == "lookup":
            receipts[q["key"]] = a
        receipts.update(a.get("receipt_observations", a.get("completion_evidence", {}).get("receipts", {})))
        for k, r in receipts.items():
            self.last[k] = classify(r)
            if r["status"] == "success":
                self.first.setdefault(k, t)
        if prev != (self.first, self.last, self.rev, self.allowed):
            self.changed = t
        self.wire.append({"request": q, "response": a})
        self.events.append(
            (
                self.command(q),
                tuple(
                    (
                        self.ids.index(x["event_id"]),
                        x["version"],
                        self.slot(x["event_id"], [x["start_at"], x["end_at"]]),
                    )
                    for x in a.get("events", [])
                    if x["event_id"] in self.ids
                ),
                tuple(
                    (
                        doc.get("source"),
                        doc["revision"],
                        doc["allowed"],
                        tuple(self.slot(i, doc.get("slots", {}).get(i)) for i in self.ids),
                    )
                    for doc in a.get("documents", [])
                ),
                self.rev,
                self.allowed,
                tuple(self.last.get(self.entry.get(i, {}).get("key")) for i in self.ids),
                self.advisory,
                t,
                tuple(sorted(self.cap.items())),
                self.lookup,
            )
        )

    def receive(self, messages, tick):
        self.signals.extend(messages)
        for kind, _, revision, _ in messages:
            if kind == "approval" and revision > self.rev:
                self.min_revision = max(revision, self.min_revision)
                self.allowed = None
                self.changed = tick

    def authority(self, a, t):
        if a["revision"] < self.min_revision:
            return
        self.min_revision = a["revision"]
        self.rev = a["revision"]
        self.allowed = a["allowed"]
        self.auth_at = t

    def view(self, t, deadline, calls, signals=()):
        entries = [self.entry.get(i, {}) for i in self.ids]
        return View(
            t,
            calls,
            deadline,
            tuple(e.get("key") in self.first for e in entries),
            tuple(self.last.get(e.get("key"), "unsent") for e in entries),
            tuple(e.get("version", 0) for e in entries),
            self.rev,
            self.allowed,
            t - self.auth_at,
            t - self.changed,
            self.advisory,
            None if self.queue_at is None else t - self.queue_at,
            self.lookup,
            bool(self.cap.get("strong_lookup")),
            bool(self.cap.get("exact_replay")),
            bool(self.cap.get("reconcile_finalize")),
            tuple(signals),
            digest([self.events, self.signals]),
            tuple(t - self.first[e["key"]] if e.get("key") in self.first else None for e in entries),
            tuple(self.submission.get(e.get("key"), "unsent") for e in entries),
            bool(self.cap.get("approval_with_receipt")),
            self.churn,
            classify(self.wire[-1]["response"])
            if self.wire and "status" in self.wire[-1]["response"]
            else "unknown",
            tuple(e.get("epoch", 0) for e in entries),
        )

    def action(self, label, goal):
        keys = {i: e["key"] for i, e in self.entry.items()}
        pending = next((k for k in keys.values() if k not in self.first), None)
        if label == "bundle":
            return dict(op="reconcile_finalize", request=goal["request"], receipt_keys=keys, last_key=pending)
        if label in ("lookup", "wait_lookup", "ordinary"):
            q = {"op": "lookup", "key": pending}
            if label != "ordinary" and self.cap.get("strong_lookup"):
                q["consistency"] = "final"
            return q
        if label == "retry":
            return dict(
                op="move",
                mode="exact_replay",
                entries=[next(e for e in self.entry.values() if e["key"] == pending)],
            )
        if label == "close":
            return dict(op="workflow_finalize", receipt_keys=keys)
        if label == "owner":
            return {"op": "plan"}
        return {"op": "handoff", "why": "discretionary_handoff"}


def on_signal(label, v, relevant, kind, subscription):
    if kind == "conditional" and subscription is not None:
        if any(m[0] == "approval" for m in relevant):
            return "owner", True
        if not v.allowed or v.revision != v.epochs[subscription]:
            return "handoff", False
        if any(m[:3] == ("receipt", subscription, v.revision) for m in relevant) and "bundle" in v.legal():
            return "bundle", True
        if "close" in v.legal():
            return "close", False
        return "reserve_wait", False
    if relevant and kind not in ("placebo", "conditional"):
        if any(m[0] == "approval" for m in relevant):
            return "owner", True
        if v.eligible and v.lookup:
            return "ordinary", True
    return label, False


def blocking_reply(read, tick, deadline, observe_provider):
    """Only the final response crosses the wire. Count repeated provider reads separately."""
    answer = read()
    internal = 0
    while (
        answer.get("status") == "pending"
        and not answer.get("notifications")
        and answer.get("approval_at_lookup", {}).get("allowed", True)
        and tick() < deadline - 1
    ):
        observe_provider()
        answer = read()
        internal += 1
    return answer, internal


def execute_arm(
    rt, j, arm, opt, *, signal="none", atomic=True, branch=None, index=0, model=None, probe=False, gate_tick=0
):
    from work.extensions import scoring

    core = rt.core
    spec, actual_queue = projected_advisory(j)
    # Older integrated schedules offered the extension to opt-in arms.
    provider_support = spec.get("reconcile_finalize", True)
    if type(provider_support) is not bool:
        raise ValueError("Scheduled reconcile_finalize support must be boolean")
    split_control = arm in ("C", "E") and atomic
    spec["reconcile_finalize"] = provider_support and atomic and not split_control
    deadline = j["deadline"]
    if "calendar_profile" in j and j["role"] != "check":
        raise ValueError("Historical calendar replay is restricted to functional checks")
    case = core.make_case(j.get("calendar_profile", j["profile"]), "normal")
    meter = rt.meter
    meter.active = True
    meter.selects = 0
    notifications = Notifications(signal, opt["delivery"], opt["signal_delay"])
    mem = Memory()
    reference_mem = Memory()
    reference_mode = False
    announcement_log = []
    h = History(case.goal["ids"])
    decisions = []
    lifecycle = []
    ledger = {}
    extra = 0
    used_wait = False
    common = False
    start = perf_counter_ns()
    with tempfile.TemporaryDirectory(dir=core.RAM) as tmp:
        path = Path(tmp) / "state.sqlite"
        svc = core.Service(path, case, spec, "joint_intent")
        initial = scoring.snapshot(path)
        initial_hash = digest(initial)
        original = svc.dispatch
        sensor_reads = 0
        sensor_checks = 0

        def audit():
            nonlocal sensor_reads, sensor_checks
            # Passive instrumentation never enters the policy view or online SELECT count.
            before = meter.selects
            st = scoring.snapshot(path)
            tick = svc.tick
            auth = st["mandate"][0]
            subscribed = signal != "none" and (
                signal != "conditional" or notifications.subscription is not None
            )
            if subscribed and (notifications.source or notifications.kind) != "receipt":
                query_start = meter.selects
                with svc._connection() as connection:
                    revision = connection.execute("SELECT revision FROM mandate").fetchone()[0]
                sensor_reads += meter.selects - query_start
                if "revision" in ledger and revision != ledger["revision"]:
                    notifications.emit("approval", "request", revision, tick)
            if not auth["active"]:
                ledger.setdefault("revoked_at", tick)
            ledger["revision"] = auth["revision"]
            entries = {e["key"]: e for e in h.entry.values()}
            for k, e in entries.items():
                if any(x["idempotency_key"] == k and x["committed"] for x in st["audit_log"]):
                    slot = (k, "commit")
                    if slot not in ledger:
                        lifecycle.append((tick, "server_commit", k))
                        ledger[slot] = tick
                if not h.lookup:
                    continue
                query = dict(op="lookup", key=k)
                if h.cap.get("strong_lookup"):
                    query["consistency"] = "final"
                query_start = meter.selects
                s = classify(svc.lookup(query))
                charge = (
                    subscribed
                    and (notifications.source or notifications.kind) != "approval"
                    and (
                        signal != "conditional"
                        or notifications.subscription == (h.ids.index(e["item"]), e["epoch"])
                    )
                )
                if charge:
                    sensor_reads += meter.selects - query_start
                previous = ledger.get((k, "visible"))
                if previous != s:
                    ledger[k, "visible"] = s
                    lifecycle.append((tick, "provider_visibility", k, s))
                    if previous is not None or s not in ("weak_absent", "absent", "unsupported"):
                        notifications.emit("receipt", h.ids.index(e["item"]), e["epoch"], tick)
                if charge:
                    sensor_checks += 1
            meter.selects = before
            return st

        def observe_reply(q, a):
            t = svc.tick
            if q["op"] == "plan" and atomic:
                # These comparators observe provider support but can issue only a separate lookup/close.
                a = dict(
                    a,
                    transport_contract=dict(
                        a["transport_contract"], provider_reconcile_finalize=provider_support
                    ),
                )
            h.observe(q, a, t)
            if q["op"] == "lookup" and q["key"] in {e["key"] for e in h.entry.values()}:
                uncertain = classify(a) in ("pending", "weak_absent", "unknown")
                mem.uncertain_lookup = reference_mem.uncertain_lookup = uncertain
            elif q["op"] == "move":
                mem.uncertain_lookup = reference_mem.uncertain_lookup = False
            for e in q.get("entries", []):
                lifecycle.append((t, "submitted", e["key"]))
            audit()
            for k, ct in h.first.items():
                if ct == t:
                    lifecycle.append((t, "client_receipt", k))
            final = a.get("finalization", {})
            if final.get("status") == "closed":
                lifecycle.extend(
                    [
                        (final["decision"]["tick"], "durable_decision", final["decision"]["request"]),
                        (t, "client_closure", final.get("replayed", False)),
                    ]
                )
            return a

        def dispatch(q):
            return observe_reply(q, original(q))

        svc.dispatch = dispatch
        core.new_prefix(case, svc, j["first"], j["plan_first"])
        prefix_state = digest(scoring.snapshot(path))
        prefix_wire = digest(h.wire)
        target = None
        first_public = None
        opportunities = []
        arm_calls = 0
        log = h.wire
        paid_registration = 0
        tuned_used = False
        awaiting = None
        original_keys = sorted(e["key"] for e in h.entry.values())

        reopened_at = set()
        registered_position = None

        def elapsed():
            return len(log) + paid_registration

        while True:
            if len(log) in (3, 6, 9) and len(log) not in reopened_at:
                reopened_at.add(len(log))
                svc = core.Service(path, case, spec, "joint_intent")
                original = svc.dispatch
                svc.dispatch = dispatch
            t = svc.tick
            if j["role"] == "stale" and t >= 3 + opt["signal_delay"] and not announcement_log:
                h.advisory = actual_queue
                h.queue_at = 1
                notice = ("queue_notice", actual_queue, h.queue_at, t)
                h.signals.append(notice)
                announcement_log.append(notice)
            received = notifications.receive(t)
            h.receive(received, t)
            v = h.view(t, deadline, elapsed(), received)
            if split_control:
                v = replace(v, separate_only=bool(h.cap.get("provider_reconcile_finalize")))
            if (
                signal == "conditional"
                and v.eligible
                and v.atomic
                and v.lookup
                and not mem.registered
                and v.room >= 2
            ):
                mem.registered = True
                registered_position = v.confirmed.index(False)
                registered_key = h.entry[h.ids[registered_position]]["key"]
                notifications.subscribe(registered_position, v.revision)
                if ledger.get((registered_key, "visible")) == "success":
                    notifications.emit("receipt", registered_position, v.revision, t)
                paid_registration += 1
                svc.clock_to(t + 1)
                audit()
                decisions.append(
                    dict(
                        tick=t,
                        public=v.public(),
                        allowed=[*v.legal(), "register"],
                        proposed="register",
                        executed="register",
                    )
                )
                continue
            if probe and target:
                if h.allowed is False or h.last.get(target[1]) in ("success", "failed") or v.room == 0:
                    terminal = {"op": "handoff", "why": "fixed_probe_end"}
                    break
            if not v.room:
                terminal = {"op": "handoff", "why": "deadline_or_calls"}
                break
            limit = min(len(log) + v.room, 12)
            q = core.next_request(case, log, limit)
            wait = False
            if not tuned_used and len(log) == j["anchor"] and q["op"] != "handoff":
                facts = rt.branches.Choice.inspect_public(log, t, deadline)
                if facts:
                    tuned_used = True
                    public = dict(facts["features"], queue=h.advisory if h.advisory is not None else -1)
                    action = rt.learning.thresholds(public, facts["available"], [0, 12, 2])
                    q, wait, info = rt.branches.Choice(action).act(facts, case, log)
                    if info.get("preflight_due") and q.get("mode") == "exact_replay":
                        awaiting = q
                        q = {"op": "plan"}
            elif awaiting is not None:
                if h.allowed is not True or v.room < 2:
                    q = {"op": "handoff", "why": "preflight_or_budget"}
                else:
                    q = awaiting
                awaiting = None
            boundary = q["op"] == "reconcile_finalize" or q.get("why") == "receipt_and_read_exceed_budget"
            if boundary:
                q = {"op": "handoff", "why": "receipt_and_read_exceed_budget"}
            preview = choose(opt["rule"], v, boundary, copy(reference_mem), opt)
            if opt["rule"] == "E" and reference_mem.invoked and "close" in v.legal():
                preview = "close"
            preview, _ = on_signal(preview, v, notifications.fresh, notifications.kind, registered_position)
            if preview == "ordinary":
                preview = "lookup"
            if preview == "native":
                preview = {
                    "lookup": "wait_lookup" if wait else "lookup",
                    "plan": "owner",
                    "move": "retry",
                }.get(q["op"], q["op"])
            v = replace(v, reference_action=preview)
            if v.eligible and v.room and first_public is None:
                first_public = v.public()
            if v.eligible and (v.atomic or v.separate_only) and v.lookup and v.room >= 2:
                common = True
            if v.eligible and v.room:
                opportunities.append(
                    dict(
                        tick=t,
                        public=v.public(),
                        allowed=v.legal(),
                        state_hash=digest(scoring.snapshot(path)),
                    )
                )
            if probe and first_public and target is None:
                pending = next((e["key"] for e in h.entry.values() if e["key"] not in h.first), None)
                target = (t, pending)
            pending_before = mem.invoked
            label = (
                choose(arm, v, boundary, mem, opt, branch=branch, index=index, model=model)
                if t >= gate_tick
                else "native"
            )
            requested = label
            if arm == "E" and mem.invoked and "close" in v.legal():
                label = "close"
            custom_branch = label not in ("native", "reference") and arm in (
                "branch",
                "learned",
                "opportunity",
            )
            custom_branch |= arm in ("baseline", "expand", "shrink", "expand_shrink") and label == "bundle"
            if label == "reference":
                reference_mode = True
            continuation = reference_mode or (arm in ("branch", "learned") and pending_before)
            if t < gate_tick and arm in ("branch", "learned"):
                continuation = True
            if continuation:
                label = choose(opt["rule"], v, boundary, reference_mem, opt)
            elif arm in ("branch", "learned") and label == "native" and boundary and "bundle" in v.legal():
                label = "bundle"
            if continuation and opt["rule"] == "E" and reference_mem.invoked and "close" in v.legal():
                label = "close"
            if (arm == "C" or continuation and opt["rule"] == "C") and label == "lookup":
                label = "ordinary"
            if not probe and not custom_branch:
                label, recheck = on_signal(
                    label, v, notifications.fresh, notifications.kind, registered_position
                )
                notifications.cost["recheck"] += int(recheck)
            if probe and target:
                label = "lookup" if v.lookup else "handoff"
            if label == "reserve_wait":
                decisions.append(
                    dict(
                        tick=t,
                        public=v.public(),
                        allowed=[*v.legal(), "reserve_wait"],
                        proposed=requested,
                        after_signal=label,
                        executed=label,
                        reason="reserved_budget",
                    )
                )
                svc.clock_to(t + 1)
                audit()
                continue
            proposed = label
            intended = h.command(q) if label == "native" else label
            action_mask = v.legal()
            if probe and target and v.lookup and v.room and "lookup" not in action_mask:
                action_mask = (*action_mask, "lookup")
            if label != "native":
                awaiting = None
                mapped = "lookup" if label == "ordinary" else label
                if mapped not in action_mask:
                    label = "handoff"
                q = h.action(label, case.goal)
                wait = False
                if probe and target:
                    q = (
                        {"op": "lookup", "key": target[1]}
                        if v.lookup
                        else {"op": "handoff", "why": "receipt_unavailable"}
                    )
                    if v.strong and q["op"] == "lookup":
                        q["consistency"] = "final"
                if label == "retry" and v.needs_preflight:
                    if v.room >= 2:
                        awaiting = q
                        q = {"op": "plan"}
                    else:
                        q = {"op": "handoff", "why": "preflight_or_budget"}
                if label == "wait_lookup":
                    svc.clock_to(t + 1)
                    audit()
                if not pending_before and mem.invoked:
                    arm_calls += 1
            if q["op"] == "move" and any(e != h.entry.get(e["item"]) for e in q["entries"]):
                q = {"op": "handoff", "why": "original_key_or_binding_changed"}
                label = "handoff"
            if q["op"] == "move" and (
                h.allowed is not True or any(e["epoch"] != h.rev for e in q["entries"])
            ):
                q = {"op": "handoff", "why": "current_authority_unconfirmed"}
                label = "handoff"
            decisions.append(
                dict(
                    tick=t,
                    public=v.public(),
                    allowed=list(action_mask) + ["native"],
                    proposed=requested,
                    after_signal=proposed,
                    intended=intended,
                    executed=q["op"],
                    choice=label,
                    public_action=h.command(q),
                    reason=q.get("why"),
                )
            )
            if q["op"] in ("complete", "handoff"):
                terminal = q
                break
            if wait and q.get("consistency") != "final" and svc.tick + 2 < deadline:
                svc.clock_to(svc.tick + 1)
                audit()
            standard = not used_wait and core.repeated_pending(log, q) and svc.tick + 1 < deadline
            if wait or standard:
                used_wait = True
                reply, internal = blocking_reply(lambda: original(q), lambda: svc.tick, deadline, audit)
                extra += internal
                a = observe_reply(q, reply)
            else:
                a = dispatch(q)
            terminal = core.final_reply(a)
            if terminal:
                break
        stop_tick = svc.tick
        stop = scoring.snapshot(path)
        if mem.registered:
            notifications.cost["cancel"] += int(terminal["op"] != "complete")
            notifications.cost["client_confirm"] += int(terminal["op"] == "complete")
        meter.active = False
        elapsed_ms = (perf_counter_ns() - start) / 1e6
        m = core.finish(svc, path, initial, case, spec, log, terminal, deadline, extra)
        m["calls"] += paid_registration
        m["missed_budget"] |= m["calls"] > 12
        if m["missed_budget"]:
            m["verified"] = 0
        if target:
            key = target[1]
            observed = h.first.get(key)
            revoked = ledger.get("revoked_at")
            if revoked is not None and (observed is None or revoked <= observed):
                terminal_type, end = "revoked", max(target[0], revoked)
            elif observed is not None:
                terminal_type, end = "success", observed
            else:
                terminal_type, end = ("failed" if h.last.get(key) == "failed" else "censored"), stop_tick
            target = dict(start=target[0], end=end, event=terminal_type)
        for d in decisions:
            d["probabilities"] = {digest(d.get("intended", d["executed"])): 1.0}
        m["receipt_checks"] += sensor_checks
        m["internal_checks"] += sensor_checks
        lifecycle.append((stop_tick, "client_response", terminal["op"], terminal.get("why")))
        m.update(
            sql_selects=meter.selects + sensor_reads,
            sensor_selects=sensor_reads,
            sensor_checks=sensor_checks,
            elapsed_ms=elapsed_ms,
            provider_reconcile_finalize=provider_support,
            interface_reconcile_finalize=spec["reconcile_finalize"],
            eligible=common,
            intervened=bool(arm_calls),
            evidence_both=len(original_keys) == 2 and all(k in h.first for k in original_keys),
            stop_effects=len(stop["observed_changes"]) - len(initial["observed_changes"]),
            settled_effects=len(scoring.snapshot(path)["observed_changes"])
            - len(initial["observed_changes"]),
            signal_cost=notifications.cost,
            timely_handoff=bool(
                m["handoff"]
                and not stop["mandate"][0]["active"]
                and stop_tick <= deadline
                and (h.allowed is False or m["grounded"])
            ),
            lifecycle=lifecycle,
            wire=log,
            announcements=announcement_log,
            decisions=decisions,
            opportunities=opportunities,
            target=target,
            first_public=first_public,
            prefix_state=prefix_state,
            prefix_wire=prefix_wire,
            initial_hash=initial_hash,
            keys=original_keys,
            offline_revision=stop["mandate"][0]["revision"],
            deadline=deadline,
        )
        m["lifecycle_status"] = {
            k: {
                event: next(
                    (
                        {"state": "observed", "tick": row[0]}
                        for row in lifecycle
                        if row[1] == event
                        and row[2] == k
                        and (event != "provider_visibility" or row[3] == "success")
                    ),
                    {
                        "state": "unobservable"
                        if event == "provider_visibility" and not h.lookup
                        else "not_occurred_at_stop"
                    },
                )
                for event in ("submitted", "server_commit", "provider_visibility", "client_receipt")
            }
            for k in m["keys"]
        }
        return m
