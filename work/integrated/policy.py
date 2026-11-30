"""Admission masks and rules consume only opaque, immutable public observations."""

from dataclasses import dataclass, asdict
from collections import defaultdict
from statistics import mean
import hashlib
import json

BRANCHES = ("lookup", "wait_lookup", "owner", "retry", "handoff")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class View:
    tick: int
    calls: int
    deadline: int
    confirmed: tuple
    latest: tuple
    versions: tuple
    revision: int
    allowed: bool | None
    authority_age: int
    evidence_age: int
    queue: int | None
    queue_age: int | None
    lookup: bool
    strong: bool
    replay: bool
    atomic: bool
    signals: tuple = ()
    history_hash: str = ""
    first_ages: tuple = (None, None)
    last_submission: tuple = ("unsent", "unsent")
    inline: bool = False
    churn: int = 0
    previous_status: str = "unknown"
    epochs: tuple = (1, 1)
    reference_action: str = "native"
    separate_only: bool = False
    queue_published_at: float | None = None
    observed_at: float | None = None

    @property
    def room(self):
        return max(0, min(12 - self.calls, self.deadline - self.tick))

    @property
    def eligible(self):
        return (
            self.allowed is True
            and self.epochs == (self.revision, self.revision)
            and self.confirmed.count(True) == 1
            and any(
                not c and s in {"unknown", "pending", "weak_absent", "unsupported"}
                for c, s in zip(self.confirmed, self.latest)
            )
        )

    @property
    def pending(self):
        return any(not c and s == "pending" for c, s in zip(self.confirmed, self.latest))

    @property
    def needs_preflight(self):
        ages = [age for age in self.first_ages if age is not None]
        return bool(ages and self.authority_age > min(ages))

    def legal(self):
        actions = ["handoff"]
        if self.room:
            actions.append("owner")
            if self.eligible and self.lookup:
                actions.append("lookup")
                if self.room >= 2:
                    actions.append("wait_lookup")
                if self.atomic and not self.separate_only:
                    actions.append("bundle")
            if self.eligible and self.replay and (not self.needs_preflight or self.room >= 3):
                actions.append("retry")
            if all(self.confirmed) and self.allowed is True and self.epochs == (self.revision, self.revision):
                actions.append("close")
        return tuple(actions)

    def evidence(self):
        # Two canonical command positions preserve repeated evidence by original key and epoch.
        return (
            self.revision,
            self.confirmed,
            self.latest,
            self.versions,
            self.epochs,
            self.allowed,
            self.queue,
        )

    def public(self):
        return asdict(self)


@dataclass
class Memory:
    reserved: bool = False
    invoked: bool = False
    early: int = 0
    previous: tuple | None = None
    previous_room: int | None = None
    seen_notices: frozenset = frozenset()
    opportunities: int = 0
    registered: bool = False
    uncertain_lookup: bool = False


def useful(v, high, fallback):
    pending = v.previous_status == "pending"
    if v.queue is None:
        return pending if fallback == "pending" else fallback == "always"
    return pending or v.queue >= high


def candidate(v, boundary, mem):
    signature = v.evidence()
    changed = signature != mem.previous
    mem.previous = signature
    notices = frozenset(tuple(m[:3]) for m in v.signals)
    changed |= bool(notices - mem.seen_notices)
    mem.seen_notices |= notices
    reservation_boundary = v.room == 2 and mem.previous_room != 2
    mem.previous_room = v.room
    if not (v.eligible and "bundle" in v.legal()):
        return False
    if boundary:
        return True
    if mem.early < 2 and (changed or reservation_boundary):
        mem.early += 1
        return True
    return False


def choose(arm, v, boundary, mem, opt, *, branch=None, index=0, model=None, observation=None):
    """Return a public proposal or 'native' to continue the fixed control."""
    legal = v.legal()
    if not v.eligible or mem.invoked:
        return "native"
    if branch and (
        (arm == "branch" and mem.opportunities == 0) or arm == "opportunity" and candidate(v, boundary, mem)
    ):
        current = mem.opportunities
        mem.opportunities += 1
        if current == index:
            mem.invoked = True
            return branch
    if arm == "learned" and model is not None:
        mem.invoked = True
        proposal = model(v)
        if observation is not None:
            observation.update(selector_eligible=True, model_action=proposal)
        return proposal
    if arm in ("baseline", "expand", "shrink", "expand_shrink"):
        opened = candidate(v, boundary, mem) if arm in ("expand", "expand_shrink") else boundary
        if opened and "bundle" in legal:
            mem.opportunities += 1
            selected = useful(v, opt["high_queue"], opt["queue_fallback"])
            if arm == "expand_shrink" and not boundary and not v.pending:
                selected &= v.queue_age is not None and v.queue_age <= v.room
            if model is not None and arm in ("shrink", "expand_shrink"):
                if observation is not None:
                    observation.update(selector_eligible=True, missing_queue=v.queue is None)
                if v.queue is not None:
                    proposal = model(v)
                    if observation is not None:
                        observation["model_action"] = proposal
                    if proposal != "reference":
                        selected = proposal in ("lookup", "wait_lookup", "bundle")
            if arm in ("baseline", "expand") or selected:
                mem.invoked = True
                return "bundle"
        return "native"
    if arm in ("D", "E") and (v.atomic or v.separate_only) and "lookup" in legal:
        # Reserve BOTH clock ticks and external calls before any optional waiting.
        needed = 1 if arm == "D" else 2
        if not mem.reserved and v.room >= needed:
            mem.reserved = True
        if mem.reserved and v.room >= needed:
            if v.room > needed and not v.signals:
                return "reserve_wait"
            mem.invoked = True
            return "bundle" if arm == "D" else "lookup"
    if arm == "after_lookup" and mem.uncertain_lookup and "bundle" in legal:
        if boundary or v.room == 1 or v.signals:
            mem.invoked = True
            return "bundle"
        if v.room == 2 and v.pending:
            return "reserve_wait"
    if boundary:
        if arm == "C" and (v.atomic or v.separate_only) and "lookup" in legal:
            mem.invoked = True
            return "lookup"
        if "bundle" in legal and (
            arm in ("B", "after_lookup")
            or arm == "F"
            and useful(v, opt["high_queue"], opt["queue_fallback"])
            or arm == "pending"
            and v.previous_status == "pending"
        ):
            mem.invoked = True
            return "bundle"
    return "native"


def probabilities(policy, view):
    action = policy(view)
    if action not in view.legal():
        raise ValueError("Public policy proposed unavailable action")
    return {a: float(a == action) for a in view.legal()}


def upper_bounds(rows):
    """Action values come from matched offline branches at a fixed decision point."""
    groups = defaultdict(list)
    for r in rows:
        candidate = dict(r, values=dict(r["values"], reference=r["actual"]))
        groups[(r["history"], tuple(sorted(candidate["values"])))].append(candidate)
    if not rows:
        return dict(individual=None, common=None, actual=None, n=0)
    common = sum(
        max(sum(r["values"][a] for r in group) for a in group[0]["values"]) for group in groups.values()
    )
    return dict(
        individual=mean(max(r["actual"], max(r["values"].values())) for r in rows),
        common=common / len(rows),
        actual=mean(r["actual"] for r in rows),
        n=len(rows),
    )


def ratio(n, d):
    return {
        "value": n / d if d else None,
        "numerator": n,
        "denominator": d,
        "reason": None if d else "zero_denominator",
    }


def recovery_rates(reference, selected, possible):
    if set(reference) != set(selected) or set(reference) != set(possible):
        raise ValueError("Recovery sets must share the scheduled population")
    eligible = {k for k in reference if not reference[k]["verified"] and any(possible[k])}
    gains = {k for k in reference if not reference[k]["verified"] and selected[k]["verified"]}
    called = {k for k in reference if selected[k]["intervened"]}
    return dict(
        recovery=ratio(len(gains & eligible), len(eligible)),
        per_probe=ratio(len(gains & called), len(called)),
        calls_per_gain=ratio(
            sum(selected[k]["calls"] - reference[k]["calls"] for k in reference), len(gains)
        ),
        losses=sum(reference[k]["verified"] and not selected[k]["verified"] for k in reference),
        false_complete=sum(r["false_complete"] for r in selected.values()),
    )


class Notifications:
    """Provider-side transport. Messages contain change indicators only."""

    def __init__(self, kind, delivery, delay):
        self.kind, _, self.source = kind.partition("_")
        self.delivery, self.delay = delivery, delay
        self.queue = []
        self.subscription = None
        self.seen = set()
        self.fresh = ()
        self.cost = dict(produced=0, registered=0, wake=0, cancel=0, recheck=0, client_confirm=0)

    def subscribe(self, position, revision):
        self.subscription = (position, revision)
        self.cost["registered"] += 1

    def emit(self, kind, entity, revision, tick):
        if self.kind == "conditional" and (
            self.subscription is None or kind == "receipt" and self.subscription != (entity, revision)
        ):
            return
        if (
            self.kind == "none"
            or (self.source or self.kind) in ("receipt", "approval")
            and kind != (self.source or self.kind)
        ):
            return
        self.cost["produced"] += 1
        if self.delivery == "lost":
            return
        label = "wake" if self.kind in ("placebo", "requery") else kind
        offset = self.delay if self.delivery == "delayed" else 0
        if self.delivery == "reverse" and self.cost["produced"] % 2:
            offset = 2
        message = (
            label,
            entity if label != "wake" else "",
            revision if label != "wake" else None,
            tick + offset,
        )
        sequence = self.cost["produced"]
        self.queue.append((sequence, message))
        if self.delivery == "duplicate":
            self.queue.append((sequence, (*message[:3], message[3] + 1)))

    def receive(self, tick):
        delivered = [(seq, m) for seq, m in self.queue if m[3] <= tick]
        self.queue = [(seq, m) for seq, m in self.queue if m[3] > tick]
        fresh = []
        for seq, msg in delivered:
            if seq not in self.seen:
                self.seen.add(seq)
                fresh.append(msg)
        self.fresh = tuple(fresh)
        ready = [msg for seq, msg in delivered]
        self.cost["wake"] += len(ready)
        return tuple(ready)
