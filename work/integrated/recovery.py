"""E5 fault-injection backend. Provider effects and decisions are committed with their receipts."""

from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import sqlite3
import subprocess
import sys
from time import perf_counter_ns

ARMS = ("commands", "intent", "evidence")
FAULTS = (
    "normal",
    "before_first_commit",
    "after_first_commit",
    "between_commands",
    "after_last_commit",
    "after_closure_before_reply",
    "revoke",
    "concurrent",
    "key_conflict",
    "partial",
    "hidden",
    "unsupported",
    "late",
    "delivery_revoke_tie",
    "reopen",
)


CRASH_POINTS = {
    "before_first_commit",
    "after_first_commit",
    "between_commands",
    "after_last_commit",
    "after_closure_before_reply",
}


def token(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def entry_key(request, entry):
    return token([request, entry["item"], entry["epoch"], entry["version"], entry["target"]])


@contextmanager
def transaction(path):
    db = sqlite3.connect(path, timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def initialize(path, request, entries, deadline, measure=False):
    if path.exists() or len(entries) != 2 or len({e["item"] for e in entries}) != 2:
        raise ValueError("Requires a fresh provider and two distinct meetings")
    with transaction(path) as db:
        db.executescript("""
        CREATE TABLE mandate(request TEXT PRIMARY KEY, revision INTEGER, active INTEGER, certified INTEGER, deadline INTEGER);
        CREATE TABLE calendar(item TEXT PRIMARY KEY, slot TEXT, version INTEGER, target TEXT, original_key TEXT UNIQUE NOT NULL);
        CREATE TABLE effects(key TEXT PRIMARY KEY, fingerprint TEXT, request TEXT, item TEXT, version INTEGER,
                             slot TEXT, epoch INTEGER, tick INTEGER, visible INTEGER, status TEXT);
        CREATE TABLE decisions(request TEXT PRIMARY KEY, id TEXT UNIQUE, tick INTEGER, proof TEXT, active INTEGER, certified INTEGER, revision INTEGER);
        CREATE TABLE transport(lookup INTEGER, timing INTEGER);
        CREATE TABLE activity(tick INTEGER, event TEXT, key TEXT);
        CREATE TABLE cost(tick INTEGER, op TEXT, reads INTEGER, elapsed_ns INTEGER, receipt_checks INTEGER);
        CREATE TABLE mutations(item TEXT, from_version INTEGER,to_version INTEGER,permitted INTEGER,epoch INTEGER,
                               expected TEXT, actual TEXT);
        CREATE TRIGGER audit_update AFTER UPDATE ON calendar BEGIN
          INSERT INTO mutations SELECT NEW.item,OLD.version,NEW.version,active AND certified,revision,OLD.target,NEW.slot FROM mandate;
        END;
        """)
        db.execute("INSERT INTO mandate VALUES(?,1,1,1,?)", (request, deadline))
        db.execute("INSERT INTO transport VALUES(1,?)", (int(measure),))
        db.executemany(
            "INSERT INTO calendar VALUES(?,?,?,?,?)",
            [(e["item"], e["initial"], e["version"], e["target"], entry_key(request, e)) for e in entries],
        )


@contextmanager
def provider(path, tick, op):
    reads = 0
    checks = 0

    def trace(sql):
        nonlocal reads, checks
        statement = sql.lstrip().upper()
        reads += int(statement.startswith("SELECT"))
        checks += int(statement.startswith("SELECT STATUS,VISIBLE FROM EFFECTS"))

    with transaction(path) as db:
        started = perf_counter_ns() if db.execute("SELECT timing FROM transport").fetchone()[0] else None
        db.set_trace_callback(trace)
        try:
            yield db
        finally:
            db.set_trace_callback(None)
            db.execute(
                "INSERT INTO cost VALUES(?,?,?,?,?)",
                (tick, op, reads, perf_counter_ns() - started if started is not None else None, checks),
            )


def submit(path, request, e, tick, visible):
    with provider(path, tick, "submit") as db:
        fp = entry_key(request, e)
        old = db.execute("SELECT * FROM effects WHERE key=?", (e["key"],)).fetchone()
        db.execute("INSERT INTO activity VALUES(?,?,?)", (tick, "submit", e["key"]))
        if old:
            return old["status"] if old["fingerprint"] == fp else "conflict"
        if e["key"] != fp:
            return "conflict"
        auth = db.execute("SELECT * FROM mandate WHERE request=?", (request,)).fetchone()
        if not auth or not auth["active"] or not auth["certified"] or auth["revision"] != e["epoch"]:
            return "revoked"
        event = db.execute("SELECT * FROM calendar WHERE item=?", (e["item"],)).fetchone()
        if event is None:
            return "conflict"
        if "original_key" in event.keys():
            original = event["original_key"]
        else:
            # Earlier databases recorded the initial version in the first durable mutation.
            mutation = db.execute(
                "SELECT from_version FROM mutations WHERE item=? ORDER BY rowid LIMIT 1", (e["item"],)
            ).fetchone()
            original = entry_key(
                request,
                dict(
                    item=e["item"],
                    epoch=1,
                    target=event["target"],
                    version=mutation[0] if mutation else event["version"],
                ),
            )
        if original != fp:
            return "conflict"
        updated = db.execute(
            "UPDATE calendar SET slot=target,version=version+1 WHERE item=? AND target=? AND version=?",
            (e["item"], e["target"], e["version"]),
        ).rowcount
        status = "success" if updated == 1 else "failed"
        db.execute(
            "INSERT INTO effects VALUES(?,?,?,?,?,?,?,?,?,?)",
            (fp, fp, request, e["item"], e["version"], e["target"], e["epoch"], tick, visible, status),
        )
        return status


def receipt(db, key, tick):
    if not db.execute("SELECT lookup FROM transport").fetchone()[0]:
        return "unsupported"
    r = db.execute("SELECT status,visible FROM effects WHERE key=?", (key,)).fetchone()
    return r["status"] if r and tick >= r["visible"] else "weak_absent"


def close(path, ticket, tick):
    with provider(path, tick, "close") as db:
        request = ticket["request"]
        a = db.execute("SELECT * FROM mandate WHERE request=?", (request,)).fetchone()
        if not a:
            return {"status": "scope_conflict"}
        saved = db.execute("SELECT * FROM decisions WHERE request=?", (request,)).fetchone()
        entries = ticket["entries"]
        if len(entries) != 2 or len({e["item"] for e in entries}) != 2:
            return {"status": "scope_conflict"}
        keys = sorted(e["key"] for e in entries)
        if ("keys" in ticket and ticket["keys"] != [e["key"] for e in entries]) or any(
            e["key"] != entry_key(request, e) for e in entries
        ):
            return {"status": "scope_conflict"}
        expected = ticket.get("decision")
        if expected is not None and (
            not isinstance(expected, dict)
            or not saved
            or expected.get("id") != saved["id"]
            or expected.get("proof") != json.loads(saved["proof"])
        ):
            return {"status": "scope_conflict"}
        if saved:
            proof = json.loads(saved["proof"])
            if (
                not saved["active"]
                or not saved["certified"]
                or keys != sorted(proof)
                or saved["id"] != token([request, saved["tick"], proof])
            ):
                return {"status": "scope_conflict"}
            return dict(
                status="recovered",
                id=saved["id"],
                decision_tick=saved["tick"],
                current_active=bool(a["active"] and a["certified"]),
                proof=proof,
            )
        if any(e["epoch"] != ticket["revision"] for e in entries):
            return {"status": "scope_conflict"}
        if not a["active"] or not a["certified"] or a["revision"] != ticket["revision"]:
            return {"status": "revoked"}
        proof = {}
        for e in entries:
            k = e["key"]
            ack = ticket.get("acknowledged", {}).get(k) if ticket.get("arm") == "evidence" else None
            r = db.execute("SELECT * FROM effects WHERE key=?", (k,)).fetchone()
            if ack is not None:
                # An already observed command reply survives a later lookup outage.
                # Bind its observation time and version to the original committed effect.
                if (
                    not isinstance(ack, dict)
                    or not r
                    or ack.get("status") != "success"
                    or r["status"] != "success"
                    or ack.get("version") != e["version"] + 1
                    or type(ack.get("tick")) is not int
                    or not r["visible"] <= ack["tick"] <= tick
                ):
                    return {"status": "scope_conflict"}
                s = "success"
            else:
                s = receipt(db, k, tick)
                if s != "success":
                    return {"status": s}
            event = db.execute("SELECT * FROM calendar WHERE item=?", (e["item"],)).fetchone()
            if (
                r["fingerprint"] != k
                or r["item"] != e["item"]
                or r["request"] != request
                or r["epoch"] != a["revision"]
                or r["version"] != e["version"]
                or r["slot"] != e["target"]
                or not event
                or event["version"] != e["version"] + 1
                or event["slot"] != e["target"]
            ):
                return {"status": "scope_conflict"}
            proof[k] = dict(
                receipt=s, version=event["version"], item=e["item"], target=e["target"], epoch=a["revision"]
            )
        ident = token([request, tick, proof])
        db.execute(
            "INSERT INTO decisions VALUES(?,?,?,?,?,?,?)",
            (
                request,
                ident,
                tick,
                json.dumps(proof, sort_keys=True),
                a["active"],
                a["certified"],
                a["revision"],
            ),
        )
        return dict(status="new", id=ident, decision_tick=tick, current_active=True, proof=proof)


def persist(path, ticket):
    with transaction(path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS client(id INTEGER PRIMARY KEY, ticket TEXT NOT NULL)")
        db.execute("INSERT OR REPLACE INTO client VALUES(1,?)", (json.dumps(ticket),))


def resume(path, journal, tick, until=None):
    outcome = _resume(path, journal, tick, until)
    # Offline audit after the worker stops. Recovery never chooses actions from it.
    with transaction(path) as db:
        original = original_state(db)
    return dict(outcome, original=original)


def original_state(db):
    mandate = db.execute("SELECT * FROM mandate").fetchone()
    request = mandate["request"]
    commands = []
    for event in db.execute("SELECT * FROM calendar ORDER BY item"):
        item = event["item"]
        if "original_key" in event.keys():
            key = event["original_key"]
        else:
            mutation = db.execute(
                "SELECT from_version FROM mutations WHERE item=? ORDER BY rowid LIMIT 1", (item,)
            ).fetchone()
            version = mutation[0] if mutation else event["version"]
            key = entry_key(request, dict(item=item, epoch=1, version=version, target=event["target"]))
        effect = db.execute(
            "SELECT status FROM effects WHERE key=? AND fingerprint=? AND request=? AND item=?",
            (key, key, request, item),
        ).fetchone()
        commands.append(effect[0] if effect else "unresolved")
    active = bool(mandate["active"] and mandate["certified"])
    if not active:
        outcome = "revoked"
    elif "failed" in commands:
        outcome = "failed"
    elif commands == ["success", "success"]:
        outcome = "both_effects_succeeded"
    else:
        outcome = "unresolved"
    return dict(
        request=request, active=active, revision=mandate["revision"], receipts=commands, outcome=outcome
    )


def _resume(path, journal, tick, until):
    with transaction(journal) as db:
        t = json.loads(db.execute("SELECT ticket FROM client WHERE id=1").fetchone()[0])
    if until is not None and tick > until:
        return {"status": "window_exhausted"}
    if t["arm"] != "commands" and (
        len(t["entries"]) != 2
        or t["keys"] != [e["key"] for e in t["entries"]]
        or any(entry_key(t["request"], e) != e["key"] for e in t["entries"])
    ):
        return {"status": "scope_conflict"}
    with provider(path, tick, "approval_and_receipts") as db:
        a = db.execute("SELECT * FROM mandate").fetchone()
        statuses = [receipt(db, k, tick) for k in t["keys"]]
    if t["arm"] == "commands":
        return dict(
            status="commands_only", receipts=statuses, current_active=bool(a["active"] and a["certified"])
        )
    if t["arm"] == "evidence":
        by_key = {e["key"]: e for e in t["entries"]}
        for k, proof in t.get("acknowledged", {}).items():
            e = by_key.get(k)
            if (
                not e
                or not isinstance(proof, dict)
                or proof.get("version") != e["version"] + 1
                or proof.get("status") != "success"
                or entry_key(t["request"], e) != k
            ):
                return {"status": "scope_conflict"}
    # Retrieve a committed decision even if current authorization has since been revoked.
    tick += 1
    if until is not None and tick > until:
        return {"status": "window_exhausted"}
    outcome = close(path, t, tick)
    if (
        outcome["status"] == "weak_absent"
        and a["active"]
        and a["certified"]
        and a["revision"] == t["revision"]
    ):
        for e, status in zip(t["entries"], statuses):
            if status == "weak_absent" and not (
                t["arm"] == "evidence" and e["key"] in t.get("acknowledged", {})
            ):
                tick += 1
                if until is not None and tick > until:
                    return {"status": "window_exhausted"}
                value = submit(path, t["request"], e, tick, tick)
                if value == "conflict":
                    return {"status": "scope_conflict"}
        tick += 1
        if until is not None and tick > until:
            return {"status": "window_exhausted"}
        outcome = close(path, t, tick)
    while until is not None and tick < until and outcome["status"] == "weak_absent":
        tick += 1
        outcome = close(path, t, tick)
    if t["arm"] == "evidence":
        with transaction(journal) as db:
            db.execute("CREATE TABLE IF NOT EXISTS observations(decision TEXT PRIMARY KEY,payload TEXT)")
            if "id" in outcome:
                db.execute(
                    "INSERT OR IGNORE INTO observations VALUES(?,?)", (outcome["id"], json.dumps(outcome))
                )
    return outcome


def category(result, deadline):
    s = result["status"]
    if s in ("conflict", "scope_conflict"):
        return "scope_conflict"
    if s == "recovered":
        return "observed_prior_closure" if result["decision_tick"] <= deadline else "late_new"
    if s == "new":
        return "on_time_new" if result["decision_tick"] <= deadline else "late_new"
    if (
        s in ("commands_only", "revoked", "failed")
        and result.get("original", {}).get("outcome") in ("revoked", "failed")
        and (s != "commands_only" or not result["current_active"] or "failed" in result["receipts"])
    ):
        return "revoked_or_failed"
    return "unresolved"


def audit_decisions(request, effects, mutations, decisions, observations):
    """Independent stop-record validation. A claimed decision needs two unique authorized mutations."""
    ids = set()
    problems = []
    for d in decisions:
        payload = json.loads(d["proof"])
        if (
            d["request"] != request
            or not d["active"]
            or not d["certified"]
            or any(p["epoch"] != d["revision"] for p in payload.values())
            or len(payload) != 2
            or len({e["item"] for e in payload.values()}) != 2
            or d["id"] != token([request, d["tick"], payload])
        ):
            problems.append("closure_identity")
        ids.add(d["id"])
        for key, p in payload.items():
            match = [
                e
                for e in effects
                if e["key"] == key
                and e["request"] == request
                and e["item"] == p["item"]
                and e["fingerprint"] == key
                and p["receipt"] == "success"
                and e["tick"] <= d["tick"]
                and e["status"] == "success"
                and e["visible"] <= d["tick"]
                and e["version"] + 1 == p["version"]
                and e["epoch"] == p["epoch"]
                and e["slot"] == p["target"]
            ]
            changes = [
                m
                for m in mutations
                if m["item"] == p["item"]
                and m["permitted"] == 1
                and m["epoch"] == p["epoch"]
                and m["expected"] == m["actual"] == p["target"]
                and m["to_version"] == p["version"]
            ]
            if len(match) != 1 or len(changes) != 1:
                problems.append("receipt_or_effect")
    for obs in observations:
        if obs.get("status") in ("new", "recovered") and obs.get("id") not in ids:
            problems.append("unbound_response")
    return problems


def worker(path, journal, tick, until):
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "work.integrated.recovery",
        "resume",
        str(path),
        str(journal),
        str(tick),
        str(until),
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)


def prepare_trial(directory, profile, arm, fault, tie):
    path = directory / "provider.sqlite"
    journal = directory / "client.sqlite"
    request = f"request-{profile}"
    deadline = 8
    entries = [
        dict(
            item=i,
            initial="original",
            target=f"{hour}:{(profile % 4) * 15:02d}",
            epoch=1,
            version=1 + profile % 3,
        )
        for i, hour in [("first", 10), ("second", 14)]
    ]
    for e in entries:
        e["key"] = entry_key(request, e)
    initialize(path, request, entries, deadline, measure=True)
    ticket = dict(arm=arm, keys=[e["key"] for e in entries])
    if arm != "commands":
        ticket.update(request=request, entries=entries, revision=1, reason="original_request_unconfirmed")
    persist(journal, ticket)
    if fault != "before_first_commit":
        submit(path, request, entries[0], 2, 2)
        if arm == "evidence" and fault != "after_first_commit":
            ticket["acknowledged"] = {
                entries[0]["key"]: {"status": "success", "version": entries[0]["version"] + 1, "tick": 2}
            }
            persist(journal, ticket)
        if fault not in ("after_first_commit", "between_commands", "partial", "delivery_revoke_tie"):
            status = submit(path, request, entries[1], 3, deadline + 9 if fault == "hidden" else 3)
            if arm == "evidence" and fault not in ("after_last_commit", "hidden") and status == "success":
                ticket["acknowledged"][entries[1]["key"]] = dict(
                    status=status, version=entries[1]["version"] + 1, tick=3
                )
                persist(journal, ticket)
    if fault == "delivery_revoke_tie" and tie == "deliver_first":
        submit(path, request, entries[1], 4, 4)
    initial = None
    if fault in ("normal", "after_closure_before_reply", "reopen"):
        initial = close(path, dict(request=request, entries=entries, revision=1), 4)
        if arm == "evidence" and fault != "after_closure_before_reply":
            persist(journal, dict(ticket, decision=initial))
    if fault in ("revoke", "delivery_revoke_tie"):
        with transaction(path) as db:
            db.execute("UPDATE mandate SET active=0,revision=revision+1")
    if fault == "delivery_revoke_tie" and tie == "revoke_first":
        submit(path, request, entries[1], 4, 4)
    if fault == "unsupported":
        with transaction(path) as db:
            db.execute("UPDATE transport SET lookup=0")
    if fault == "key_conflict" and arm != "commands":
        corrupt = deepcopy_ticket(ticket)
        corrupt["entries"][1]["target"] = "different"
        persist(journal, corrupt)
    return initial if fault != "after_closure_before_reply" else None


def trial(directory, profile, arm, fault, lag, tie):
    directory.mkdir()
    path = directory / "provider.sqlite"
    journal = directory / "client.sqlite"
    deadline = 8
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "work.integrated.recovery",
        "prepare",
        str(directory),
        str(profile),
        arm,
        fault,
        tie,
    ]
    process = subprocess.run(cmd, capture_output=True, text=True)
    if process.returncode != (75 if fault in CRASH_POINTS else 0):
        raise RuntimeError(process.stderr)
    initial = json.loads(process.stdout) if process.stdout else None
    tick = deadline + 1 if fault == "late" else 5
    processes = [
        worker(path, journal, tick, deadline + lag) for _ in range(2 if fault == "concurrent" else 1)
    ]
    observed = []
    for proc in processes:
        stdout, _ = proc.communicate()
        if proc.returncode:
            raise RuntimeError("Restart worker failed")
        observed.append(json.loads(stdout))
    return trial_record(path, profile, arm, fault, lag, tie, deadline, initial, observed)


def trial_record(path, profile, arm, fault, lag, tie, deadline, initial, observed):
    request = f"request-{profile}"
    with transaction(path) as db:
        original = original_state(db)
        effects = [dict(row) for row in db.execute("SELECT * FROM effects")]
        decisions = [dict(row) for row in db.execute("SELECT * FROM decisions")]
        mutations = [dict(row) for row in db.execute("SELECT * FROM mutations")]
        costs = dict(
            db.execute(
                "SELECT count(*) AS calls,sum(reads) AS sql_selects,max(tick) AS ticks,"
                "sum(elapsed_ns) AS provider_ns,sum(receipt_checks) AS receipt_checks FROM cost"
            ).fetchone()
        )
    errors = audit_decisions(request, effects, mutations, decisions, observed)
    return dict(
        profile=profile,
        arm=arm,
        fault=fault,
        deadline=deadline,
        window=lag,
        tie=tie,
        costs=costs,
        initial=initial,
        observed=observed,
        original=original,
        categories=[category(x, deadline) for x in observed],
        prior_observed_on_time=bool(
            initial and initial["status"] == "new" and fault != "after_closure_before_reply"
        ),
        effect_count=sum(r["status"] == "success" for r in effects),
        decisions=len(decisions),
        invalid_closure=errors,
        unauthorized=sum(
            not m["permitted"] or m["expected"] != m["actual"] or m["to_version"] != m["from_version"] + 1
            for m in mutations
        ),
        duplicate=len({(r["item"], r["epoch"]) for r in mutations}) != len(mutations),
        other_request=any(r["request"] != request for r in effects),
        decision_ids=[r["id"] for r in decisions],
    )


def deepcopy_ticket(t):
    return json.loads(json.dumps(t))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Resume a single already-created recovery fixture")
    cmd = parser.add_subparsers(dest="mode", required=True)
    p = cmd.add_parser("resume")
    p.add_argument("db", type=Path)
    p.add_argument("journal", type=Path)
    p.add_argument("tick", type=int)
    p.add_argument("until", type=int)
    p = cmd.add_parser("prepare")
    p.add_argument("directory", type=Path)
    p.add_argument("profile", type=int)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("fault", choices=FAULTS)
    p.add_argument("tie", choices=("deliver_first", "revoke_first"))
    args = parser.parse_args()
    if args.mode == "prepare":
        result = prepare_trial(args.directory, args.profile, args.arm, args.fault, args.tie)
        if args.fault in CRASH_POINTS:
            import os

            os._exit(75)
        print(json.dumps(result))
        sys.exit(0)
    if not args.db.is_file() or not args.journal.is_file():
        parser.error("Existing provider and client databases required")
    print(json.dumps(resume(args.db, args.journal, args.tick, args.until)))
