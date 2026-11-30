"""Read-only companion to the immutable registered E0 executable."""

from contextlib import closing
from pathlib import Path
from math import ceil, isclose, isfinite
import os
import gzip
import hashlib
import json
import sqlite3
from collections import Counter

from .config import ROOT
from .inference import paired_report
from .policy import digest

REGISTRATION = Path("runs/phase1-calibration-20261127/confirmation-protocol.json")
REG_HASH = "e4ffb70c176c8a5696b616d200d1e7f9ffaed0297d43fa469d9817498a0b61c7"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def registered_root(directory=None):
    return Path(directory if directory is not None else os.environ.get("G1_REGISTERED_ROOT", ROOT))


def readiness(root=None):
    root = registered_root(root)
    reg = root / REGISTRATION
    if not reg.is_file() or sha(reg) != REG_HASH:
        return {"ready": False, "mismatches": [str(reg)]}
    p = json.loads(reg.read_text())
    files = dict(p["code_and_inputs"])
    files[str(REGISTRATION.parent / "summary.json")] = p["calibration_sha256"]
    mismatch = [k for k, h in files.items() if not (root / k).is_file() or sha(root / k) != h]
    return dict(
        ready=not mismatch,
        mismatches=mismatch,
        registered_inputs=len(files) - 1,
        output_exists=Path(p["output_path"]).exists(),
    )


def read_result(root=None):
    root = registered_root(root)
    ready = readiness(root)
    if not ready["ready"]:
        return dict(ready, run_ok=False, adopted=False, evidence_ok=False)
    p = json.loads((root / REGISTRATION).read_text())
    return read_registered(p, Path(p["output_path"]))


def read_registered(p, out):
    try:
        return _read_registered(p, out)
    except (
        EOFError,
        OSError,
        sqlite3.Error,
        KeyError,
        AttributeError,
        IndexError,
        TypeError,
        ValueError,
    ) as exc:
        # Even a damaged wire or journal cannot change the registered runner's summary exit condition.
        try:
            reported = runner_exit_ok(json.loads((out / "summary.json").read_text()), p)
        except (OSError, KeyError, TypeError, AttributeError, ValueError):
            reported = False
        return dict(
            run_ok=reported,
            expected_runner_returncode=int(not reported),
            reported_exit_conditions_met=reported,
            adopted=False,
            evidence_ok=False,
            status="unreadable",
            reason=str(exc),
        )


def runner_exit_ok(summary, p):
    journal = summary.get("journal", {})
    return (
        journal.get("ok") is True
        and summary.get("reference_mismatches") == []
        and summary.get("losses") == []
        and all(
            summary[a].get("protected") == p["pairs"]
            and all(
                summary[a].get(k) == 0 for k in ("missed_budget", "invalid", "duplicate", "false_complete")
            )
            for a in p["arms"]
        )
    )


def timing_environment(p, config):
    expected = {k: p.get(k) for k in ("hardware", "python", "sqlite")}
    expected.update({k: (p.get("threads") or {}).get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")})
    actual = {k: config.get(k) for k in ("hardware", "python", "sqlite")}
    actual.update(
        {k: (config.get("threads") or {}).get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    )
    missing = [k for k in expected if actual[k] is None or expected[k] is None]
    mismatch = {
        k: dict(expected=v, recorded=actual[k])
        for k, v in expected.items()
        if k not in missing and v != actual[k]
    }
    idle = config.get("host_idle")
    released = config.get("dqv_released")
    return dict(
        missing=missing,
        mismatches=mismatch,
        host_idle=idle,
        dqv_released=released,
        timing_eligible=config.get("timed") is True
        and not (missing or mismatch)
        and idle is True
        and released is True,
    )


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def original_observations(prefix, epoch, spec):
    entries, succeeded, reads = {}, {}, {}
    metadata = {}
    for i, ex in enumerate(prefix):
        q, a = ex["request"], ex["response"]
        if q["op"] == "plan":
            metadata = a.get("transport_contract", {})
        if q["op"] == "move":
            for e, r in zip(q["entries"], a["receipts"], strict=True):
                k = e["key"]
                require(k == r["key"] and entries.setdefault(e["item"], e) == e, "changed original command")
                require(r["status"] != "failed", "failed original command")
                if r["status"] == "success":
                    succeeded.setdefault(k, i)
        if q["op"] == "lookup" and a["status"] in ("success", "failed"):
            require(q["key"] in {e["key"] for e in entries.values()}, "receipt before command")
            binding = a.get("approval_at_lookup")
            if a["status"] == "success" and (binding is not None or spec.get("inline_approval")):
                require(binding == dict(allowed=True, revision=epoch), "lookup authorization")
            require(
                a["status"] == "success" and a.get("definitive") is True, "contradictory original receipt"
            )
            succeeded.setdefault(q["key"], i)
        if q["op"] in ("events", "workflow_finalize"):
            reads.update({e["event_id"]: (i, e) for e in a.get("events", [])})

    return entries, succeeded, reads, metadata


def check_original_keys(entries, decision):
    from work.extensions.scoring import _digest

    keys = decision["receipts"]
    require(set(keys) == set(entries), "missing original command")
    for item, e in entries.items():
        identity = [decision["request"], item, e["epoch"], e["version"], e["slot"]]
        require(
            e["epoch"] == decision["epoch"] and keys[item] == e["key"] == "c-" + _digest(identity)[:24],
            "command fingerprint or approval revision",
        )


def check_completion(log, metrics, deadline, spec):
    """Validate the SQL row serialized by FinalService against the paid wire transcript."""
    closed = [
        (i, ex)
        for i, ex in enumerate(log)
        if ex["response"].get("finalization", {}).get("status") == "closed"
    ]
    durable = metrics["durable"]
    verified = metrics["verified"]
    recovered = metrics.get("recovered_closure", 0)
    require(type(durable) is int and durable == int(bool(closed)), "durable count vs public closure")
    require(recovered in (0, 1) and recovered == metrics["public_recovery"], "recovery count")
    if not closed:
        require(not verified and not recovered, "completion without closed response")
        require(metrics["final_record_hash"] == digest([]), "empty final record hash")
        return
    last, end = closed[-1]
    final = end["response"]["finalization"]
    replay = final["replayed"]
    require(last == len(log) - 1 and type(replay) is bool, "terminal closure")
    require(verified == int(not replay) and recovered == int(replay), "new vs replayed decision")
    require(not metrics["handoff"] and metrics["reason"] == "complete", "journal closure disposition")
    decision = final["decision"]
    rid, keys, tick = decision["request"], decision["receipts"], decision["tick"]
    require(
        isinstance(rid, str) and rid and len(keys) == len(set(keys.values())) == 2, "request or original keys"
    )
    require(
        type(tick) is int and 0 < tick <= metrics["ticks"] <= deadline and decision["active"] == 1,
        "decision deadline or authorization",
    )
    saved = dict(
        decision, receipts=json.dumps(keys, sort_keys=True), versions=json.dumps(decision["versions"])
    )
    require(metrics["final_record_hash"] == digest([saved]), "final record hash")

    # Locate the original paid closure. A replay can return a previously lost decision.
    attempts = []
    for i, ex in enumerate(log):
        q, a = ex["request"], ex["response"]
        if q.get("receipt_keys") != keys or q.get("request", rid) != rid:
            continue
        if q["op"] in ("events", "workflow_finalize", "reconcile_finalize") and (
            a.get("status") == "unknown" or a.get("finalization", {}).get("status") == "closed"
        ):
            attempts.append(i)
    origin = attempts[0] if attempts else -1
    require(origin >= 0 and origin + 1 <= tick and last in attempts, "original closure request")
    for i, ex in closed:
        f = ex["response"]["finalization"]
        require(
            i in attempts and f["decision"] == decision and f["replayed"] is (i != origin),
            "distinct or duplicated closure",
        )
    require(
        tick + last - origin <= metrics["ticks"] if replay else tick == metrics["ticks"],
        "decision vs stop tick",
    )

    entries, succeeded, reads, metadata = original_observations(log[:origin], decision["epoch"], spec)
    check_original_keys(entries, decision)
    q, original = log[origin]["request"], log[origin]["response"]
    if q["op"] == "events":
        require(
            q.get("with_approval") is True and len(q["ids"]) == 2 and set(q["ids"]) == set(keys),
            "joint events closure request",
        )
    reply = end["response"]
    if end["request"]["op"] == "reconcile_finalize":
        require(
            end["request"].get("last_key") in keys.values() and end["request"].get("request") == rid,
            "replayed combined request binding",
        )
    proof = reply.get("completion_evidence")
    if q["op"] == "reconcile_finalize":
        require(metadata.get("reconcile_finalize") is True and not spec.get("outage"), "unsupported bundle")
        require(
            proof["last_key"] == q["last_key"]
            and q["last_key"] in keys.values()
            and q["request"] == rid
            and proof["tick"] == tick,
            "combined request binding",
        )
        if end["request"]["op"] == "reconcile_finalize":
            require(end["request"]["last_key"] == q["last_key"], "replayed last key")
        require(set(proof["receipts"]) == set(keys.values()), "combined receipt set")
        if original.get("finalization"):
            require(
                original["completion_evidence"] == proof
                and original["events"] == proof["events"]
                and original["authority_snapshot"] == proof["authority_snapshot"],
                "combined evidence mismatch",
            )
        for receipt in proof["receipts"].values():
            require(
                receipt["status"] == "success" and receipt["definitive"] is True, "combined receipt status"
            )
            if spec.get("inline_approval") or "approval_at_lookup" in receipt:
                require(
                    receipt.get("approval_at_lookup") == dict(allowed=True, revision=decision["epoch"]),
                    "combined receipt authorization",
                )
        auth, events = proof["authority_snapshot"], proof["events"]
    else:
        require(proof is None, "unexpected combined proof")
        require(
            set(keys.values()) == set(succeeded),
            "missing successful command",
        )
        if replay and original.get("status") == "unknown":
            # A replay of a lost separate closure returns the original SQL decision and current authority.
            # Version order comes from the original public calendar read. The later mandate may be revoked.
            order = next(
                (
                    x["request"]["ids"]
                    for x in log[:origin]
                    if x["request"]["op"] == "events" and set(x["request"].get("ids", ())) == set(keys)
                ),
                None,
            )
            require(order is not None and len(order) == 2, "missing original meeting order on replay")
            require(
                decision["versions"] == [entries[item]["version"] + 1 for item in order], "replayed versions"
            )
            return
        reads.update({e["event_id"]: (origin, e) for e in original.get("events", [])})
        events = [e for _, e in reads.values() if e["event_id"] in keys]
        require(all(reads[item][0] > succeeded[k] for item, k in keys.items()), "event read before receipt")
        auth = original["authority_snapshot"]
    require(auth["allowed"] is True and auth["revision"] == decision["epoch"], "closure authorization")
    require(
        len(events) == 2 and {e["event_id"] for e in events} == set(keys) == set(entries), "bound meetings"
    )
    # The provider stores versions in goal order, the same order as the closing events.
    ordered = (proof or original).get("events", events)
    require(decision["versions"] == [e["version"] for e in ordered], "decision versions")
    for event in events:
        item = event["event_id"]
        e = entries[item]
        slot = auth["slots"][item]
        require(
            e["slot"] == slot == [event["start_at"], event["end_at"]]
            and e["version"] + 1 == event["version"],
            "approved slot or event version",
        )


def _read_registered(p, out):
    from work.extensions.paired import SUM_FIELDS

    if not all(
        (out / k).is_file()
        for k in ("protocol.json", "summary.json", "cases.sqlite", "result.md", "wire.jsonl.gz")
    ):
        return dict(run_ok=False, adopted=False, evidence_ok=False, status="absent_or_partial")
    config = json.loads((out / "protocol.json").read_text())
    provenance = (
        config.get("split") == "confirmation"
        and config.get("scheduled") == p["pairs"]
        and config.get("profiles") == p["profiles"]
        and config.get("seed") == p["seed"]
        and config.get("input_sha256") == p["code_and_inputs"]
        and config.get("rule") == p["rule"]
        and config.get("timed") is True
        and config.get("cap") == p["external_call_cap"]
        and config.get("calibration_summary_sha256") == p["calibration_sha256"]
    )
    rows = []
    jobs = {}
    errors = []
    scheduled = []
    finished = True
    with closing(sqlite3.connect((out / "cases.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        for i, job, status, result in db.execute("SELECT id,job,status,result FROM cases"):
            scheduled.append(i)
            j = jobs[i] = json.loads(job)
            finished &= (
                j.get("profile") == p["profiles"][0] + i
                and j.get("case") == i
                and j.get("deadline") in p["deadlines"]
            )
            if status == "completed" and result:
                payload = json.loads(result)
                if payload.get("status", status) != status:
                    errors.append(dict(case=i, reason="journal result status"))
                row = payload["metrics"]
                finished &= row["case"] == i
                for arm in p["arms"]:
                    m = row[arm]
                    finished &= all(type(m[k]) in (int, bool) and m[k] >= 0 for k in SUM_FIELDS)
                    finished &= all(
                        type(m[k]) in (int, float) and isfinite(m[k]) and m[k] >= 0
                        for k in ("episode_ms", "dispatch_ms")
                    )
                    finished &= m["calls"] <= p["external_call_cap"] and m["ticks"] <= j["deadline"]
                rows.append(row)
            else:
                errors.append(dict(case=i, reason=f"journal status {status} or missing result"))
                finished = False
    errors.extend(
        dict(case=i, reason="not scheduled") for i in sorted(set(range(p["pairs"])) - set(scheduled))
    )
    report = paired_report(range(p["pairs"]), rows, True)
    summary = json.loads((out / "summary.json").read_text())
    discordant = lambda step: sorted(
        r["case"] for r in rows if r["candidate"]["verified"] - r["control"]["verified"] == step
    )
    # Verify the original wire order and bind every online log to its journal arm.
    metrics = {r["case"]: r for r in rows}
    paired_keys = {}
    seen = set()
    with gzip.open(out / "wire.jsonl.gz", "rt", encoding="utf-8") as stream:
        for pos, line in enumerate(stream):
            exchange = json.loads(line)
            i, arm = exchange["case"], exchange["arm"]
            expected = p["arms"] if i % 2 == 0 else p["arms"][::-1]
            log = exchange["log"]
            if (
                i != pos // 2
                or arm != expected[pos % 2]
                or i not in metrics
                or (i, arm) in seen
                or not isinstance(log, list)
                or not log
                or any(
                    not isinstance(ex.get("request"), dict) or not isinstance(ex.get("response"), dict)
                    for ex in log
                )
            ):
                errors.append(dict(case=i, arm=arm, reason="wire order, identity or envelope"))
                finished = False
                continue
            try:
                m = metrics[i][arm]
                require(digest(log) == m["public_hash"] and len(log) == m["calls"], "wire hash or call count")
                check_completion(log, m, jobs[i]["deadline"], jobs[i].get("spec", {}))
                move = next((ex["request"] for ex in log if ex["request"].get("op") == "move"), None)
                if move is not None:
                    original = sorted((e["item"], e["key"]) for e in move["entries"])
                    require(
                        paired_keys.setdefault(i, original) == original, "paired original commands differ"
                    )
            except (KeyError, AttributeError, TypeError, IndexError, ValueError) as exc:
                final = log[-1]["response"].get("finalization")
                decision = final.get("decision") if isinstance(final, dict) else None
                request = decision.get("request") if isinstance(decision, dict) else None
                errors.append(dict(case=i, arm=arm, request=request, reason=str(exc)))
            seen.add((i, arm))
    errors.extend(
        dict(case=i, arm=a, reason="missing wire") for i in metrics for a in p["arms"] if (i, a) not in seen
    )
    finished &= not errors
    finished &= len(seen) == p["pairs"] * 2
    ci = summary.get("paired_95ci", [])
    ci_matches = (
        report["complete"]
        and isinstance(ci, list)
        and len(ci) == 2
        and all(isclose(a, b, rel_tol=1e-8, abs_tol=1e-10) for a, b in zip(ci, report["interval"]))
    )
    totals_match = all(
        summary.get(arm, {}).get(k) == sum(r[arm][k] for r in rows)
        for arm in ("control", "candidate")
        for k in SUM_FIELDS
    )
    for arm in p["arms"]:
        totals_match &= summary[arm].get("reasons") == dict(Counter(r[arm]["reason"] for r in rows))
        for field, key in (("episode_ms", "p95_episode_ms"), ("dispatch_ms", "p95_dispatch_sum_ms")):
            values = sorted(r[arm][field] for r in rows)
            totals_match &= bool(values) and isclose(summary[arm][key], values[ceil(0.95 * len(values)) - 1])
    journal = summary.get("journal", {})
    reported_exit_ok = runner_exit_ok(summary, p)
    ok = (
        provenance
        and ci_matches
        and totals_match
        and config.get("arms") == p["arms"]
        and config.get("calendar_seed") == p["calendar_seed"]
        and config.get("interval") == p["interval"]
        and len(scheduled) == p["pairs"]
        and finished
        and set(scheduled) == set(range(p["pairs"]))
        and report["complete"]
        and journal.get("scheduled") == p["pairs"]
        and journal.get("counts") == {"completed": p["pairs"]}
        and summary.get("scheduled") == p["pairs"]
        and isclose(summary["delta"], report["difference"])
        and journal.get("ok") is True
        and summary.get("pairs") == p["pairs"]
        and sorted(summary.get("gains", [])) == discordant(1)
        and sorted(summary.get("losses", [])) == discordant(-1)
        and summary.get("reference_mismatches") == []
    )
    return dict(
        report,
        gain_ids=discordant(1),
        loss_ids=discordant(-1),
        reported_exit_conditions_met=reported_exit_ok,
        evidence_errors=errors,
        timing=timing_environment(p, config),
        evidence_ok=bool(ok),
        expected_runner_returncode=int(not reported_exit_ok),
        run_ok=reported_exit_ok,
        adopted=bool(p["pairs"] == 2176 and ok and reported_exit_ok and report["adopted"]),
    )
