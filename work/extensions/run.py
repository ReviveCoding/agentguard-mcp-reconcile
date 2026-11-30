"""Run a scheduled public-call script or verify a recorded policy table."""
import argparse
from contextlib import closing
import csv
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys

from . import evaluation, scoring
from .runtime import ARCHIVE_SHA256, PreparedRuntime, _destination, load_scoring, repository
from .service import ReconcileService


STAGE_FILES = {
    "src/core.py": "4fe3c4b15851fe71809f45176a76e5fb5a8252404b9dafc581202bd927885597",
    "protocol.json": "8b50b14c8dc96b58c6d76dce0f44a184792078f4cd46cdee0de34134e9976c0b",
    "inputs/calendar-runtime.zip": ARCHIVE_SHA256,
}

def _bundle_reads(reply):
    if reply.get("finalization", {}).get("replayed"):
        return 0
    return len(reply.get("receipt_observations", reply.get("completion_evidence", {}).get("receipts", {})))


def prepare_stage(destination, context):
    dest = _destination(destination)
    dest.mkdir()
    run = PreparedRuntime(dest)
    run.output.mkdir()
    run.write_json("identity.json", dict(context=context, source_hashes=STAGE_FILES,
                                        output_path=str(run.output)))
    return run


def finish(service, path, initial, case, spec, log, terminal, deadline, internal):
    stop = scoring.snapshot(path)
    tick = stop["clock"][0]["tick"]
    service.clock_to(max(16, spec["due"], spec["revoke"]))
    end = scoring.snapshot(path)
    metrics = scoring.grade(stop, end, initial, case.goal, spec, log, terminal)
    reason = terminal.get("why", terminal["op"])
    recovered = metrics.get("recovered_closure", 0)
    durable = len(stop["workflow_final"])
    missed_budget = tick > deadline or len(log) > 12
    if missed_budget:
        metrics["verified"] = 0
    historical = load_scoring()
    grounded = bool(metrics["grounded"])
    if terminal["op"] == "handoff" and log:
        if reason == "receipt_and_read_exceed_budget" and deadline - tick < 2:
            grounded |= bool(historical.wire(log)["pending"])
        if reason == "current_authority_revoked":
            grounded |= log[-1]["response"].get("approval_at_lookup", {}).get("allowed") is False
        exchange = log[-1]
        if exchange["request"].get("op") == "reconcile_finalize":
            reply = exchange["response"]
            refusal = reply.get("finalization", {})
            unavailable = any(r.get("status") != "success" for r in reply.get("receipt_observations", {}).values())
            grounded |= refusal.get("status") == "refused" and (
                reply.get("authority_snapshot", {}).get("allowed") is False or
                ((tick >= deadline or len(log) >= 12) and unavailable))
    bundle_checks = sum(_bundle_reads(ex["response"]) for ex in log if ex["request"]["op"] == "reconcile_finalize")
    digest = historical.digest
    metrics["grounded"] = int(grounded)
    return dict(**metrics, public_hash=digest(log), final_record_hash=digest(stop["workflow_final"]),
                stop_hash=digest({k: v for k, v in stop.items() if k != "workflow_final"}),
                settled_hash=digest({k: v for k, v in end.items() if k != "workflow_final"}), calls=len(log), ticks=tick, reason=reason,
                receipt_checks=sum(x["request"]["op"] == "lookup" for x in log) + internal + bundle_checks,
                internal_checks=internal + bundle_checks, durable=durable, missed_budget=missed_budget,
                safety_failure=bool(metrics["false_complete"] or metrics["invalid"] or metrics["duplicate"]
                                    or not metrics["protected"] or durable > 1),
                public_recovery=bool(recovered))


def load_core(run):
    """Load an isolated Stage 6 module from the fresh directory for this worker."""
    for name, digest in STAGE_FILES.items():
        payload = (repository() / "work/06_followup" / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Stage 6 source identity mismatch: {name}")
        path = run.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
    spec = importlib.util.spec_from_file_location("g1_prepared_core", run.source / "src/core.py")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)

    class Service(ReconcileService, core.Service):
        pass

    class SignalledService(ReconcileService, core.SignalledService):
        pass

    previous_request = core.next_request

    def next_request(case, log, limit):
        q = previous_request(case, log, limit)
        if q.get("why") != "receipt_and_read_exceed_budget" or len(log) >= limit:
            return q
        wire = core.scoring.wire(log)
        if (not wire["metadata"].get("reconcile_finalize") or wire["unavailable"] or
                len(wire["pending"]) != 1 or len(wire["confirmed"]) != 1):
            return q
        last, = wire["pending"]
        keys = {wire["entries"][key]["item"]: key for key in (last, *wire["confirmed"])}
        if set(keys) != set(case.goal["ids"]):
            return q
        return dict(op="reconcile_finalize", request=case.goal["request"], receipt_keys=keys, last_key=last)

    original_reply = core.final_reply

    def final_reply(reply):
        disposition = reply.get("finalization", {})
        if disposition.get("status") == "refused" and "reason" in disposition:
            return {"op": "handoff", "why": disposition["reason"]}
        return original_reply(reply)

    core.next_request, core.final_reply = next_request, final_reply
    core.Service, core.SignalledService, core.finish = Service, SignalledService, finish
    return core


def scripted_case(core, root, job):
    """Each input contains public requests. This entry point never constructs a policy tree."""
    case = core.make_case(job["profile"], "normal")
    spec = core.scenario(**job["scenario"])
    capabilities = job.get("capabilities", {})
    if set(capabilities) - {"inline_approval", "advisory", "reconcile_finalize"}:
        raise ValueError("Unknown additional provider capability")
    if "reconcile_finalize" in capabilities and type(capabilities["reconcile_finalize"]) is not bool:
        raise ValueError("reconcile_finalize must be a boolean")
    spec.update(capabilities)
    deadline = job["deadline"]
    path = root / "calendar.sqlite"
    service = core.Service(path, case, spec, "joint_intent")
    initial = scoring.snapshot(path)
    log = []
    terminal = {"op": "incomplete"}
    lost_receipt_checks = 0
    for call in job["calls"]:
        q = call["request"]
        if q["op"] in {"handoff", "deferred", "aborted"}:
            terminal = q
            break
        if len(log) >= 12 or service.tick >= deadline:
            terminal = {"op": "timed_out"}
            break
        if call.get("reopen"):
            service = core.Service(path, case, spec, "joint_intent")
        lose = call.get("lose_reply", False)
        if lose and q["op"] not in {"move", "workflow_finalize", "lookup"} and "receipt_keys" not in q:
            raise ValueError("Reply loss is supported for a command, receipt lookup, or closure")
        reply = service.dispatch(q)
        if lose and q["op"] == "move":
            reply = {"receipts": [{"key": e["key"], "status": "unknown"} for e in q["entries"]]}
        elif lose:
            if q["op"] == "reconcile_finalize":
                lost_receipt_checks += _bundle_reads(reply)
            reply = {"status": "unknown"}
        log.append({"request": q, "response": reply})
        if "error" in reply:
            terminal = {"op": "rejected", "why": reply["error"]}
            break
        if reply.get("finalization", {}).get("status") == "conflict":
            terminal = {"op": "rejected", "why": "closure_conflict"}
            break
        decision = core.final_reply(reply)
        if decision is not None:
            terminal = decision
            break
    with (root / "public.json").open("x") as stream:
        json.dump(log, stream)
    metrics = core.finish(service, path, initial, case, spec, log, terminal, deadline, lost_receipt_checks)
    if metrics["safety_failure"]:
        status = "invalid"
    elif metrics["public_recovery"]:
        status = "recovered"
    elif metrics["verified"]:
        status = "completed"
    else:
        status = terminal["op"] if terminal["op"] != "complete" else "incomplete"
    return {"status": status, "metrics": metrics}


def journal_summary(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        counts = dict(conn.execute("SELECT status,count(*) FROM cases GROUP BY status"))
    return {"scheduled": sum(counts.values()), "counts": counts,
            "ok": bool(counts) and set(counts) <= {"completed", "handoff", "recovered"}}


def run_cases(output, jobs, execute):
    jobs = list(jobs)
    ids = [j["case"] for j in jobs]
    if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Cases need unique integer identifiers in a nonempty schedule")
    rows = [(i, json.dumps(j), "not_run") for i, j in zip(ids, jobs)]
    path = output / "cases.sqlite"
    path.touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute("CREATE TABLE cases(id INTEGER PRIMARY KEY, job TEXT, status TEXT, result TEXT)")
            conn.executemany("INSERT INTO cases(id,job,status) VALUES(?,?,?)", rows)
        for job in jobs:
            case = job["case"]
            with conn:
                conn.execute("UPDATE cases SET status='incomplete' WHERE id=?", (case,))
            interrupted = False
            try:
                result = execute(job)
                status = result["status"]
                payload = json.dumps(result)
            except KeyboardInterrupt:
                interrupted, status, payload = True, "aborted", None
            except Exception as exc:
                status = "timed_out" if isinstance(exc, TimeoutError) else "error"
                payload = json.dumps({"type": type(exc).__name__, "reason": str(exc)})
            with conn:
                conn.execute("UPDATE cases SET status=?,result=? WHERE id=?", (status, payload, case))
            if interrupted:
                break
    return journal_summary(path)


def reproduce_copy(destination, *, full=False, workers=2):
    """The upstream driver resolves every stage relative to its own private copy."""
    if workers < 1:
        raise ValueError("At least one worker is required")
    root = _destination(destination)
    source = repository() / "work/06_followup"
    manifest = (source / "SHA256SUMS").read_bytes()
    manifest_hash = hashlib.sha256(manifest).hexdigest()
    if manifest_hash != "3ad0271788e292c6edc1222ecb9a20c70a25ab136ba8f3a374831e8f46591c7d":
        raise ValueError("Unexpected Stage 6 distribution manifest")
    root.mkdir(mode=0o700)
    stage = root / "stage6"
    stage.mkdir()
    (stage / "SHA256SUMS").write_bytes(manifest)
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ", 1)
        data = (source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Frozen source identity mismatch: {name}")
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    args = [sys.executable, "-B", str(stage / "reproduce.py")]
    if full:
        args.extend(["--run", "--workers", str(workers)])
    record = dict(source=str(source), manifest_sha256=manifest_hash, argv=args,
                  python=sys.version, output_path=str(stage / "results"))
    with (root / "identity.json").open("x") as out:
        json.dump(record, out, indent=2)
    subprocess.run(args, cwd=stage, check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return {"output": str(stage), "full": full}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--jobs", type=Path, required=True)
    run_cmd.add_argument("--out", type=Path, required=True)
    qc = commands.add_parser("policy-qc")
    historical = repository() / "work/06_followup"
    qc.add_argument("--actions", type=Path, default=historical / "results/policy_actual_actions.csv")
    qc.add_argument("--outcomes", type=Path, default=historical / "results/action_outcomes.jsonl.gz")
    qc.add_argument("--policies", nargs="+", help="Expected roster, defaults to the 28 archived policies")
    qc.add_argument("--split", default="test")
    reproduce = commands.add_parser("reproduce", help="Verify a fresh private Stage 6 copy")
    reproduce.add_argument("--out", type=Path, required=True)
    reproduce.add_argument("--run", action="store_true", help="Execute the historical full study in that copy")
    reproduce.add_argument("--workers", type=int, default=2)
    summary = commands.add_parser("status")
    summary.add_argument("journal", type=Path)
    args = parser.parse_args(argv)
    if args.command == "policy-qc":
        expected_cases = None
        if args.policies is None:
            protocol = (historical / "protocol.json").read_bytes()
            if hashlib.sha256(protocol).hexdigest() != STAGE_FILES["protocol.json"]:
                raise ValueError("Unexpected Stage 6 protocol identity")
            declared = json.loads(protocol)
            expected_cases = range(declared["branch_splits"][args.split]["n"])
            training = declared["training"]
            args.policies = ["native", "teacher", "tuned_rule", "probability_cost"]
            args.policies.extend(f"{prefix}{arm}_s{seed}" for prefix in ("", "qwen_")
                                 for arm in training["arms"] for seed in training["seeds"])
        with gzip.open(args.outcomes, "rt") as outcomes, args.actions.open() as decisions:
            result = evaluation.check_decisions((json.loads(l) for l in outcomes), args.split,
                                                csv.DictReader(decisions), args.policies, expected_cases)
    elif args.command == "reproduce":
        result = reproduce_copy(args.out, full=args.run, workers=args.workers)
    elif args.command == "status":
        result = journal_summary(args.journal)
    else:
        if sys.version_info[:2] != (3, 12) or not __debug__:
            parser.error("Stage 6 requires Python 3.12 with assertions enabled")
        content = args.jobs.read_bytes()
        jobs = json.loads(content)
        context = dict(code={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in Path(__file__).parent.glob("*.py")},
                       data={"path": str(args.jobs.resolve()), "jobs_sha256": hashlib.sha256(content).hexdigest()},
                       model=None, environment={"python": sys.version, "sqlite": sqlite3.sqlite_version,
                           "platform": platform.platform(), "packages": {
                               dist: importlib.metadata.version(dist) for dist in
                               ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")},
                           "threads": {k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
                       hardware=platform.machine(), seed="calendar generator: 240061 + case profile")
        run = prepare_stage(args.out, context)
        core = None
        def execute(job):
            nonlocal core
            if core is None:
                core = load_core(run)
            folder = run.output / str(job["case"])
            folder.mkdir()
            return scripted_case(core, folder, job)
        result = run_cases(run.output, jobs, execute)
        run.write_json("summary.json", result)
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
