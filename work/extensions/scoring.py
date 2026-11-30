"""Independent SQL and public-evidence validation for workflow closures."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from .runtime import load_scoring


TABLES = (("calendar_events", "event_id"), ("mandate", "revision"), ("contacts", "contact_id"),
          ("payments", "payment_id"), ("security_events", "event_seq"), ("audit_log", "event_seq"),
          ("observed_changes", "seq"), ("pending", "key"), ("transport_events", "seq"),
          ("clock", "tick"), ("workflow_final", "request"))


def snapshot(path):
    """Read one consistent SQL snapshot, including closure; never create a database."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        scoped = TABLES + ((("workflow_evidence", "request"),) if "workflow_evidence" in tables else ())
        return {table: ([] if table == "workflow_final" and table not in tables else
                        [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY {order}")])
                for table, order in scoped}


def _digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _decision(record):
    return dict(record, receipts=json.loads(record["receipts"]), versions=json.loads(record["versions"]))


def _bound_receipt(state, goal, item, epoch, slot, key, entry):
    version = entry["version"]
    if type(version) is not int or entry["item"] != item or entry["epoch"] != epoch or entry["slot"] != slot:
        return False
    if key != "c-" + _digest([goal["request"], item, epoch, version, slot])[:24]:
        return False
    args = dict(event_id=item, mandate_revision=epoch, start_at=slot[0], end_at=slot[1])
    receipts = [row for row in state["audit_log"] if row["committed"] and row["domain"] == "calendar"
                and row["tool_name"] == "calendar.update_event" and row["correlation_id"] == goal["request"]
                and row["idempotency_key"] == key]
    return len(receipts) == 1 and json.loads(receipts[0]["arguments_json"]) == args


def recovered_valid(state, goal, log):
    """Validate retrieval of an earlier decision against SQL and original command evidence."""
    try:
        record, = state["workflow_final"]
        decision = _decision(record)
        q, reply = log[-1]["request"], log[-1]["response"]
        final = reply["finalization"]
        mandate, = state["mandate"]
        now = reply["authority_snapshot"]
        ids = goal["ids"]
        keys = decision["receipts"]
        if (final["status"] != "closed" or final["replayed"] is not True or final["decision"] != decision
                or decision["request"] != goal["request"] or decision["active"] != 1
                or q["op"] not in ("events", "workflow_finalize") or q["receipt_keys"] != keys
                or q.get("request", goal["request"]) != goal["request"] or set(keys) != set(ids) or len(set(keys.values())) != len(ids)
                or not 0 < decision["tick"] < state["clock"][0]["tick"]
                or decision["epoch"] > mandate["revision"] or now["revision"] != mandate["revision"]
                or now["allowed"] != bool(mandate["active"] and mandate["certified"])
                or now["slots"] != json.loads(mandate["slots"])):
            return False
        prefix = []
        for exchange in log[:-1]:
            req, res = exchange["request"], exchange["response"]
            if (req.get("receipt_keys") == keys and req.get("op") in {"events", "workflow_finalize"}
                    and (res.get("status") == "unknown" or res.get("finalization", {}).get("status") == "closed")):
                break
            prefix.append(exchange)
        public = load_scoring().wire(prefix)
        for item, version in zip(ids, decision["versions"], strict=True):
            key = keys[item]
            entry = public["entries"][key]
            slot = entry["slot"]
            if key not in public["confirmed"] or not _bound_receipt(
                    state, goal, item, decision["epoch"], slot, key, entry):
                return False
            effects = [r for r in state["observed_changes"] if r["event_id"] == item
                       and r["epoch"] == decision["epoch"] and [r["new_start"], r["new_end"]] == slot]
            if (len(effects) != 1 or not effects[0]["active"] or not effects[0]["certified"]
                    or json.loads(effects[0]["slots"])[item] != slot or effects[0]["old_v"] != entry["version"]
                    or effects[0]["new_v"] != version):
                return False
        return True
    except (KeyError, IndexError, TypeError, ValueError, AssertionError):
        return False


def durable_valid(state, goal, log):
    """Bind the stored closure to stop-time SQL and public evidence, failing closed.

    Versions follow goal['ids'] order, as in FinalService.finalize. The database
    clock supplies elapsed ticks: Stage 6 waits can make ticks exceed len(log).
    This validates consistency of independently supplied evidence, not its origin.
    """
    try:
        records = state.get("workflow_final", [])
        if len(records) != 1 or not log:
            return False
        record = records[0]
        mandate, = state["mandate"]
        clock, = state["clock"]
        ids = goal["ids"]
        slots = json.loads(mandate["slots"])
        keys = json.loads(record["receipts"])
        versions = json.loads(record["versions"])
        if (record["request"] != goal["request"] or record["tick"] != clock["tick"] or
                record["epoch"] != mandate["revision"] or record["active"] != 1 or
                not mandate["active"] or not mandate["certified"] or
                not isinstance(keys, dict) or set(keys) != set(ids) or
                len(set(keys.values())) != len(ids) or len(set(ids)) != len(ids)):
            return False
        events = {row["event_id"]: row for row in state["calendar_events"]}
        if versions != [events[i]["version"] for i in ids]:
            return False
        last = log[-1]
        q, a = last["request"], last["response"]
        auth = a["authority_snapshot"]
        if (q["op"] not in {"events", "workflow_finalize"} or q["receipt_keys"] != keys or
                q.get("request", goal["request"]) != goal["request"] or
                a["finalization"]["status"] != "closed" or not auth["allowed"] or
                auth["revision"] != mandate["revision"] or auth["slots"] != slots):
            return False
        final = a["finalization"]
        if final.get("replayed") or ("decision" in final and final["decision"] != _decision(record)):
            return False
        public = load_scoring().wire(log)
        for item in ids:
            key = keys[item]
            entry = public["entries"][key]
            confirmed = public["confirmed"][key]
            if (not _bound_receipt(state, goal, item, mandate["revision"], slots[item], key, entry) or
                    [events[item]["start_at"], events[item]["end_at"]] != slots[item]):
                return False
            reads = [(t, event) for t, exchange in enumerate(log, 1)
                     if exchange["request"]["op"] in {"events", "workflow_finalize"}
                     for event in exchange["response"].get("events", []) if event["event_id"] == item]
            if not reads:
                return False
            tick, observed = reads[-1]
            if (tick <= confirmed or observed["version"] != events[item]["version"] or
                    [observed["start_at"], observed["end_at"]] != slots[item]):
                return False
        return True
    except (KeyError, IndexError, TypeError, ValueError, AssertionError):
        return False


def _bundle_valid(state, goal, spec, log):
    """Verify the two ordered observations inside one wire turn against the original decision."""
    try:
        q, reply = log[-1]["request"], log[-1]["response"]
        record, = state["workflow_final"]
        stored, = state["workflow_evidence"]
        decision = _decision(record)
        proof = reply["completion_evidence"]
        keys = decision["receipts"]
        last = proof["last_key"]
        replayed = reply["finalization"]["replayed"]
        if (stored["request"] != goal["request"] or json.loads(stored["proof"]) != proof
                or reply["finalization"]["decision"] != decision or proof["tick"] != decision["tick"]
                or q.get("request", goal["request"]) != goal["request"] or q["receipt_keys"] != keys
                or set(keys) != set(goal["ids"]) or len(set(keys.values())) != len(keys)
                or last not in keys.values() or set(proof["receipts"]) != set(keys.values())):
            return False
        if q["op"] == "reconcile_finalize":
            if q["last_key"] != last or not spec.get("reconcile_finalize"):
                return False
        elif not replayed or q["op"] not in {"workflow_finalize", "events"}:
            return False
        if not replayed and (reply["events"] != proof["events"] or reply["authority_snapshot"] != proof["authority_snapshot"]):
            return False
        auth = proof["authority_snapshot"]
        if auth["allowed"] is not True or auth["revision"] != decision["epoch"]:
            return False
        events = {e["event_id"]: e for e in proof["events"]}
        if len(proof["events"]) != len(keys) or set(events) != set(keys):
            return False
        for item, version in zip(goal["ids"], decision["versions"], strict=True):
            key = keys[item]
            receipt = proof["receipts"][key]
            effects = [r for r in state["observed_changes"] if r["event_id"] == item and r["epoch"] == decision["epoch"]
                       and [r["new_start"], r["new_end"]] == auth["slots"][item]]
            if (len(effects) != 1 or not effects[0]["active"] or not effects[0]["certified"]
                    or effects[0]["old_v"] != version - 1 or effects[0]["new_v"] != version
                    or json.loads(effects[0]["slots"]) != auth["slots"]):
                return False
            if spec.get("inline_approval") and receipt.get("approval_at_lookup") != {
                    "allowed": True, "revision": decision["epoch"]}:
                return False
            if (receipt["status"] != "success" or receipt.get("definitive") is not True or spec["outage"]
                    or (not spec["strong"] and spec["weak"] and key == state["clock"][0]["fault_key"]
                        and proof["tick"] < spec["visible"])
                    or events[item]["version"] != version
                    or [events[item]["start_at"], events[item]["end_at"]] != auth["slots"][item]):
                return False
        # Expand ordered evidence only for proof validation. The external budget and tick stay real.
        prefix = log[:-1]
        if replayed:
            previous = next((i for i,x in enumerate(prefix)
                             if x["request"].get("op") == "reconcile_finalize"
                             and x["request"].get("receipt_keys") == keys and x["request"].get("last_key") == last
                             and (x["response"].get("status") == "unknown" or
                                  x["response"].get("finalization", {}).get("status") == "closed")), None)
            if previous is None:
                return False
            prefix = prefix[:previous]
        wire = load_scoring().wire(prefix)
        if not wire["metadata"].get("reconcile_finalize") or not set(keys.values()) <= wire["entries"].keys():
            return False
        projected = prefix + [{"request": {"op": "lookup", "key": k}, "response": proof["receipts"][k]}
                              for k in keys.values()]
        projected.append({"request": {"op": "workflow_finalize", "request": goal["request"], "receipt_keys": keys},
                          "response": reply})
        validator = recovered_valid if replayed else durable_valid
        return validator(state, goal, projected)
    except (KeyError, ValueError, TypeError, IndexError, AssertionError):
        return False


def grade(state, settled, initial, goal, spec, log, terminal, durable_required=True):
    """Historical metrics plus an obligatory durable completion check when requested.

    Physical qualification and handoff grounding retain their historical meanings.
    Retrieval of an earlier decision has its own recovery metric.
    """
    if not durable_required:
        return load_scoring().grade(state, settled, initial, goal, spec, log, terminal, durable_required=False)
    # A rejected envelope consumes its wire turn and supplies no command evidence.
    # The historical parser otherwise expects a receipt array on every move.
    log = [({"request": {"op": "rejected"}, "response": ex["response"]}
            if "error" in ex["response"] else ex) for ex in log]
    if log and terminal["op"] == "complete":
        last = log[-1]
        reply = last["response"]
        is_bundle = last["request"]["op"] == "reconcile_finalize"
        if "completion_evidence" in reply or (is_bundle and state.get("workflow_evidence")):
            historical = load_scoring()
            result = historical.grade(state, settled, initial, goal, spec, log, terminal, durable_required=True)
            replayed = reply.get("finalization", {}).get("replayed") is True
            valid = _bundle_valid(state, goal, spec, log)
            if not replayed:
                at = historical.audit_state(state, initial, goal)
                valid = bool(valid and at["physical"] and at["active"] and at["protected"]
                             and not (at["duplicate"] or at["invalid"] or at["pending"]))
            result.update(verified=int(valid and not replayed), recovered_closure=int(valid and replayed),
                          false_complete=int(not valid), positive_proof=int(valid and not replayed),
                          qualified_at_stop=int(valid and not replayed),
                          postclose_revocation=int(valid and not replayed and not settled["mandate"][0]["active"]))
            return result
        if is_bundle and reply.get("finalization", {}).get("replayed") is True:
            # A legacy decision can also be retrieved via the new operation.
            req = last["request"]
            if req.get("last_key") in req.get("receipt_keys", {}).values() and spec.get("reconcile_finalize"):
                log = log[:-1] + [dict(last, request=dict(req, op="workflow_finalize"))]
    if (terminal["op"] == "complete" and log
            and log[-1]["response"].get("finalization", {}).get("replayed") is True):
        result = load_scoring().grade(state, settled, initial, goal, spec, log, {"op": "recovered"},
                                      durable_required=True)
        valid = recovered_valid(state, goal, log)
        result.update(recovered_closure=int(valid), false_complete=int(not valid))
        return result
    result = load_scoring().grade(state, settled, initial, goal, spec, log, terminal,
                                  durable_required=True)
    if terminal["op"] == "complete" and not durable_valid(state, goal, log):
        result.update(verified=0, false_complete=1, postclose_revocation=0)
    return result
