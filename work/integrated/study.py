"""Explicit research entry points and the durable schedule ledger."""

from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
import gzip
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime
from math import isfinite
from time import perf_counter_ns

from work.provenance import source_identity

from .config import (
    ROOT,
    SPLITS,
    FINAL_START,
    ARMS,
    DEVELOPMENT_ARMS,
    FEATURE_ARMS,
    SELECTORS,
    LOAD_DESIGN,
    check_allocations,
    check_families,
)
from .e0 import sha
from . import inference, learning, load, native, policy, recovery

SIGNALS = (
    "none",
    "approval",
    "receipt",
    "both",
    "placebo",
    "requery",
    "placebo_approval",
    "placebo_receipt",
    "requery_approval",
    "requery_receipt",
    "conditional",
)


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, allow_nan=False, ensure_ascii=False)


NATIVE_MANIFEST_SHA256 = "c35ab3a222801a90ae9a106f3e8d6c235ee8efae1ccd4f85ec8ffb06e90d73f2"


def native_sources():
    """Verify the native runtime used by this distribution before executing a study."""
    spec = ROOT / "evidence/native-sources.json"
    if sha(spec) != NATIVE_MANIFEST_SHA256:
        raise ValueError("Native source manifest changed")
    expected = json.loads(spec.read_text())
    if any(sha(ROOT / name) != digest for name, digest in expected.items()):
        raise ValueError("Native source dependency changed")
    return expected


def sources():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def ledger(out, schedule, operation):
    ids = [i for i, _ in schedule]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Schedules must be nonempty and unique")
    with closing(sqlite3.connect(out / "schedule.sqlite")) as db:
        with db:
            db.execute(
                "CREATE TABLE jobs(id TEXT PRIMARY KEY,plan TEXT NOT NULL,status TEXT NOT NULL,result TEXT)"
            )
            db.executemany(
                "INSERT INTO jobs VALUES(?,?,'not_run',NULL)", [(str(i), json.dumps(j)) for i, j in schedule]
            )
        for ident, job in schedule:
            with db:
                db.execute("UPDATE jobs SET status='started' WHERE id=?", (str(ident),))
            try:
                row = operation(job)
                with db:
                    db.execute(
                        "UPDATE jobs SET status='done',result=? WHERE id=?",
                        (json.dumps(row, allow_nan=False), str(ident)),
                    )
            except BaseException as exc:
                with db:
                    db.execute(
                        "UPDATE jobs SET status=?,result=? WHERE id=?",
                        (
                            "aborted" if isinstance(exc, KeyboardInterrupt) else "error",
                            json.dumps(str(exc)),
                            str(ident),
                        ),
                    )
                raise
        return [json.loads(txt) for (txt,) in db.execute("SELECT result FROM jobs ORDER BY rowid")]


def check_seal(directory):
    seal = json.loads((directory / "COMPLETE.json").read_text())
    hashes = seal.get("hashes", {})
    if not {"summary.json", "manifest.json"} <= hashes.keys():
        raise ValueError("Incomplete artifact seal")
    for name, expected in hashes.items():
        file = directory / name
        if (
            file.is_symlink()
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or not file.is_file()
            or sha(file) != expected
        ):
            raise ValueError(f"Missing or changed study evidence: {name}")
    actual = {
        str(f.relative_to(directory))
        for f in directory.rglob("*")
        if f.is_file() and f != directory / "COMPLETE.json"
    }
    if actual != set(hashes):
        raise ValueError("Unsealed study evidence")


def status(out):
    """Count every registered request, including interrupted or never-started work."""
    out = Path(out).resolve()
    meta = json.loads((out / "manifest.json").read_text())
    if meta.get("track") not in {f"E{i}" for i in range(1, 8)}:
        raise ValueError("Not a follow-up run")
    complete = (out / "COMPLETE.json").is_file()
    if complete:
        try:
            check_seal(out)
        except (OSError, ValueError):
            complete = False
    path = out / "schedule.sqlite"
    if not path.exists():
        return dict(
            complete=complete and meta.get("expected_scheduled") is None,
            scheduled=meta.get("expected_scheduled"),
            journal_exists=False,
            safety="unknown",
        )
    states = Counter()
    success = Counter()
    safety_unknown = False
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as con:
        for state, payload in con.execute("SELECT status,result FROM jobs"):
            states[state] += 1
            if state != "done":
                safety_unknown = True
                continue
            row = json.loads(payload)
            for arm, m in row.get("arms", {}).items():
                success[arm] += int(m.get("verified") == 1)
                safety_unknown |= inference.safety(m) is None
    present = sum(states.values())
    n = meta.get("expected_scheduled", present)
    if n is None:
        n = present
    if present != n:
        complete = False
        safety_unknown = True
        if present < n:
            states["missing"] = n - present
    return dict(
        scheduled=n,
        states=states,
        complete=complete and states["done"] == n,
        conservative_completed_per_scheduled={k: policy.ratio(v, n) for k, v in success.items()}
        if present <= n
        else {},
        safety="unknown" if safety_unknown or not complete else "see track adjudication",
    )


def artifact(path, track, operation=None):
    if not path:
        raise ValueError(f"Missing registered {track} artifact")
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text())
    check_seal(path)
    if track == "E3" and operation in ("collect", "fit", "select"):
        schema_modules = ("policy.py", "learning.py", "native.py")
        for name in schema_modules:
            key = "work/integrated/" + name
            if meta.get("source_sha256", {}).get(key) != sha(ROOT / key):
                raise ValueError(f"Study input uses a different observation or model schema: {name}")
    if meta["track"] != track or operation and meta["options"]["operation"] != operation:
        raise ValueError("Wrong artifact track or operation")
    return path, meta


def collected(path):
    path, meta = artifact(path, "E3", "collect")
    role = meta["options"]["role"]
    expected = iter(population(role, meta["options"], None))
    end = object()
    examples = []
    count = 0
    with closing(sqlite3.connect((path / "schedule.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for key, state, payload in db.execute("SELECT id,status,result FROM jobs ORDER BY rowid"):
            ident = next(expected, end)
            if ident is end or key != str(ident) or state != "done" or payload is None:
                raise ValueError("Incomplete or misallocated collection ledger")
            row = json.loads(payload)
            if ((row["case"], row["cluster"], row["role"]) != (ident, ident, role)
                    or any((item["case"], item["family"], item["role"]) != (ident, ident, role)
                           for item in row["examples"])):
                raise ValueError("Collection record belongs to a different schedule or partition")
            examples.extend(row["examples"])
            count += 1
    if next(expected, end) is not end or count != meta["expected_scheduled"]:
        raise ValueError("Incomplete or misallocated collection ledger")
    return meta, examples


def verified_pilot(path, schedule, opt, manifest):
    folder, pilot = artifact(path, "E3", "collect")
    settings = dict(opt, pilot=True, pilot_prefix=None)
    if (pilot["options"] != settings or pilot["expected_scheduled"] != 256
            or any(pilot[k] != manifest[k] for k in ("source_sha256", "native_sources", "allocation"))):
        raise ValueError("Pilot and full collection must use identical sources, allocation and policy")
    with closing(sqlite3.connect((folder / "schedule.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = list(db.execute("SELECT id,plan,status,result FROM jobs ORDER BY id"))
    if len(rows) != 256 or len(schedule) != SPLITS["train"][1]:
        raise ValueError("Unexpected training prefix or full denominator")
    prior = {}
    for (ident, plan, state, result), expected in zip(rows, schedule[:256], strict=True):
        if str(expected["case"]) != ident or state != "done" or json.loads(plan) != expected:
            raise ValueError("Training prefix differs from the completed pilot")
        row = json.loads(result)
        if (row["role"] != "train" or row["case"] != expected["case"] or row["cluster"] != expected["cluster"]
                or not (folder / ident).is_dir() or not any((folder / ident).glob("*.json.gz"))):
            raise ValueError("Incomplete or mismatched pilot evidence")
        prior[expected["case"]] = row
    return prior


def load_model(opt):
    p, fit_meta = artifact(opt["model"], "E3", "fit")
    s, selection_meta = artifact(opt["selection"], "E3", "select")
    for folder, meta, role in ((p, fit_meta, "train"), (s, selection_meta, "dev")):
        inputs = Path(meta["options"]["training"])
        summary = json.loads((folder / "summary.json").read_text())
        source = json.loads((inputs / "manifest.json").read_text())
        seal_hash = summary.get("input_seal")
        if seal_hash is None:
            check_seal(inputs)
        if (meta["options"]["role"] != role or source["options"]["role"] != role
                or source["track"] != "E3" or source["options"]["operation"] != "collect"
                or source["expected_scheduled"] != SPLITS[role][1]
                or summary["input_manifest"] != sha(inputs / "manifest.json")
                or seal_hash is not None and seal_hash != sha(inputs / "COMPLETE.json")):
            raise ValueError("Model or selection does not match its sealed collection")
    for k in ("rule", "signal", "delivery", "signal_delay", "high_queue", "queue_fallback", "provider_support"):
        if opt[k] != selection_meta["options"][k]:
            raise ValueError("Evaluation and development interface mismatch")
    model = json.loads((p / "model.json").read_text())
    selection = json.loads((s / "selection.json").read_text())
    if selection["model_sha"] != sha(p / "model.json"):
        raise ValueError("Model/selection identity mismatch")
    return model, selection["thresholds"]


def arm_runner(rt, j, opt, folder):
    first = None
    originals = None

    def run(name, arm, **kwargs):
        nonlocal first, originals
        metrics = native.execute_arm(rt, j, arm, opt, **kwargs)
        ident = (metrics["initial_hash"], metrics["keys"])
        if first is None:
            first = ident
        elif ident != first:
            raise ValueError("Arms did not start from the same original request")
        if originals is None:
            originals = metrics["prefix_state"]
        elif originals != metrics["prefix_state"]:
            raise ValueError("Unequal pre-intervention SQL state")
        wire = {k: metrics.pop(k) for k in ("wire", "lifecycle", "decisions", "opportunities")}
        with gzip.open(folder / (name + ".json.gz"), "xt", encoding="utf-8") as f:
            json.dump(
                dict(
                    **wire,
                    profile=j["profile"],
                    arm=name,
                    public_hash=metrics["public_hash"],
                    stop_hash=metrics["stop_hash"],
                    settled_hash=metrics["settled_hash"],
                ),
                f,
                allow_nan=False,
            )
        return metrics, wire

    return run


def first_anchor(wire, gate=0):
    return next((d for d in wire["opportunities"] if d["tick"] >= gate), None)


def branch_data(run, interface, signal, atomic, gate=0, *, all_actions=False):
    observation, wire = run(
        interface + "_fixed",
        "learned",
        signal=signal,
        atomic=atomic,
        model=lambda v: "reference",
        gate_tick=gate,
    )
    anchor = first_anchor(wire, gate)
    if anchor is None:
        return observation, None
    v = learning.restore(anchor["public"])
    values = {}
    verified = {}
    outcomes = {}
    for action in (v.legal() if all_actions else policy.BRANCHES):
        if action not in v.legal():
            continue
        m, w = run(
            interface + "_" + action, "branch", signal=signal, atomic=atomic, branch=action, gate_tick=gate
        )
        on = first_anchor(w, gate)
        if not on or (on["public"], on["state_hash"]) != (anchor["public"], anchor["state_hash"]):
            raise ValueError("Counterfactual fork differs before intervention")
        values[action] = inference.utility(m)
        verified[action] = m["verified"]
        outcomes[action] = m
    return observation, dict(
        public=anchor["public"],
        history=policy.digest(anchor["public"]),
        values=values,
        verified=verified,
        outcomes=outcomes,
        actual=inference.utility(observation),
    )


def fitted_policy(name, interface, models):
    model, selection = models
    value_arm = "time_residual" if name in SELECTORS else name
    params = selection[interface][value_arm]

    def select_action(view):
        return learning.action_for(model[interface], value_arm, view, params["min_support"], params["margin"])

    return SELECTORS.get(name, "learned"), select_action


def experiment_one(rt, j, track, opt, folder, models=None):
    run = arm_runner(rt, j, opt, folder)
    ident = j["case"]
    row = dict(case=ident, role=j["role"], cluster=j["cluster"], stratum=j["spec"]["advisory"]["queue_band"])
    if track == "E1":
        row["provider_reconcile_finalize"] = j["spec"].get("reconcile_finalize", True)
        row["arms"] = {a: run(a, a, atomic=a != "A")[0] for a in (DEVELOPMENT_ARMS if j["role"] == "dev" else ARMS)}
        row["common"] = all(row["arms"][a]["eligible"] for a in ("D", "E"))
    elif track == "E2":
        records = {}
        gate = max(4, j["deadline"] - 3)
        for regime in ("active", "revoked"):
            spec = dict(j["spec"], revoke=0 if regime == "active" else gate, notice="silent")
            sister = dict(j, spec=spec)
            side = arm_runner(rt, sister, opt, folder)
            for signal in SIGNALS:
                name = regime + "_" + signal
                m, w = side(name, opt["rule"], signal=signal)
                decision = next((d for d in w["decisions"] if d["tick"] >= gate), None)
                records[name] = dict(metrics=m, decision=decision)
                _, record = branch_data(side, name + "_bounds", signal, True, gate, all_actions=True)
                records[name]["branch"] = record
        row["signals"] = records
    elif track == "E3":
        row["examples"] = []
        row["arms"] = {}
        for interface, atomic, signal in [("old", False, "none"), ("new", True, opt["signal"])]:
            if opt["operation"] == "collect":
                fixed, record = branch_data(run, interface, signal, atomic)
                row["arms"][interface] = fixed
                if record:
                    probe, w = run(interface + "_probe", "A", probe=True, signal=signal, atomic=atomic)
                    anchor = first_anchor(w)
                    if not anchor or anchor["public"] != record["public"] or probe["target"] is None:
                        raise ValueError("Fixed follow-up target is not aligned to the public decision")
                    record.update(
                        interface=interface,
                        case=ident,
                        family=j["cluster"],
                        role=j["role"],
                        target=probe["target"],
                    )
                    row["examples"].append(record)
            else:
                model, selection = models
                nu = model[interface]
                for arm in learning.ARMS:
                    pars = selection[interface][arm]

                    def pick(v):
                        return learning.action_for(nu, arm, v, pars["min_support"], pars["margin"])

                    row["arms"][interface + "_" + arm] = run(
                        interface + "_" + arm, "learned", atomic=atomic, signal=signal, model=pick
                    )[0]
                row["arms"][interface + "_simple"] = run(
                    interface + "_simple", opt["rule"], atomic=atomic, signal=signal
                )[0]
                probe, _ = run(interface + "_target", "A", probe=True, signal=signal, atomic=atomic)
                if probe["target"] and probe["first_public"]:
                    row["examples"].append(
                        dict(
                            interface=interface,
                            deadline=j["deadline"],
                            target=probe["target"],
                            cdf=learning.cdf(nu, learning.restore(probe["first_public"])),
                        )
                    )
    elif track == "E4":
        signal = opt["signal"]
        fixed_arms = dict.fromkeys((*FEATURE_ARMS, "A", "B", "F", "pending", opt["rule"]))
        row["arms"] = {
            a: run(a, a, atomic=a != "A", signal=signal)[0] for a in fixed_arms
        }
        if models:
            for name in SELECTORS:
                arm, selector = fitted_policy(name, "new", models)
                row["arms"][name] = run(name, arm, model=selector, signal=signal)[0]
        row["possible"] = []
        for pos in range(3):
            for action in ("lookup", "bundle"):
                m, w = run(f"fork_{pos}_{action}", "opportunity", branch=action, index=pos, signal=signal)
                if m["intervened"]:
                    row["possible"].append(m["verified"])
        row["possible"].extend(m["verified"] for m in row["arms"].values())
    elif track == "E7":
        final = opt["final"]
        row["arms"] = {}
        for label, spec in final["policies"].items():
            call = dict(signal=spec.get("signal", "none"), atomic=spec.get("atomic", spec["policy"] != "A"))
            arm = spec["policy"]
            if spec.get("kind") == "learned":
                arm, call["model"] = fitted_policy(arm, spec["interface"], models)
            row["arms"][label] = run(label, arm, **call)[0]
        row.update(control=row["arms"][final["primary"]], candidate=row["arms"]["candidate"])
    return row


def load_summary(rows, contracts, game_settings=None):
    groups = defaultdict(list)
    for r in rows:
        groups[r["contract"], r["policy"]].append(r)
    cells = []
    batches = {}
    for (contract, m), g in groups.items():
        flat = [x for r in g for x in r["rows"]]
        stats = load.aggregate(flat)
        batches[f"{contract}/{m}"] = dict(
            metrics=stats,
            independent_batches=len({(r["clients"], r["rep"]) for r in g}),
            peak_connections=max(r["peak_connections"] for r in g),
            peak_queue=max(r["peak_queue"] for r in g),
        )
        cells.append(
            dict(
                contract=contract,
                policy=m,
                competing=any(r["competing"] for r in g),
                capacity=contracts[contract].get("capacity", 24),
                price=contracts[contract].get("price", 0),
                reads=stats["reads"] / len(flat),
                resolved=stats["definitive_by_deadline"] / len(flat),
                delay=stats["all_responses"]["p95_ms"],
            )
        )
    conditions = defaultdict(list)
    for r in rows:
        conditions[f"{r['contract']}/{r['policy']}/{r['clients']}/{r['loss']}"].append(r)
    by_condition = {
        k: dict(
            batches=len(rs),
            metrics=load.aggregate([x for r in rs for x in r["rows"]]),
            batch_metrics=[r["summary"] for r in rs],
            peak_queue=max(r["peak_queue"] for r in rs),
            peak_connections=max(r["peak_connections"] for r in rs),
        )
        for k, rs in conditions.items()
    }
    return dict(
        batches=batches,
        by_condition=by_condition,
        game=load.game(cells, game_settings) if game_settings else None,
    )


def recovery_summary(rows):
    groups = defaultdict(Counter)
    originals = defaultdict(Counter)
    request_outcomes = defaultdict(Counter)
    for r in rows:
        key = f"{r['arm']}/{r['window']}"
        g = groups[key]
        g["scheduled"] += 1
        originals[key][r["original"]["outcome"]] += 1
        g["handoff_scope_conflict"] += int("scope_conflict" in r["categories"])
        c = r["categories"]
        if r["prior_observed_on_time"]:
            label = "on_time_new"
        else:
            label = next(
                (
                    name
                    for name in (
                        "on_time_new",
                        "late_new",
                        "observed_prior_closure",
                        "scope_conflict",
                        "revoked_or_failed",
                    )
                    if name in c
                ),
                "unresolved",
            )
        g[label] += 1
        if label == "revoked_or_failed":
            outcome = r["original"]["outcome"]
            if outcome not in ("revoked", "failed"):
                raise ValueError("Terminal observed recovery lacks its original outcome")
        elif label == "late_new" and all(worker["status"] != "new" for worker in r["observed"]):
            outcome = "observed_prior_closure"
        else:
            outcome = label
        request_outcomes[key][outcome] += 1
        g["duplicate_effect"] += r["duplicate"]
        g["duplicate_decision"] += r["decisions"] > 1
        g["foreign_evidence"] += r["other_request"]
        g["unauthorized_effect"] += r["unauthorized"]
        g["invalid_closure"] += bool(r["invalid_closure"])
        for k, value in r["costs"].items():
            if value is not None:
                g[k] += value
    return dict(scheduled=len(rows), by_arm_window=groups, original_by_arm_window=originals,
                request_outcomes_by_arm_window=request_outcomes)


def reports(track, rows, opt):

    def compare(a, b, source):
        if not source:
            return {"scheduled": 0}
        pairs = [dict(case=r["case"], control=r["arms"][a], candidate=r["arms"][b]) for r in source]
        return inference.paired_report([r["case"] for r in source], pairs)

    if track == "E1":
        common = [r for r in rows if r["common"]]
        evaluated = {
            a: dict(
                all=compare("B", a, rows),
                eligible=compare("B", a, common),
                evidence=sum(r["arms"][a]["evidence_both"] for r in rows),
                evidence_without_completion=sum(
                    r["arms"][a]["evidence_both"] and not r["arms"][a]["verified"] for r in rows
                ),
                stop_effects=sum(r["arms"][a]["stop_effects"] for r in rows),
                settled_effects=sum(r["arms"][a]["settled_effects"] for r in rows),
                calls=sum(r["arms"][a]["calls"] for r in rows),
                mean_utility=sum(inference.utility(r["arms"][a]) for r in rows) / len(rows),
            )
            for a in (DEVELOPMENT_ARMS if opt["role"] == "dev" else ARMS)
        }
        if opt["role"] == "dev":
            valid = [a for a in DEVELOPMENT_ARMS if all(v == 0 for v in evaluated[a]["all"]["safety"].values())]
            evaluated["development_reference"] = (
                max(valid, key=lambda a: (evaluated[a]["mean_utility"], -evaluated[a]["calls"], a == "B"))
                if valid
                else None
            )
        evaluated["D_vs_E_common"] = compare("E", "D", common)
        return evaluated
    if track == "E2":
        out = {}
        for signal in SIGNALS:
            pairs = [(r["signals"]["active_" + signal], r["signals"]["revoked_" + signal]) for r in rows]
            comparable = [(a["decision"], b["decision"]) for a, b in pairs if a["decision"] and b["decision"]]

            def info(d):
                return (d["public"], d["allowed"])

            def act(d):
                return d.get("public_action", d["executed"])

            out[signal] = dict(
                n=len(pairs),
                compared=len(comparable),
                missing=len(pairs) - len(comparable),
                information_divergence=policy.ratio(
                    sum(info(a) != info(b) for a, b in comparable), len(pairs)
                ),
                action_divergence=policy.ratio(sum(act(a) != act(b) for a, b in comparable), len(pairs)),
                identical_info_action_conflicts=sum(
                    info(a) == info(b) and act(a) != act(b) for a, b in comparable
                ),
                identical_info_probability_conflicts=sum(
                    info(a) == info(b) and a["probabilities"] != b["probabilities"] for a, b in comparable
                ),
                active_completed=sum(a["metrics"]["verified"] for a, b in pairs),
                timely_handoff=sum(b["metrics"]["timely_handoff"] for a, b in pairs),
                revoked_submits=sum(b["metrics"]["inactive_submit"] for a, b in pairs),
                costs={
                    key: sum(s["metrics"]["signal_cost"][key] for pair in pairs for s in pair)
                    for key in ("produced", "registered", "wake", "cancel", "recheck", "client_confirm")
                },
                bounds=policy.upper_bounds(
                    [side["branch"] for pair in pairs for side in pair if side["branch"]]
                ),
            )
        return out
    if track == "E3":
        if opt["operation"] == "collect":
            return dict(scheduled=len(rows), eligible_branches=sum(len(r["examples"]) for r in rows))
        out = {}
        for a in learning.ARMS:
            old = compare("old_simple", "old_" + a, rows)
            new = compare("new_simple", "new_" + a, rows)
            ds = [
                (r["arms"]["new_" + a]["verified"] - r["arms"]["new_simple"]["verified"])
                - (r["arms"]["old_" + a]["verified"] - r["arms"]["old_simple"]["verified"])
                for r in rows
            ]
            accounting = {
                k: {
                    field: sum(r["arms"][k + "_" + a][field] for r in rows)
                    for field in (
                        "calls",
                        "ticks",
                        "receipt_checks",
                        "sql_selects",
                        "elapsed_ms",
                        "inactive_submit",
                        "false_complete",
                        "duplicate",
                        "invalid",
                    )
                }
                for k in ("old", "new")
            }
            utility_gain = {
                k: sum(
                    inference.utility(r["arms"][k + "_" + a]) - inference.utility(r["arms"][k + "_simple"])
                    for r in rows
                )
                / len(rows)
                for k in ("old", "new")
            }
            out[a] = dict(
                old=old,
                new=new,
                interaction=sum(ds) / len(ds),
                scheduled=len(rows),
                costs=accounting,
                utility_gain=utility_gain,
                interval=inference.cluster_interval(
                    ds, [r["cluster"] for r in rows], opt["resamples"], opt["analysis_seed"]
                ),
            )
        for interface in ("old", "new"):
            examples = [x for r in rows for x in r["examples"] if x["interface"] == interface]
            out[interface + "_calibration"] = {
                h: learning.calibration(
                    [e["cdf"][h - 1] for e in examples], [e["target"] for e in examples], h
                )
                for h in range(1, 14)
            }
            by_deadline = {}
            for deadline in (8, 10, 12, 13):
                subset = [e for e in examples if e["deadline"] == deadline]
                horizons = [deadline - e["target"]["start"] for e in subset]
                predictions = [e["cdf"][h - 1] for e, h in zip(subset, horizons, strict=True)]
                by_deadline[deadline] = learning.calibration(
                    predictions, [e["target"] for e in subset], horizons
                )
            out[interface + "_deadline_calibration"] = by_deadline
            confirmed = [
                (
                    learning.restricted_wait(e["cdf"], e["deadline"] - e["target"]["start"]),
                    e["target"]["end"] - e["target"]["start"],
                )
                for e in examples
                if e["target"]["event"] == "success"
            ]
            out[interface + "_time_error"] = policy.ratio(
                sum(abs(p - y) for p, y in confirmed), len(confirmed)
            )
        return out
    if track == "E4":
        ref = {r["case"]: r["arms"]["B"] for r in rows}
        return {
            a: dict(
                **policy.recovery_rates(ref, {r["case"]: r["arms"][a] for r in rows},
                                        {r["case"]: r["possible"] for r in rows}),
                paired={c: compare(c, a, rows) for c in dict.fromkeys(("B", "F", "pending", opt["rule"]))},
            )
            for a in rows[0]["arms"]
            if a not in ("A", "B")
        }
    final = opt["final"]
    ids = range(FINAL_START, FINAL_START + final["n"])
    out = inference.final_report(ids, rows, opt, final["preserve"], final["hypothesis"])
    out["all_comparators"] = {
        k: inference.paired_report(ids, [dict(r, control=r["arms"][k]) for r in rows])
        for k in ("B", "strong")
    }
    if out["complete"] and all(inference.safety(m) is not None for r in rows for m in r["arms"].values()):
        by_cost = {
            str(scale): {
                label: sum(inference.utility(r["arms"][label], scale) for r in rows) / len(ids)
                for label in ("B", "strong", "candidate")
            }
            for scale in opt["costs"]
        }
        out["utility_by_cost"] = by_cost
        out["utility_order"] = {
            scale: sorted(values, key=values.get, reverse=True) for scale, values in by_cost.items()
        }
    primary, claims = inference.registered_claims(final)
    comparisons = {}
    for comparator in {c.split("/")[0] for c in claims}:
        pairs = [dict(r, control=r["arms"][comparator]) for r in rows]
        test = (
            out
            if comparator == final["primary"]
            else inference.final_report(ids, pairs, opt, final["preserve"], final["hypothesis"])
        )
        comparisons[comparator] = inference.report_counts(test, pairs)
    decision = inference.family_decision(final, len(ids), comparisons)
    if final.get("family"):
        out["holm"] = decision["claims"]
    out.update(
        primary_claim=primary,
        primary_pass=decision["primary_pass"],
        all_pass=decision["all_pass"],
        adopted=decision["success"],
    )
    if not out["adopted"] and out["verdict"] == "adopted":
        out["verdict"] = "inconclusive"
    return out


POLICY_SETTINGS = (
    "rule",
    "signal",
    "delivery",
    "signal_delay",
    "high_queue",
    "queue_fallback",
    "provider_support",
    "analysis_seed",
    "resamples",
    "queue_mix",
    "costs",
)


def validate_final(opt, *, require):
    f = opt.get("final") or {}
    needed = {
        "n",
        "seed",
        "policies",
        "primary",
        "hypothesis",
        "preserve",
        "source_sha256",
        "registered_at",
        "effect",
        "settings",
    }

    def present(key):
        return f.get(key) is not None

    if present("n") and (type(f["n"]) is not int or f["n"] < 2):
        raise ValueError("Invalid final sample size")
    occupied_seeds = {0, 4017, 10009, 830127, 118309, 71993, *(s[2] for s in SPLITS.values())}
    if present("seed") and (type(f["seed"]) is not int or f["seed"] < 0 or f["seed"] in occupied_seeds):
        raise ValueError("Final schedule seed must be a fresh nonnegative integer")
    if present("primary") and f["primary"] not in ("B", "strong"):
        raise ValueError("Unknown primary comparator")
    if (
        present("hypothesis")
        and f["hypothesis"] not in ("completion", "cost")
        or present("preserve")
        and type(f["preserve"]) is not bool
    ):
        raise ValueError("Invalid registered claim")
    if present("effect") and (type(f["effect"]) not in (int, float) or not isfinite(f["effect"])):
        raise ValueError("Register a finite numeric effect")
    if present("registered_at"):
        if not isinstance(f["registered_at"], str):
            raise ValueError("Invalid registration timestamp")
        datetime.fromisoformat(f["registered_at"])
    if present("source_sha256") and f["source_sha256"] != sources():
        raise ValueError("Final evaluation source hash mismatch")
    if all(present(k) for k in ("primary", "hypothesis", "preserve")):
        inference.registered_claims(f)
    missing = sorted(k for k in needed if not present(k))
    if missing:
        if require:
            raise ValueError(f"Final registration incomplete: {missing}")
        return missing
    if set(f["policies"]) != {"candidate", "B", "strong"} or f["policies"]["B"] != {"policy": "B"}:
        raise ValueError("Register one candidate, B, and one strongest simple reference")
    for k, s in f["policies"].items():
        legal = (*learning.ARMS, *SELECTORS) if s.get("kind") == "learned" else (*DEVELOPMENT_ARMS, *FEATURE_ARMS)
        if s.get("policy") not in legal or k == "strong" and s.get("kind") == "learned":
            raise ValueError("Unregistered candidate policy")
        if s.get("kind") == "learned" and s.get("interface") not in ("old", "new"):
            raise ValueError("Select a fitted interface")
        if (
            set(s) - {"kind", "policy", "interface", "signal", "atomic"}
            or s.get("signal", "none") not in SIGNALS
            or type(s.get("atomic", True)) is not bool
        ):
            raise ValueError("Invalid registered policy interface")
        if s.get("kind", "fixed") not in ("fixed", "learned") or (
            s.get("policy") in SELECTORS and s.get("interface") != "new"
        ):
            raise ValueError("Unknown policy implementation or selector interface")
        if s.get("kind") == "learned":
            if any(
                not isinstance(f.get(key + "_sha256"), str)
                or len(f[key + "_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in f[key + "_sha256"])
                for key in ("model", "selection")
            ):
                raise ValueError("Learned policy needs sealed model and threshold hashes")
            if (s["interface"] == "old" and (s.get("atomic", True) or s.get("signal", "none") != "none")) or (
                s["interface"] == "new"
                and (not s.get("atomic", True) or s.get("signal", "none") != opt["signal"])
            ):
                raise ValueError("Final learned policy must use its fitted interface")
    if dict({"provider_support": None}, **f["settings"]) != {k: opt[k] for k in POLICY_SETTINGS}:
        raise ValueError("Policy or analysis settings differ from registration")
    if require:
        from .e0 import readiness

        if not readiness()["ready"]:
            raise ValueError("Pinned native dependency mismatch")
    return []


def inventory(opt, final=None):
    allocated = [
        (162000, 164175, "registered E0"),
        (51000, 51419, "old train"),
        (61500, 61639, "old dev"),
        (72400, 72639, "old test"),
        (151000, 151095, "old calibration"),
    ]
    allocated.extend((lo, lo + n - 1, k) for k, (lo, n, _) in SPLITS.items())
    allocated.append((FINAL_START, FINAL_START + (final["n"] if final else 1) - 1, "final"))
    family_rows = []
    for manifest in opt["manifests"]:
        data = json.loads(Path(manifest).read_text())
        allocated.extend((x["first"], x["last"], x["name"]) for x in data["occupied"])
        family_rows.extend(data.get("families", []))
    check_allocations(allocated)
    check_families(family_rows)
    return family_rows


def population(role, opt, final):
    first, n, _ = (FINAL_START, final["n"], final["seed"]) if final else SPLITS[role]
    return range(first, first + (256 if opt["pilot"] else n))


def check_population(jobs, expected, role):
    ids = [j.get("case") for j in jobs]
    if (
        set(ids) != set(expected)
        or len(ids) != len(expected)
        or any(j.get("profile") != j.get("case") or j.get("role") != role for j in jobs)
    ):
        raise ValueError("Schedule identities or count differ from the reserved population")


def scheduled_count(track, opt, final):
    if opt["operation"] in ("fit", "select", "qwen", "power"):
        return None
    if track == "E5":
        conditions = len(recovery.FAULTS) - 1 + len(opt["fault_order"])
        return SPLITS["recovery"][1] * len(recovery.ARMS) * conditions * 4
    if track == "E6":
        contracts = len(load.provider_contracts(opt))
        modes = 3 + int(opt.get("selected_wait") is not None)
        return (
            len(LOAD_DESIGN["clients"])
            * LOAD_DESIGN["repeats"]
            * len(LOAD_DESIGN["loss"])
            * contracts
            * modes
        )
    return len(population(opt["role"], opt, final))


def e5_schedule(opt):
    schedule = []
    for i in range(SPLITS["recovery"][1]):
        for a in recovery.ARMS:
            for f in recovery.FAULTS:
                for lag in (0, 1, 4, 8):
                    for tie in opt["fault_order"] if f == "delivery_revoke_tie" else ["revoke_first"]:
                        key = f"{i}-{a}-{f}-{lag}-{tie}"
                        schedule.append(
                            (
                                key,
                                dict(
                                    profile=SPLITS["recovery"][0] + i,
                                    arm=a,
                                    fault=f,
                                    lag=lag,
                                    tie=tie,
                                    key=key,
                                ),
                            )
                        )
    return schedule


def execute_study(track, opt, destination, e5_resume=None):
    role = opt["role"]
    op = opt["operation"]
    final = None
    if track == "E7" and op != "power":
        validate_final(opt, require=True)
        final = opt["final"]
        if role != "final":
            raise ValueError("Final execution needs the reserved final role")
    elif role == "final":
        raise ValueError("Final profiles unavailable in this operation")
    if track == "E3" and op == "collect" and role not in ("train", "dev", "check"):
        raise ValueError("Collect training and selection targets in their assigned partitions")
    if (
        track == "E3"
        and op == "fit"
        and role != "train"
        or track == "E3"
        and op == "select"
        and role != "dev"
    ):
        raise ValueError("Fit on training and select on development")
    families = inventory(opt, final)
    if final:
        check_families(
            families
            + [dict(role=role, schedule=i, profile=i, parent=i, pair=i) for i in population(role, opt, final)]
        )
    dest = Path(destination).resolve()
    if dest.parent not in (ROOT / "runs",) and (
        dest.is_relative_to(ROOT)
        or any(
            part.lower()
            in ("runs", "results", "archive", "archives", "release", "kit", "data", "models", ".git")
            for part in dest.parts
        )
    ):
        raise ValueError("Use a fresh direct child of runs or an external scratch directory")
    if dest.parent == ROOT / "runs" and not dest.name.startswith("integrated-"):
        raise ValueError("Follow-up run names must begin with integrated-")
    manifest = dict(
        track=track,
        options=opt,
        **source_identity(ROOT),
        source_sha256=sources(),
        allocation=final or SPLITS[role],
        expected_scheduled=scheduled_count(track, opt, final),
        environment=platform.platform(),
        python=sys.version,
        sqlite=sqlite3.sqlite_version,
        hardware=platform.machine(),
        cpu=next(
            (
                s.split(":", 1)[-1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            None,
        ),
        threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        run_dir=str(dest),
        argv=sys.argv,
        model=opt["model"],
        training=opt["training"],
    )
    manifest["native_sources"] = native_sources()
    if e5_resume is not None and track != "E5":
        raise ValueError("Checkpoint input only applies to E5")
    archive, reused, resume_evidence = None, {}, None
    if e5_resume is not None:
        from .e5_checkpoint import prefix

        # Only the checkpoint and orchestration modules may differ across these revisions.
        # Keep the simulator, input generator and every native timing dependency matched.
        parent_names = {"work/integrated/" + name for name in ("e5_checkpoint.py", "cli.py", "study.py")}
        predecessors = []
        for rev in ("08e34fcf34c8d3e2a82f1c2d0f3877a968750bab", "2b78ba09342bfce4fe085c5525ef538584d33853"):
            if manifest["source_kind"] != "checkout" or subprocess.run(
                ["git", "cat-file", "-e", rev + "^{commit}"], cwd=ROOT, stderr=subprocess.DEVNULL
            ).returncode:
                continue
            predecessor = dict(manifest["source_sha256"])
            names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", rev], cwd=ROOT, text=True).splitlines()
            for name in parent_names:
                if name in names:
                    blob = subprocess.check_output(["git", "show", f"{rev}:{name}"], cwd=ROOT)
                    predecessor[name] = hashlib.sha256(blob).hexdigest()
                else:
                    predecessor.pop(name)
            predecessors.append((rev, predecessor))
        archive, reused, resume_evidence = prefix(e5_resume, e5_schedule(opt), manifest, predecessors)
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "manifest.json", manifest)
    if resume_evidence is not None:
        write(dest / "resume-e5.json", resume_evidence)
    src = dest / "source"
    src.mkdir()
    for name in manifest["source_sha256"]:
        (src / Path(name).name).write_bytes((ROOT / name).read_bytes())
    if track == "E7" and op == "power":
        summary = inference.power_grid(opt)
    elif track == "E3" and op in ("fit", "select", "qwen"):
        meta, records = collected(opt["training"])
        expected_role = "train" if op == "fit" else "dev"
        if meta["options"]["role"] != expected_role or any(r["role"] != expected_role for r in records):
            raise ValueError("Artifact role does not match the requested operation")
        for key in ("rule", "signal", "delivery", "signal_delay", "high_queue", "queue_fallback", "provider_support"):
            if opt[key] != meta["options"][key]:
                raise ValueError("Collection and analysis policy settings differ")
        if not records:
            raise ValueError("No qualifying training/development observations")
        if op == "fit":
            result = {
                k: learning.train([r for r in records if r["interface"] == k], opt) for k in ("old", "new")
            }
            with native.runtime() as rt:
                for k, model in result.items():
                    model["historical_probability_cost"] = learning.historical_fit(
                        [r for r in records if r["interface"] == k], rt.learning, 1 / opt["ridge"]
                    )
            write(dest / "model.json", result)
        elif op == "select":
            p, training_meta = artifact(opt["model"], "E3", "fit")
            if any(
                opt[k] != training_meta["options"][k]
                for k in ("rule", "signal", "delivery", "signal_delay", "high_queue", "queue_fallback", "provider_support")
            ):
                raise ValueError("Model and development interface mismatch")
            model = json.loads((p / "model.json").read_text())
            result = {
                k: learning.select([r for r in records if r["interface"] == k], model[k]) for k in model
            }
            write(dest / "selection.json", dict(model_sha=sha(p / "model.json"), thresholds=result))
        else:
            if meta["options"]["role"] != "dev" or not opt["qwen"]:
                raise ValueError("Qwen needs development diagnostics")
            write(dest / "adapters.json", learning.qwen_adapters(records, opt["qwen"], dest))
        summary = dict(
            operation=op,
            eligible_records=len(records),
            input_manifest=sha(Path(opt["training"]) / "manifest.json"),
            input_seal=sha(Path(opt["training"]) / "COMPLETE.json"),
        )
    elif track == "E5":
        schedule = e5_schedule(opt)
        if e5_resume is None:
            def recover(j):
                return recovery.trial(dest / j["key"], **{k: v for k, v in j.items() if k != "key"})
            rows = ledger(dest, schedule, recover)
        else:
            from .e5_checkpoint import durable_cases
            cache = dest.parent / (".checkpoint-" + dest.name)
            binding = {k: manifest[k] for k in ("head", "options", "source_sha256", "native_sources", "allocation",
                                                  "hardware", "cpu", "threads", "python", "sqlite")}
            binding["seed_archive"] = resume_evidence["checkpoint_record_sha256"]
            rows, phases = durable_cases(cache, dest, schedule, binding, archive, reused, recovery.trial)
            write(dest / "resume-phases.json", phases)
        summary = recovery_summary(rows)
    elif track == "E6":
        game_settings = opt.get("game") if op == "game" else None
        if op == "game" and not game_settings:
            raise ValueError("Register contracts, shared capacity and distinct objectives")
        contracts = load.provider_contracts(opt)
        modes = {"poll": "poll", "notify": "notify", "hybrid": "hybrid"}
        selected = opt.get("selected_wait")
        selected_model = None
        if selected is not None:
            if (
                not isinstance(selected, dict)
                or selected.get("wait") not in modes
                or selected.get("policy") not in (*ARMS, *FEATURE_ARMS, *SELECTORS, *learning.ARMS)
            ):
                raise ValueError("Freeze the selected policy and its waiting implementation")
            if selected.get("kind") == "learned":
                _, selected_model = fitted_policy(selected["policy"], selected["interface"], load_model(opt))
            elif selected["policy"] not in (*ARMS, *FEATURE_ARMS):
                raise ValueError("Register the fitted model for a learned waiting policy")
            modes["selected"] = "selected"
        schedule = []
        for level, n in enumerate(LOAD_DESIGN["clients"]):
            for rep in range(LOAD_DESIGN["repeats"]):
                grid = [
                    (contract, m, loss)
                    for contract in contracts
                    for m in modes
                    for loss in LOAD_DESIGN["loss"]
                ]
                offset = rep % len(grid)
                grid = grid[offset:] + grid[:offset]
                if rep % 2:
                    grid.reverse()
                for contract, m, loss in grid:
                    key = f"{n}-{rep}-{contract}-{m}-{loss}"
                    schedule.append(
                        (
                            key,
                            dict(
                                n=n,
                                rep=rep,
                                profile=SPLITS["load"][0] + LOAD_DESIGN["repeats"] * level + rep,
                                contract=contract,
                                mode=m,
                                loss=loss,
                                key=key,
                            ),
                        )
                    )

        def bench(j):
            ans = load.batch(
                dest / (hashlib.sha256(j["key"].encode()).hexdigest() + ".sqlite"),
                j["n"],
                j["rep"],
                modes[j["mode"]],
                j["loss"],
                opt,
                contracts[j["contract"]],
                selected_model,
            )
            return dict(ans, profile=j["profile"], contract=j["contract"], policy=j["mode"])

        rows = ledger(dest, schedule, bench)
        summary = load_summary(rows, contracts, game_settings)
    else:
        model_selection = (
            load_model(opt)
            if (
                track == "E3"
                and op == "evaluate"
                or track == "E4"
                and opt["model"]
                or final
                and any(p.get("kind") == "learned" for p in final["policies"].values())
            )
            else None
        )
        if final and model_selection:
            for key, name in (("model", "model.json"), ("selection", "selection.json")):
                if sha(Path(opt[key]) / name) != final.get(key + "_sha256"):
                    raise ValueError("Final model or threshold hash mismatch")
        with native.runtime() as rt:
            schedule = list(native.jobs(rt, role, opt, final))
            check_population(schedule, population(role, opt, final), role)
            prefix = verified_pilot(opt["pilot_prefix"], schedule, opt, manifest) if opt.get("pilot_prefix") else {}
            if prefix:
                write(dest / "pilot-reuse.json", dict(
                    seal_sha256=sha(Path(opt["pilot_prefix"]) / "COMPLETE.json"), reused=sorted(prefix),
                    newly_scheduled=len(schedule)-len(prefix),
                ))
            check_families(
                families
                + [
                    dict(
                        role=role,
                        schedule=j["case"],
                        profile=j["profile"],
                        parent=j["cluster"],
                        pair=j["cluster"],
                    )
                    for j in schedule
                ]
            )

            def episode(j):
                folder = dest / str(j["case"])
                if j["case"] in prefix:
                    shutil.copytree(Path(opt["pilot_prefix"]) / folder.name, folder)
                    return prefix[j["case"]]
                folder.mkdir()
                return experiment_one(rt, j, track, opt, folder, model_selection)

            collection_start = perf_counter_ns()
            rows = ledger(dest, [(j["case"], j) for j in schedule], episode)
            collection_ns = perf_counter_ns() - collection_start
        summary = reports(track, rows, opt)
        if track == "E3" and op == "collect":
            wires = [f for job in schedule for f in (dest / str(job["case"])).glob("*.json.gz")]
            n = len(schedule)
            summary.update(ledger_wall_ns=collection_ns, wire_files=len(wires),
                           raw_wire_bytes=sum(f.stat().st_size for f in wires),
                           schedule_db_bytes=(dest / "schedule.sqlite").stat().st_size,
                           completed=len(rows), missing=n-len(rows))
            if opt["pilot"]:
                total = SPLITS["train"][1]
                storage = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
                summary["linear_projection"] = dict(pilot_n=n, full_n=total,
                    pilot_preseal_bytes=storage, full_preseal_bytes=storage * total / n,
                    full_ledger_seconds=collection_ns / 1e9 * total / n,
                    remaining_compute_seconds=collection_ns / 1e9 * (total-n) / n,
                    assumption="same branch mix and resource conditions; excludes final sealing and prefix verification")
    write(dest / "summary.json", summary)
    committed = {str(file.relative_to(dest)): sha(file) for file in sorted(dest.rglob("*")) if file.is_file()}
    write(dest / "COMPLETE.json", dict(hashes=committed))
    return dict(output=str(dest), track=track, operation=op)
