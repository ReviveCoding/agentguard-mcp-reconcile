"""Paired, local Stage 6 study of a last paid receipt/closure action."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import sys
import tempfile
from time import perf_counter_ns
from types import SimpleNamespace

from work.provenance import source_identity

from .run import load_core, prepare_stage, run_cases
from .runtime import _destination, repository


ROOT = repository()
STAGE = ROOT / "work/06_followup"
SUM_FIELDS = ("verified", "handoff", "grounded", "calls", "ticks", "receipt_checks", "sql_selects",
              "inactive_submit", "invalid", "duplicate", "false_complete", "protected", "missed_budget")
CONTROL_FIELDS = ("verified", "calls", "ticks", "handoff", "grounded", "receipt_checks", "inactive_submit",
                  "duplicate", "false_complete", "invalid", "public_hash", "stop_hash", "settled_hash", "final_record_hash")
SPLITS = {"regression": (71993, 72400, 240), "calibration": (118309, 151000, 96),
          "confirmation": (830127, 162000, 2048)}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def frozen_module(name):
    path = STAGE / "src" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def historical():
    with (STAGE / "results/policy_actual_actions.csv").open() as stream:
        policy = {int(r["case"]): r["executed"] for r in csv.DictReader(stream) if r["policy"] == "tuned_rule"}
    reference = {}
    with gzip.open(STAGE / "results/action_outcomes.jsonl.gz", "rt") as stream:
        for line in stream:
            r = json.loads(line)
            if r["split"] == "test":
                i = r["case"]
                reference[i] = r["alternatives"][policy[i]] if r["eligible"] else r["native"]
    return reference


def historical_wire(log):
    result = []
    for exchange in log:
        reply = exchange["response"]
        final = reply.get("finalization", {})
        if final.get("replayed") is False and final.get("status") == "closed":
            # PASS 2 adds the adjudicated durable decision and first/replay bit to a legacy closure.
            final = {k:v for k,v in final.items() if k not in {"decision", "replayed"}}
            reply = dict(reply, finalization=final)
        result.append(dict(exchange, response=reply))
    return result


def workload(core, branches, split, n):
    seed, offset, _ = SPLITS[split]
    # Same frozen test generator, with alternate seed and disjoint calendar profiles.
    protocol = dict(core.PROTOCOL, branch_splits={"test": {"seed": seed, "n": n}})
    branches.PROTOCOL = protocol
    jobs = [dict(j, profile=offset+j["case"]) for j in branches.casebook("test")]
    if split == "regression":
        with (ROOT / "diagnostics/one_tick_reference.json").open() as stream:
            ids = {r["case"] for r in json.load(stream)}
        if len(ids) != 66:
            raise ValueError("Diagnostic regression population mismatch")
        jobs.sort(key=lambda j: (j["case"] not in ids, j["case"]))
    return jobs


class Meter:
    def __init__(self):
        self.selects = 0
        self.active = True
        self.wire_ns = 0

    def trace(self, sql):
        if sql.lstrip().upper().startswith("SELECT"):
            self.selects += 1


def attach_meter(core, meter, timed):
    base = core.Service

    class Service(base):
        def dispatch(self, q):
            if not timed:
                return super().dispatch(q)
            start = perf_counter_ns()
            try:
                return super().dispatch(q)
            finally:
                meter.wire_ns += perf_counter_ns() - start

        def __init__(self, *args):
            super().__init__(*args)
            original = self._open

            @contextmanager
            def connection(*, write=False):
                with original(write=write) as conn:
                    if meter.active:
                        conn.set_trace_callback(meter.trace)
                    yield conn
            self._open = connection

    core.Service = Service


def summarize(rows, scheduled, timed):
    from scipy.stats import binomtest
    out = {"scheduled": scheduled, "pairs": len(rows)}
    for arm in ("control", "candidate"):
        out[arm] = {k: sum(r[arm][k] for r in rows) for k in SUM_FIELDS}
        if timed and rows:
            values = sorted(r[arm]["episode_ms"] for r in rows)
            out[arm]["p95_episode_ms"] = values[math.ceil(.95 * len(values)) - 1]
            values = sorted(r[arm]["dispatch_ms"] for r in rows)
            out[arm]["p95_dispatch_sum_ms"] = values[math.ceil(.95 * len(values)) - 1]
        out[arm]["reasons"] = dict(Counter(r[arm]["reason"] for r in rows))
    for name, direction in [("gains", 1), ("losses", -1)]:
        out[name] = [r["case"] for r in rows if r["candidate"]["verified"] - r["control"]["verified"] == direction]
    if len(rows) == scheduled and scheduled:
        wins, losses = len(out["gains"]), len(out["losses"])
        changes = wins + losses
        out["delta"] = (wins - losses) / scheduled
        out["mcnemar_two_sided"] = binomtest(wins, changes).pvalue if changes else 1.0
        # Conservative simultaneous exact bounds for P(gain) - P(loss), by Bonferroni.
        g = binomtest(wins, scheduled).proportion_ci(.975)
        l = binomtest(losses, scheduled).proportion_ci(.975)
        out["paired_95ci"] = [g.low - l.high, g.high - l.low]
    return out


def confirmation_design(summary):
    import numpy as np
    from scipy.stats import binom, binomtest
    different = len(summary["gains"]) + len(summary["losses"])
    upper = binomtest(different, summary["scheduled"]).proportion_ci(.95).high
    discordance = max(.02, upper)
    for n in range(1024, 25089, 128):
        # Marginalize conditional two-sided exact sign-test power over discordant counts.
        counts = np.arange(int(binom.ppf(1-1e-12, n, discordance)) + 1)
        lower = binom.ppf(.025, counts, .5).astype(int)
        lower -= binom.cdf(lower, counts, .5) > .025 + 1e-14
        chance = (.02 + discordance) / (2 * discordance)
        reject = binom.cdf(lower, counts, chance) + binom.sf(counts-lower-1, counts, chance)
        power = float(binom.pmf(counts, n, discordance) @ reject)
        if power >= .80:
            return dict(scheduled=n, seed=SPLITS["confirmation"][0], profile_start=SPLITS["confirmation"][1],
                        calibration_pairs=summary["scheduled"], discordant=different, discordance_upper=upper,
                        target_difference=.02, mcnemar_power=power,
                        selection="fixed before fresh confirmation; power applies to McNemar, not to the conservative CI")
    raise ValueError("Sample-size grid exhausted")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--out", type=Path, required=True, help="Exclusive new run directory")
    p.add_argument("--calibration", type=Path, help="Completed calibration directory for fresh confirmation")
    p.add_argument("--measure-time", action="store_true", help="Record elapsed episode times only on an idle host")
    args = p.parse_args(argv)
    seed, offset, size = SPLITS[args.split]
    if args.split == "confirmation":
        p.error("The confirmation requires the original registered source. See docs/experiments.md.")
    if args.calibration is not None:
        p.error("Calibration input is reserved for the original registered confirmation.")
    identity = source_identity(ROOT)
    dest = args.out.resolve()
    if dest.parent != ROOT / "runs":
        _destination(dest)
    dest.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__), ROOT / "work/provenance.py", *(ROOT / "work/extensions" / f for f in
             ("run.py", "service.py", "scoring.py", "runtime.py", "evaluation.py")),
             *(STAGE / "src" / f for f in ("core.py", "branches.py", "learning.py")), STAGE / "protocol.json",
             STAGE / "inputs/calendar-runtime.zip"]
    if args.split == "regression":
        files.extend([STAGE / "results/policy_actual_actions.csv", STAGE / "results/action_outcomes.jsonl.gz",
                      ROOT / "diagnostics/one_tick_reference.json"])
    config = dict(split=args.split, scheduled=size, seed=seed, profiles=[offset, offset+size-1], calendar_seed="240061 + profile",
                  copied_generator="Stage 6 alternating held-out contract and timing law", rule=[0,12,2],
                  arms=["control","candidate"], support="all opt-in co-located simulation providers; uses native public lookup",
                  primary="on-time, independently verified workflow / all scheduled", cap=12,
                  interval="paired gain-minus-loss, simultaneous exact Bonferroni 95% interval",
                  calibration_rule="use upper endpoint of exact 95% two-sided discordance interval; size in 128-pair steps from 1024 to achieve 80% exact McNemar power at +2 pp",
                  safety="zero invalid, duplicate, false completion, protection or budget violations; zero lost completions",
                  timed=args.measure_time, model="none; public deterministic continuation",
                  hardware=next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                                if s.startswith("model name")), platform=platform.platform(), python=sys.version,
                  sqlite=sqlite3.sqlite_version, threads={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")},
                  **identity,
                  input_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                  output_path=str(dest), command=[sys.executable,"-B","-m","work.extensions.paired",*sys.argv[1:]])
    if args.calibration is not None:
        config["calibration_summary_sha256"] = hashlib.sha256((args.calibration / "summary.json").read_bytes()).hexdigest()
    write_json(dest / "protocol.json", config)
    reference = historical() if args.split == "regression" else {}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        core = load_core(prepare_stage(Path(tmp) / "stage", config))
        # Frozen branches and learning only define callables on import. No model is fitted.
        from unittest.mock import patch
        with patch.dict(sys.modules, {"core":core}):
            branches = frozen_module("branches")
            with patch.dict(sys.modules, {"branches":branches}):
                learning = frozen_module("learning")
        from public import rule
        continuation = SimpleNamespace(action=rule)
        core.tree = lambda: continuation

        class Tuned(branches.Choice):
            def act(self, facts, case, log):
                self.action = learning.thresholds(facts["features"], facts["available"], config["rule"])
                return super().act(facts, case, log)

        jobs = workload(core, branches, args.split, size)
        original_finish = core.finish
        meter = Meter()
        attach_meter(core, meter, args.measure_time)

        def finish(*a):
            meter.active = False  # exclude offline adjudication and post-deadline settlement
            return original_finish(*a)

        core.finish = finish
        with gzip.open(dest / "wire.jsonl.gz", "xt", encoding="utf-8") as traces:
            def pair(j):
                row = {"case": j["case"]}
                arms = ["control","candidate"] if j["case"] % 2 == 0 else ["candidate","control"]
                for arm in arms:
                    spec = j["spec"] if arm == "control" else dict(j["spec"], reconcile_finalize=True)
                    meter.active, meter.selects, meter.wire_ns = True, 0, 0
                    start = perf_counter_ns() if args.measure_time else None
                    metrics, log, _ = core.episode(dict(j,spec=spec), Tuned(None))
                    if start is not None:
                        metrics["episode_ms"] = (perf_counter_ns()-start)/1e6
                        metrics["dispatch_ms"] = meter.wire_ns / 1e6
                    metrics["sql_selects"] = meter.selects
                    if arm == "control" and reference:
                        metrics["legacy_public_hash"] = core.checksum(historical_wire(log))
                    traces.write(json.dumps(dict(case=j["case"], arm=arm, log=log))+"\n")
                    row[arm] = metrics
                if reference:
                    expected = reference[j["case"]]
                    legacy = dict(row["control"], public_hash=row["control"]["legacy_public_hash"])
                    row["reference_differences"] = {k:[expected[k],legacy[k]] for k in CONTROL_FIELDS
                                                    if expected[k] != legacy[k]}
                rows.append(row)
                if len(rows) % 32 == 0:
                    print(f"{len(rows)}/{size} paired schedules", flush=True)
                return {"status":"completed", "metrics":row}
            journal = run_cases(dest, jobs, pair)
    summary = summarize(rows, size, args.measure_time)
    summary["journal"] = journal
    summary["reference_mismatches"] = [r["case"] for r in rows if r.get("reference_differences")]
    if args.split == "regression":
        ids = {j["case"] for j in jobs[:66]}
        summary["budget_subset"] = summarize([r for r in rows if r["case"] in ids], 66, args.measure_time)
    if args.split == "calibration" and journal["ok"]:
        summary["confirmation_design"] = confirmation_design(summary)
    write_json(dest / "summary.json", summary)
    with (dest / "result.md").open("x", encoding="utf-8") as stream:
        stream.write(f"# {args.split} paired study\n\n"
                     f"Completed {len(rows)}/{size} scheduled pairs. The fixed control verified "
                     f"{summary['control']['verified']} requests and the candidate verified {summary['candidate']['verified']}. "
                     f"Paired gains {len(summary['gains'])}, losses {len(summary['losses'])}. "
                     f"Historical control mismatches {len(summary['reference_mismatches'])}.\n\n"
                     "See summary.json for safety, grounded handoffs, resource counts and the paired interval. "
                     "The regression and calibration splits are exploratory.\n")
    print(json.dumps({k:summary[k] for k in ("scheduled","pairs","gains","losses","reference_mismatches","journal")}))
    safe = all(s["protected"] == size and not any(s[k] for k in ("missed_budget","invalid","duplicate","false_complete"))
               for s in (summary["control"],summary["candidate"]))
    return 0 if journal["ok"] and safe and not summary["reference_mismatches"] and not summary["losses"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
