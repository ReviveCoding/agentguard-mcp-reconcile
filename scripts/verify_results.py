"""Check the shipped paired outcomes and compare optional SQLite replays."""

import argparse
from collections import Counter
import gzip
import json
from math import comb, isclose
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
ARMS = ("A", "B", "C", "D", "E", "F", "pending")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def open_ledger(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def sign_test(gains, losses):
    discordant = gains + losses
    tail = sum(comb(discordant, i) for i in range(min(gains, losses) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def check_sample(split, replay):
    directory = EVIDENCE / split
    summary = read_json(directory / "summary.json")
    with gzip.open(directory / "pairs.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    cases = {row["case"]: row for row in rows}
    profiles = {row["profile"] for row in rows}
    count = len(rows)
    require(count == len(cases) == len(profiles) == summary["scheduled"] == summary["pairs"], split + " denominator")
    require(all(r["status"] == "completed" for r in rows), split + " incomplete journal")
    for arm in ("control", "candidate"):
        expected = summary[arm]
        for key in expected.keys() - {"reasons"}:
            require(sum(row[arm][key] for row in rows) == expected[key], f"{split} {arm} {key}")
        require(Counter(row[arm]["reason"] for row in rows) == expected["reasons"], f"{split} {arm} terminal reasons")
    gains = sorted(r["case"] for r in rows if r["candidate"]["verified"] > r["control"]["verified"])
    losses = sorted(r["case"] for r in rows if r["candidate"]["verified"] < r["control"]["verified"])
    require(gains == summary["gains"] and losses == summary["losses"], split + " discordant cases")
    require(isclose((len(gains) - len(losses)) / count, summary["delta"]), split + " paired difference")
    require(isclose(sign_test(len(gains), len(losses)), summary["mcnemar_two_sided"]), split + " paired test")
    if replay:
        with open_ledger(replay / "cases.sqlite") as db:
            records = db.execute("SELECT id, job, status, result FROM cases ORDER BY id")
            observed_count = 0
            for case, plan, status, result in records:
                observed_count += 1
                job = json.loads(plan)
                metrics = json.loads(result)["metrics"]
                observed = {"case": case, "profile": job["profile"], "deadline": job["deadline"], "status": status}
                observed.update({arm: metrics[arm] for arm in ("control", "candidate")})
                require(observed == cases[case], f"{split} replay differs for case {case}")
            require(observed_count == count, split + " replay denominator")
    print(f"{split}: {count} pairs, {len(gains)} gains, {len(losses)} losses")
    return profiles


def check_functional(replay):
    boundary = read_json(EVIDENCE / "functional/e1-boundary.json")
    expected = read_json(EVIDENCE / "functional/e1-fixed-pairs.json")
    observed = boundary["fixed32"]
    require(boundary["pass_gate"] and observed["pass_gate"] and not observed["failures"], "functional gate")
    require(observed["support_counts"] == {"supported": 16, "unsupported": 16}, "provider balance")
    require(all(observed["arm_denominators"][arm] == observed["support_counts"] for arm in ARMS), "arm denominators")
    cases = {r["case"]: r for r in observed["case_evidence"]}
    require(len(cases) == expected["n"] == 32, "functional case count")
    require(observed["supported_path_counts"]["B"]["reconcile_finalize"] >= 1, "combined boundary")
    require(observed["supported_path_counts"]["C"]["lookup"] >= 1, "separate boundary")
    for arm in ARMS:
        require(observed["combined_calls"][arm]["unsupported"] == 0, "capability fallback " + arm)
    if replay:
        with open_ledger(replay / "schedule.sqlite") as db:
            rows = db.execute("SELECT id, status, result FROM jobs").fetchall()
        require({int(r[0]) for r in rows} == set(cases), "functional replay schedules")
        for case_id, status, data in rows:
            require(status == "done", "functional replay incomplete " + case_id)
            result = json.loads(data)["arms"]
            require(set(result) == set(ARMS), "functional replay arms " + case_id)
            for arm in ARMS:
                ref = cases[int(case_id)]["arms"][arm]
                with gzip.open(replay / case_id / (arm + ".json.gz"), "rt", encoding="utf-8") as f:
                    trace = json.load(f)
                require(trace["public_hash"] == result[arm]["public_hash"] == ref["public_hash"], f"public trace {case_id}/{arm}")
                require(len(trace["wire"]) == ref["wire_calls"], f"wire calls {case_id}/{arm}")
                require(result[arm]["verified"] == ref["verified"] and result[arm]["reason"] == ref["terminal"], f"outcome {case_id}/{arm}")
        summary = read_json(replay / "summary.json")
        for arm in ARMS:
            require(summary[arm]["all"] == expected["arms"][arm]["paired"], "paired functional result " + arm)
    print(f"functional: {len(cases)} schedules, {len(cases) * len(ARMS)} arm records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("regression", "calibration", "functional"):
        parser.add_argument("--" + name, type=Path, help="Output directory of the corresponding replay")
    args = parser.parse_args()
    regression = check_sample("regression", args.regression)
    calibration = check_sample("calibration", args.calibration)
    require(regression.isdisjoint(calibration), "overlapping calibration and regression profiles")
    check_functional(args.functional)


if __name__ == "__main__":
    main()
