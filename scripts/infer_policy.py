"""Replay the frozen compact and rank-eight calendar policies without training."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "work/06_followup"
RESULTS = ROOT / "results"
ACTIONS = json.loads((ROOT / "protocol.json").read_bytes())["branch_actions"]
CATEGORIES = [(0, 1)] * 4 + [(0, 1, 2), (0, 1), (3, 4), (8, 10, 12, 13),
                            ("unknown", "pending", "absent", "unsupported"), ("unread", "active")]
ARMS = ("fixed_sft", "outcome", "generic_process", "targeted_process")
SEEDS = (17, 37, 71)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_rows(path):
    if path:
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    else:
        rows = [r for r in json.loads(gzip.decompress((RESULTS / "public_policy_training.json.gz").read_bytes()))
                if r["s"] in ("dev", "test")]
    if not rows:
        raise ValueError("No records")
    for row in rows:
        x = row["x"]
        if len(x) != 10 or any(v not in choices for v, choices in zip(x, CATEGORIES)):
            raise ValueError("Unexpected public state")
        row["available"] = row.get("available", []) if path else [
            a for a, value in zip(ACTIONS, row["r"]) if value is not None]
        if not row["available"] or not set(row["available"]) <= set(ACTIONS):
            raise ValueError("Supply at least one valid action")
    return rows


def compact(rows, folder, keys):
    features = np.array([[float(a == b) for a, group in zip(r["x"], CATEGORIES) for b in group]
                         + [(r["x"][7] - r["x"][6]) / 10] for r in rows])
    for key in keys:
        file = folder / "weights" / (key + ".npz")
        if digest(file) != digest(RESULTS / "weights" / file.name):
            raise ValueError(f"Unexpected parameter file {key}")
        with np.load(file, allow_pickle=False) as p:
            yield key, np.tanh(features @ p["W"] + p["b"]) @ p["H"] + p["c"]


def qwen(rows, folder, keys, model):
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    from qwen_policy import Policy, generate_cache, state_text

    torch.set_num_threads(1)
    for entry in (ROOT / "inputs/qwen_model_assets.sha256").read_text().splitlines():
        sha, name = entry.split()
        if digest(model / name) != sha:
            raise ValueError(f"Base model mismatch for {name}")
    archive = folder / "qwen_adapters.tar.gz"
    if digest(archive) != "acb81b4b44ad2cddf5a75b2a7864b684113f891ab4517a9b23250314a54a7fb6":
        raise ValueError("Adapter digest mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        from contextlib import redirect_stdout
        with redirect_stdout(sys.stderr):
            cache = generate_cache(model, Path(tmp) / "features.pt", rows, "cpu")
    lookup = {s: i for i, s in enumerate(cache["strings"])}
    ix = [lookup[state_text(r["x"])] for r in rows]
    net = Policy(cache).eval()
    with tarfile.open(archive, "r:gz") as tar, torch.inference_mode():
        for key in keys:
            with tar.extractfile("adapters/" + key + ".npz") as f:
                with np.load(io.BytesIO(f.read()), allow_pickle=False) as p:
                    for name, value in net.named_parameters():
                        value.copy_(torch.from_numpy(p[name]))
            scores, _ = net(cache["h"][ix], cache["z"][ix])
            yield key, scores.numpy()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=RESULTS)
    cli.add_argument("--input", type=Path, help="JSON lines with x and available")
    cli.add_argument("--qwen", type=Path, help="Directory containing the original Qwen snapshot")
    cli.add_argument("--arm", choices=ARMS, default="targeted_process")
    cli.add_argument("--seed", type=int, choices=SEEDS, default=17)
    args = cli.parse_args()
    rows = load_rows(args.input)
    keys = [f"{arm}_s{s}" for arm in ARMS for s in SEEDS] if not args.input else [f"{args.arm}_s{args.seed}"]
    mask = np.array([[a in r["available"] for a in ACTIONS] for r in rows])
    if not args.input:
        if args.qwen:
            result = json.loads(gzip.decompress((RESULTS / "qwen_fit.json.gz").read_bytes()))
            ref = {(f"{arm}_s{s}", split, case): (raw, pick)
                   for s, arm, split, case, raw, pick in result["predictions"]}
        else:
            with (RESULTS / "policy_decisions.csv").open(newline="") as f:
                ref = {(r["policy"], "test", int(r["case"])): (ACTIONS.index(r["proposed"]), ACTIONS.index(r["executed"]))
                       for r in csv.DictReader(f) if r["eligible"] == "1" and r["policy"] in keys}
    outputs = qwen(rows, args.weights, keys, args.qwen) if args.qwen else compact(rows, args.weights, keys)
    seen = set()
    if not args.input and not args.qwen:
        with gzip.open(RESULTS / "action_outcomes.jsonl.gz", "rt") as f:
            cases = [r for r in map(json.loads, f) if r["split"] == "test"]
        summary = json.loads((RESULTS / "learning_summary.json").read_bytes())["policies"]
    for key, logits in outputs:
        if logits.shape != mask.shape or not np.isfinite(logits).all():
            raise ValueError("Invalid logits")
        raw = logits.argmax(axis=1)
        pick = np.where(mask, logits, -np.inf).argmax(axis=1)
        if not args.input and not args.qwen:
            by_case = {r["i"]: ACTIONS[a] for r, a in zip(rows, pick) if r["s"] == "test"}
            outcomes = [r["alternatives"][by_case[r["case"]]] if r["eligible"] else r["native"]
                        for r in cases]
            if len(outcomes) != 240 or sum(o["verified"] for o in outcomes) != summary[key]["verified"]:
                raise ValueError(f"Completion count differs for {key}")
        for j, r in enumerate(rows):
            if args.input:
                print(json.dumps(dict(row=j, proposed=ACTIONS[raw[j]], executed=ACTIONS[pick[j]])))
            elif args.qwen or r["s"] == "test":
                k = (key, r["s"], r["i"])
                if k in seen or ref[k] != (raw[j], pick[j]):
                    raise ValueError(f"Prediction mismatch for {k}")
                seen.add(k)
    if not args.input:
        if seen != set(ref) or len(seen) != (3648 if args.qwen else 2316):
            raise ValueError("Incomplete test coverage")
        print(f"Matched {len(seen)} pairs of proposed and executed actions across {len(keys)} policies.")


if __name__ == "__main__":
    main()
