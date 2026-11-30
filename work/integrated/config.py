"""Independent profile allocations and study configuration. No case generator lives here."""

from pathlib import Path
import hashlib
import json
from math import isfinite

ROOT = Path(__file__).resolve().parents[2]
# (profile start, count, schedule seed). Fixed smoke designs use an enumerated index.
SPLITS = {
    "check": (1000000, 32, None),
    "train": (1100000, 2048, 731201),
    "dev": (1200000, 512, 731202),
    "weak": (1300000, 128, 731210),
    "independent": (1300128, 128, 731211),
    "stale": (1300256, 128, 731212),
    "missing": (1300384, 128, 731213),
    "recovery": (1400000, 32, 731220),
    "load": (1450000, 30, 731221),
}
FINAL_START = 1500000
LOAD_DESIGN = dict(
    clients=(1, 8, 24), repeats=10, loss=("normal", "early", "late"), order="rotate_by_repeat_reverse_odd"
)
SELECTORS = {"learned_shrink": "shrink", "learned_expand_shrink": "expand_shrink"}
DEFAULTS = dict(
    role="dev",
    operation="evaluate",
    pilot=False,
    provider_support=None,
    check_schedule=None,
    signal="both",
    delivery="normal",
    queue_fallback="pending",
    rule="B",
    high_queue=2,
    signal_delay=1,
    folds=5,
    ridge=1.0,
    min_support=None,
    margin=None,
    training=None,
    pilot_prefix=None,
    model=None,
    selection=None,
    final=None,
    scenarios=None,
    max_n=None,
    cost_scenarios=None,
    game=None,
    qwen=None,
    selected_wait=None,
    queue_information=["hidden"],
    batch_seed=731221,
    load_timeout_ms=200,
    poll_ms=3,
    commit_ms=20,
    resamples=5000,
    analysis_seed=731230,
    costs=[0.5, 1, 2],
    manifests=[],
    fault_order=["revoke_first", "deliver_first"],
    queue_mix=None,
)
ARMS = ("A", "B", "C", "D", "E", "F", "pending")
DEVELOPMENT_ARMS = (*ARMS, "after_lookup")
FEATURE_ARMS = ("baseline", "expand", "shrink", "expand_shrink")


def qwen_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError("Qwen settings must be an object")
    for field, minimum in (("repeated_small_model_misses", 2), ("same_interface_recoverable", 1)):
        value = settings.get(field)
        if type(value) is not int or value < minimum:
            raise ValueError("Qwen needs repeated development misses and a recoverable same-interface case")
    if not isinstance(settings.get("local_model"), str) or not settings["local_model"].strip():
        raise ValueError("Qwen needs a local model path")
    if not isinstance(settings.get("device", "cpu"), str):
        raise ValueError("Invalid Qwen device")


def configuration(track=None, path=None, role_override=None, delivery_override=None):
    values = dict(DEFAULTS)
    if track == "E5":
        values["role"] = "recovery"
    if track == "E6":
        values["role"] = "load"
    if path:
        extra = json.loads(Path(path).read_text())
        if not isinstance(extra, dict) or set(extra) - set(values):
            raise ValueError("Unknown configuration fields")
        values.update(extra)
    if role_override is not None:
        values["role"] = role_override
    if delivery_override is not None:
        values["delivery"] = delivery_override
    role = values["role"]
    if role not in {*SPLITS, "final"} or values["rule"] not in DEVELOPMENT_ARMS:
        raise ValueError("Unknown allocation or fixed policy")
    if values["check_schedule"] is not None:
        if track != "E1" or role != "check":
            raise ValueError("Fixed functional schedules are restricted to E1 check")
        read_check_schedule(values)
    support = values["provider_support"]
    if support is not None and (
        not isinstance(support, list) or not support or any(type(v) is not bool for v in support)
    ):
        raise ValueError("provider_support must be a nonempty cycle of boolean capabilities")
    if values["signal"] not in ("none", "approval", "receipt", "both", "placebo", "requery", "conditional"):
        raise ValueError("Unknown notification contract")
    if values["delivery"] not in ("normal", "duplicate", "delayed", "lost", "reverse"):
        raise ValueError("Unknown delivery mode")
    if values["queue_fallback"] not in ("pending", "always", "never") or values["high_queue"] not in (
        0,
        1,
        2,
    ):
        raise ValueError("Invalid public queue rule")
    for key in ("signal_delay", "folds", "resamples", "poll_ms", "commit_ms", "load_timeout_ms"):
        if type(values[key]) is not int or values[key] < (2 if key == "folds" else 1):
            raise ValueError(f"Invalid {key}")
    if (
        type(values["pilot"]) is not bool
        or type(values["ridge"]) not in (float, int)
        or not isfinite(values["ridge"])
        or values["ridge"] <= 0
        or values["costs"] != [0.5, 1, 2]
    ):
        raise ValueError("Invalid regularization or cost sensitivity")
    if values["pilot"] and role != "train":
        raise ValueError("The 256-schedule pilot is a subset of training only")
    if values["pilot_prefix"] is not None and (
        track != "E3" or role != "train" or values["operation"] != "collect" or values["pilot"]
    ):
        raise ValueError("Only full E3 training collection can reuse the pilot")
    operations = {
        "E3": {"evaluate", "collect", "fit", "select", "qwen"},
        "E7": {"evaluate", "power"},
        "E6": {"evaluate", "game"},
    }
    if values["operation"] not in operations.get(track, {"evaluate"}):
        raise ValueError("Operation incompatible with track")
    if role == "final" and track != "E7":
        raise ValueError("Final allocation is reserved for E7")
    if track == "E5" and role != "recovery" or track == "E6" and role != "load":
        raise ValueError("Dedicated allocation required")
    if track not in ("E5", "E6") and role in ("recovery", "load"):
        raise ValueError("Reserved operational profiles")
    if values["fault_order"] != ["revoke_first", "deliver_first"]:
        raise ValueError("Both delivery orders are required")
    if values.get("max_n") is not None and (
        type(values["max_n"]) is not int or values["max_n"] < 128 or values["max_n"] % 128
    ):
        raise ValueError("Use 128-pair candidate sizes")
    for key in ("training", "model", "selection"):
        if values[key] is not None and not isinstance(values[key], str):
            raise ValueError(f"Invalid artifact path: {key}")
    if not isinstance(values["manifests"], list) or not all(isinstance(p, str) for p in values["manifests"]):
        raise ValueError("Manifests must be paths to allocation metadata")
    for key in ("analysis_seed", "batch_seed"):
        if type(values[key]) is not int or values[key] < 0:
            raise ValueError(f"Invalid {key}")
    if values.get("final") is not None:
        f = values["final"]
        if not isinstance(f, dict):
            raise ValueError("Final registration must be an object")
        if f.get("policies") is not None and (
            not isinstance(f["policies"], dict)
            or not all(isinstance(v, dict) for v in f["policies"].values())
        ):
            raise ValueError("Final policies must be named policy objects")
        if f.get("n") is not None and (type(f["n"]) is not int or f["n"] < 2):
            raise ValueError("Final N must be an integer of at least two")
    opt = values["operation"]
    if role == "train" and opt == "evaluate" and (track == "E3" or track == "E4" and values["model"]):
        raise ValueError("Evaluate the fitted policy on an independent role")
    if track == "E3" and (
        opt == "fit"
        and role != "train"
        or opt in ("select", "qwen")
        and role != "dev"
        or opt == "collect"
        and role not in ("check", "train", "dev")
    ):
        raise ValueError("Data role incompatible with collection, fitting or selection")
    if track == "E6" and values["game"] is not None:
        game = values["game"]
        if not isinstance(game, dict) or not isinstance(game.get("contracts"), dict) or not game["contracts"]:
            raise ValueError("Register nonempty provider contracts")
        for obj in game["contracts"].values():
            if not isinstance(obj, dict) or set(obj) - {"capacity", "notify_every", "price", "service_ms"}:
                raise ValueError("Unknown provider contract settings")
            for k in ("capacity", "notify_every"):
                v = obj.get(k, 1)
                if type(v) is not int or v <= 0:
                    raise ValueError(f"Invalid {k}")
            for k in ("price", "service_ms"):
                v = obj.get(k, 0)
                if type(v) not in (int, float) or not isfinite(v) or v < 0:
                    raise ValueError(f"Invalid {k}")
        modes = {"poll", "notify", "hybrid"} | ({"selected"} if values["selected_wait"] else set())
        if game.get("fixed_policy") not in modes or type(game.get("distinct_objectives")) is not bool:
            raise ValueError("Register a valid fixed policy and objectives")
        for k in ("agent_deadline_reward", "agent_delay_cost", "provider_read_cost", "capacity_cost"):
            v = game.get(k)
            if type(v) not in (int, float) or not isfinite(v) or v < 0:
                raise ValueError(f"Invalid {k}")
    if values["qwen"] is not None:
        qwen_settings(values["qwen"])
    information = values["queue_information"]
    if (
        not isinstance(information, list)
        or not information
        or len(set(information)) != len(information)
        or any(v not in ("public", "hidden") for v in information)
    ):
        raise ValueError("Select distinct public or hidden queue information conditions")
    if values["selected_wait"] is not None:
        picked = values["selected_wait"]
        if not isinstance(picked, dict) or picked.get("wait") not in ("poll", "notify", "hybrid"):
            raise ValueError("Missing selected waiting behavior")
        if picked.get("kind") == "learned":
            from .learning import ARMS as learned

            if (
                picked.get("policy") not in (*learned, *SELECTORS)
                or picked.get("interface") not in ("old", "new")
                or picked.get("policy") in SELECTORS
                and picked["interface"] != "new"
            ):
                raise ValueError("Unknown learned waiting policy")
        elif picked.get("policy") not in (*ARMS, *FEATURE_ARMS):
            raise ValueError("Unknown selected rule")
    return values


def read_check_schedule(opt):
    ref = opt["check_schedule"]
    if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
        raise ValueError("Expected a path and SHA-256 for the fixed check schedule")
    raw = (ROOT / ref["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError("Fixed check schedule hash mismatch")
    jobs = json.loads(raw)
    first, count, _ = SPLITS["check"]
    cycle = opt["provider_support"]
    if not cycle or not isinstance(jobs, list) or len(jobs) != count:
        raise ValueError("Fixed check schedule needs the full check allocation and provider cycle")
    for index, job in enumerate(jobs):
        ident = first + index
        if (job["role"] != "check" or any(job[k] != ident for k in ("case", "cluster", "profile"))
                or job["spec"]["reconcile_finalize"] is not cycle[index % len(cycle)]):
            raise ValueError("Fixed check schedule allocation or provider mismatch")
        if "calendar_profile" in job and not 72400 <= job["calendar_profile"] < 72640:
            raise ValueError("Only historical regression calendars may be replayed in a check slot")
    return jobs


def prerequisites(track, opt):
    operation = opt["operation"]
    fields = []
    if track == "E3":
        fields = {
            "fit": ["training"],
            "select": ["training", "model"],
            "evaluate": ["model", "selection"],
            "qwen": ["training", "qwen"],
        }.get(operation, [])
    if track == "E6" and operation == "game":
        fields = ["game"]
    if (
        track == "E7"
        and operation == "evaluate"
        and any(p.get("kind") == "learned" for p in ((opt.get("final") or {}).get("policies") or {}).values())
    ):
        fields = ["model", "selection"]
    if track == "E7" and operation == "power":
        from .inference import planning_missing

        fields = ["max_n", *planning_missing(opt)]
    if (
        track == "E4"
        and (opt["model"] or opt["selection"])
        or track == "E6"
        and (opt["selected_wait"] or {}).get("kind") == "learned"
    ):
        fields += ["model", "selection"]
    return [k for k in fields if opt.get(k) is None]


def check_allocations(intervals):
    used = sorted(intervals)
    for i, (lo, hi, name) in enumerate(used):
        if type(lo) is not int or type(hi) is not int or lo > hi or i and lo <= used[i - 1][1]:
            raise ValueError(f"Overlapping or invalid allocation {name}")


def check_families(rows):
    owners = {}
    for row in rows:
        for field in ("schedule", "profile", "pair", "parent"):
            identity = row.get(field)
            if identity is None:
                continue
            if type(identity) not in (str, int) or not str(identity).strip():
                raise ValueError("Invalid schedule identity")
            key = ("profile" if field == "profile" else "family", str(identity))
            if owners.setdefault(key, row["role"]) != row["role"]:
                raise ValueError(f"Split leak through {field}")
    return owners
