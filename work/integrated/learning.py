"""E3 schedule-grouped temporal alignment and action-value estimation."""

from collections import defaultdict
from dataclasses import fields
from statistics import mean
from math import isfinite
from .policy import View, BRANCHES, digest

ARMS = (
    "rule",
    "time",
    "residual",
    "time_residual",
    "direct",
    "time_direct",
    "small_tree",
    "probability_cost",
)
STATES = (
    "unsent",
    "unknown",
    "not_sent",
    "weak_absent",
    "absent",
    "unsupported",
    "pending",
    "failed",
    "success",
)


def restore(public):
    public = {"reference_action": "native", **public}
    if set(public) != {f.name for f in fields(View)}:
        raise ValueError("Unexpected or missing public observation fields")
    v = dict(public)
    for k in ("confirmed", "latest", "versions", "signals", "first_ages", "last_submission", "epochs"):
        v[k] = tuple(v[k])
    return View(**v)


def features(v):
    if not isinstance(v, View):
        raise TypeError("Only a public View may be encoded")
    x = [
        v.tick,
        12 - v.calls,
        v.deadline - v.tick,
        v.revision,
        v.allowed is True,
        v.allowed is False,
        v.authority_age,
        v.evidence_age,
        -1 if v.queue is None else v.queue,
        -1 if v.queue_age is None else v.queue_age,
        v.strong,
        v.replay,
        v.atomic,
        v.lookup,
    ]
    for ok, status, version in zip(v.confirmed, v.latest, v.versions, strict=True):
        x.extend([ok, version, *[status == s for s in STATES]])
    x.extend(-1 if age is None else age for age in v.first_ages)
    for status in v.last_submission:
        x.extend(status == s for s in STATES)
    x.extend([v.inline, v.churn, *v.epochs])
    x.extend(v.reference_action == a for a in (*BRANCHES, "bundle", "reserve_wait"))
    x.extend(any(m[0] == kind for m in v.signals) for kind in ("approval", "receipt", "wake"))
    return [float(a) for a in x]


def fixed(v):
    legal = v.legal()
    if v.replay and not v.strong and "retry" in legal and not v.pending and v.room >= 3:
        return "retry"
    if v.pending and "wait_lookup" in legal:
        return "wait_lookup"
    if "lookup" in legal:
        return "lookup"
    return "handoff"


def outcome(target, h):
    age = target["end"] - target["start"]
    if age < 0 or target["event"] not in {"success", "failed", "revoked", "censored"}:
        raise ValueError("Invalid follow-up")
    if target["event"] == "censored" and age < h:
        return None
    return int(target["event"] == "success" and age <= h)


def calibration(predictions, targets, h, weights=None, *, independent=False):
    if len(predictions) != len(targets) or weights is not None and len(weights) != len(targets):
        raise ValueError("Predictions and follow-up must align")
    if weights is not None and (not independent or any(not isfinite(w) or not 0 < w <= 1 for w in weights)):
        raise ValueError("IPCW needs conditional independent censoring and positive follow-up probabilities")
    horizons = [h] * len(targets) if type(h) is int else list(h)
    if len(horizons) != len(targets) or any(type(k) is not int or k < 1 for k in horizons):
        raise ValueError("Invalid scoring horizons")
    terms = []
    bins = defaultdict(list)
    for i, (p, t) in enumerate(zip(predictions, targets)):
        if not 0 <= p <= 1:
            raise ValueError("Invalid probability")
        label = outcome(t, horizons[i])
        if label is None:
            continue
        terms.append((p - label) ** 2 / (weights[i] if weights is not None else 1))
        bins[min(9, int(p * 10))].append((p, label))
    return dict(
        n=len(targets),
        known=len(terms),
        censored=len(targets) - len(terms),
        brier=sum(terms) / (len(targets) if weights is not None else len(terms)) if terms else None,
        bins={
            k: dict(n=len(b), predicted=mean(x for x, y in b), observed=mean(y for x, y in b))
            for k, b in bins.items()
        },
    )


def linear(xs, ys, alpha):
    from sklearn.linear_model import Ridge

    if not xs:
        return None
    m = Ridge(alpha=alpha).fit(xs, ys)
    return [float(m.intercept_), *m.coef_.tolist()]


def predict(weights, x):
    if weights is None:
        return None
    return weights[0] + sum(a * b for a, b in zip(weights[1:], x, strict=True))


def nuisance(rows, opt):
    table = defaultdict(list)
    xs = [features(restore(r["public"])) for r in rows]
    times = []
    for h in range(1, 14):
        known = [
            (x, outcome(r["target"], h)) for r, x in zip(rows, xs) if outcome(r["target"], h) is not None
        ]
        times.append(linear([x for x, y in known], [y for x, y in known], opt["ridge"]))
    for r in rows:
        v = restore(r["public"])
        base = r["actual"]
        for a, val in r["values"].items():
            table[group(v, a)].append(val - base)
    return dict(time=times, table={k: [len(x), mean(x)] for k, x in table.items()})


def group(v, a):
    return repr((v.strong, v.replay, v.pending, v.queue, a))


def cdf(model, v):
    xs = features(v)
    p = 0.0
    out = []
    for weights in model["time"]:
        ph = predict(weights, xs)
        p = max(p, min(1, ph)) if ph is not None else p
        out.append(p)
    return out


def restricted_wait(probabilities, horizon):
    # At the anchor the target receipt is outstanding, so S(0)=1.
    if not 1 <= horizon <= len(probabilities):
        raise ValueError("Horizon outside fitted sequence")
    return 1 + sum(1 - p for p in probabilities[: horizon - 1])


def time_features(model, v):
    ps = cdf(model, v)
    horizon = min(len(ps), max(1, v.deadline - v.tick))
    return [restricted_wait(ps, horizon), ps[horizon - 1]]


def folds(rows, k):
    ids = sorted({r["family"] for r in rows}, key=lambda v: digest(v))
    if len(ids) < k or k < 2:
        raise ValueError("Insufficient independent training schedules")
    assign = {i: pos % k for pos, i in enumerate(ids)}
    return [assign[r["family"]] for r in rows]


def small_tree(xs, ys):
    if not xs:
        return None
    from sklearn.tree import DecisionTreeRegressor

    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=2, random_state=0).fit(xs, ys).tree_
    return dict(
        left=tree.children_left.tolist(),
        right=tree.children_right.tolist(),
        feature=tree.feature.tolist(),
        threshold=tree.threshold.tolist(),
        value=tree.value[:, 0, 0].tolist(),
    )


def tree_value(tree, x):
    if tree is None:
        return None
    i = 0
    while tree["left"][i] != tree["right"][i]:
        i = tree["left"][i] if x[tree["feature"][i]] <= tree["threshold"][i] else tree["right"][i]
    return tree["value"][i]


def train(rows, opt):
    if not rows or any(r["role"] != "train" for r in rows):
        raise ValueError("Training-only branch targets required")
    assignment = folds(rows, opt["folds"])
    oof = {}
    for f in range(opt["folds"]):
        nu = nuisance([r for i, r in enumerate(rows) if assignment[i] != f], opt)
        for i, r in enumerate(rows):
            if assignment[i] != f:
                continue
            v = restore(r["public"])
            oof[i] = (time_features(nu, v), {a: nu["table"].get(group(v, a), [0, 0])[1] for a in r["values"]})
    model = nuisance(rows, opt)
    model["actions"] = {}
    public_features = [features(restore(r["public"])) for r in rows]
    augmented = [x + oof[i][0] for i, x in enumerate(public_features)]
    reference = [r["actual"] for r in rows]
    model["reference_value"] = dict(
        direct=linear(public_features, reference, opt["ridge"]),
        time_direct=linear(augmented, reference, opt["ridge"]),
        small_tree=small_tree(public_features, reference),
    )
    for action in BRANCHES:
        ix = [i for i, r in enumerate(rows) if action in r["values"]]
        xs = [features(restore(rows[i]["public"])) for i in ix]
        xt = [x + oof[i][0] for x, i in zip(xs, ix)]
        y = [rows[i]["values"][action] for i in ix]
        residual = [v - rows[i]["actual"] - oof[i][1][action] for i, v in zip(ix, y)]
        model["actions"][action] = dict(
            small_tree=small_tree(xs, y),
            direct=linear(xs, y, opt["ridge"]),
            time_direct=linear(xt, y, opt["ridge"]),
            residual=linear(xs, residual, opt["ridge"]),
            time_residual=linear(xt, residual, opt["ridge"]),
        )
    model["folds"] = {str(r["family"]): f for r, f in zip(rows, assignment)}
    model["oof"] = [
        dict(family=r["family"], time=oof[i][0], baseline=oof[i][1], fold=assignment[i])
        for i, r in enumerate(rows)
    ]
    return model


def action_for(model, arm, v, support, margin):
    base = v.reference_action
    if arm == "rule":
        return "reference"
    if arm == "probability_cost":
        return historical_action(model["historical_probability_cost"], v)
    if support is None or margin is None:
        raise ValueError("Development-selected fallback thresholds required")
    xt = time_features(model, v) if arm.startswith("time") else []
    xs = features(v)
    legal = [a for a in BRANCHES if a in v.legal()]
    if arm == "time":
        if model["table"].get(group(v, base), [0, 0])[0] < support:
            return "reference"
        if base in ("lookup", "wait_lookup") and "wait_lookup" in legal:
            return "wait_lookup" if xt[0] > 1 + margin and v.room >= 3 else "lookup"
        return "reference"
    vals = {}
    for a in legal:
        count, ref = model["table"].get(group(v, a), [0, 0])
        if count < support:
            continue
        fit = model["actions"][a]
        val = (
            tree_value(fit[arm], xs)
            if arm == "small_tree"
            else predict(fit[arm], xs + xt if arm.startswith("time_") else xs)
        )
        if val is not None and "residual" in arm:
            val += ref
        if val is not None:
            vals[a] = val
    if not vals:
        return "reference"
    best = max(vals, key=vals.get)
    if "residual" in arm:
        gain = vals[best]
    else:
        reference = model["reference_value"][arm]
        predicted = tree_value(reference, xs) if arm == "small_tree" else predict(reference, xs + xt)
        gain = vals[best] - predicted
    return best if gain > margin else "reference"


def select(rows, model):
    if not rows or any(r["role"] != "dev" for r in rows):
        raise ValueError("Selection requires independent dev rows")
    if set(str(r["family"]) for r in rows) & set(model["folds"]):
        raise ValueError("Training/development family overlap")
    result = {}
    for arm in ARMS:
        candidates = []
        for support in (2, 5, 10, 20):
            for margin in (0, 0.01, 0.03, 0.05):
                picks = [action_for(model, arm, restore(r["public"]), support, margin) for r in rows]
                candidates.append(
                    (
                        mean(
                            r["actual"] if a == "reference" else r["values"][a] for r, a in zip(rows, picks)
                        ),
                        support,
                        margin,
                    )
                )
        score, support, margin = max(candidates)
        result[arm] = dict(min_support=support, margin=margin, development_utility=score)
    return result


def qwen_adapters(rows, settings, out):
    """Optional local historical adapters as comparators on fresh public inputs."""
    import io
    import tarfile
    from pathlib import Path

    from .config import qwen_settings

    qwen_settings(settings)
    from work.extensions.paired import frozen_module, STAGE
    import numpy as np
    import torch

    q = frozen_module("qwen_policy")
    # Historical vocabulary follows receipt, owner, wait, replay, handoff.
    actions = ("lookup", "owner", "wait_lookup", "retry", "handoff")
    encoded = []
    for r in rows:
        v = restore(r["public"])
        legacy = legacy_public(v)
        encoded.append(
            dict(
                x=[
                    int(v.strong),
                    int(v.replay),
                    int(v.inline),
                    int(v.lookup),
                    max(0, v.queue or 0),
                    v.churn,
                    v.tick,
                    v.deadline,
                    legacy["last"],
                    legacy["current_auth"],
                ]
            )
        )
    from time import perf_counter_ns

    started = perf_counter_ns()
    cache = q.generate_cache(
        Path(settings["local_model"]), out / "features.pt", encoded, settings.get("device", "cpu")
    )
    feature_build_ns = perf_counter_ns() - started
    positions = {s: i for i, s in enumerate(cache["strings"])}
    ix = [positions[q.state_text(r["x"])] for r in encoded]
    mask = torch.tensor([[a in r["values"] for a in actions] for r in rows])

    results = {}
    with tarfile.open(STAGE / "results/qwen_adapters.tar.gz") as archive, torch.no_grad():
        for seed in (17, 37, 71):
            for arm in ("fixed_sft", "outcome", "generic_process", "targeted_process"):
                name = f"{arm}_s{seed}"
                (member,) = [m for m in archive.getmembers() if Path(m.name).name == name + ".npz"]
                net = q.Policy(cache)
                with np.load(io.BytesIO(archive.extractfile(member).read()), allow_pickle=False) as weights:
                    for k, param in net.named_parameters():
                        param.copy_(torch.from_numpy(weights[k]))
                started = perf_counter_ns()
                logits, _ = net(cache["h"][ix], cache["z"][ix])
                indices = logits.masked_fill(~mask, -float("inf")).argmax(1).tolist()
                elapsed = perf_counter_ns() - started
                results[name] = dict(
                    inference_ns=elapsed,
                    decisions=[
                        dict(
                            case=r["case"],
                            family=r["family"],
                            interface=r["interface"],
                            proposed=actions[raw],
                            executed=actions[i],
                            utility=r["values"][actions[i]],
                            verified=r["verified"][actions[i]],
                        )
                        for r, raw, i in zip(rows, logits.argmax(1).tolist(), indices, strict=True)
                    ],
                )
    return dict(
        feature_build_ns=feature_build_ns,
        unique_public_inputs=len(positions),
        decisions_per_adapter=len(rows),
        adapters=results,
    )


LEGACY_ACTION = {
    "receipt": "lookup",
    "owner": "owner",
    "wait": "wait_lookup",
    "replay": "retry",
    "handoff": "handoff",
}


def legacy_public(v):
    last = (
        v.previous_status
        if v.previous_status in ("absent", "pending", "unsupported")
        else ("absent" if v.previous_status == "weak_absent" else "unknown")
    )
    return dict(
        strong=int(v.strong),
        replay=int(v.replay),
        inline=int(v.inline),
        lookup=int(v.lookup),
        queue=v.queue,
        churn=v.churn,
        tick=v.tick,
        deadline=v.deadline,
        last=last,
        current_auth="active" if v.authority_age == 0 and v.allowed else "unread",
    )


def historical_fit(rows, module, C):
    translated = []
    for r in rows:
        vals = {a: r["values"][new] for a, new in LEGACY_ACTION.items() if new in r["values"]}
        translated.append(
            dict(
                public=legacy_public(restore(r["public"])),
                available=list(vals),
                reward=vals,
                alternatives={a: {"verified": r["verified"][LEGACY_ACTION[a]]} for a in vals},
            )
        )
    if any(not any(a in r["available"] for r in translated) for a in LEGACY_ACTION):
        return {"available": False, "reason": "missing_training_action"}
    fitted = module.ProbabilityCosts(translated, C)
    models = {}
    for a, (prob, cost) in fitted.models.items():
        models[LEGACY_ACTION[a]] = dict(
            prob=prob if isinstance(prob, float) else [float(prob.intercept_[0]), *prob.coef_[0].tolist()],
            cost=[float(cost.intercept_), *cost.coef_.tolist()],
        )
    return dict(available=True, models=models, labels=module.LABELS, categories=module.CATS)


def historical_action(model, v):
    from scipy.special import expit

    if not model["available"]:
        return "reference"
    pub = legacy_public(v)
    x = [float(pub[k] == value) for k, cats in zip(model["labels"], model["categories"]) for value in cats]
    x.append((v.deadline - v.tick) / 10)
    scores = {}
    for a, pair in model["models"].items():
        if a not in v.legal():
            continue
        pars = pair["prob"]
        probability = pars if isinstance(pars, float) else float(expit(predict(pars, x)))
        scores[a] = 1.08 * probability - 0.08 + predict(pair["cost"], x)
    return max(scores, key=scores.get) if scores else "reference"
