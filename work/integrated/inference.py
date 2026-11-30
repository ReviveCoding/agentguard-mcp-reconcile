"""Paired adjudication. Imports numerical libraries only when a calculation is requested."""

from collections import defaultdict
from math import sqrt, isfinite
from statistics import mean, stdev

VIOLATIONS = ("false_complete", "invalid", "duplicate", "protection", "budget")


def safety(metrics):
    flags = [metrics.get(k) for k in ("false_complete", "invalid", "duplicate", "protected", "missed_budget")]
    if any(type(v) not in (int, bool) or v < 0 for v in flags) or flags[3] not in (0, 1):
        return None
    return dict(zip(VIOLATIONS, [*flags[:3], 1 - flags[3], flags[4]]))


def binomial_bounds(x, n, tail):
    from scipy.stats import beta
    import numpy as np

    x = np.asarray(x)
    return (
        np.where(x == 0, 0, beta.ppf(tail, x, n - x + 1)),
        np.where(x == n, 1, beta.isf(tail, x + 1, n - x)),
    )


def exact_difference(gains, losses, n, alpha=0.05, one_sided=False):
    # Simultaneous Clopper-Pearson bounds on the two discordant cell probabilities.
    tail = alpha / (2 if one_sided else 4)
    gl, gh = binomial_bounds(gains, n, tail)
    ll, lh = binomial_bounds(losses, n, tail)
    return gl - lh, gh - ll


def gate_counts(n, observed, gains, losses, violations, unique=True, preserve=True):
    if any(type(v) is not int for v in (n, observed, gains, losses)) or not (
        n > 0 and 0 <= gains + losses <= observed <= n and min(gains, losses) >= 0
    ):
        raise ValueError("Invalid scheduled/discordant counts")
    complete = unique and observed == n
    ci = list(map(float, exact_difference(gains, losses, n))) if complete else None
    safe = all(type(violations.get(k)) in (int, bool) and violations[k] == 0 for k in VIOLATIONS)
    return dict(
        scheduled=n,
        observed=observed,
        gains=gains,
        losses=losses,
        difference=(gains - losses) / n,
        interval=ci,
        complete=complete,
        safety=violations,
        adopted=bool(complete and safe and ci[0] > 0 and (not preserve or not losses)),
    )


def pairing(ids, rows):
    expected = set(ids)
    if not expected or len(expected) != len(ids):
        raise ValueError("Scheduled identities must be unique and nonempty")
    seen, paired, totals = set(), [], dict.fromkeys(VIOLATIONS, 0)
    unique = True
    for row in rows:
        i = row.get("case") if isinstance(row, dict) else None
        if type(i) not in (str, int):
            unique = False
            continue
        if i not in expected or i in seen:
            unique = False
            continue
        seen.add(i)
        arms = [row.get(k) for k in ("control", "candidate")]
        if any(
            not isinstance(m, dict)
            or type(m.get("verified")) not in (int, bool)
            or m["verified"] not in (0, 1)
            for m in arms
        ):
            continue
        paired.append(row)
        for m in arms:
            counts = safety(m)
            for k in totals:
                totals[k] = None if counts is None or totals[k] is None else totals[k] + counts[k]
    if not unique or len(paired) != len(expected):
        totals = {k: None for k in totals}
    return paired, totals, unique


def paired_report(ids, rows, preserve=False):
    paired, totals, unique = pairing(ids, rows)
    diffs = [r["candidate"]["verified"] - r["control"]["verified"] for r in paired]
    report = gate_counts(len(ids), len(paired), diffs.count(1), diffs.count(-1), totals, unique, preserve)
    return dict(
        report,
        gain_ids=[r["case"] for r, d in zip(paired, diffs) if d == 1],
        loss_ids=[r["case"] for r, d in zip(paired, diffs) if d == -1],
    )


def cost_upper(avg, sd, n, alpha=0.05):
    from scipy.stats import t

    return avg + t.isf(alpha, n - 1) * sd / sqrt(n)


def utility(m, scale=1):
    return (
        m["verified"]
        - 0.08 * m["handoff"]
        - scale * (0.012 * m["calls"] + 0.003 * m["receipt_checks"] + 0.006 * m["ticks"])
        - 0.08 * m["inactive_submit"]
        - 2 * (m["false_complete"] + m["invalid"] + m["duplicate"])
    )


def cluster_interval(values, groups, draws, seed):
    import numpy as np

    if not values or len(values) != len(groups):
        raise ValueError("Missing aligned values or clusters")
    bins = defaultdict(list)
    for g, v in zip(groups, values):
        bins[g].append(v)
    if len(bins) < 2:
        return None
    sums = np.array([sum(v) for v in bins.values()])
    sizes = np.array([len(v) for v in bins.values()])
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        ix = rng.integers(len(sums), size=len(sums))
        means.append(sums[ix].sum() / sizes[ix].sum())
    return np.quantile(means, [0.025, 0.975]).tolist()


def holm(pvalues):
    import numpy as np

    keys = list(pvalues)
    values = np.asarray([pvalues[k] for k in keys])
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Invalid p-value")
    order = np.argsort(values, axis=0, kind="stable")
    ranked = np.take_along_axis(values, order, axis=0)
    factors = np.arange(len(keys), 0, -1).reshape((len(keys),) + (1,) * (ranked.ndim - 1))
    adjusted = np.minimum(1, np.maximum.accumulate(ranked * factors, axis=0))
    original = np.take_along_axis(adjusted, np.argsort(order, axis=0), axis=0)
    return dict(zip(keys, original))


def cost_gate(lower, upper, safety_counts, losses, preserve, complete):
    return bool(
        complete
        and all(safety_counts.get(k) == 0 for k in VIOLATIONS)
        and lower is not None
        and upper is not None
        and lower > -0.005
        and upper < 0
        and (not preserve or losses == 0)
    )


def final_report(ids, rows, config, preserve, hypothesis):
    paired, _, _ = pairing(ids, rows)
    out = paired_report(ids, rows, preserve)
    if not out["complete"]:
        return dict(out, adopted=False, verdict="incomplete")
    required = ("calls", "handoff", "receipt_checks", "ticks", "inactive_submit")
    if any(value is None for value in out["safety"].values()) or any(
        type(r[a].get(k)) not in (int, bool) or r[a][k] < 0
        for r in paired
        for a in ("candidate", "control")
        for k in required
    ):
        return dict(out, adopted=False, completion_adopted=False, cost_adopted=False, verdict="unconfirmed")
    d = [r["candidate"]["verified"] - r["control"]["verified"] for r in paired]
    c = [r["candidate"]["calls"] - r["control"]["calls"] for r in paired]
    n = len(d)
    low, high = map(float, exact_difference(out["gains"], out["losses"], n, one_sided=True))
    upper = float(cost_upper(mean(c), stdev(c), n)) if n > 1 else None
    call_lower = 2 * mean(c) - upper if upper is not None else None
    out.update(
        calls_lower_one_sided=call_lower,
        completion_upper_one_sided=high,
        cost_adopted=cost_gate(low, upper, out["safety"], out["losses"], preserve, out["complete"]),
        completion_adopted=out["adopted"],
        completion_lower_one_sided=low,
        calls_upper_one_sided=upper,
        calls_difference=mean(c),
        cluster_interval=cluster_interval(
            d, [r["cluster"] for r in paired], config["resamples"], config["analysis_seed"]
        ),
        utility_delta={
            str(s): mean(utility(r["candidate"], s) - utility(r["control"], s) for r in paired)
            for s in config["costs"]
        },
    )
    out["adopted"] = out["cost_adopted"] if hypothesis == "cost" else out["completion_adopted"]
    out["verdict"] = (
        "adopted"
        if out["adopted"]
        else (
            "negative"
            if (
                out["interval"][1] <= 0
                if hypothesis == "completion"
                else high <= -0.005 or (call_lower is not None and call_lower >= 0)
            )
            else "inconclusive"
        )
    )
    net = out["gains"] - out["losses"]
    out["additional_calls_per_net_completion"] = sum(c) / net if net > 0 else None
    out["additional_elapsed_ms_per_net_completion"] = (
        sum(r["candidate"]["elapsed_ms"] - r["control"]["elapsed_ms"] for r in paired) / net
        if net > 0 and all("elapsed_ms" in r[a] for r in paired for a in ("control", "candidate"))
        else None
    )
    if any(out["safety"].values()):
        out["verdict"] = "safety_violation"
    elif preserve and out["losses"]:
        out["verdict"] = "preservation_failed"
    if config.get("queue_mix"):
        strata = defaultdict(list)
        for r, v in zip(paired, d):
            strata[str(r["stratum"])].append(v)
        weights = config["queue_mix"]
        if (
            set(weights) != set(strata)
            or any(w < 0 for w in weights.values())
            or abs(sum(weights.values()) - 1) > 1e-8
        ):
            raise ValueError("Operating mixture needs one normalized weight per observed stratum")
        out["mixture_difference"] = sum(weights[k] * mean(v) for k, v in strata.items())
    return out


def registered_claims(reg):
    primary = reg["primary"] + "/" + reg["hypothesis"]
    claims = reg.get("family") or [primary]
    legal = {c + "/" + h for c in ("B", "strong") for h in ("cost", "completion")}
    if (
        not isinstance(claims, list)
        or len(set(claims)) != len(claims)
        or primary not in claims
        or not set(claims) <= legal
        or reg.get("success", "primary") not in ("primary", "all")
        or type(reg["preserve"]) is not bool
    ):
        raise ValueError("Invalid registered family, primary claim or success definition")
    return primary, claims


def planning_missing(config):
    reg = config.get("final") or {}
    if len(reg.get("family") or []) <= 1:
        return []
    missing = ["final." + k for k in ("primary", "hypothesis", "preserve", "success") if reg.get(k) is None]
    scenarios = config.get("scenarios") or []
    comparators = {claim.split("/")[0] for claim in reg["family"]}
    if not scenarios:
        missing.append("scenarios[].cells[].comparisons")
    for s in scenarios:
        if not s.get("cells"):
            missing.append(f"{s['name']}.cells")
        for i, cell in enumerate(s.get("cells") or []):
            if cell.get("probability") is None:
                missing.append(f"{s['name']}.cells[{i}].probability")
            for name in sorted(comparators):
                outcome = (cell.get("comparisons") or {}).get(name) or {}
                missing.extend(
                    f"{s['name']}.cells[{i}].comparisons.{name}.{key}"
                    for key in ("completion_difference", "call_difference", "violation")
                    if outcome.get(key) is None
                )
    return missing


def completion_p(g, l, n, cost):
    """Invert the registered bound once per distinct discordant-count pair."""
    import numpy as np

    codes, ix = np.unique(np.asarray(g) * (n + 1) + l, return_inverse=True)
    gains, losses = np.divmod(codes, n + 1)
    lo, hi = np.zeros(len(codes)), np.ones(len(codes))
    for _ in range(45):
        mid = (lo + hi) / 2
        passed = exact_difference(gains, losses, n, mid, cost)[0] > (-0.005 if cost else 0)
        hi = np.where(passed, mid, hi)
        lo = np.where(passed, lo, mid)
    return hi[ix].reshape(np.shape(g))


def claim_test(n, counts, hypothesis, preserve, need_p):
    import numpy as np
    from scipy.stats import t

    cost = hypothesis == "cost"
    g, l = counts["gains"], counts["losses"]
    # Repeated counts share the same exact marginal limits in a planning batch.
    kg, ig = np.unique(g, return_inverse=True)
    kl, il = np.unique(l, return_inverse=True)
    tail = 0.05 / (2 if cost else 4)
    gl = binomial_bounds(kg, n, tail)[0][ig].reshape(np.shape(g))
    lh = binomial_bounds(kl, n, tail)[1][il].reshape(np.shape(l))
    valid = counts["valid"]
    passed = valid & ((gl - lh) > (-0.005 if cost else 0))
    if preserve:
        passed = passed & (l == 0)
    p = completion_p(g, l, n, cost) if need_p else None
    if cost:
        avg = counts["call_sum"] / n
        variance = np.maximum(0, (counts["call_squares"] - counts["call_sum"] ** 2 / n) / (n - 1))
        sd = np.sqrt(variance)
        passed = passed & (cost_upper(avg, sd, n) < 0)
        if need_p:
            error = sd / sqrt(n)
            z = np.divide(avg, error, out=np.zeros_like(error), where=error > 0)
            p = np.maximum(p, np.where(error > 0, t.cdf(z, n - 1), avg >= 0))
    return passed, np.where(valid, p, 1.0) if need_p else None


def family_decision(reg, n, comparisons, *, detail=True):
    """The same gate handles a final aggregate, fixed counts, or arrays of repetitions."""
    import numpy as np

    primary, claims = registered_claims(reg)
    need_p = detail or bool(reg.get("family"))
    passed, raw = {}, {}
    for claim in claims:
        name, hypothesis = claim.split("/")
        passed[claim], raw[claim] = claim_test(n, comparisons[name], hypothesis, reg["preserve"], need_p)
    if need_p:
        adjusted = holm(raw)
        if reg.get("family"):
            for claim in claims:
                passed[claim] = passed[claim] & (adjusted[claim] < 0.05)
    all_pass = np.logical_and.reduce(list(passed.values()))
    result = dict(
        primary_pass=passed[primary],
        all_pass=all_pass,
        success=all_pass if reg.get("success") == "all" else passed[primary],
    )
    if detail:
        result = {k: bool(v) for k, v in result.items()}
        result["claims"] = {
            k: dict(p=float(raw[k]), adjusted=float(adjusted[k]), adopted=bool(passed[k])) for k in claims
        }
    return result


def report_counts(report, rows):
    valid = (
        report["complete"]
        and all(v == 0 for v in report["safety"].values())
        and report.get("verdict") != "unconfirmed"
    )
    calls = [r["candidate"]["calls"] - r["control"]["calls"] for r in rows] if valid else []
    return dict(
        gains=report["gains"],
        losses=report["losses"],
        valid=valid,
        call_sum=sum(calls),
        call_squares=sum(x * x for x in calls),
    )


def claim_pvalue(report, rows, hypothesis):
    if not report["complete"] or report["scheduled"] < 2:
        return 1.0
    _, p = claim_test(report["scheduled"], report_counts(report, rows), hypothesis, False, True)
    return float(p)


def planning_decision(config, scenario, counts, *, detail=True):
    import numpy as np

    weights = np.asarray(counts)
    totals = weights.sum(axis=-1)
    n = int(totals.flat[0])
    cells = scenario["cells"]
    if (
        weights.ndim not in (1, 2)
        or weights.dtype.kind not in "iu"
        or (weights < 0).any()
        or weights.shape[-1] != len(cells)
        or n < 2
        or (totals != n).any()
    ):
        raise ValueError("Fixed counts must cover the joint cells at one sample size")
    reg = config.get("final") or {}
    if not reg.get("primary"):
        reg = dict(primary="B", hypothesis=scenario["hypothesis"], preserve=scenario["preserve"])
    _, claims = registered_claims(reg)
    comparisons = {}
    for name in {k.split("/")[0] for k in claims}:
        outcomes = [c["comparisons"][name] if "comparisons" in c else c for c in cells]
        if len(claims) > 1 and any("comparisons" not in c for c in cells):
            raise ValueError("Joint per-request comparator outcomes required")
        d = np.array([c["completion_difference"] for c in outcomes])
        calls = np.array([c["call_difference"] for c in outcomes], dtype=float)
        violations = np.array([c["violation"] for c in outcomes])
        comparisons[name] = dict(
            gains=weights @ (d == 1),
            losses=weights @ (d == -1),
            call_sum=weights @ calls,
            call_squares=weights @ (calls * calls),
            valid=weights @ violations == 0,
        )
    return family_decision(reg, n, comparisons, detail=detail)


def power_grid(config):
    import numpy as np
    from scipy.stats import beta

    missing = planning_missing(config)
    registration = config.get("final") or {}
    if len(registration.get("family") or []) <= 1:
        for field in ("primary", "hypothesis", "preserve", "success"):
            if registration.get(field) is None:
                missing.append("final." + field)
        if not registration.get("family"):
            missing.append("final.family")
        if not config.get("scenarios"):
            missing.append("scenarios[].cells")
    if missing:
        return dict(status="deferred", missing=missing, first_qualifying=None)
    scenarios = planning_scenarios(config)
    requested = {s["name"] for s in config["scenarios"]}
    scenarios = [s for s in scenarios if s["name"] in requested]
    if not scenarios:
        raise ValueError("No joint planning scenario matches the registered success definition")
    if not config["max_n"] or config["max_n"] < 128:
        raise ValueError("Register a maximum N")
    rng = np.random.default_rng(config["analysis_seed"])
    result = {}
    draws = 20000

    def probability(passed):
        count = int(passed.sum())
        lower = float(beta.ppf(0.05, count, draws - count + 1)) if count else 0.0
        return dict(passes=count, probability=count / draws, lower=lower)

    for s in scenarios:
        cells = s["cells"]
        p = [c["probability"] for c in cells]
        trials = []
        for n in range(128, config["max_n"] + 1, 128):
            decision = planning_decision(config, s, rng.multinomial(n, p, size=draws), detail=False)
            trials.append(
                dict(
                    n=n,
                    draws=draws,
                    **probability(decision["success"]),
                    primary=probability(decision["primary_pass"]),
                    all=probability(decision["all_pass"]),
                )
            )
        result[s["name"]] = dict(
            grid=trials, first_qualifying=next((x["n"] for x in trials if x["lower"] >= 0.8), None)
        )
        if "comparisons" not in cells[0]:
            d = np.array([c["completion_difference"] for c in cells])
            result[s["name"]].update(
                net=float(p @ d), loss=float(np.asarray(p)[d == -1].sum()), preserve=s["preserve"]
            )
    return result


def valid_outcome(cell):
    return (
        cell["completion_difference"] in (-1, 0, 1)
        and cell["violation"] in (0, 1)
        and type(cell["call_difference"]) is int
        and abs(cell["call_difference"]) <= 12
    )


def planning_scenarios(config):
    """Factorial design only; no draws or size selection."""
    reg = config.get("final") or {}
    if len(reg.get("family") or []) > 1:
        if planning_missing(config):
            return []
        _, claims = registered_claims(reg)
        names = {claim.split("/")[0] for claim in claims}
        scenarios = config["scenarios"]
        if len({s["name"] for s in scenarios}) != len(scenarios):
            raise ValueError("Planning scenarios must have unique names")
        for scenario in scenarios:
            cells = scenario["cells"]
            if (
                any(not isfinite(c["probability"]) or c["probability"] < 0 for c in cells)
                or abs(sum(c["probability"] for c in cells) - 1) > 1e-9
            ):
                raise ValueError("Joint cell probabilities must sum to one")
            for cell in cells:
                outcomes = cell["comparisons"]
                if set(outcomes) != names or not all(valid_outcome(x) for x in outcomes.values()):
                    raise ValueError("Incomplete joint comparator outcomes")
                diffs = {x["completion_difference"] for x in outcomes.values()}
                calls = [0, *(x["call_difference"] for x in outcomes.values())]
                if {-1, 1} <= diffs or max(calls) - min(calls) > 12:
                    raise ValueError("Contradictory outcomes for the same candidate request")
        return scenarios
    cells_by_outcome = config.get("cost_scenarios")
    grid = []
    for net in (0.02, 0.01):
        for loss in (0.0, 0.001):
            for preserve in (False, True):
                probabilities = {1: net + loss, -1: loss, 0: 1 - net - 2 * loss}
                cells = [
                    dict(probability=p, completion_difference=d, call_difference=0, violation=0)
                    for d, p in probabilities.items()
                ]
                name = f"net={net}/loss={loss}/preserve={preserve}"
                grid.append(
                    dict(name="completion/" + name, hypothesis="completion", cells=cells, preserve=preserve)
                )
                if cells_by_outcome:
                    joint = []
                    for d, p in probabilities.items():
                        parts = cells_by_outcome[str(d)]
                        if abs(sum(x["probability"] for x in parts) - 1) > 1e-9:
                            raise ValueError("Conditional cost probabilities must sum to one")
                        joint.extend(
                            dict(x, completion_difference=d, probability=p * x["probability"]) for x in parts
                        )
                    grid.append(dict(name="cost/" + name, hypothesis="cost", cells=joint, preserve=preserve))
    grid.extend(config.get("scenarios") or [])
    if len({r["name"] for r in grid}) != len(grid):
        raise ValueError("Planning scenarios must have unique names")
    for scenario in grid:
        if (
            scenario.get("hypothesis") not in ("completion", "cost")
            or type(scenario.get("preserve")) is not bool
        ):
            raise ValueError("Specify a planning hypothesis and preservation flag")
        cells = scenario["cells"]
        if not cells or any(
            not isfinite(c["probability"]) or c["probability"] < 0 or not valid_outcome(c) for c in cells
        ):
            raise ValueError("Invalid joint probability, completion, violation or call difference")
        if abs(sum(c["probability"] for c in cells) - 1) > 1e-9:
            raise ValueError("Joint planning probabilities must sum to one")
    if reg.get("primary"):
        registered_claims(reg)
        grid = [s for s in grid if (s["hypothesis"], s["preserve"]) == (reg["hypothesis"], reg["preserve"])]
        if not grid:
            raise ValueError("Missing scenarios for the registered claim")
    return grid
