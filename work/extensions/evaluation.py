"""Strict synthetic policy-table evaluator, independent of models and bootstrap."""
from numbers import Integral


ACTIONS = ("receipt", "owner", "wait", "replay", "handoff")
METRICS = ("verified", "calls", "ticks", "receipt_checks", "inactive_submit",
           "false_complete", "invalid", "duplicate")


def utility(m):
    # Frozen Stage 6 objective; retain operation order for identical valid outputs.
    return (m["verified"]-.08*m["handoff"]-.012*m["calls"]-.003*m["receipt_checks"]-.006*m["ticks"]
            -.08*m["inactive_submit"]-2*(m["false_complete"]+m["invalid"]+m["duplicate"]))


def _action(index):
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(ACTIONS):
        raise ValueError("Action index must be an integer in the action vocabulary")
    return ACTIONS[index]


def eval_choices(allrows, split, eligible, name, choices, raw=None):
    """Preserve the historical row schema; reject incomplete policy predictions.

    The explicitly named 'native' baseline takes empty prediction inputs. Other
    policies must cover exactly the eligible cases in the requested split. Raw
    proposals may be unavailable, provided their executed choices are available.
    """
    allrows, eligible, choices = list(allrows), list(eligible), list(choices)
    raw = choices if raw is None else list(raw)
    if not len(eligible) == len(choices) == len(raw):
        raise ValueError("Eligible, choice, and raw prediction lengths must match")
    population = {}
    for row in allrows:
        key = (row["split"], row["case"])
        if key in population:
            raise ValueError("Duplicate split-scoped population case")
        population[key] = row
    expected = {key for key, row in population.items() if key[0] == split and row["eligible"]}
    byid = {}
    for row, chosen, proposed in zip(eligible, choices, raw):
        key = (row["split"], row["case"])
        if key in byid or key not in expected:
            raise ValueError("Duplicate, ineligible, extra, or wrong-split prediction")
        selected, proposal = _action(chosen), _action(proposed)
        canonical = population[key]
        if selected not in canonical["available"] or selected not in canonical["alternatives"]:
            raise ValueError("Executed action is unavailable")
        byid[key] = selected, proposal
    if name == "native":
        if byid:
            raise ValueError("Native baseline must use empty prediction inputs")
    elif set(byid) != expected:
        raise ValueError("Predictions must cover exactly the eligible cases")
    output = []
    for row in allrows:
        if row["split"] != split:
            continue
        selected, proposed = byid.get((split, row["case"]), ("native", "native"))
        m = row["native"] if selected == "native" else row["alternatives"][selected]
        output.append({"policy": name, "case": row["case"], "eligible": int(row["eligible"]),
                       "out_of_contract": int(row["unseen_contract"]), "proposed": proposed,
                       "executed": selected, "mask_changed": int(proposed != selected),
                       "reward": utility(m), **{k: m[k] for k in METRICS}})
    return output


def check_decisions(population, split, decisions, expected_policies, expected_cases=None):
    """Reconstruct all selected rows from the independent action book and compare the CSV."""
    population = list(population)
    cases = {row["case"]: row for row in population if row["split"] == split}
    if expected_cases is not None and cases.keys() != set(expected_cases):
        raise ValueError("Action outcomes differ from the declared schedule")
    expected_policies = list(expected_policies)
    groups = {name: {} for name in expected_policies}
    if len(groups) != len(expected_policies):
        raise ValueError("Duplicate expected policy")
    if not groups or not cases:
        raise ValueError("A nonempty expected population and policy roster are required")
    for row in decisions:
        name, case = row["policy"], int(row["case"])
        if name not in groups or case not in cases or case in groups[name] or row.get("split", split) != split:
            raise ValueError(f"Unexpected or duplicate prediction: {name}, {case}")
        groups[name][case] = row
    for name, group in groups.items():
        if group.keys() != cases.keys():
            raise ValueError(f"Incomplete population for {name}")
        eligible = [row for row in cases.values() if row["eligible"] and name != "native"]
        choices = [ACTIONS.index(group[row["case"]]["executed"]) for row in eligible]
        raw = [ACTIONS.index(group[row["case"]]["proposed"]) for row in eligible]
        for reference in eval_choices(population, split, eligible, name, choices, raw):
            case = reference["case"]
            supplied = group[case]
            for key, expected in reference.items():
                actual = supplied[key]
                # CSV stores scalar values as strings. No rounding or tolerance.
                if isinstance(actual, str) and not isinstance(expected, str):
                    actual = type(expected)(actual)
                if actual != expected:
                    raise ValueError(f"Policy table mismatch: {name}, {case}, {key}")
    return {"policies": len(groups), "cases": len(cases), "rows": len(groups) * len(cases)}
