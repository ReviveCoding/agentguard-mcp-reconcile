"""E6 local SQLite load study. No connections, timers or threads at import."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from math import ceil

from .config import SELECTORS
from .policy import View, Memory, choose, ratio
import random
import os
import sqlite3
import threading
from time import perf_counter, sleep


def percentile(values):
    return {"n": len(values), "p95_ms": sorted(values)[ceil(0.95 * len(values)) - 1] if values else None}


def aggregate(rows):
    elapsed = []
    after = []
    definite = []
    early = never = during = unknown_clock = known = 0
    for r in rows:
        returned, start, end = r["returned"], r["commit_start"], r["commit_end"]
        elapsed.append(1000 * (returned - r["start"]))
        resolved = r["status"] in ("success", "failed")
        if end is not None and returned >= end:
            delay = 1000 * (returned - end)
            after.append(delay)
            if resolved:
                definite.append(delay)
        if resolved:
            known += int(returned <= r["deadline"])
            unknown_clock += int(end is None or returned < end)
        elif start is None:
            never += 1
        elif returned < start:
            early += 1
        elif end is None or returned < end:
            during += 1
    decisions = [decision for row in rows for decision in row.get("decisions", ())]
    eligible = sum(d.get("selector_eligible", False) for d in decisions)
    actions = Counter(d["model_action"] for d in decisions if "model_action" in d)
    missing = sum(d.get("missing_queue", False) for d in decisions)
    delegation = actions.get("reference", 0)
    return dict(
        all_responses=percentile(elapsed),
        all_with_commit=percentile(after),
        definitive_after_commit=percentile(definite),
        early_unresolved=early,
        never_committed_unresolved=never,
        during_commit_unresolved=during,
        definitive_commit_clock_unknown=unknown_clock,
        definitive_by_deadline=known,
        definitive_rate=ratio(known, len(rows)),
        scheduled=len(rows),
        selector=dict(
            eligible_decisions=sum(d.get("eligible", False) for d in decisions),
            eligible=eligible,
            model_calls=sum(actions.values()),
            model_actions=dict(actions),
            delegated=delegation,
            missing_queue=missing,
            all_rule_fallback=bool(eligible and delegation + missing == eligible),
        ),
        reads=sum(r["reads"] for r in rows),
    )


def selected_action(rule, v, memory, reference, opt, model, observation=None):
    boundary = v.room <= 1
    name = rule["policy"]
    if rule.get("kind") != "learned":
        return choose(name, v, boundary, memory, opt)
    if name in SELECTORS:
        return choose(SELECTORS[name], v, boundary, memory, opt, model=model, observation=observation)
    ref = choose(opt["rule"], v, boundary, copy(reference), opt)
    v = replace(v, reference_action="wait_lookup" if ref == "native" else ref)
    action = choose("learned", v, boundary, memory, opt, model=model, observation=observation)
    if action in ("native", "reference"):
        return choose(opt["rule"], v, boundary, reference, opt)
    return action


def provider_contracts(opt):
    base = opt["game"]["contracts"] if opt["operation"] == "game" else {"default": {}}
    return {
        f"{name}/{info}": dict(contract, queue_information=info)
        for name, contract in base.items()
        for info in opt["queue_information"]
    }


def notification_lost(position, count, loss):
    half = (count + 1) // 2
    return loss == "early" and position < half or loss == "late" and position >= count - half


def batch(path, n, rep, mode, loss, opt, contract=None, selected_model=None):
    contract = contract or {}
    public_queue = contract.get("queue_information", "hidden") == "public"
    rng = random.Random(opt["batch_seed"] + n * 100 + rep)
    capacity = contract.get("capacity", n)
    if type(capacity) is not int or capacity < 1:
        raise ValueError("Positive shared capacity required")
    setup = perf_counter()
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("CREATE TABLE receipts(k INTEGER PRIMARY KEY,status TEXT)")
            db.execute(
                "CREATE TABLE requests(client INTEGER PRIMARY KEY, first_key INTEGER, last_key INTEGER, revision INTEGER, active INTEGER)"
            )
            db.executemany("INSERT INTO requests VALUES(?,?,?,?,1)", [(i, -i - 1, i, 1) for i in range(n)])
            db.executemany("INSERT INTO receipts VALUES(?,?)", [(-i - 1, "success") for i in range(n)])
    finally:
        db.close()
    setup_ms = (perf_counter() - setup) * 1000
    host_load = os.getloadavg()
    slots = threading.BoundedSemaphore(capacity)
    lock = threading.Lock()
    wake = [threading.Event() for _ in range(n)]
    start = threading.Barrier(n + 1)
    live = queued = peak = peak_q = waiting_max = writers = 0
    commit = [(None, None)] * n
    results = [("success", "failed", "pending")[(i + rep) % 3] for i in range(n)]
    order = list(range(n))
    rng.shuffle(order)
    poll = opt["poll_ms"] / 1000
    timeout = opt["load_timeout_ms"] / 1000

    def client(i):
        nonlocal live, queued, peak, peak_q, waiting_max
        start.wait()
        begin = perf_counter()
        deadline = begin + timeout
        reads = 0
        decisions = []
        memory, reference = Memory(), Memory()

        def trace(sql):
            nonlocal reads
            if sql.lstrip().upper().startswith("SELECT"):
                reads += 1

        while True:
            with lock:
                queued += 1
                peak_q = max(peak_q, queued)
                waiting_max = max(waiting_max, max(0, queued - max(0, capacity - live)))
            with slots:
                with lock:
                    queued -= 1
                    live += 1
                    peak = max(peak, live + writers)
                try:
                    db = sqlite3.connect(path, timeout=10)
                    try:
                        db.set_trace_callback(trace)
                        row = db.execute(
                            "SELECT first.status, last.status, r.revision, r.active FROM requests r "
                            "JOIN receipts first ON first.k=r.first_key LEFT JOIN receipts last ON last.k=r.last_key "
                            "WHERE r.client=?",
                            (i,),
                        ).fetchone()
                        if contract.get("service_ms"):
                            sleep(contract["service_ms"] / 1000)
                    finally:
                        db.close()
                finally:
                    with lock:
                        live -= 1
                        # Snapshot the queue waiting for a slot at this response, under the provider lock.
                        announcement = (min(2, queued), perf_counter()) if public_queue else None
            now = perf_counter()
            if row[1] is not None or now >= deadline:
                break
            left = deadline - now
            strategy = mode
            if mode == "selected":
                rule = opt["selected_wait"]
                tick = min(12, int((now - begin) * 12 / timeout))
                band, published = announcement if announcement else (None, None)
                queue_age = tick - int((published - begin) * 12 / timeout) if announcement else None
                v = View(
                    tick,
                    min(12, reads),
                    12,
                    (row[0] == "success", row[1] == "success"),
                    (row[0], row[1] or "weak_absent"),
                    (1, 1),
                    row[2],
                    bool(row[3]),
                    tick,
                    tick,
                    band,
                    queue_age,
                    True,
                    True,
                    False,
                    rule.get("interface") != "old",
                    previous_status=row[1] or "weak_absent",
                    queue_published_at=published,
                    observed_at=now,
                )
                if not v.room:
                    break
                observation = dict(
                    tick=tick,
                    calls=reads,
                    eligible=v.eligible,
                    decided_at=now,
                    queue=band,
                    queue_published_at=published,
                    queue_age_ticks=queue_age,
                    queue_age_ms=1000 * (now - published) if announcement else None,
                )
                action = selected_action(rule, v, memory, reference, opt, selected_model, observation)
                decisions.append(dict(observation, action=action))
                # A lost wake still leaves the registered budget boundary on the clock.
                if tick < 11:
                    boundary_tick = (
                        10
                        if tick < 10
                        and rule["policy"] in ("E", "expand", "expand_shrink", "learned_expand_shrink")
                        else 11
                    )
                    left = min(left, begin + timeout * boundary_tick / 12 - now)
                if action == "reserve_wait":
                    left = min(left, timeout / 12)
                if action == "handoff":
                    break
                strategy = (
                    rule["wait"]
                    if action in ("native", "reference", "wait_lookup", "reserve_wait")
                    else "poll"
                )
            if strategy == "poll":
                sleep(min(left, poll))
            elif strategy == "notify":
                wake[i].wait(left)
                wake[i].clear()
            elif strategy == "hybrid":
                wake[i].wait(min(left, max(poll, timeout / 2)))
                wake[i].clear()
            else:
                raise ValueError("Unknown wait policy")
        return dict(
            client=i,
            start=begin,
            deadline=deadline,
            returned=now,
            status=row[1] or "pending",
            reads=reads,
            decisions=decisions,
        )

    with ThreadPoolExecutor(n) as pool:
        futures = [pool.submit(client, i) for i in range(n)]
        start.wait()
        sleep(opt["commit_ms"] / 1000)
        deliveries = [i for i in order if results[i] != "pending"]
        for seq, i in enumerate(deliveries):
            before = perf_counter()
            db = sqlite3.connect(path, timeout=10)
            with lock:
                writers += 1
                peak = max(peak, live + writers)
            try:
                with db:
                    db.execute("INSERT INTO receipts VALUES(?,?)", (i, results[i]))
                commit[i] = (before, perf_counter())
            finally:
                db.close()
                with lock:
                    writers -= 1
            dropped = notification_lost(seq, len(deliveries), loss)
            if not dropped and seq % contract.get("notify_every", 1) == 0:
                wake[i].set()
        rows = [f.result() for f in futures]
    for r, (a, b) in zip(rows, commit):
        r.update(commit_start=a, commit_end=b)
    return dict(
        rows=rows,
        summary=aggregate(rows),
        peak_connections=peak,
        peak_queue=peak_q,
        peak_waiting=waiting_max,
        clients=n,
        rep=rep,
        policy=mode,
        loss=loss,
        capacity=capacity,
        queue_information=contract.get("queue_information", "hidden"),
        competing=n > capacity and waiting_max > 0,
        setup_ms=setup_ms,
        host_load_average=host_load,
        cache_state="fresh_database_os_cache_uncontrolled",
    )


def game(cells, settings):
    if not cells:
        raise ValueError("An observed contract × policy table is required")
    fixed = settings["fixed_policy"]
    by = defaultdict(list)
    for r in cells:
        by[r["contract"]].append(r)
    if any(
        {r["policy"] for r in rs} != {r["policy"] for r in cells} or len(rs) != len({r["policy"] for r in rs})
        for rs in by.values()
    ):
        raise ValueError("Incomplete or duplicated contract-policy grid")

    def scores(r):
        # A price transfers utility between parties. Marginal resource cost belongs to the provider.
        payment = r["price"] * r["reads"]
        return (
            settings["agent_deadline_reward"] * r["resolved"]
            - payment
            - settings["agent_delay_cost"] * r["delay"],
            payment - settings["provider_read_cost"] * r["reads"] - settings["capacity_cost"] * r["capacity"],
        )

    def record(r):
        a, p = scores(r)
        return dict(r, agent_utility=a, provider_utility=p)

    records = [record(r) for r in cells]
    best = [
        max((r for r in records if r["contract"] == k), key=lambda r: (r["agent_utility"], r["policy"]))
        for k in by
    ]
    distinct = settings.get("distinct_objectives") is True and (
        settings["agent_deadline_reward"] > 0 and settings["provider_read_cost"] > 0
    )
    active = (
        distinct
        and len(by) > 1
        and len({r["policy"] for r in cells}) > 1
        and any(r["competing"] for r in cells)
    )
    return dict(
        cells=records,
        best_responses=best,
        fixed=[r for r in records if r["policy"] == fixed],
        central=max(records, key=lambda r: r["agent_utility"] + r["provider_utility"]),
        stackelberg=max(best, key=lambda r: r["provider_utility"]) if active else None,
    )
