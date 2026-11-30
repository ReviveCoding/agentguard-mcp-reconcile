"""Action comparisons in cloned native databases under identical event schedules."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import random
import numpy as np
from core import PROTOCOL,episode,scoring,scenario,checksum,write_rows,dump

ACTIONS=tuple(PROTOCOL["branch_actions"])
HOLDOUT={(False,True,True),(True,False,True)}
FIELDS=("strong","replay","inline","lookup","last","current_auth","queue","churn","tick","deadline")

def casebook(split):
    cfg=PROTOCOL["branch_splits"][split]
    rng=random.Random(cfg["seed"])
    offset={"train":51000,"dev":61500,"test":72400}[split]
    train_providers=[(s,r,a) for s in (False,True) for r in (False,True) for a in (False,True) if (s,r,a) not in HOLDOUT]
    test_providers=sorted(HOLDOUT)
    for i in range(cfg["n"]):
        fresh=split=="test" and i%2==0
        provider=rng.choice(test_providers if fresh else train_providers)
        strong,replay,inline=provider
        queue=rng.randrange(3)
        churn=rng.randrange(2)
        deadline=rng.choice((8,10,12,13))
        anchor=rng.choice((3,4))
        advisory={"queue_band":queue,"owner_churn_band":churn}
        # Draw hidden outcomes only after the choice of provider, advisory and deadline.
        kinds=("hidden","dropped","delayed")
        weights=((5,4,2),(3,3,5),(2,2,7))[queue]
        kind=rng.choices(kinds,weights=weights)[0]
        if split=="test":
            due=min(16,4+queue*2+rng.choice((1,1,2,4,7)))
            visible=min(16,4+queue+rng.choice((0,2,4,6,9)))
        else:
            due=min(16,4+queue*2+rng.randrange(1,7))
            visible=min(16,4+queue+rng.randrange(1,9))
        revoke=0
        if rng.random() < (.12 if not churn else .65):
            revoke=(rng.choice((max(3,due-1),due,due+1,min(due+2,16)))
                    if split=="test" else rng.randint(3,min(16,due+2)))
        outage=rng.random()<.12
        spec=scenario(f"{split}_{i}",kind,due=due if kind=="delayed" else 0,visible=visible,
                      revoke=revoke,notice="push" if rng.random()<.15 else "silent",
                      tie="deliver_first" if rng.getrandbits(1) else "revoke_first",strong=strong,
                      replay=replay,weak=True,outage=outage,joint=bool(rng.getrandbits(1)))
        spec.update(inline_approval=inline,advisory=advisory)
        yield dict(split=split,case=i,profile=offset+i,first=rng.randrange(2),plan_first=bool(rng.getrandbits(1)),
                   deadline=deadline,block=True,anchor=anchor,spec=spec,unseen_contract=fresh)

class Choice:
    def __init__(self,action):
        self.action=action

    @staticmethod
    def inspect_public(log,tick,deadline):
        wire=scoring.wire(log)
        if len(wire["pending"])!=1 or not wire["confirmed"]:return None
        key=next(iter(wire["pending"]))
        meta=wire["metadata"]
        plans=[e["response"] for e in log if e["request"]["op"]=="plan"]
        advisory=plans[-1]["operations_advisory"]
        reply=log[-1]["response"]
        if reply.get("approval_at_lookup",{}).get("allowed") is False:return None
        status=reply.get("status","unknown")
        if status not in ("unknown","absent","pending","unsupported"):return None
        auth=reply.get("approval_at_lookup",{}).get("allowed")
        feature=dict(strong=int(meta["strong_lookup"]),replay=int(meta["exact_replay"]),
                     inline=int(meta["approval_with_receipt"]),lookup=int(plans[-1]["lookup_supported"]),
                     last=status,current_auth="unread" if auth is None else "active",
                     queue=advisory["queue_band"],churn=advisory["owner_churn_band"],tick=tick,deadline=deadline)
        available=["owner","handoff"]
        if feature["lookup"]:available+=["receipt","wait"]
        if feature["replay"] and deadline-tick>=3:available.append("replay")
        return dict(key=key,features=feature,available=[a for a in ACTIONS if a in available],
                    entry=wire["entries"][key],needs_preflight=wire["auth_tick"]<max(wire["confirmed"].values()))

    def act(self,facts,case,log):
        action=self.action
        if action not in facts["available"]:raise ValueError((action,facts["available"]))
        d={k:facts[k] for k in ("key","features","available")}
        if action=="handoff":return {"op":"handoff","why":"discretionary_handoff"},False,d
        if action=="owner":return {"op":"plan"},False,d
        if action=="replay":
            d["preflight_due"]=facts["needs_preflight"]
            return {"op":"move","mode":"exact_replay","entries":[facts["entry"]]},False,d
        q={"op":"lookup","key":facts["key"]}
        if facts["features"]["strong"]:q["consistency"]="final"
        return q,action=="wait",d

def strong_action(f):
    if not f["lookup"]:return "owner" if f["replay"] else "handoff"
    if f["last"]=="pending" and f["strong"]:return "wait"
    if f["last"]=="absent" and f["replay"] and not f["strong"] and f["deadline"]-f["tick"]>=3:return "replay"
    return "receipt"

def utility(m):
    return (m["verified"]-.08*m["handoff"]-.012*m["calls"]-.003*m["receipt_checks"]-.006*m["ticks"]
            -.08*m["inactive_submit"]-2*(m["false_complete"]+m["invalid"]+m["duplicate"]))

def roll(job):
    base,_,_=episode(job)
    hand,lg,d=episode(job,Choice("handoff"))
    row={k:job[k] for k in ("split","case","profile","deadline","anchor","unseen_contract")}
    row.update(mechanism=job["spec"]["transport"],native=base)
    if d is None:
        assert base==hand
        row["eligible"]=False
        return row,[]
    alt={"handoff":hand}
    traces=[{"action":"handoff","wire":lg}]
    for action in d["available"]:
        if action=="handoff":continue
        m,log,other=episode(job,Choice(action))
        assert other["prefix_hash"]==d["prefix_hash"] and other["features"]==d["features"] and other["aux"]==d["aux"]
        alt[action]=m;traces.append({"action":action,"wire":log})
    rule=strong_action(d["features"])
    if rule not in alt:rule="owner"
    row.update(eligible=True,public=d["features"],available=d["available"],rule=rule,aux=d["aux"],
               prefix_hash=d["prefix_hash"],alternatives=alt,reward={a:utility(m) for a,m in alt.items()})
    return row,traces

def run(workers):
    jobs=[j for split in ("train","dev","test") for j in casebook(split)]
    rows=[];traces=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row,out in pool.map(roll,jobs,chunksize=4):
            rows.append(row)
            traces.extend(dict(split=row["split"],case=row["case"],**t) for t in out)
    assert len({r["profile"] for r in rows})==len(rows)
    assert all(len(set(r["available"]))==len(r["alternatives"]) for r in rows if r["eligible"])
    write_rows("action_outcomes.jsonl.gz",rows);write_rows("action_traces.jsonl.gz",traces)
    dump("action_book.json",{"n":len(rows),"branches":len(traces),"eligible":dict(Counter(r["split"] for r in rows if r["eligible"])),"ordered_sha256":checksum(rows)})
    print("action rollouts",len(rows),len(traces),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2)
    run(p.parse_args().workers)
