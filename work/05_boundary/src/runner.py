import argparse
import csv
import gzip
import itertools
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import bootstrap
from bootstrap import ROOT
from common_study import Records, bind, make_case
from controller import choose
from design import ARMS, LIMIT, SPECS, PROFILES, scenario, protocol
from learned import Tree
from scoring import digest, grade, snapshot
from transport import Transport

@lru_cache(maxsize=1)
def tree():
    return Tree()

def new_prefix(case, s, first, plan_first):
    log=[]
    rec=Records(case.goal, True)
    calls=[{"op":"plan"},{"op":"events","ids":case.goal["ids"]}]
    for q in calls if plan_first else calls[::-1]:
        ex={"request":q,"response":s.dispatch(q)}
        log.append(ex);rec.observe(ex)
    move=bind("D",case.goal,rec.bindings(rec.view()))
    if first:
        move["entries"].reverse()
    log.append({"request":move,"response":s.dispatch(move)})
    return log

def one(args):
    spec,profile,first,plan_first,arm,reopen=args
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"state.sqlite"
        case=make_case(profile,"normal")
        s=Transport(path,case,spec)
        initial=snapshot(path)
        log=new_prefix(case,s,first,plan_first)
        while True:
            if reopen and len(log) in (3,5,8,11):
                s=Transport(path,case,spec)
            q=choose(arm,case.goal,log,tree(),LIMIT)
            if q["op"] in ("complete","handoff"):
                terminal=q; break
            if len(log)>=LIMIT:
                terminal={"op":"budget","why":"tool_limit"}; break
            log.append({"request":q,"response":s.dispatch(q)})
        at=snapshot(path)
        s.clock_to(16)
        settled=snapshot(path)
        m=grade(at,settled,initial,case.goal,spec,log,terminal)
        return {"scenario":spec["name"],"profile":profile,"first":first,"plan_first":int(plan_first),"arm":arm,
                "terminal":terminal,"metrics":m,"terminal_hash":digest(at),"settled_hash":digest(settled),
                "prefix_hash":digest(log[:3]),"log":log,
                "terminal_effects":at["observed_changes"],"settled_effects":settled["observed_changes"],
                "transport_events":settled["transport_events"],
                "settled_receipts":[{k:r[k] for k in ("idempotency_key","committed","status","arguments_json")} for r in settled["audit_log"]]}

def replay(entry):
    spec,p,first,order,arm,reopen=entry[0]
    record=entry[1]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"replay.sqlite"; case=make_case(p,"normal")
        s=Transport(path,case,spec); initial=snapshot(path)
        history=[]
        for idx,ex in enumerate(record["log"],1):
            if idx>3:
                assert choose(arm,case.goal,history,tree(),LIMIT)==ex["request"]
            if idx in (4,6,9,12): s=Transport(path,case,spec)
            got=s.dispatch(ex["request"])
            assert got==ex["response"],(spec["name"],idx,ex,got)
            history.append(ex)
        end=choose(arm,case.goal,history,tree(),LIMIT)
        if end["op"] not in ("complete","handoff") and len(history)==LIMIT:
            end={"op":"budget","why":"tool_limit"}
        assert end==record["terminal"]
        at=snapshot(path); s.clock_to(16); later=snapshot(path)
        assert digest(at)==record["terminal_hash"] and digest(later)==record["settled_hash"]
        assert grade(at,later,initial,case.goal,spec,record["log"],record["terminal"])==record["metrics"]
        return 1

def reserves():
    for due,rv in itertools.product(range(4,16),("never","before","same_revocation_first","same_delivery_first","after")):
        revoke={"never":0,"before":max(3,due-1),"same_revocation_first":due,"same_delivery_first":due,"after":due+1}[rv]
        yield scenario(f"due{due:02d}_{rv}","delayed",due=due,revoke=revoke,
                       tie="deliver_first" if rv=="same_delivery_first" else "revoke_first")

def args_for(group):
    if group=="main":
        return [(s,p,f,o,a,False) for s,p,f,o,a in itertools.product(SPECS,PROFILES,(0,1),(False,True),ARMS)]
    if group=="reserve":
        return [(s,p,i%2,i//2,a,True) for s in reserves() for i,p in enumerate(range(24101,24105))
                for a in ("prior","exact","checked","bundled")]
    if group=="paced_main":
        return [(s,p,f,o,a,False) for s,p,f,o,a in itertools.product(SPECS,PROFILES,(0,1),(False,True),("bundled","paced"))]
    if group=="paced_reserve":
        cases=[]
        for s in reserves():
            off=dict(s, name="offline_"+s["name"],strong=False,outage=True)
            for i,p in enumerate(range(25101,25105)):
                for a in ("bundled","paced"):
                    cases.append((off,p,i%2,i//2,a,True))
        return cases
    raise ValueError(group)

def execute(group, workers, audits=False):
    args=args_for(group)
    out=ROOT/"results"
    rows=[]
    traces=out/(group+"_traces.jsonl.gz")
    if audits:
        with gzip.open(traces,"rt") as stream,ProcessPoolExecutor(max_workers=workers) as pool:
            cases=((a,json.loads(l)) for a,l in zip(args,stream,strict=True))
            n=sum(pool.map(replay,cases,chunksize=8))
        (out/(group+"_audit.json")).write_text(json.dumps({"replayed":n,"decisions_wire_sql_metrics_matched":n})+"\n")
        print(group,"audited",n,flush=True)
        return
    with gzip.open(traces.with_suffix(".part"),"wt",compresslevel=3) as stream,ProcessPoolExecutor(max_workers=workers) as pool:
        for idx,r in enumerate(pool.map(one,args,chunksize=4),1):
            stream.write(json.dumps(r,separators=(",",":"))+"\n")
            rows.append({k:r[k] for k in ("scenario","profile","first","plan_first","arm")}|{"terminal":r["terminal"]["op"],"reason":r["terminal"].get("why",""),"prefix_hash":r["prefix_hash"]}|r["metrics"])
            if idx%600==0:print(group,idx,len(args),flush=True)
    traces.with_suffix(".part").replace(traces)
    with (out/(group+"_results.csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(group,len(rows),"wrote",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("main","reserve","paced_main","paced_reserve"));p.add_argument("--workers",default=3,type=int);p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    assert json.loads((ROOT/"protocol.json").read_text())==protocol()
    execute(a.group,a.workers,a.audit)
