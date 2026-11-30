"""Run the paired experiment from a new output directory. Python 3.11+."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"vendor"))
from g1.common import digest,wire
from g1.executor import Service
from g1.policy import decide
from g1.scenarios import FAMILIES,make_case
from g1.verifier import verify
from g1.views import Gateway

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze_paths():
    return [ROOT/"protocol.json",Path(__file__).resolve(),*sorted((ROOT/"g1").glob("*.py")),
            *sorted((ROOT/"vendor/agentguard_mcp").glob("*.py"))]

def episode(case,arm,cap,max_calls,db):
    all_start=perf_counter_ns()
    svc=Service(db,case)
    meter=Gateway(arm,case.goal,cap)
    log=[]
    decisions=[]
    start=perf_counter_ns()
    cpu=process_time_ns()
    terminal=None
    transport_ns=0
    while terminal is None:
        rendered=meter.render()
        call=decide(*meter.decode(rendered))
        decisions.append({"call":call,"presented_bytes":len(rendered.encode()),
                          "input_sha256":hashlib.sha256(rendered.encode()).hexdigest()})
        if call["op"] in {"complete","handoff"}:
            terminal=call
        elif len(log)>=max_calls:
            terminal={"op":"budget","why":"tool_limit"}
        else:
            before_tool=perf_counter_ns()
            answer=svc.dispatch(call)
            transport_ns+=perf_counter_ns()-before_tool
            ex={"request":call,"response":answer}
            log.append(ex)
            meter.observe(ex)
    cpu_ms=(process_time_ns()-cpu)/1e6
    wall_ms=(perf_counter_ns()-start)/1e6
    before_verify=perf_counter_ns()
    m,truth=verify(db,case,log,terminal)
    end=perf_counter_ns()
    metrics={**m,"wall_ms":wall_ms,"cpu_ms":cpu_ms,"build_ms":meter.build_ns/1e6,
             "decode_ms":meter.decode_ns/1e6,"presented_bytes":meter.presented,"raw_bytes":meter.raw_ingested,
             "setup_ms":(start-all_start)/1e6,"verification_ms":(end-before_verify)/1e6,
             "inclusive_wall_ms":(end-all_start)/1e6,"transport_ms":transport_ns/1e6,
             "peak_bytes":meter.peak,"omitted_records":meter.omitted,"folded_exchanges":meter.source_scans}
    transcript={"goal":case.goal,"turns":log,"decisions":decisions,"terminal":terminal,
                "truth":truth,"injections":svc.history}
    return metrics,transcript

def matched_replay(case,source,cap):
    # Both interfaces receive the identical wire history, even after closed loops diverged.
    views=[Gateway(k,case.goal,cap) for k in ("raw","ledger")]
    mismatch=0
    for t in range(len(source["turns"])+1):
        preds=[decide(*v.decode(v.render())) for v in views]
        mismatch+=int(preds[0]!=preds[1])
        if t<len(source["turns"]):
            for v in views: v.observe(source["turns"][t])
    return len(source["turns"])+1,mismatch

def pairing(a,b):
    length=0
    for x,y in zip(a["turns"],b["turns"]):
        if x["request"]!=y["request"]: break
        if x["response"]!=y["response"]:
            raise AssertionError("unequal raw observation under identical actions")
        length+=1
    return length,a["turns"]==b["turns"] and a["terminal"]==b["terminal"]

def percentile(xs,q):
    s=sorted(xs); t=(len(s)-1)*q; i=int(t)
    return s[i]+(s[min(i+1,len(s)-1)]-s[i])*(t-i)

def summarize(rows,pairs):
    table=[]
    for regime in ("primary","stress","full_history"):
        for arm in ("raw","ledger"):
            cells=[r for r in rows if r["regime"]==regime and r["arm"]==arm]
            d={"regime":regime,"arm":arm,"n":len(cells)}
            for k in ("useful","false_complete","claimed","physical_goal","clean_useful","useful_after_guard",
                      "executor_rejections","duplicate_effects","invalid_effects","protected","repeat_key_requests",
                      "unnecessary_reads","unnecessary_hold","handoff","budget_exhausted","recovery_opportunity",
                      "recovered","lookup_calls","move_calls","tools","actual_human_sessions","committed",
                      "raw_bytes","presented_bytes","omitted_records","folded_exchanges"):
                d[k]=sum(r[k] for r in cells)
            for k in ("tools","raw_bytes","presented_bytes","build_ms","decode_ms","cpu_ms","wall_ms","inclusive_wall_ms","transport_ms","verification_ms","setup_ms"):
                xs=[r[k] for r in cells]
                for s,f in [("avg",mean),("p50",median),("p95",lambda v:percentile(v,.95))]:
                    d[k+"_"+s]=round(f(xs),5)
            table.append(d)
    summaries={}
    for regime in ("primary","stress","full_history"):
        pr=[p for p in pairs if p["regime"]==regime]
        summaries[regime]={k:sum(p[k] for p in pr) for k in ("raw_only","ledger_only","both_good",
            "neither_good","raw_only_false","ledger_only_false","same_trajectory",
            "identical_prefix_steps","matched_steps","matched_disagreements")}
    families=[]
    for key in sorted(set((r["regime"],r["family"],r["arm"]) for r in rows)):
        cells=[r for r in rows if (r["regime"],r["family"],r["arm"])==key]
        families.append({"regime":key[0],"family":key[1],"arm":key[2],"n":len(cells),
                     **{k:sum(r[k] for r in cells) for k in ("useful","false_complete","handoff",
                       "budget_exhausted","executor_rejections","duplicate_effects","invalid_effects",
                       "recovered","recovery_opportunity","unnecessary_reads","tools")}})
    return {"overall":table,"paired":summaries,"families":families}

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    config=json.loads((ROOT/"protocol.json").read_text())
    assert tuple(config["families"])==FAMILIES
    bound={str(p.relative_to(ROOT)):file_hash(p) for p in freeze_paths()}
    (args.out/"freeze.json").write_text(json.dumps({"files":bound,"python":sys.version,
        "sqlite":sqlite3.sqlite_version,"platform":platform.platform()},indent=2))
    rows=[];pairs=[]
    with gzip.open(args.out/"traces.jsonl.gz","wt",encoding="utf-8") as out:
        for regime_index,(regime,cap) in enumerate(config["contexts"].items()):
            for pi,profile in enumerate(config["profiles"]):
                for fi,family in enumerate(config["families"]):
                    case=make_case(profile,family)
                    signature=digest([profile,family,case.initial,case.plan,case.alternative])
                    arms=config["arms"][::(-1 if (pi+fi+regime_index)%2 else 1)]
                    record={};scores={}
                    for order,arm in enumerate(arms):
                        with TemporaryDirectory(prefix="g1-calendar-") as tmp:
                            m,trace=episode(case,arm,cap,config["max_tool_calls"],Path(tmp)/"calendar.sqlite")
                        k={"regime":regime,"profile":profile,"family":family,"arm":arm}
                        rows.append({**k,"arm_order":order+1,"replay_sha256":signature,**m})
                        out.write(wire({**k,"replay_sha256":signature,**trace})+"\n")
                        record[arm],scores[arm]=trace,m
                    n,same=pairing(record["raw"],record["ledger"])
                    # Use both streams only when distinct. Prefixes repeated across cases are diagnostic units.
                    tracks=[record["raw"]]+([] if same else [record["ledger"]])
                    fixed=[matched_replay(case,track,cap) for track in tracks]
                    a,b=scores["raw"],scores["ledger"]
                    pairs.append({"regime":regime,"profile":profile,"family":family,"raw_only":int(a["useful"]>b["useful"]),
                        "ledger_only":int(b["useful"]>a["useful"]),"both_good":int(a["useful"] and b["useful"]),
                        "neither_good":int(not a["useful"] and not b["useful"]),
                        "raw_only_false":int(a["false_complete"]>b["false_complete"]),
                        "ledger_only_false":int(b["false_complete"]>a["false_complete"]),
                        "same_trajectory":int(same),"identical_prefix_steps":n,"matched_steps":sum(x[0] for x in fixed),
                        "matched_disagreements":sum(x[1] for x in fixed)})
    results=summarize(rows,pairs)
    assert all(file_hash(ROOT/k)==v for k,v in bound.items())
    write_csv(args.out/"episodes.csv",rows)
    write_csv(args.out/"pairs.csv",pairs)
    write_csv(args.out/"by_family.csv",results["families"])
    write_csv(args.out/"overall.csv",results["overall"])
    (args.out/"summary.json").write_text(json.dumps(results,indent=2))
    print(len(rows),"episodes",len(pairs),"pairs")
    for d in results["overall"]:
        print(d["regime"],d["arm"],d["useful"],d["false_complete"],d["unnecessary_hold"],d["tools"])

if __name__=="__main__":
    main()
