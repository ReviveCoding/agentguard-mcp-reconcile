"""End-to-end composition with durable workflow closure under the same 12-call budget."""
import argparse
import csv
import gzip
import itertools
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import bootstrap
from bootstrap import ROOT
from common_study import make_case
from controller import choose, observe
from database_controls import SemanticStore
from design import LIMIT, PROFILES, SPECS
from runner import new_prefix, reserves, tree
from scoring import digest, grade, snapshot
from transport import Transport

class FinalService(Transport):
    def __init__(self,path,case,spec,arm):
        super().__init__(path,case,spec)
        if arm=="joint_intent":self.service.store=SemanticStore(path)
        self.arm=arm
        with self.service.store._connect(write=True) as c:
            c.execute("CREATE TABLE IF NOT EXISTS workflow_final(request TEXT PRIMARY KEY, tick INT, epoch INT, "
                      "active INT, receipts TEXT, versions TEXT)")

    def finalize(self,q):
        # Called after clock_to; validation, fresh resource read and closure share one write transaction.
        with self.service.store._connect(write=True) as c:
            mandate=c.execute("SELECT * FROM mandate").fetchone()
            slots=json.loads(mandate["slots"])
            doc=self.service._document(mandate,slots,"owner_register")
            ids=self.service.ids
            rows=[self.service.store._get_resource_conn(c,"calendar",i) for i in ids]
            ok=bool(mandate["active"] and mandate["certified"] and set(q["receipt_keys"])==set(ids))
            for e in rows:
                i=e["event_id"]
                records=c.execute("SELECT idempotency_key,arguments_json FROM audit_log WHERE correlation_id=? AND "
                                  "domain='calendar' AND tool_name='calendar.update_event' AND committed=1",(self.service.request,))
                accepted=[]
                for r in records:
                    a=json.loads(r["arguments_json"])
                    if a["event_id"]==i and a["mandate_revision"]==mandate["revision"] and [a["start_at"],a["end_at"]]==slots[i]:
                        accepted.append(r["idempotency_key"])
                ok &= accepted==[q["receipt_keys"].get(i)] and [e["start_at"],e["end_at"]]==slots[i]
            if ok:
                c.execute("INSERT INTO workflow_final VALUES(?,?,?,?,?,?)",
                          (self.service.request,self.tick,mandate["revision"],mandate["active"],
                           json.dumps(q["receipt_keys"],sort_keys=True),json.dumps([e["version"] for e in rows])))
        result={"authority_snapshot":doc,"finalization":{"status":"closed" if ok else "refused"}}
        if q["op"]=="events":result["events"]=rows
        return result

    def dispatch(self,q):
        if q["op"]=="workflow_finalize" or "receipt_keys" in q:
            self.clock_to(self.tick+1)
            return self.finalize(q)
        return super().dispatch(q)

    def extra(self):
        with self.service.store._connect() as c:
            receipt=[dict(x) for x in c.execute("SELECT * FROM workflow_final ORDER BY request")]
            unique=([list(x) for x in c.execute("SELECT * FROM intent_receipts ORDER BY request,item,epoch,start,end")]
                    if self.arm=="joint_intent" else [])
        return {"final":receipt,"intent_receipts":unique}

def receipt_keys(case,log):
    _,hist,_,_=observe(case.goal,log)
    return {c["entry"]["item"]:k for k,c in hist.items() if c["confirmed"]}

def next_request(arm,case,spec,log):
    q=choose("paced",case.goal,log,tree(),LIMIT)
    if q["op"]=="complete":
        if len(log)>=LIMIT:return {"op":"handoff","why":"paid_finalization_exceeds_budget"}
        return {"op":"workflow_finalize","receipt_keys":receipt_keys(case,log)}
    if q.get("with_approval") and arm in ("joint","joint_intent"):
        return dict(q,receipt_keys=receipt_keys(case,log))
    return q

def one(args):
    split,spec,p,first,pl,arm=args
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"state.sqlite";case=make_case(p,"normal");s=FinalService(path,case,spec,arm);initial=snapshot(path)
        log=new_prefix(case,s,first,pl)
        while True:
            if len(log) in (3,6,9):s=FinalService(path,case,spec,arm)
            q=next_request(arm,case,spec,log)
            if q["op"] in ("handoff","complete"):terminal=q;break
            if len(log)>=LIMIT:terminal={"op":"budget"};break
            response=s.dispatch(q);log.append({"request":q,"response":response})
            if "finalization" in response:
                terminal={"op":"complete"} if response["finalization"]["status"]=="closed" else {"op":"handoff","why":"atomic_refusal"}
                break
        at=snapshot(path);extra=s.extra();s.clock_to(16);end=snapshot(path)
        m=grade(at,end,initial,case.goal,spec,log,terminal,durable_required=True)
        saved=extra["final"]
        assert bool(saved)==(terminal["op"]=="complete")
        if saved:
            assert saved[0]["active"]==1 and saved[0]["epoch"]==at["mandate"][0]["revision"] and saved[0]["tick"]==len(log)
            assert m["verified"]==1
        row=dict(split=split,scenario=spec["name"],profile=p,first=first,plan_first=int(pl),arm=arm,
                 terminal=terminal["op"],reason=terminal.get("why",""),durable=int(bool(saved)),
                 separate_calls=sum(e["request"]["op"]=="workflow_finalize" for e in log),
                 joint_final_calls=sum(e["request"]["op"]=="events" and "receipt_keys" in e["request"] for e in log),
                 **m)
        return {"row":row,"log":log,"terminal":terminal,"hash":digest(at),"settled_hash":digest(end),
                "extra":extra,"prefix":digest(log[:3])}

def args():
    for s,p,f,o,a in itertools.product(SPECS,PROFILES,(0,1),(False,True),("separate","joint","joint_intent")):
        yield "main",s,p,f,o,a
    for s in reserves():
        for i,p in enumerate(range(29101,29105)):
            for a in ("separate","joint","joint_intent"):
                yield "timing",s,p,i%2,i//2,a

def test(workers,audit):
    out=ROOT/"results";trace=out/"integrated_traces.jsonl.gz"
    if audit:
        with gzip.open(trace,"rt") as stream,ProcessPoolExecutor(max_workers=workers) as pool:
            n=0
            for new,old in zip(pool.map(one,args(),chunksize=4),stream,strict=True):
                assert new==json.loads(old);n+=1
        (out/"integrated_audit.json").write_text(json.dumps({"new_databases_decisions_wire_sql_durable_records_matched":n})+"\n")
        print("integrated replay",n,flush=True);return
    rows=[]
    with gzip.open(trace,"wt",compresslevel=3) as stream,ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(one,args(),chunksize=4):
            stream.write(json.dumps(row,separators=(",",":"))+"\n");rows.append(row["row"])
    with (out/"integrated_results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("integrated",len(rows),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--audit",action="store_true");p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();test(a.workers,a.audit)
