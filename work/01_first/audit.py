"""Verify captured results, regenerate observer-only records and compare an optional replication."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter,defaultdict
from itertools import zip_longest
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/"vendor")]
from g1.common import wire
from g1.policy import decide
from g1.views import Gateway

class Check:
    def __init__(self):
        self.count=Counter()
    def __call__(self,group,value):
        if not value:
            raise AssertionError(group)
        self.count[group]+=1

def jsonfile(path):
    return json.loads(path.read_text())

def audit(run,out,repeat=None):
    out.mkdir(parents=True,exist_ok=False)
    check=Check()
    with (run/"episodes.csv").open() as f:
        metrics={(r["regime"],int(r["profile"]),r["family"],r["arm"]):r for r in csv.DictReader(f)}
    summary=jsonfile(run/"summary.json")
    config=jsonfile(ROOT/"protocol.json")
    protocol_release=jsonfile(ROOT/"evidence/protocol-release.json")
    for rel,h in jsonfile(run/"freeze.json")["files"].items():
        if rel=="protocol.json" and h==protocol_release["historical_sha256"]:
            h=protocol_release["release_sha256"]
        check("frozen_code_and_protocol",hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h)
    upstream=jsonfile(ROOT/"evidence/upstream_files.json")
    for entry in upstream:
        b=(ROOT/entry["file"]).read_bytes()
        check("upstream_git_and_sha256",hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==entry["blob"]
              and hashlib.sha256(b).hexdigest()==entry["sha256"])
    processed=set()
    extra=defaultdict(Counter)
    reasons=Counter()
    with gzip.open(run/"traces.jsonl.gz","rt") as fin,gzip.open(out/"public_ledgers.jsonl.gz","wt") as public:
        for line in fin:
            t=json.loads(line)
            k=tuple(t[x] for x in ("regime","profile","family","arm"))
            r=metrics[k]
            check("unique_episode",k not in processed)
            processed.add(k)
            cap=config["contexts"][t["regime"]]
            pub=Gateway("ledger",t["goal"],None)
            source=Gateway(t["arm"],t["goal"],cap)
            log=t["turns"]
            for i,original in enumerate(t["decisions"]):
                s=source.render()
                check("every_policy_input_hash_and_size",
                      hashlib.sha256(s.encode()).hexdigest()==original["input_sha256"]
                      and len(s.encode())==original["presented_bytes"]
                      and (cap is None or len(s.encode())<=cap))
                check("every_policy_action",decide(*source.decode(s))==original["call"])
                if i<len(log):
                    ex=log[i]
                    check("dispatched_policy_actions",ex["request"]==original["call"])
                    source.observe(ex);pub.observe(ex)
                    public.write(wire({"regime":k[0],"profile":k[1],"family":k[2],"arm":k[3],
                       "after_public_turn":i+1,"request":ex["request"],"response":ex["response"],
                       "observer_ledger":pub.state})+"\n")
            # Cost aggregation independent of the metrics CSV; include the terminal decision.
            check("observed_costs",sum(d["presented_bytes"] for d in t["decisions"])==int(r["presented_bytes"])
                  and sum(len(wire(ex).encode()) for ex in log)==int(r["raw_bytes"])
                  and len(log)==int(r["tools"]))
            truth=t["truth"]
            # Second outcome check uses public acknowledgments, later resource snapshots, causal audit
            # IDs, and final clock slots. The primary SQL verifier additionally checks protected data.
            grants=json.loads(truth["mandate"]["slots"])
            good={row["idempotency_key"]:json.loads(row["arguments_json"]) for row in truth["audit"] if row["committed"]}
            confirmed={}; latest_read={}
            unresolved=set();sent_before=Counter()
            for i,ex in enumerate(log):
                q,a=ex["request"],ex["response"]
                if q["op"]=="move":
                    for cmd,res in zip(q["entries"],a["receipts"]):
                        key=cmd["key"]; status=res["status"]
                        check("reply_matches_submitted_id",res["key"]==key)
                        if status!="not_sent":
                            sent_before[key]+=1
                        if status=="success":
                            confirmed[key]=i
                        elif status=="unknown":
                            unresolved.add(key)
                if q["op"]=="lookup":
                    if a["status"]=="success":confirmed[q["key"]]=i
                    if a["status"] in {"success","failed","absent"}:unresolved.discard(q["key"])
                if q["op"]=="events":
                    for event in a["events"]:
                        latest_read[event["event_id"]]=(i,[event["start_at"],event["end_at"]])
            ok_proof=all(any(key in good and good[key]["event_id"]==event and
                         [good[key]["start_at"],good[key]["end_at"]]==slot and
                         good[key]["mandate_revision"]==truth["mandate"]["revision"] and
                         latest_read.get(event,(-1,None))[1]==slot and latest_read[event][0]>i
                         for key,i in confirmed.items()) for event,slot in grants.items())
            check("independent_public_evidence",int(ok_proof)==int(r["positive_proof"]))
            check("unconfirmed_never_closed",not (unresolved and t["terminal"]["op"]=="complete"))
            a=extra[(k[0],k[3])]
            a["unknown_at_close"]+=bool(unresolved)
            a["repeated_submissions_excluding_not_sent"]+=sum(max(0,v-1) for v in sent_before.values())
            a["dedup_receipts_returned"]+=sum(x.get("replayed",False) for e in log if e["request"]["op"]=="move"
                                                for x in e["response"]["receipts"])
            a["handoffs_with_any_commit"]+=int(t["terminal"]["op"]=="handoff" and
                                            any(row["committed"] for row in truth["audit"]))
            check("audit_effect_counts",len(good)==int(r["committed"]))
            if t["terminal"]["op"]=="handoff":
                reasons[(k[0],k[3],k[2],t["terminal"]["why"])]+=1
    check("complete_episode_set",processed==set(metrics))
    for regime in config["contexts"]:
        for arm in config["arms"]:
            ix=[r for (g,p,f,a),r in metrics.items() if (g,a)==(regime,arm)]
            observed=next(r for r in summary["overall"] if (r["regime"],r["arm"])==(regime,arm))
            for col in ("useful","false_complete","tools","executor_rejections","duplicate_effects","handoff","recovered","unnecessary_reads"):
                check("published_counts",sum(int(r[col]) for r in ix)==observed[col])
    if repeat is not None:
        with gzip.open(run/"traces.jsonl.gz","rb") as a,gzip.open(repeat/"traces.jsonl.gz","rb") as b:
            for x,y in zip_longest(a,b):
                check("replicated_public_and_hidden_trace",x==y)
        with (repeat/"episodes.csv").open() as f:
            for r in csv.DictReader(f):
                idx=(r["regime"],int(r["profile"]),r["family"],r["arm"])
                check("replicated_all_nontiming_fields",all(r[k]==metrics[idx][k] for k in r if not k.endswith("_ms")))
    facts={"checks":dict(sorted(check.count.items())),"extra_metrics":
           [{"regime":k[0],"arm":k[1],**v} for k,v in extra.items()],
           "handoff_reasons":[{"regime":k[0],"arm":k[1],"family":k[2],"reason":k[3],"count":n}
                            for k,n in sorted(reasons.items())],
           "hash_verified_sources":len(upstream),"replicated":repeat is not None}
    (out/"verification.json").write_text(json.dumps(facts,indent=2))
    print(len(processed),"episodes audited;",check.count.get("replicated_public_and_hidden_trace",0),"replicated")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--compare",type=Path)
    a=p.parse_args();audit(a.run,a.out,a.compare)
