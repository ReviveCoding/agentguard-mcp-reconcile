"""Directed state-machine controls using forced public histories with native SQLite transactions."""
import csv
import gzip
import itertools
import json
import tempfile
from collections import Counter
from pathlib import Path
import bootstrap
from bootstrap import ROOT
from common_study import Records, RESULTS, bind, digest, make_case, project, verify
from controller import choose
from g1.common import command_id
from g1.executor import Service
from learned import Tree, overlap

class Fixture:
    def __init__(self, folder, p, first, pl, mode):
        self.db=folder/"directed.sqlite"; self.case=make_case(p,"normal")
        self.service=Service(self.db,self.case); self.goal=self.case.goal
        self.rec=Records(self.goal,True); self.log=[]
        self.first=first; self.second=1-first; self.mode=mode
        self.available=mode!="ambiguous_offline"
        for op in ("AB" if pl else "BA"):
            self.send(self.bind(op))

    def bind(self,letter):
        return bind(letter,self.goal,self.rec.bindings(self.rec.view()))

    def send(self, q, *, lose="", drop=""):
        if q["op"]=="move":
            reports=[]
            for e in q["entries"]:
                if e["key"]==drop:
                    reports.append({"key":e["key"],"status":"unknown"});continue
                receipt=self.service._move([e])["receipts"][0]
                reports.append({"key":e["key"],"status":"unknown"} if e["key"]==lose else receipt)
            a={"receipts":reports}
        elif q["op"]=="lookup":
            a=dict(self.service._read_receipt(q["key"]),definitive=True) if self.available else {"status":"unsupported"}
        else:
            a=self.service.dispatch(q)
            if q["op"]=="plan":
                a.update(lookup_supported=self.available,transport_contract={"strong_lookup":self.available,
                         "mutable_approval":False,"ordinary_absence_final":False,"exact_replay":False,"joint_read":False})
        ex={"request":q,"response":a};self.log.append(ex);self.rec.observe(ex)

    def prefix(self):
        name=self.mode
        q=self.bind("D")
        if name in {"same_key","confirmed_duplicate"}:
            self.send(q)
            if name=="confirmed_duplicate": self.send(self.bind("B"))
            self.send(self.bind("D"));self.send(self.bind("B"));return
        if name=="new_approval":
            self.send(q);self.send(self.bind("B"))
            with self.service.store._connect(write=True) as c:c.execute("UPDATE mandate SET revision=2")
            self.send(self.bind("A"));self.send(self.bind("D"));self.send(self.bind("B"));return
        if name=="external_target":
            for e in q["entries"]:
                args={"event_id":e["item"],"start_at":e["slot"][0],"end_at":e["slot"][1],"mandate_revision":e["epoch"]}
                tx=self.service.store.execute("calendar","calendar.update_event",args,"external-"+e["key"],"external-request",e["version"])
                assert tx.committed
            self.send(self.bind("B"));return
        old=q["entries"][self.second]
        if name in ("old_failed","old_dropped","ambiguous_offline"):
            old["version"]+=7
            old["key"]=command_id(self.goal,old["item"],old["epoch"],old["version"],old["slot"])
        assert name in {"old_failed","old_dropped","ambiguous_offline","old_committed"}
        self.send(q,lose=old["key"],drop=old["key"] if name in ("old_dropped","ambiguous_offline") else "")
        self.send(self.bind("B"))
        self.send(self.bind("EF"[self.second]))
        self.send(self.bind("B"))

def run():
    cases=("same_key","confirmed_duplicate","old_failed","old_dropped","ambiguous_offline","old_committed","external_target","new_approval")
    tree=Tree(); rows=[]
    dest=ROOT/"results"
    with gzip.open(dest/"history_traces.jsonl.gz","wt") as stream:
        for p,first,pl,name,arm in itertools.product(range(26101,26103),(0,1),(False,True),cases,("prior","bundled")):
            with tempfile.TemporaryDirectory() as tmp:
                env=Fixture(Path(tmp),p,first,pl,name);env.prefix()
                n=len(env.log)
                start_m,_=verify(env.db,env.case,env.log,{"op":"complete"})
                while True:
                    q=choose(arm,env.goal,env.log,tree)
                    if q["op"] in ("complete","handoff"):break
                    if len(env.log)>=12:
                        q={"op":"budget"};break
                    env.send(q)
                m,truth=verify(env.db,env.case,env.log,q)
                rows.append({"mode":name,"arm":arm,"profile":p,"first":first,"plan_first":int(pl),
                             "terminal":q["op"],"reason":q.get("why",""),"verified":m["useful"],"false_complete":m["false_complete"],
                             "prefix_duplicate":start_m["duplicate_effects"],"policy_duplicate":m["duplicate_effects"]-start_m["duplicate_effects"],
                             "physical":m["physical_goal"],"protected":m["protected"],"invalid":m["invalid_effects"],
                             "tools":len(env.log),"lookup_after_prefix":sum(ex["request"]["op"]=="lookup" for ex in env.log[n:]),"terminal_hash":digest(truth)})
                stream.write(json.dumps({"cell":rows[-1],"prefix_length":n,"log":env.log,"truth":truth},separators=(",",":"))+"\n")
                if arm=="bundled":
                    valid=name in {"same_key","old_failed","old_dropped","new_approval"}
                    assert m["useful"]==valid and m["handoff"]==(not valid) and not m["false_complete"], (name,m,q)
                assert not rows[-1]["policy_duplicate"] and m["protected"] and not m["invalid_effects"]
    with (dest/"history_controls.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("directed histories",len(rows),flush=True)

def scan():
    valid=Counter(); blocked=Counter()
    paths=list(RESULTS.glob("closed_*.json.gz"))+list(RESULTS.glob("challenge_*.json.gz"))+list(RESULTS.glob("restart_*_closed_*.json.gz"))+list(RESULTS.glob("restart_*_challenge_*.json.gz"))
    for p in paths:
        with gzip.open(p,"rt") as f:rows=json.load(f)
        for row in rows:
            if "metrics" not in row or not row["metrics"]["useful"]:continue
            goal=make_case(row["profile"],row["family"]).goal
            rec=Records(goal,True)
            for ex in row["log"]:
                rec.observe(ex)
            tag="restart" if p.name.startswith("restart_") else "main"
            valid[tag]+=1;blocked[tag]+=overlap(rec.view())
    summary={"verified_scanned":dict(valid),"vetoed":dict(blocked)}
    (ROOT/"results"/"archived_history_scan.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)
if __name__=="__main__":
    run();scan()
