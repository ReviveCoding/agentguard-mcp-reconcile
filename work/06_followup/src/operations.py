"""Native signalled replay, SQLite persistence, and concurrent receipt benchmark."""
import argparse
import csv
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from contextlib import contextmanager,closing
import gzip,json,sqlite3,threading,time,tempfile,zipfile,random
from pathlib import Path
import numpy as np
from core import (Service,RAM,ARCHIVE,RESULTS,PROTOCOL,make_case,scoring,episode,checksum,write_rows,dump,SPECS)
from provider_study import jobs_regression,jobs_provider

def check_event(job):
    m,log,_=episode(dict(job,event_wait=True))
    return m,dict(case=job["profile"],first=job["first"],order=job["plan_first"],scenario=job["spec"]["name"],
                provider=job["provider"],deadline=job["deadline"],split=job["split"],**m)

def native_event(workers):
    all_rows=[];totals=defaultdict(Counter)
    for src,jobs in (("regression",list(j for j in jobs_regression() if j["block"])),("provider",list(jobs_provider()))):
        with (RESULTS/(src+".csv")).open() as f:
            old=[r for r in csv.DictReader(f) if r["block"]=="True"]
        assert len(old)==len(jobs)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,(m,row) in enumerate(pool.map(check_event,jobs,chunksize=8)):
                prior=old[i]
                assert row["case"]==int(prior["profile"]) and row["scenario"]==prior["scenario"]
                for name in ("public_hash","stop_hash","settled_hash","final_record_hash","verified","calls","ticks","handoff","inactive_submit"):
                    assert str(m[name])==prior[name],(name,row,prior[name])
                saved=int(prior["receipt_checks"])-m["receipt_checks"]
                assert saved>=0
                row["poll_checks"]=int(prior["receipt_checks"]);all_rows.append(row)
                key=(src,row["split"],row["deadline"])
                totals[key].update(n=1,poll=int(prior["receipt_checks"]),signal=m["receipt_checks"],saved=saved,
                                   verified=m["verified"],calls=m["calls"],protected=m["protected"])
    write_rows("event_replay.csv",all_rows);dump("event_summary.json",{"|".join(map(str,k)):dict(v) for k,v in totals.items()})
    print("signalled wire and SQL equivalence",len(all_rows),flush=True)

class Journal:
    def __init__(self,path):
        self.path=path
        with closing(sqlite3.connect(path)) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE IF NOT EXISTS tickets(owner TEXT, request TEXT, fingerprint TEXT, payload TEXT, result TEXT, last_tick INT, PRIMARY KEY(owner,request))")
            c.commit()
    def create(self,owner,request,payload):
        fp=checksum(payload)
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute("INSERT INTO tickets VALUES(?,?,?,?,NULL,-1) ON CONFLICT(owner,request) DO NOTHING",
                      (owner,request,fp,json.dumps(payload,sort_keys=True)))
            saved=c.execute("SELECT fingerprint FROM tickets WHERE owner=? AND request=?",(owner,request)).fetchone()[0]
            if saved!=fp:raise ValueError("request already bound to different intent")
        return fp
    def resolve(self,owner,request,fp,tick,read):
        # Serialize attempts for this short local transaction. No calendar write is issued.
        with closing(sqlite3.connect(self.path,timeout=5)) as c,c:
            c.execute("BEGIN IMMEDIATE")
            row=c.execute("SELECT fingerprint,payload,result,last_tick FROM tickets WHERE owner=? AND request=?",(owner,request)).fetchone()
            if row is None or row[0]!=fp:return {"status":"unavailable_to_caller"},0
            result=json.loads(row[2]) if row[2] else {}
            if result.get("status") in ("success","failed") or row[3]>=tick:return result,0
            result=read(json.loads(row[1]));c.execute("UPDATE tickets SET result=?,last_tick=? WHERE owner=? AND request=?",
                (json.dumps(result),tick,owner,request))
            return result,1

def ticket_one(item):
    row=item["row"];case=make_case(row["profile"],"normal")
    spec=next(s for s in SPECS if s["name"]==row["scenario"])
    wire=scoring.wire(item["log"]);key=next(iter(wire["pending"]))
    with tempfile.TemporaryDirectory(dir=RAM) as tmp:
        path=Path(tmp)/"calendar.sqlite";db=Path(tmp)/"tickets.sqlite"
        service=Service(path,case,spec,"joint_intent")
        for ex in item["log"]:assert service.dispatch(ex["request"])==ex["response"]
        assert scoring.digest(scoring.snapshot(path))==item["hash"]
        payload=dict(request=case.goal["request"],original_entry=wire["entries"][key],known_receipts=sorted(wire["confirmed"]),
                     pending_key=key,strong=wire["metadata"]["strong_lookup"],pending_item=wire["entries"][key]["item"],
                     goal=case.goal["ids"],approval_revision=wire["entries"][key]["epoch"])
        owner="synthetic_owner_"+str(row["profile"]);req=case.goal["request"]
        fp=Journal(db).create(owner,req,payload)
        assert Journal(db).create(owner,req,payload)==fp
        try:Journal(db).create(owner,req,dict(payload,pending_key="different"))
        except ValueError:pass
        else:raise AssertionError("changed intent accepted")
        service=Service(path,case,spec,"joint_intent")
        service.clock_to(16)
        before=scoring.snapshot(path)
        assert scoring.digest(before)==item["settled_hash"]
        def lookup(p):
            q={"op":"lookup","key":p["pending_key"]}
            if p["strong"]:q["consistency"]="final"
            return service.lookup(q)
        journal=Journal(db)
        for who,fingerprint in [(owner+"other",fp),(owner,fp+"x")]:
            denied,used=journal.resolve(who,req,fingerprint,16,lookup)
            assert denied=={"status":"unavailable_to_caller"} and used==0
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses=list(pool.map(lambda _:Journal(db).resolve(owner,req,fp,16,lookup),range(2)))
        assert responses[0][0]==responses[1][0] and sum(p[1] for p in responses)==1
        response=responses[0][0]
        again,extra=Journal(db).resolve(owner,req,fp,16,lookup)
        assert again==response and extra==0
        later,count=Journal(db).resolve(owner,req,fp,17,lookup)
        assert later==response and count==int(response["status"] not in ("success","failed"))
        stale,stale_reads=Journal(db).resolve(owner,req,fp,16,lookup)
        assert stale==response and stale_reads==0
        assert scoring.snapshot(path)==before
        return dict(scenario=spec["name"],profile=row["profile"],first=row["first"],plan_first=row["plan_first"],
           result=response["status"],definitive=response.get("definitive",False),automatic_reads=1,
           extra_result_reads_same_tick=0,next_tick_reads=count,stale_probe_reads=0,wrong_principal_or_fingerprint_rejections=2,unchanged_calendar=1,
           pending_item=payload["pending_item"],approval_revision=payload["approval_revision"],ticket_hash=fp)

def tickets(workers):
    with zipfile.ZipFile(ARCHIVE) as z,gzip.open(z.open("results/integrated_traces.jsonl.gz"),"rt") as f:
        items=[r for l in f if (r:=json.loads(l))["row"]["split"]=="main" and r["row"]["arm"]=="joint_intent"
                   and r["row"]["handoff"] and scoring.wire(r["log"])["pending"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:out=list(pool.map(ticket_one,items,chunksize=4))
    counts=Counter(r["result"] for r in out)
    assert counts=={"success":64,"failed":32,"absent":16,"unsupported":32}
    write_rows("handoff_recovery.csv",out);dump("handoff_summary.json",dict(results=dict(counts),n=len(out),
        automatic_reads=sum(r["automatic_reads"] for r in out),additional_same_tick_reads=0,next_tick_unresolved_reads=sum(r["next_tick_reads"] for r in out),
        duplicate_reader_pairs=len(out),blocked_mismatched_owners_or_intents=2*len(out),calendar_state_unchanged=len(out)))
    print("restarted handoffs",dict(counts),flush=True)

class LiveReceipts:
    """One local WAL store. Wake signals are hints; committed data is always re-read."""
    def __init__(self,path):
        self.path=path;self.lock=threading.Lock();self.conditions={};self.reads=0;self.open=0;self.peak=0
        with closing(sqlite3.connect(path)) as c,c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE receipts(key TEXT PRIMARY KEY,state TEXT)")
    def condition(self,key):
        with self.lock:return self.conditions.setdefault(key,threading.Condition())
    @contextmanager
    def connection(self):
        c=sqlite3.connect(self.path,timeout=5)
        with self.lock:self.open+=1;self.peak=max(self.peak,self.open)
        def trace(sql):
            if sql.lstrip().upper().startswith("SELECT"):
                with self.lock:self.reads+=1
        c.set_trace_callback(trace)
        try:yield c
        finally:
            c.close()
            with self.lock:self.open-=1
    def state(self,key):
        with self.connection() as c:
            r=c.execute("SELECT state FROM receipts WHERE key=?",(key,)).fetchone()
        return r[0] if r else "pending"
    def publish(self,key,result,wake=True):
        with self.connection() as c,c:
            c.execute("INSERT INTO receipts VALUES(?,?) ON CONFLICT(key) DO NOTHING",(key,result))
        if wake:
            cond=self.condition(key)
            with cond:cond.notify_all()
    def wait(self,key,mode,deadline):
        if mode=="poll":
            while True:
                s=self.state(key);left=deadline-time.perf_counter()
                if s!="pending" or left<=0:return s
                time.sleep(min(.003,left))
        cond=self.condition(key)
        with cond:
            while True:
                s=self.state(key);left=deadline-time.perf_counter()
                if s!="pending" or left<=0:return s
                cond.wait(left)

def live_one(n,rep,mode):
    with tempfile.TemporaryDirectory(dir=RAM) as tmp:
        store=LiveReceipts(Path(tmp)/"receipt.sqlite")
        kinds=[("success","failed","pending")[(i+rep)%3] for i in range(n)]
        early={i for i in range(n) if (i+rep)%8==0 and kinds[i]!="pending"}
        lost={i for i in range(n) if (i+rep)%9==3 and kinds[i]!="pending"}
        for i in early:store.publish(str(i),kinds[i])
        barrier=threading.Barrier(n+1)
        def user(i):
            barrier.wait()
            start=time.perf_counter()
            # Set the timeout consistently after all publisher work may begin.
            result=store.wait(str(i),mode,start+.20)
            return result,(time.perf_counter()-start)*1000
        with ThreadPoolExecutor(max_workers=n) as pool:
            handles=[pool.submit(user,i) for i in range(n)]
            barrier.wait()
            time.sleep(.020)
            for i,k in enumerate(kinds):
                if k!="pending" and i not in early:store.publish(str(i),k,wake=i not in lost)
            observed=[h.result() for h in handles]
        matches=sum(obs[0]==k for obs,k in zip(observed,kinds))
        assert store.open==0,(n,rep,mode,store.open)
        return dict(mode=mode,clients=n,repeat=rep,selects=store.reads,peak_connections=store.peak,
             observed=matches,early=len(early),dropped=len(lost),latencies=[round(r[1],4) for r in observed],
             states=[r[0] for r in observed])

def live():
    order=[(n,r,m) for n in PROTOCOL["operations"]["concurrent_waiters"] for r in range(5) for m in ("poll","notify")]
    random.Random(952).shuffle(order)
    rows=[live_one(*a) for a in order]
    store=defaultdict(list)
    for r in rows:store[r["mode"],r["clients"]].append(r)
    summary={}
    for k,rs in store.items():
        lat=sum([r["latencies"] for r in rs],[])
        known=[d for r in rs for d,s in zip(r["latencies"],r["states"]) if s!="pending"]
        summary["|".join(map(str,k))]=dict(clients=sum(r["clients"] for r in rs),sql_selects=sum(r["selects"] for r in rs),
            peak_db_connections=max(r["peak_connections"] for r in rs),p95_ms=float(np.percentile(lat,95)),
            definitive_p95_ms=float(np.percentile(known,95)),matches=sum(r["observed"] for r in rs))
    write_rows("sqlite_wait_trials.jsonl.gz",rows);dump("sqlite_wait_summary.json",summary)
    print("actual SQLite wait benchmark",summary,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",choices=("events","handoff","live"));p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    if a.study=="events":native_event(a.workers)
    elif a.study=="handoff":tickets(a.workers)
    else:live()
