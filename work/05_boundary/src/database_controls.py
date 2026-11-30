"""Supplementary provider tests with real independent WAL connections to disposable databases."""
import csv
import itertools
import json
import sqlite3
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from collections import Counter
from contextvars import ContextVar
from pathlib import Path
import bootstrap
from bootstrap import ROOT
from common_study import make_case, project, proof
from g1.common import command_id
from g1.executor import CalendarStore, Service
from history_controls import Fixture
from learned import overlap

def write_csv(name,rows):
    with (ROOT/"results"/(name+".csv")).open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def boot_close(env):
    with env.service.store._connect(write=True) as c:
        c.executescript("""
            CREATE TABLE workflow_closed(request TEXT PRIMARY KEY);
            CREATE TABLE close_timeline(seq INTEGER PRIMARY KEY, operation TEXT, active INTEGER);
            CREATE TRIGGER closed_record AFTER INSERT ON workflow_closed BEGIN
               INSERT INTO close_timeline VALUES(NULL,'close',(SELECT active FROM mandate)); END;
            CREATE TRIGGER authority_record AFTER UPDATE ON mandate BEGIN
               INSERT INTO close_timeline VALUES(NULL,'revoke',NEW.active); END;
        """)

def cert(env):
    raw=env.rec.view(); f=project(raw)
    if not proof(f,env.rec.step) or overlap(raw):
        return None
    result={}
    for k,c in env.rec.state["commands"].items():
        if c["status"]=="success" and c["epoch"]==f.revision:
            item=c["item"]; read=env.rec.state["events"][item]
            result[item]=(k,c["epoch"],tuple(c["slot"]),read["version"])
    return result

def valid(conn,certificate,goal):
    if not certificate or set(certificate)!=set(goal["ids"]): return False
    conn.row_factory=sqlite3.Row
    m=conn.execute("SELECT * FROM mandate").fetchone()
    if not m["active"] or not m["certified"]: return False
    for item,(key,epoch,slot,ver) in certificate.items():
        r=conn.execute("SELECT start_at,end_at,version FROM calendar_events WHERE event_id=?",(item,)).fetchone()
        if epoch!=m["revision"] or tuple(json.loads(m["slots"])[item])!=slot or tuple(r)!=(*slot,ver):return False
        row=conn.execute("SELECT committed,arguments_json FROM audit_log WHERE correlation_id=? AND idempotency_key=? "
                         "AND domain='calendar' AND tool_name='calendar.update_event'",(goal["request"],key)).fetchone()
        if not row or not row["committed"]:return False
        a=json.loads(row["arguments_json"])
        if (a["event_id"],a["mandate_revision"],a["start_at"],a["end_at"])!=(item,epoch,*slot):return False
    return True

def closing_race(tmp,p,prefix,timing,arm):
    env=Fixture(tmp,p,0,bool(p%2),"same_key")
    if prefix=="partial":
        env.send(env.bind("E"));env.send(env.bind("B"))
    else:
        env.mode="same_key" if prefix=="clean" else "confirmed_duplicate"
        env.prefix()
    certificate=cert(env)
    boot_close(env)
    start_evt=threading.Event();entered=threading.Event();done=threading.Event()
    def writer():
        if not start_evt.wait(8):raise TimeoutError("writer start")
        with closing(sqlite3.connect(env.db,timeout=8,isolation_level=None)) as c:
            entered.set()
            c.execute("BEGIN IMMEDIATE")
            c.execute("UPDATE mandate SET active=0,revision=revision+1")
            c.commit()
        done.set()
    def launch(wait=False):
        start_evt.set()
        assert entered.wait(8)
        if wait:assert done.wait(8)
    with ThreadPoolExecutor(1) as pool:
        job=pool.submit(writer) if timing!="unchanged" else None
        if timing=="before_read":launch(True)
        with env.service.store._connect() as c:
            seen=valid(c,certificate,env.goal)
            if timing=="overlap" and arm=="cached":
                launch(True)  # WAL permits the writer to commit while this read snapshot is live.
                assert valid(c,certificate,env.goal)==seen
        if timing=="between":launch(True)
        with env.service.store._connect(write=True) as c:
            if timing=="overlap" and arm=="atomic":
                launch()  # this writer has begun its attempt; it must wait for our write lock
            allowed=(seen if arm=="cached" else valid(c,certificate,env.goal))
            if allowed:
                c.execute("INSERT INTO workflow_closed VALUES(?)",(env.goal["request"],))
        if timing=="after":launch(True)
        if job:job.result(timeout=9)
    with env.service.store._connect() as c:
        events=[list(r) for r in c.execute("SELECT operation,active FROM close_timeline ORDER BY seq")]
        end=c.execute("SELECT active FROM mandate").fetchone()[0]
    closes=[x for x in events if x[0]=="close"]
    bad=int(bool(closes) and (not closes[0][1] or prefix!="clean"))
    assert len(closes)<=1 and not (arm=="atomic" and bad)
    return dict(profile=p,prefix=prefix,timing=timing,arm=arm,complete=len(closes),false_complete=bad,
                valid_complete=len(closes)-bad,final_active=end,order=">".join(x[0] for x in events))

call_scope=ContextVar("g1_authenticated_correlation_and_key")
class SemanticStore(CalendarStore):
    """Add a uniqueness constraint inside the original native write transaction."""
    def __init__(self,path):
        super().__init__(path)
        with self._connect(write=True) as c:
            c.execute("CREATE TABLE IF NOT EXISTS intent_receipts(request TEXT,item TEXT,epoch INT,start TEXT,end TEXT,"
                      "original_key TEXT NOT NULL,PRIMARY KEY(request,item,epoch,start,end))")

    def execute(self,domain,tool_name,arguments,idempotency_key,correlation_id,expected_state_version=None,**kw):
        tok=call_scope.set((correlation_id,idempotency_key))
        try:
            return super().execute(domain,tool_name,arguments,idempotency_key,correlation_id,expected_state_version,**kw)
        finally:call_scope.reset(tok)

    def _dispatch(self,conn,domain,tool_name,arguments,expected_state_version):
        if domain!="calendar" or tool_name!="calendar.update_event":return super()._dispatch(conn,domain,tool_name,arguments,expected_state_version)
        request,key=call_scope.get()
        scope=(request,arguments.get("event_id"),arguments.get("mandate_revision"),arguments.get("start_at"),arguments.get("end_at"))
        # Consult only authenticated scope and currently allowed targets. No success is fabricated.
        mandate=conn.execute("SELECT * FROM mandate").fetchone()
        target=json.loads(mandate["slots"]).get(scope[1])
        if mandate["active"] and mandate["certified"] and mandate["revision"]==scope[2] and target==list(scope[3:]):
            old=conn.execute("SELECT original_key FROM intent_receipts WHERE request=? AND item=? AND epoch=? AND start=? AND end=?",scope).fetchone()
            if old:return {"error":"already_applied_intent","canonical_key":old[0]},False
        result,changed=super()._dispatch(conn,domain,tool_name,arguments,expected_state_version)
        if changed:conn.execute("INSERT INTO intent_receipts VALUES(?,?,?,?,?,?)",(*scope,key))
        return result,changed

def intent_test(tmp,p,mode,arm):
    case=make_case(p,"normal"); path=tmp/"calendar.sqlite";svc=Service(path,case)
    if arm=="semantic":svc.store=SemanticStore(path)
    item=case.goal["ids"][p%2];slot=case.plan[item];rec=case.goal["request"]
    def send(store,version,epoch,request=rec,selected=slot):
        args={"event_id":item,"start_at":selected[0],"end_at":selected[1],"mandate_revision":epoch}
        key=command_id(dict(case.goal,request=request),item,epoch,version,selected)
        return store.execute("calendar","calendar.update_event",args,key,request,version),key
    ver=svc.store.get_resource("calendar",item)["version"]
    txn,k=send(svc.store,ver+(8 if mode=="failed_then_valid" else 0),1)
    assert txn.committed==(mode!="failed_then_valid")
    if mode=="reopened_new_key":
        svc=Service(path,case)
        if arm=="semantic":svc.store=SemanticStore(path)
    def cp_ver():return svc.store.get_resource("calendar",item)["version"]
    if mode in ("new_approval","no_authority","new_target"):
        with svc.store._connect(write=True) as c:
            c.execute("UPDATE mandate SET revision=2,active=?,slots=?",
                      (int(mode!="no_authority"),json.dumps(case.alternative if mode=="new_target" else case.plan)))
    if mode=="exact_key":last,_=send(svc.store,ver,1)
    elif mode=="new_request":last,_=send(svc.store,cp_ver(),1,rec+"-2")
    elif mode=="new_target":last,_=send(svc.store,cp_ver(),2,selected=case.alternative[item])
    elif mode=="concurrent_retries":
        version=cp_ver();bar=threading.Barrier(2)
        def simultaneous(_):
            other=(SemanticStore if arm=="semantic" else CalendarStore)(path)
            bar.wait(timeout=8)
            return send(other,version,1)[0]
        with ThreadPoolExecutor(2) as pool: outcomes=list(pool.map(simultaneous,range(2)))
        last=outcomes[0]
    else:last,_=send(svc.store,cp_ver(),2 if mode in ("new_approval","no_authority") else 1)
    with svc.store._connect() as c:
        audits=[dict(r) for r in c.execute("SELECT * FROM audit_log ORDER BY event_seq")]
        effects=[dict(r) for r in c.execute("SELECT * FROM observed_changes ORDER BY seq")]
    groups=Counter()
    for a in audits:
        if a["committed"]:
            args=json.loads(a["arguments_json"])
            groups[a["correlation_id"],args["event_id"],args["mandate_revision"],args["start_at"],args["end_at"]]+=1
    duplicate=sum(n-1 for n in groups.values())
    refs=[json.loads(a["result_json"])["canonical_key"] for a in audits if json.loads(a["result_json"]).get("error")=="already_applied_intent"]
    assert len(effects)==sum(groups.values()) and (not refs or refs==[k])
    assert all(x["active"] and x["certified"] and x["old_people"]==x["new_people"] and x["old_title"]==x["new_title"] for x in effects)
    if arm=="semantic":assert not duplicate
    return dict(profile=p,mode=mode,arm=arm,effects=len(effects),duplicate=duplicate,links_to_original=len(refs),
                rejected=sum(not a["committed"] for a in audits),second_result=last.detail.get("error","success"))

def main():
    races=[];intents=[]
    for p,prefix,t,a in itertools.product(range(27101,27105),("clean","partial","duplicate"),
                               ("unchanged","before_read","between","overlap","after"),("cached","atomic")):
        with tempfile.TemporaryDirectory() as tmp:races.append(closing_race(Path(tmp),p,prefix,t,a))
    for p,mode,a in itertools.product(range(28101,28105),("exact_key","new_key","new_approval","new_target",
                       "no_authority","failed_then_valid","new_request","reopened_new_key","concurrent_retries"),("native","semantic")):
        with tempfile.TemporaryDirectory() as tmp:intents.append(intent_test(Path(tmp),p,mode,a))
    write_csv("closing_races",races);write_csv("intent_constraints",intents)
    print("two-connection closure",len(races),"intent controls",len(intents),flush=True)
if __name__=="__main__":main()
