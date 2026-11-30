"""Original simulator, current policy, and independent endpoint adjudication."""
from __future__ import annotations
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "inputs" / "calendar-runtime.zip"
EXPECTED = "9d3f8bdc8f9aa7c9ebb741132e393f6df7b5b21a4c12b98107ede9f148f42bb0"
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
RAM = "/dev/shm" if Path("/dev/shm").is_dir() and os.access("/dev/shm",os.W_OK) else None
FROZEN = tempfile.TemporaryDirectory(dir=RAM)
if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED:
    raise RuntimeError("Frozen source checksum mismatch")
with zipfile.ZipFile(ARCHIVE) as pack:
    for member in pack.namelist():
        if member.startswith(("src/", "inputs/")):
            pack.extract(member, FROZEN.name)
sys.path.insert(0, str(Path(FROZEN.name) / "src"))
import integrated_trials as original
import scoring
from common_study import make_case
from design import scenario, SPECS, PROFILES
from runner import new_prefix, reserves, tree
from controller import choose

def dump(name, obj):
    (RESULTS/name).write_text(json.dumps(obj, ensure_ascii=False,indent=2,sort_keys=True)+"\n")

def write_rows(name, rows):
    import io
    if not rows: raise ValueError("Empty output")
    if name.endswith(".gz"):
        with gzip.GzipFile(str(RESULTS/name),mode="wb",compresslevel=4,mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row,sort_keys=True,separators=(",",":"))+"\n").encode())
    else:
        with (RESULTS/name).open("w",newline="") as stream:
            writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def checksum(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()

class Service(original.FinalService):
    def finalize(self, request):
        if request["op"] == "workflow_finalize":
            request = dict(request, op="events")
        return super().finalize(request)

    def lookup(self, request):
        if not self.spec.get("inline_approval",False):
            return super().lookup(request)
        final = request.get("consistency")=="final"
        if self.spec["outage"] or (final and not self.spec["strong"]):
            return {"status":"unsupported"}
        key = request["key"]
        with self.service.store._connect() as conn:
            if not conn.in_transaction: conn.execute("BEGIN")
            auth = conn.execute("SELECT active,certified,revision FROM mandate").fetchone()
            is_pending = conn.execute("SELECT 1 FROM pending WHERE key=?", (key,)).fetchone()
            receipt = conn.execute(
                "SELECT committed,result_json FROM audit_log WHERE domain='calendar' AND "
                "tool_name='calendar.update_event' AND idempotency_key=? AND correlation_id=?",
                (key,self.service.request)).fetchone()
            if (final or not self.spec["weak"]) and is_pending:
                reply={"status":"pending","definitive":False}
            elif not final and self.spec["weak"] and key==self.fault_key and self.tick<self.spec["visible"]:
                reply={"status":"absent","definitive":False}
            elif receipt is None:
                reply={"status":"absent","definitive":bool(final or not self.spec["weak"])}
            else:
                reply={"status":"success" if receipt["committed"] else "failed",
                       "reason":json.loads(receipt["result_json"]).get("error"),"definitive":True}
            reply["approval_at_lookup"]={"allowed":bool(auth["active"] and auth["certified"]),
                                         "revision":auth["revision"]}
            return reply

    def dispatch(self,request):
        result=super().dispatch(request)
        if request["op"]=="plan" and "inline_approval" in self.spec:
            result["transport_contract"]["approval_with_receipt"]=self.spec["inline_approval"]
        if request["op"]=="plan" and "advisory" in self.spec:
            result["operations_advisory"]=dict(self.spec["advisory"])
        return result

class SignalledService(Service):
    """Tick driver delivers real native mutations; clients subscribe to receipt-key changes."""
    def __init__(self,*args):
        self.changes=set()
        super().__init__(*args)

    def note(self,kind,item="",key="",status=""):
        super().note(kind,item,key,status)
        if kind=="background_delivery":self.changes.add(key)
        if kind=="revoked":self.changes.add("approval")

    def receipt_now(self,q):
        result=self.lookup(q)
        if not self.active and self.spec["notice"]=="push":
            with self.service.store._connect(write=True) as c:
                first=c.execute("UPDATE clock SET push_sent=1 WHERE push_sent=0").rowcount
            if first:result["notifications"]=[{"source":"calendar_registry","revision":2}]
        return result

    def wait_for_key(self,q,deadline):
        reply=self.dispatch(q)
        extra=0
        while (reply.get("status")=="pending" and not reply.get("notifications") and
               reply.get("approval_at_lookup",{}).get("allowed",True) and self.tick<deadline-1):
            self.changes.clear()
            self.clock_to(self.tick+1)
            wake=(q["key"] in self.changes or
                  ("approval" in self.changes and (self.spec["notice"]=="push" or self.spec.get("inline_approval"))) or
                  self.tick==deadline-1)
            if wake:
                reply=self.receipt_now(q)
                extra+=1
        return reply,extra

def next_request(case,log,limit):
    fresh=log[-1]["response"].get("approval_at_lookup")
    if fresh and not fresh["allowed"]:return {"op":"handoff","why":"current_authority_revoked"}
    q=choose("paced",case.goal,log,tree(),limit)
    if q["op"]=="complete":
        if len(log)>=limit:return {"op":"handoff","why":"paid_finalization_exceeds_budget"}
        return {"op":"workflow_finalize","receipt_keys":original.receipt_keys(case,log)}
    if q.get("with_approval"):
        return dict(q,receipt_keys=original.receipt_keys(case,log))
    if q["op"]=="events":
        keys=original.receipt_keys(case,log)
        if set(keys)==set(case.goal["ids"]) and not scoring.wire(log)["metadata"].get("joint_read"):
            return {"op":"workflow_finalize","receipt_keys":keys}
    return q

def repeated_pending(log,q):
    if len(log)<2:return False
    a,b=log[-2:]
    return (q==a["request"]==b["request"] and q.get("consistency")=="final" and
            a["response"]==b["response"] and b["response"].get("status")=="pending" and
            not b["response"].get("notifications"))

def final_reply(reply):
    if "finalization" in reply:
        return ({"op":"complete"} if reply["finalization"]["status"]=="closed"
                else {"op":"handoff","why":"atomic_refusal"})
    return None

def await_status(service,q,deadline):
    if isinstance(service,SignalledService):return service.wait_for_key(q,deadline)
    reply=service.dispatch(q)
    internal=0
    while (reply.get("status")=="pending" and not reply.get("notifications") and
           reply.get("approval_at_lookup",{}).get("allowed",True) and service.tick<deadline-1):
        reply=service.dispatch(q)
        internal+=1
    return reply,internal

def finish(service,path,initial,case,spec,log,terminal,deadline,internal):
    t=service.tick
    at=scoring.snapshot(path)
    saved=service.extra()["final"]
    assert len(log)<=12 and t<=deadline
    assert bool(saved)==(terminal["op"]=="complete")
    if saved:
        assert len(saved)==1 and saved[0]["tick"]==t and saved[0]["active"] and saved[0]["epoch"]==at["mandate"][0]["revision"]
    service.clock_to(max(16,spec["due"],spec["revoke"]))
    end=scoring.snapshot(path)
    m=scoring.grade(at,end,initial,case.goal,spec,log,terminal,durable_required=True)
    assert bool(saved)==bool(m["verified"]) and m["protected"] and not (m["invalid"] or m["duplicate"] or m["false_complete"])
    explicit=sum(x["request"]["op"]=="lookup" for x in log)
    reason=terminal.get("why",terminal["op"])
    grounded=m["grounded"] or (terminal["op"]=="handoff" and (
        (reason=="receipt_and_read_exceed_budget" and deadline-t<2 and bool(scoring.wire(log)["pending"]))
        or (reason=="current_authority_revoked" and log[-1]["response"].get("approval_at_lookup",{}).get("allowed") is False)))
    return dict(verified=m["verified"],handoff=m["handoff"],reason=reason,grounded=int(bool(grounded)),
                calls=len(log),ticks=t,receipt_checks=explicit+internal,internal_checks=internal,
                inactive_submit=m["inactive_submit"],false_complete=m["false_complete"],invalid=m["invalid"],
                duplicate=m["duplicate"],protected=m["protected"],response_bytes=m["response_bytes"],
                durable=len(saved),public_hash=checksum(log),stop_hash=scoring.digest(at),
                settled_hash=scoring.digest(end),final_record_hash=checksum(saved))

def episode(job, branch=None):
    case=make_case(job["profile"],"normal")
    spec=job["spec"]
    deadline=job["deadline"]
    block=job.get("block",True)
    with tempfile.TemporaryDirectory(dir=RAM) as tmp:
        path=Path(tmp)/"state.sqlite"
        service_type=SignalledService if job.get("event_wait") else Service
        service=service_type(path,case,spec,"joint_intent")
        initial=scoring.snapshot(path)
        log=new_prefix(case,service,job["first"],job["plan_first"])
        used_wait=False
        internal=0
        applied=False
        decision=None
        while True:
            if len(log) in (3,6,9):
                service=service_type(path,case,spec,"joint_intent")
            limit=min(12,len(log)+deadline-service.tick)
            q=next_request(case,log,limit)
            want_wait=False
            if branch is not None and not applied and len(log)==job["anchor"]:
                facts=branch.inspect_public(log,service.tick,deadline)
                if facts is not None and q["op"]!="handoff":
                    q,want_wait,decision=branch.act(facts,case,log)
                    decision["prefix_hash"]=checksum(log)
                    private=scoring.snapshot(path)
                    k=decision["key"]
                    decision["aux"]=[int(bool(private["mandate"][0]["active"] and private["mandate"][0]["certified"])),
                       int(any(a["idempotency_key"]==k and a["committed"] for a in private["audit_log"]))]
                    applied=True
            if q["op"] in ("handoff","complete"):
                terminal=q
                break
            if applied and decision is not None and decision.get("preflight_due") and q.get("mode")=="exact_replay":
                decision["preflight_due"]=False
                check={"op":"plan"}
                answer=service.dispatch(check)
                log.append({"request":check,"response":answer})
                if all(not doc["allowed"] for doc in answer["documents"]):
                    terminal={"op":"handoff","why":"revoked_approval"}
                    break
                if deadline-service.tick<2 or 12-len(log)<2:
                    terminal={"op":"handoff","why":"replay_and_evidence_exceed_budget"}
                    break
            if len(log)>=12 or service.tick>=deadline:
                terminal={"op":"handoff","why":"deadline_or_calls"}
                break
            standard_wait=block and not used_wait and repeated_pending(log,q) and service.tick+1<deadline
            if want_wait and q.get("consistency")!="final" and service.tick+2<deadline:
                service.clock_to(service.tick+1)
            if want_wait or standard_wait:
                # On ordinary lookup only a provider's explicit pending result may be waited upon.
                reply,additional=await_status(service,q,deadline)
                internal+=additional
                used_wait=True
            else:
                reply=service.dispatch(q)
            log.append({"request":q,"response":reply})
            terminal=final_reply(reply)
            if terminal is not None:break
        metrics=finish(service,path,initial,case,spec,log,terminal,deadline,internal)
    return metrics,log,decision
