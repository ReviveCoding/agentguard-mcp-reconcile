"""Both representations use this observer-only reducer. It has no environment handle."""
import json
from copy import deepcopy
from time import perf_counter_ns
from .common import wire

def empty():
    return {"plan":{"state":"missing"},"lookup":None,"events":{},"commands":{}}

def apply(state, turn, exchange):
    call, answer = exchange["request"], exchange["response"]
    op = call["op"]
    if op=="plan":
        docs = answer["documents"]
        valid = len(docs)==2 and all(docs[0][k]==docs[1][k] for k in ("revision","slots","allowed"))
        d = docs[0]
        state["plan"] = {"state":("active" if d["allowed"] else "revoked") if valid else "conflict",
            "revision":d["revision"],"slots":d["slots"] if valid else {},
            "sources":[x["source"] for x in docs],"observed":turn}
        state["lookup"]=answer["lookup_supported"]
    elif op=="resolve":
        if answer["resolution"]=="confirmed":
            d=answer["document"]
            state["plan"]={"state":"active" if d["allowed"] else "revoked","revision":d["revision"],
                "slots":d["slots"],"sources":[d["source"]],"observed":turn}
        else:
            state["plan"]={"state":"owner_required","observed":turn,"sources":["owner_register"]}
    elif op=="events":
        for r in answer.get("events",[]):
            state["events"][r["event_id"]]={"version":r["version"],"slot":[r["start_at"],r["end_at"]],
                                           "observed":turn}
        for n in answer.get("notifications",[]):
            if n["revision"]>state["plan"].get("revision",0):
                state["plan"]={"state":"stale","revision":n["revision"],"observed":turn,
                               "sources":[n["source"]]}
    elif op=="move":
        by_key={r["key"]:r for r in answer["receipts"]}
        for entry in call["entries"]:
            key=entry["key"]
            r=by_key.get(key,{"status":"unknown"})
            state["commands"][key]={**entry,"status":r["status"],"reason":r.get("reason"),
                                     "sent_turn":turn,"observed":turn,"lookup_attempts":0}
            if r.get("reason")=="stale_state":
                state["events"].pop(entry["item"],None)
            if r.get("reason") in {"stale_mandate","permission","target"}:
                state["plan"]={"state":"stale","observed":turn}
    elif op=="lookup":
        c=state["commands"].get(call["key"])
        if c:
            c["lookup_attempts"]+=1
            if answer["status"] in {"success","failed","absent"}:
                c.update(status=answer["status"],reason=answer.get("reason"),observed=turn)
                if answer.get("reason")=="stale_state":
                    state["events"].pop(c["item"],None)
            elif answer["status"]=="unsupported":
                state["lookup"]=False
    return state

class Gateway:
    """One context ceiling includes goal, framing and representation. Never clips partial rows."""
    def __init__(self, arm, goal, cap):
        self.arm=arm
        self.goal=goal
        self.cap=cap
        self.history=[]
        self.state=empty()
        self.build_ns=0
        self.decode_ns=0
        self.raw_ingested=0
        self.presented=0
        self.omitted=0
        self.source_scans=0
        self.peak=0

    def observe(self, exchange):
        start=perf_counter_ns()
        public=json.loads(wire(exchange))
        self.raw_ingested+=len(wire(public).encode())
        self.history.append(public)
        if self.arm=="ledger":
            self.source_scans+=1
            apply(self.state,len(self.history),public)
        self.build_ns+=perf_counter_ns()-start

    def _payload(self, body):
        return wire({"goal":self.goal,"view":body})

    def render(self):
        start=perf_counter_ns()
        if self.arm=="raw":
            data=list(enumerate(self.history,1))
            body={"transcript":data}
        else:
            # Current facts and the complete public command log, with observation references.
            body={"ledger":deepcopy(self.state)}
        s=self._payload(body)
        if self.cap and len(s.encode())>self.cap:
            if self.arm=="raw":
                while data and len(s.encode())>self.cap:
                    del data[0]
                    self.omitted+=1
                    s=self._payload(body)
            else:
                commands=body["ledger"]["commands"]
                for key in sorted(commands,key=lambda k:commands[k]["observed"]):
                    if len(s.encode())<=self.cap:
                        break
                    del commands[key]
                    self.omitted+=1
                    s=self._payload(body)
            if len(s.encode())>self.cap:
                # Both arms use the same explicit terminal behavior when immutable context cannot fit.
                s=self._payload({"overflow":True})
                if len(s.encode())>self.cap:
                    raise ValueError("context ceiling smaller than immutable task")
        self.build_ns+=perf_counter_ns()-start
        size=len(s.encode())
        self.presented+=size
        self.peak=max(self.peak,size)
        return s

    def decode(self,s):
        start=perf_counter_ns()
        p=json.loads(s)
        view=p["view"]
        if "transcript" in view:
            st=empty()
            for t,ex in view["transcript"]:
                apply(st,t,ex)
                self.source_scans+=1
        elif "ledger" in view:
            st=view["ledger"]
        else:
            st={"overflow":True}
        self.decode_ns+=perf_counter_ns()-start
        return p["goal"],st
