"""Controllers accept only the goal and public exchanges. They have no transport or SQL handle."""
from copy import deepcopy
from collections import defaultdict
import bootstrap
from common_study import Records, bind, guarded, project, proof
from learned import previous, reschedule

def hand(reason):
    return {"op":"handoff","why":reason}

def observe(goal, log):
    records=Records(goal,True)
    history={}
    contract={}
    last_authority=0
    for t,ex in enumerate(log,1):
        q,a=ex["request"],ex["response"]
        effective=deepcopy(a)
        op=q["op"]
        if op=="plan":
            contract=a.get("transport_contract",{})
            last_authority=t
        if op=="resolve":
            last_authority=t
        if op=="move":
            for entry,r in zip(q["entries"],a["receipts"],strict=True):
                k=entry["key"]
                assert k==r["key"]
                cmd=history.setdefault(k,{"entry":entry,"status":"none","confirmed":0,"queries":0,
                                          "exact":0,"last_lookup":"","unsafe_misses":0})
                if r["status"]=="success":
                    if not cmd["confirmed"]:
                        cmd["confirmed"]=t
                if not cmd["confirmed"]:
                    cmd["status"]=r["status"]
                else:
                    cmd["status"]="success"
                cmd["exact"]+=int(q.get("mode")=="exact_replay")
                if r.get("reason")=="awaiting_result":
                    cmd["last_pending_reply"]=t
        if op=="lookup":
            cmd=history[q["key"]]
            status=a["status"]
            cmd["queries"]+=1
            cmd["last_lookup"]=status if status!="absent" or a.get("definitive") else "weak_absence"
            if status=="success" and not cmd["confirmed"]:
                cmd["confirmed"]=t
            if status in ("success","failed") or (status=="absent" and a.get("definitive")):
                cmd["status"]="success" if cmd["confirmed"] else status
            elif not cmd["confirmed"]:
                cmd["status"]="unknown"
                effective["status"]="unavailable"
                cmd["unsafe_misses"]+=int(status=="absent" and not a.get("definitive"))
            if status=="failed" and a.get("reason") in ("stale_mandate","target","permission"):
                records.state["plan"]={"state":"stale","observed":t}
        records.observe({"request":q,"response":effective})
        if op=="events" and "authority_snapshot" in a:
            doc=a["authority_snapshot"]
            records.state["plan"]={"state":"active" if doc["allowed"] else "revoked","revision":doc["revision"],
                                   "slots":doc["slots"],"observed":t,"sources":[doc["source"]]}
            last_authority=t
        for n in a.get("notifications",[]):
            if n["revision"]>records.state["plan"].get("revision",0):
                records.state["plan"]={"state":"stale","revision":n["revision"],"observed":t}
    return records, history, contract, last_authority

def choose(arm, goal, log, tree, limit=12):
    paced=(arm=="paced")
    if paced:
        arm="bundled"
    # The native sync backend is routed explicitly by the caller's public service adapter.
    sync=any(ex["request"]["op"]=="plan" and ex["response"].get("protocol_id")=="g1.frozen.sync.v1" for ex in log)
    if arm=="prior" or sync:
        rec=Records(goal,True)
        for ex in log:
            rec.observe(ex)
        action=previous(rec,tree)
        return bind(action,goal,rec.bindings(rec.view()))
    rec, commands, cap, auth_at=observe(goal,log)
    t=rec.step
    raw=rec.view()
    f=project(raw)
    def act(letter):
        return bind(letter,goal,rec.bindings(raw))
    if f.phase=="revoked":
        return hand("revoked_approval")
    if f.phase in ("stale","missing"):
        return {"op":"plan"}
    if f.phase=="conflict":
        return {"op":"resolve"}
    if f.phase=="owner_required":
        return hand("owner_required")
    pref=arm in {"preflight","checked","bundled"} and cap.get("mutable_approval",False)
    successes=[c for c in commands.values() if c["confirmed"]]
    groups=defaultdict(list)
    for c in commands.values():
        entry=c["entry"]
        groups[(entry["item"],entry["epoch"],tuple(entry["slot"]))].append(c)
    if any(sum(bool(c["confirmed"]) for c in group)>1 for group in groups.values()):
        return hand("two_confirmed_writes")
    unresolved=[(k,c) for k,c in commands.items() if c["status"]=="unknown"]
    if unresolved:
        k,c=unresolved[0]
        final=(arm!="poll" and cap.get("strong_lookup",False))
        can_replay=arm in {"exact","preflight","checked","bundled"} and cap.get("exact_replay",False)
        if not can_replay and f.lookup=="no":
            return hand("receipt_unavailable")
        if t+2>limit:
            return hand("receipt_and_read_exceed_budget")
        if (can_replay and not final and
             ((not c["exact"] and c["last_lookup"]=="weak_absence") or f.lookup=="no")):
            if paced and f.lookup=="no" and c.get("last_pending_reply",0)>auth_at:
                return {"op":"plan"}
            if pref and successes and auth_at<max(x["confirmed"] for x in successes):
                return {"op":"plan"}
            return {"op":"move","mode":"exact_replay","entries":[deepcopy(c["entry"])]}
        if f.lookup=="no":
            return hand("receipt_unavailable")
        q={"op":"lookup","key":k}
        if final:
            q["consistency"]="final"
        return q
    choice,_=guarded(f,t,tree.action(f,t))
    choice=reschedule(f,t,choice,"fenced")  # observe converted every nonfinal miss to unknown.
    if choice in "DEF" and pref and successes and auth_at<max(x["confirmed"] for x in successes):
        return {"op":"plan"}
    if choice=="B" and arm=="bundled" and cap.get("joint_read") and len(successes)>=2:
        return dict(act("B"), with_approval=True)
    if choice=="I" and arm in {"checked","bundled"} and cap.get("mutable_approval") and auth_at<max(i.last_read for i in f.items):
        if t>=limit:
            return hand("final_authority_exceeds_budget")
        return {"op":"plan"}
    if choice=="I" and not proof(f,t):
        raise ValueError("completion without fresh proof")
    if choice=="J":
        return hand("unresolved_public_evidence")
    if t>=limit and choice not in "IJ":
        return hand("unfinished_at_limit")
    return act(choice)
