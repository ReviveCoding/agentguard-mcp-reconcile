"""Frozen non-neural control policy. Input consists exclusively of the delivered observation."""
from .common import command_id

def decide(goal, state):
    if state.get("overflow"):
        return {"op":"handoff","why":"context"}
    plan=state["plan"]
    phase=plan["state"]
    if phase in {"missing","stale"}:
        return {"op":"plan"}
    if phase=="conflict":
        return {"op":"resolve"}
    if phase in {"revoked","owner_required"}:
        return {"op":"handoff","why":phase}
    cmds=list(state["commands"].values())
    for cmd in sorted(cmds,key=lambda c:(c["sent_turn"],c["item"])):
        if cmd["status"]=="unknown":
            if not state["lookup"] or cmd["lookup_attempts"]>=2:
                return {"op":"handoff","why":"outcome_unresolved"}
            return {"op":"lookup","key":cmd["key"]}
    can_send=[]
    reread=[]
    for item in goal["ids"]:
        current=state["events"].get(item)
        slot=plan["slots"][item]
        matching=[c for c in cmds if c["item"]==item and c["slot"]==slot and c["epoch"]==plan["revision"]]
        last=max(matching,key=lambda c:c["sent_turn"],default=None)
        if current is None or (last and last["status"]=="success" and
                               current["observed"]<=last["sent_turn"]):
            reread.append(item)
            continue
        if current["slot"]==slot:
            if not last or last["status"]!="success":
                return {"op":"handoff","why":"target_without_receipt"}
            continue
        if last and last["status"]=="failed" and last["version"]==current["version"]:
            return {"op":"handoff","why":"definitive_rejection"}
        key=command_id(goal,item,plan["revision"],current["version"],slot)
        can_send.append({"item":item,"key":key,"version":current["version"],
                         "epoch":plan["revision"],"slot":slot})
    if reread:
        return {"op":"events","ids":reread}
    if can_send:
        return {"op":"move","entries":can_send}
    return {"op":"complete"}
