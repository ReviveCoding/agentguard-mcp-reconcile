from collections import Counter
from settings import compact_json
from g1.common import command_id
from g1.executor import Service

class OrderedService(Service):
    """Use the original transactions. Vary the fault opportunity and public intake order."""
    def __init__(self, path, case):
        super().__init__(path,case)
        self._opportunities=Counter()
        self._trigger_at=1 if case.profile%2 else 2

    def _once(self,name):
        if name in ("loss","peer"):
            self._opportunities[name]+=1
            if self._opportunities[name]<self._trigger_at:
                return False
        return super()._once(name)

    def _foreign_change(self,item):
        # Peer always edits the independently specified first meeting, even if the
        # agent chooses to submit the second meeting first.
        super()._foreign_change(self.case.goal["ids"][0])

def intake(case):
    calls=[{"op":"plan"},{"op":"events","ids":list(case.goal["ids"])}]
    return calls if case.profile%2 else calls[::-1]

def bind(letter,goal,state):
    ids=goal["ids"]
    if letter=="A": return {"op":"plan"}
    if letter=="B": return {"op":"events","ids":list(ids)}
    if letter=="C": return {"op":"resolve"}
    if letter=="I": return {"op":"complete"}
    if letter=="J": return {"op":"handoff","why":"model_choice"}
    if letter in ("G","H"):
        item=ids[letter=="H"]
        submitted=[c for c in state["commands"].values() if c["item"]==item and c["status"]!="not_sent"]
        if submitted:
            return {"op":"lookup","key":max(submitted,key=lambda c:c["sent_turn"])["key"]}
    else:
        items={"D":ids,"E":ids[:1],"F":ids[1:]}[letter]
        plan=state["plan"]
        entries=[]
        for item in items:
            current=state["events"].get(item)
            slot=plan.get("slots",{}).get(item)
            if current is None or slot is None or "revision" not in plan:
                break
            revision,version=plan["revision"],current["version"]
            entries.append(dict(item=item,key=command_id(goal,item,revision,version,slot),
                                version=version,epoch=revision,slot=slot))
        if len(entries)==len(items):
            return {"op":"move","entries":entries}
    return {"op":"binding_error","choice":letter}

def dispatch(service,call):
    if call["op"]=="binding_error":
        return {"error":"arguments_missing_in_visible_records"}
    return service.dispatch(call)
