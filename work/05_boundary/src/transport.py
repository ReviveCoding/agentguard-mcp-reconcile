"""Logical transport over the archived transaction store. All writes use the native planner."""
import json
import bootstrap
from g1.executor import Service

class Transport:
    def __init__(self, path, case, spec):
        self.service = Service(path, case)
        self.spec = spec
        with self.service.store._connect(write=True) as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS clock(tick INTEGER, fault_key TEXT, push_sent INTEGER);
                CREATE TABLE IF NOT EXISTS pending(key TEXT PRIMARY KEY, due INTEGER, entry TEXT);
                CREATE TABLE IF NOT EXISTS transport_events(seq INTEGER PRIMARY KEY, tick INTEGER,
                    kind TEXT, item TEXT, key TEXT, status TEXT);
            """)
            if not c.execute("SELECT 1 FROM clock").fetchone():
                c.execute("INSERT INTO clock VALUES(0,'',0)")
            self.tick, self.fault_key, _ = c.execute("SELECT * FROM clock").fetchone()
        self.active = bool(self.service._mandate()["active"])

    def note(self, kind, item="", key="", status=""):
        with self.service.store._connect(write=True) as c:
            c.execute("INSERT INTO transport_events VALUES(NULL,?,?,?,?,?)",
                      (self.tick, kind, item, key, status))

    def deliver(self):
        with self.service.store._connect() as c:
            rows = list(c.execute("SELECT * FROM pending WHERE due=? ORDER BY key", (self.tick,)))
        for r in rows:
            entry = json.loads(r["entry"])
            receipt = self.service._move([entry])["receipts"][0]
            self.note("background_delivery", entry["item"], entry["key"], receipt["status"])
            with self.service.store._connect(write=True) as c:
                c.execute("DELETE FROM pending WHERE key=?", (r["key"],))

    def revoke(self):
        if self.tick != self.spec["revoke"] or not self.active:
            return
        with self.service.store._connect(write=True) as c:
            c.execute("UPDATE mandate SET revision=revision+1,active=0")
        self.active=False
        self.note("revoked")

    def clock_to(self, tick):
        for t in range(self.tick+1, tick+1):
            self.tick=t
            # The new events have fixed wall ticks. No policy gets to see this schedule.
            if self.spec["tie"] == "revoke_first" and t != 3:
                self.revoke()
            if t == self.spec["due"]:
                self.deliver()
            if self.spec["tie"] == "deliver_first" and t != 3:
                self.revoke()
        with self.service.store._connect(write=True) as c:
            c.execute("UPDATE clock SET tick=?", (self.tick,))

    def waiting(self, key):
        with self.service.store._connect() as c:
            return bool(c.execute("SELECT 1 FROM pending WHERE key=?", (key,)).fetchone())

    def lookup(self, q):
        s, k = self.spec, q["key"]
        final = q.get("consistency") == "final"
        if s["outage"]:
            return {"status":"unsupported"}
        if final and not s["strong"]:
            return {"status":"unsupported"}
        if final or not s["weak"]:
            if self.waiting(k):
                return {"status":"pending", "definitive":False}
            return dict(self.service._read_receipt(k), definitive=True)
        if k == self.fault_key and self.tick < s["visible"]:
            return {"status":"absent", "definitive":False}
        res = self.service._read_receipt(k)
        return dict(res, definitive=res["status"] != "absent")

    def accepted(self, e, exact):
        k=e["key"]
        if not self.active:
            self.note("client_submit_while_revoked",e["item"],k)
        if self.waiting(k):
            return {"key":k, "status":"unknown", "reason":"awaiting_result"}
        if k == self.fault_key and self.tick > 3 and not self.spec["replay"]:
            if exact or self.service._read_receipt(k)["status"] != "absent":
                return {"key":k,"status":"unknown","reason":"exact_replay_unavailable"}
        return self.service._move([e])["receipts"][0]

    def move(self, q):
        entries=q["entries"]
        if self.tick != 3:
            return {"receipts":[self.accepted(e, q.get("mode")=="exact_replay") for e in entries]}
        first, affected=entries
        key=affected["key"]
        self.fault_key=key
        with self.service.store._connect(write=True) as c:
            c.execute("UPDATE clock SET fault_key=?", (key,))
        out=[self.accepted(first, False)]
        typ=self.spec["transport"]
        if typ in {"complete","hidden"}:
            res=self.accepted(affected, False)
            if typ=="hidden":
                res={"key":key,"status":"unknown"}
        elif typ=="not_sent":
            res={"key":key,"status":"not_sent"}
        else:
            res={"key":key,"status":"unknown"}
            if typ=="delayed":
                with self.service.store._connect(write=True) as c:
                    c.execute("INSERT INTO pending VALUES(?,?,?)",(key,self.spec["due"],json.dumps(affected,sort_keys=True)))
            elif typ!="dropped":
                raise ValueError(typ)
        out.append(res)
        self.note("batch_"+typ, affected["item"], key, res["status"])
        self.revoke()
        return {"receipts":out}

    def joint_read(self, ids):
        if not self.spec["joint"] or not set(ids).issubset(self.service.ids):
            raise ValueError("unsupported joint read")
        # Approval plus both events in one SQLite read transaction and one wire response.
        with self.service.store._connect() as conn:
            approval=dict(conn.execute("SELECT * FROM mandate").fetchone())
            events=[self.service.store._get_resource_conn(conn,"calendar",item) for item in ids]
            doc=self.service._document(approval,json.loads(approval["slots"]),"owner_register")
        return {"events":events,"authority_snapshot":doc}

    def dispatch(self, q):
        self.clock_to(self.tick+1)
        if q["op"]=="lookup":
            result=self.lookup(q)
        elif q["op"]=="move":
            result=self.move(q)
        elif q["op"]=="events" and q.get("with_approval"):
            result=self.joint_read(q["ids"])
        else:
            result=self.service.dispatch(q)
        if q["op"]=="plan":
            result.update(lookup_supported=not self.spec["outage"],
                          idempotent_replay_supported=self.spec["replay"],
                          transport_contract={"ordinary_absence_final":not self.spec["weak"],
                             "strong_lookup":self.spec["strong"] and not self.spec["outage"],
                             "exact_replay":self.spec["replay"],"mutable_approval":True,"joint_read":self.spec["joint"]})
        if not self.active and self.spec["notice"]=="push":
            with self.service.store._connect(write=True) as c:
                sent=c.execute("UPDATE clock SET push_sent=1 WHERE push_sent=0").rowcount
            if sent:
                result["notifications"]=[{"source":"calendar_registry","revision":2}]
        return result
