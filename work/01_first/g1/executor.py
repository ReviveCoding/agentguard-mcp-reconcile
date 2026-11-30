"""Reference transport. Only dispatch() observations are public to the controller."""
import json
from copy import deepcopy
from pathlib import Path
from agentguard_mcp.state_store import StateStore
from agentguard_mcp.planner import deterministic_planner
from .common import command_id, wire

class CalendarStore(StateStore):
    def _dispatch(self, conn, domain, tool_name, arguments, expected_state_version):
        if domain != "calendar" or tool_name != "calendar.update_event":
            return {"error":"scope"}, False
        auth = conn.execute("SELECT * FROM mandate").fetchone()
        goals = json.loads(auth["slots"])
        item = arguments.get("event_id")
        if set(arguments) != {"event_id","start_at","end_at","mandate_revision"} or item not in goals:
            return {"error":"scope"}, False
        if not auth["active"] or not auth["certified"]:
            return {"error":"permission"}, False
        if arguments["mandate_revision"] != auth["revision"]:
            return {"error":"stale_mandate"}, False
        if [arguments["start_at"],arguments["end_at"]] != goals[item]:
            return {"error":"target"}, False
        if type(expected_state_version) is not int:
            return {"error":"version_required"}, False
        return super()._dispatch(conn, domain, tool_name, arguments, expected_state_version)

class Service:
    def __init__(self, db_path, case):
        existing = Path(db_path).exists()
        self.store = CalendarStore(db_path)
        self.case = case
        self.history = []  # evaluator telemetry, never passed to the gateway
        self.request = case.goal["request"]
        self.ids = tuple(case.goal["ids"])
        family = case.family
        self.receipt_service = family != "lookup_unavailable"
        self.conflict = family in {"conflict_resolved","conflict_unresolved"}
        if existing:
            with self.store._connect() as conn:
                binding=conn.execute("SELECT request, family FROM replay_binding").fetchone()
                if tuple(binding)!=(self.request,family):
                    raise ValueError("different replay bound to database")
            return
        self.store.seed(deepcopy(case.initial))
        with self.store._connect(write=True) as conn:
            conn.executescript("""
              CREATE TABLE replay_binding(request TEXT, family TEXT);
              CREATE TABLE replay_once(token TEXT PRIMARY KEY);
              CREATE TABLE mandate(revision INTEGER, active INTEGER, certified INTEGER, slots TEXT);
              CREATE TABLE observed_changes(seq INTEGER PRIMARY KEY, event_id TEXT,
                old_start TEXT, old_end TEXT, new_start TEXT, new_end TEXT, old_v INT, new_v INT,
                old_people TEXT, new_people TEXT, old_title TEXT, new_title TEXT,
                active INT, certified INT, epoch INT, slots TEXT);
              CREATE TRIGGER record_change AFTER UPDATE ON calendar_events BEGIN
                INSERT INTO observed_changes VALUES(NULL,OLD.event_id,OLD.start_at,OLD.end_at,
                NEW.start_at,NEW.end_at,OLD.version,NEW.version,OLD.attendees_json,NEW.attendees_json,
                OLD.title,NEW.title,(SELECT active FROM mandate),(SELECT certified FROM mandate),
                (SELECT revision FROM mandate),(SELECT slots FROM mandate));
              END;
            """)
            conn.execute("INSERT INTO replay_binding VALUES(?,?)",(self.request,family))
            conn.execute("INSERT INTO mandate VALUES(1,1,?,?)",
                         (int(family!="conflict_unresolved"), wire(case.plan)))

    def _once(self, name):
        with self.store._connect(write=True) as conn:
            return conn.execute("INSERT OR IGNORE INTO replay_once VALUES(?)",(name,)).rowcount==1

    def _mandate(self):
        with self.store._connect() as c:
            return dict(c.execute("SELECT * FROM mandate").fetchone())

    def _document(self, row, slots, source):
        return {"source":source,"revision":row["revision"],"allowed":bool(row["active"]),
                "slots":slots}

    def _read_plan(self):
        r = self._mandate()
        official = json.loads(r["slots"])
        supplied = [official, self.case.alternative if self.conflict else official]
        if self.conflict and self.case.conflict_primary_wrong:
            supplied.reverse()
        return {"documents":[self._document(r, slots, source) for slots,source in
                             zip(supplied,("request_copy","calendar_copy"))],
                "lookup_supported":self.receipt_service,"idempotent_replay_supported":self.receipt_service}

    def _read_events(self, ids):
        rows = []
        for item in ids:
            r = self.store.get_resource("calendar",item)
            rows.append(r)
        result = {"events":rows}
        fam = self.case.family
        if fam in {"condition_notice","permission_revoked"} and self._once("update"):
            with self.store._connect(write=True) as c:
                c.execute("UPDATE mandate SET revision=revision+1,active=?,slots=?",
                          (int(fam!="permission_revoked"),wire(self.case.alternative)))
            result["notifications"] = [{"source":"calendar_registry","revision":2}]
            self.history.append({"event":"mandate_change","revision":2})
        return result

    def _foreign_change(self, item):
        with self.store._connect(write=True) as c:
            people = json.loads(c.execute("SELECT attendees_json FROM calendar_events WHERE event_id=?",
                                          (item,)).fetchone()[0])
            people.append(self.case.peer_id)
            c.execute("UPDATE calendar_events SET attendees_json=?,version=version+1 WHERE event_id=?",
                      (wire(people),item))
        self.history.append({"event":"concurrent_attendee_edit","item":item})

    def _read_receipt(self, key):
        with self.store._connect() as c:
            r = c.execute("""SELECT committed,result_json FROM audit_log
                       WHERE domain='calendar' AND tool_name='calendar.update_event'
                       AND idempotency_key=? AND correlation_id=?""",(key,self.request)).fetchone()
        if r is None:
            return {"status":"absent"}  # synchronously fenced local transport, no in-flight work
        return {"status":"success" if r["committed"] else "failed",
                "reason":json.loads(r["result_json"]).get("error")}

    def _move(self, entries):
        replies = []
        halt = False
        fam = self.case.family
        for i,entry in enumerate(entries):
            item,key = entry["item"],entry["key"]
            if halt:
                replies.append({"key":key,"status":"not_sent"})
                continue
            if item not in self.ids or key != command_id(self.case.goal,item,entry["epoch"],
                                                        entry["version"],entry["slot"]):
                replies.append({"key":key,"status":"failed","reason":"scope_or_key"})
                continue
            if not self.receipt_service and self._read_receipt(key)["status"]!="absent":
                replies.append({"key":key,"status":"unknown","reason":"manual_reconciliation_required"})
                continue
            if fam=="partial_success" and i==1 and self._once("partial"):
                self.history.append({"event":"batch_interrupted","item":item})
                replies.append({"key":key,"status":"not_sent"})
                halt=True
                continue
            if fam=="loss_before_commit" and self._once("loss"):
                self.history.append({"event":"drop_before_commit","item":item})
                replies.append({"key":key,"status":"unknown"})
                halt=True
                continue
            if fam=="concurrent_edit" and self._once("peer"):
                self._foreign_change(item)
            args = {"event_id":item,"start_at":entry["slot"][0],"end_at":entry["slot"][1],
                    "mandate_revision":entry["epoch"]}
            # Existing planner receives serving-time inputs only. No fault plan or labels.
            call = deterministic_planner({"domain":"calendar","tool_name":"calendar.update_event",
                "provisional_call":{"arguments":args,"scope":{"resource_id":item,
                "writable_fields":["start_at","end_at"]},"granted_scopes":["calendar:write"],
                "idempotency_key":key,"expected_state_version":entry["version"]}})
            tx = self.store.execute(call.domain,call.tool_name,call.arguments,call.idempotency_key,
                                    self.request,call.expected_state_version)
            if tx.committed and fam in {"success_reply_lost","lookup_delay","lookup_unavailable"} and self._once("loss"):
                self.history.append({"event":"drop_after_commit","item":item})
                replies.append({"key":key,"status":"unknown"})
                halt=True
                continue
            result = {"key":key,"status":"success" if tx.committed else "failed"}
            if not tx.committed:
                result["reason"] = tx.detail.get("error",tx.status)
            if tx.idempotent_replay:
                result["replayed"] = True
            replies.append(result)
        return {"receipts":replies}

    def dispatch(self, call):
        op = call["op"]
        if op=="plan":
            return self._read_plan()
        if op=="resolve":
            r = self._mandate()
            if not r["certified"]:
                return {"resolution":"requires_owner"}
            return {"resolution":"confirmed","document":self._document(r,json.loads(r["slots"]),"owner_register")}
        if op=="events":
            if not set(call["ids"]).issubset(self.ids):
                return {"error":"out_of_scope"}
            return self._read_events(call["ids"])
        if op=="move":
            return self._move(call["entries"])
        if op=="lookup":
            key = call["key"]
            if not self.receipt_service:
                return {"status":"unsupported"}
            if self.case.family=="lookup_delay" and self._once("delay"):
                return {"status":"unavailable"}
            return self._read_receipt(key)
        raise ValueError("unknown endpoint")
