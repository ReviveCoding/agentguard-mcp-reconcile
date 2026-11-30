"""Maintained Stage 6 transport and closure actions over the native SQLite store."""
from contextlib import contextmanager
from contextvars import ContextVar
import json


class ReconcileService:
    """Mixin for either Stage 6 service, including its key-change notifications."""

    def __init__(self, *args):
        super().__init__(*args)
        # Only the scheduled tick and closure transitions enlist nested native
        # store operations. Ordinary batched moves retain one commit per command.
        store = self.service.store
        self._open = store._connect
        self._enlisted = ContextVar("g1_sql_connection", default=None)
        self._wire_step = ContextVar("g1_wire_step", default=False)
        store._connect = self._connection

    @contextmanager
    def _connection(self, *, write=False):
        conn = self._enlisted.get()
        if conn is not None:
            yield conn
        else:
            with self._open(write=write) as conn:
                yield conn

    @contextmanager
    def _write(self):
        with self._connection(write=True) as conn:
            token = self._enlisted.set(conn)
            try:
                yield conn
            finally:
                self._enlisted.reset(token)

    def clock_to(self, tick):
        with self._write() as conn:
            self.tick, self.fault_key = conn.execute("SELECT tick,fault_key FROM clock").fetchone()
            self.active = bool(conn.execute("SELECT active FROM mandate").fetchone()[0])
            # Older stores could persist the delivery receipt/event before retiring the pending row.
            if conn.execute("SELECT 1 FROM pending WHERE due<=?", (self.tick,)).fetchone():
                self.deliver()
            target = self.tick + 1 if self._wire_step.get() else max(tick, self.tick)
            super().clock_to(target)

    def deliver(self):
        # The original store resolves an already committed command by key.
        # Retirement and its delivery event now commit together with the receipt.
        with self._write() as conn:
            pending = conn.execute("SELECT * FROM pending WHERE due<=? ORDER BY due,key", (self.tick,)).fetchall()
            for row in pending:
                entry = json.loads(row["entry"])
                key = row["key"]
                past = conn.execute("SELECT status FROM transport_events WHERE kind='background_delivery' "
                                    "AND key=?", (key,)).fetchone()
                if past is None:
                    receipt = self.service._move([entry])["receipts"][0]
                    self.note("background_delivery", entry["item"], key, receipt["status"])
                elif self.service._read_receipt(key)["status"] != past["status"]:
                    raise ValueError("Delivery event disagrees with the original receipt")
                conn.execute("DELETE FROM pending WHERE key=?", (key,))

    def revoke(self):
        if self.tick != self.spec["revoke"]:
            return
        with self._write() as conn:
            changed = conn.execute("UPDATE mandate SET revision=revision+1, active=0 WHERE active=1")
            self.active = False
            if changed.rowcount:
                self.note("revoked")

    def _closure_request(self, q):
        fields = {"op", "receipt_keys", "request"}
        keys = q.get("receipt_keys")
        if (q.get("request", self.service.request) != self.service.request
                or not isinstance(keys, dict) or set(keys) != set(self.service.ids)
                or not all(isinstance(k, str) and k for k in keys.values())
                or len(set(keys.values())) != len(keys)):
            return False
        if q["op"] == "workflow_finalize":
            return set(q) <= fields
        ids = q.get("ids")
        return (q["op"] == "events" and self.spec["joint"] and q.get("with_approval") is True
                and set(q) <= fields | {"ids", "with_approval"}
                and isinstance(ids, (list, tuple)) and len(ids) == len(self.service.ids)
                and all(i in ids for i in self.service.ids))

    def dispatch(self, q):
        token = self._wire_step.set(True)
        try:
            if q.get("op") == "reconcile_finalize":
                with self._write() as conn:
                    self.clock_to(self.tick + 1)
                    return self._reconcile(q, conn)
            if q.get("op") != "workflow_finalize" and "receipt_keys" not in q:
                reply = super().dispatch(q)
                if q.get("op") == "plan" and self.spec.get("reconcile_finalize"):
                    reply["transport_contract"]["reconcile_finalize"] = True
                return reply
            with self._write():
                self.clock_to(self.tick + 1)
                return self.finalize(q)
        finally:
            self._wire_step.reset(token)

    def _reconcile(self, q, conn):
        if not self.spec.get("reconcile_finalize"):
            return {"finalization": {"status": "refused", "reason": "unsupported"}}
        close = {k: q.get(k) for k in ("request", "receipt_keys")}
        close["op"] = "workflow_finalize"
        keys = close["receipt_keys"]
        if (set(q) != {"op", "request", "receipt_keys", "last_key"} or
                not self._closure_request(close) or q["last_key"] not in keys.values()):
            return {"error": "invalid_reconcile_request"}
        saved = conn.execute("SELECT receipts FROM workflow_final WHERE request=?", (q["request"],)).fetchone()
        if saved:
            reply = self.finalize(close)
            proof = reply.get("completion_evidence")
            if proof and proof["last_key"] != q["last_key"]:
                return {"finalization": {"status": "conflict"}}
            return reply

        # Invoke the provider's actual lookup, including weak visibility and outages.
        # Recheck the other original key only if the last receipt is publicly positive.
        receipts = {}
        reason = None
        order = [q["last_key"], *(k for k in keys.values() if k != q["last_key"])]
        for key in order:
            query = {"op": "lookup", "key": key}
            if self.spec["strong"]:
                query["consistency"] = "final"
            receipt = self.lookup(query)
            receipts[key] = receipt
            if receipt["status"] != "success":
                reason = receipt["status"]
                if reason == "absent" and not receipt.get("definitive"):
                    reason = "weak_absent"
                break

        from g1.common import command_id
        mandate = conn.execute("SELECT * FROM mandate").fetchone()
        slots = json.loads(mandate["slots"])
        auth = self.service._document(mandate, slots, "owner_register")
        auth["allowed"] = bool(mandate["active"] and mandate["certified"])
        refused = {"receipt_observations": receipts, "authority_snapshot": auth}
        if not auth["allowed"]:
            return dict(refused, finalization={"status": "refused", "reason": "inactive_approval"})
        if reason is not None:
            return dict(refused, finalization={"status": "refused", "reason": reason})
        for item in self.service.ids:
            event = self.service.store._get_resource_conn(conn, "calendar", item)
            # A native calendar mutation increments the submitted version exactly once.
            if (item not in slots or keys[item] != command_id(self.service.case.goal, item,
                    mandate["revision"], event["version"] - 1, slots[item])):
                return dict(refused, finalization={"status": "refused", "reason": "stale_binding"})
        reply = self.finalize(close)
        if reply["finalization"]["status"] != "closed":
            reply["receipt_observations"] = receipts
            reply["finalization"]["reason"] = "state_mismatch"
            return reply
        proof = dict(tick=self.tick, last_key=q["last_key"], receipts=receipts,
                     events=reply["events"], authority_snapshot=reply["authority_snapshot"])
        conn.execute("CREATE TABLE IF NOT EXISTS workflow_evidence(request TEXT PRIMARY KEY, proof TEXT NOT NULL)")
        conn.execute("INSERT INTO workflow_evidence VALUES(?,?)", (q["request"], json.dumps(proof, sort_keys=True)))
        reply["completion_evidence"] = proof
        return reply

    def _stored_proof(self, conn):
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='workflow_evidence'").fetchone():
            return None
        row = conn.execute("SELECT proof FROM workflow_evidence WHERE request=?", (self.service.request,)).fetchone()
        return json.loads(row[0]) if row else None

    def finalize(self, q):
        if not self._closure_request(q):
            return {"error": "invalid_closure_request"}
        with self._write() as conn:
            sql = "SELECT * FROM workflow_final WHERE request=?"
            args = (self.service.request,)
            saved = conn.execute(sql, args).fetchone()
            replayed = saved is not None
            if replayed:
                if json.loads(saved["receipts"]) != q["receipt_keys"]:
                    return {"finalization": {"status": "conflict"}}
                mandate = conn.execute("SELECT * FROM mandate").fetchone()
                authority = self.service._document(mandate, json.loads(mandate["slots"]), "owner_register")
                authority["allowed"] = bool(mandate["active"] and mandate["certified"])
                reply = {"authority_snapshot": authority, "finalization": {"status": "closed"}}
            else:
                reply = super().finalize(q)
                if reply["finalization"]["status"] != "closed":
                    return reply
                saved = conn.execute(sql, args).fetchone()
            decision = dict(saved)
            for field in ("receipts", "versions"):
                decision[field] = json.loads(decision[field])
            reply["finalization"].update(replayed=replayed, decision=decision)
            if replayed:
                proof = self._stored_proof(conn)
                if proof:
                    reply["completion_evidence"] = proof
            return reply
