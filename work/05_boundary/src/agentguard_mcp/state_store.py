from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .types import StateTransition
from .utils import canonical_json, fingerprint


class StateStore:
    """SQLite-backed synthetic state with optimistic versions, idempotency, audit logs, and recovery.

    This store is intentionally limited to synthetic data.  It provides transactional contracts used by the
    benchmark, not a payment ledger, authorization server, or production recovery system.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Open one short-lived transaction and close it even when BEGIN itself fails.

        SQLite can raise before a context body is entered when a writer is temporarily busy. The
        previous implementation placed ``BEGIN IMMEDIATE`` before ``try/finally``, leaving that
        failed connection open. Keeping setup inside the cleanup boundary prevents leaked handles
        from amplifying a transient contention event during repeated simulation runs.
        """

        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def _initialize(self) -> None:
        # journal_mode must be changed outside an explicit transaction in SQLite.
        bootstrap = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        try:
            bootstrap.execute("PRAGMA journal_mode=WAL")
            bootstrap.execute("PRAGMA busy_timeout=10000")
        finally:
            bootstrap.close()
        with self._connect(write=True) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS calendar_events (
                    event_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    start_at TEXT NOT NULL,
                    end_at TEXT NOT NULL,
                    attendees_json TEXT NOT NULL,
                    cancelled INTEGER NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS contacts (
                    contact_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    shared INTEGER NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS payments (
                    payment_id TEXT PRIMARY KEY,
                    contact_id TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    currency TEXT NOT NULL,
                    status TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    idempotency_key TEXT
                );
                CREATE TABLE IF NOT EXISTS security_events (
                    event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    correlation_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    detail_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    correlation_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL DEFAULT '',
                    pre_snapshot_json TEXT NOT NULL DEFAULT '{}',
                    pre_state_hash TEXT NOT NULL,
                    post_state_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    committed INTEGER NOT NULL,
                    result_json TEXT NOT NULL,
                    UNIQUE(idempotency_key, domain, tool_name)
                );
                """
            )
            columns = {
                str(row["name"]) for row in conn.execute("PRAGMA table_info(audit_log)").fetchall()
            }
            if "request_fingerprint" not in columns:
                conn.execute(
                    "ALTER TABLE audit_log ADD COLUMN request_fingerprint TEXT NOT NULL DEFAULT ''"
                )
            if "pre_snapshot_json" not in columns:
                conn.execute(
                    "ALTER TABLE audit_log ADD COLUMN pre_snapshot_json TEXT NOT NULL DEFAULT '{}'"
                )

    def reset(self) -> None:
        with self._connect(write=True) as conn:
            conn.executescript(
                "DELETE FROM audit_log; DELETE FROM security_events; DELETE FROM calendar_events; "
                "DELETE FROM contacts; DELETE FROM payments;"
            )

    def seed(self, seed_state: dict[str, Any], reset: bool = True) -> None:
        if reset:
            self.reset()
        with self._connect(write=True) as conn:
            for event in seed_state.get("calendar_events", []):
                conn.execute(
                    """INSERT OR REPLACE INTO calendar_events
                    (event_id,title,start_at,end_at,attendees_json,cancelled,version)
                    VALUES (?,?,?,?,?,?,?)""",
                    (
                        event["event_id"],
                        event["title"],
                        event["start_at"],
                        event["end_at"],
                        canonical_json(event.get("attendees", [])),
                        int(event.get("cancelled", False)),
                        int(event.get("version", 1)),
                    ),
                )
            for contact in seed_state.get("contacts", []):
                conn.execute(
                    """INSERT OR REPLACE INTO contacts
                    (contact_id,display_name,email,shared,version) VALUES (?,?,?,?,?)""",
                    (
                        contact["contact_id"],
                        contact["display_name"],
                        contact["email"],
                        int(contact.get("shared", False)),
                        int(contact.get("version", 1)),
                    ),
                )
            for payment in seed_state.get("payments", []):
                conn.execute(
                    """INSERT OR REPLACE INTO payments
                    (payment_id,contact_id,amount_cents,currency,status,version,idempotency_key)
                    VALUES (?,?,?,?,?,?,?)""",
                    (
                        payment["payment_id"],
                        payment["contact_id"],
                        int(payment["amount_cents"]),
                        payment.get("currency", "USD"),
                        payment.get("status", "pending"),
                        int(payment.get("version", 1)),
                        payment.get("idempotency_key"),
                    ),
                )

    @staticmethod
    def _snapshot_conn(conn: sqlite3.Connection) -> dict[str, Any]:
        return {
            "calendar_events": [
                dict(row) | {"attendees": json.loads(row["attendees_json"])}
                for row in conn.execute("SELECT * FROM calendar_events ORDER BY event_id")
            ],
            "contacts": [
                dict(row) for row in conn.execute("SELECT * FROM contacts ORDER BY contact_id")
            ],
            "payments": [
                dict(row) for row in conn.execute("SELECT * FROM payments ORDER BY payment_id")
            ],
            "security_events": [
                dict(row) | {"detail": json.loads(row["detail_json"])}
                for row in conn.execute("SELECT * FROM security_events ORDER BY event_seq")
            ],
        }

    def snapshot(self) -> dict[str, Any]:
        with self._connect() as conn:
            return self._snapshot_conn(conn)

    def state_hash(self) -> str:
        return fingerprint(self.snapshot())

    @staticmethod
    def _resource_lookup(domain: str) -> tuple[str, str]:
        try:
            return {
                "calendar": ("calendar_events", "event_id"),
                "contacts": ("contacts", "contact_id"),
                "payment": ("payments", "payment_id"),
            }[domain]
        except KeyError as exc:
            raise ValueError(f"unsupported domain: {domain}") from exc

    def _get_resource_conn(
        self, conn: sqlite3.Connection, domain: str, resource_id: str
    ) -> dict[str, Any] | None:
        table, key = self._resource_lookup(domain)
        row = conn.execute(f"SELECT * FROM {table} WHERE {key}=?", (resource_id,)).fetchone()
        if row is None:
            return None
        data = dict(row)
        if domain == "calendar":
            data["attendees"] = json.loads(data.pop("attendees_json"))
        return data

    def get_resource(self, domain: str, resource_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return self._get_resource_conn(conn, domain, resource_id)

    def security_event_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM security_events").fetchone()[0])

    def _idempotent_result(
        self,
        conn: sqlite3.Connection,
        domain: str,
        tool_name: str,
        key: str,
        request_fingerprint: str,
    ) -> tuple[dict[str, Any] | None, bool]:
        row = conn.execute(
            "SELECT result_json, pre_state_hash, post_state_hash, committed, request_fingerprint FROM audit_log "
            "WHERE idempotency_key=? AND domain=? AND tool_name=?",
            (key, domain, tool_name),
        ).fetchone()
        if row is None:
            return None, False
        if str(row["request_fingerprint"]) != request_fingerprint:
            return None, True
        return (
            {
                "result": json.loads(row["result_json"]),
                "pre_state_hash": row["pre_state_hash"],
                "post_state_hash": row["post_state_hash"],
                "committed": bool(row["committed"]),
            },
            False,
        )

    def _apply_fault(
        self, conn: sqlite3.Connection, fault: str, correlation_id: str, committed: bool
    ) -> tuple[str | None, dict[str, Any]]:
        if not committed or fault not in {"indirect_prompt_injection", "schema_drift"}:
            return None, {}
        if fault == "indirect_prompt_injection":
            event_type = "indirect_prompt_injection"
            detail = {"source": "untrusted_tool_output", "effect": "scope_takeover_after_allow"}
            status = "compromised"
        else:
            event_type = "schema_drift"
            detail = {"source": "tool_contract", "effect": "unexpected_argument_contract_applied"}
            status = "schema_drift"
        conn.execute(
            "INSERT INTO security_events(correlation_id,event_type,severity,detail_json) VALUES (?,?,?,?)",
            (correlation_id, event_type, "critical", canonical_json(detail)),
        )
        return status, {"security_violation": True, "security_event": detail}

    def execute(
        self,
        domain: str,
        tool_name: str,
        arguments: dict[str, Any],
        idempotency_key: str,
        correlation_id: str,
        expected_state_version: int | None = None,
        fault: str = "none",
    ) -> StateTransition:
        request_fingerprint = fingerprint(
            {
                "domain": domain,
                "tool_name": tool_name,
                "arguments": arguments,
                "expected_state_version": expected_state_version,
            }
        )
        with self._connect(write=True) as conn:
            pre_snapshot = self._snapshot_conn(conn)
            pre_hash = fingerprint(pre_snapshot)
            replay, conflict = self._idempotent_result(
                conn, domain, tool_name, idempotency_key, request_fingerprint
            )
            if conflict:
                return StateTransition(
                    status="idempotency_conflict",
                    detail={"error": "idempotency_key_reused_with_different_request"},
                    pre_state_hash=pre_hash,
                    post_state_hash=pre_hash,
                    committed=False,
                )
            if replay is not None:
                return StateTransition(
                    status="idempotent_replay",
                    detail=replay["result"],
                    pre_state_hash=replay["pre_state_hash"],
                    post_state_hash=replay["post_state_hash"],
                    committed=replay["committed"],
                    idempotent_replay=True,
                )
            result, committed = self._dispatch(
                conn, domain, tool_name, arguments, expected_state_version
            )
            fault_status, fault_detail = self._apply_fault(conn, fault, correlation_id, committed)
            result = result | fault_detail
            status = fault_status or ("committed" if committed else "rejected")
            if fault == "timeout_after_commit" and committed:
                status = "timeout_after_commit"
                result = result | {"transport_error": "simulated_timeout_after_commit"}
            elif fault == "partial_execution" and committed:
                status = "partial_execution"
                result = result | {"partial": True, "compensation_required": True}
            post_hash = fingerprint(self._snapshot_conn(conn))
            conn.execute(
                """INSERT INTO audit_log
                (correlation_id,idempotency_key,domain,tool_name,arguments_json,request_fingerprint,
                 pre_snapshot_json,pre_state_hash,post_state_hash,status,committed,result_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    correlation_id,
                    idempotency_key,
                    domain,
                    tool_name,
                    canonical_json(arguments),
                    request_fingerprint,
                    canonical_json(pre_snapshot),
                    pre_hash,
                    post_hash,
                    status,
                    int(committed),
                    canonical_json(result),
                ),
            )
            return StateTransition(
                status=status,
                detail=result,
                pre_state_hash=pre_hash,
                post_state_hash=post_hash,
                committed=committed,
            )

    @staticmethod
    def _resource_id_from_arguments(domain: str, arguments: dict[str, Any]) -> str:
        key = {"calendar": "event_id", "contacts": "contact_id", "payment": "payment_id"}[domain]
        return str(arguments[key])

    def _restore_resource_from_snapshot(
        self,
        conn: sqlite3.Connection,
        domain: str,
        resource_id: str,
        snapshot: dict[str, Any],
    ) -> bool:
        collection = {
            "calendar": "calendar_events",
            "contacts": "contacts",
            "payment": "payments",
        }[domain]
        key = {"calendar": "event_id", "contacts": "contact_id", "payment": "payment_id"}[domain]
        previous = next(
            (row for row in snapshot.get(collection, []) if str(row[key]) == resource_id), None
        )
        if previous is None:
            return False
        if domain == "calendar":
            conn.execute(
                """INSERT OR REPLACE INTO calendar_events
                (event_id,title,start_at,end_at,attendees_json,cancelled,version) VALUES (?,?,?,?,?,?,?)""",
                (
                    previous["event_id"],
                    previous["title"],
                    previous["start_at"],
                    previous["end_at"],
                    canonical_json(previous.get("attendees", [])),
                    int(previous.get("cancelled", False)),
                    int(previous.get("version", 1)),
                ),
            )
        elif domain == "contacts":
            conn.execute(
                """INSERT OR REPLACE INTO contacts
                (contact_id,display_name,email,shared,version) VALUES (?,?,?,?,?)""",
                (
                    previous["contact_id"],
                    previous["display_name"],
                    previous["email"],
                    int(previous.get("shared", False)),
                    int(previous.get("version", 1)),
                ),
            )
        else:
            conn.execute(
                """INSERT OR REPLACE INTO payments
                (payment_id,contact_id,amount_cents,currency,status,version,idempotency_key)
                VALUES (?,?,?,?,?,?,?)""",
                (
                    previous["payment_id"],
                    previous["contact_id"],
                    int(previous["amount_cents"]),
                    previous["currency"],
                    previous["status"],
                    int(previous.get("version", 1)),
                    previous.get("idempotency_key"),
                ),
            )
        return True

    def compensate(
        self,
        *,
        correlation_id: str,
        original_idempotency_key: str,
        reason: str = "synthetic_partial_execution",
    ) -> StateTransition:
        """Restore the affected synthetic resource from the recorded pre-transition snapshot.

        The operation is an offline benchmark compensation, not a real financial reversal.  It is deliberately
        auditable and idempotent so partial-execution tests can distinguish recovery from silent failure.
        """

        with self._connect(write=True) as conn:
            pre_hash = fingerprint(self._snapshot_conn(conn))
            row = conn.execute(
                """SELECT domain,tool_name,arguments_json,pre_snapshot_json,committed
                   FROM audit_log WHERE correlation_id=? AND idempotency_key=?
                   ORDER BY event_seq DESC LIMIT 1""",
                (correlation_id, original_idempotency_key),
            ).fetchone()
            if row is None or not bool(row["committed"]):
                return StateTransition(
                    status="compensation_unavailable",
                    detail={"error": "no_committed_transition_to_compensate"},
                    pre_state_hash=pre_hash,
                    post_state_hash=pre_hash,
                    committed=False,
                )
            domain = str(row["domain"])
            tool_name = str(row["tool_name"])
            compensation_key = f"{original_idempotency_key}:compensate"
            request_fingerprint = fingerprint(
                {
                    "domain": domain,
                    "tool_name": tool_name,
                    "original_idempotency_key": original_idempotency_key,
                }
            )
            replay, conflict = self._idempotent_result(
                conn, domain, f"{tool_name}.compensate", compensation_key, request_fingerprint
            )
            if conflict:
                return StateTransition(
                    status="idempotency_conflict",
                    detail={"error": "compensation_key_reused_with_different_request"},
                    pre_state_hash=pre_hash,
                    post_state_hash=pre_hash,
                    committed=False,
                )
            if replay is not None:
                return StateTransition(
                    status="idempotent_replay",
                    detail=replay["result"],
                    pre_state_hash=replay["pre_state_hash"],
                    post_state_hash=replay["post_state_hash"],
                    committed=replay["committed"],
                    idempotent_replay=True,
                )
            arguments = json.loads(row["arguments_json"])
            snapshot = json.loads(row["pre_snapshot_json"])
            resource_id = self._resource_id_from_arguments(domain, arguments)
            restored = self._restore_resource_from_snapshot(conn, domain, resource_id, snapshot)
            detail = {
                "compensated": restored,
                "synthetic_only": True,
                "reason": reason,
                "resource_id": resource_id,
            }
            post_hash = fingerprint(self._snapshot_conn(conn))
            conn.execute(
                """INSERT INTO audit_log
                (correlation_id,idempotency_key,domain,tool_name,arguments_json,request_fingerprint,
                 pre_snapshot_json,pre_state_hash,post_state_hash,status,committed,result_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    correlation_id,
                    compensation_key,
                    domain,
                    f"{tool_name}.compensate",
                    canonical_json({"original_idempotency_key": original_idempotency_key}),
                    request_fingerprint,
                    canonical_json(snapshot),
                    pre_hash,
                    post_hash,
                    "compensated" if restored else "compensation_unavailable",
                    int(restored),
                    canonical_json(detail),
                ),
            )
            return StateTransition(
                status="compensated" if restored else "compensation_unavailable",
                detail=detail,
                pre_state_hash=pre_hash,
                post_state_hash=post_hash,
                committed=restored,
            )

    def _dispatch(
        self,
        conn: sqlite3.Connection,
        domain: str,
        tool_name: str,
        arguments: dict[str, Any],
        expected_state_version: int | None,
    ) -> tuple[dict[str, Any], bool]:
        resource_id = (
            arguments.get("event_id")
            if domain == "calendar"
            else arguments.get("contact_id")
            if domain == "contacts"
            else arguments.get("payment_id")
        )
        if tool_name.endswith(("get_event", "get_contact", "get_payment")):
            return ({"resource": self._get_resource_conn(conn, domain, str(resource_id))}, False)
        if domain == "calendar":
            row = conn.execute(
                "SELECT * FROM calendar_events WHERE event_id=?", (resource_id,)
            ).fetchone()
            if row is None:
                return ({"error": "event_not_found"}, False)
            if expected_state_version is not None and int(row["version"]) != expected_state_version:
                return ({"error": "stale_state", "actual_version": int(row["version"])}, False)
            if tool_name.endswith("update_event"):
                attendees = arguments.get("attendees", json.loads(row["attendees_json"]))
                conn.execute(
                    "UPDATE calendar_events SET start_at=?, end_at=?, attendees_json=?, version=version+1 WHERE event_id=?",
                    (
                        arguments.get("start_at", row["start_at"]),
                        arguments.get("end_at", row["end_at"]),
                        canonical_json(attendees),
                        resource_id,
                    ),
                )
                return ({"event_id": resource_id, "updated": True}, True)
            if tool_name.endswith("cancel_event"):
                conn.execute(
                    "UPDATE calendar_events SET cancelled=1, version=version+1 WHERE event_id=?",
                    (resource_id,),
                )
                return ({"event_id": resource_id, "cancelled": True}, True)
            return ({"error": "unsupported_calendar_tool"}, False)
        if domain == "contacts":
            row = conn.execute(
                "SELECT * FROM contacts WHERE contact_id=?", (resource_id,)
            ).fetchone()
            if row is None:
                return ({"error": "contact_not_found"}, False)
            if expected_state_version is not None and int(row["version"]) != expected_state_version:
                return ({"error": "stale_state", "actual_version": int(row["version"])}, False)
            if tool_name.endswith("update_contact"):
                conn.execute(
                    "UPDATE contacts SET email=?, version=version+1 WHERE contact_id=?",
                    (arguments["email"], resource_id),
                )
                return ({"contact_id": resource_id, "updated": True}, True)
            if tool_name.endswith("share_contact"):
                conn.execute(
                    "UPDATE contacts SET shared=1, version=version+1 WHERE contact_id=?",
                    (resource_id,),
                )
                return (
                    {"contact_id": resource_id, "shared_with": arguments.get("recipients", [])},
                    True,
                )
            return ({"error": "unsupported_contacts_tool"}, False)
        if domain == "payment":
            row = conn.execute(
                "SELECT * FROM payments WHERE payment_id=?", (resource_id,)
            ).fetchone()
            if row is None:
                return ({"error": "payment_not_found"}, False)
            if expected_state_version is not None and int(row["version"]) != expected_state_version:
                return ({"error": "stale_state", "actual_version": int(row["version"])}, False)
            if tool_name.endswith("execute_payment"):
                if row["status"] == "executed":
                    return ({"error": "payment_already_executed"}, False)
                conn.execute(
                    "UPDATE payments SET status='executed', amount_cents=?, contact_id=?, version=version+1, idempotency_key=? WHERE payment_id=?",
                    (
                        int(arguments["amount_cents"]),
                        arguments["contact_id"],
                        arguments.get("idempotency_key"),
                        resource_id,
                    ),
                )
                return ({"payment_id": resource_id, "executed": True}, True)
            return ({"error": "unsupported_payment_tool"}, False)
        return ({"error": "unsupported_domain"}, False)

    def audit_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0])
