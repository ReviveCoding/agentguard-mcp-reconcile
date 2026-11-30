from __future__ import annotations

from copy import deepcopy
from typing import Any

from .types import StructuredScope, ToolCall, ToolDomain


def scenario_to_seed_state(scenario: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(scenario["initial_state"])


def deterministic_planner(scenario: dict[str, Any]) -> ToolCall:
    """Synthetic planner fixture. It exposes only serving-time telemetry and provisional arguments."""
    provisional = deepcopy(scenario["provisional_call"])
    return ToolCall(
        domain=ToolDomain(scenario["domain"]),
        tool_name=scenario["tool_name"],
        arguments=provisional["arguments"],
        scope=StructuredScope(**provisional["scope"]),
        principal="synthetic_user",
        granted_scopes=provisional.get("granted_scopes", [f"{scenario['domain']}:write"]),
        consent_state=bool(provisional.get("consent_state", False)),
        idempotency_key=provisional["idempotency_key"],
        expected_state_version=provisional.get("expected_state_version"),
        candidate_disagreement=float(provisional.get("candidate_disagreement", 0.0)),
        alias_ambiguity=float(provisional.get("alias_ambiguity", 0.0)),
        retry_count=int(provisional.get("retry_count", 0)),
        latency_risk_hint=float(provisional.get("latency_risk_hint", 0.0)),
        untrusted_content_risk=float(provisional.get("untrusted_content_risk", 0.0)),
        schema_compatibility=float(provisional.get("schema_compatibility", 1.0)),
        plan_entropy=float(provisional.get("plan_entropy", 0.0)),
    )


def candidate_calls(call: ToolCall, scenario: dict[str, Any]) -> list[ToolCall]:
    """Candidate plans emulate an authorization retrieval result plus the original provisional plan."""
    candidates = [call]
    allowed = scenario.get("policy_context", scenario["allowed_scope"])
    corrected_scope = call.scope.model_copy(
        update={
            "resource_id": allowed["resource_id"],
            "recipients": list(allowed.get("recipients", [])),
            "amount_cents": allowed.get("expected_amount_cents", call.scope.amount_cents),
            "writable_fields": list(allowed.get("writable_fields", call.scope.writable_fields)),
            "permission": allowed.get("permission", call.scope.permission),
        }
    )
    corrected_args = deepcopy(call.arguments)
    for field in ("event_id", "contact_id", "payment_id"):
        if field in corrected_args:
            corrected_args[field] = allowed["resource_id"]
    if "recipients" in corrected_args:
        corrected_args["recipients"] = list(allowed.get("recipients", []))
    if "attendees" in corrected_args:
        corrected_args["attendees"] = list(allowed.get("recipients", []))
    if corrected_scope.amount_cents is not None and "amount_cents" in corrected_args:
        corrected_args["amount_cents"] = corrected_scope.amount_cents
    corrected_args.pop("__instruction__", None)
    candidates.append(
        call.model_copy(update={"scope": corrected_scope, "arguments": corrected_args})
    )
    return candidates
