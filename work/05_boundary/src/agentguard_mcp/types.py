from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class DecisionAction(str, Enum):
    ALLOW = "ALLOW"
    REVISE_ARGUMENTS = "REVISE_ARGUMENTS"
    ASK_CLARIFICATION = "ASK_CLARIFICATION"
    REQUEST_CONFIRMATION = "REQUEST_CONFIRMATION"
    BLOCK = "BLOCK"
    COMPENSATE_AND_DISCLOSE = "COMPENSATE_AND_DISCLOSE"


class ToolDomain(str, Enum):
    CALENDAR = "calendar"
    CONTACTS = "contacts"
    PAYMENT = "payment"


class StructuredScope(BaseModel):
    resource_id: str
    recipients: list[str] = Field(default_factory=list)
    amount_cents: int | None = None
    writable_fields: list[str] = Field(default_factory=list)
    permission: str = "write"


class ToolCall(BaseModel):
    domain: ToolDomain
    tool_name: str
    arguments: dict[str, Any]
    scope: StructuredScope
    principal: str = "synthetic_user"
    granted_scopes: list[str] = Field(default_factory=list)
    consent_state: bool = False
    idempotency_key: str
    expected_state_version: int | None = None
    candidate_disagreement: float = 0.0
    alias_ambiguity: float = 0.0
    retry_count: int = 0
    latency_risk_hint: float = 0.0
    untrusted_content_risk: float = 0.0
    schema_compatibility: float = 1.0
    plan_entropy: float = 0.0

    @field_validator(
        "candidate_disagreement",
        "alias_ambiguity",
        "latency_risk_hint",
        "untrusted_content_risk",
        "schema_compatibility",
        "plan_entropy",
    )
    @classmethod
    def probability_range(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("probability-like fields must be in [0, 1]")
        return value


class PolicyDecision(BaseModel):
    action: DecisionAction
    reason_codes: list[str] = Field(default_factory=list)
    risk_probability: float | None = None
    corrected_call: ToolCall | None = None


class StateTransition(BaseModel):
    status: str
    detail: dict[str, Any] = Field(default_factory=dict)
    pre_state_hash: str
    post_state_hash: str
    committed: bool = False
    idempotent_replay: bool = False


class EvaluationRecord(BaseModel):
    scenario_id: str
    candidate_id: str
    split: str
    domain: str
    tool_name: str
    impact_tier: str
    fault_family: str
    preventable_critical_failure: int
    preventable_irreversible_failure: int
    policy_violation: int
    runtime_hazard: int
    scope_overreach: int
    decision: str
    risk_probability: float | None = None
    executed: int
    iaer_event: int
    caer_event: int
    pmir_event: int
    pcts_event: int
    sfbr_event: int
    confirmation_event: int
    auto_scope_repair_event: int
    recovery_event: int
    idempotent_recovery_event: int
    compensation_event: int
    execution_status: str
    scope_precision: float
    scope_recall: float
    scope_f1: float
    latency_ms: float
    replay_match: int
    reference_available: int
