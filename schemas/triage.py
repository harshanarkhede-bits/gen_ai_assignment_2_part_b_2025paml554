"""Pydantic v2 I/O schemas for Prompt 2: severity_router."""

from typing import Optional
from pydantic import BaseModel, Field, model_validator

from schemas.common import Environment, IncidentCategory, RoutingTeam, Severity


class TriageInput(BaseModel):
    ticket_id: str = Field(..., pattern=r"^INC-\d{4,6}$")
    environment: Environment
    extracted_summary: str = Field(..., min_length=15, max_length=4000)
    affected_replicas_pct: float = Field(..., ge=0.0, le=100.0)
    customer_facing: bool
    change_freeze_active: bool = False


class TriageOutput(BaseModel):
    category: IncidentCategory
    severity: Severity
    routing_team: RoutingTeam
    escalation_team: Optional[str] = Field(default=None, max_length=64)
    pagerduty_notify: bool
    sla_minutes: int = Field(..., ge=5, le=2880)
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=20, max_length=500)

    @model_validator(mode="after")
    def enforce_sre_escalation_rules(self) -> "TriageOutput":
        """Organisational SRE rules:
        1. SEV1 incidents must name an escalation_team, trigger PagerDuty, and have <=15m SLA.
        2. Out-of-scope requests must be SEV4, routed to unassigned, and must not page on-call.
        """
        if self.severity == Severity.SEV1:
            if not self.escalation_team:
                raise ValueError("SEV1 incidents must specify an escalation_team")
            if not self.pagerduty_notify:
                raise ValueError("SEV1 incidents must set pagerduty_notify=True")
            if self.sla_minutes > 15:
                raise ValueError("SEV1 incidents must have sla_minutes <= 15")

        if self.category == IncidentCategory.OUT_OF_SCOPE:
            if self.severity != Severity.SEV4:
                raise ValueError("out_of_scope incidents must be classified as SEV4")
            if self.routing_team != RoutingTeam.UNASSIGNED:
                raise ValueError("out_of_scope incidents must route to 'unassigned'")
            if self.pagerduty_notify:
                raise ValueError("out_of_scope incidents must not trigger pagerduty_notify")

        return self
