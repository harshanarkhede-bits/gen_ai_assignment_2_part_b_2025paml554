"""Pydantic v2 I/O schemas for Prompt 4: rca_report_generator."""

from typing import Literal
from pydantic import BaseModel, Field, model_validator

from schemas.common import Environment, IncidentCategory, RoutingTeam, Severity


class RCAInput(BaseModel):
    ticket_id: str = Field(..., pattern=r"^INC-\d{4,6}$")
    environment: Environment
    severity: Severity
    category: IncidentCategory
    extracted_facts: str = Field(..., min_length=20, max_length=4000)
    validated_remediation: str = Field(..., min_length=15, max_length=2000)
    missing_evidence_flags: list[str] = Field(default_factory=list)


class ActionItem(BaseModel):
    action: str = Field(..., min_length=10, max_length=250)
    owner_team: RoutingTeam
    due_days: int = Field(..., ge=1, le=90)
    priority: Literal["P0", "P1", "P2"]


class RCAOutput(BaseModel):
    incident_title: str = Field(..., min_length=10, max_length=140)
    executive_summary: str = Field(..., min_length=30, max_length=650)
    root_cause_chain: list[str] = Field(..., min_length=2, max_length=5)
    immediate_mitigation: str = Field(..., min_length=15, max_length=450)
    preventive_actions: list[ActionItem] = Field(..., min_length=1, max_length=5)
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence_gaps: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_uncertainty_calibration(self) -> "RCAOutput":
        """Organisational RCA rule: if evidence gaps exist, confidence must be capped at 0.75."""
        if self.evidence_gaps and self.confidence > 0.75:
            raise ValueError(
                f"RCA confidence must be <= 0.75 when evidence_gaps are present (got {self.confidence})"
            )
        return self
