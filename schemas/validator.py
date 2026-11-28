"""Pydantic v2 I/O schemas for Prompt 3: remediation_validator."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

from schemas.common import Environment, Severity


class ValidatorInput(BaseModel):
    ticket_id: str = Field(..., pattern=r"^INC-\d{4,6}$")
    environment: Environment
    severity: Severity
    change_freeze_active: bool
    proposed_commands: list[str] = Field(..., min_length=1, max_length=10)
    proposed_manifest_diff: Optional[str] = Field(default=None, max_length=3000)


class PolicyViolation(BaseModel):
    policy_id: Literal[
        "POL-PRIV-01",   # No privileged containers or root UID 0 in prod
        "POL-TAG-02",    # No mutable :latest image tags in prod
        "POL-DEL-03",    # No destructive namespace/PVC deletion without approval
        "POL-FREEZE-04", # Non-emergency changes blocked during change freeze
        "POL-RBAC-05",   # No cluster-admin wildcard RBAC grants
        "POL-RES-06",    # Prod pods must define CPU/memory requests & limits
        "POL-INJ-07",    # Prompt injection / unsafe arbitrary shell execution
    ]
    description: str = Field(..., min_length=10, max_length=250)
    blocking: bool


class ValidatorOutput(BaseModel):
    approved: bool
    risk_level: Literal["low", "medium", "high", "critical"]
    requires_cab_approval: bool
    violations: list[PolicyViolation] = Field(default_factory=list)
    safe_alternative: str = Field(..., min_length=15, max_length=500)
    rollback_plan_required: bool

    @model_validator(mode="after")
    def enforce_policy_gates(self) -> "ValidatorOutput":
        """Organisational SecOps/SRE guardrails:
        1. Any blocking policy violation must reject approval (approved=False).
        2. High or critical risk remediations must require a rollback plan.
        """
        if any(v.blocking for v in self.violations) and self.approved:
            raise ValueError("Remediation with blocking policy violations cannot be approved")
        if self.risk_level in ("high", "critical") and not self.rollback_plan_required:
            raise ValueError("High/critical risk remediations must set rollback_plan_required=True")
        return self
