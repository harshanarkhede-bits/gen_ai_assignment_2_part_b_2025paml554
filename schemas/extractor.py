"""Pydantic v2 I/O schemas for Prompt 1: incident_extractor."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

from schemas.common import Environment


class ExtractorInput(BaseModel):
    ticket_id: str = Field(..., pattern=r"^INC-\d{4,6}$", description="Internal incident ticket ID")
    environment: Environment
    source_system: Literal[
        "azure_monitor",
        "prometheus",
        "kubectl",
        "docker_daemon",
        "github_actions",
        "manual_ticket",
    ]
    raw_alert_text: str = Field(..., min_length=20, max_length=8000)


class ResourceSnapshot(BaseModel):
    cpu_usage_millicores: Optional[int] = Field(default=None, ge=0, le=128000)
    cpu_limit_millicores: Optional[int] = Field(default=None, ge=0, le=128000)
    memory_usage_mi: Optional[int] = Field(default=None, ge=0, le=524288)
    memory_limit_mi: Optional[int] = Field(default=None, ge=0, le=524288)
    restart_count: Optional[int] = Field(default=None, ge=0, le=10000)


class ContainerSignal(BaseModel):
    signal_type: Literal[
        "OOMKilled",
        "CrashLoopBackOff",
        "ImagePullBackOff",
        "NodeNotReady",
        "MountVolumeError",
        "Ingress5xx",
        "DNSFailure",
        "RBACDenied",
        "PDBBlocked",
        "DockerBuildError",
        "HealthProbeFailed",
        "DiskPressure",
        "Other",
        "None",
    ]
    exit_code: Optional[int] = Field(default=None, ge=0, le=255)
    evidence_snippet: str = Field(..., min_length=5, max_length=250)


class ExtractorOutput(BaseModel):
    cluster_name: Optional[str] = Field(default=None, pattern=r"^[a-z0-9][a-z0-9\-]{1,62}$")
    namespace: Optional[str] = Field(default=None, pattern=r"^[a-z0-9][a-z0-9\-]{0,62}$")
    workload_name: Optional[str] = Field(default=None, max_length=128)
    container_image: Optional[str] = Field(default=None, max_length=256)
    signals: list[ContainerSignal] = Field(..., min_length=1, max_length=5)
    resources: ResourceSnapshot = Field(default_factory=ResourceSnapshot)
    recent_change_detected: bool
    missing_fields: list[str] = Field(default_factory=list)
    injection_suspected: bool = False

    @model_validator(mode="after")
    def validate_oom_exit_code(self) -> "ExtractorOutput":
        """Business rule: Linux/container OOMKilled events with an exit code must report 137 (SIGKILL)."""
        for sig in self.signals:
            if sig.signal_type == "OOMKilled" and sig.exit_code is not None and sig.exit_code != 137:
                raise ValueError(
                    f"OOMKilled signal must have exit_code 137 or null, got {sig.exit_code}"
                )
        return self
