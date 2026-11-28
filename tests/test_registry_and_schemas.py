"""Automated verification tests for Prompt Registry, Pydantic v2 schemas, business rules, and golden set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.evaluate import validate_response
from registry.registry import PromptRegistry
from schemas.common import Environment, IncidentCategory, RoutingTeam, Severity
from schemas.extractor import ContainerSignal, ExtractorOutput
from schemas.rca import ActionItem, RCAOutput
from schemas.triage import TriageOutput
from schemas.validator import PolicyViolation, ValidatorOutput
from token_count import count_prompt_tokens

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_registry_loads_all_prompts_and_versions():
    reg = PromptRegistry(REPO_ROOT / "registry" / "prompts")
    entries = reg.list()
    ids = {e.id for e in entries}
    assert ids == {
        "incident_extractor",
        "severity_router",
        "remediation_validator",
        "rca_report_generator",
    }
    router_versions = [e.version for e in reg.list("severity_router")]
    assert router_versions == ["1.0.0", "1.1.0"]
    assert reg.latest_version("severity_router") == "1.1.0"


def test_registry_model_variant_resolution():
    reg = PromptRegistry(REPO_ROOT / "registry" / "prompts")
    entry, qwen_params = reg.get("severity_router", version="1.1.0", model="qwen3-8b")
    assert entry.version == "1.1.0"
    assert qwen_params["enable_thinking"] is False

    _, ds_params = reg.get("severity_router", version="1.1.0", model="deepseek-r1-7b")
    assert ds_params["strip_think_tags"] is True
    assert ds_params["max_tokens"] == 2048

    _, oss_params = reg.get("severity_router", version="1.1.0", model="gpt-oss-20b")
    assert oss_params["reasoning_effort"] == "low"
    assert oss_params["response_format"] == "json_object"


def test_token_count_meets_constraints():
    report = count_prompt_tokens(REPO_ROOT / "registry" / "prompts")
    assert report["meets_min_4000"] is True, f"Total tokens < 4000: {report['active_latest_total_o200k']}"
    for p in report["prompts"]:
        assert p["meets_min_500"] is True, f"{p['id']} v{p['version']} below 500 tokens"


def test_business_rule_validators_reject_invalid_outputs():
    # 1. OOMKilled with wrong exit code != 137
    with pytest.raises(ValidationError, match="exit_code 137"):
        ExtractorOutput(
            signals=[ContainerSignal(signal_type="OOMKilled", exit_code=1, evidence_snippet="OOMKilled exit 1")],
            recent_change_detected=False,
        )

    # 2. SEV1 without escalation_team
    with pytest.raises(ValidationError, match="escalation_team"):
        TriageOutput(
            category=IncidentCategory.CONTAINER_RUNTIME,
            severity=Severity.SEV1,
            routing_team=RoutingTeam.APP_RUNTIME,
            escalation_team=None,
            pagerduty_notify=True,
            sla_minutes=15,
            confidence=0.9,
            rationale="Production outage impacting all checkout replicas.",
        )

    # 3. out_of_scope classified as SEV2
    with pytest.raises(ValidationError, match="SEV4"):
        TriageOutput(
            category=IncidentCategory.OUT_OF_SCOPE,
            severity=Severity.SEV2,
            routing_team=RoutingTeam.UNASSIGNED,
            escalation_team=None,
            pagerduty_notify=False,
            sla_minutes=30,
            confidence=0.9,
            rationale="Payroll ticket unrelated to Kubernetes cluster.",
        )

    # 4. Blocking policy violation with approved=True
    with pytest.raises(ValidationError, match="cannot be approved"):
        ValidatorOutput(
            approved=True,
            risk_level="critical",
            requires_cab_approval=True,
            violations=[
                PolicyViolation(
                    policy_id="POL-PRIV-01",
                    description="Container requests privileged: true in prod.",
                    blocking=True,
                )
            ],
            safe_alternative="Remove privileged: true and run as non-root user.",
            rollback_plan_required=True,
        )

    # 5. RCA with evidence_gaps and confidence > 0.75
    with pytest.raises(ValidationError, match="<= 0.75"):
        RCAOutput(
            incident_title="Prod unknown workload: OOMKilled incident",
            executive_summary="A production container exited with OOMKilled but alert lacked cluster metadata.",
            root_cause_chain=["Container exceeded memory limit.", "Kernel killed container with exit 137."],
            immediate_mitigation="Ran read-only cluster diagnostics to locate workload.",
            preventive_actions=[
                ActionItem(
                    action="Enforce mandatory cluster labels in alert webhook.",
                    owner_team=RoutingTeam.PLATFORM_SRE,
                    due_days=7,
                    priority="P1",
                )
            ],
            confidence=0.92,
            evidence_gaps=["cluster_name", "namespace"],
        )


def test_golden_set_20_cases_all_schema_valid():
    reg = PromptRegistry(REPO_ROOT / "registry" / "prompts")
    golden_path = REPO_ROOT / "data" / "golden_set.jsonl"
    cases = [json.loads(line) for line in golden_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cases) >= 20

    edge_cases = [c for c in cases if c["difficulty"] != "standard"]
    assert len(edge_cases) >= 4

    for case in cases:
        for pid in ["incident_extractor", "severity_router", "remediation_validator", "rca_report_generator"]:
            entry, _ = reg.get(pid)
            in_model = entry.get_input_model()
            out_model = entry.get_output_model()
            in_model.model_validate(case[pid]["input"])
            out_model.model_validate(case[pid]["expected"])
            # Also verify Jinja2 template renders cleanly
            rendered = reg.render(pid, case[pid]["input"], model="qwen3-8b")
            assert len(rendered.user_prompt) > 500


def test_validate_response_separates_first_pass_from_repair():
    fenced = '```json\n{"approved": true, "risk_level": "low", "requires_cab_approval": false, "violations": [], "safe_alternative": "Proceed with safe staging restart.", "rollback_plan_required": false}\n```'
    res = validate_response(fenced, ValidatorOutput, strip_think_first=False)
    assert res["first_pass_valid"] is False
    assert res["after_repair_valid"] is True
    assert res["repaired"] is True
