"""File-backed Versioned Prompt Registry with Pydantic schema binding and model variants."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Type

import yaml
from jinja2 import StrictUndefined, Template
from pydantic import BaseModel


def _parse_semver(version: str) -> tuple[int, int, int]:
    parts = version.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid semver string: {version!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def resolve_schema(dotted_path: str) -> Type[BaseModel]:
    """Resolve a dotted Python path (e.g., 'schemas.triage.TriageOutput') to a Pydantic model."""
    module_name, _, class_name = dotted_path.rpartition(".")
    if not module_name:
        raise ValueError(f"Invalid schema path: {dotted_path!r}")
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    if not isinstance(cls, type) or not issubclass(cls, BaseModel):
        raise TypeError(f"{dotted_path} is not a Pydantic BaseModel subclass")
    return cls


REQUIRED_FIELDS = {
    "id",
    "version",
    "owner",
    "description",
    "task_type",
    "input_schema",
    "output_schema",
    "template",
    "model_variants",
    "default_params",
    "changelog",
    "created_at",
}


@dataclass
class PromptEntry:
    id: str
    version: str
    owner: str
    description: str
    task_type: str
    input_schema: str
    output_schema: str
    template: str
    model_variants: dict[str, dict[str, Any]]
    default_params: dict[str, Any]
    changelog: list[str]
    created_at: str
    system_policy: str = ""
    business_rules: str = ""
    few_shots: list[dict[str, str]] = field(default_factory=list)
    source_path: Optional[Path] = None

    def get_input_model(self) -> Type[BaseModel]:
        return resolve_schema(self.input_schema)

    def get_output_model(self) -> Type[BaseModel]:
        return resolve_schema(self.output_schema)

    def resolve_params(self, model: Optional[str] = None) -> dict[str, Any]:
        params = dict(self.default_params)
        if model and model in self.model_variants:
            params.update(self.model_variants[model])
        return params


@dataclass
class RenderedPrompt:
    prompt_id: str
    version: str
    model: Optional[str]
    system_prompt: str
    user_prompt: str
    params: dict[str, Any]
    output_model: Type[BaseModel]


class PromptRegistry:
    """Loads versioned YAML prompt definitions and renders them with strict schema validation."""

    def __init__(self, prompts_dir: str | Path = "registry/prompts") -> None:
        self.prompts_dir = Path(prompts_dir)
        self._entries: dict[str, dict[str, PromptEntry]] = {}
        self.load()

    def load(self) -> None:
        self._entries.clear()
        if not self.prompts_dir.exists():
            raise FileNotFoundError(f"Prompts directory not found: {self.prompts_dir}")

        for yaml_path in sorted(self.prompts_dir.glob("*.yaml")):
            with yaml_path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh)
            missing = REQUIRED_FIELDS - set(raw.keys())
            if missing:
                raise ValueError(f"{yaml_path.name} is missing required metadata fields: {sorted(missing)}")
            _parse_semver(str(raw["version"]))

            entry = PromptEntry(
                id=str(raw["id"]),
                version=str(raw["version"]),
                owner=str(raw["owner"]),
                description=str(raw["description"]),
                task_type=str(raw["task_type"]),
                input_schema=str(raw["input_schema"]),
                output_schema=str(raw["output_schema"]),
                template=str(raw["template"]),
                model_variants=dict(raw.get("model_variants") or {}),
                default_params=dict(raw.get("default_params") or {}),
                changelog=list(raw.get("changelog") or []),
                created_at=str(raw["created_at"]),
                system_policy=str(raw.get("system_policy") or ""),
                business_rules=str(raw.get("business_rules") or ""),
                few_shots=list(raw.get("few_shots") or []),
                source_path=yaml_path,
            )
            self._entries.setdefault(entry.id, {})[entry.version] = entry

    def list(self, prompt_id: Optional[str] = None) -> list[PromptEntry]:
        entries: list[PromptEntry] = []
        ids = [prompt_id] if prompt_id else sorted(self._entries.keys())
        for pid in ids:
            versions = self._entries.get(pid, {})
            for ver in sorted(versions.keys(), key=_parse_semver):
                entries.append(versions[ver])
        return entries

    def latest_version(self, prompt_id: str) -> str:
        if prompt_id not in self._entries:
            raise KeyError(f"Unknown prompt_id: {prompt_id!r}")
        return max(self._entries[prompt_id].keys(), key=_parse_semver)

    def get(
        self,
        prompt_id: str,
        version: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[PromptEntry, dict[str, Any]]:
        if prompt_id not in self._entries:
            raise KeyError(f"Unknown prompt_id: {prompt_id!r}")
        target_ver = self.latest_version(prompt_id) if (not version or version == "latest") else version
        if target_ver not in self._entries[prompt_id]:
            available = sorted(self._entries[prompt_id].keys(), key=_parse_semver)
            raise KeyError(
                f"Version {target_ver!r} not found for {prompt_id!r}. Available: {available}"
            )
        entry = self._entries[prompt_id][target_ver]
        return entry, entry.resolve_params(model)

    def render(
        self,
        prompt_id: str,
        input_data: dict[str, Any] | BaseModel,
        version: Optional[str] = None,
        model: Optional[str] = None,
    ) -> RenderedPrompt:
        entry, params = self.get(prompt_id, version=version, model=model)
        input_model = entry.get_input_model()
        output_model = entry.get_output_model()

        validated_input = (
            input_data if isinstance(input_data, input_model) else input_model.model_validate(input_data)
        )
        output_json_schema = json.dumps(output_model.model_json_schema(), indent=2)

        context = {
            "system_policy": entry.system_policy,
            "business_rules": entry.business_rules,
            "few_shots": entry.few_shots,
            "output_json_schema": output_json_schema,
            **validated_input.model_dump(mode="json"),
        }
        rendered_user = Template(entry.template, undefined=StrictUndefined).render(**context)

        system_prompt = entry.system_policy.strip()
        if params.get("enable_thinking") is False:
            # Qwen3 supports /no_think directive to suppress verbose chain-of-thought for strict JSON
            system_prompt = f"{system_prompt}\n\n/no_think"

        return RenderedPrompt(
            prompt_id=entry.id,
            version=entry.version,
            model=model,
            system_prompt=system_prompt,
            user_prompt=rendered_user.strip(),
            params=params,
            output_model=output_model,
        )
