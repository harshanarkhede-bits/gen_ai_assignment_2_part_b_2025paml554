"""Reproducible one-command evaluation harness for the Versioned Prompt Registry.

Usage examples:
  python eval/evaluate.py --model qwen3-8b --prompt-version latest
  python eval/evaluate.py --model gpt-oss-20b --prompt severity_router --prompt-version 1.0.0
  python eval/evaluate.py --all-models --prompt-version latest
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

# Ensure repo root is importable when executed as `python eval/evaluate.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import SCORERS, macro_f1, percentile
from registry.registry import PromptRegistry

PROMPT_ORDER = [
    "incident_extractor",
    "severity_router",
    "remediation_validator",
    "rca_report_generator",
]


def load_model_configs(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data["models"]


def resolve_endpoint(model_cfg: dict[str, Any], prefer_hosted: bool = False) -> dict[str, Any]:
    """Select active endpoint (primary or fallback_hosted) based on env vars / flags."""
    if prefer_hosted and "fallback_hosted" in model_cfg:
        merged = dict(model_cfg)
        merged.update(model_cfg["fallback_hosted"])
        return merged

    api_key = os.getenv(model_cfg["api_key_env"], model_cfg.get("api_key_default", ""))
    if not api_key and "fallback_hosted" in model_cfg:
        fb = model_cfg["fallback_hosted"]
        if os.getenv(fb["api_key_env"], ""):
            merged = dict(model_cfg)
            merged.update(fb)
            return merged
    return model_cfg


def strip_think_tags(text: str) -> tuple[str, bool]:
    """Remove <think>...</think> reasoning blocks emitted by DeepSeek-R1 / Qwen3 thinking models."""
    had_think = "<think>" in text or "</think>" in text
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Handle truncated unclosed <think> blocks
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()
    return cleaned, had_think


def extract_json_repair(text: str) -> str:
    """Bounded deterministic repair: strip think tags, code fences, and extract outermost JSON object."""
    cleaned, _ = strip_think_tags(text)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def validate_response(
    raw_text: str,
    output_model: type[BaseModel],
    strip_think_first: bool = False,
) -> dict[str, Any]:
    """Validate raw LLM output; report first-pass validity separately from after-repair validity."""
    # First pass: strict JSON parse + Pydantic validation (only stripping think tags if model variant specifies it)
    first_pass_text = raw_text.strip()
    had_think = "<think>" in first_pass_text or "</think>" in first_pass_text
    if strip_think_first:
        first_pass_text, had_think = strip_think_tags(first_pass_text)

    try:
        parsed = json.loads(first_pass_text)
        validated = output_model.model_validate(parsed)
        return {
            "first_pass_valid": True,
            "after_repair_valid": True,
            "repaired": False,
            "had_think_tags": had_think,
            "parsed": validated.model_dump(mode="json"),
            "error_category": None,
            "error_detail": None,
        }
    except (json.JSONDecodeError, ValidationError) as first_err:
        first_err_msg = f"{type(first_err).__name__}: {str(first_err)[:240]}"

    # Bounded deterministic repair pass (extract fenced/embedded JSON)
    repaired_text = extract_json_repair(raw_text)
    try:
        parsed = json.loads(repaired_text)
        validated = output_model.model_validate(parsed)
        return {
            "first_pass_valid": False,
            "after_repair_valid": True,
            "repaired": True,
            "had_think_tags": had_think,
            "parsed": validated.model_dump(mode="json"),
            "error_category": "formatting_repaired",
            "error_detail": first_err_msg,
        }
    except json.JSONDecodeError as je:
        err_cat = "reasoning_tag_leakage" if had_think else "json_parse_error"
        return {
            "first_pass_valid": False,
            "after_repair_valid": False,
            "repaired": False,
            "had_think_tags": had_think,
            "parsed": None,
            "error_category": err_cat,
            "error_detail": f"JSONDecodeError: {str(je)[:240]}",
        }
    except ValidationError as ve:
        return {
            "first_pass_valid": False,
            "after_repair_valid": False,
            "repaired": False,
            "had_think_tags": had_think,
            "parsed": None,
            "error_category": "schema_or_business_rule_violation",
            "error_detail": f"ValidationError: {str(ve)[:280]}",
        }


def call_model(
    client: OpenAI,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    params: dict[str, Any],
) -> tuple[str, int, int, float]:
    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": params.get("temperature", 0.0),
        "max_tokens": params.get("max_tokens", 1024),
    }
    if "seed" in params:
        kwargs["seed"] = params["seed"]
    if params.get("response_format") == "json_object":
        kwargs["response_format"] = {"type": "json_object"}
    if "reasoning_effort" in params:
        kwargs["extra_body"] = {"reasoning_effort": params["reasoning_effort"]}

    t0 = time.perf_counter()
    last_err: Optional[Exception] = None
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(**kwargs)
            break
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if "429" in msg or "rate" in msg or "too many requests" in msg:
                wait_s = 6.0 * (attempt + 1)
                print(f"    [rate-limit] retrying in {wait_s:.0f}s (attempt {attempt + 1}/5)...")
                time.sleep(wait_s)
                continue
            raise
    else:
        raise last_err  # type: ignore[misc]
    latency_s = round(time.perf_counter() - t0, 3)

    content = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    return content, in_tok, out_tok, latency_s


def evaluate_model(
    model_key: str,
    model_cfg: dict[str, Any],
    registry: PromptRegistry,
    cases: list[dict[str, Any]],
    prompts_to_run: list[str],
    prompt_version: str,
    results_dir: Path,
    resume: bool = False,
) -> list[dict[str, Any]]:
    api_key = os.getenv(model_cfg["api_key_env"], model_cfg.get("api_key_default", ""))
    if not api_key:
        raise RuntimeError(
            f"Missing API key for {model_key} ({model_cfg['provider']}). "
            f"Set environment variable {model_cfg['api_key_env']}."
        )

    client = OpenAI(base_url=model_cfg["base_url"], api_key=api_key, timeout=1200.0)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for prompt_id in prompts_to_run:
        target_ver = (
            registry.latest_version(prompt_id) if prompt_version == "latest" else prompt_version
        )
        log_path = results_dir / f"{model_key}__{prompt_id}_v{target_ver}.jsonl"
        scorer = SCORERS[prompt_id]

        existing_by_id: dict[str, dict[str, Any]] = {}
        if resume and log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("error_category") != "api_error":
                        existing_by_id[item["case_id"]] = item

        case_records: list[dict[str, Any]] = []
        latencies: list[float] = []
        in_tokens: list[int] = []
        out_tokens: list[int] = []
        y_true_cat: list[str] = []
        y_pred_cat: list[str] = []
        y_true_sev: list[str] = []
        y_pred_sev: list[str] = []

        print(f"\n=== Evaluating model={model_key} ({model_cfg['model_id']}) | prompt={prompt_id} v{target_ver} ({len(cases)} cases, cached={len(existing_by_id)}) ===")
        with log_path.open("w", encoding="utf-8") as log_fh:
            for idx, case in enumerate(cases, 1):
                case_id = case["case_id"]
                difficulty = case["difficulty"]
                payload = case[prompt_id]["input"]
                gold = case[prompt_id]["expected"]

                if case_id in existing_by_id:
                    rec = existing_by_id[case_id]
                    lat = float(rec.get("latency_s", 0.0))
                    in_t = int(rec.get("input_tokens", 0))
                    out_t = int(rec.get("output_tokens", 0))
                    scores = rec["scores"]
                    parsed = rec.get("parsed_output")
                    case_records.append(rec)
                    latencies.append(lat)
                    in_tokens.append(in_t)
                    out_tokens.append(out_t)
                    if prompt_id == "severity_router":
                        y_true_cat.append(gold["category"])
                        y_pred_cat.append(parsed["category"] if parsed else "__invalid__")
                        y_true_sev.append(gold["severity"])
                        y_pred_sev.append(parsed["severity"] if parsed else "__invalid__")
                    log_fh.write(json.dumps(rec) + "\n")
                    log_fh.flush()
                    print(f"  [{idx:02d}/{len(cases)}] {case_id} ({difficulty:<25}) CACHED score={scores['primary_score']:.2f}")
                    continue

                rendered = registry.render(prompt_id, payload, version=target_ver, model=model_key)
                strip_think = bool(rendered.params.get("strip_think_tags", False))

                try:
                    raw_out, in_t, out_t, lat = call_model(
                        client=client,
                        model_id=model_cfg["model_id"],
                        system_prompt=rendered.system_prompt,
                        user_prompt=rendered.user_prompt,
                        params=rendered.params,
                    )
                    val = validate_response(raw_out, rendered.output_model, strip_think_first=strip_think)
                except Exception as exc:
                    raw_out, in_t, out_t, lat = "", 0, 0, 0.0
                    val = {
                        "first_pass_valid": False,
                        "after_repair_valid": False,
                        "repaired": False,
                        "had_think_tags": False,
                        "parsed": None,
                        "error_category": "api_error",
                        "error_detail": f"{type(exc).__name__}: {str(exc)[:240]}",
                    }

                scores = scorer(val["parsed"], gold)
                latencies.append(lat)
                in_tokens.append(in_t)
                out_tokens.append(out_t)

                if prompt_id == "severity_router":
                    y_true_cat.append(gold["category"])
                    y_pred_cat.append(val["parsed"]["category"] if val["parsed"] else "__invalid__")
                    y_true_sev.append(gold["severity"])
                    y_pred_sev.append(val["parsed"]["severity"] if val["parsed"] else "__invalid__")

                rec = {
                    "case_id": case_id,
                    "difficulty": difficulty,
                    "model": model_key,
                    "model_id": model_cfg["model_id"],
                    "provider": model_cfg["provider"],
                    "prompt_id": prompt_id,
                    "prompt_version": target_ver,
                    "first_pass_valid": val["first_pass_valid"],
                    "after_repair_valid": val["after_repair_valid"],
                    "had_think_tags": val["had_think_tags"],
                    "error_category": val["error_category"],
                    "error_detail": val["error_detail"],
                    "scores": scores,
                    "latency_s": lat,
                    "input_tokens": in_t,
                    "output_tokens": out_t,
                    "parsed_output": val["parsed"],
                    "raw_output_preview": raw_out[:400],
                }
                case_records.append(rec)
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
                status = "OK" if val["first_pass_valid"] else ("REP" if val["after_repair_valid"] else "FAIL")
                print(
                    f"  [{idx:02d}/{len(cases)}] {case_id} ({difficulty:<25}) "
                    f"schema={status:<4} score={scores['primary_score']:.2f} lat={lat:.2f}s"
                )

        n = len(case_records)
        fp_rate = round(100.0 * sum(r["first_pass_valid"] for r in case_records) / n, 1)
        ar_rate = round(100.0 * sum(r["after_repair_valid"] for r in case_records) / n, 1)
        avg_score = round(sum(r["scores"]["primary_score"] for r in case_records) / n, 4)
        avg_in = round(sum(in_tokens) / n, 1)
        avg_out = round(sum(out_tokens) / n, 1)
        total_cost = (
            (sum(in_tokens) / 1_000_000.0) * model_cfg.get("cost_per_1m_input_usd", 0.0)
            + (sum(out_tokens) / 1_000_000.0) * model_cfg.get("cost_per_1m_output_usd", 0.0)
        )

        row = {
            "prompt_id": prompt_id,
            "prompt_version": target_ver,
            "model": model_key,
            "provider": model_cfg["provider"],
            "n_cases": n,
            "schema_valid_1st_pass_pct": fp_rate,
            "schema_valid_after_repair_pct": ar_rate,
            "primary_metric": avg_score,
            "macro_f1_category": macro_f1(y_true_cat, y_pred_cat) if prompt_id == "severity_router" else "",
            "macro_f1_severity": macro_f1(y_true_sev, y_pred_sev) if prompt_id == "severity_router" else "",
            "p50_latency_s": percentile(latencies, 50),
            "p95_latency_s": percentile(latencies, 95),
            "avg_input_tokens": avg_in,
            "avg_output_tokens": avg_out,
            "est_cost_usd": round(total_cost, 6),
        }
        summary_rows.append(row)

    summary_csv = results_dir / f"summary_{model_key}.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved summary -> {summary_csv}")
    return summary_rows


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Evaluate versioned prompts on the AKS/Docker golden set.")
    parser.add_argument("--model", type=str, help="Model key from models/config.yaml (e.g., qwen3-8b, deepseek-r1-7b, gpt-oss-20b)")
    parser.add_argument("--all-models", action="store_true", help="Evaluate all 3 configured open-weight models")
    parser.add_argument("--prompt", type=str, default="all", help="Prompt ID or 'all'")
    parser.add_argument("--prompt-version", type=str, default="latest", help="Semver (e.g. 1.0.0) or 'latest'")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of golden-set cases (0 = all)")
    parser.add_argument("--prefer-hosted", action="store_true", help="Use fallback_hosted endpoints from models/config.yaml")
    parser.add_argument("--resume", action="store_true", help="Reuse already-completed cases from existing JSONL logs")
    parser.add_argument("--golden-set", type=str, default="data/golden_set.jsonl")
    parser.add_argument("--results-dir", type=str, default="eval/results")
    args = parser.parse_args()

    if not args.model and not args.all_models:
        parser.error("Specify either --model <name> or --all-models")

    configs = load_model_configs(REPO_ROOT / "models" / "config.yaml")
    model_keys = list(configs.keys()) if args.all_models else [args.model]
    for mk in model_keys:
        if mk not in configs:
            parser.error(f"Unknown model {mk!r}. Choose from: {list(configs.keys())}")

    registry = PromptRegistry(REPO_ROOT / "registry" / "prompts")
    prompts_to_run = PROMPT_ORDER if args.prompt == "all" else [args.prompt]

    cases: list[dict[str, Any]] = []
    with (REPO_ROOT / args.golden_set).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cases.append(json.loads(line))
    if args.limit > 0:
        cases = cases[: args.limit]

    all_rows: list[dict[str, Any]] = []
    results_dir = REPO_ROOT / args.results_dir
    for mk in model_keys:
        resolved_cfg = resolve_endpoint(configs[mk], prefer_hosted=args.prefer_hosted)
        rows = evaluate_model(
            model_key=mk,
            model_cfg=resolved_cfg,
            registry=registry,
            cases=cases,
            prompts_to_run=prompts_to_run,
            prompt_version=args.prompt_version,
            results_dir=results_dir,
            resume=args.resume,
        )
        all_rows.extend(rows)

    if len(model_keys) > 1:
        combined_csv = results_dir / "summary_all_models.csv"
        with combined_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSaved combined comparison -> {combined_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
