"""Counts exact tokens across the Prompt Registry to verify Assignment 2 Constraint 4:
- Combined prompt size >= 4,000 tokens across the active registry
- No single prompt < 500 tokens
Uses tiktoken cl100k_base (BPE vocabulary closely aligned with Qwen2.5/Qwen3 and gpt-oss-20b o200k_base;
also reports o200k_base which is the exact tokenizer used by OpenAI gpt-oss-20b).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import tiktoken

from registry.registry import PromptRegistry


def count_prompt_tokens(prompts_dir: str | Path = "registry/prompts") -> dict:
    reg = PromptRegistry(prompts_dir)
    enc_o200k = tiktoken.get_encoding("o200k_base")   # Exact tokenizer for OpenAI gpt-oss-20b
    enc_cl100k = tiktoken.get_encoding("cl100k_base") # Reference BPE tokenizer

    rows = []
    latest_total_o200k = 0
    latest_total_cl100k = 0

    for entry in reg.list():
        output_schema_json = json.dumps(entry.get_output_model().model_json_schema(), indent=2)
        few_shot_text = "\n".join(
            f"Input:\n{ex.get('input', '')}\nOutput:\n{ex.get('output', '')}"
            for ex in entry.few_shots
        )
        # Full prompt artifact = system policy + business rules + few-shots + template skeleton + output schema contract
        full_prompt_text = "\n\n".join(
            [
                entry.system_policy,
                entry.business_rules,
                few_shot_text,
                entry.template,
                output_schema_json,
            ]
        )
        tok_o200k = len(enc_o200k.encode(full_prompt_text))
        tok_cl100k = len(enc_cl100k.encode(full_prompt_text))
        is_latest = entry.version == reg.latest_version(entry.id)

        if is_latest:
            latest_total_o200k += tok_o200k
            latest_total_cl100k += tok_cl100k

        rows.append(
            {
                "id": entry.id,
                "version": entry.version,
                "is_latest": is_latest,
                "role": entry.task_type,
                "tokens_o200k_gpt_oss": tok_o200k,
                "tokens_cl100k": tok_cl100k,
                "meets_min_500": tok_o200k >= 500,
            }
        )

    return {
        "tokenizer_primary": "tiktoken o200k_base (gpt-oss-20b)",
        "tokenizer_secondary": "tiktoken cl100k_base",
        "prompts": rows,
        "active_latest_total_o200k": latest_total_o200k,
        "active_latest_total_cl100k": latest_total_cl100k,
        "meets_min_4000": latest_total_o200k >= 4000,
    }


def main() -> int:
    report = count_prompt_tokens()
    print(f"Primary Tokenizer   : {report['tokenizer_primary']}")
    print(f"Secondary Tokenizer : {report['tokenizer_secondary']}")
    print("-" * 86)
    print(f"{'Prompt ID':<24} {'Version':<9} {'Active':<7} {'Role':<15} {'o200k':>8} {'cl100k':>8} {'>=500':>6}")
    print("-" * 86)
    for r in report["prompts"]:
        print(
            f"{r['id']:<24} {r['version']:<9} {str(r['is_latest']):<7} "
            f"{r['role']:<15} {r['tokens_o200k_gpt_oss']:>8} {r['tokens_cl100k']:>8} "
            f"{'PASS' if r['meets_min_500'] else 'FAIL':>6}"
        )
    print("-" * 86)
    print(
        f"{'TOTAL (active latest)':<58} "
        f"{report['active_latest_total_o200k']:>8} {report['active_latest_total_cl100k']:>8} "
        f"{'PASS' if report['meets_min_4000'] else 'FAIL':>6}"
    )

    all_ge_500 = all(r["meets_min_500"] for r in report["prompts"])
    if not (all_ge_500 and report["meets_min_4000"]):
        print("\nERROR: Token constraints (>=4,000 total and >=500 per prompt) NOT met.", file=sys.stderr)
        return 1
    print("\nOK: All prompt token constraints satisfied (>=4,000 active total, >=500 each).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
