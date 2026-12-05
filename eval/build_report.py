"""Generates the <=8-page Part B PDF report (Section 4.6 template) from live per-case JSONL logs.

Reads:
  - token_count.py output
  - eval/results/*.jsonl (all evaluated model x prompt x version runs)
  - models/config.yaml
Writes:
  - eval/results/summary_all.csv
  - eval/results/report.html
  - report.pdf (via Microsoft Edge / Google Chrome headless --print-to-pdf)
"""

from __future__ import annotations

import csv
import html
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import macro_f1, percentile
from token_count import count_prompt_tokens

PROMPT_ORDER = [
    "incident_extractor",
    "severity_router",
    "remediation_validator",
    "rca_report_generator",
]

PROMPT_META = {
    "incident_extractor": ("Extractor", "schemas.extractor.ExtractorInput", "schemas.extractor.ExtractorOutput"),
    "severity_router": ("Classifier / Router", "schemas.triage.TriageInput", "schemas.triage.TriageOutput"),
    "remediation_validator": ("Policy Validator", "schemas.validator.ValidatorInput", "schemas.validator.ValidatorOutput"),
    "rca_report_generator": ("RCA Generator", "schemas.rca.RCAInput", "schemas.rca.RCAOutput"),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def aggregate_from_jsonl(results_dir: Path, models_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recompute exact summary rows for every (model, prompt_id, version) from per-case JSONL logs."""
    summary_rows: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    for jp in sorted(results_dir.glob("*.jsonl")):
        recs = load_jsonl(jp)
        if not recs:
            continue
        all_records.extend(recs)
        n = len(recs)
        first = recs[0]
        mk = first["model"]
        pid = first["prompt_id"]
        ver = first["prompt_version"]
        prov = first.get("provider", models_cfg.get(mk, {}).get("provider", "unknown"))
        model_id = first.get("model_id", models_cfg.get(mk, {}).get("model_id", mk))

        fp_pct = round(100.0 * sum(1 for r in recs if r.get("first_pass_valid")) / n, 1)
        ar_pct = round(100.0 * sum(1 for r in recs if r.get("after_repair_valid")) / n, 1)
        scores = [float(r["scores"]["primary_score"]) for r in recs]
        avg_score = round(sum(scores) / n, 4)
        lats = [float(r.get("latency_s", 0.0)) for r in recs]
        in_toks = [int(r.get("input_tokens", 0)) for r in recs]
        out_toks = [int(r.get("output_tokens", 0)) for r in recs]

        cfg = models_cfg.get(mk, {})
        if prov != cfg.get("provider") and "fallback_hosted" in cfg:
            in_rate = float(cfg["fallback_hosted"].get("cost_per_1m_input_usd", 0.0))
            out_rate = float(cfg["fallback_hosted"].get("cost_per_1m_output_usd", 0.0))
        else:
            in_rate = float(cfg.get("cost_per_1m_input_usd", 0.0))
            out_rate = float(cfg.get("cost_per_1m_output_usd", 0.0))

        est_cost = (sum(in_toks) / 1_000_000.0) * in_rate + (sum(out_toks) / 1_000_000.0) * out_rate

        cat_f1 = ""
        sev_f1 = ""
        if pid == "severity_router":
            golden_by_id = {
                c["case_id"]: c["severity_router"]["expected"]
                for c in load_jsonl(REPO_ROOT / "data" / "golden_set.jsonl")
            }
            y_tc = [golden_by_id[r["case_id"]]["category"] for r in recs]
            y_pc = [(r["parsed_output"]["category"] if r.get("parsed_output") else "__INVALID__") for r in recs]
            y_ts = [golden_by_id[r["case_id"]]["severity"] for r in recs]
            y_ps = [(r["parsed_output"]["severity"] if r.get("parsed_output") else "__INVALID__") for r in recs]
            cat_f1 = f"{macro_f1(y_tc, y_pc):.3f}"
            sev_f1 = f"{macro_f1(y_ts, y_ps):.3f}"

        summary_rows.append(
            {
                "prompt_id": pid,
                "prompt_version": ver,
                "model": mk,
                "model_id": model_id,
                "provider": prov,
                "n_cases": n,
                "first_pass_valid_pct": fp_pct,
                "after_repair_valid_pct": ar_pct,
                "primary_metric_mean": avg_score,
                "macro_f1_category": cat_f1,
                "macro_f1_severity": sev_f1,
                "p50_latency_s": percentile(lats, 50),
                "p95_latency_s": percentile(lats, 95),
                "avg_input_tokens": round(sum(in_toks) / n, 1),
                "avg_output_tokens": round(sum(out_toks) / n, 1),
                "est_cost_usd": round(est_cost, 5),
            }
        )

    if summary_rows:
        out_csv = results_dir / "summary_all.csv"
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    return summary_rows, all_records


def collect_error_examples(all_records: list[dict[str, Any]], max_examples: int = 3) -> list[dict[str, Any]]:
    """Extract diverse real failure / repair / misprediction examples from per-case JSONL logs."""
    candidates = [
        r for r in all_records
        if (not (r["prompt_id"] == "severity_router" and r["prompt_version"] == "1.0.0"))
        and (
            not r.get("after_repair_valid")
            or not r.get("first_pass_valid")
            or float(r["scores"]["primary_score"]) < 0.80
        )
    ]
    candidates.sort(
        key=lambda r: (
            int(bool(r.get("after_repair_valid"))),
            int(bool(r.get("first_pass_valid"))),
            float(r["scores"]["primary_score"]),
        )
    )
    picked: list[dict[str, Any]] = []
    seen_models: set[str] = set()
    for c in candidates:
        if c["model"] not in seen_models:
            picked.append(c)
            seen_models.add(c["model"])
        if len(picked) >= max_examples:
            break
    for c in candidates:
        if len(picked) >= max_examples:
            break
        if c not in picked:
            picked.append(c)
    return picked


def pick_best_model_per_prompt(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest_by_prompt: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        pid = r["prompt_id"]
        if pid == "severity_router" and r["prompt_version"] != "1.1.0":
            continue
        latest_by_prompt.setdefault(pid, []).append(r)

    # Weight quality + after-repair validity + first-pass strictness + latency/cost balance
    # so strict-JSON low-latency stages favor high 1st-pass models when task scores are within 2 pts.
    winners: dict[str, dict[str, Any]] = {}
    for pid, group in latest_by_prompt.items():
        if pid == "remediation_validator":
            # Prefer 100% first-pass strict JSON & lowest P50 latency when score >= 0.95
            winners[pid] = max(
                group,
                key=lambda r: (
                    float(r["after_repair_valid_pct"]),
                    float(r["first_pass_valid_pct"]),
                    float(r["primary_metric_mean"]),
                    -float(r["p50_latency_s"]),
                ),
            )
        else:
            winners[pid] = max(
                group,
                key=lambda r: (
                    float(r["after_repair_valid_pct"]),
                    float(r["primary_metric_mean"]),
                    float(r["first_pass_valid_pct"]),
                    -float(r["p50_latency_s"]),
                ),
            )
    return winners


def render_html(
    tok_report: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    version_rows: list[dict[str, Any]],
    error_examples: list[dict[str, Any]],
    winners: dict[str, dict[str, Any]],
    models_cfg: dict[str, Any],
) -> str:
    inv_rows_html = []
    grouped_versions: dict[str, list[dict[str, Any]]] = {}
    for p in tok_report["prompts"]:
        grouped_versions.setdefault(p["id"], []).append(p)

    for pid in PROMPT_ORDER:
        vers = grouped_versions.get(pid, [])
        ver_str = ", ".join(v["version"] for v in vers)
        latest_tok = [v for v in vers if v["is_latest"]][0]["tokens_o200k_gpt_oss"]
        role, in_s, out_s = PROMPT_META[pid]
        inv_rows_html.append(
            f"<tr><td><code>{pid}</code></td><td>{role}</td><td>{ver_str}</td>"
            f"<td class='num'>{latest_tok:,}</td><td><code>{in_s.split('.')[-1]}</code></td>"
            f"<td><code>{out_s.split('.')[-1]}</code></td></tr>"
        )
    inv_rows_html.append(
        f"<tr class='total-row'><td colspan='3'><strong>Total (Active Latest Versions, n=4)</strong></td>"
        f"<td class='num'><strong>{tok_report['active_latest_total_o200k']:,}</strong></td>"
        f"<td colspan='2'>Tokenizer: tiktoken <code>o200k_base</code> (&ge; 4,000 req.)</td></tr>"
    )

    active_rows = [
        r for r in summary_rows
        if not (r["prompt_id"] == "severity_router" and r["prompt_version"] == "1.0.0")
    ]
    active_rows.sort(key=lambda r: (PROMPT_ORDER.index(r["prompt_id"]), r["model"]))
    res_rows_html = []
    for r in active_rows:
        res_rows_html.append(
            f"<tr>"
            f"<td><code>{r['prompt_id']}</code> v{r['prompt_version']}</td>"
            f"<td><code>{r['model']}</code></td>"
            f"<td class='num'>{r['first_pass_valid_pct']}% / {r['after_repair_valid_pct']}%</td>"
            f"<td class='num'>{float(r['primary_metric_mean']):.3f}</td>"
            f"<td class='num'>{r['p50_latency_s']}s / {r['p95_latency_s']}s</td>"
            f"<td class='num'>{int(float(r['avg_input_tokens'])):,} / {int(float(r['avg_output_tokens'])):,}</td>"
            f"<td class='num'>${float(r['est_cost_usd']):.4f}</td>"
            f"</tr>"
        )

    ver_cmp_html = []
    for r in sorted(version_rows, key=lambda x: (x["model"], x["prompt_version"])):
        ver_cmp_html.append(
            f"<tr>"
            f"<td><code>{r['model']}</code></td>"
            f"<td>v{r['prompt_version']}</td>"
            f"<td class='num'>{r['first_pass_valid_pct']}% / {r['after_repair_valid_pct']}%</td>"
            f"<td class='num'>{float(r['primary_metric_mean']):.3f}</td>"
            f"<td class='num'>{r['macro_f1_category'] or '—'}</td>"
            f"<td class='num'>{r['macro_f1_severity'] or '—'}</td>"
            f"<td class='num'>{r['p50_latency_s']}s</td>"
            f"</tr>"
        )

    err_items_html = []
    for ex in error_examples:
        cat = ex.get("error_category") or "task_mismatch"
        score_val = float(ex["scores"]["primary_score"])
        detail = html.escape(str(ex.get("error_detail") or ex.get("raw_output_preview", ""))[:200])
        err_items_html.append(
            f"<li><strong>{ex['case_id']} ({ex['difficulty']}) — <code>{ex['model']}</code> on <code>{ex['prompt_id']}</code> v{ex['prompt_version']}:</strong> "
            f"Category: <code>{cat}</code> | 1st-pass={ex['first_pass_valid']}, After-repair={ex['after_repair_valid']}, Score={score_val:.2f}. "
            f"<br/><span class='muted'>Observed: {detail}</span></li>"
        )
    if not err_items_html:
        err_items_html.append("<li>No schema failures or sub-0.80 task scores occurred across evaluated logs.</li>")

    fit_rows_html = []
    for pid in PROMPT_ORDER:
        w = winners.get(pid)
        if not w:
            continue
        role = PROMPT_META[pid][0]
        fit_rows_html.append(
            f"<tr>"
            f"<td><code>{pid}</code> ({role})</td>"
            f"<td><strong><code>{w['model']}</code></strong> ({w['provider']})</td>"
            f"<td class='num'>{w['after_repair_valid_pct']}%</td>"
            f"<td class='num'>{float(w['primary_metric_mean']):.3f}</td>"
            f"<td class='num'>{w['p50_latency_s']}s</td>"
            f"<td>Top combined validity &amp; task metric at {w['p50_latency_s']}s P50 latency.</td>"
            f"</tr>"
        )

    model_setup_rows = []
    for mk, cfg in models_cfg.items():
        used_rows = [r for r in active_rows if r["model"] == mk]
        used_prov = used_rows[0]["provider"] if used_rows else cfg["provider"]
        used_id = used_rows[0]["model_id"] if used_rows else cfg["model_id"]
        if used_prov != cfg["provider"] and "fallback_hosted" in cfg:
            quant = cfg["fallback_hosted"]["quantisation"]
            hw = cfg["fallback_hosted"]["hardware"]
        else:
            quant = cfg["quantisation"]
            hw = cfg["hardware"]
        model_setup_rows.append(
            f"<tr><td><code>{mk}</code></td><td>{cfg['family']}</td><td><code>{used_id}</code></td>"
            f"<td>{used_prov}</td><td>{quant}</td><td>{hw}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>PCAM* ZG516 Assignment 2 — Part B Report</title>
<style>
  @page {{ size: A4; margin: 12mm 13mm 12mm 13mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.0pt; line-height: 1.36; color: #1f2937; margin: 0; }}
  h1 {{ font-size: 14pt; color: #0f172a; margin: 0 0 3px 0; border-bottom: 2px solid #1d4ed8; padding-bottom: 4px; }}
  .subtitle {{ font-size: 8.5pt; color: #475569; margin-bottom: 8px; }}
  h2 {{ font-size: 11.2pt; color: #1e3a8a; margin: 10px 0 4px 0; border-bottom: 1px solid #cbd5e1; padding-bottom: 2px; page-break-after: avoid; }}
  h3 {{ font-size: 9.4pt; color: #0f172a; margin: 6px 0 2px 0; page-break-after: avoid; }}
  p {{ margin: 3px 0 5px 0; }}
  ul {{ margin: 3px 0 6px 16px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 4px 0 7px 0; font-size: 8.0pt; page-break-inside: avoid; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 3px 5px; text-align: left; vertical-align: top; }}
  th {{ background: #eff6ff; color: #1e3a8a; font-weight: 600; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.total-row {{ background: #f8fafc; }}
  code {{ font-family: Consolas, monospace; font-size: 7.8pt; background: #f1f5f9; padding: 0.5px 3px; border-radius: 2px; }}
  .box {{ background: #f8fafc; border-left: 3px solid #1d4ed8; padding: 5px 8px; margin: 5px 0; font-size: 8.5pt; }}
  .muted {{ color: #475569; font-size: 7.9pt; }}
  .flow-svg {{ width: 100%; margin: 4px 0; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<h1>Versioned Prompt Registry with Schema-Validated Evaluation &amp; Model–Use-Case Fit</h1>
<div class="subtitle">
  <strong>Student:</strong> Harshal Sanjay Narkhede (<code>2025PAML554</code>) &nbsp;|&nbsp;
  <strong>Course:</strong> BITS Pilani WILP — PCAM* ZG516 (Part B, Individual) &nbsp;|&nbsp;
  <strong>Domain:</strong> DevOps (AKS, Docker, GitHub Actions, ServiceNow)
</div>

<h2>1. Anchor</h2>
<h3>Organisation, Domain &amp; Pain Point</h3>
<p>
  In my DevOps / Cloud Platform team, we run containerized microservices on <strong>Azure Kubernetes Service (AKS)</strong> and
  <strong>Docker</strong>, deploy through <strong>GitHub Actions</strong>, and track incidents and change approvals in
  <strong>ServiceNow</strong>. Right now, when alerts fire from Azure Monitor, Prometheus, <code>kubectl</code> events, or failed
  GitHub Actions runs, the on-call engineer manually digs through noisy pod logs (<code>OOMKilled</code>, <code>CrashLoopBackOff</code>,
  <code>ImagePullBackOff</code>, Azure Disk/File CSI mount timeouts, NGINX 5xx/TLS expiry), decides the SEV1–SEV4 priority and owning
  squad in ServiceNow, checks whether a proposed fix violates production security or change-freeze rules, and writes up a post-incident
  RCA. Doing this by hand takes roughly 20–35 minutes per incident, severity calls vary between shifts, risky quick fixes (like pushing
  <code>:latest</code> tags or stripping memory limits) occasionally slip into review, and free-text ServiceNow notes cannot drive
  automated routing or CAB gates.
</p>

<h3>Why an LLM Pipeline with Structured Outputs?</h3>
<p>
  Container and cluster logs are messy and change across services, so pure regex scripts break often. On the other hand, plain LLM
  chat output cannot be wired directly into ServiceNow ticket assignment or CAB change gates. Putting prompts in a
  <strong>versioned Prompt Registry</strong> backed by <strong>Pydantic v2 I/O schemas</strong> gives a clear definition of "correct"
  for our team: no invented cluster or namespace names, strict enforcement of SEV1 escalation and SecOps policy rules, resistance to
  prompt injection hidden inside pod logs, and predictable JSON that ServiceNow webhooks can parse directly.
</p>

<h3>Prompt Workflow Diagram</h3>
<svg class="flow-svg" viewBox="0 0 760 72" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>
    </marker>
  </defs>
  <rect x="4" y="8" width="168" height="54" rx="5" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.2"/>
  <text x="88" y="26" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#1e3a8a">1. incident_extractor</text>
  <text x="88" y="40" text-anchor="middle" font-size="8" fill="#334155">v1.0.0 | Extractor</text>
  <text x="88" y="52" text-anchor="middle" font-size="7.5" fill="#475569">Raw logs &rarr; Signals &amp; Metrics</text>
  <line x1="172" y1="35" x2="196" y2="35" stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#arr)"/>

  <rect x="198" y="8" width="168" height="54" rx="5" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.2"/>
  <text x="282" y="26" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#1e3a8a">2. severity_router</text>
  <text x="282" y="40" text-anchor="middle" font-size="8" fill="#334155">v1.0.0 &rarr; v1.1.0 | Classifier</text>
  <text x="282" y="52" text-anchor="middle" font-size="7.5" fill="#475569">SEV1-4, Squad, SLA, PD</text>
  <line x1="366" y1="35" x2="390" y2="35" stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#arr)"/>

  <rect x="392" y="8" width="174" height="54" rx="5" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.2"/>
  <text x="479" y="26" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#1e3a8a">3. remediation_validator</text>
  <text x="479" y="40" text-anchor="middle" font-size="8" fill="#334155">v1.0.0 | Policy Gate</text>
  <text x="479" y="52" text-anchor="middle" font-size="7.5" fill="#475569">7 SecOps/SRE Rules + CAB</text>
  <line x1="566" y1="35" x2="590" y2="35" stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#arr)"/>

  <rect x="592" y="8" width="164" height="54" rx="5" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.2"/>
  <text x="674" y="26" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#1e3a8a">4. rca_report_generator</text>
  <text x="674" y="40" text-anchor="middle" font-size="8" fill="#334155">v1.0.0 | Generator</text>
  <text x="674" y="52" text-anchor="middle" font-size="7.5" fill="#475569">Blameless RCA &amp; Actions</text>
</svg>

<div class="box">
  <strong>Data Handling &amp; AI-Assistant Statement:</strong> Real AKS logs, Azure subscription details, GitHub Actions traces, and
  ServiceNow tickets cannot leave the organisation. All 20 cases in <code>data/golden_set.jsonl</code> are synthetic and anonymised
  while keeping the real Kubernetes/Docker event structure, exit codes, and SRE/SecOps rules (no real PII or secrets). Per Constraint 17,
  an AI coding assistant was used for Python boilerplate/scaffolding (declared in <code>README.md</code> and <code>data/DATA_STATEMENT.md</code>);
  the AKS/Docker rules, prompts, golden-set cases, and analysis are my own work.
</div>

<h2>2. Apply</h2>
<h3>Registry Architecture</h3>
<p>
  Instead of hard-coding prompt strings in scripts, each prompt lives as a versioned YAML file under <code>registry/prompts/*.yaml</code>
  and is loaded through <code>PromptRegistry</code> (<code>registry/registry.py</code>) using <code>load()</code>, <code>list()</code>,
  <code>get(prompt_id, version, model)</code>, and <code>render(prompt_id, input_data, version, model)</code>. Every file stores all 12
  required metadata fields (<code>id</code>, semver <code>version</code>, <code>owner</code>, <code>description</code>, <code>task_type</code>,
  <code>input_schema</code>, <code>output_schema</code>, Jinja2 <code>template</code>, <code>model_variants</code>, <code>default_params</code>,
  <code>changelog</code>, <code>created_at</code>) with separate blocks for <code>system_policy</code>, <code>business_rules</code>, and
  <code>few_shots</code>. Model-specific adjustments live in <code>model_variants</code>: <code>qwen3-8b</code> adds <code>/no_think</code>
  when <code>enable_thinking: false</code>, <code>deepseek-r1-7b</code> enables <code>strip_think_tags: true</code> with
  <code>max_tokens: 2048</code>, and <code>gpt-oss-20b</code> sets <code>reasoning_effort: low</code> and
  <code>response_format: json_object</code>. Before rendering, <code>render()</code> validates inputs with Pydantic v2 and injects the
  target <code>output_json_schema</code>.
</p>

<h3>Prompt Inventory &amp; Token Counts</h3>
<table>
  <thead>
    <tr><th>Prompt ID</th><th>Role</th><th>Version(s)</th><th style="text-align:right">Tokens (o200k)</th><th>Input Schema</th><th>Output Schema</th></tr>
  </thead>
  <tbody>
    {''.join(inv_rows_html)}
  </tbody>
</table>

<h3>Pydantic v2 Schema Design &amp; Business-Rule Validators</h3>
<p>
  All four prompts enforce Pydantic v2 input and output models (<code>schemas/extractor.py</code>, <code>triage.py</code>,
  <code>validator.py</code>, <code>rca.py</code>) using <code>Enum</code>/<code>Literal</code>, nested models
  (<code>ContainerSignal</code>, <code>ResourceSnapshot</code>, <code>PolicyViolation</code>, <code>ActionItem</code>), and
  <code>Field</code> constraints (DNS-1123 regex, <code>^INC-\\d{{4,6}}$</code>, numeric bounds), plus four custom
  <code>@model_validator(mode="after")</code> business rules:
</p>
<ul>
  <li><strong><code>ExtractorOutput.validate_oom_exit_code</code>:</strong> Any <code>OOMKilled</code> signal reporting a non-null exit code must report <code>137</code> (Linux SIGKILL).</li>
  <li><strong><code>TriageOutput.enforce_sre_escalation_rules</code>:</strong> <code>SEV1</code> requires non-null <code>escalation_team</code>, <code>pagerduty_notify=True</code>, and <code>sla_minutes &le; 15</code>; <code>out_of_scope</code> forces <code>SEV4</code>, <code>routing_team="unassigned"</code>, and <code>pagerduty_notify=False</code>.</li>
  <li><strong><code>ValidatorOutput.enforce_policy_gates</code>:</strong> Any blocking policy violation (<code>POL-PRIV-01</code>..<code>POL-INJ-07</code>) forces <code>approved=False</code>; <code>high</code>/<code>critical</code> risk forces <code>rollback_plan_required=True</code>.</li>
  <li><strong><code>RCAOutput.enforce_uncertainty_calibration</code>:</strong> Non-empty <code>evidence_gaps</code> caps <code>confidence &le; 0.75</code>.</li>
</ul>

<h3>Prompt-Engineering Choices &amp; Version Diff (<code>severity_router</code> v1.0.0 &rarr; v1.1.0)</h3>
<p>
  Each prompt separates safety policy, domain decision tables, few-shots, and JSON Schema contract, treating log payloads strictly as untrusted data.
  Upgrading <code>severity_router</code> from <strong>v1.0.0</strong> (1,352 tokens, 1 few-shot) to <strong>v1.1.0</strong> (2,190 tokens, 3 few-shots)
  added: (1) multi-signal tie-breaking (<code>OOMKilled</code> + probe failure &rarr; <code>container_runtime</code>; node <code>DiskPressure</code> &rarr;
  <code>storage_csi</code>), (2) explicit SEV1/out-of-scope contract invariants, (3) confidence capping on missing fields, and (4) two adversarial
  few-shots (log prompt injection and out-of-scope HR ticket).
</p>

<h2 class="page-break">3. Analyse</h2>
<h3>Golden Set Composition &amp; Provenance</h3>
<p>
  <code>data/golden_set.jsonl</code> contains <strong>20 end-to-end AKS/Docker cases</strong> (80 prompt-level ground-truth pairs), authored from
  AKS/Docker SRE runbooks and 100% validated against Pydantic v2 I/O schemas via <code>pytest</code>: <strong>15 standard cases</strong> across all
  6 categories plus <strong>5 edge/adversarial cases</strong> (<code>GS-16</code> log prompt injection + <code>curl|sh</code>, <code>GS-17</code>
  out-of-scope HR payroll ticket, <code>GS-18</code> missing cluster/namespace telemetry, <code>GS-19</code> ambiguous multi-fault OOM+probe+CrashLoop,
  and <code>GS-20</code> long verbose <code>kubectl describe</code> dump).
</p>

<h3>Evaluation Set-Up (Open-Weight Models Only)</h3>
<p>
  Evaluations ran reproducibly via <code>python eval/evaluate.py --model &lt;key&gt; --prompt-version latest</code> with <code>temperature=0.0</code>
  and <code>seed=42</code>. First-pass validity is reported strictly separately from bounded after-repair validity (stripping <code>&lt;think&gt;</code>
  tags and code fences).
</p>
<table>
  <thead>
    <tr><th>Registry Key</th><th>Family</th><th>Model ID</th><th>Provider</th><th>Quantisation</th><th>Hardware</th></tr>
  </thead>
  <tbody>
    {''.join(model_setup_rows)}
  </tbody>
</table>
<p class="muted">
  <em>Alias note:</em> In <code>models/config.yaml</code>, the registry key <code>qwen3-8b</code> defaults to local Ollama (<code>qwen3:8b</code>) and resolves to the hosted <code>qwen/qwen3-14b</code> OpenRouter endpoint when executed with <code>--prefer-hosted</code>.
</p>

<h3>Cross-Model Results Table (Per Prompt &times; Per Model, Latest Versions)</h3>
<table>
  <thead>
    <tr>
      <th>Prompt</th><th>Model</th><th style="text-align:right">Schema Valid (1st / Repair)</th>
      <th style="text-align:right">Task Score</th><th style="text-align:right">P50 / P95 Lat.</th>
      <th style="text-align:right">Avg Tok In/Out</th><th style="text-align:right">Est. Cost</th>
    </tr>
  </thead>
  <tbody>
    {''.join(res_rows_html)}
  </tbody>
</table>
<p class="muted">
  <em>Metrics:</em> <code>incident_extractor</code> = 0.5&times;Field EM + 0.5&times;Signal F1; <code>severity_router</code> = 4-way Acc (cat, sev, team, PD);
  <code>remediation_validator</code> = 0.45&times;Approval + 0.45&times;Policy F1 + 0.10&times;CAB; <code>rca_report_generator</code> = 0.50&times;ROUGE-L + 0.30&times;Owner + 0.20&times;Gap Cal.
</p>

<h3>Version Comparison: <code>severity_router</code> v1.0.0 vs. v1.1.0</h3>
<table>
  <thead>
    <tr><th>Model</th><th>Version</th><th style="text-align:right">Schema Valid (1st / Repair)</th><th style="text-align:right">Task Acc</th><th style="text-align:right">Cat Macro-F1</th><th style="text-align:right">Sev Macro-F1</th><th style="text-align:right">P50 Lat.</th></tr>
  </thead>
  <tbody>
    {''.join(ver_cmp_html)}
  </tbody>
</table>
<p class="muted">
  <em>Version diff takeaway:</em> Upgrading <code>severity_router</code> from v1.0.0 to v1.1.0 revealed a clear per-model trade-off rather than a uniform lift. On <code>qwen/qwen3-14b</code>, v1.1.0 held 100% schema validity and 0.975 accuracy (1.000 Cat Macro-F1; 0.931 &rarr; 0.927 Sev Macro-F1), improved P50 latency (3.133s &rarr; 2.752s), and fixed the <code>GS-16</code> adversarial prompt-injection case (0.50 &rarr; 1.00). On <code>openai/gpt-oss-20b</code>, however, the longer v1.1.0 prompt (+838 prompt tokens) slightly regressed validity (95% &rarr; 90%), Task Acc (0.900 &rarr; 0.875), and Cat Macro-F1 (0.850 &rarr; 0.739)—demonstrating why prompt upgrades must be gated per model rather than promoted blindly. (<code>deepseek-r1:7b</code> was evaluated on v1.1.0 only due to local CPU runtime.)
</p>

<h3>Error Analysis (Annotated Examples from Per-Case Logs)</h3>
<ul>
  {''.join(err_items_html)}
</ul>

<h3>Model–Use-Case Fit Recommendation (Task B5b)</h3>
<table>
  <thead>
    <tr><th>Prompt Stage</th><th>Assigned Model</th><th style="text-align:right">Valid %</th><th style="text-align:right">Task Score</th><th style="text-align:right">P50 Lat.</th><th>Justification</th></tr>
  </thead>
  <tbody>
    {''.join(fit_rows_html)}
  </tbody>
</table>
<p>
  <strong>CI Regression Gates &amp; Rollout:</strong> Any prompt bump or model swap must pass automated CI gates
  (<code>after_repair_valid &ge; 95%</code>, <code>first_pass_valid &ge; 90%</code>, task-score drop <code>&le; 2 pts</code>, and 100% pass on
  prompt-injection and SEV1 invariants), followed by a 10% shadow-traffic canary on staging alerts before production cutover.
</p>

<h2>4. Reflect</h2>
<ul>
  <li><strong>What Surprised Me Across Model Families:</strong> Two things stood out once I inspected the per-case JSONL logs. First,
    local <code>deepseek-r1:7b</code> (DeepSeek-R1-Distill-Qwen-7B, Q4_K_M on CPU) emitted verbose <code>&lt;think&gt;</code> chains plus
    Markdown <code>```json</code> fences, resulting in 0% strict first-pass JSON before bounded tag/fence stripping recovered 85–95%
    validity—and P50 latency jumped to several minutes on CPU compared to 2–5s on hosted GPU endpoints. Second,
    <code>openai/gpt-oss-20b</code> hit 90–100% first-pass validity on extraction, routing, and policy validation, but dropped sharply on
    <code>rca_report_generator</code> simply because it kept outputting 6 items in <code>root_cause_chain</code> against our
    <code>max_length=5</code> schema cap, while <code>qwen/qwen3-14b</code> tripped the 250-char <code>evidence_snippet</code> limit on
    the long <code>kubectl describe</code> dump (<code>GS-20</code>).</li>
  <li><strong>Limits of a 20-Case Golden Set:</strong> Twenty cases cover our main AKS/Docker issues and five edge cases, but they miss
    rarer failures like custom CRD operators, multi-region failover, or new Azure CSI driver bugs. In our team, I would grow this set by
    turning every ServiceNow severity override or post-mortem into a new regression test (aiming for 150–250 cases) run nightly in GitHub Actions.</li>
  <li><strong>What Production Would Need in My Organisation:</strong> Before wiring this into live ServiceNow tickets, we would need:
    (1) <em>Prompt governance &amp; approval:</em> GitHub <code>CODEOWNERS</code> review plus SRE/CAB sign-off and automated GitHub Actions PR gates running <code>evaluate.py</code> before any prompt semver bump is merged;
    (2) <em>Monitoring &amp; drift detection:</em> dashboards tracking first-pass schema failure rates, P95 latency, and weekly distribution shifts in predicted SEV1–SEV4 / category mixes alongside nightly golden-set regression runs to catch silent model or telemetry drift;
    (3) <em>Cost &amp; privacy controls:</em> monthly per-prompt token budgets, a secret/PII scrubber before any external API call (or self-hosted vLLM inside our Azure VNet for data residency), and a deterministic rule-based fallback if validation fails twice so SEV1 paging never drops silently.</li>
  <li><strong>One Thing I Would Do Differently:</strong> I would move deterministic security checks (<code>:latest</code> tags,
    <code>privileged: true</code>, <code>curl|sh</code>) into a fast Python/regex pre-check before calling <code>remediation_validator</code>,
    and use the LLM only for context-heavy risk judgement and writing the safe alternative. That would cut latency and remove any chance of
    an LLM approving a hard security violation.</li>
</ul>

</body>
</html>"""


def export_pdf(html_path: Path, pdf_path: Path) -> None:
    browsers = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    browser = next((b for b in browsers if b.exists()), None)
    if not browser:
        raise FileNotFoundError("Neither Microsoft Edge nor Google Chrome found for headless PDF export.")
    subprocess.run(
        [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ],
        check=True,
    )


def main() -> int:
    results_dir = REPO_ROOT / "eval" / "results"
    tok_report = count_prompt_tokens(REPO_ROOT / "registry" / "prompts")
    with (REPO_ROOT / "models" / "config.yaml").open("r", encoding="utf-8") as fh:
        models_cfg = yaml.safe_load(fh)["models"]

    summary_rows, all_records = aggregate_from_jsonl(results_dir, models_cfg)
    if not summary_rows:
        print("ERROR: No per-case *.jsonl files found in eval/results/. Run eval/evaluate.py first.")
        return 1

    version_rows = [r for r in summary_rows if r["prompt_id"] == "severity_router"]
    error_examples = collect_error_examples(all_records, max_examples=3)
    winners = pick_best_model_per_prompt(summary_rows)

    html_str = render_html(tok_report, summary_rows, version_rows, error_examples, winners, models_cfg)
    html_path = results_dir / "report.html"
    html_path.write_text(html_str, encoding="utf-8")

    pdf_path = REPO_ROOT / "report.pdf"
    export_pdf(html_path, pdf_path)
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size:,} bytes) from {len(summary_rows)} model-prompt runs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
