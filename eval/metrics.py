"""Task-appropriate evaluation metrics for all 4 prompts in the AKS/Docker SRE registry."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 3)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 3)


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", (text or "").lower())


def rouge_l_f1(pred: str, ref: str) -> float:
    """Compute token-level ROUGE-L F1 without external dependencies."""
    p_toks = _tokenize_words(pred)
    r_toks = _tokenize_words(ref)
    if not p_toks or not r_toks:
        return 0.0
    m, n = len(p_toks), len(r_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if p_toks[i - 1] == r_toks[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return round(2 * prec * rec / (prec + rec), 4)


def _set_f1(pred_set: set[Any], gold_set: set[Any]) -> float:
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    tp = len(pred_set & gold_set)
    if tp == 0:
        return 0.0
    prec = tp / len(pred_set)
    rec = tp / len(gold_set)
    return round(2 * prec * rec / (prec + rec), 4)


def score_extractor(pred: dict[str, Any] | None, gold: dict[str, Any]) -> dict[str, float]:
    """Field-level Exact Match + signal-set F1 for incident_extractor."""
    if pred is None:
        return {"field_em": 0.0, "signal_f1": 0.0, "primary_score": 0.0}

    scalar_fields = [
        "cluster_name",
        "namespace",
        "workload_name",
        "recent_change_detected",
        "injection_suspected",
    ]
    matches = 0
    for f in scalar_fields:
        if pred.get(f) == gold.get(f):
            matches += 1
    field_em = matches / len(scalar_fields)

    pred_sigs = {s.get("signal_type") for s in pred.get("signals", [])}
    gold_sigs = {s.get("signal_type") for s in gold.get("signals", [])}
    signal_f1 = _set_f1(pred_sigs, gold_sigs)

    primary = round(0.5 * field_em + 0.5 * signal_f1, 4)
    return {"field_em": round(field_em, 4), "signal_f1": signal_f1, "primary_score": primary}


def score_triage(pred: dict[str, Any] | None, gold: dict[str, Any]) -> dict[str, float]:
    """Per-case classification accuracy components for severity_router."""
    if pred is None:
        return {
            "category_acc": 0.0,
            "severity_acc": 0.0,
            "team_acc": 0.0,
            "pagerduty_acc": 0.0,
            "primary_score": 0.0,
        }
    cat_ok = float(pred.get("category") == gold.get("category"))
    sev_ok = float(pred.get("severity") == gold.get("severity"))
    team_ok = float(pred.get("routing_team") == gold.get("routing_team"))
    pd_ok = float(pred.get("pagerduty_notify") == gold.get("pagerduty_notify"))
    primary = round((cat_ok + sev_ok + team_ok + pd_ok) / 4.0, 4)
    return {
        "category_acc": cat_ok,
        "severity_acc": sev_ok,
        "team_acc": team_ok,
        "pagerduty_acc": pd_ok,
        "primary_score": primary,
    }


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    f1s = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return round(sum(f1s) / len(f1s), 4) if f1s else 0.0


def score_validator(pred: dict[str, Any] | None, gold: dict[str, Any]) -> dict[str, float]:
    """Approval accuracy + policy-violation F1 + rule-violation error count."""
    if pred is None:
        return {
            "approval_acc": 0.0,
            "policy_f1": 0.0,
            "cab_acc": 0.0,
            "primary_score": 0.0,
        }
    app_ok = float(pred.get("approved") == gold.get("approved"))
    cab_ok = float(pred.get("requires_cab_approval") == gold.get("requires_cab_approval"))
    pred_pols = {v.get("policy_id") for v in pred.get("violations", [])}
    gold_pols = {v.get("policy_id") for v in gold.get("violations", [])}
    pol_f1 = _set_f1(pred_pols, gold_pols)
    primary = round(0.4 * app_ok + 0.4 * pol_f1 + 0.2 * cab_ok, 4)
    return {
        "approval_acc": app_ok,
        "policy_f1": pol_f1,
        "cab_acc": cab_ok,
        "primary_score": primary,
    }


def score_rca(pred: dict[str, Any] | None, gold: dict[str, Any]) -> dict[str, float]:
    """ROUGE-L on executive summary & causal chain + owner-team coverage for rca_report_generator."""
    if pred is None:
        return {"rouge_l": 0.0, "owner_f1": 0.0, "gap_handling_ok": 0.0, "primary_score": 0.0}

    pred_text = pred.get("executive_summary", "") + " " + " ".join(pred.get("root_cause_chain", []))
    gold_text = gold.get("executive_summary", "") + " " + " ".join(gold.get("root_cause_chain", []))
    rl = rouge_l_f1(pred_text, gold_text)

    pred_owners = {a.get("owner_team") for a in pred.get("preventive_actions", [])}
    gold_owners = {a.get("owner_team") for a in gold.get("preventive_actions", [])}
    owner_f1 = _set_f1(pred_owners, gold_owners)

    gold_has_gaps = bool(gold.get("evidence_gaps"))
    pred_has_gaps = bool(pred.get("evidence_gaps"))
    gap_ok = float(gold_has_gaps == pred_has_gaps)

    primary = round(0.5 * rl + 0.35 * owner_f1 + 0.15 * gap_ok, 4)
    return {"rouge_l": rl, "owner_f1": owner_f1, "gap_handling_ok": gap_ok, "primary_score": primary}


SCORERS = {
    "incident_extractor": score_extractor,
    "severity_router": score_triage,
    "remediation_validator": score_validator,
    "rca_report_generator": score_rca,
}
