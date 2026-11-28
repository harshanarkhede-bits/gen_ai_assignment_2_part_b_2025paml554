# AKS & Docker SRE Versioned Prompt Registry (PCAM* ZG516 — Assignment 2, Part B)

**Student:** Harshal Sanjay Narkhede (`2025PAML554`)  
**Domain:** DevOps / Cloud Platform Engineering (AKS, Docker, GitHub Actions, ServiceNow)

A versioned **Prompt Registry** with **Pydantic v2 I/O schemas**, **custom SRE/SecOps business-rule validators**, a **20-case AKS/Docker golden set**, and a **one-command reproducible cross-model evaluation harness** across three open-weight model families (**Qwen**, **DeepSeek**, and **OpenAI `gpt-oss-20b`**).

## Repository Layout

```text
├── README.md
├── requirements.txt
├── token_count.py                     # Verifies >=4,000 active tokens & >=500 per prompt
├── registry/
│   ├── prompts/                       # 5 YAML prompt entries (4 roles + 2 versions of severity_router)
│   └── registry.py                    # PromptRegistry: load / get / list / render API
├── schemas/                           # Pydantic v2 input/output models + business-rule validators
│   ├── common.py
│   ├── extractor.py
│   ├── triage.py
│   ├── validator.py
│   └── rca.py
├── data/
│   ├── golden_set.jsonl               # 20 schema-validated AKS/Docker cases (15 standard + 5 edge/adversarial)
│   └── DATA_STATEMENT.md              # Synthetic/anonymised provenance + AI-assistant declaration
├── eval/
│   ├── evaluate.py                    # One-command reproducible evaluation CLI
│   ├── metrics.py                     # Task-specific metrics, ROUGE-L, Macro-F1, P50/P95 latency
│   └── results/                       # Per-case JSONL logs + summary CSVs per model
├── models/
│   └── config.yaml                    # Open-weight endpoints, quantisation, hardware & pricing
├── tests/
│   └── test_registry_and_schemas.py   # Pytest suite validating schemas, rules, golden set & tokens
└── report.pdf                         # <=8-page Part B report following Section 4.6 template
```

## Quick Setup

```bash
pip install -r requirements.txt
```

Configure open-weight inference credentials (create a `.env` file in the repo root):

```env
# Local Ollama (default for qwen3-8b and deepseek-r1-7b)
OLLAMA_API_KEY=ollama

# Hosted open-weight API for gpt-oss-20b (or all 3 models with --prefer-hosted)
GROQ_API_KEY=your_groq_api_key
# Optional alternative hosted provider:
OPENROUTER_API_KEY=your_openrouter_api_key
```

## Verification & Reproducible Evaluation

### 1. Verify Token Count (>= 4,000 total, >= 500 per prompt)
```bash
python token_count.py
```

### 2. Verify Schemas, Business-Rule Validators & 20-Case Golden Set
```bash
pytest -v
```

### 3. One-Command Reproducible Evaluation
Run a single model across all 4 active prompts:
```bash
python eval/evaluate.py --model qwen3-8b --prompt-version latest
```

Run the full cross-model benchmark across all 3 open-weight families:
```bash
python eval/evaluate.py --all-models --prompt-version latest
```

Run the prompt version comparison (`severity_router` v1.0.0 vs. v1.1.0):
```bash
python eval/evaluate.py --model gpt-oss-20b --prompt severity_router --prompt-version 1.0.0
python eval/evaluate.py --model gpt-oss-20b --prompt severity_router --prompt-version 1.1.0
```

Add `--prefer-hosted` to route all 3 models through OpenRouter/Groq hosted open-weight endpoints instead of local Ollama.

## Academic Integrity & AI-Assistant Declaration
In accordance with Assignment 2 Constraint 17, an AI coding assistant was used for Python boilerplate/scaffolding (YAML registry loader, Pydantic model scaffolding, CLI runner, and test harness). The DevOps/AKS/Docker domain design, SRE escalation and remediation policies, prompt engineering, golden set, evaluation runs, and analysis are the author's own work. See `data/DATA_STATEMENT.md` for full details.
