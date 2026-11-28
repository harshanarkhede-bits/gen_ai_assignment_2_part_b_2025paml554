# Data Handling Statement & AI-Assistant Declaration

**Student:** Harshal Sanjay Narkhede (`2025PAML554`)  
**Domain:** DevOps / Cloud Platform Engineering (AKS, Docker, GitHub Actions, ServiceNow)

## 1. Data Source & Confidentiality
Real production AKS logs, Azure subscription/cluster identifiers, GitHub Actions build traces, and ServiceNow incident tickets cannot leave the organisation. All 20 cases in `data/golden_set.jsonl` are therefore **synthetic and anonymised**, built to mirror the exact Kubernetes/Docker failure signals, exit codes, and SRE/SecOps routing rules we use day-to-day. Cluster names (`aks-prod-eus-01`, `aks-stg-eus-01`), registry URLs (`acrcorpprod.azurecr.io`), namespaces, and ticket numbers (`INC-84109`–`INC-89044`) are synthetic placeholders containing zero real PII, client names, or credentials.

## 2. Ground-Truth Creation & Verification
Each of the 20 cases was created from standard AKS/Docker operational runbooks (pod exit codes, Azure Disk/File CSI mount errors, NGINX Ingress/TLS failures, OPA Gatekeeper denials, and ServiceNow SEV1–SEV4 + CAB change-freeze rules). All inputs and expected outputs are automatically validated against the Pydantic v2 schemas and custom business-rule validators via `python -m pytest -v`.

## 3. Declaration of AI-Assistant Use (Constraint 17)
An AI coding assistant was used for Python boilerplate and scaffolding (YAML registry loader, CLI evaluation runner, and pytest harness). The AKS/Docker domain rules, remediation policy catalogue (`POL-PRIV-01`–`POL-INJ-07`), golden-set scenarios, evaluation runs, and model-selection analysis are my own work.
