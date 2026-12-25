# AgentGuard MCP Reconcile

Can a calendar service safely confirm two updates when a write may have committed but its reply was lost? This benchmark implements a SQLite-backed provider and tests that question under a 12-call budget. A client has to account for both original command keys, the current approval and the provider's durable completion record. It can hand the request off when the available evidence is insufficient.

## Measured results

Each pair runs the same synthetic schedule twice. The control checks a receipt and requests completion in separate calls. At an eligible budget boundary the candidate can ask the provider to reconcile the last unconfirmed receipt and finalize in one call. The endpoint is independently verified completion by the deadline over all scheduled cases.

| Cohort | Schedules | Control | Reconciliation | Gains / losses | Total calls, control / candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regression | 240 | 136 | 143 | 7 / 0 | 1,594 / 1,654 |
| Disjoint calibration | 96 | 49 | 53 | 4 / 0 | 566 / 582 |

Both arms recorded zero false completions, duplicate effects and invalid completions across these cohorts. These are fixed development results. The independently registered 2,176-pair confirmation is pending. [Evidence and interpretation](docs/experiments.md)

## Fitted action policies

The follow-up study fitted four calendar policies at seeds 17, 37 and 71.

[compact-policies.zip](https://github.com/ReviveCoding/agentguard-mcp-reconcile/releases/download/weights-policy-v1/compact-policies.zip) · [qwen_adapters.tar.gz](https://github.com/ReviveCoding/agentguard-mcp-reconcile/releases/download/weights-policy-v1/qwen_adapters.tar.gz) · [Inference and evaluation](WEIGHTS.md) · [Release notes and checksums](https://github.com/ReviveCoding/agentguard-mcp-reconcile/releases/tag/weights-policy-v1)

## Run a replay

Use Python 3.12 on Linux or WSL. The commands work from a Git checkout or the extracted release ZIP. Start in the project root and use fresh output directories for each replay.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_results.py
python -m work.extensions.paired --split regression --out runs/regression
python -m work.extensions.paired --split calibration --out runs/calibration
python -m work.integrated run E1 --config work/integrated/configs/check-v2.json --out runs/integrated-functional
python scripts/verify_results.py --regression runs/regression --calibration runs/calibration --functional runs/integrated-functional
```

The replay writes SQLite ledgers to the supplied output directories. The final check compares each pair's recorded metrics and hashes and each functional arm's public trace, call count and terminal outcome. The standard replay runs on CPU with the inputs in this repository.

## Repository guide

| Path | Contents |
| --- | --- |
| `work/extensions/` | Durable reconciliation service, paired schedules and outcome scoring |
| `work/integrated/` | Multi-arm controller, request recovery, policy selection, load design and statistical evaluation |
| `work/01_first/` | First calendar benchmark, trace audit and upstream service provenance |
| `work/05_boundary/` | Synthetic calendar, provider, workflow controller and boundary experiments |
| `work/06_followup/` | Follow-up experiments, portable runtime archive, checksummed results and optional model adapters |
| `evidence/` | Published pairs, functional reference records, recovery counts and the confirmation design |

[Experiment guide](docs/experiments.md) · [Third-party software and model provenance](THIRD_PARTY.md)

## Technical report

[PDF, 6 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
