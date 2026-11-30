# Experiments and evidence

## What a completion means

A correct closure requires both intended calendar events to reach their approved slots with case-scoped receipts and a valid completion record by the deadline. The verifier reads the provider's state independently of the controller. The simulator can delay a commit or receipt, lose a reply, change an approval or give only weak evidence that a key is absent. The same fault schedule and initial state are used for both arms of each comparison.

The combined call receives the two original command keys and the one key whose receipt is unresolved. It can close only if the provider's checks succeed. A negative or inconclusive response remains an observed result in the denominator.

## Paired comparisons

| Sample | Verified completion, control | Verified completion, candidate | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Regression | 136/240 (56.67%) | 143/240 (59.58%) | +2.92 percentage points | −0.79 to +6.39 percentage points |
| Calibration | 49/96 (51.04%) | 53/96 (55.21%) | +4.17 percentage points | −3.53 to +11.31 percentage points |

The intervals are the paired 95% intervals recorded by the analysis. Both include zero. The regression step produced seven one-way gains and the calibration step produced four. Neither sample contained a verified control completion lost by reconciliation. Each `pairs.jsonl.gz` contains a row for each scheduled case, including the two metric dictionaries, stop and settled hashes, and terminal reason. The adjacent `summary.json` gives the paired analysis and call totals. [Regression](../evidence/regression) · [Calibration](../evidence/calibration)

## Functional and recovery evidence

The fixed functional cohort uses 16 schedules with combined-provider support and 16 without it. Seven arms ran on each schedule. At the supported budget boundary the reference client handed off with one call left. Arm B used a combined call and arm C used a separate lookup. On that schedule weak absence did not support completion. All seven arms recorded zero combined calls across the 16 unsupported schedules. [Functional evidence](../evidence/functional)

The recovery record covers 1,251 completed observations out of 6,144 planned, with 4,893 unobserved. The summary groups outcomes by request, arm and observation window. The load inventory describes 54 conditions and ten independent batches per condition, yielding 540 scheduled cells. It contains no measured load cells. [Recovery counts](../evidence/recovery/request-outcomes.json) · [Load design](../evidence/load/grid.json)

## Historical baseline

Twelve synthetic calendar profiles crossed with eleven fault families give 132 scenarios per arm per context setting. With a 2,048-byte presentation budget, a chronological transcript achieved 60/132 useful completions and a structured ledger achieved 96/132. At 4,096 bytes and with full history, both representations achieved 96/132. The baseline audit verifies upstream files, reconstructs presented observations, checks the recorded hashes and evaluates the completion evidence across 792 episodes. [Baseline outcomes](../work/01_first/results/first/overall.csv)

```bash
cd work/01_first
python audit.py --run results/first --out ../../runs/baseline-audit
```

## Independent confirmation

The design specifies 2,176 additional paired schedules, a 12-call cap and a one-thread run. Original registration SHA-256: `e4ffb70c176c8a5696b616d200d1e7f9ffaed0297d43fa469d9817498a0b61c7`. The portable design lists the original source hashes. Independent confirmation remains pending. [Design and adoption criteria](../evidence/confirmation/design.json)

The original confirmation uses the frozen research checkout. Given that checkout, verify registration readiness before using its recorded command. The validator checks eleven source and input hashes plus the calibration summary. It returns exit status 1 when the original registered files are unavailable.

```bash
G1_REGISTERED_ROOT=/path/to/frozen-checkout python -m work.integrated validate E0
```

## Moving a working copy

The release ZIP contains a commit stamp and the inputs for the standard CPU replay. Verify its SHA-256 against the release checksum before extraction. Replay manifests record the source kind, commit and input hashes. A Git checkout also records the working-tree status. Use a Git clone or the offline Git bundle to continue development with history and tags.

Historical recovery uses the research checkpoint, including its SQLite evidence, original source revisions and recorded timing environment. The portable research package includes these separately. The frozen confirmation and timing comparisons retain their original validation criteria.

## Optional model experiments

The standard replay uses the bundled calendar simulator and a deterministic decision rule. Separate model experiments use public state features, a recorded base-model revision and saved numerical adapters. Base weights are acquired separately for optional refitting. The model identity and expected asset digests are included. [Model identity](../work/06_followup/results/qwen_model_identity.json) · [Asset hashes](../work/06_followup/inputs/qwen_model_assets.sha256)
