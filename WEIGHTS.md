# Compact policy weights and Qwen action adapters

The follow-up study fitted four calendar policies at seeds 17, 37 and 71. The distribution contains twelve compact networks and twelve rank-eight updates for the last MLP of Qwen2.5-1.5B-Instruct. The Qwen base model is distributed separately. These policies belong to the action-selection study. The reconciliation benchmark has its own paired replay.

[compact-policies.zip](https://github.com/ReviveCoding/agentguard-mcp-reconcile/releases/download/weights-policy-v1/compact-policies.zip) · [qwen_adapters.tar.gz](https://github.com/ReviveCoding/agentguard-mcp-reconcile/releases/download/weights-policy-v1/qwen_adapters.tar.gz) · [SHA256SUMS](https://github.com/ReviveCoding/agentguard-mcp-reconcile/releases/download/weights-policy-v1/SHA256SUMS)

From the download directory, run `sha256sum --ignore-missing -c SHA256SUMS` on Linux to check the files you downloaded.

## Verify the compact policies

Start in a clean checkout with Python 3.11 or 3.12. Save the two archives in the repository root. The script reads Qwen parameters directly from the tar archive. Leave it compressed.

```bash
python -m pip install -r requirements.txt
python -m zipfile -e compact-policies.zip .
python scripts/infer_policy.py --weights .
python work/06_followup/src/artifact_qc.py
```

The first replay checks both proposed actions and actions after masking on 193 eligible test cases per policy, giving 2,316 comparisons. The same run checks completion counts for all 240 cases per policy, using the native controller's outcome for ineligible cases. See [the policy summaries](work/06_followup/results/learning_summary.json) for verification counts and paired intervals over all 240 test cases. For seed 17 each compact arm recorded 134 verified completions. The [artifact check](work/06_followup/src/artifact_qc.py) also validates the archived adapter tensors.

## Score one eligible state

```bash
echo '{"x":[0,1,0,1,1,1,3,10,"unknown","unread"],"available":["receipt","wait","handoff"]}' > states.jsonl
python scripts/infer_policy.py --weights . --arm targeted_process --seed 17 --input states.jsonl
```

Each line has ten ordered state fields and a nonempty list of legal actions. The first four fields are binary indicators for strong receipts, replay, inline authority checks and online lookup. The remaining fields are queue band (0, 1, 2), churn (0, 1), tick (3, 4), deadline (8, 10, 12, 13), last status (`unknown`, `pending`, `absent`, `unsupported`) and current authorization (`unread`, `active`). Available actions are drawn from `receipt`, `owner`, `wait`, `replay` and `handoff`. Output includes both the unconstrained choice and the masked action. Scoring never calls the calendar provider.

## Replay the Qwen adapters

Obtain [the original Qwen snapshot](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) under the publisher's terms and set `QWEN` to its directory. The scorer checks the seven [base file hashes](work/06_followup/inputs/qwen_model_assets.sha256) before loading local files. Use a CPU build of PyTorch with sufficient memory for the float32 base.

```bash
python -m pip install torch transformers==4.51.3
python scripts/infer_policy.py --weights . --qwen "$QWEN"
python scripts/infer_policy.py --weights . --qwen "$QWEN" --input states.jsonl
```

The no-input command reconstructs the last-layer features and compares raw and masked choices with the archived predictions for 111 development and 193 test cases per adapter. These are study-specific arrays used by [the policy module](work/06_followup/src/qwen_policy.py). The comparator and the forced action mask are defined in the [study protocol](work/06_followup/protocol.json).
