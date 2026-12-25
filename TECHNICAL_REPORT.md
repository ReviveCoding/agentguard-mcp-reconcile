# Completing two calendar writes when a receipt is missing

Technical report · agentguard-mcp-reconcile

The last available provider call creates a specific failure mode. Both writes may have committed, yet a client that checks a receipt and then requests closure needs two calls. The benchmark tests whether a provider can resolve the outstanding key and record completion together within a 12-call limit.

## Pairing and endpoint

Each synthetic schedule starts both controllers from the same SQLite state and supplies the same faults. Commit visibility, receipt timing, replies and approval status can change independently. A weak indication that a key is absent does not license a second write. The combined operation receives both original command keys and identifies the unresolved receipt.

An independent verifier checks the two approved event slots, case-specific receipts and durable closure by the deadline. Every scheduled case counts, including inconclusive replies and handoffs. Let $g$ and $l$ count pairs won only by reconciliation and only by control. The completion difference is $(g-l)/n$. Concordant failures stay in $n$.

## Completion and call volume

| Schedule set | Separate calls | Reconciliation | Gains / losses | Paired change in percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Regression | 136/240 | 143/240 | 7 / 0 | 2.92 [−0.79, 6.39] |
| Disjoint calibration | 49/96 | 53/96 | 4 / 0 | 4.17 [−3.53, 11.31] |

Both intervals include zero. The shorter path to closure also raised aggregate call volume, from 1,594 to 1,654 and from 566 to 582. The per-case ceiling and the total cost of serving a cohort answer different questions. Neither arm recorded a false completion, duplicate effect or invalid completion in these samples.

## Verification

Run `python scripts/verify_results.py` against the stored evidence, then replay regression and calibration into separate directories with `work.extensions.paired`. Compare schedule-level outcomes and hashes before interpreting totals. Both cohorts informed development. The registered 2,176-pair study remains the independent test.

## Source record

- [Project documentation at 2b034ce8c](https://github.com/ReviveCoding/agentguard-mcp-reconcile/blob/2b034ce8cef09c2d4066a33d8a4b54515f1abf2a/README.md)
- [docs/experiments.md](https://github.com/ReviveCoding/agentguard-mcp-reconcile/blob/2b034ce8cef09c2d4066a33d8a4b54515f1abf2a/docs/experiments.md)
- [evidence/regression/summary.json](https://github.com/ReviveCoding/agentguard-mcp-reconcile/blob/2b034ce8cef09c2d4066a33d8a4b54515f1abf2a/evidence/regression/summary.json)
- [evidence/calibration/summary.json](https://github.com/ReviveCoding/agentguard-mcp-reconcile/blob/2b034ce8cef09c2d4066a33d8a4b54515f1abf2a/evidence/calibration/summary.json)
- [evidence/confirmation/design.json](https://github.com/ReviveCoding/agentguard-mcp-reconcile/blob/2b034ce8cef09c2d4066a33d8a4b54515f1abf2a/evidence/confirmation/design.json)
