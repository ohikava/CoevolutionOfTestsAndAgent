*Reviewed with [ml-system-design-review](https://github.com/ML-SystemDesign/MLSystemDesign/tree/main/skills) · [ML System Design](https://arseny.info/ml_design_book) by Kravchenko and Babushkin*

## ML System Design Scorecard: comparison implementation plan

**Verdict:** approve with concerns (avg 2.56/4) · research design/prototype, SQL agent optimization, risk of unsupported scientific conclusions.
**Critical findings:** 1 — the protocol does not identify fewer steps to stable generalization: it compares endpoints selected by different changing train stopping criteria.
**Author verdict:** Valerii and Arseny would likely recognize a solid implementation draft whose measurement protocol still needs to catch up with its engineering detail.

Evidence mode: doc and repo. Reviewed docs/comparison-implementation-plan.md, AGENTS.md, README.md, agent.py, evaluation.py, optimizer.py, generator.py, prompts/optimizer.md and .pi/optimizer-tools.mjs. No paid model calls or test-suite rerun. Scores concern the proposed design, not completed implementation.

| Dimension | Grade | Why |
|---|---|---|
| Problem framing, goals & antigoals | B | Hypothesis clear; stable behavior and fewer steps lack operational definitions. |
| Cost of mistakes & risk | B | Label errors, leakage, infrastructure errors and accounting uncertainty explicitly handled. |
| Prior work, build/buy & baselines | C | Static control exists; no volume-matched control for adaptive generation. |
| Metrics, loss & measurement | D | Final endpoints cannot establish speed; moving stopping criteria and repeat design remain unresolved. |
| Data, labels & features | B | Provenance and admission planned; semantic-review independence and sampling audit unspecified. |
| Validation & leakage | C | Input isolation strong; task split does not establish transfer to unseen databases. |
| Error analysis | B | Paired outcomes, original/synthetic cohorts, regressions and traces planned. |
| Training pipeline & reproducibility | B | Snapshots, manifests, ledger and resume designed; stochastic evaluation policy missing. |
| Serving, integration & release | n/a (stage) | Offline research runner; production deployment is outside scope. |
| Monitoring, ownership & maintenance | n/a (stage) | Production operations outside scope; experimental telemetry assessed under pipeline. |
| Modern AI systems | B | Role boundaries and mutation surface explicit; repeated LLM evaluation and blind review need definition. |

**Top fix:** Predeclare a common evaluation target and checkpoint schedule, complete training without test feedback, then evaluate frozen checkpoints on the same test set; compare both iteration and full training cost.
**Takeaway:** A reproducible execution pipeline only supports the scientific claim that its comparison and measurement protocol can identify.

Priority comments:

1. Critical: lines 43–52 and 159–161 provide terminal holdout outcomes but no operational measure of fewer steps or stability. Add fixed checkpoints evaluated only after all training is frozen, a predeclared common target, and repeated runs. Define persistence across checkpoints or repeated solver executions if claiming stability.
2. Major: lines 47–48 allow generation difficulty and mixed scoring semantics to determine dynamic stopping. For a causal comparison of dataset strategies, add a fixed-horizon or budget-based primary protocol; retain the stated threshold protocol as a separate practical procedure if required.
3. Major: lines 37–39 leave the generalization population unspecified. An illustrative 108-task random sample with current select_tasks seed 42 leaves 25/27 held-out tasks on train databases (16 held-out databases total). This is not direct holdout exposure, but supports familiar-database generalization only; generator near-duplicates further weaken independence. Add DB-group split or narrow the claim, plus semantic-neighbor diagnostics that never feed test content back into training.
4. Major: lines 135 and 155–161 account for extra compute without controlling its effect. Assuming 30 changed versions, all tasks evaluated and 3 admitted tasks each round, standalone solver runs are 3348 static versus 4743 dynamic, excluding holdout, generator, reviewer and retries. Add equal-cost checkpoints; to isolate adaptation from additional examples, add a pre-generated/nonadaptive synthetic control.
5. Major: lines 159–161 and 188 defer repeated runs and uncertainty too far. At 27 tasks, one outcome changes accuracy by 3.7 percentage points. Predeclare split seeds, independent optimization replicates, repeated inference where affordable, clustered uncertainty and handling of unmet targets. Repeated splits do not create new independent benchmark tasks.
6. Major: line 84 identifies cached executions, not expected accuracy of a stochastic solver. Specify whether unchanged reuses the same historical rollout and how repeated inference is aggregated; otherwise apparent fixes/regressions and stopping may depend on uncontrolled draw noise.
7. Major: line 131 calls a second reviewer independent while giving it the proposed SQL and explanation. For stronger verification, obtain a blind independent solution before revealing candidate rationale, fix adjudication criteria and manual audit sampling, and report reviewer disagreement.
8. Minor: lines 45 and 75–79 generate examples after the final optimizer update; they cannot improve the final agent. Report this measurement-only final expansion separately or explicitly retain it as part of the agreed procedure.

Preserve: immutable task/version snapshots; no holdout feedback into optimization; provisional/admitted distinction; no zero substitution for unknown cost; local traces independent of telemetry availability. Prioritize common task/evaluator contracts, executable tiny two-arm protocol and durable checkpoints before rich remote content logging.
