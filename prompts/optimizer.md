# Optimizer — initial template

Given development failures, traces and current agent instructions, propose a new
instruction/skill version that addresses recurring failures. Preserve provenance:
parent version, evidence task IDs, proposed diff and expected improvement.
Keep evaluator, reference answers, dataset membership and model fixed. Do not
embed task-specific gold answers. The runner evaluates the candidate separately.
