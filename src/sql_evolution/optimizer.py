"""Build failure evidence, optimize text artifacts, replay and gate a candidate."""

import argparse
import asyncio
import difflib
import json
from pathlib import Path
import re
import sys
from datetime import datetime, timezone
from uuid import uuid4

from sql_evolution.accounting import execution_usage, totals
from sql_evolution.artifacts import load_version, validate_version, version_hash
from sql_evolution.datasets import safe_id
from sql_evolution.evaluation import batch_solver_errors, is_solver_submission_failure
from sql_evolution.pi import ROOT, run_role
from sql_evolution.sql_server import DEFAULT_DATA


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def validate_context(context: dict) -> None:
    validate_version(context["version"])
    for key in ("max_tool_calls", "max_turns"):
        if type(context.get(key)) is not int or not 2 <= context[key] <= 100:
            raise ValueError(f"{key} must be between 2 and 100")
    if not context.get("cases") or not any(c["evaluation"].get("score") == 0 for c in context["cases"]):
        raise ValueError("At least one scored development failure is required")


def observation_provenance(origin):
    """Expose task lineage; retain reviewer answers and repair logs in evaluator artifacts."""
    if not isinstance(origin, dict) or origin.get('source') not in ('original', 'synthetic'):
        raise ValueError('Expected original or synthetic task provenance')
    lineage = {'source': origin['source']}
    if isinstance(origin.get('parent_failure_ids'), list):
        try:
            lineage['parent_failure_ids'] = [safe_id(i) for i in origin['parent_failure_ids']]
        except ValueError:
            pass  # Discard malformed optional metadata from legacy snapshots.
    iteration = origin.get('created_iteration')
    if type(iteration) is int and iteration >= 0:
        lineage['created_iteration'] = iteration
    sha = origin.get('agent_version')
    if isinstance(sha, str) and re.fullmatch(r'[0-9a-f]{64}', sha):
        lineage['agent_version'] = sha
    if origin.get('review_status') == 'admitted':
        lineage['review_status'] = 'admitted'
    return lineage


def load_observations(batch_dir: Path, *, max_tool_calls: int = 100, max_turns: int = 100) -> dict:
    """No references, gold SQL, raw reasoning or arbitrary filesystem access."""
    version = load_version(batch_dir / "agent-version.json")
    tasks = json.loads((batch_dir / "tasks.json").read_text())
    evaluations = read_jsonl(batch_dir / "evaluation.jsonl")
    by_id = {e["instance_id"]: e for e in evaluations}
    ids = [t["instance_id"] for t in tasks]
    if len(set(ids)) != len(ids) or len(by_id) != len(evaluations) or set(ids) != set(by_id):
        raise ValueError("Tasks and evaluations must match uniquely")
    if any(by_id[i].get("score") not in (0, 1) for i in ids):
        raise ValueError("Resolve evaluation infrastructure errors before optimization")
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    if manifest.get("agent_version_sha256") != version_hash(version):
        raise ValueError("Batch agent version hash mismatch")
    cases = []
    provenance = batch_dir / "provenance.json"
    origins = json.loads(provenance.read_text()) if provenance.exists() else {}
    failures = batch_solver_errors(batch_dir)
    for task in tasks:
        task_id = task["instance_id"]
        safe_id(task_id)
        directory = batch_dir / task_id
        snapshot = directory / "agent-version.json"
        if snapshot.exists() and version_hash(load_version(snapshot)) != version_hash(version):
            raise ValueError("Mixed solver versions in development batch")
        trace_path = directory / "sql-tools.jsonl"
        # Bound individual tool observations, preserving whether clipping occurred.
        trace = []
        for event_index, event in enumerate(read_jsonl(trace_path) if trace_path.exists() else []):
            raw = json.dumps(event.get("result"), ensure_ascii=False)
            trace.append({"event_id": str(event_index), "result_text": raw, "total_length": len(raw), "tool": event["tool"], "arguments": event.get("arguments"),
                          "isError": event.get("isError"), "result_excerpt": raw[:8000],
                          "excerpt_truncated": len(raw) > 8000})
        result_path = directory / "result.json"
        result = failures.get(task_id) or (json.loads(result_path.read_text()) if result_path.exists() else {})
        if result.get('status') == 'error' and not is_solver_submission_failure(result.get('error', '')):
            raise ValueError(f'Resolve solver infrastructure error before optimization: {task_id}')
        submission = batch_dir / "submissions" / f"{task_id}.sql"
        evaluation = {k: v for k, v in by_id[task_id].items()
                      if k in ("instance_id", "status", "score", "error", "row_count", "metric", "dataset_matches")}
        cases.append({"instance_id": task_id, "question": task["question"], "db": task["db"],
                      "input": (directory / "input.txt").read_text(),
                      "evaluation": evaluation, "solver_status": result.get("status"),
                      "solver_error": result.get("error"),
                      "submitted_sql": submission.read_text() if submission.exists() else None,
                      "trace": trace, "trace_status": "available" if trace_path.exists() else "missing",
                      "provenance": observation_provenance(origins.get(task_id, {"source": "original"}))})
    return {"version": version, "cases": cases,
            "max_tool_calls": max_tool_calls, "max_turns": max_turns}


def build_context(batch_dir: Path, *, max_tool_calls: int = 100, max_turns: int = 100) -> dict:
    context = load_observations(batch_dir, max_tool_calls=max_tool_calls, max_turns=max_turns)
    validate_context(context)
    return context


def compare_evaluations(before: list[dict], after: list[dict]) -> dict:
    old = {e["instance_id"]: e for e in before}
    new = {e["instance_id"]: e for e in after}
    if len(old) != len(before) or len(new) != len(after) or set(old) != set(new):
        raise ValueError("Gate requires the same unique task IDs")
    valid = all(e.get("score") in (0, 1) for e in before + after)
    fixed = sorted(i for i in old if old[i].get("score") == 0 and new[i].get("score") == 1)
    regressed = sorted(i for i in old if old[i].get("score") == 1 and new[i].get("score") == 0)
    return {"accepted": valid and bool(fixed) and not regressed,
            "fixed": fixed, "regressed": regressed, "valid_evaluation": valid,
            "before_correct": sum(e.get("score") == 1 for e in before),
            "after_correct": sum(e.get("score") == 1 for e in after), "total": len(old)}


async def optimize(batch_dir: Path, *, data_dir: Path = DEFAULT_DATA,
                   service_url: str = "http://127.0.0.1:8000", dry_run: bool = False,
                   output_dir: Path | None = None, langfuse: bool = False) -> dict:
    from sql_evolution.agent import run_sample, select_tasks, task_message
    import hashlib
    batch_dir = batch_dir.resolve()
    context = build_context(batch_dir)
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    # Replay must use the same data, task text, solver budgets and model settings.
    if hashlib.sha256((data_dir / "spider2-lite.jsonl").read_bytes()).hexdigest() != manifest["dataset_sha256"]:
        raise ValueError("Replay dataset differs from development batch")
    tasks = json.loads((batch_dir / "tasks.json").read_text())
    ids = [t["instance_id"] for t in tasks]
    if select_tasks(data_dir, ids=ids) != tasks:
        raise ValueError("Replay tasks differ from batch tasks")
    for case, task in zip(context["cases"], tasks):
        expected = task_message(task, data_dir) + f"\n\nBudget: {manifest['max_tool_calls']} tool calls, {manifest['max_turns']} assistant turns."
        if expected != case["input"]:
            raise ValueError("Replay task documentation or budget differs")
    import tomllib
    runtime = tomllib.loads((ROOT / ".pi/roles.toml").read_text())["runtime"]
    for task in tasks:
        source = batch_dir / task["instance_id"] / "manifest.json"
        if not source.exists() or json.loads(source.read_text())["runtime"] != runtime:
            raise ValueError("Replay requires unchanged solver runtime and recorded manifests")
        if json.loads(source.read_text()).get("extension_sha256") != hashlib.sha256((ROOT / ".pi/sql-tools.mjs").read_bytes()).hexdigest():
            raise ValueError("Replay requires unchanged SQL tool implementations")
    directory = (output_dir or ROOT / "runs" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-optimization-{uuid4().hex[:8]}").resolve()
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "context.json").write_text(json.dumps(context, ensure_ascii=False, indent=2))
    report = {"source_batch": str(batch_dir), "run_dir": str(directory),
              "parent_sha256": version_hash(context["version"]), "status": "prepared"}
    (directory / "report.json").write_text(json.dumps(report, indent=2))
    if dry_run:
        return report
    try:
        index = [{"instance_id": c["instance_id"], "evaluation": c["evaluation"],
                  "solver_status": c["solver_status"]} for c in context["cases"]]
        message = "Improve the solver version below. Read failing cases with read_case; inspect successful cases when useful.\n" + json.dumps({"version": context["version"], "cases": index}, ensure_ascii=False)
        result = await run_role("optimizer", message, run_dir=directory / "optimizer",
                                optimizer_context=context, langfuse=langfuse)
        candidate = load_version(directory / "optimizer/candidate.json")
        (directory / "candidate.json").write_text(json.dumps(candidate, ensure_ascii=False, indent=2))
        report.update(candidate_sha256=version_hash(candidate), optimizer_usage=result.get("usage", {}),
                      creation_cost=totals([execution_usage(result)]))
        old = json.dumps(context["version"], ensure_ascii=False, indent=2).splitlines(True)
        new = json.dumps(candidate, ensure_ascii=False, indent=2).splitlines(True)
        (directory / "changes.diff").write_text("".join(difflib.unified_diff(old, new, fromfile="parent", tofile="candidate")))
        if candidate == context["version"]:
            report["status"] = "unchanged"
            return report
        summary = await run_sample(data_dir=data_dir, service_url=service_url,
            ids=ids, max_tool_calls=manifest["max_tool_calls"], max_turns=manifest["max_turns"],
            output_dir=directory / "validation", agent_version=candidate, langfuse=langfuse)
        gate = compare_evaluations(read_jsonl(batch_dir / "evaluation.jsonl"),
                                   read_jsonl(Path(summary["batch_dir"]) / "evaluation.jsonl"))
        status = "accepted" if gate["accepted"] else "rejected"
        report.update(gate=gate, status=status if gate["valid_evaluation"] else "incomplete")
        return report
    except BaseException as exc:
        report.update(status="error", error=str(exc) or type(exc).__name__)
        raise
    finally:
        (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--service-url", default="http://127.0.0.1:8000")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--langfuse", action="store_true")
    args = parser.parse_args()
    try:
        report = asyncio.run(optimize(args.batch_dir, data_dir=args.data_dir,
            service_url=args.service_url, dry_run=args.dry_run, langfuse=args.langfuse))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["status"] == "incomplete":
            sys.exit(1)
    except (ValueError, RuntimeError, OSError, TimeoutError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
