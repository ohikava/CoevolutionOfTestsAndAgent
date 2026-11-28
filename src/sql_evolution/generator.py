"""Generate execution-checked development candidates from an accepted optimization."""

import argparse
import asyncio
from datetime import datetime, timezone
import difflib
import hashlib
import json
import re
from pathlib import Path
import sqlite3
import sys
from uuid import uuid4

from sql_evolution.artifacts import load_version, validate_version, version_hash
from sql_evolution.datasets import digest
from sql_evolution.evaluation import compare_rows
from sql_evolution.optimizer import observation_provenance, validate_context as validate_optimizer_context
from sql_evolution.pi import ROOT, run_role
from sql_evolution.range_validation import require_no_range
from sql_evolution.sql_server import DatabaseService, DEFAULT_DATA


class DatabaseChangedError(ValueError):
    """The task database no longer matches the generation context."""


def question_key(question: str) -> str:
    # Explicit shared whitespace alphabet, identical to generator-tools.mjs.
    whitespace = r"[\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+"
    return re.sub(whitespace, " ", question.lower()).strip(" ").rstrip(".?!")


def admission_id(event_id, candidate):
    return 'syn-' + digest([event_id, digest(candidate)])[:24]


def validate_context(context: dict) -> None:
    from sql_evolution.agent import validate_sql_context
    validate_optimizer_context(context)
    validate_version(context["candidate"])
    validate_sql_context({"url": context["url"], "db": "assigned",
                          "max_tool_calls": context["max_tool_calls"], "max_turns": context["max_turns"]})
    if type(context.get("count")) is not int or not 1 <= context["count"] <= 20:
        raise ValueError("count must be between 1 and 20")
    failures = {c["instance_id"] for c in context["cases"] if c["evaluation"]["score"] == 0}
    source_failures = set(context.get("source_failure_ids", failures))
    evidence = context["optimization"].get("evidence_ids", [])
    if not failures <= source_failures or not evidence or not set(evidence) <= source_failures:
        raise ValueError("Optimization evidence must refer to source development failures")


def build_context(optimization_dir: Path, *, data_dir: Path = DEFAULT_DATA,
                  service_url: str = "http://127.0.0.1:8000", count: int = 5,
                  max_tool_calls: int = 100, max_turns: int = 100) -> dict:
    report = json.loads((optimization_dir / "report.json").read_text())
    if report.get("status") not in ("accepted", "applied", "unchanged"):
        raise ValueError("Generator requires an accepted optimization")
    source = json.loads((optimization_dir / "context.json").read_text())
    for case in source["cases"]:
        if "provenance" in case:
            case["provenance"] = observation_provenance(case["provenance"])
    candidate = load_version(optimization_dir / "candidate.json")
    if (report.get("parent_sha256") != version_hash(source["version"])
            or report.get("candidate_sha256") != version_hash(candidate)):
        raise ValueError("Optimization version hash mismatch")
    # Consume only the saved development context, never holdout or benchmark references.
    context = {**source, "candidate": candidate,
        "optimization": json.loads((optimization_dir / "optimizer/optimization.json").read_text()),
        "url": service_url.rstrip("/"), "count": count,
        "max_tool_calls": max_tool_calls, "max_turns": max_turns}
    old = json.dumps(source["version"], ensure_ascii=False, indent=2).splitlines(True)
    new = json.dumps(candidate, ensure_ascii=False, indent=2).splitlines(True)
    context["changes"] = "".join(difflib.unified_diff(old, new, fromfile="parent", tofile="candidate"))
    # Deduplicate against the development batch only; do not inspect holdout questions.
    context["existing_questions"] = [c["question"] for c in source["cases"]]
    validate_context(context)
    service = DatabaseService(data_dir)
    context["databases"] = sorted({c["db"] for c in context["cases"]})
    context["database_sha256"] = {db: hashlib.sha256(service.paths[db].read_bytes()).hexdigest()
                                    for db in context["databases"]}
    return context


def validate_candidates(candidates: list[dict], context: dict, service: DatabaseService) -> list[dict]:
    """Independent local checks; SQL executability does not certify question semantics."""
    if not isinstance(candidates, list) or len(candidates) != context["count"]:
        raise ValueError("Generator must produce exactly count candidates")
    for db, digest in context["database_sha256"].items():
        with service.paths[db].open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise DatabaseChangedError("Database changed during generation")
    seen = {question_key(q) for q in context["existing_questions"]}
    failures = {c["instance_id"]: c for c in context["cases"] if c["evaluation"]["score"] == 0}
    validated = []
    fields = {"question", "db", "reference_sql", "counterexample_sql", "parent_failure_ids",
              "targeted_change", "failure_hypothesis", "reference_explanation", "difficulty"}
    for case in candidates:
        if not isinstance(case, dict) or set(case) - {"fixture", "range_check"} != fields:
            raise ValueError("Invalid candidate fields")
        fixture = case.get("fixture")
        if "fixture" in case and not isinstance(fixture, list):
            raise ValueError("Invalid mutation fixture")
        for key in fields - {"parent_failure_ids"}:
            if not isinstance(case[key], str) or not case[key].strip() or len(case[key]) > 60000:
                raise ValueError(f"Invalid candidate text: {key}")
        parents = case["parent_failure_ids"]
        if (not isinstance(parents, list) or not parents or any(not isinstance(i, str) for i in parents)
                or len(set(parents)) != len(parents) or not set(parents) <= failures.keys()):
            raise ValueError("Unknown parent development failure")
        if case["db"] not in context["databases"] or any(failures[i]["db"] != case["db"] for i in parents):
            raise ValueError("Candidate must use its parent failure database")
        if "range_check" not in case:
            require_no_range(case["reference_sql"], service.range_schema(case["db"]))
        if case["difficulty"] not in ("easy", "medium", "hard"):
            raise ValueError("Invalid difficulty")
        key = question_key(case["question"])
        if not key:
            raise ValueError("Candidate needs a nonempty normalized question")
        if key in seen:
            raise ValueError("Duplicate development question")
        seen.add(key)
        gold = service.query_cases(case["db"], case["reference_sql"], fixture)
        wrong = service.query_cases(case["db"], case["counterexample_sql"], fixture)
        if any(result["truncated"] for result in gold + wrong):
            raise ValueError("All results must fit 1000 rows")
        if fixture is None and not gold[0]["rows"]:
            raise ValueError("Reference must be nonempty without a mutation fixture")
        if compare_rows(gold[-1], wrong[-1]):
            target = "the fixture" if fixture is not None else "actual data"
            raise ValueError(f"Counterexample does not distinguish this case on {target}")
        record = {**case, "validation_status": "pending_semantic_review",
                  "reference_execution": gold[0], "counterexample_execution": wrong[0]}
        if fixture is not None:
            record.update(fixture_reference_execution=gold[1], fixture_counterexample_execution=wrong[1])
        if "range_check" in case:
            checked_range = service.check_range(case["db"], case["reference_sql"], fixture, case["range_check"],
                                                reference=gold[-1])
            record.update(range_coverage=checked_range["coverage"],
                          unfiltered_fixture_execution=checked_range["unfiltered"])
        validated.append(record)
    return validated


async def generate(optimization_dir: Path, *, data_dir: Path = DEFAULT_DATA,
                   service_url: str = "http://127.0.0.1:8000", count: int = 5,
                   max_tool_calls: int = 100, max_turns: int = 100,
                   dry_run: bool = False, output_dir: Path | None = None,
                   langfuse: bool = False, focus_ids: list[str] | None = None) -> dict:
    optimization_dir = optimization_dir.resolve()
    context = build_context(optimization_dir, data_dir=data_dir, service_url=service_url,
                            count=count, max_tool_calls=max_tool_calls, max_turns=max_turns)
    if focus_ids is not None:
        failures = {c["instance_id"] for c in context["cases"] if c["evaluation"]["score"] == 0}
        if not focus_ids or len(set(focus_ids)) != len(focus_ids) or not set(focus_ids) <= failures:
            raise ValueError("focus_ids must select unique source development failures")
        # The optimizer's evidence describes the completed update. A user may
        # choose a different real failure as the parent of the next task.
        context["source_failure_ids"] = sorted(failures)
        context["cases"] = [c for c in context["cases"] if c["instance_id"] in focus_ids]
        context["databases"] = sorted({c["db"] for c in context["cases"]})
        context["database_sha256"] = {db: context["database_sha256"][db] for db in context["databases"]}
        validate_context(context)
    directory = (output_dir or ROOT / "runs" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-generation-{uuid4().hex[:8]}").resolve()
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "context.json").write_text(json.dumps(context, ensure_ascii=False, indent=2))
    report = {"source_optimization": str(optimization_dir), "run_dir": str(directory),
              "candidate_sha256": version_hash(context["candidate"]), "requested": count,
              "status": "prepared", "database_sha256": context["database_sha256"], "focus_ids": focus_ids}
    try:
        if dry_run:
            return report
        message = "Generate new development tasks from this accepted optimizer change.\n" + json.dumps({
            "changes": context["changes"], "optimization": context["optimization"],
            "cases": [{k: c[k] for k in ("instance_id", "db", "question", "evaluation")} for c in context["cases"]],
            "focus_ids": focus_ids, "count": count, "max_tool_calls": max_tool_calls, "max_turns": max_turns}, ensure_ascii=False)
        result = await run_role("generator", message, run_dir=directory / "generator",
                                generator_context=context, langfuse=langfuse)
        candidates = json.loads((directory / "generator/candidates.json").read_text())
        checked = validate_candidates(candidates, context, DatabaseService(data_dir))
        tasks, references = [], []
        for index, case in enumerate(checked, 1):
            task_id = f"synth-{directory.name}-{index:03}"
            tasks.append({"instance_id": task_id, "db": case["db"], "question": case["question"]})
            references.append({"instance_id": task_id, **case})
        # Only tasks.json may be passed to the solver. References are reviewer-only.
        (directory / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=2))
        (directory / "references.json").write_text(json.dumps(references, ensure_ascii=False, indent=2))
        report.update(status="pending_semantic_review", generated=len(tasks), usage=result.get("usage", {}))
        return report
    except BaseException as exc:
        report.update(status="error", error=str(exc) or type(exc).__name__)
        raise
    finally:
        (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optimization_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--service-url", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--focus-ids", nargs="+", help="Limit generation to selected source failures")
    parser.add_argument("--max-tool-calls", type=int, default=100)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--langfuse", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(generate(**vars(args))), ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, OSError, TimeoutError, KeyError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
