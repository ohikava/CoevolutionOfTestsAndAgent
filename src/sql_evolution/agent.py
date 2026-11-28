"""Run a reproducible Spider 2.0-Lite SQLite sample through Pi and SQL tools."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import uuid4

from sql_evolution.accounting import token_breakdown
from sql_evolution.pi import ROOT, run_role
from sql_evolution.sql_server import DEFAULT_DATA
from sql_evolution.evaluation import Evaluator, solver_error_evaluation, summarize


def validate_sql_context(context: dict) -> None:
    url = urlsplit(context.get("url", ""))
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost")
            or url.username or url.password or url.query or url.fragment or url.path not in ("", "/")):
        raise ValueError("SQL service URL must be a local HTTP origin")
    if not isinstance(context.get("db"), str) or not context["db"]:
        raise ValueError("An assigned database is required")
    if "fixture" in context and (not isinstance(context["fixture"], list) or not context["fixture"]):
        raise ValueError("The assigned synthetic database must contain a fixture")
    for key in ("max_tool_calls", "max_turns"):
        if type(context.get(key)) is not int or not 1 <= context[key] <= 100:
            raise ValueError(f"{key} must be between 1 and 100")


def select_tasks(data_dir: Path, *, limit: int | None = 5,
                 ids: list[str] | None = None, seed: int = 42) -> list[dict]:
    tasks = [json.loads(line) for line in (data_dir / "spider2-lite.jsonl").read_text().splitlines()
             if line.strip()]
    local = sorted((t for t in tasks if t["instance_id"].startswith("local")),
                   key=lambda t: t["instance_id"])
    if ids is not None:
        by_id = {t["instance_id"]: t for t in local}
        if not ids or len(set(ids)) != len(ids) or any(i not in by_id for i in ids):
            raise ValueError("IDs must be unique SQLite task IDs from spider2-lite.jsonl")
        return [by_id[i] for i in ids]
    if limit is None:
        return local
    if not 1 <= limit <= len(local):
        raise ValueError(f"limit must be between 1 and {len(local)}")
    return random.Random(seed).sample(local, limit)


def task_message(task: dict, data_dir: Path, *, synthetic_database: bool = False) -> str:
    """Only task-provided information, never gold SQL, result tables or oracle tables."""
    parts = [f"Task ID: {task['instance_id']}", "Dialect: SQLite",
             f"Assigned database: {task['db']}", f"Question: {task['question']}"]
    if synthetic_database:
        parts.append("Your SQL tools use the synthetic database assigned to this question.")
    if task.get("external_knowledge"):
        doc_dir = (data_dir / "resource/documents").resolve()
        doc = (doc_dir / task["external_knowledge"]).resolve()
        if not doc.is_relative_to(doc_dir):
            raise ValueError("External documentation must be inside resource/documents")
        parts.append(f"Task documentation ({doc.name}):\n{doc.read_text()}")
    parts.append("Use get_schema and execute_sql to investigate. Finish by calling submit_sql "
                 "with your final SQL solution. Do not finish with prose alone.")
    return "\n\n".join(parts)


async def run_sample(*, data_dir: Path = DEFAULT_DATA, service_url: str = "http://127.0.0.1:8000",
                     limit: int | None = 5, ids: list[str] | None = None, seed: int = 42,
                     max_tool_calls: int = 100, max_turns: int = 100,
                     dry_run: bool = False, langfuse: bool = False,
                     output_dir: Path | None = None, agent_version: dict | None = None) -> dict:
    from sql_evolution.artifacts import current_version, validate_version, version_hash
    agent_version = validate_version(agent_version) if agent_version is not None else current_version(ROOT)
    data_dir = data_dir.resolve()
    tasks = select_tasks(data_dir, limit=limit, ids=ids, seed=seed)
    contexts = [{"db": t["db"], "url": service_url.rstrip("/"),
                 "max_tool_calls": max_tool_calls, "max_turns": max_turns} for t in tasks]
    for context in contexts:
        validate_sql_context(context)
    # Prepare all task context before spending tokens; fail early for missing documents.
    messages = [task_message(t, data_dir) +
                f"\n\nBudget: {max_tool_calls} tool calls, {max_turns} assistant turns."
                for t in tasks]
    evaluator = None
    if not dry_run:
        evaluator = Evaluator(data_dir)
        for task in tasks:
            evaluator.references(task["instance_id"])
        import os
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise ValueError("Set OPENROUTER_API_KEY (use uv run --env-file .env)")
        with urlopen(contexts[0]["url"] + "/health", timeout=5) as response:
            if json.load(response).get("read_only") is not True:
                raise ValueError("SQL service must report read_only=true")
        with urlopen(contexts[0]["url"] + "/databases", timeout=5) as response:
            available = {r["db"] for r in json.load(response)["databases"]}
        if any(t["db"] not in available for t in tasks):
            raise ValueError("SQL service does not contain all selected databases")
    batch_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-sample-{uuid4().hex[:8]}"
    batch_dir = (output_dir or ROOT / "runs" / batch_id).resolve()
    batch_dir.mkdir(parents=True, exist_ok=False)
    (batch_dir / "submissions").mkdir()
    manifest = {"batch_id": batch_id, "seed": seed, "task_ids": [t["instance_id"] for t in tasks],
                "dataset_sha256": hashlib.sha256((data_dir / "spider2-lite.jsonl").read_bytes()).hexdigest(),
                "sql_service": service_url, "max_tool_calls": max_tool_calls,
                "max_turns": max_turns, "dry_run": dry_run,
                "agent_version_sha256": version_hash(agent_version),
                "created_at": datetime.now(timezone.utc).isoformat()}
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (batch_dir / "agent-version.json").write_text(json.dumps(agent_version, ensure_ascii=False, indent=2))
    (batch_dir / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=2))
    results = []
    summary = {"batch_dir": str(batch_dir), "selected": len(tasks), "dry_run": dry_run}
    try:
        for index, (task, message, context) in enumerate(zip(tasks, messages, contexts), 1):
            task_id = task["instance_id"]
            print(f"[{index}/{len(tasks)}] {task_id} ({task['db']})", flush=True)
            task_dir = batch_dir / task_id
            record = {"instance_id": task_id, "db": task["db"], "run_dir": str(task_dir)}
            if dry_run:
                task_dir.mkdir()
                (task_dir / "input.txt").write_text(message)
                (task_dir / "sql-context.json").write_text(json.dumps(context, indent=2))
                record["status"] = "prepared"
            else:
                try:
                    result = await run_role("agent", message, sql_context=context,
                                            run_dir=task_dir, langfuse=langfuse, agent_version=agent_version)
                    record.update(result)
                    (batch_dir / "submissions" / f"{task_id}.sql").write_text(result["answer"] + "\n")
                except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
                    if (task_dir / "result.json").is_file():
                        record.update(json.loads((task_dir / "result.json").read_text()))
                    record.update(status="error", error=str(exc) or type(exc).__name__)
                    evaluation = solver_error_evaluation(task_id, exc)
                else:
                    evaluation = evaluator.evaluate(task_id, result["answer"])
                record["evaluation"] = evaluation
                with (batch_dir / "evaluation.jsonl").open("a") as output:
                    output.write(json.dumps(evaluation, ensure_ascii=False) + "\n")
                if task_dir.is_dir():
                    (task_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2))
                print(f"  {record['status']}" + (f": {record['error']}" if 'error' in record else ''), flush=True)
            results.append(record)
            with (batch_dir / "results.jsonl").open("a") as output:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        summary["finished"] = len(results)
        summary["statuses"] = dict(Counter(r["status"] for r in results))
        evaluations = [r["evaluation"] for r in results if "evaluation" in r]
        scoring = summarize(evaluations, selected=len(tasks))
        summary["correctness_evaluated"] = scoring["correctness_evaluated"]
        if not dry_run:
            summary["evaluation"] = scoring
            (batch_dir / "evaluation-summary.json").write_text(json.dumps(scoring, indent=2))
        summary["total_tokens"] = sum(r.get("usage", {}).get("totalTokens", 0) for r in results)
        summary["token_breakdown"] = token_breakdown(results)
        summary["cost_usd"] = sum(r.get("usage", {}).get("cost", {}).get("total", 0) for r in results)
        (batch_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="Random sample size (default 5)")
    selection.add_argument("--ids", nargs="+", help="Explicit local task IDs")
    selection.add_argument("--all", action="store_true", help="Run all 135 SQLite tasks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--service-url", default="http://127.0.0.1:8000")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--max-tool-calls", type=int, default=100)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--agent-version", type=Path, help="Text-only solver version JSON")
    parser.add_argument("--langfuse", action="store_true")
    args = parser.parse_args()
    try:
        from sql_evolution.artifacts import load_version
        result = asyncio.run(run_sample(data_dir=args.data_dir, service_url=args.service_url,
            limit=None if args.all else (args.limit if args.limit is not None else 5),
            ids=args.ids, seed=args.seed, max_tool_calls=args.max_tool_calls,
            max_turns=args.max_turns, dry_run=args.dry_run, langfuse=args.langfuse,
            agent_version=load_version(args.agent_version) if args.agent_version else None))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["statuses"].get("error") or (not args.dry_run and not result["correctness_evaluated"]):
            sys.exit(1)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()


async def run_batch(tasks, reference_store, **kwargs):
    """Common mixed-source evaluator (run_sample remains the benchmark adapter)."""
    from sql_evolution.batch import run_batch as mixed_batch
    return await mixed_batch(tasks, reference_store, **kwargs)
