"""Execution scoring for benchmark and synthetic tasks (no model/API calls).

The column-wise metric follows data's evaluation_suite/evaluate.py, including
extra predicted columns and NULL-to-zero normalization. It is not row equality.
"""

import argparse
from collections import Counter
from contextlib import closing
import csv
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import time

from sql_evolution.diagnostics import spider_table_diagnostics, spider_value_equal
from sql_evolution.sql_server import DatabaseService, DEFAULT_DATA

METRIC = "spider2-lite-column-v1"
SYNTHETIC_METRIC = "synthetic-whole-row-multiset-v1"
FIXTURE_METRIC = "synthetic-mutation-fixture-v2"
# CSV NA spellings used by the benchmark's pandas reader.
NA_VALUES = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN",
             "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN",
             "None", "n/a", "nan", "null"}


def compare_rows(pred: dict, gold: dict) -> bool:
    """Keep column positions, NULLs and duplicate rows. Ignore row order and aliases."""
    if pred['truncated'] or gold['truncated']:
        raise ValueError('Truncated results cannot be scored')

    def rows(result):
        # SQLite integers and reals compare numerically. Decode the HTTP blob wrapper
        # so row keys also keep binary values distinct from their text representation.
        return Counter(tuple(bytes.fromhex(value['hex']) if isinstance(value, dict) else value
                             for value in row) for row in result['rows'])

    return len(pred['columns']) == len(gold['columns']) and rows(pred) == rows(gold)


def compare_cases(predictions, references):
    return [not pred['truncated'] and compare_rows(pred, ref)
            for pred, ref in zip(predictions, references, strict=True)]


def _columns(rows: list[list[str]], width: int) -> list[list]:
    columns = []
    for index in range(width):
        values = [None if row[index] in NA_VALUES else row[index] for row in rows]
        try:
            numeric = [None if v is None else float(v) for v in values]
            # Preserve integer spelling for the benchmark's string-based sorting.
            if all(v is not None and re.fullmatch(r"[+-]?\d+", v) for v in values):
                values = [int(v) for v in values]
            else:
                values = numeric
        except ValueError:
            pass
        columns.append([0 if v is None else v for v in values])
    return columns


def read_table(stream) -> list[list]:
    rows = list(csv.reader(stream))
    if not rows or not rows[0]:
        raise ValueError("CSV must contain a header")
    width = len(rows[0])
    body = [row for row in rows[1:] if row]
    if any(len(row) != width for row in body):
        raise ValueError("CSV rows have inconsistent widths")
    return _columns(body, width)


def compare_tables(pred: list[list], gold: list[list], condition_cols=None,
                   ignore_order: bool = False) -> bool:
    """Benchmark column matching; names and extra predicted columns are ignored."""
    def matches(left, right):
        if len(left) != len(right):
            return False
        if ignore_order:
            key = lambda v: (v is None, str(v), isinstance(v, (int, float)))
            left, right = sorted(left, key=key), sorted(right, key=key)
        return all(spider_value_equal(a, b) for a, b in zip(left, right))

    selected = [gold[i] for i in condition_cols] if condition_cols else gold
    return all(any(matches(column, candidate) for candidate in pred) for column in selected)


def is_solver_submission_failure(error):
    """Recognize the runner's explicit budget and missing-submission messages."""
    message = str(error).strip().lower().removesuffix('.')
    if message in ('agent finished without submitting sql', 'agent finished without submitting sql via submit_sql',
                   'pi completed without a text answer'):
        return True
    return re.fullmatch(r'(?:(?:sql )?tool(?: call)? |turn )?budget exhausted(?: \(\d+\))?', message) is not None


def solver_error_evaluation(task_id, error, metric=METRIC):
    message = str(error) or type(error).__name__
    solver_failure = is_solver_submission_failure(error)
    return dict(instance_id=task_id, metric=metric, error=message,
                status='missing_submission' if solver_failure else 'evaluation_error',
                score=0 if solver_failure else None)


def batch_solver_errors(run_dir):
    path = run_dir / 'results.jsonl'
    if not path.is_file():
        return {}
    with path.open() as stream:
        records = (json.loads(line) for line in stream if line.strip())
        return {r['instance_id']: r for r in records if r.get('status') == 'error'}


def summarize(results: list[dict], *, selected: int | None = None) -> dict:
    total = len(results) if selected is None else selected
    correct = sum(r["status"] == "correct" for r in results)
    complete = bool(total) and len(results) == total and all(r.get('score') in (0, 1) for r in results)
    return {"metric": METRIC, "total": total, "correct": correct,
            "accuracy": correct / total if complete else None,
            "statuses": dict(Counter(r["status"] for r in results)),
            "correctness_evaluated": complete}


class Evaluator:
    def __init__(self, data_dir: Path = DEFAULT_DATA, *, timeout_seconds: float = 60,
                 max_rows: int = 100_000):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
        if type(max_rows) is not int or max_rows < 1:
            raise ValueError("max_rows must be a positive integer")
        self.data_dir = data_dir.resolve()
        self.service = DatabaseService(self.data_dir)
        self.tasks = {t["instance_id"]: t for t in map(json.loads,
            (self.data_dir / "spider2-lite.jsonl").read_text().splitlines())
            if t["instance_id"].startswith("local")}
        self.gold_dir = self.data_dir / "evaluation_suite/gold"
        self.standards = {t["instance_id"]: t for t in map(json.loads,
            (self.gold_dir / "spider2lite_eval.jsonl").read_text().splitlines())}
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows

    def references(self, task_id: str):
        if task_id not in self.tasks:
            raise ValueError(f"Unknown SQLite task: {task_id}")
        standard = self.standards[task_id]
        folder = self.gold_dir / "exec_result"
        single = folder / f"{task_id}.csv"
        paths = [single] if single.is_file() else sorted(
            p for p in folder.glob(f"{task_id}_*.csv")
            if re.fullmatch(re.escape(task_id) + r"_[a-z]\.csv", p.name))
        if not paths:
            raise ValueError(f"No gold CSV for {task_id}")
        conditions = standard.get("condition_cols")
        if conditions in (None, [], [[]], [None]):
            conditions = [[] for _ in paths]
        elif not any(isinstance(c, list) for c in conditions):
            conditions = [conditions for _ in paths]
        if len(conditions) != len(paths):
            raise ValueError(f"Gold alternatives and condition_cols disagree for {task_id}")
        references = []
        for path, cols in zip(paths, conditions):
            with path.open(newline="", encoding="utf-8-sig") as stream:
                table = read_table(stream)
            if cols and any(type(c) is not int or not 0 <= c < len(table) for c in cols):
                raise ValueError(f"Invalid condition_cols for {path.name}")
            references.append((path, table, cols))
        return standard, references

    def _execute(self, db: str, sql: str):
        started = time.monotonic()
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                   sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        with closing(self.service.connect(db)) as conn:
            conn.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed
                                else sqlite3.SQLITE_DENY)
            conn.set_progress_handler(
                lambda: int(time.monotonic() - started > self.timeout_seconds), 1000)
            cursor = conn.execute(sql)
            if cursor.description is None:
                raise ValueError("SQL must return a table")
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow([c[0] for c in cursor.description])
            count = 0
            for row in cursor:
                count += 1
                if time.monotonic() - started > self.timeout_seconds:
                    raise TimeoutError("SQL evaluation timed out")
                if count > self.max_rows:
                    raise OverflowError(f"Result exceeds {self.max_rows} rows; not scored")
                writer.writerow(row)
        buffer.seek(0)
        return read_table(buffer), count

    def evaluate(self, task_id: str, sql: str | None) -> dict:
        result = {"instance_id": task_id, "metric": METRIC, "score": None}
        try:
            standard, references = self.references(task_id)
        except (KeyError, ValueError, OSError, csv.Error) as exc:
            return dict(result, status="evaluation_error", error=str(exc))
        if not sql or not sql.strip():
            return dict(result, status="missing_submission", score=0)
        match = re.fullmatch(r"\s*```(?:sql)?\s*\n(.*?)\n```\s*", sql, re.DOTALL | re.IGNORECASE)
        sql = match.group(1) if match else sql
        try:
            pred, row_count = self._execute(self.tasks[task_id]["db"], sql)
        except OverflowError as exc:
            if all(len(table[0]) <= self.max_rows for _, table, _ in references):
                return dict(result, status="incorrect", score=0,
                            error="Result has more rows than every gold CSV")
            return dict(result, status="evaluation_error", error=str(exc))
        except (sqlite3.Error, ValueError, TimeoutError) as exc:
            return dict(result, status="execution_error", score=0, error=str(exc))
        ignore_order = standard.get("ignore_order", False)
        result['diagnostics'] = {'spider': spider_table_diagnostics(pred, references, ignore_order)}
        for path, gold, cols in references:
            if compare_tables(pred, gold, cols, ignore_order):
                return dict(result, status="correct", score=1, row_count=row_count,
                            matched_gold=path.name)
        return dict(result, status="incorrect", score=0, row_count=row_count,
                    error="Result does not match any gold CSV")


def evaluate_run(run_dir: Path, *, data_dir: Path = DEFAULT_DATA,
                 timeout_seconds: float = 60, max_rows: int = 100_000) -> dict:
    """Score every selected task, including missing submissions, into separate files."""
    evaluator = Evaluator(data_dir, timeout_seconds=timeout_seconds, max_rows=max_rows)
    tasks = json.loads((run_dir / "tasks.json").read_text())
    failures = batch_solver_errors(run_dir)
    manifest_path = run_dir / 'manifest.json'
    sample_run = manifest_path.is_file() and 'batch_id' in json.loads(manifest_path.read_text())
    results = []
    for task in tasks:
        task_id = task["instance_id"]
        if task_id not in evaluator.tasks:
            raise ValueError(f"Unknown SQLite task: {task_id}")
        path = run_dir / "submissions" / f"{task_id}.sql"
        if path.is_file():
            results.append(evaluator.evaluate(task_id, path.read_text()))
            continue
        outcome = failures.get(task_id)
        if outcome is None and (result_path := run_dir / task_id / "result.json").is_file():
            outcome = json.loads(result_path.read_text())
        if outcome and outcome.get('status') == 'error':
            results.append(solver_error_evaluation(task_id, outcome.get('error', 'Unknown solver error')))
        elif sample_run:
            results.append(dict(instance_id=task_id, metric=METRIC, status='evaluation_error',
                                score=None, error='No completed solver submission or recorded solver failure'))
        else:
            results.append(evaluator.evaluate(task_id, None))
    summary = summarize(results)
    (run_dir / "evaluation.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    (run_dir / "evaluation-summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Batch directory containing tasks.json and submissions/")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--timeout-seconds", type=float, default=60)
    parser.add_argument("--max-rows", type=int, default=100_000)
    args = parser.parse_args()
    try:
        summary = evaluate_run(args.run_dir, data_dir=args.data_dir,
                               timeout_seconds=args.timeout_seconds, max_rows=args.max_rows)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(summary, indent=2))
    if not summary["correctness_evaluated"]:
        parser.exit(1)


if __name__ == "__main__":
    main()
