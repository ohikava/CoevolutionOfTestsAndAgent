"""Evaluator-only checks of result tables. No model inputs or scores are produced here."""
import math
import sqlite3


def spider_value_equal(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, abs_tol=1e-2)
    return a == b


class _SearchLimit(Exception):
    pass


class _Budget:
    """Shared per submission across projections and gold alternatives."""
    def __init__(self):
        self.remaining = 500_000

    def spend(self, count):
        self.remaining -= count
        if self.remaining < 0:
            raise _SearchLimit


def _has_row_bijection(edges, budget):
    """Each bit marks an allowed predicted row. Repeated rows retain separate indices."""
    owner = [-1] * len(edges)

    def assign(i, seen):
        options = edges[i]
        while options:
            budget.spend(1)
            bit = options & -options
            options ^= bit
            j = bit.bit_length() - 1
            if j not in seen:
                seen.add(j)
                if owner[j] < 0 or assign(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return all(assign(i, set()) for i in sorted(range(len(edges)), key=lambda i: edges[i].bit_count()))


def _column_options(gold_column, pred, ignore_order, budget):
    n = len(gold_column)
    options = []
    for j, column in enumerate(pred):
        if ignore_order:
            # One mask per distinct value also reduces work on categorical columns.
            masks = {}
            for value in gold_column:
                if value not in masks:
                    budget.spend(n)
                    masks[value] = sum(1 << k for k, x in enumerate(column) if spider_value_equal(value, x))
            edges = [masks[x] for x in gold_column]
        else:
            budget.spend(n)
            edges = [1 << k if spider_value_equal(x, y) else 0
                     for k, (x, y) in enumerate(zip(gold_column, column))]
        if all(edges):
            options.append((j, edges))
    return options


def _joint_rows(pred, gold, indices, ignore_order, options, budget):
    n = len(gold[0])
    if n != len(pred[0]):
        return 'mismatch', 'row_count'
    if len(set(indices)) > len(pred):
        return 'mismatch', 'missing_columns'
    if not n:
        return 'inconclusive', 'empty_results'
    if n > 128 or max(len(pred), len(indices)) > 32:
        return 'inconclusive', 'size_limit'
    try:
        for k in indices:
            if k not in options:
                options[k] = _column_options(gold[k], pred, ignore_order, budget)
            if not options[k]:
                return 'mismatch', 'missing_column_values'
        ordered = sorted(set(indices), key=lambda k: len(options[k]))

        def search(depth, edges, used):
            if depth == len(ordered):
                return not ignore_order or _has_row_bijection(edges, budget)
            for j, mask in options[ordered[depth]]:
                budget.spend(1)
                if j in used:
                    continue
                budget.spend(n)
                compatible = [a & b for a, b in zip(edges, mask)]
                if all(compatible) and search(depth + 1, compatible, used | {j}):
                    return True
            return False

        if search(0, [(1 << n) - 1] * n, set()):
            return 'match', None
        return 'mismatch', 'no_consistent_projection'
    except _SearchLimit:
        return 'inconclusive', 'work_limit'
    except OverflowError:
        return 'inconclusive', 'numeric_range'


def spider_table_diagnostics(pred, references, ignore_order):
    """Match selected or all gold columns, permitting extra/reordered predicted columns.

    One injective column mapping must work for all rows. When order is ignored,
    rows must admit a single bijection under the benchmark's cell tolerance.
    The inputs already have the evaluator's CSV normalization (including NULL to 0).
    """
    budget = _Budget()
    alternatives = []
    for path, gold, condition in references:
        every = list(range(len(gold)))
        indices = list(condition or every)
        options = {}
        required = _joint_rows(pred, gold, indices, ignore_order, options, budget)
        full = required if indices == every else _joint_rows(pred, gold, every, ignore_order, options, budget)
        alternatives.append(dict(gold=path.name, condition_cols=indices, gold_columns=len(gold),
                                 gold_rows=len(gold[0]), required_rows=required[0], required_reason=required[1],
                                 full_rows=full[0], full_reason=full[1]))
    result = dict(predicted_columns=len(pred), predicted_rows=len(pred[0]), ignore_order=ignore_order,
                  alternatives=alternatives)
    for key in ('required_rows', 'full_rows'):
        outcomes = {item[key] for item in alternatives}
        result[key] = 'match' if 'match' in outcomes else 'mismatch' if outcomes == {'mismatch'} else 'inconclusive'
    return result


def fixture_original_diagnostic(service, db, sql, reference_sql):
    """Compare a fixture solver's answer on the original DB, with separate query limits."""
    from sql_evolution.evaluation import compare_rows
    try:
        reference = service.query(db, reference_sql, 1000, 2)
        if reference['truncated']:
            return 'inconclusive'
        answer = service.query(db, sql, 1000, 2)
        if answer['truncated']:
            return 'inconclusive'
        if not compare_rows(answer, reference):
            return 'mismatch'
        return 'match' if reference['rows'] else 'both_empty'
    except (sqlite3.Error, OSError, ValueError, OverflowError):
        return 'inconclusive'
