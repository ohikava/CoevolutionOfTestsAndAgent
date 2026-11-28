"""Derive SQLite range witnesses from the same rows and expression as the reference."""

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify


RANGE_START = "/* range:start */"
RANGE_END = "/* range:end */"
_MARKER = "__sql_evolution_checked_range"
_COMPARISONS = (exp.GT, exp.GTE, exp.LT, exp.LTE)


def _parse(sql):
    try:
        return parse_one(sql, read="sqlite")
    except SqlglotError as exc:
        raise ValueError(f"Cannot verify range predicates in SQLite reference: {exc}") from exc


def _conjuncts(node):
    node = node.unnest()
    if isinstance(node, exp.And):
        yield from _conjuncts(node.this)
        yield from _conjuncts(node.expression)
    else:
        yield node


def _bounds(terms):
    """Match the same measured expression on either side of each inequality."""
    lowers, uppers = {}, {}
    for term in terms:
        if isinstance(term, exp.Between):
            yield term.this, term.args["low"], term.args["high"]
        elif isinstance(term, _COMPARISONS):
            left, right = term.this.unnest(), term.expression.unnest()
            if isinstance(term, (exp.LT, exp.LTE)):
                left, right = right, left
            if left.find(exp.Column, exp.AggFunc):
                lowers[left] = right
            if right.find(exp.Column, exp.AggFunc):
                uppers[right] = left
    for value in lowers.keys() & uppers.keys():
        yield value, lowers[value], uppers[value]


def _has_range(tree):
    for clause in tree.find_all(exp.Where, exp.Having, exp.Join, exp.If):
        condition = clause.args.get("on") if isinstance(clause, exp.Join) else clause.this
        if condition is None:
            continue
        if condition.find(exp.Between):
            return True
        for conjunction in condition.find_all(exp.And):
            if next(_bounds(_conjuncts(conjunction)), None) is not None:
                return True
    return False


def _qualified(sql, schema):
    try:
        return qualify(_parse(sql), dialect="sqlite", schema=schema,
                       expand_stars=False, validate_qualify_columns=False)
    except SqlglotError as exc:
        raise ValueError(f"Cannot resolve the range expression in its SQLite scope: {exc}") from exc


def require_no_range(sql, schema):
    if not isinstance(sql, str):
        raise ValueError("Expected a SQLite reference query")
    if RANGE_START in sql or RANGE_END in sql or _has_range(_qualified(sql, schema)):
        raise ValueError("A two-sided range filter requires a fixture, range markers and range_check")


def witness_query(sql, schema):
    """Build a projection of the measured value and both bounds before the filter."""
    if not isinstance(sql, str) or sql.count(RANGE_START) != 1 or sql.count(RANGE_END) != 1:
        raise ValueError("Mark the range predicate in reference_sql with /* range:start */ and /* range:end */")
    before, _, rest = sql.partition(RANGE_START)
    predicate, end, after = rest.partition(RANGE_END)
    if not end or not predicate.strip():
        raise ValueError("Range markers must surround a nonempty predicate")
    tree = _qualified(f"{before} {_MARKER}({predicate}) {after}", schema)
    markers = [f for f in tree.find_all(exp.Anonymous) if f.name.lower() == _MARKER]
    if len(markers) != 1 or len(markers[0].expressions) != 1:
        raise ValueError("Range markers must enclose exactly one filter")
    marker = markers[0]
    terms = list(_conjuncts(marker.expressions[0]))
    bounds = list(_bounds(terms))
    if (len(bounds) != 1 or not (len(terms) == 1 and isinstance(terms[0], exp.Between)
            or len(terms) == 2 and all(isinstance(t, _COMPARISONS) for t in terms))):
        raise ValueError("Mark precisely one BETWEEN or pair of range comparisons on the same expression")
    scope = marker.find_ancestor(exp.Select)
    clause = marker.find_ancestor(exp.Where, exp.Having, exp.Join, exp.If)
    if scope is None or clause is None or clause.find_ancestor(exp.Select) is not scope:
        raise ValueError("Mark a range inside a SQLite filter condition")
    key = "on" if isinstance(clause, exp.Join) else "this"
    condition = clause.args[key]
    if marker not in condition.walk():
        raise ValueError("Mark the range predicate in the condition of a filter")
    def qualifies(truth):
        condition_copy = condition.transform(
            lambda n: exp.convert(truth) if n == marker else n)
        return exp.case().when(condition_copy, exp.Literal.number(1)).else_(exp.Literal.number(0))

    # Only count rows whose qualification can change with the range predicate.
    # In particular, rows satisfying another OR branch cannot be boundary witnesses.
    eligible = qualifies(True).neq(qualifies(False))
    marker.replace(exp.true())
    if _has_range(tree):
        raise ValueError("Only one independently checked range filter is supported per task")

    # Keep other restrictions in the same scope, joins and CTE definitions. WHERE
    # and ON see rows before grouping; HAVING sees groups after aggregation.
    if clause.parent is scope:
        clause.set(key, eligible)
        if isinstance(clause, exp.Join):
            clause.set("side", None)
            clause.set("kind", "INNER")
    else:
        scope.where(eligible, copy=False)
    projected = scope.copy()
    value, lower, upper = bounds[0]
    if not value.find(exp.Column, exp.AggFunc):
        raise ValueError("The measured range expression must read fixture data")
    projected.set("expressions", [e.copy() for e in (value, lower, upper)])
    for key in ("order", "limit", "offset", "distinct"):
        projected.set(key, None)
    if not isinstance(clause, exp.Having):
        projected.set("group", None)
        projected.set("having", None)
    # Nested filters can reference CTEs declared by enclosing query scopes.
    outer = scope.parent
    while outer is not None:
        with_clause = outer.args.get("with_")
        if with_clause:
            projected = exp.select("*").from_(projected.subquery())
            projected.set("with_", with_clause.copy())
        outer = outer.parent
    return projected.sql(dialect="sqlite", comments=False), before + " (1 = 1) " + after
