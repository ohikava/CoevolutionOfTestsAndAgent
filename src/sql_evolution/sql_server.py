"""Local, read-only HTTP interface to Spider 2.0-Lite SQLite databases."""

import hashlib
import argparse
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sqlite3
import time
from urllib.parse import parse_qs, urlsplit

from sql_evolution.range_validation import require_no_range, witness_query

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/spider2/spider2-lite"
MAX_BODY = 65536
MAX_FIXTURE_ROWS = 64


def quote_identifier(name):
    return '"' + name.replace('"', '""') + '"'


def populate_fixture(conn, source, fixture):
    if not isinstance(fixture, list) or not 1 <= len(fixture) <= 8:
        raise ValueError("Fixture must provide between 1 and 8 tables")
    tables = {row[1] for row in source.execute("PRAGMA table_list")
              if row[0] == "main" and row[2] == "table" and not row[1].startswith("sqlite_")}
    schema = source.execute("SELECT type, tbl_name, sql FROM sqlite_schema WHERE sql IS NOT NULL "
                            "AND type IN ('table', 'index', 'view') ORDER BY rowid").fetchall()
    conn.execute("PRAGMA foreign_keys=ON")
    for kind, table, ddl in schema:
        if kind == "view" or table in tables:
            conn.execute(ddl)
    conn.execute("BEGIN")
    conn.execute("PRAGMA defer_foreign_keys=ON")
    seen = set()
    row_count = 0
    for item in fixture:
        if not isinstance(item, dict) or set(item) != {"table", "columns", "rows"}:
            raise ValueError("Fixture entries require table, columns and rows")
        table, columns, rows = item["table"], item["columns"], item["rows"]
        if not isinstance(table, str) or table not in tables or table in seen:
            raise ValueError("Fixture tables must be distinct ordinary tables from the assigned database")
        seen.add(table)
        writable = {row[1] for row in conn.execute("SELECT * FROM pragma_table_xinfo(?)", (table,))
                    if row[6] == 0}
        if (not isinstance(columns, list) or not 1 <= len(columns) <= 64
                or any(not isinstance(col, str) or col not in writable for col in columns)
                or len(set(columns)) != len(columns)):
            raise ValueError("Fixture columns must be distinct writable columns from the named table")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Fixture tables must have at least one row")
        row_count += len(rows)
        if row_count > MAX_FIXTURE_ROWS:
            raise ValueError(f"Fixture exceeds {MAX_FIXTURE_ROWS} rows")
        for row in rows:
            if (not isinstance(row, list) or len(row) != len(columns)
                    or any(value is not None and (
                        type(value) not in (str, int, float)
                        or isinstance(value, str) and len(value) > 1024
                        or isinstance(value, int) and not -(2**63) <= value < 2**63
                        or isinstance(value, float) and not math.isfinite(value)
                    ) for value in row)):
                raise ValueError("Fixture rows must match columns and contain only bounded JSON scalars or null")
        names = ", ".join(map(quote_identifier, columns))
        parameters = ", ".join("?" for _ in columns)
        conn.executemany(f"INSERT INTO {quote_identifier(table)} ({names}) VALUES ({parameters})", rows)
    conn.commit()


class DatabaseService:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir.resolve()
        tasks = [json.loads(line) for line in
                 (self.data_dir / "spider2-lite.jsonl").read_text().splitlines() if line.strip()]
        self.counts = Counter(t["db"] for t in tasks if t["instance_id"].startswith("local"))
        self.paths = {name: self.data_dir / "resource/databases" / f"{name}.sqlite"
                      for name in self.counts}
        missing = [name for name, path in self.paths.items() if not path.is_file()]
        if missing:
            raise ValueError(f"Missing SQLite databases: {', '.join(missing)}")

    def connect(self, name):
        if not isinstance(name, str) or name not in self.paths:
            raise ValueError("Unknown database; choose a name from GET /databases")
        conn = sqlite3.connect(self.paths[name].as_uri() + "?mode=ro", uri=True)
        conn.enable_load_extension(False)
        conn.execute("PRAGMA query_only=ON")
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, MAX_BODY)
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        return conn

    @contextmanager
    def database(self, name, fixture, deadline):
        with closing(self.connect(name)) as source, (
            closing(sqlite3.connect(":memory:")) if fixture is not None else nullcontext(source)
        ) as conn:
            conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            if fixture is not None:
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
                conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, MAX_BODY)
                conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
                populate_fixture(conn, source, fixture)
                conn.execute("PRAGMA query_only=ON")
            yield conn

    def schema(self, name, *, fixture=None):
        with self.database(name, fixture, time.monotonic() + 10) as conn:
            rows = conn.execute("SELECT name, type, sql FROM sqlite_schema "
                                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                                "ORDER BY name").fetchall()
        return {"db": name, "objects": [dict(zip(("name", "type", "sql"), row)) for row in rows]}

    def query(self, name, sql, max_rows=100, timeout_seconds=2, *, fixture=None, parameters=()):
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError("sql must be a non-empty string")
        if type(max_rows) is not int or not 1 <= max_rows <= 1000:
            raise ValueError("max_rows must be an integer between 1 and 1000")
        if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
                or not 0 < timeout_seconds <= 10):
            raise ValueError("timeout_seconds must be greater than 0 and at most 10")
        started = time.monotonic()
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                   sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        with self.database(name, fixture, started + timeout_seconds) as conn:
            conn.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed
                                else sqlite3.SQLITE_DENY)
            cursor = conn.execute(sql, parameters)
            if cursor.description is None:
                raise ValueError("Query must return rows")
            columns = [c[0] for c in cursor.description]
            rows = cursor.fetchmany(max_rows + 1)
        # Preserve duplicate column names by returning arrays, with separate column labels.
        return {"db": name, "columns": columns,
                "rows": [[{"hex": v.hex()} if isinstance(v, bytes) else v
                          for v in row] for row in rows[:max_rows]],
                "row_count": min(len(rows), max_rows), "truncated": len(rows) > max_rows,
                "elapsed_ms": round((time.monotonic() - started) * 1000, 2)}

    def query_cases(self, name, sql, fixture=None):
        results = [self.query(name, sql, 1000, 10)]
        if fixture is not None:
            results.append(self.query(name, sql, 1000, 10, fixture=fixture))
        return results

    def range_schema(self, name):
        """Resolve aliases and qualified columns using the assigned SQLite schema."""
        schema = {}
        with closing(self.connect(name)) as conn:
            for table, column in conn.execute(
                "SELECT m.name, p.name FROM sqlite_schema m JOIN pragma_table_xinfo(m.name) p "
                "WHERE m.type IN ('table', 'view') AND m.name NOT GLOB 'sqlite_*'"
            ):
                schema.setdefault(table, {})[column] = "UNKNOWN"
        return schema

    def check_range(self, name, sql, fixture, check, *, reference=None):
        """Check boundary coverage and run the reference with its range predicate removed."""
        from sql_evolution.evaluation import compare_rows

        if (fixture is None or not isinstance(check, dict)
                or set(check) - {"values_sql"} != {"lower", "upper"}):
            raise ValueError("Range checks require a fixture and lower and upper bounds")
        lower, upper = check["lower"], check["upper"]
        values_sql = check.get("values_sql")
        if all(type(value) in (int, float) for value in (lower, upper)):
            valid = all(-(2**63) <= value < 2**63 if isinstance(value, int) else math.isfinite(value)
                        for value in (lower, upper))
            affinity = "typeof(range_value) IN ('integer', 'real')"
        else:
            valid = all(isinstance(value, str) and 0 < len(value) <= 1024 for value in (lower, upper))
            affinity = "typeof(range_value) = 'text'"
        if not valid or ("values_sql" in check and (not isinstance(values_sql, str) or not values_sql.strip())):
            raise ValueError("Range bounds must be comparable numbers or text")
        witnesses, unfiltered_sql = witness_query(sql, self.range_schema(name))

        categories = f"""
                   COUNT(*) FILTER (WHERE {affinity} AND range_value < lo),
                   COUNT(*) FILTER (WHERE {affinity} AND range_value = lo),
                   COUNT(*) FILTER (WHERE {affinity} AND range_value > lo AND range_value < hi),
                   COUNT(*) FILTER (WHERE {affinity} AND range_value = hi),
                   COUNT(*) FILTER (WHERE {affinity} AND range_value > hi)
        """
        probe = f"""
            WITH range_bounds(lo, hi) AS (VALUES (?, ?)),
                 range_values(range_value, predicate_lo, predicate_hi) AS ({witnesses})
            SELECT lo < hi, COUNT(*) FILTER (WHERE range_value IS NOT NULL AND
                   (predicate_lo IS NOT lo OR predicate_hi IS NOT hi)), {categories}
            FROM range_bounds LEFT JOIN range_values ON TRUE
        """
        (ordered, different_bounds, *counts), = self.query(name, probe, 1, 10, fixture=fixture,
                                                           parameters=(lower, upper))["rows"]
        if not ordered:
            raise ValueError("Range lower bound must be strictly below the upper bound")
        if different_bounds:
            raise ValueError("Declared range bounds differ from the marked predicate on fixture rows")
        labels = ("below_lower", "at_lower", "inside", "at_upper", "above_upper")
        missing = [label for label, count in zip(labels, counts, strict=True) if not count]
        if missing:
            raise ValueError("Fixture is missing range witnesses: " + ", ".join(missing))
        if values_sql is not None:
            legacy_probe = f"""
                WITH range_bounds(lo, hi) AS (VALUES (?, ?)),
                     range_values(range_value) AS ({values_sql.strip().removesuffix(';')})
                SELECT {categories} FROM range_bounds LEFT JOIN range_values ON TRUE
            """
            declared, = self.query(name, legacy_probe, 1, 10, fixture=fixture, parameters=(lower, upper))["rows"]
            if declared != counts:
                raise ValueError("values_sql coverage differs from the range witnesses in the reference")
        if reference is None:
            reference = self.query(name, sql, 1000, 10, fixture=fixture)
        unfiltered = self.query(name, unfiltered_sql, 1000, 10, fixture=fixture)
        if reference["truncated"] or unfiltered["truncated"]:
            raise ValueError("Reference and SQL without the range filter must both fit 1000 fixture rows")
        if compare_rows(reference, unfiltered):
            raise ValueError("SQL without the range filter still matches the reference on the fixture")
        return {"coverage": dict(zip(labels, counts, strict=True)), "reference": reference,
                "unfiltered": unfiltered}


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, service, **kwargs):
        self.service = service
        super().__init__(*args, **kwargs)

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def respond(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/health":
            self.respond(200, {"status": "ok", "read_only": True,
                               "databases": len(self.service.paths),
                               "database_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in self.service.paths.items()},
                               "tasks": sum(self.service.counts.values())})
        elif url.path == "/databases":
            self.respond(200, {"databases": [{"db": n, "tasks": self.service.counts[n]}
                                             for n in sorted(self.service.paths)]})
        elif url.path == "/schema":
            try:
                self.respond(200, self.service.schema(parse_qs(url.query).get("db", [None])[0]))
            except (ValueError, sqlite3.Error) as exc:
                self.respond(400, {"error": str(exc)})
        else:
            self.respond(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if self.path not in ("/query", "/schema", "/range-check"):
            self.respond(404, {"error": "Unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError(f"Request body must be between 1 and {MAX_BODY} bytes")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            fixture = body.get("fixture")
            if self.path == "/schema":
                result = self.service.schema(body.get("db"), fixture=fixture)
            elif self.path == "/range-check":
                result = self.service.check_range(body.get("db"), body.get("sql"), fixture, body.get("range_check"))
            else:
                if body.get("require_no_range"):
                    require_no_range(body.get("sql"), self.service.range_schema(body.get("db")))
                result = self.service.query(body.get("db"), body.get("sql"), body.get("max_rows", 100),
                                            body.get("timeout_seconds", 2), fixture=fixture)
            if fixture is not None:
                result["dataset"] = "fixture"
            self.respond(200, result)
        except (ValueError, UnicodeError, sqlite3.Error) as exc:
            self.respond(400, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    service = DatabaseService(args.data_dir)
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, service=service)) as server:
        print(f"SQL service ready at http://127.0.0.1:{server.server_port} "
              f"({len(service.paths)} databases, read-only)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
