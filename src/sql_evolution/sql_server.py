"""Local, read-only HTTP interface to Spider 2.0-Lite SQLite databases."""

import hashlib
import argparse
from collections import Counter
from contextlib import closing
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sqlite3
import time
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/spider2/spider2-lite"
MAX_BODY = 65536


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

    def schema(self, name):
        with closing(self.connect(name)) as conn:
            rows = conn.execute("SELECT name, type, sql FROM sqlite_schema "
                                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                                "ORDER BY name").fetchall()
        return {"db": name, "objects": [dict(zip(("name", "type", "sql"), row)) for row in rows]}

    def query(self, name, sql, max_rows=100, timeout_seconds=2):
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
        with closing(self.connect(name)) as conn:
            conn.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed
                                else sqlite3.SQLITE_DENY)
            conn.set_progress_handler(lambda: int(time.monotonic() - started > timeout_seconds), 1000)
            cursor = conn.execute(sql)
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
        if self.path != "/query":
            self.respond(404, {"error": "Unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError(f"Request body must be between 1 and {MAX_BODY} bytes")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            self.respond(200, self.service.query(body.get("db"), body.get("sql"),
                                                body.get("max_rows", 100),
                                                body.get("timeout_seconds", 2)))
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
