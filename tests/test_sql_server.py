"""Check the SQL HTTP boundary against a real SQLite database."""

from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from sql_evolution.sql_server import DatabaseService, Handler


class SQLServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        (root / 'resource/databases').mkdir(parents=True)
        (root / 'spider2-lite.jsonl').write_text(json.dumps(
            {'instance_id': 'local001', 'db': 'demo'}) + '\n')
        with sqlite3.connect(root / 'resource/databases/demo.sqlite') as conn:
            conn.executescript('CREATE TABLE items(id INTEGER PRIMARY KEY); INSERT INTO items VALUES (1),(2),(3);'
                               'CREATE TABLE links(item_id INTEGER REFERENCES items(id), label TEXT UNIQUE);')
        cls.service = DatabaseService(root)
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, service=cls.service))
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.temp.cleanup()

    def request(self, path, payload=None):
        req = Request(self.url + path, data=json.dumps(payload).encode() if payload is not None else None,
                      headers={'Content-Type': 'application/json'})
        try:
            response = urlopen(req, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def test_discovery_and_schema(self):
        self.assertEqual(self.request('/health')[1]['databases'], 1)
        self.assertEqual(self.request('/databases')[1]['databases'], [{'db': 'demo', 'tasks': 1}])
        self.assertEqual(self.request('/schema?db=demo')[1]['objects'][0]['name'], 'items')

    def test_query_and_truncation(self):
        status, data = self.request('/query', {'db': 'demo', 'sql': 'SELECT id FROM items ORDER BY id',
                                              'max_rows': 2})
        self.assertEqual(status, 200)
        self.assertEqual(data['columns'], ['id'])
        self.assertEqual(data['rows'], [[1], [2]])
        self.assertTrue(data['truncated'])

    def test_fixture_checks_constraints_and_keeps_data_isolated(self):
        sql = 'SELECT i.id, l.label FROM items i LEFT JOIN links l ON l.item_id = i.id ORDER BY i.id'
        child = {'table': 'links', 'columns': ['item_id', 'label'], 'rows': [[4, 'test']]}
        parent = {'table': 'items', 'columns': ['id'], 'rows': [[4], [5]]}
        payload = {'db': 'demo', 'sql': sql}
        self.assertEqual(self.request('/query', {**payload, 'fixture': [child, parent]})[1]['rows'],
                         [[4, 'test'], [5, None]])
        for fixture in ([child], [{**child, 'rows': [[4, 'test'], [4, 'test']]}, parent]):
            with self.subTest(fixture=fixture):
                self.assertEqual(self.request('/query', {**payload, 'fixture': fixture})[0], 400)
        self.assertEqual(self.request('/query', {**payload, 'fixture': [parent],
                                                'sql': 'DELETE FROM items RETURNING id'})[0], 400)
        self.assertEqual(self.request('/query', payload)[1]['rows'], [[1, None], [2, None], [3, None]])

    def test_writes_attach_and_extension_loading_denied(self):
        for sql in ['DELETE FROM items', 'DROP TABLE items', "ATTACH ':memory:' AS other",
                    "SELECT load_extension('/tmp/missing')", 'PRAGMA writable_schema=ON']:
            with self.subTest(sql=sql):
                self.assertEqual(self.request('/query', {'db': 'demo', 'sql': sql})[0], 400)
        self.assertEqual(self.service.query('demo', 'SELECT count(*) FROM items')['rows'], [[3]])

    def test_invalid_inputs(self):
        for payload in [{'db': '../demo', 'sql': 'SELECT 1'}, [],
                        {'db': 'demo', 'sql': 'SELECT 1', 'max_rows': 1001},
                        {'db': 'demo', 'sql': 'SELECT 1', 'timeout_seconds': 'bad'},
                        {'db': 'demo', 'sql': 'SELECT 1; SELECT 2;'}]:
            with self.subTest(payload=payload):
                self.assertEqual(self.request('/query', payload)[0], 400)

    def test_recursive_query_timeout(self):
        sql = 'WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n) SELECT sum(x) FROM n'
        status, data = self.request('/query', {'db': 'demo', 'sql': sql, 'timeout_seconds': 0.01})
        self.assertEqual(status, 400)
        self.assertIn('interrupted', data['error'])

    def test_pi_extension_executes_http_tools_with_fixed_database(self):
        root = Path(__file__).resolve().parents[1]
        directory = Path(self.temp.name) / 'extension'
        directory.mkdir()
        from sql_evolution.artifacts import current_version
        (directory / 'agent-version.json').write_text(json.dumps(current_version(root)))
        (directory / 'sql-context.json').write_text(json.dumps({
            'db': 'demo', 'url': self.url, 'max_tool_calls': 4, 'max_turns': 12}))
        script = '''
import { readFileSync } from 'node:fs';
const { default: extension } = await import(process.argv[1]);
const tools = new Map();
let active = [];
extension({ registerTool: t => tools.set(t.name, t),
  setActiveTools: names => { active = names; }, getActiveTools: () => active,
  on: (event, handler) => { if (event === 'session_start') handler(); } });
const results = [];
results.push(await tools.get('get_schema').execute('1', {}));
results.push(await tools.get('execute_sql').execute('2', { sql: 'SELECT missing FROM items' }));
results.push(await tools.get('execute_sql').execute('3', { sql: 'SELECT count(*) FROM items', db: 'other' }));
results.push(await tools.get('submit_sql').execute('4', { sql: 'SELECT id FROM items ORDER BY id' }));
results.push(await tools.get('submit_sql').execute('5', { sql: 'SELECT 999' }));
console.log(JSON.stringify(results));
'''
        process = subprocess.run([str(root / 'node_modules/node/bin/node'), '--input-type=module',
                                  '-e', script, (root / '.pi/sql-tools.mjs').as_uri()],
                                 cwd=directory, capture_output=True, text=True, timeout=15)
        self.assertEqual(process.returncode, 0, process.stderr)
        results = json.loads(process.stdout)
        self.assertFalse(results[0]['isError'])
        self.assertTrue(results[1]['isError'])
        self.assertEqual(results[2]['details']['rows'], [[3]])
        self.assertTrue(results[3]['terminate'])
        self.assertTrue(results[4]['isError'])
        self.assertEqual((directory / 'final.sql').read_text(), 'SELECT id FROM items ORDER BY id\n')
        self.assertEqual(len((directory / 'sql-tools.jsonl').read_text().splitlines()), 5)
        (directory / 'sql-context.json').write_text(json.dumps({
            'db': 'demo', 'url': self.url, 'max_tool_calls': 4, 'max_turns': 12,
            'fixture': [{'table': 'items', 'columns': ['id'], 'rows': [[9]]}]}))
        process = subprocess.run([str(root / 'node_modules/node/bin/node'), '--input-type=module',
                                  '-e', script, (root / '.pi/sql-tools.mjs').as_uri()],
                                 cwd=directory, capture_output=True, text=True, timeout=15)
        self.assertEqual(process.returncode, 0, process.stderr)
        results = json.loads(process.stdout)
        self.assertEqual(results[0]['details']['dataset'], 'fixture')
        self.assertEqual(results[2]['details']['rows'], [[1]])
        self.assertTrue(results[3]['terminate'])
        execution = json.loads((directory / 'submission.json').read_text())['execution']
        self.assertEqual(execution['rows'], [[9]])
        # A separate session enforces its own call budget before another HTTP request.
        (directory / 'sql-context.json').write_text(json.dumps({
            'db': 'demo', 'url': self.url, 'max_tool_calls': 1, 'max_turns': 12}))
        short_script = script[:script.index('const results = [];')] + '''
await tools.get('get_schema').execute('1', {});
console.log(JSON.stringify(await tools.get('execute_sql').execute('2', { sql: 'SELECT 1' })));
'''
        process = subprocess.run([str(root / 'node_modules/node/bin/node'), '--input-type=module',
                                  '-e', short_script, (root / '.pi/sql-tools.mjs').as_uri()],
                                 cwd=directory, capture_output=True, text=True, timeout=15)
        self.assertEqual(process.returncode, 0, process.stderr)
        denied = json.loads(process.stdout)
        self.assertTrue(denied['isError'])
        self.assertIn('budget exhausted', denied['details']['error'])


if __name__ == '__main__':
    unittest.main()
