"""Generator boundaries and actual Pi/HTTP tools, without model requests."""
import asyncio
import copy
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, patch

from sql_evolution.artifacts import current_version, version_hash
from sql_evolution.generator import build_context, generate, validate_candidates
from sql_evolution.pi import ROOT, prepare, run_role
from sql_evolution.sql_server import DatabaseService, Handler


class GeneratorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / 'data'
        dbs = self.data / 'resource/databases'
        dbs.mkdir(parents=True)
        with sqlite3.connect(dbs / 'demo.sqlite') as db:
            db.executescript('CREATE TABLE items(category TEXT, amount INT);'
                             "INSERT INTO items VALUES ('a', 1), ('a', 2), ('b', 3), ('b', NULL);")
        task = {'instance_id': 'local001', 'db': 'demo', 'question': 'Original question'}
        (self.data / 'spider2-lite.jsonl').write_text(json.dumps(task) + '\n')
        self.opt = self.root / 'optimization'
        (self.opt / 'optimizer').mkdir(parents=True)
        version = current_version(ROOT)
        candidate = copy.deepcopy(version)
        candidate['prompt'] += '\nPreserve duplicate values and NULL semantics.'
        context = {'version': version, 'cases': [{**task, 'input': 'Development task',
            'evaluation': {'score': 0}, 'trace': []}], 'max_tool_calls': 30, 'max_turns': 16}
        (self.opt / 'context.json').write_text(json.dumps(context))
        (self.opt / 'candidate.json').write_text(json.dumps(candidate))
        (self.opt / 'optimizer/optimization.json').write_text(json.dumps({
            'diagnosis': 'Lost duplicates', 'expected_effect': 'Preserve duplicates', 'evidence_ids': ['local001']}))
        (self.opt / 'report.json').write_text(json.dumps({'status': 'accepted', 'gate': {'accepted': True},
            'parent_sha256': version_hash(version), 'candidate_sha256': version_hash(candidate)}))
        self.context = build_context(self.opt, data_dir=self.data, count=1)
        self.case = {'db': 'demo', 'question': 'Return each category once per item, including duplicates.',
            'reference_sql': 'SELECT category FROM items',
            'counterexample_sql': 'SELECT DISTINCT category FROM items',
            'parent_failure_ids': ['local001'], 'targeted_change': 'Preserve duplicates',
            'failure_hypothesis': 'Uses DISTINCT even when multiplicity matters',
            'reference_explanation': 'Each item contributes its category without deduplication', 'difficulty': 'easy'}

    def test_generator_reads_only_lineage_from_saved_optimizer_context(self):
        source = self.opt / 'context.json'
        saved = json.loads(source.read_text())
        saved['cases'][0]['provenance'] = {'source':'synthetic', 'parent_failure_ids':['local009'],
                                            'review':{'review':{'independent_sql':'private-answer'}}}
        source.write_text(json.dumps(saved))
        context = build_context(self.opt, data_dir=self.data, count=1)
        self.assertEqual(context['cases'][0]['provenance'],
                         {'source':'synthetic','parent_failure_ids':['local009']})
        self.assertIn('private-answer', source.read_text())
        saved['cases'][0]['provenance'].update(
            parent_failure_ids=[{'review': 'private-answer'}], agent_version={'sql': 'private-answer'},
            review_status=['private-answer'], created_iteration={'query': 'private-answer'})
        source.write_text(json.dumps(saved))
        context = build_context(self.opt, data_dir=self.data, count=1)
        self.assertEqual(context['cases'][0]['provenance'], {'source':'synthetic'})

    async def test_independent_validation_rejects_bad_candidates(self):
        service = DatabaseService(self.data)
        self.assertEqual(validate_candidates([self.case], self.context, service)[0]['validation_status'],
                         'pending_semantic_review')
        for changes in ({'question': ' ORIGINAL question! '}, {'parent_failure_ids': ['secret']},
                        {'db': '../escape'}, {'reference_sql': 'DELETE FROM items'},
                        {'reference_sql': 'SELECT category FROM items WHERE 0'},
                        {'counterexample_sql': 'SELECT category FROM items ORDER BY category DESC'},
                        {'reference_sql': 'WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n WHERE x<1001) SELECT x FROM n'}):
            with self.subTest(changes=changes), self.assertRaises((ValueError, sqlite3.Error)):
                validate_candidates([{**self.case, **changes}], self.context, service)
        with sqlite3.connect(service.paths['demo']) as db:
            db.execute("INSERT INTO items VALUES ('c',4)")
        with self.assertRaisesRegex(ValueError, 'changed'):
            validate_candidates([self.case], self.context, service)

    async def test_fixture_distinguishes_mutation_when_development_rows_do_not(self):
        service = DatabaseService(self.data)
        case = {**self.case, 'question': 'Return all amounts of at least 4.',
                'reference_sql': 'SELECT amount FROM items WHERE amount >= 4',
                'counterexample_sql': 'SELECT amount FROM items WHERE amount > 4',
                'fixture': [{'table': 'items', 'columns': ['amount'], 'rows': [[4], [5]]}]}
        checked, = validate_candidates([case], self.context, service)
        self.assertEqual(checked['reference_execution']['rows'], [])
        self.assertEqual(checked['counterexample_execution']['rows'], [])
        self.assertEqual(checked['fixture_reference_execution']['rows'], [[4], [5]])
        self.assertEqual(checked['fixture_counterexample_execution']['rows'], [[5]])
        with self.assertRaisesRegex(ValueError, 'does not distinguish.*fixture'):
            validate_candidates([{**case, 'fixture': [{**case['fixture'][0], 'rows': [[5]]}]}],
                                self.context, service)
        self.assertEqual(service.query('demo', 'SELECT COUNT(*) FROM items')['rows'], [[4]])

    async def test_range_fixture_checks_witnesses_and_unfiltered_output(self):
        service = DatabaseService(self.data)
        case = {**self.case, 'question': 'Return the amounts from 10 through 20 inclusive.',
                'reference_sql': 'SELECT amount FROM items WHERE /* range:start */ amount BETWEEN 10 AND 20 /* range:end */',
                'counterexample_sql': 'SELECT amount FROM items WHERE amount > 10 AND amount <= 20',
                'range_check': {'lower': 10, 'upper': 20, 'values_sql': 'SELECT amount FROM items'},
                'fixture': [{'table': 'items', 'columns': ['category', 'amount'],
                             'rows': [['inside', 9], ['edge', 10], ['inside', 15], ['inside', 20], ['inside', 21]]}]}
        checked, = validate_candidates([case], self.context, service)
        self.assertEqual(checked['range_coverage'], dict(below_lower=1, at_lower=1, inside=1, at_upper=1, above_upper=1))
        self.assertEqual(checked['unfiltered_fixture_execution']['rows'], [[9], [10], [15], [20], [21]])

        entry = case['fixture'][0]
        for index, label in enumerate(checked['range_coverage']):
            incomplete = [{**entry, 'rows': entry['rows'][:index] + entry['rows'][index+1:]}]
            with self.subTest(missing=label), self.assertRaisesRegex(ValueError, label):
                service.check_range(case['db'], case['reference_sql'], incomplete, case['range_check'])
        with self.assertRaisesRegex(ValueError, 'without the range filter still matches'):
            validate_candidates([{**case, 'reference_sql': case['reference_sql'].replace('SELECT amount', 'SELECT DISTINCT category'),
                                  'counterexample_sql': case['counterexample_sql'].replace('SELECT amount', 'SELECT DISTINCT category')}],
                                self.context, service)

    async def test_source_gate_hashes_and_evidence(self):
        path = self.opt / 'report.json'
        report = json.loads(path.read_text())
        for changes in ({'status': 'rejected'}, {'candidate_sha256': 'wrong'}):
            path.write_text(json.dumps({**report, **changes}))
            with self.assertRaises(ValueError):
                build_context(self.opt, data_dir=self.data)
        path.write_text(json.dumps(report))
        (self.opt / 'optimizer/optimization.json').write_text(json.dumps({'evidence_ids': ['holdout']}))
        with self.assertRaisesRegex(ValueError, 'evidence'):
            build_context(self.opt, data_dir=self.data)

    async def test_unmarked_ranges_require_checked_witnesses(self):
        service = DatabaseService(self.data)
        for predicate in ('amount BETWEEN 1 AND 3', 'amount >= 1 AND amount <= 3',
                          '3 >= amount AND 1 <= amount', 'items.amount > 1 AND amount <= 3'):
            with self.subTest(predicate=predicate), self.assertRaisesRegex(ValueError, 'range'):
                validate_candidates([{**self.case, 'reference_sql':
                    f'SELECT amount FROM items WHERE {predicate}',
                    'counterexample_sql':'SELECT amount FROM items WHERE amount > 1 AND amount <= 3'}],
                    self.context, service)

    async def test_witnesses_must_come_from_eligible_rows_of_the_reference(self):
        svc = DatabaseService(self.data)
        fixture = [{'table':'items','columns':['category','amount'],
                    'rows':[['x',9],['other',10],['x',15],['other',20],['x',21]]}]
        sql = ("SELECT category, amount FROM items WHERE category='x' AND "
               "/* range:start */ amount BETWEEN 10 AND 20 /* range:end */")
        check = {'lower':10,'upper':20}
        for probe in ('VALUES (9),(10),(15),(20),(21)', 'SELECT amount FROM items'):
            with self.subTest(probe=probe), self.assertRaisesRegex(ValueError, 'range|witness'):
                svc.check_range('demo', sql, fixture, {**check,'values_sql':probe})
        mark = '/* range:start */ amount BETWEEN 10 AND 20 /* range:end */'
        for reference in (f"SELECT amount FROM items WHERE category='other' OR {mark}",
                          f"SELECT COUNT(*) FILTER (WHERE category='x' AND {mark}) FROM items"):
            with self.subTest(sql=reference), self.assertRaisesRegex(ValueError, 'at_lower'):
                svc.check_range('demo', reference, fixture, check)

    async def test_checked_range_in_group_or_cte_uses_the_original_input_scope(self):
        svc = DatabaseService(self.data)
        fixture = [{'table':'items','columns':['amount','category'],
                    'rows':[[i, str(i)] for i in range(5) for _ in range(i+1)]}]
        for reference in (
            "WITH groups_ AS (SELECT count(*) AS n FROM items GROUP BY category) "
            "SELECT n FROM groups_ WHERE /* range:start */ n >= 2 AND n <= 4 /* range:end */",
            "SELECT count(*) AS n FROM items GROUP BY category "
            "HAVING /* range:start */ n BETWEEN 2 AND 4 /* range:end */",
        ):
            with self.subTest(sql=reference):
                result = svc.check_range('demo', reference, fixture, {'lower':2,'upper':4})
                self.assertEqual(list(result['coverage'].values()), [1,1,1,1,1])

    async def test_actual_pi_activation_and_role_isolation(self):
        result = await run_role('generator', check=True, run_dir=self.root / 'rpc', generator_context=self.context)
        self.assertEqual(result['status'], 'ready')
        ready = json.loads((self.root / 'rpc/generator-tools-ready.json').read_text())
        self.assertEqual(set(ready['tools']), {'read_case', 'get_schema', 'execute_sql', 'add_case', 'finish_generation'})
        for role in ('agent', 'optimizer'):
            with self.assertRaises(ValueError):
                prepare(role, self.root / role, generator_context=self.context)

    async def test_actual_extension_checks_and_submits_over_http(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, service=DatabaseService(self.data)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        context = {**self.context, 'url': f'http://127.0.0.1:{server.server_port}'}
        (self.root / 'generator-context.json').write_text(json.dumps(context))
        (self.root / 'input-case.json').write_text(json.dumps(self.case))
        script = r'''
import {readFileSync} from 'node:fs';
const {default: extension} = await import(process.argv[1]);
const tools = new Map(); let active = [];
extension({registerTool: t => tools.set(t.name,t), setActiveTools: n => {active=n;},
  getActiveTools: () => active, on: (e,f) => {if(e==='session_start') f();}});
const call = (n,a) => tools.get(n).execute('id',a);
const c = JSON.parse(readFileSync('input-case.json','utf8'));
const early = await call('finish_generation',{});
const unknown = await call('get_schema',{db:'outside'});
const write = await call('execute_sql',{db:'demo',sql:'DELETE FROM items'});
const equal = await call('add_case',{...c,counterexample_sql:c.reference_sql});
const parent = await call('add_case',{...c,parent_failure_ids:['holdout']});
const fixtureCase = {...c, question:'Return all amounts from 4 through 6 inclusive.',
  reference_sql:'SELECT amount FROM items WHERE /* range:start */ amount BETWEEN 4 AND 6 /* range:end */',
  counterexample_sql:'SELECT amount FROM items WHERE amount > 4 AND amount <= 6',
  fixture:[{table:'items',columns:['amount'],rows:[[3],[4],[5],[6],[7]]}],
  range_check:{lower:4,upper:6,values_sql:'SELECT amount FROM items'}};
const unmarked = await call('add_case', {...c,
  reference_sql:'SELECT amount FROM items WHERE amount BETWEEN 1 AND 3',
  counterexample_sql:'SELECT amount FROM items WHERE amount > 1 AND amount <= 3'});
const noOutside = await call('add_case', {...fixtureCase,
  fixture:[{table:'items',columns:['amount'],rows:[[4],[5],[6]]}]});
const probe = await call('execute_sql', {db:c.db,sql:fixtureCase.reference_sql,fixture:fixtureCase.fixture});
const [ok, duplicate] = await Promise.all([call('add_case',fixtureCase),call('add_case',fixtureCase)]);
const done = await call('finish_generation',{});
const late = await call('execute_sql',{db:'demo',sql:'SELECT 1'});
console.log(JSON.stringify({early,unknown,write,equal,parent,unmarked,noOutside,probe,ok,duplicate,done,late}));
'''
        process = await asyncio.create_subprocess_exec(
            str(ROOT / 'node_modules/node/bin/node'), '--input-type=module', '-e', script,
            str(ROOT / '.pi/generator-tools.mjs'), cwd=self.root,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = await process.communicate()
        self.assertEqual(process.returncode, 0, stderr.decode())
        result = json.loads(stdout)
        for name in ('early', 'unknown', 'write', 'equal', 'parent', 'duplicate', 'late'):
            self.assertTrue(result[name]['isError'], name)
        self.assertFalse(result['ok']['isError'])
        self.assertTrue(result['unmarked']['isError'])
        self.assertIn('range_check', result['unmarked']['details']['error'])
        self.assertIn('below_lower, above_upper', result['noOutside']['details']['error'])
        self.assertEqual(result['probe']['details']['rows'], [[4], [5], [6]])
        self.assertEqual(result['ok']['details']['fixture_result']['counterexample_rows'], 2)
        self.assertEqual(result['ok']['details']['fixture_result']['range_coverage']['inside'], 1)
        self.assertTrue(result['done']['terminate'])
        validate_candidates(json.loads((self.root / 'candidates.json').read_text()), context, DatabaseService(self.data))

    async def test_generation_deadline_reserves_finish_and_preserves_partial_artifact(self):
        context={**self.context,'allow_partial':True,'max_tool_calls':4,'max_turns':3}
        (self.root/'generator-context.json').write_text(json.dumps(context))
        script=r'''
const {default:extension}=await import(process.argv[1]);
const tools=new Map(),handlers=new Map();let active=[];
extension({registerTool:t=>tools.set(t.name,t),setActiveTools:n=>active=n,
  getActiveTools:()=>active,on:(e,f)=>handlers.set(e,f)});
handlers.get('session_start')();
handlers.get('turn_start')();handlers.get('turn_start')();
const before=[...active];
const denied=await tools.get('read_case').execute('id',{instance_id:'local001'});
const after=[...active];
const finish=await tools.get('finish_generation').execute('id',{});
console.log(JSON.stringify({before,denied,after,finish}));
'''
        process=await asyncio.create_subprocess_exec(str(ROOT/'node_modules/node/bin/node'),
            '--input-type=module','-e',script,str(ROOT/'.pi/generator-tools.mjs'),cwd=self.root,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        stdout,stderr=await process.communicate()
        self.assertEqual(process.returncode,0,stderr.decode())
        result=json.loads(stdout)
        self.assertEqual(result['before'],['finish_generation'])
        self.assertEqual(result['after'],['finish_generation'])
        self.assertTrue(result['denied']['isError'])
        self.assertFalse(result['denied']['terminate'])
        self.assertFalse(result['finish']['isError'])
        self.assertTrue(result['finish']['terminate'])
        self.assertEqual(json.loads((self.root/'candidates.json').read_text()),[])

    async def test_add_case_matches_sqlite_integer_precision(self):
        service = DatabaseService(self.data)
        server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, service=service))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        context = {**self.context, 'url': f'http://127.0.0.1:{server.server_port}'}
        (self.root/'generator-context.json').write_text(json.dumps(context))
        cases = [{**self.case, 'question': 'Return the numbered item.',
                  'reference_sql': 'SELECT 9007199254740992',
                  'counterexample_sql': 'SELECT 9007199254740992.0'},
                 {**self.case, 'question': 'Return the adjacent numbered item.',
                  'reference_sql': 'SELECT 9007199254740993',
                  'counterexample_sql': 'SELECT 9007199254740992.0'}]
        (self.root/'cases.json').write_text(json.dumps(cases))
        script = """
import { readFileSync } from 'node:fs';
const { default: extension } = await import(process.argv[1]);
const tools = new Map();
extension({registerTool: tool => tools.set(tool.name, tool), setActiveTools() {}, on() {}});
const outcomes = [];
for (const c of JSON.parse(readFileSync('cases.json', 'utf8'))) {
  outcomes.push(await tools.get('add_case').execute('id', c));
}
console.log(JSON.stringify(outcomes));
"""
        proc = await asyncio.create_subprocess_exec(str(ROOT/'node_modules/node/bin/node'), '--input-type=module',
            '-e', script, str(ROOT/'.pi/generator-tools.mjs'), cwd=self.root,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = await proc.communicate()
        self.assertEqual(proc.returncode, 0, stderr.decode())
        same, distinct = json.loads(stdout)
        self.assertTrue(same['isError'])
        self.assertIn('does not distinguish', same['details']['error'])
        self.assertFalse(distinct['isError'], distinct['details'])
        with self.assertRaisesRegex(ValueError, 'does not distinguish'):
            validate_candidates([cases[0]], context, service)
        admitted, = validate_candidates([cases[1]], context, service)
        self.assertEqual(admitted['reference_execution']['rows'], [[9007199254740993]])

    async def test_exploration_can_continue_past_eight_calls_before_saving(self):
        (self.root / 'generator-context.json').write_text(json.dumps(self.context))
        (self.root / 'input-case.json').write_text(json.dumps(self.case))
        script = r'''
import {readFileSync} from 'node:fs';
const {default: extension} = await import(process.argv[1]);
const tools = new Map(); let active = [];
extension({registerTool:t=>tools.set(t.name,t),setActiveTools:n=>{active=n;},
  getActiveTools:()=>active,on:(e,f)=>{if(e==='session_start')f();}});
const call=(n,a)=>tools.get(n).execute('id',a);
for(let i=0;i<8;i++) await call('read_case',{instance_id:'local001'});
const available = [...active];
globalThis.fetch=async (_url,options)=>{
 if (options.method !== 'POST') return Response.json({objects:[]});
 const sql=JSON.parse(options.body).sql;
 const rows=sql.includes('DISTINCT')?[['a'],['b']]:[['a'],['a'],['b'],['b']];
 return Response.json({columns:['category'],rows,truncated:false,row_count:rows.length});
};
const c=JSON.parse(readFileSync('input-case.json','utf8'));
const schema=await call('get_schema',{db:'demo'});
const probe=await call('execute_sql',{db:'demo',sql:c.reference_sql});
const saved=await call('add_case',c);
console.log(JSON.stringify({available,schema,probe,saved}));
'''
        process = await asyncio.create_subprocess_exec(
            str(ROOT / 'node_modules/node/bin/node'), '--input-type=module', '-e', script,
            str(ROOT / '.pi/generator-tools.mjs'), cwd=self.root,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = await process.communicate()
        self.assertEqual(process.returncode, 0, stderr.decode())
        result = json.loads(stdout)
        self.assertTrue({'read_case', 'get_schema', 'execute_sql'} <= set(result['available']))
        self.assertFalse(result['schema']['isError'])
        self.assertFalse(result['probe']['isError'])
        self.assertFalse(result['saved']['isError'])
        self.assertEqual(result['saved']['details']['budget']['saved'], 1)

    async def test_focus_only_selected_failures_without_touching_source(self):
        report = await generate(self.opt, data_dir=self.data, count=1, dry_run=True,
                                focus_ids=['local001'], output_dir=self.root / 'focused')
        context = json.loads((self.root / 'focused/context.json').read_text())
        self.assertEqual(report['focus_ids'], ['local001'])
        self.assertEqual(context['optimization']['evidence_ids'], ['local001'])
        self.assertEqual(context['databases'], ['demo'])
        with self.assertRaises(ValueError):
            await generate(self.opt, data_dir=self.data, count=1, dry_run=True,
                           focus_ids=['holdout'], output_dir=self.root / 'bad-focus')

    async def test_can_focus_on_an_uncited_failure_without_attributing_it_to_optimizer(self):
        path = self.opt / 'context.json'
        source = json.loads(path.read_text())
        source['cases'].append({**source['cases'][0], 'instance_id':'local002', 'question':'Second failure'})
        path.write_text(json.dumps(source))
        target = self.root / 'uncited'
        await generate(self.opt, data_dir=self.data, count=1, dry_run=True,
                       focus_ids=['local002'], output_dir=target)
        focused = json.loads((target / 'context.json').read_text())
        self.assertEqual([row['instance_id'] for row in focused['cases']], ['local002'])
        self.assertEqual(focused['optimization']['evidence_ids'], ['local001'])

    async def test_dry_run_and_output_separation(self):
        with patch('sql_evolution.generator.run_role', new_callable=AsyncMock) as role:
            report = await generate(self.opt, data_dir=self.data, count=1, dry_run=True, output_dir=self.root / 'dry')
            self.assertEqual(report['status'], 'prepared')
            role.assert_not_awaited()
        async def propose(role, message, *, run_dir, generator_context, langfuse):
            self.assertIn('Preserve duplicate', message)
            run_dir.mkdir()
            (run_dir / 'candidates.json').write_text(json.dumps([self.case]))
            return {'usage': {'totalTokens': 10}}
        with patch('sql_evolution.generator.run_role', side_effect=propose):
            report = await generate(self.opt, data_dir=self.data, count=1, output_dir=self.root / 'gen')
        self.assertEqual(report['status'], 'pending_semantic_review')
        tasks = json.loads((self.root / 'gen/tasks.json').read_text())
        self.assertEqual(set(tasks[0]), {'instance_id', 'db', 'question'})
        self.assertNotIn('reference_sql', json.dumps(tasks))
        self.assertTrue((self.root / 'gen/references.json').exists())

    async def test_cross_database_generation_allows_any_allowed_train_database(self):
        # Create a second allowed development database alongside `demo`.
        other_path = self.data / 'resource/databases/other.sqlite'
        with sqlite3.connect(other_path) as conn:
            conn.execute('CREATE TABLE items (category TEXT, amount INTEGER)')
            conn.executemany('INSERT INTO items VALUES (?, ?)', [('x', 1), ('x', 2), ('y', 3)])
        with (self.data / 'spider2-lite.jsonl').open('a') as f:
            f.write(json.dumps({'instance_id': 'local002', 'db': 'other', 'question': 'Other db question'}) + '\n')
        import hashlib
        with other_path.open('rb') as stream:
            other_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        context = {**self.context, 'databases': ['demo', 'other'],
                   'database_sha256': {**self.context['database_sha256'], 'other': other_sha}}
        cross_case = {**self.case, 'db': 'other', 'parent_failure_ids': ['local001']}
        service = DatabaseService(self.data)
        validated = validate_candidates([cross_case], context, service)
        self.assertEqual(validated[0]['db'], 'other')
        self.assertEqual(validated[0]['validation_status'], 'pending_semantic_review')
        with self.assertRaises(ValueError):
            validate_candidates([{**cross_case, 'db': 'forbidden'}], context, service)

        server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, service=service))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        ext_dir = self.root / 'cross-ext'
        ext_dir.mkdir()
        (ext_dir / 'generator-context.json').write_text(json.dumps({**context, 'url': f'http://127.0.0.1:{server.server_port}'}))
        (ext_dir / 'input-case.json').write_text(json.dumps(cross_case))
        script = r'''
import {readFileSync} from 'node:fs';
const {default: extension} = await import(process.argv[1]);
const tools = new Map(); let active = [];
extension({registerTool: t => tools.set(t.name,t), setActiveTools: n => {active=n;},
  getActiveTools: () => active, on: (e,f) => {if(e==='session_start') f();}});
const call = (n,a) => tools.get(n).execute('id',a);
const c = JSON.parse(readFileSync('input-case.json','utf8'));
const badDb = await call('add_case', {...c, db: 'forbidden'});
const ok = await call('add_case', c);
console.log(JSON.stringify({badDb, ok}));
'''
        process = await asyncio.create_subprocess_exec(
            str(ROOT / 'node_modules/node/bin/node'), '--input-type=module', '-e', script,
            str(ROOT / '.pi/generator-tools.mjs'), cwd=ext_dir,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = await process.communicate()
        self.assertEqual(process.returncode, 0, stderr.decode())
        out = json.loads(stdout.decode())
        self.assertTrue(out['badDb'].get('isError'))
        self.assertFalse(out['ok'].get('isError'))
