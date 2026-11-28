"""Exercise mutation permissions, RPC activation and the acceptance gate offline."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from sql_evolution.artifacts import current_version, validate_version, version_hash
from sql_evolution.optimizer import build_context, compare_evaluations, optimize
from sql_evolution.pi import ROOT, prepare, run_role


class OptimizerTests(unittest.IsolatedAsyncioTestCase):
    def context(self):
        return {"version": current_version(ROOT), "max_tool_calls": 20, "max_turns": 12,
                "cases": [{"instance_id": "local001", "evaluation": {"score": 0},
                           "trace": [{"tool": "execute_sql"}] * 7}]}

    async def test_exact_mutation_surface(self):
        value = current_version(ROOT)
        for mutate in (lambda v: v.update(model="other"),
                       lambda v: v["tool_descriptions"].update(shell="run anything"),
                       lambda v: v["skills"].update({"../escape": "bad"}),
                       lambda v: v.update(prompt=" ")):
            candidate = copy.deepcopy(value)
            mutate(candidate)
            with self.assertRaises(ValueError):
                validate_version(candidate)

    async def test_gate_rejects_regression_invalid_and_no_improvement(self):
        def scores(a, b):
            return [{"instance_id": "local001", "score": a}, {"instance_id": "local002", "score": b}]
        before = scores(0, 1)
        self.assertTrue(compare_evaluations(before, scores(1, 1))["accepted"])
        for after in (scores(1, 0), scores(1, None), before):
            self.assertFalse(compare_evaluations(before, after)["accepted"])
        self.assertEqual(compare_evaluations(before, scores(1, None))["regressed"], [])
        with self.assertRaises(ValueError):
            compare_evaluations(before, before[:1])

    async def test_real_pi_activates_only_optimizer_tools(self):
        with tempfile.TemporaryDirectory() as temp:
            result = await run_role("optimizer", check=True, run_dir=Path(temp) / "run",
                                    optimizer_context=self.context())
            self.assertEqual(result["status"], "ready")
            ready = json.loads((Path(temp) / "run/optimizer-tools-ready.json").read_text())
            self.assertEqual(len(ready["tools"]), 7)
            with self.assertRaises(ValueError):
                prepare("generator", Path(temp) / "bad", optimizer_context=self.context())

    async def test_real_extension_rejects_escape_and_unknown_tool_and_records_edits(self):
        script = r'''
import { readFileSync } from 'node:fs';
const { default: extension } = await import(process.argv[1]);
const tools = new Map();
let active = [];
extension({ registerTool: t => tools.set(t.name, t),
  setActiveTools: n => { active = n; }, getActiveTools: () => active,
  on: (event, handler) => { if (event === 'session_start') handler(); } });
const invoke = (name, args) => tools.get(name).execute('id', args);
const badSkill = await invoke('upsert_skill', {name: '../escape', content: 'bad'});
const badTool = await invoke('update_tool_description', {name: 'shell', content: 'bad'});
const empty = await invoke('update_prompt', {content: ' '});
await invoke('upsert_skill', {name: 'joins', content: '# Check join cardinality'});
await invoke('update_prompt', {content: 'General SQL procedure'});
await invoke('update_tool_description', {name: 'execute_sql', content: 'Check queries before submission'});
const page = await invoke('read_case', {instance_id: 'local001'});
const invalidEvidence = await invoke('finish_optimization', {diagnosis:'d', expected_effect:'e', evidence_ids:['secret']});
const final = await invoke('finish_optimization', {diagnosis:'d', expected_effect:'e', evidence_ids:['local001']});
const late = await invoke('delete_skill', {name: 'joins'});
console.log(JSON.stringify({badSkill, badTool, empty, page, invalidEvidence, final, late,
  candidate: JSON.parse(readFileSync('candidate.json', 'utf8'))}));
'''
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "optimizer-context.json").write_text(json.dumps(self.context()))
            process = subprocess.run([str(ROOT / 'node_modules/node/bin/node'), '--input-type=module',
                '-e', script, str(ROOT / '.pi/optimizer-tools.mjs')], cwd=directory, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            output = json.loads(process.stdout)
            for key in ('badSkill', 'badTool', 'empty', 'invalidEvidence', 'late'):
                self.assertTrue(output[key]['isError'], key)
            self.assertEqual(output['page']['details']['next_offset'], 5)
            self.assertTrue(output['final']['terminate'])
            self.assertEqual(output['candidate']['prompt'], 'General SQL procedure')
            self.assertEqual(output['candidate']['skills']['joins'], '# Check join cardinality')
            validate_version(output['candidate'])

    async def test_unicode_tool_result_pagination_and_train_allowlist(self):
        context=self.context()
        raw='😀Ж𐐀'*7000
        context['cases'][0]['trace']=[dict(event_id='event',result_text=raw,result_excerpt=raw[:8000],total_length=len(raw),tool='execute_sql')]
        script=r'''
const {default:extension}=await import(process.argv[1]);
const tools=new Map(); let active=[];
extension({registerTool:t=>tools.set(t.name,t),setActiveTools:n=>active=n,getActiveTools:()=>active,on:()=>{}});
const call=(args)=>tools.get('read_tool_result').execute('id',args);
const first=await call({instance_id:'local001',event_id:'event',offset:0,limit:8000});
const second=await call({instance_id:'local001',event_id:'event',offset:8000,limit:8000});
const third=await call({instance_id:'local001',event_id:'event',offset:16000,limit:8000});
const unknown=await call({instance_id:'holdout',event_id:'event'});
const negative=await call({instance_id:'local001',event_id:'event',offset:-1});
const wrongEvent=await call({instance_id:'local001',event_id:'missing'});
console.log(JSON.stringify({first,second,third,unknown,negative,wrongEvent}));
'''
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            (directory/'optimizer-context.json').write_text(json.dumps(context))
            process=subprocess.run([str(ROOT/'node_modules/node/bin/node'),'--input-type=module','-e',script,str(ROOT/'.pi/optimizer-tools.mjs')],cwd=directory,capture_output=True,text=True)
            self.assertEqual(process.returncode,0,process.stderr)
            result=json.loads(process.stdout)
            pages=[result[k]['details'] for k in ('first','second','third')]
            self.assertEqual(''.join(p['text'] for p in pages),raw)
            self.assertEqual([p['next_offset'] for p in pages],[8000,16000,None])
            self.assertTrue(pages[-1]['done'])
            for k in ('unknown','negative','wrongEvent'):
                self.assertTrue(result[k]['isError'])

    async def test_read_burst_preserves_budget_for_edits_and_finalization(self):
        context=self.context()
        context['max_tool_calls']=6
        script=r'''
const {default:extension}=await import(process.argv[1]);
const tools=new Map(); let active=[];
extension({registerTool:t=>tools.set(t.name,t),setActiveTools:n=>active=n,getActiveTools:()=>active,
  on:(event,handler)=>{if(event==='session_start')handler();}});
const call=(name,args)=>tools.get(name).execute('id',args);
const reads=await Promise.all(Array.from({length:8},()=>call('read_case',{instance_id:'local001'})));
const edit=await call('update_prompt',{content:'General improvement from the evidence'});
const skill=await call('upsert_skill',{name:'budget',content:'Reserve a submission call'});
const invalid=await call('finish_optimization',{diagnosis:'d',expected_effect:'e',evidence_ids:['holdout']});
const finish=await call('finish_optimization',{diagnosis:'d',expected_effect:'e',evidence_ids:['local001']});
console.log(JSON.stringify({reads,edit,skill,invalid,finish}));
'''
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            (directory/'optimizer-context.json').write_text(json.dumps(context))
            process=subprocess.run([str(ROOT/'node_modules/node/bin/node'),'--input-type=module','-e',script,
                str(ROOT/'.pi/optimizer-tools.mjs')],cwd=directory,capture_output=True,text=True)
            self.assertEqual(process.returncode,0,process.stderr)
            result=json.loads(process.stdout)
            self.assertEqual(sum(not r['isError'] for r in result['reads']),3)
            self.assertTrue(all(not r['terminate'] for r in result['reads']))
            self.assertFalse(result['edit']['isError'])
            self.assertFalse(result['skill']['isError'])
            self.assertTrue(result['invalid']['isError'])
            self.assertFalse(result['finish']['isError'])
            self.assertTrue(result['finish']['terminate'])
            self.assertEqual(result['finish']['details']['budget']['accepted_calls'],6)
            self.assertTrue((directory/'optimization.json').exists())

    async def test_pipeline_dry_run_and_candidate_replay(self):
        from sql_evolution.agent import task_message
        import hashlib
        import tomllib
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / 'data'
            data.mkdir()
            task = {'instance_id': 'local001', 'db': 'demo', 'question': 'Count rows'}
            dataset = data / 'spider2-lite.jsonl'
            dataset.write_text(json.dumps(task) + '\n')
            batch = root / 'batch'
            directory = batch / 'local001'
            directory.mkdir(parents=True)
            (batch / 'submissions').mkdir()
            version = current_version(ROOT)
            (batch / 'agent-version.json').write_text(json.dumps(version))
            (batch / 'tasks.json').write_text(json.dumps([task]))
            (batch / 'manifest.json').write_text(json.dumps({'agent_version_sha256': version_hash(version),
                'dataset_sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(), 'max_tool_calls':20, 'max_turns':12}))
            runtime = tomllib.loads((ROOT / '.pi/roles.toml').read_text())['runtime']
            (directory / 'manifest.json').write_text(json.dumps({'runtime': runtime,
                'extension_sha256': hashlib.sha256((ROOT / '.pi/sql-tools.mjs').read_bytes()).hexdigest()}))
            (directory / 'input.txt').write_text(task_message(task, data) + '\n\nBudget: 20 tool calls, 12 assistant turns.')
            (batch / 'evaluation.jsonl').write_text(json.dumps({'instance_id':'local001', 'score':0, 'status':'incorrect', 'matched_gold':'SECRET'}) + '\n')
            context = build_context(batch)
            self.assertNotIn('SECRET', json.dumps(context))
            with patch('sql_evolution.optimizer.run_role', new_callable=AsyncMock) as role:
                report = await optimize(batch, data_dir=data, dry_run=True, output_dir=root / 'dry')
                self.assertEqual(report['status'], 'prepared')
                role.assert_not_awaited()
            async def propose(role, message, *, run_dir, optimizer_context, langfuse):
                run_dir.mkdir()
                candidate = copy.deepcopy(optimizer_context['version'])
                candidate['prompt'] += '\nCheck join cardinality.'
                (run_dir / 'candidate.json').write_text(json.dumps(candidate))
                return {'usage': {'totalTokens': 10}}
            async def replay(**kwargs):
                self.assertEqual(kwargs['ids'], ['local001'])
                self.assertIn('Check join cardinality', kwargs['agent_version']['prompt'])
                path = kwargs['output_dir']
                path.mkdir()
                (path / 'evaluation.jsonl').write_text(json.dumps({'instance_id':'local001', 'score':1}) + '\n')
                return {'batch_dir': str(path)}
            with patch('sql_evolution.optimizer.run_role', side_effect=propose), patch('sql_evolution.agent.run_sample', side_effect=replay):
                report = await optimize(batch, data_dir=data, output_dir=root / 'optimization')
                self.assertEqual(report['status'], 'accepted')
                self.assertTrue((root / 'optimization/changes.diff').exists())
            async def unavailable(**kwargs):
                path = kwargs['output_dir']
                path.mkdir()
                (path / 'evaluation.jsonl').write_text(json.dumps({
                    'instance_id': 'local001', 'score': None, 'status': 'evaluation_error'}))
                return {'batch_dir': str(path)}
            with patch('sql_evolution.optimizer.run_role', side_effect=propose), patch('sql_evolution.agent.run_sample', side_effect=unavailable):
                report = await optimize(batch, data_dir=data, output_dir=root / 'incomplete')
                self.assertEqual(report['status'], 'incomplete')
                self.assertFalse(report['gate']['valid_evaluation'])
            (batch / 'evaluation.jsonl').write_text(json.dumps({'instance_id':'local001', 'score':None}) + '\n')
            with self.assertRaisesRegex(ValueError, 'infrastructure'):
                build_context(batch)
            # Older samples labeled all failed invocations as missing submissions.
            (batch / 'evaluation.jsonl').write_text(json.dumps({
                'instance_id': 'local001', 'score': 0, 'status': 'missing_submission'}))
            for log in (directory/'result.json', batch/'results.jsonl'):
                with self.subTest(log=log.name):
                    failure = {'instance_id': 'local001', 'status': 'error', 'error': 'HTTP 503 from provider'}
                    log.write_text(json.dumps(failure))
                    with self.assertRaisesRegex(ValueError, 'infrastructure'):
                        build_context(batch)
                    log.write_text(json.dumps({**failure, 'error': 'Turn budget exhausted (12)'}))
                    self.assertEqual(build_context(batch)['cases'][0]['evaluation']['score'], 0)
                    log.unlink()
