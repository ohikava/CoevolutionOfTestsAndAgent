"""Exercise the RPC boundary using an actual subprocess, without LLM calls."""

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from sql_evolution.pi import _execute, prepare, run_role

FAKE = '''
import json, sys, time
for line in sys.stdin:
    request = json.loads(line)
    command = request["type"]
    data = {}
    if command == "get_state":
        data = {"model": {"id": "test-model"}}
    if command == "get_messages":
        data = {"messages": [{"role": "assistant", "stopReason": "STOP_REASON",
                "errorMessage": "provider failed", "content": [{"type": "text", "text": "SELECT 1;"}],
                "usage": {"input": 10, "output": 3}}]}
    print(json.dumps({"type": "response", "id": request["id"], "success": True, "data": data}), flush=True)
    if command == "prompt":
        time.sleep(DELAY)
        print(json.dumps({"type": "agent_end"}), flush=True)
        print(json.dumps({"type": "agent_settled", "aborted": False}), flush=True)
'''


class PiTests(unittest.IsolatedAsyncioTestCase):
    async def execute(self, directory, *, check=False, stop="stop", delay=0, timeout=3):
        script = Path(directory) / "fake.py"
        script.write_text(FAKE.replace("STOP_REASON", stop).replace("DELAY", str(delay)))
        return await _execute([sys.executable, str(script)], os.environ.copy(),
                              Path(directory), "task", check, timeout)

    async def test_answer_and_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            result = await self.execute(directory)
            self.assertEqual(result["answer"], "SELECT 1;")
            self.assertEqual(result["usage"]["output"], 3)
            self.assertEqual((Path(directory) / "answer.txt").read_text(), "SELECT 1;")

    async def test_doctor_does_not_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            result = await self.execute(directory, check=True)
            self.assertEqual(result["status"], "ready")
            events = [json.loads(line) for line in (Path(directory) / "events.jsonl").read_text().splitlines()]
            self.assertEqual(len(events), 1)
            self.assertFalse((Path(directory) / "input.txt").exists())

    async def test_provider_error_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "provider failed"):
                await self.execute(directory, stop="error")

    async def test_timeout_terminates_process(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TimeoutError):
                await self.execute(directory, delay=30, timeout=0.1)

    async def test_roles_have_no_default_timeout_and_execute_accepts_none(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, manifest = prepare("agent", Path(directory) / "agent")
            self.assertNotIn("timeout_seconds", manifest["runtime"])
            result = await self.execute(directory, timeout=None)
            self.assertEqual(result["status"], "completed")

    async def test_profiles_enable_turn_level_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "generator"
            prepare("generator", run_dir)
            settings = json.loads((run_dir / "pi-agent" / "settings.json").read_text())
            self.assertTrue(settings["retry"]["enabled"])
            self.assertGreaterEqual(settings["retry"]["maxRetries"], 3)

    async def test_profiles_disable_implicit_context_and_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            for role in ("agent", "optimizer", "generator"):
                command, env, manifest = prepare(role, Path(directory) / role)
                self.assertIn("--no-tools", command)
                self.assertIn("--no-context-files", command)
                self.assertIn("--no-mcp", command)
                self.assertEqual(env["PI_CODING_AGENT_DIR"], str(Path(directory) / role / "pi-agent"))
                self.assertEqual(manifest["role"], role)

    async def test_sql_tools_only_for_solver_and_snapshotted(self):
        context = {"db": "demo", "url": "http://127.0.0.1:8000",
                   "max_tool_calls": 20, "max_turns": 12}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'solver'
            command, _, manifest = prepare('agent', path, sql_context=context)
            self.assertIn('--no-extensions', command)
            self.assertIn('--extension', command)
            self.assertIn('--no-builtin-tools', command)
            self.assertNotIn('--no-tools', command)
            self.assertTrue((path / 'sql-tools.mjs').is_file())
            self.assertEqual(manifest['sql_context']['db'], 'demo')
            for role in ('optimizer', 'generator'):
                with self.assertRaises(ValueError):
                    prepare(role, Path(directory) / role, sql_context=context)

    async def test_waits_for_settled_and_sums_turn_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'fake.py'
            source = FAKE.replace('STOP_REASON', 'stop').replace('DELAY', '0')
            # A recovery run can start after agent_end; only agent_settled is final.
            source = source.replace('print(json.dumps({"type": "agent_end"}), flush=True)',
                'print(json.dumps({"type": "agent_end"}), flush=True)\n'
                '        print(json.dumps({"type": "turn_start"}), flush=True)')
            source = source.replace('print(json.dumps({"type": "response"',
                'if command == "get_messages": data["messages"] *= 2\n'
                '    print(json.dumps({"type": "response"')
            script.write_text(source)
            result = await _execute([sys.executable, str(script)], os.environ.copy(),
                                    Path(directory), 'task', False, 3)
            self.assertEqual(result['turns'], 1)
            self.assertEqual(result['usage']['input'], 20)

    async def test_turn_budget_stops_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'fake.py'
            source = FAKE.replace('STOP_REASON', 'stop').replace('DELAY', '0')
            source = source.replace('print(json.dumps({"type": "agent_end"}), flush=True)',
                'print(json.dumps({"type": "turn_start"}), flush=True)\n'
                '        print(json.dumps({"type": "turn_start"}), flush=True)')
            script.write_text(source)
            with self.assertRaisesRegex(RuntimeError, 'budget exhausted'):
                await _execute([sys.executable, str(script)], os.environ.copy(),
                               Path(directory), 'task', False, 3, max_turns=1)

    async def optimizer_completion(self, directory, mode):
        from sql_evolution.artifacts import current_version
        from sql_evolution.pi import ROOT
        directory = Path(directory)
        version = current_version(ROOT)
        (directory/'candidate.json').write_text(json.dumps(version))
        (directory/'optimizer-context.json').write_text('{}')
        tools = ['read_case','read_tool_result','update_prompt','upsert_skill',
                 'delete_skill','update_tool_description','finish_optimization']
        (directory/'optimizer-tools-ready.json').write_text(json.dumps({'tools':tools}))
        script = directory/'completion.py'
        script.write_text(r'''import json,sys,os
from pathlib import Path
messages=[]
prompts=0
for line in sys.stdin:
    req=json.loads(line)
    kind=req['type']
    data={}
    if kind=='get_state': data={'model':{'id':'fake'}}
    if kind=='get_messages': data={'messages':messages}
    print(json.dumps({'type':'response','id':req['id'],'success':True,'data':data}),flush=True)
    if kind=='prompt':
        prompts+=1
        with open('prompts.jsonl','a') as out: out.write(json.dumps({'pid':os.getpid(),'message':req['message']})+'\n')
        candidate=json.loads(Path('candidate.json').read_text())
        if prompts==1:
            candidate['prompt']+='\nPreserved optimizer improvement.'
            Path('candidate.json').write_text(json.dumps(candidate))
        elif MODE=='finish':
            assert candidate['prompt'].endswith('Preserved optimizer improvement.')
            assert Path('optimizer-finalization.json').exists()
            Path('optimization.json').write_text(json.dumps({'diagnosis':'Budget management',
                'evidence_ids':['local001'],'expected_effect':'Submit within budget'}))
        message={'role':'assistant','stopReason':'stop','content':[{'type':'text','text':'Diagnosis in prose'}],
                 'usage':{'totalTokens':10,'cost':{'total':.01}}}
        messages.append(message)
        print(json.dumps({'type':'turn_start'}),flush=True)
        print(json.dumps({'type':'message_end','message':message}),flush=True)
        print(json.dumps({'type':'agent_settled','aborted':False}),flush=True)
'''.replace('MODE',repr(mode)))
        return await _execute([sys.executable,str(script)],os.environ.copy(),directory,'Optimize',False,3,max_turns=1)

    async def test_missing_optimizer_finish_is_requested_in_same_session_preserving_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            result=await self.optimizer_completion(directory,'finish')
            self.assertEqual(result['completion_reminders'],1)
            self.assertEqual(result['turns'],2)
            self.assertEqual(result['usage']['totalTokens'],20)
            prompts=[json.loads(line) for line in (Path(directory)/'prompts.jsonl').read_text().splitlines()]
            self.assertEqual(len({p['pid'] for p in prompts}),1)
            self.assertIn('finish_optimization',prompts[1]['message'])
            self.assertIn('Budget management',result['answer'])

    async def test_optimizer_completion_reminders_are_bounded_and_never_fake_success(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError,'after 2 completion reminders'):
                await self.optimizer_completion(directory,'never')
            self.assertFalse((Path(directory)/'optimization.json').exists())
            self.assertEqual(len((Path(directory)/'prompts.jsonl').read_text().splitlines()),3)
            result={}
            from sql_evolution.pi import _recover_usage
            _recover_usage(Path(directory),result)
            self.assertEqual(result['usage']['totalTokens'],30)

    async def test_failed_run_retains_reported_usage(self):
        async def fail(command, env, run_dir, *args, **kwargs):
            event = {'type': 'message_end', 'message': {'role': 'assistant', 'text': 'a\u2028b',
                     'usage': {'totalTokens': 25, 'cost': {'total': 0.001}}}}
            (run_dir / 'events.jsonl').write_text(json.dumps(event, ensure_ascii=False) + '\n')
            raise RuntimeError('later turn failed')
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {'OPENROUTER_API_KEY': 'test'}), \
             patch('sql_evolution.pi._execute', side_effect=fail):
            run_dir = Path(directory) / 'run'
            with self.assertRaisesRegex(RuntimeError, 'later turn failed'):
                await run_role('agent', 'task', run_dir=run_dir)
            result = json.loads((run_dir / 'result.json').read_text())
            self.assertEqual(result['status'], 'error')
            self.assertEqual(result['usage']['totalTokens'], 25)


if __name__ == "__main__":
    unittest.main()
