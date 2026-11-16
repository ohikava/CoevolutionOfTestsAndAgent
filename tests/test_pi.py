"""Exercise the RPC boundary using an actual subprocess, without LLM calls."""

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from sql_evolution.pi import _execute, prepare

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

    async def test_profiles_disable_implicit_context_and_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            for role in ("agent", "optimizer", "generator"):
                command, env, manifest = prepare(role, Path(directory) / role)
                self.assertIn("--no-tools", command)
                self.assertIn("--no-context-files", command)
                self.assertIn("--no-mcp", command)
                self.assertEqual(env["PI_CODING_AGENT_DIR"], str(Path(directory) / role / "pi-agent"))
                self.assertEqual(manifest["role"], role)


if __name__ == "__main__":
    unittest.main()
