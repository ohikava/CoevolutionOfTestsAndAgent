"""Tracing covers every role and preserves failure usage without uploading content."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from sql_evolution.pi import run_role
from sql_evolution.tracing import PiObservations, tracing_client


class TracingTests(unittest.IsolatedAsyncioTestCase):
    def test_disabled_does_not_create_client(self):
        with patch('sql_evolution.tracing.Langfuse') as constructor:
            with tracing_client(enabled=False) as client:
                self.assertIsNone(client)
            constructor.assert_not_called()

    def test_rpc_observations_and_interrupted_tool(self):
        client = MagicMock()
        observer = PiObservations(client, 'model')
        observer({'type': 'turn_start'})
        observer({'type': 'message_end', 'message': {'role': 'assistant',
            'content': 'PRIVATE', 'usage': {'input': 10, 'output': 3,
            'cacheRead': 2, 'cost': {'total': 0.01}}, 'stopReason': 'toolUse'}})
        generation = client.start_observation.return_value
        self.assertEqual(generation.update.call_args.kwargs['usage_details'],
            {'input': 10, 'output': 3, 'cache_read_input_tokens': 2})
        observer({'type': 'tool_execution_start', 'toolCallId': '1', 'toolName': 'execute_sql',
                  'args': {'sql': 'PRIVATE'}})
        observer.close()
        self.assertEqual(generation.update.call_args.kwargs['level'], 'ERROR')
        self.assertNotIn('PRIVATE', str(client.mock_calls))

    async def test_all_roles_export_usage_on_failure_and_flush(self):
        async def fail(command, env, run_dir, *args, **kwargs):
            (run_dir / 'events.jsonl').write_text(json.dumps({'type': 'message_end',
                'message': {'role': 'assistant', 'usage': {'totalTokens': 42}}}) + '\n')
            raise RuntimeError('provider failed')

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
            'OPENROUTER_API_KEY': 'test', 'LANGFUSE_PUBLIC_KEY': 'test',
            'LANGFUSE_SECRET_KEY': 'test', 'LANGFUSE_BASE_URL': 'http://localhost'}), \
             patch('sql_evolution.tracing.Langfuse') as constructor, \
             patch('sql_evolution.pi._execute', side_effect=fail):
            client = constructor.return_value
            span = client.start_as_current_observation.return_value.__enter__.return_value
            span.trace_id, span.id = 'trace', 'span'
            for role in ('agent', 'optimizer', 'generator'):
                directory = Path(temp) / role
                with self.assertRaisesRegex(RuntimeError, 'provider failed'):
                    await run_role(role, 'task', run_dir=directory, langfuse=True)
                metadata = span.update.call_args.kwargs['metadata']
                self.assertEqual(metadata['usage']['totalTokens'], 42)
                self.assertEqual(metadata['status'], 'error')
                self.assertEqual(json.loads((directory / 'result.json').read_text())['trace_id'], 'trace')
            self.assertEqual(client.flush.call_count, 3)
