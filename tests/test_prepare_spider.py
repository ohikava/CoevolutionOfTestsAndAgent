import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile


class SpiderSetupTests(unittest.TestCase):
    def test_prepare_pinned_corpus_and_preserve_existing_installation(self):
        from sql_evolution import prepare_spider

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream = root/'upstream'
            lite = upstream/'spider2-lite'
            docs = lite/'resource/documents'
            docs.mkdir(parents=True)
            (docs/'notes.md').write_text('Definition used by the task')
            (lite/'spider2-lite.jsonl').write_text(json.dumps({'instance_id': 'local001', 'db': 'Demo',
                    'question': 'Read x', 'external_knowledge': 'notes.md'}) + '\n')
            gold = lite/'evaluation_suite/gold'
            (gold/'exec_result').mkdir(parents=True)
            (gold/'exec_result/local001.csv').write_text('x\n1\n')
            (gold/'spider2lite_eval.jsonl').write_text('{"instance_id":"local001"}\n')
            def git(*args):
                return subprocess.check_output(['git', '-C', str(upstream), *args], text=True).strip()
            git('init', '--quiet')
            git('add', '.')
            git('-c', 'user.name=Test', '-c', 'user.email=test@example.org', 'commit', '--quiet', '-m', 'data')
            revision = git('rev-parse', 'HEAD')
            (docs/'notes.md').write_text('Later revision')
            archive = root/'sqlite.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('sqlite/Demo.sqlite', b'database bytes')
                z.writestr('__MACOSX/sqlite/._Demo.sqlite', b'metadata')
            target = root/'new-install/spider2-lite'
            with patch.object(prepare_spider, 'METADATA_URL', str(upstream)), \
                 patch.object(prepare_spider, 'METADATA_REVISION', revision), \
                 patch.object(prepare_spider, 'SQLITE_URL', archive.as_uri()), \
                 patch.object(prepare_spider, 'SQLITE_SHA256', hashlib.sha256(archive.read_bytes()).hexdigest()):
                with patch.object(prepare_spider, 'SQLITE_SHA256', '0'*64):
                    with self.assertRaisesRegex(ValueError, 'SHA256'):
                        prepare_spider.install(target)
                self.assertFalse(target.exists())
                prepare_spider.install(target)
                self.assertEqual((target/'resource/databases/Demo.sqlite').read_bytes(), b'database bytes')
                self.assertEqual((target/'resource/documents/notes.md').read_text(), 'Definition used by the task')
                self.assertEqual((target/'evaluation_suite/gold/exec_result/local001.csv').read_text(), 'x\n1\n')
                with self.assertRaises(FileExistsError):
                    prepare_spider.install(target)
