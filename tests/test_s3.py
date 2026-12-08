import asyncio
import hashlib
from pathlib import Path
import tempfile
import unittest

from sql_evolution.s3 import S3Config, list_runs, load_config, periodic_s3_sync, pull_run, push_run


class FakePaginator:
    def __init__(self, client):
        self.client = client

    def paginate(self, Bucket, Prefix="", Delimiter=None):
        assert Bucket == self.client.bucket
        contents = []
        common = set()
        for key, data in sorted(self.client.objects.items()):
            if not key.startswith(Prefix):
                continue
            rest = key[len(Prefix):]
            if Delimiter and Delimiter in rest:
                common.add(Prefix + rest.split(Delimiter, 1)[0] + Delimiter)
            else:
                etag = self.client.etags.get(key) or f'"{hashlib.md5(data).hexdigest()}"'
                contents.append({"Key": key, "Size": len(data), "ETag": etag})
        page = {}
        if contents:
            page["Contents"] = contents
        if common:
            page["CommonPrefixes"] = [{"Prefix": p} for p in sorted(common)]
        yield page


class FakeS3Client:
    def __init__(self, bucket="test-bucket"):
        self.bucket = bucket
        self.objects: dict[str, bytes] = {}
        self.etags: dict[str, str] = {}
        self.uploads: list[str] = []
        self.downloads: list[str] = []

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return FakePaginator(self)

    def upload_file(self, filename, bucket, key):
        assert bucket == self.bucket
        self.objects[key] = Path(filename).read_bytes()
        self.uploads.append(key)

    def download_file(self, bucket, key, filename):
        assert bucket == self.bucket
        Path(filename).write_bytes(self.objects[key])
        self.downloads.append(key)


class S3SyncTests(unittest.TestCase):
    def test_load_config_accepts_access_id_and_acess_id_typo_and_strips_prefix(self):
        cfg = load_config({
            "S3_BUCKET": " my-bucket ",
            "S3_ENDPOINT": "https://s3.example.com",
            "S3_REGION_CODE": "ru-1",
            "S3_ACESS_ID": "id-typo",
            "S3_ACCESS_KEY": "secret",
            "S3_PREFIX": "/custom/runs/",
        })
        self.assertEqual(cfg.bucket, "my-bucket")
        self.assertEqual(cfg.access_id, "id-typo")
        self.assertEqual(cfg.prefix, "custom/runs")

        cfg2 = load_config({
            "S3_BUCKET": "b",
            "S3_ENDPOINT": "s3.eu-central-2.idrivee2.com",
            "S3_ACCESS_ID": "id-exact",
            "S3_ACESS_ID": "id-typo",
            "S3_ACCESS_KEY": "secret",
        })
        self.assertEqual(cfg2.access_id, "id-exact")
        self.assertEqual(cfg2.endpoint, "https://s3.eu-central-2.idrivee2.com")
        self.assertEqual(cfg2.prefix, "runs")

    def test_push_skips_lock_files_and_unchanged_etags_and_uploads_changed(self):
        client = FakeS3Client("test-bucket")
        cfg = S3Config(bucket="test-bucket", endpoint=None, region=None, access_id="a", access_key="b")
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "my-run"
            (run_dir / "sub").mkdir(parents=True)
            (run_dir / "state.json").write_text('{"v": 1}')
            (run_dir / "sub/data.txt").write_text("hello")
            (run_dir / "runner.lock").write_text("")
            (run_dir / "sub/telemetry-worker.lock").write_text("")

            first = push_run(client, cfg, run_dir, workers=2)
            self.assertEqual(first["uploaded"], 2)
            self.assertEqual(first["skipped"], 0)
            self.assertIn("runs/my-run/state.json", client.objects)
            self.assertIn("runs/my-run/sub/data.txt", client.objects)
            self.assertNotIn("runs/my-run/runner.lock", client.objects)
            self.assertNotIn("runs/my-run/sub/telemetry-worker.lock", client.objects)

            # Second push with no changes skips everything
            second = push_run(client, cfg, run_dir, workers=2)
            self.assertEqual(second["uploaded"], 0)
            self.assertEqual(second["skipped"], 2)

            # Modify one file -> only that file re-uploads
            (run_dir / "state.json").write_text('{"v": 2}')
            third = push_run(client, cfg, run_dir, workers=2)
            self.assertEqual(third["uploaded"], 1)
            self.assertEqual(third["skipped"], 1)
            self.assertEqual(client.objects["runs/my-run/state.json"], b'{"v": 2}')

    def test_pull_skips_matching_local_files_and_writes_atomically(self):
        client = FakeS3Client("test-bucket")
        cfg = S3Config(bucket="test-bucket", endpoint=None, region=None, access_id="a", access_key="b")
        client.objects["runs/demo/config.json"] = b'{"ok": true}'
        client.objects["runs/demo/nested/out.txt"] = b"payload"
        # Multipart ETag simulation
        client.objects["runs/demo/big.bin"] = b"1234567890"
        client.etags["runs/demo/big.bin"] = '"deadbeef-2"'

        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            first = pull_run(client, cfg, "demo", runs_root, workers=2)
            self.assertEqual(first["downloaded"], 3)
            self.assertEqual(first["skipped"], 0)
            self.assertEqual((runs_root / "demo/config.json").read_bytes(), b'{"ok": true}')
            self.assertEqual((runs_root / "demo/nested/out.txt").read_bytes(), b"payload")
            self.assertEqual((runs_root / "demo/big.bin").read_bytes(), b"1234567890")
            self.assertEqual(list((runs_root / "demo").rglob("*.s3tmp.*")), [])

            # Second pull skips all 3 (including multipart ETag matched by size)
            second = pull_run(client, cfg, "demo", runs_root, workers=2)
            self.assertEqual(second["downloaded"], 0)
            self.assertEqual(second["skipped"], 3)

    def test_pull_rejects_path_traversal_keys(self):
        client = FakeS3Client("test-bucket")
        cfg = S3Config(bucket="test-bucket", endpoint=None, region=None, access_id="a", access_key="b")
        client.objects["runs/evil/../../escape.txt"] = b"boom"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                pull_run(client, cfg, "evil", Path(tmp), workers=1)

    def test_pull_missing_run_raises_file_not_found(self):
        client = FakeS3Client("test-bucket")
        cfg = S3Config(bucket="test-bucket", endpoint=None, region=None, access_id="a", access_key="b")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                pull_run(client, cfg, "nonexistent", Path(tmp), workers=1)

    def test_list_runs_returns_sorted_run_names(self):
        client = FakeS3Client("test-bucket")
        cfg = S3Config(bucket="test-bucket", endpoint=None, region=None, access_id="a", access_key="b")
        client.objects["runs/beta/state.json"] = b"{}"
        client.objects["runs/alpha/sub/a.json"] = b"{}"
        client.objects["other/gamma/x.json"] = b"{}"
        self.assertEqual(list_runs(client, cfg), ["alpha", "beta"])


class PeriodicS3SyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_periodic_sync_pushes_periodically_and_on_exit(self):
        calls = []

        def fake_push(run_dir):
            calls.append(run_dir)
            return {"uploaded": 1, "skipped": 0, "bytes": 10}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "demo"
            run_dir.mkdir()
            async with periodic_s3_sync(run_dir, enabled=True, interval=0.02, push_fn=fake_push):
                await asyncio.sleep(0.07)
            self.assertGreaterEqual(len(calls), 2)
            self.assertTrue(all(c == run_dir.resolve() for c in calls))

    async def test_periodic_sync_swallows_errors_and_still_runs_final_push(self):
        attempts = []

        def flaky_push(run_dir):
            attempts.append(len(attempts) + 1)
            if len(attempts) == 1:
                raise OSError("temporary s3 outage")
            return {"uploaded": 0, "skipped": 1, "bytes": 0}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "demo"
            run_dir.mkdir()
            with self.assertRaises(RuntimeError):
                async with periodic_s3_sync(run_dir, enabled=True, interval=0.02, push_fn=flaky_push):
                    await asyncio.sleep(0.04)
                    raise RuntimeError("experiment interrupted")
            self.assertGreaterEqual(len(attempts), 2)

    async def test_periodic_sync_disabled_is_noop(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            async with periodic_s3_sync(Path(tmp), enabled=False, interval=0.01, push_fn=lambda d: calls.append(d)):
                await asyncio.sleep(0.03)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
