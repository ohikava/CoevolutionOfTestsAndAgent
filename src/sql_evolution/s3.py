"""Incremental S3 upload/download for experiment runs under runs/."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import threading
from typing import Mapping

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = ROOT / "runs"


@dataclass(frozen=True)
class S3Config:
    bucket: str
    endpoint: str | None
    region: str | None
    access_id: str
    access_key: str
    prefix: str = "runs"


def load_config(env: Mapping[str, str] | None = None) -> S3Config:
    source = os.environ if env is None else env
    bucket = (source.get("S3_BUCKET") or "").strip()
    endpoint = (source.get("S3_ENDPOINT") or "").strip() or None
    if endpoint and not endpoint.startswith(("http://", "https://")):
        endpoint = f"https://{endpoint}"
    region = (source.get("S3_REGION_CODE") or source.get("AWS_DEFAULT_REGION") or "").strip() or None
    access_id = (source.get("S3_ACCESS_ID") or source.get("S3_ACESS_ID") or "").strip()
    access_key = (source.get("S3_ACCESS_KEY") or "").strip()
    prefix = (source.get("S3_PREFIX") or "runs").strip().strip("/")
    missing = [name for name, val in (
        ("S3_BUCKET", bucket),
        ("S3_ACCESS_ID/S3_ACESS_ID", access_id),
        ("S3_ACCESS_KEY", access_key),
    ) if not val]
    if missing:
        raise ValueError(f"Missing S3 environment variable(s): {', '.join(missing)}")
    return S3Config(
        bucket=bucket,
        endpoint=endpoint,
        region=region,
        access_id=access_id,
        access_key=access_key,
        prefix=prefix or "runs",
    )


def make_client(cfg: S3Config):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=cfg.endpoint,
        region_name=cfg.region,
        aws_access_key_id=cfg.access_id,
        aws_secret_access_key=cfg.access_key,
        config=Config(max_pool_connections=32, retries={"max_attempts": 5, "mode": "standard"}),
    )


def _md5_hex(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _matches_remote(local_path: Path, remote_size: int, remote_etag: str) -> bool:
    if not local_path.is_file():
        return False
    if local_path.stat().st_size != remote_size:
        return False
    etag = (remote_etag or "").strip('"')
    if not etag or "-" in etag:
        return True
    return _md5_hex(local_path) == etag


def _list_remote_objects(client, bucket: str, prefix: str) -> dict[str, tuple[int, str]]:
    paginator = client.get_paginator("list_objects_v2")
    found: dict[str, tuple[int, str]] = {}
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            found[key] = (int(obj.get("Size", 0)), str(obj.get("ETag", "")))
    return found


def list_runs(client, cfg: S3Config) -> list[str]:
    base_prefix = f"{cfg.prefix}/"
    paginator = client.get_paginator("list_objects_v2")
    names: set[str] = set()
    for page in paginator.paginate(Bucket=cfg.bucket, Prefix=base_prefix, Delimiter="/"):
        for item in page.get("CommonPrefixes", []):
            prefix = item["Prefix"]
            name = prefix[len(base_prefix):].strip("/")
            if name:
                names.add(name)
    return sorted(names)


def _normalize_run_name(run_ref: str | Path) -> str:
    name = Path(str(run_ref).rstrip("/")).name
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"Invalid run name: {run_ref!r}")
    return name


def push_run(client, cfg: S3Config, run_dir: Path, *, workers: int = 16) -> dict[str, int]:
    run_path = Path(run_dir).resolve()
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    run_name = _normalize_run_name(run_path.name)
    key_prefix = f"{cfg.prefix}/{run_name}/"
    remote = _list_remote_objects(client, cfg.bucket, key_prefix)

    to_upload: list[tuple[Path, str, int]] = []
    skipped = 0
    for path in sorted(run_path.rglob("*")):
        if not path.is_file():
            continue
        if path.name.endswith(".lock") or ".s3tmp." in path.name:
            continue
        rel = path.relative_to(run_path).as_posix()
        key = key_prefix + rel
        if key in remote and _matches_remote(path, *remote[key]):
            skipped += 1
            continue
        to_upload.append((path, key, path.stat().st_size))

    uploaded = 0
    total_bytes = 0
    if to_upload:
        def _upload(item: tuple[Path, str, int]) -> int:
            local_file, s3_key, size = item
            client.upload_file(str(local_file), cfg.bucket, s3_key)
            return size

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(_upload, item) for item in to_upload]
            for fut in as_completed(futures):
                total_bytes += fut.result()
                uploaded += 1
    return {"uploaded": uploaded, "skipped": skipped, "bytes": total_bytes}


def pull_run(client, cfg: S3Config, run_name: str, runs_root: Path = DEFAULT_RUNS_ROOT, *, workers: int = 16) -> dict[str, int]:
    clean_name = _normalize_run_name(run_name)
    key_prefix = f"{cfg.prefix}/{clean_name}/"
    remote = _list_remote_objects(client, cfg.bucket, key_prefix)
    if not remote:
        raise FileNotFoundError(f"Run '{clean_name}' not found in s3://{cfg.bucket}/{key_prefix}")

    dest_dir = (Path(runs_root).resolve() / clean_name).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    to_download: list[tuple[str, Path, int]] = []
    skipped = 0
    for key, (size, etag) in sorted(remote.items()):
        rel = key[len(key_prefix):]
        target = (dest_dir / rel).resolve()
        try:
            target.relative_to(dest_dir)
        except ValueError as exc:
            raise ValueError(f"Refusing to write outside run directory: {key}") from exc
        if _matches_remote(target, size, etag):
            skipped += 1
            continue
        to_download.append((key, target, size))

    downloaded = 0
    total_bytes = 0
    if to_download:
        def _download(item: tuple[str, Path, int]) -> int:
            s3_key, target_path, size = item
            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target_path.with_name(f"{target_path.name}.s3tmp.{os.getpid()}.{threading.get_ident()}")
            try:
                client.download_file(cfg.bucket, s3_key, str(tmp_path))
                os.replace(tmp_path, target_path)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
            return size

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(_download, item) for item in to_download]
            for fut in as_completed(futures):
                total_bytes += fut.result()
                downloaded += 1
    return {"downloaded": downloaded, "skipped": skipped, "bytes": total_bytes}


def pull_if_missing(run_dir: Path, *, workers: int = 16) -> dict[str, int] | None:
    """Download a run from S3 if its local config.json does not exist yet."""
    target = Path(run_dir).resolve()
    if (target / "config.json").exists():
        return None
    cfg = load_config()
    client = make_client(cfg)
    stats = pull_run(client, cfg, target.name, target.parent, workers=workers)
    print(
        f"[s3-sync] pulled {target.name}: downloaded={stats['downloaded']} "
        f"skipped={stats['skipped']} bytes={stats['bytes']}",
        flush=True,
    )
    return stats


@asynccontextmanager
async def periodic_s3_sync(
    run_dir: Path,
    *,
    enabled: bool = True,
    interval: float = 300.0,
    workers: int = 16,
    push_fn=None,
):
    """Periodically push run_dir to S3 in the background and once more on exit."""
    if not enabled:
        yield
        return
    if interval <= 0:
        raise ValueError("s3_sync_interval must be positive")
    target = Path(run_dir).resolve()
    if push_fn is None:
        cfg = load_config()
        client = make_client(cfg)
        sync_call = lambda path: push_run(client, cfg, path, workers=workers)
    else:
        sync_call = push_fn

    sync_lock = asyncio.Lock()

    async def _run_once(tag: str) -> None:
        async with sync_lock:
            try:
                stats = await asyncio.to_thread(sync_call, target)
                if isinstance(stats, dict) and stats.get("uploaded", 0) > 0:
                    print(
                        f"[s3-sync] {tag} {target.name}: uploaded={stats['uploaded']} "
                        f"skipped={stats['skipped']} bytes={stats['bytes']}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[s3-sync] warning ({tag}): {exc}", file=sys.stderr, flush=True)

    async def _loop() -> None:
        while True:
            await asyncio.sleep(interval)
            await _run_once("periodic")

    task = asyncio.create_task(_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await _run_once("final")


def _resolve_local_run_dir(run_arg: str, runs_root: Path) -> Path:
    direct = Path(run_arg)
    if direct.is_dir():
        return direct
    candidate = runs_root / run_arg
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"Run directory not found: {run_arg}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Incremental S3 sync for experiment runs")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ls", help="List runs stored in S3")

    p_push = sub.add_parser("push", help="Upload a run directory (or --all) to S3")
    p_push.add_argument("run_dir", nargs="?", help="Path or name of run under runs/")
    p_push.add_argument("--all", action="store_true", help="Upload every run directory under runs/")
    p_push.add_argument("--workers", type=int, default=16)

    p_pull = sub.add_parser("pull", help="Download a run (or --all) from S3 into runs/")
    p_pull.add_argument("run_name", nargs="?", help="Run name (or runs/<name>) to download")
    p_pull.add_argument("--all", action="store_true", help="Download every run from S3")
    p_pull.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    p_pull.add_argument("--workers", type=int, default=16)

    args = parser.parse_args(argv)
    try:
        cfg = load_config()
        client = make_client(cfg)
        if args.command == "ls":
            runs = list_runs(client, cfg)
            if not runs:
                print(f"(no runs in s3://{cfg.bucket}/{cfg.prefix}/)")
            else:
                for name in runs:
                    print(name)
            return 0
        if args.command == "push":
            if bool(args.all) == bool(args.run_dir):
                parser.error("Specify either a RUN_DIR or --all")
            targets = (
                sorted(p for p in DEFAULT_RUNS_ROOT.iterdir() if p.is_dir())
                if args.all
                else [_resolve_local_run_dir(args.run_dir, DEFAULT_RUNS_ROOT)]
            )
            for target in targets:
                stats = push_run(client, cfg, target, workers=args.workers)
                print(
                    f"[s3-push] {target.name}: uploaded={stats['uploaded']} "
                    f"skipped={stats['skipped']} bytes={stats['bytes']}",
                    flush=True,
                )
            return 0
        if args.command == "pull":
            if bool(args.all) == bool(args.run_name):
                parser.error("Specify either a RUN_NAME or --all")
            names = list_runs(client, cfg) if args.all else [_normalize_run_name(args.run_name)]
            for name in names:
                stats = pull_run(client, cfg, name, args.runs_root, workers=args.workers)
                print(
                    f"[s3-pull] {name}: downloaded={stats['downloaded']} "
                    f"skipped={stats['skipped']} bytes={stats['bytes']}",
                    flush=True,
                )
            return 0
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
