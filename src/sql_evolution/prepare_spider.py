"""Install the pinned Spider 2.0-Lite metadata and SQLite databases in a fresh directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
import zipfile

from sql_evolution.sql_server import DEFAULT_DATA

METADATA_URL = 'https://github.com/xlang-ai/Spider2.git'
METADATA_REVISION = 'cafb867313aab4e674652054198f383cf4018943'
SQLITE_URL = ('https://drive.usercontent.google.com/download?id=1coEVsCZq-Xvj9p2TnhBFoFTsY-UoYGmG'
              '&export=download&authuser=0&confirm=t')
SQLITE_SHA256 = 'd56acf7c9d89be4bdf1f4f1281f4a03d91735f1858f6d6d0cfe0f9d562e3a94f'


def install(target: Path, archive: Path | None = None) -> None:
    if target.exists():
        raise FileExistsError(f'Data directory already exists: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        work = Path(staging)
        checkout = work/'metadata'
        checkout.mkdir()
        git = ['git', '-C', str(checkout)]
        subprocess.run([*git, 'init', '--quiet'], check=True)
        subprocess.run([*git, 'remote', 'add', 'origin', METADATA_URL], check=True)
        subprocess.run([*git, 'sparse-checkout', 'set', '--no-cone', '/spider2-lite/spider2-lite.jsonl',
                        '/spider2-lite/resource/documents/', '/spider2-lite/evaluation_suite/gold/'], check=True)
        subprocess.run([*git, 'fetch', '--quiet', '--depth=1', '--filter=blob:none', 'origin', METADATA_REVISION],
                       check=True)
        subprocess.run([*git, 'checkout', '--quiet', '--detach', METADATA_REVISION], check=True)
        if archive is None:
            archive = work/'sqlite.zip'
            with urlopen(SQLITE_URL, timeout=120) as response, archive.open('wb') as dest:
                shutil.copyfileobj(response, dest)
        with archive.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != SQLITE_SHA256:
                raise ValueError(f'SQLite archive SHA256 differs from the pinned release: {archive}')

        data = checkout/'spider2-lite'
        tasks = (json.loads(line) for line in (data/'spider2-lite.jsonl').read_text().splitlines() if line)
        names = {t['db'] + '.sqlite' for t in tasks if t['instance_id'].startswith('local')}
        db_dir = data/'resource/databases'
        db_dir.mkdir()
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                name = Path(entry.filename).name
                if not entry.is_dir() and name in names and '__MACOSX' not in Path(entry.filename).parts:
                    with z.open(entry) as source, (db_dir/name).open('xb') as dest:
                        shutil.copyfileobj(source, dest)
        missing = names - {p.name for p in db_dir.iterdir()}
        if missing:
            raise ValueError(f'Missing SQLite databases: {sorted(missing)}')
        data.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--sqlite-archive', type=Path, help='Reuse a previously downloaded local_sqlite.zip')
    args = parser.parse_args()
    try:
        install(args.output_dir.resolve(), args.sqlite_archive)
    except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Spider 2.0-Lite installed in {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
