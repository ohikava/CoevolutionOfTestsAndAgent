# S3 Run Sync & Cross-Machine Resume — Design

## Intent & Why
Allow experiment runs stored under `runs/` (ignored by git) to be uploaded to S3-compatible object storage and downloaded on another machine to seamlessly continue via `./run-experiment.sh resume`.

## Goals
- Upload one run directory or all runs under `runs/` to S3 incrementally (skipping unchanged files and transient `*.lock` files).
- Download a run (or all runs) from S3 into local `runs/` and list available runs in S3.
- Support cross-machine `resume` when a run was created on a different machine (different repo root path, OS, Python patch version, or OS-specific installed packages).
- Use existing `.env` credentials (`S3_BUCKET`, `S3_ENDPOINT`, `S3_REGION_CODE`, `S3_ACESS_ID` / `S3_ACCESS_ID`, `S3_ACCESS_KEY`).

## Non-Goals (Phase 1 / Approach A)
- Automatic background syncing during experiment execution (deferred to Phase 2 / Approach C after Approach A is verified live).
- Deleting remote objects automatically on local deletion.

## Approaches Considered
- **Approach A (Chosen):** Manual incremental file-by-file sync via `boto3` (`s3-ls`, `s3-push`, `s3-pull`) with parallel transfers + cross-machine `resume` path/env portability. Fast incremental updates, individual files inspectable in S3, easy to build Approach C on top later.
- **Approach B:** Single `.tar.gz` archive per run. Fewer S3 requests, but re-uploads the entire run on every sync and hides individual artifacts like `summary.json`.
- **Approach C (Phase 2):** Approach A + automatic `--s3-sync` in the experiment runner. Deferred until Approach A is tested live.

## Design (Approach A)
1. **Dependency:** Add `boto3` to `pyproject.toml` (locked via `uv`).
2. **New module `src/sql_evolution/s3.py`:**
   - Reads S3 config from environment: `S3_BUCKET`, `S3_ENDPOINT`, `S3_REGION_CODE`, `S3_ACCESS_ID` (falling back to `S3_ACESS_ID` as currently in `.env`), `S3_ACCESS_KEY`, optional `S3_PREFIX` (default `runs`).
   - Also clean up the stray space in `.env` (`S3_BUCKET =...` → `S3_BUCKET=...`) if needed, and document the keys in `.env.example`.
   - Commands:
     - `ls`: lists top-level run prefixes under `<prefix>/` in the bucket.
     - `push <RUN_DIR>` or `push --all`: walks files, skips `*.lock` and `telemetry-worker.json` / `sql-service.log`? (keep logs or skip only `*.lock`; skip only `*.lock` so logs are preserved), compares local file size + MD5 ETag against remote object listing, and uploads only new/changed files using a thread pool (e.g. 16 workers).
     - `pull <RUN_NAME>` or `pull --all`: lists remote objects under `<prefix>/<RUN_NAME>/`, skips local files whose size + MD5 already match remote ETag, downloads missing/changed files into `runs/<RUN_NAME>/` atomically (temp file + rename) using a thread pool.
3. **CLI integration in `run-experiment.sh`:**
   - `./run-experiment.sh s3-ls`
   - `./run-experiment.sh s3-push [RUN_DIR | --all]`
   - `./run-experiment.sh s3-pull <RUN_NAME | --all>`
4. **Cross-machine `resume` portability (`src/sql_evolution/experiment.py`, `src/sql_evolution/tracing.py`):**
   - `data_dir`: if `Path(manifest['data_dir'])` does not exist locally, fall back to `DEFAULT_DATA` (`ROOT / 'data/spider2/spider2-lite'`).
   - `execution_dir` in `completed.json`: if `Path(value['execution_dir'])` does not exist locally, resolve `directory / Path(value['execution_dir']).name` (i.e. `attempt-XXXX` inside the current task directory).
   - Environment check in `Experiment.__init__`: when resuming on another machine, add an explicit `--allow-env-mismatch` flag (or warn instead of hard-failing on Python/Node/OS package differences while still enforcing config, split, planned_runs, and GEPA version integrity). *My call: keep `gepa_version`, `config_sha256`, `splits_sha256`, `planned_runs_sha256`, and `initial_agent_sha256` strict, and allow `python`/`node`/`python_packages` differences with a clear warning on `resume` (or flag) so macOS → Linux resume works out of the box.*
5. **Verification:**
   - Unit tests for S3 config parsing, incremental push/pull/ls (mocked S3 client), and cross-machine `resume` with relocated `data_dir` and `execution_dir`.
   - Live smoke test against the configured S3 bucket (`s3-push` a small run, `s3-ls`, `s3-pull` to verify round-trip).
