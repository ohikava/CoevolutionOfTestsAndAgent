#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./run-experiment.sh pilot [runner options]
  ./run-experiment.sh comparison [runner options]
  ./run-experiment.sh resume RUN_DIR [runner options]
  ./run-experiment.sh s3-ls
  ./run-experiment.sh s3-push [RUN_DIR | --all] [--workers N]
  ./run-experiment.sh s3-pull [RUN_NAME | --all] [--workers N]

Use --output-dir DIR to name a new run, --dry-run to prepare it without model
calls, --langfuse to enable telemetry, or --s3-sync (with optional
--s3-sync-interval SECONDS) to auto-pull missing resume runs and periodically
push progress to S3. Paths are relative to the repository.
EOF
}

module="sql_evolution.experiment"
case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    pilot|comparison)
        runner_args=(--config "configs/gepa-$1.toml")
        shift
        ;;
    resume)
        if [[ -z "${2:-}" || "$2" == -* ]]; then
            usage >&2
            exit 2
        fi
        runner_args=(--resume "$2")
        shift 2
        ;;
    s3-ls)
        module="sql_evolution.s3"
        runner_args=(ls)
        shift
        ;;
    s3-push)
        module="sql_evolution.s3"
        runner_args=(push)
        shift
        ;;
    s3-pull)
        module="sql_evolution.s3"
        runner_args=(pull)
        shift
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

uv_args=(run --locked)
if [[ -f .env ]]; then
    uv_args+=(--env-file .env)
fi
exec uv "${uv_args[@]}" python -m "$module" "${runner_args[@]}" "$@"
