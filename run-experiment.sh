#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./run-experiment.sh pilot [runner options]
  ./run-experiment.sh comparison [runner options]
  ./run-experiment.sh resume RUN_DIR [runner options]

Use --output-dir DIR to name a new run, --dry-run to prepare it without model
calls, or --langfuse to enable telemetry. Paths are relative to the repository.
EOF
}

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
exec uv "${uv_args[@]}" python -m sql_evolution.experiment "${runner_args[@]}" "$@"
