"""Explicit, opt-in tracing; no network client is created when disabled."""

from collections.abc import Iterator
from contextlib import contextmanager
import os

from langfuse import Langfuse, LangfuseSpan, propagate_attributes


@contextmanager
def tracing_client(*, enabled: bool = True) -> Iterator[Langfuse | None]:
    """Read LANGFUSE_* from environment and flush events after the run."""
    if not enabled:
        yield None
        return

    required = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError("Langfuse enabled but missing: " + ", ".join(missing))

    client = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        base_url=os.environ["LANGFUSE_BASE_URL"],
    )
    try:
        yield client
    finally:
        client.flush()


@contextmanager
def task_trace(
    client: Langfuse | None,
    *,
    run_id: str,
    task_id: str,
    iteration: int,
    agent_version: str,
    dataset_version: str,
) -> Iterator[LangfuseSpan | None]:
    """Create one trace per task, grouped into a run session.

    No question, SQL, reference answer or configuration secrets are uploaded here.
    Call from a task context without an enclosing active observation so each task
    has its own root trace. Record trace/span IDs in local predictions.
    """
    if client is None:
        yield None
        return

    with propagate_attributes(
        session_id=run_id,
        tags=["sql-evolution"],
        metadata={
            "run_id": run_id,
            "task_id": task_id,
            "iteration": iteration,
            "agent_version": agent_version,
            "dataset_version": dataset_version,
        },
    ):
        with client.start_as_current_observation(
            name="sql-task", as_type="span"
        ) as span:
            yield span
