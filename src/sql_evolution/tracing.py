"""Explicit, opt-in tracing; no network client is created when disabled."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import os

from langfuse import Langfuse, LangfuseSpan, propagate_attributes

session_id = ContextVar("langfuse_session_id", default=None)


class PiObservations:
    """Translate RPC lifecycle events without uploading model or tool content."""

    def __init__(self, client, model):
        self.client = client
        self.model = model
        self.generation = None
        self.tools = {}

    def __call__(self, event):
        kind = event.get("type")
        if kind == "turn_start" and self.generation is None:
            self.generation = self.client.start_observation(
                name="llm-turn", as_type="generation", model=self.model)
        elif kind == "message_end" and event.get("message", {}).get("role") == "assistant":
            message = event["message"]
            if self.generation is None:
                self.generation = self.client.start_observation(
                    name="llm-turn", as_type="generation", model=self.model)
            usage = message.get("usage", {})
            tokens = {target: usage[source] for source, target in (
                ("input", "input"), ("output", "output"),
                ("cacheRead", "cache_read_input_tokens"),
                ("cacheWrite", "cache_write_input_tokens")) if source in usage}
            costs = {key: value for key, value in usage.get("cost", {}).items()
                     if isinstance(value, (int, float))}
            self.generation.update(usage_details=tokens, cost_details=costs,
                metadata={"stop_reason": message.get("stopReason")},
                level="ERROR" if message.get("stopReason") in ("error", "aborted") else "DEFAULT")
            self.generation.end()
            self.generation = None
        elif kind == "tool_execution_start":
            self.tools[event["toolCallId"]] = self.client.start_observation(
                name=event["toolName"], as_type="tool")
        elif kind == "tool_execution_end":
            tool = self.tools.pop(event["toolCallId"], None)
            if tool is not None:
                tool.update(metadata={"is_error": bool(event.get("isError"))},
                            level="ERROR" if event.get("isError") else "DEFAULT")
                tool.end()

    def close(self):
        for observation in [self.generation, *self.tools.values()]:
            if observation is not None:
                observation.update(level="ERROR", status_message="Execution interrupted")
                observation.end()
        self.generation = None
        self.tools.clear()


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
