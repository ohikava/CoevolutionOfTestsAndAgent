"""Local Pi RPC runner. Fresh sessions with optional task-scoped SQL tools."""

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tomllib
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("agent", "optimizer", "generator", "reviewer", "reflection")


def sum_usage(messages: list[dict]) -> dict:
    """Sum provider-reported usage across turns, including nested cost fields."""
    usage = {}
    for message in messages:
        for key, value in message.get("usage", {}).items():
            if isinstance(value, (int, float)):
                usage[key] = usage.get(key, 0) + value
            elif key == "cost" and isinstance(value, dict):
                costs = usage.setdefault("cost", {})
                for cost_key, amount in value.items():
                    if isinstance(amount, (int, float)):
                        costs[cost_key] = costs.get(cost_key, 0) + amount
    usage["cost_complete"] = bool(messages) and all(isinstance(m.get("usage", {}).get("cost", {}).get("total"), (int, float)) for m in messages)
    return usage


def prepare(role: str, run_dir: Path, *, sql_context: dict | None = None,
            agent_version: dict | None = None, optimizer_context: dict | None = None,
            generator_context: dict | None = None) -> tuple[list[str], dict[str, str], dict]:
    """Snapshot instructions and build an isolated Pi command."""
    if sql_context is not None:
        if role != "agent":
            raise ValueError("Only the solver role may use SQL tools")
        from sql_evolution.agent import validate_sql_context
        validate_sql_context(sql_context)
    if agent_version is not None and role != "agent":
        raise ValueError("Only the solver may load an agent version")
    if optimizer_context is not None and (role != "optimizer" or sql_context is not None):
        raise ValueError("Optimizer tools are exclusive to the optimizer")
    if generator_context is not None:
        if role != "generator" or sql_context is not None or optimizer_context is not None:
            raise ValueError("Generator tools are exclusive to the generator")
        from sql_evolution.generator import validate_context
        validate_context(generator_context)
    config = tomllib.loads((ROOT / ".pi/roles.toml").read_text())
    profile = config["roles"][role]
    runtime = config["runtime"]
    node = ROOT / "node_modules/node/bin/node"
    cli = ROOT / "node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    if not node.exists() or not cli.exists():
        raise RuntimeError("Pi is not installed. Run npm ci in the repository.")
    run_dir.mkdir(parents=True, exist_ok=False)
    prompt = (ROOT / profile["prompt"]).read_text()
    skills = {}
    # With no read tool, attach full role skills explicitly rather than an
    # index whose contents the model cannot retrieve.
    skill_paths = sorted((ROOT / profile["skills"]).rglob("SKILL.md")) if "skills" in profile else []
    for skill in skill_paths:
        relative = str(skill.relative_to(ROOT))
        skills[relative] = skill.read_text()
        prompt += f"\n\n# Skill: {relative}\n{skills[relative]}"
    if role == "agent":
        from sql_evolution.artifacts import current_version, validate_version
        version = validate_version(agent_version) if agent_version is not None else current_version(ROOT)
        skills = version["skills"]
        prompt = version["prompt"]
        for name, content in sorted(skills.items()):
            prompt += f"\n\n# Skill: {name}\n{content}"
        (run_dir / "agent-version.json").write_text(json.dumps(version, ensure_ascii=False, indent=2))
    (run_dir / "system.md").write_text(prompt)
    (run_dir / "skills.json").write_text(json.dumps(skills, ensure_ascii=False, indent=2))
    agent_dir = run_dir / "pi-agent"
    agent_dir.mkdir()
    (agent_dir / "settings.json").write_text(json.dumps({
        "compaction": {"enabled": False},
        "retry": {"enabled": True, "maxRetries": 5, "baseDelayMs": 2000},
        "cacheWarming": "off",
    }))
    env = os.environ.copy()
    env["PI_CODING_AGENT_DIR"] = str(agent_dir)
    env["PI_OFFLINE"] = "1"
    command = [str(node), str(cli), "--mode", "rpc", "--no-session",
               "--no-tools", "--no-extensions", "--no-mcp", "--no-skills",
               "--no-prompt-templates", "--no-themes", "--no-context-files",
               "--no-approve", "--offline", "--provider", runtime["provider"],
               "--model", runtime["model"], "--thinking", runtime["thinking"],
               "--system-prompt", str(run_dir / "system.md")]
    if sql_context is not None:
        (run_dir / "sql-context.json").write_text(json.dumps(sql_context, indent=2))
        extension = run_dir / "sql-tools.mjs"
        shutil.copyfile(ROOT / ".pi/sql-tools.mjs", extension)
        command.remove("--no-tools")
        command += ["--no-builtin-tools", "--tools", "get_schema,execute_sql,submit_sql",
                    "--extension", str(extension)]
    if optimizer_context is not None:
        from sql_evolution.optimizer import validate_context
        validate_context(optimizer_context)
        (run_dir / "optimizer-context.json").write_text(json.dumps(optimizer_context, ensure_ascii=False))
        (run_dir / "candidate.json").write_text(json.dumps(optimizer_context["version"], ensure_ascii=False, indent=2))
        extension = run_dir / "optimizer-tools.mjs"
        shutil.copyfile(ROOT / ".pi/optimizer-tools.mjs", extension)
        command.remove("--no-tools")
        command += ["--no-builtin-tools", "--tools",
                    "read_case,read_tool_result,update_prompt,upsert_skill,delete_skill,update_tool_description,finish_optimization",
                    "--extension", str(extension)]
    if generator_context is not None:
        (run_dir / "generator-context.json").write_text(json.dumps(generator_context, ensure_ascii=False))
        extension = run_dir / "generator-tools.mjs"
        shutil.copyfile(ROOT / ".pi/generator-tools.mjs", extension)
        command.remove("--no-tools")
        command += ["--no-builtin-tools", "--tools",
                    "read_case,get_schema,execute_sql,add_case,finish_generation",
                    "--extension", str(extension)]
    version = json.loads((ROOT / "package.json").read_text())["dependencies"]
    manifest = {"role": role, "runtime": runtime, "packages": version,
                "system_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "created_at": datetime.now(timezone.utc).isoformat()}
    if optimizer_context is not None:
        manifest["optimizer_completion_policy"] = {"max_reminders": 2,
            "max_extra_turns": min(2, 100 - optimizer_context["max_turns"]), "reserved_tool_calls": min(3, optimizer_context["max_tool_calls"] - 1),
            "tool_budget": "accepted_actions; denied requests remain in traces"}
    if generator_context is not None:
        manifest["generator_completion_policy"] = {"max_reminders":2,"max_extra_turns":min(2, 100 - generator_context["max_turns"]),
            "reserved_finish_calls":1,"partial_set_allowed":bool(generator_context.get("allow_partial"))}
    if optimizer_context is not None or generator_context is not None:
        manifest["extension_sha256"] = hashlib.sha256(extension.read_bytes()).hexdigest()
    if role == "agent":
        from sql_evolution.artifacts import version_hash
        manifest["agent_version_sha256"] = version_hash(json.loads((run_dir / "agent-version.json").read_text()))
    if sql_context is not None:
        manifest["sql_context"] = sql_context
        manifest["extension_sha256"] = hashlib.sha256(extension.read_bytes()).hexdigest()
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return command, env, manifest


async def run_role(role: str, message: str | None = None, *,
                   check: bool = False, langfuse: bool = False,
                   sql_context: dict | None = None, run_dir: Path | None = None,
                   agent_version: dict | None = None, optimizer_context: dict | None = None,
                   generator_context: dict | None = None) -> dict:
    """Run one role or check RPC without making an LLM request.

    Input must contain only the data this role is allowed to see. Results,
    instructions and raw RPC events are stored locally under runs/.
    """
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    if not check and (not message or not message.strip()):
        raise ValueError("A non-empty message is required")
    if not check and not os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("Set OPENROUTER_API_KEY (use uv run --env-file .env)")
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{role}-{uuid4().hex[:8]}"
    run_dir = (run_dir or ROOT / "runs" / run_id).resolve()
    command, env, manifest = prepare(role, run_dir, sql_context=sql_context,
                                     agent_version=agent_version, optimizer_context=optimizer_context,
                                     generator_context=generator_context)
    execution_limits = {"max_turns": sql_context["max_turns"]} if sql_context else {}
    if optimizer_context:
        execution_limits = {"max_turns": optimizer_context["max_turns"]}
    if generator_context:
        execution_limits = {"max_turns": generator_context["max_turns"]}
    from langfuse import propagate_attributes
    from sql_evolution.tracing import PiObservations, session_id, tracing_client, experiment_context, logging_content

    result = {"role": role, "run_id": run_id, "run_dir": str(run_dir),
              "status": "running"}
    try:
        with tracing_client(enabled=langfuse) as client:
            if client is None:
                result.update(await _execute(command, env, run_dir, message, check,
                                             manifest["runtime"].get("timeout_seconds"), **execution_limits))
            else:
                with propagate_attributes(session_id=session_id.get() or run_dir.parent.name,
                                          tags=["sql-evolution", role],
                                          metadata={k:str(v) for k,v in experiment_context.get().items() if v is not None}):
                    with client.start_as_current_observation(name=f"pi-{role}", as_type="agent") as span:
                        result.update(trace_id=span.trace_id, observation_id=span.id)
                        if logging_content.get():
                            span.update(input=message)
                        observations = PiObservations(client, manifest["runtime"]["model"])
                        try:
                            result.update(await _execute(command, env, run_dir, message, check,
                                manifest["runtime"].get("timeout_seconds"), on_event=observations,
                                **execution_limits))
                        except BaseException as exc:
                            result.update(status="error", error=str(exc) or type(exc).__name__)
                            span.update(level="ERROR", status_message=type(exc).__name__)
                            raise
                        finally:
                            observations.close()
                            _recover_usage(run_dir, result)
                            if logging_content.get():
                                span.update(output=result.get("answer"))
                            span.update(metadata={**experiment_context.get(), "run_id": run_id, "role": role,
                                "system_sha256": manifest["system_sha256"],
                                "agent_version_sha256": manifest.get("agent_version_sha256"),
                                "status": result["status"], "usage": result.get("usage", {}),
                                "turns": result.get("turns"), "tool_calls": result.get("tool_calls"),
                                "completion_reminders": result.get("completion_reminders", 0),
                                "optimizer_completion_policy": manifest.get("optimizer_completion_policy")})
    except BaseException as exc:
        result.update(status="error", error=str(exc) or type(exc).__name__)
        raise
    finally:
        # Preserve reported usage even if a later turn fails or exhausts its budget.
        _recover_usage(run_dir, result)
        (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _recover_usage(run_dir: Path, result: dict) -> None:
    for name in ("optimizer-finalization.json", "generator-finalization.json"):
        finalization = run_dir/name
        if finalization.exists():
            result["completion_reminders"] = json.loads(finalization.read_text()).get("reminder", 0)
    events_path = run_dir / "events.jsonl"
    if not events_path.exists():
        return
    assistant = []
    turns = tool_calls = 0
    for line in events_path.read_text().split("\n"):
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            result["usage_partial"] = True
            continue
        if event.get("type") == "message_end" and event.get("message", {}).get("role") == "assistant":
            assistant.append(event["message"])
        turns += event.get("type") == "turn_start"
        tool_calls += event.get("type") == "tool_execution_end"
    if assistant:
        result.update(usage=sum_usage(assistant), turns=turns, tool_calls=tool_calls)


async def _execute(command: list[str], env: dict[str, str], run_dir: Path,
                   message: str | None, check: bool, timeout: float | None = None,
                   *, max_turns: int = 100, on_event=None) -> dict:
    if not check:
        (run_dir / "input.txt").write_text(message)
    with (run_dir / "stderr.log").open("w") as stderr, (run_dir / "events.jsonl").open("w") as events:
        process = await asyncio.create_subprocess_exec(
            *command, cwd=run_dir, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=stderr, limit=16 * 1024 * 1024)
        async def send(record: dict) -> None:
            process.stdin.write((json.dumps(record) + "\n").encode())
            await process.stdin.drain()

        async def read() -> dict:
            line = await process.stdout.readline()
            if not line:
                raise RuntimeError(f"Pi exited unexpectedly; see {run_dir / 'stderr.log'}")
            record = json.loads(line)
            events.write(json.dumps(record, ensure_ascii=False) + "\n")
            events.flush()
            if on_event is not None:
                on_event(record)
            if record.get("type") == "response" and not record.get("success"):
                raise RuntimeError(record.get("error", "RPC command failed"))
            if record.get("type") == "extension_error":
                raise RuntimeError(record.get("error", "Pi extension failed"))
            return record

        try:
            async with asyncio.timeout(timeout):
                await send({"id": "state", "type": "get_state"})
                while True:
                    event = await read()
                    if event.get("type") == "response" and event.get("id") == "state":
                        state = event["data"]
                        if not state.get("model"):
                            raise RuntimeError("Pi did not resolve the configured model")
                        break
                if (run_dir / "sql-context.json").exists():
                    ready = run_dir / "sql-tools-ready.json"
                    expected = {"get_schema", "execute_sql", "submit_sql"}
                    if not ready.exists() or set(json.loads(ready.read_text())["tools"]) != expected:
                        raise RuntimeError("Pi did not activate exactly the task SQL tools")
                if (run_dir / "optimizer-context.json").exists():
                    ready = run_dir / "optimizer-tools-ready.json"
                    expected = {"read_case", "read_tool_result", "update_prompt", "upsert_skill", "delete_skill",
                                "update_tool_description", "finish_optimization"}
                    if not ready.exists() or set(json.loads(ready.read_text())["tools"]) != expected:
                        raise RuntimeError("Pi did not activate exactly the optimizer tools")
                if (run_dir / "generator-context.json").exists():
                    ready = run_dir / "generator-tools-ready.json"
                    expected = {"read_case", "get_schema", "execute_sql", "add_case", "finish_generation"}
                    if not ready.exists() or set(json.loads(ready.read_text())["tools"]) != expected:
                        raise RuntimeError("Pi did not activate exactly the generator tools")
                if check:
                    return {"status": "ready", "model": state["model"]["id"]}
                await send({"id": "prompt", "type": "prompt", "message": message})
                turns = 0
                tool_calls = 0
                reminders = 0
                optimizer = (run_dir / "optimizer-context.json").exists()
                generator = (run_dir / "generator-context.json").exists()
                extra_turns = min(2, 100 - max_turns) if optimizer or generator else 0
                completion_name = "finish_optimization" if optimizer else "finish_generation"
                completion_file = run_dir / ("optimization.json" if optimizer else "generation.json")
                while True:
                    while True:
                        event = await read()
                        if event.get("type") == "turn_start":
                            turns += 1
                            limit = max_turns + (extra_turns if reminders else 0)
                            if turns > limit:
                                raise RuntimeError(f"Turn budget exhausted ({limit})")
                        if event.get("type") == "tool_execution_end":
                            tool_calls += 1
                        if event.get("type") == "agent_settled":
                            if event.get("aborted"):
                                raise RuntimeError("Pi run aborted")
                            break
                    await send({"id": "messages", "type": "get_messages"})
                    while True:
                        event = await read()
                        if event.get("type") == "response" and event.get("id") == "messages":
                            messages = event["data"]["messages"]
                            break
                    assistant = [m for m in messages if m.get("role") == "assistant"]
                    if not assistant:
                        raise RuntimeError("Pi completed without an assistant message")
                    last = assistant[-1]
                    if last.get("stopReason") in ("error", "aborted"):
                        raise RuntimeError(last.get("errorMessage") or last["stopReason"])
                    if not (optimizer or generator) or completion_file.exists():
                        break
                    if reminders >= 2 or turns >= max_turns + extra_turns:
                        raise RuntimeError(f"{'Optimizer' if optimizer else 'Generator'} finished without {completion_name} after {reminders} completion reminders")
                    reminders += 1
                    from sql_evolution.datasets import save
                    save(run_dir / ("optimizer-finalization.json" if optimizer else "generator-finalization.json"), {"reminder": reminders,
                        "max_reminders": 2, "max_extra_turns": extra_turns})
                    print(f"[completion] {'optimizer' if optimizer else 'generator'}: {completion_name} missing; "
                          f"continuing the same session ({reminders}/2)", flush=True)
                    reminder = (
                        "Your optimizer task is not complete. Existing candidate edits are preserved. "
                        "Do not read more cases or restart analysis. Apply useful general prompt/skill/tool-description "
                        "edits if you have not saved them and budget remains, then call finish_optimization with "
                        "your diagnosis, evidence IDs from scored train failures, and expected effect. "
                        "Prose alone does not finish the task. If no useful edit is justified, finish explicitly "
                        "with the unchanged candidate and explain why. Call the tool now." if optimizer else
                        "Your generation task is not complete. Saved candidates are preserved. Do not explore more. "
                        "Call finish_generation now with the partial set already saved; the experiment allows fewer "
                        "than the requested count, including zero. Do not claim pending candidates passed semantic review.")
                    await send({"id": f"finalize-{reminders}", "type": "prompt", "message":reminder})
                answer = "\n".join(b["text"] for b in last["content"] if b["type"] == "text")
                submission = run_dir / "submission.json"
                if (run_dir / "sql-context.json").exists():
                    if not submission.exists():
                        raise RuntimeError("Agent finished without submitting SQL via submit_sql")
                    answer = json.loads(submission.read_text())["sql"]
                if (run_dir / "optimizer-context.json").exists():
                    from sql_evolution.artifacts import load_version
                    load_version(run_dir / "candidate.json")
                    completion = run_dir / "optimization.json"
                    if not completion.exists():
                        raise RuntimeError("Optimizer finished without finish_optimization")
                    answer = completion.read_text()
                if (run_dir / "generator-context.json").exists():
                    completion = run_dir / "generation.json"
                    if not completion.exists() or not (run_dir / "candidates.json").exists():
                        raise RuntimeError("Generator finished without finish_generation")
                    answer = completion.read_text()
                if not answer.strip():
                    raise RuntimeError("Pi completed without a text answer")
                (run_dir / "answer.txt").write_text(answer)
                # Usage is cumulative across every assistant turn, including tool calls.
                return {"status": "completed", "answer": answer, "usage": sum_usage(assistant),
                        "turns": turns, "tool_calls": tool_calls, "completion_reminders": reminders}
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except TimeoutError:
                    process.kill()
                    await process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*ROLES, "doctor"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--message")
    source.add_argument("--input", type=Path, help="UTF-8 file with role-specific task data")
    parser.add_argument("--langfuse", action="store_true", help="Upload metadata only")
    args = parser.parse_args()
    async def run() -> None:
        if args.role == "doctor":
            for role in ROLES:
                print(json.dumps(await run_role(role, check=True), ensure_ascii=False))
        else:
            message = args.input.read_text() if args.input else args.message
            print(json.dumps(await run_role(args.role, message, langfuse=args.langfuse), ensure_ascii=False, indent=2))
    try:
        asyncio.run(run())
    except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
        print(f"Error: {exc or type(exc).__name__}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
