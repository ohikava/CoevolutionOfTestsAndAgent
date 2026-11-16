"""Local Pi RPC runner. Each invocation gets a fresh, tool-free session."""

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tomllib
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("agent", "optimizer", "generator")


def prepare(role: str, run_dir: Path) -> tuple[list[str], dict[str, str], dict]:
    """Snapshot instructions and build an isolated Pi command."""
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
    for skill in sorted((ROOT / profile["skills"]).rglob("SKILL.md")):
        relative = str(skill.relative_to(ROOT))
        skills[relative] = skill.read_text()
        prompt += f"\n\n# Skill: {relative}\n{skills[relative]}"
    (run_dir / "system.md").write_text(prompt)
    (run_dir / "skills.json").write_text(json.dumps(skills, ensure_ascii=False, indent=2))
    agent_dir = run_dir / "pi-agent"
    agent_dir.mkdir()
    (agent_dir / "settings.json").write_text(json.dumps({
        "compaction": {"enabled": False},
        "retry": {"enabled": False},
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
    version = json.loads((ROOT / "package.json").read_text())["dependencies"]
    manifest = {"role": role, "runtime": runtime, "packages": version,
                "system_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "created_at": datetime.now(timezone.utc).isoformat()}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return command, env, manifest


async def run_role(role: str, message: str | None = None, *,
                   check: bool = False, langfuse: bool = False) -> dict:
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
    run_dir = ROOT / "runs" / run_id
    command, env, manifest = prepare(role, run_dir)
    from sql_evolution.tracing import tracing_client

    result = {"role": role, "run_id": run_id, "run_dir": str(run_dir),
              "status": "running"}
    try:
        with tracing_client(enabled=langfuse) as client:
            if client is None:
                result.update(await _execute(command, env, run_dir, message, check,
                                             manifest["runtime"]["timeout_seconds"]))
            else:
                with client.start_as_current_observation(name=f"pi-{role}", as_type="span") as span:
                    span.update(metadata={"run_id": run_id, "role": role,
                                          "system_sha256": manifest["system_sha256"]})
                    result.update(await _execute(command, env, run_dir, message, check,
                                                 manifest["runtime"]["timeout_seconds"]))
                    span.update(metadata={"run_id": run_id, "role": role,
                                          "status": result["status"],
                                          "usage": result.get("usage", {})})
    except BaseException as exc:
        result.update(status="error", error=str(exc) or type(exc).__name__)
        raise
    finally:
        (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


async def _execute(command: list[str], env: dict[str, str], run_dir: Path,
                   message: str | None, check: bool, timeout: float) -> dict:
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
            if record.get("type") == "response" and not record.get("success"):
                raise RuntimeError(record.get("error", "RPC command failed"))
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
                if check:
                    return {"status": "ready", "model": state["model"]["id"]}
                await send({"id": "prompt", "type": "prompt", "message": message})
                while (await read()).get("type") != "agent_end":
                    pass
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
                answer = "\n".join(b["text"] for b in last["content"] if b["type"] == "text")
                if not answer.strip():
                    raise RuntimeError("Pi completed without a text answer")
                (run_dir / "answer.txt").write_text(answer)
                return {"status": "completed", "answer": answer, "usage": last.get("usage", {})}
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
