"""The complete, text-only mutation surface of the SQL solver."""

import hashlib
import json
from pathlib import Path
import re

TOOL_DESCRIPTIONS = {
    "get_schema": "Read table/view DDL for this task's assigned SQLite database.",
    "execute_sql": "Test a read-only SQL query on the assigned database. Returns columns, rows and truncation status; errors can be corrected with another call.",
    "submit_sql": "Submit the final SQL solution and finish. Tests execution before saving. On SQL error, revise and retry. Success confirms executability, not answer correctness.",
}


def validate_version(value: dict) -> dict:
    if not isinstance(value, dict) or set(value) != {"prompt", "skills", "tool_descriptions"}:
        raise ValueError("Version must contain only prompt, skills, tool_descriptions")
    def text(value, limit):
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"Expected nonempty text, at most {limit} characters")
    text(value["prompt"], 60000)
    skills = value["skills"]
    if not isinstance(skills, dict) or len(skills) > 20:
        raise ValueError("At most 20 skills are allowed")
    for name, content in skills.items():
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", name):
            raise ValueError("Skill names must be lowercase slugs")
        text(content, 30000)
    descriptions = value["tool_descriptions"]
    if not isinstance(descriptions, dict) or set(descriptions) != set(TOOL_DESCRIPTIONS):
        raise ValueError("Only the existing SQL tool descriptions may change")
    for content in descriptions.values():
        text(content, 4000)
    if len(json.dumps(value)) > 300000:
        raise ValueError("Version exceeds total text budget")
    return value


def load_version(path: Path) -> dict:
    return validate_version(json.loads(path.read_text()))


def version_hash(value: dict) -> str:
    validate_version(value)
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def current_version(root: Path) -> dict:
    paths = sorted((root / "skills/agent").rglob("SKILL.md"))
    if len({p.parent.name for p in paths}) != len(paths):
        raise ValueError("Solver skill names must be unique")
    return validate_version({"prompt": (root / "prompts/agent.md").read_text(),
        "skills": {p.parent.name: p.read_text() for p in paths},
        "tool_descriptions": TOOL_DESCRIPTIONS.copy()})
