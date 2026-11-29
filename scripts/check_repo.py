"""Dependency-free checks for the repository scaffold and local documentation links."""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit

from gate_commit import MAX_CHECK_TIMEOUT_SECONDS
from sync_agent_instructions import (
    CLAUDE_READ_TOOLS,
    GEMINI_READ_TOOLS,
    GEMINI_TOOLS,
    ROLES,
    is_read_only,
)
from sync_agent_instructions import check as check_agent_instructions

DOC_SECTIONS = ("tutorials", "how-to", "reference", "explanation")
HOOK_FILES = (".claude/settings.json", ".codex/hooks.json")
#: Seconds a hook must outlast the longest staged check, so that a slow check ends in the
#: gate's own denial instead of the client stopping the hook.
HOOK_MARGIN_SECONDS = 60
#: Local user paths and email addresses, which the public agent instructions must not hold.
PRIVATE_DETAIL = re.compile(
    r"[A-Za-z]:[\\/]Users[\\/]|/(?:Users|home)/[^/\s]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
)


def check_documents(root: Path) -> list[str]:
    """Each Diataxis section has a page, and every local Markdown link resolves."""
    errors = []
    for section in DOC_SECTIONS:
        if not list((root / "docs" / section).glob("*.md")):
            errors.append(f"docs/{section} needs at least one Markdown page.")
    documents = [*root.glob("*.md"), *root.glob("docs/**/*.md"), *root.glob("docs/**/*.qmd")]
    for document in documents:
        if "_site" in document.parts or ".quarto" in document.parts:
            continue
        text = document.read_text(encoding="utf-8")
        # Fenced examples are not document links.
        prose = re.sub(r"```[^\n]*\n[\s\S]*?```", "", text)
        for match in re.finditer(r"\]\(([^)]+)\)", prose):
            target = match.group(1).split(' "', 1)[0].strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            path = (document.parent / unquote(parsed.path)).resolve()
            if not path.exists():
                errors.append(f"{document.relative_to(root)}: missing link target {target}")
    return errors


def front_matter(text: str) -> dict[str, str | list[str]]:
    """The ``key: value`` lines, and ``key:`` lists of ``  - item`` lines, of an agent file."""
    match = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    if not match:
        raise ValueError("missing front matter")
    fields: dict[str, str | list[str]] = {}
    items: list[str] | None = None
    for line in match.group(1).splitlines():
        if line.startswith("  - ") and items is not None:
            items.append(line[4:])
        elif line.endswith(":") and " " not in line:
            items = fields[line[:-1]] = []
        else:
            key, separator, value = line.partition(": ")
            if not separator:
                raise ValueError(f"unreadable front matter line {line!r}")
            fields[key], items = value, None
    return fields


def check_agents(root: Path) -> list[str]:
    """Each skill names its role, and each custom agent has its role's identity and access."""
    errors = []
    for role, tools in ROLES.items():
        canonical = f".agents/skills/{role}/SKILL.md"
        try:
            content = (root / canonical).read_text(encoding="utf-8")
            if not content.startswith("---\n") or f"\nname: {role}\n" not in content:
                errors.append(f"{canonical}: missing or mismatched skill frontmatter.")
            if not re.search(r"^description: .+", content, re.MULTILINE):
                errors.append(f"{canonical}: missing skill description.")
            if tools is None:
                continue
            read_only = is_read_only(tools)
            claude = front_matter((root / f".claude/agents/{role}.md").read_text(encoding="utf-8"))
            claude_tools = CLAUDE_READ_TOOLS if read_only else None
            if claude.get("name") != role or claude.get("tools") != claude_tools:
                errors.append(f".claude/agents/{role}.md: invalid Claude identity or tools.")
            codex = tomllib.loads((root / f".codex/agents/{role}.toml").read_text(encoding="utf-8"))
            if codex.get("name") != role.replace("-", "_") or not codex.get("description"):
                errors.append(f"{role}: invalid Codex identity.")
            if codex.get("sandbox_mode") != ("read-only" if read_only else None):
                errors.append(f".codex/agents/{role}.toml: sandbox_mode does not match the role.")
            gemini = front_matter((root / f".gemini/agents/{role}.md").read_text(encoding="utf-8"))
            if gemini.get("name") != role or gemini.get("kind") != "local":
                errors.append(f".gemini/agents/{role}.md: invalid Gemini identity.")
            listed = gemini.get("tools")
            if not isinstance(listed, list) or not listed or not set(listed) <= GEMINI_TOOLS:
                errors.append(f".gemini/agents/{role}.md: tools must list known Gemini tools.")
            elif read_only and not set(listed) <= set(GEMINI_READ_TOOLS):
                errors.append(f".gemini/agents/{role}.md: a read-only role lists write tools.")
        except (OSError, ValueError) as error:
            errors.append(f"{role}: {error}")
    return errors


def check_hooks(root: Path) -> list[str]:
    """Both clients run the commit gate, and each hook outlasts the gate's staged check."""
    errors = []
    try:
        policy = json.loads((root / ".github/repository-policy.json").read_text(encoding="utf-8"))
        limit = policy["check_timeout_seconds"]
        if not isinstance(limit, int) or not 1 <= limit <= MAX_CHECK_TIMEOUT_SECONDS:
            errors.append(
                ".github/repository-policy.json: check_timeout_seconds must be 1 to "
                f"{MAX_CHECK_TIMEOUT_SECONDS} (MAX_CHECK_TIMEOUT_SECONDS in scripts/gate_commit.py)."
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        errors.append(f".github/repository-policy.json: {error}")
    minimum = MAX_CHECK_TIMEOUT_SECONDS + HOOK_MARGIN_SECONDS
    for path in HOOK_FILES:
        try:
            config = json.loads((root / path).read_text(encoding="utf-8"))
            handlers = [
                handler
                for entry in config["hooks"]["PreToolUse"]
                for handler in entry["hooks"]
                if "scripts/gate_commit.py" in handler["command"]
            ]
            if not handlers:
                errors.append(f"{path}: missing shared commit gate.")
            for handler in handlers:
                timeout = handler.get("timeout")
                if not isinstance(timeout, int | float) or timeout < minimum:
                    errors.append(
                        f"{path}: the commit gate's hook timeout must be at least {minimum} "
                        "seconds, so the staged check finishes before the client stops it."
                    )
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            errors.append(f"{path}: {error}")
    return errors


def check_public_sources(root: Path) -> list[str]:
    """AGENTS.md and the skills, copied into every client, hold no local paths or emails."""
    errors = []
    for path in [root / "AGENTS.md", *sorted((root / ".agents/skills").glob("*/SKILL.md"))]:
        if not path.is_file():
            continue  # Missing sources are reported by the agent checks.
        for match in PRIVATE_DETAIL.finditer(path.read_text(encoding="utf-8")):
            errors.append(
                f"{path.relative_to(root).as_posix()}: remove the private detail {match.group(0)!r}."
            )
    return errors


def check_configuration(root: Path) -> list[str]:
    """Configuration parses, agents match their roles, hooks gate commits, and nothing drifts."""
    errors = []
    for folder in (".github", ".claude", ".codex", ".gemini"):
        for path in (root / folder).rglob("*.json"):
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError) as error:
                errors.append(f"{path.relative_to(root)}: {error}")
    for path in [*root.glob("*.toml"), *root.glob(".codex/agents/*.toml")]:
        try:
            tomllib.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            errors.append(f"{path.relative_to(root)}: {error}")
    errors.extend(check_agents(root))
    errors.extend(check_hooks(root))
    errors.extend(check_public_sources(root))
    errors.extend(check_agent_instructions(root))
    return errors


def check(root: Path) -> list[str]:
    return [*check_documents(root), *check_configuration(root)]


if __name__ == "__main__":
    findings = check(Path(__file__).resolve().parents[1])
    if findings:
        print("\n".join(findings), file=sys.stderr)
        raise SystemExit(1)
    print("Repository configuration and documentation links passed.")
