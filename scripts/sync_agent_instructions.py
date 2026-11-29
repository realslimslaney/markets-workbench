"""Materialize complete client instructions from the shared project policy and skills.

The sources are ``AGENTS.md``, the one rule set, and ``.agents/skills/<role>/SKILL.md``, one
per workflow in :data:`ROLES`. Codex and Gemini read both directly. Generated from them:

- ``CLAUDE.md`` and ``GEMINI.md``: copies of ``AGENTS.md``.
- ``.claude/skills/<role>/SKILL.md``: a copy of every skill, for Claude Code.
- For each role with custom agents, the skill body as a native agent in each client:
  ``.claude/agents/<role>.md``, ``.codex/agents/<role>.toml`` and ``.gemini/agents/<role>.md``.

Only ``SKILL.md`` is copied, and files this script does not generate are left alone.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

POLICY = Path("AGENTS.md")
POLICY_COPIES = (Path("CLAUDE.md"), Path("GEMINI.md"))
SKILLS = Path(".agents/skills")

#: Gemini tools that only read the repository.
GEMINI_READ_TOOLS: tuple[str, ...] = ("read_file", "grep_search", "glob", "list_directory")
#: Every Gemini tool a generated agent may list.
GEMINI_TOOLS: frozenset[str] = frozenset(
    {*GEMINI_READ_TOOLS, "write_file", "replace", "run_shell_command"}
)
#: The Claude Code tools of a read-only agent.
CLAUDE_READ_TOOLS = "Read, Grep, Glob"

#: Every workflow in .agents/skills/, mapped to the Gemini tools of its custom agents, or to
#: None for a skill without agents. An agent whose tools are all in GEMINI_READ_TOOLS is
#: read-only in every client: Claude Code gets CLAUDE_READ_TOOLS and Codex a read-only
#: sandbox. The other agents inherit tools and permissions from the Claude Code or Codex
#: session.
ROLES: dict[str, tuple[str, ...] | None] = {
    "committer": (*GEMINI_READ_TOOLS, "write_file", "replace", "run_shell_command"),
    "pr-manager": (*GEMINI_READ_TOOLS, "write_file", "run_shell_command"),
    "docs-maintainer": (*GEMINI_READ_TOOLS, "write_file", "replace", "run_shell_command"),
    "finance-math-reviewer": GEMINI_READ_TOOLS,
    "post-plan": None,
    "valuation-refresh": None,
}

_SKILL = re.compile(r"---\n(.*?)\n---\n(.*)", re.DOTALL)
#: One line that YAML reads as a plain string, so front matter can carry it unquoted.
_PLAIN_LINE = re.compile(r"[^\s\-?:,\[\]{}#&*!|>'\"%@`](?:(?!: | #).)*(?<![\s:])")


def is_read_only(tools: tuple[str, ...]) -> bool:
    """Whether an agent with these Gemini tools only reads the repository."""
    return set(tools) <= set(GEMINI_READ_TOOLS)


def parse_skill(path: Path, text: str) -> tuple[str, str]:
    """The description and body of a skill whose ``name`` must match its folder."""
    match = _SKILL.fullmatch(text)
    if not match:
        raise ValueError(f"{path.as_posix()}: expected YAML frontmatter and a skill body.")
    header, body = match.groups()
    fields: dict[str, str] = {}
    for line in header.splitlines():
        key, separator, value = line.partition(": ")
        if not separator or key in fields:
            raise ValueError(f"{path.as_posix()}: expected one 'key: value' frontmatter line each.")
        fields[key] = value
    if set(fields) != {"name", "description"}:
        raise ValueError(
            f"{path.as_posix()}: extend this generator before adding frontmatter fields."
        )
    description = fields["description"]
    if fields["name"] != path.parent.name or not body.strip():
        raise ValueError(
            f"{path.as_posix()}: expected matching name, description, and nonempty body."
        )
    if not (_PLAIN_LINE.fullmatch(description) and description.isprintable()):
        raise ValueError(
            f"{path.as_posix()}: write the description as one plain YAML line, without ': ' or ' #'."
        )
    return description, body.strip() + "\n"


def claude_agent(role: str, description: str, body: str, read_only: bool) -> str:
    tools = f"tools: {CLAUDE_READ_TOOLS}\n" if read_only else ""
    return f"---\nname: {role}\ndescription: {description}\n{tools}---\n\n{body}"


def codex_agent(role: str, description: str, body: str, read_only: bool) -> str:
    escaped_body = body.replace("\\", "\\\\").replace('"', '\\"')
    sandbox = 'sandbox_mode = "read-only"\n' if read_only else ""
    return (
        f"name = {json.dumps(role.replace('-', '_'))}\n"
        f"description = {json.dumps(description, ensure_ascii=False)}\n"
        f"{sandbox}"
        f'developer_instructions = """\n{escaped_body}"""\n'
    )


def gemini_agent(role: str, description: str, body: str, tools: tuple[str, ...]) -> str:
    listed = "".join(f"  - {tool}\n" for tool in tools)
    return (
        f"---\nname: {role}\ndescription: {description}\nkind: local\ntools:\n{listed}---\n\n{body}"
    )


def outputs(root: Path) -> dict[Path, str]:
    """Return the managed client files without modifying the repository."""
    policy = (root / POLICY).read_text(encoding="utf-8")
    result = dict.fromkeys(POLICY_COPIES, policy)
    folders = sorted(path.name for path in (root / SKILLS).iterdir() if path.is_dir())
    unregistered = [name for name in folders if name not in ROLES]
    if unregistered:
        raise ValueError(
            f"{SKILLS.as_posix()}: add {', '.join(unregistered)} to ROLES in "
            "scripts/sync_agent_instructions.py."
        )
    for role, tools in ROLES.items():
        path = SKILLS / role / "SKILL.md"
        skill = (root / path).read_text(encoding="utf-8")
        description, body = parse_skill(path, skill)
        result[Path(".claude/skills") / role / "SKILL.md"] = skill
        if tools is None:
            continue
        unknown = sorted(set(tools) - GEMINI_TOOLS)
        if not tools or unknown:
            raise ValueError(f"ROLES[{role!r}]: list known Gemini tools, not {unknown or 'none'}.")
        read_only = is_read_only(tools)
        result[Path(".claude/agents") / f"{role}.md"] = claude_agent(
            role, description, body, read_only
        )
        result[Path(".codex/agents") / f"{role}.toml"] = codex_agent(
            role, description, body, read_only
        )
        result[Path(".gemini/agents") / f"{role}.md"] = gemini_agent(role, description, body, tools)
    return result


def check(root: Path) -> list[str]:
    """Report missing or stale managed files without repairing them."""
    try:
        expected = outputs(root)
    except (OSError, ValueError) as error:
        return [f"Agent sources: {error}"]
    errors = []
    for relative, content in expected.items():
        path = root / relative
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            errors.append(f"{relative.as_posix()}: missing or stale; run just agents-sync.")
    return errors


def sync(root: Path) -> None:
    for relative, content in outputs(root).items():
        path = root / relative
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Report drift without writing files.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.check:
        errors = check(root)
        print("\n".join(errors) if errors else "Agent instructions and skills are synchronized.")
        return int(bool(errors))
    sync(root)
    print("Updated complete Claude Code, Codex and Gemini instructions from shared sources.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
