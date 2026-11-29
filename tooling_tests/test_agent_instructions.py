"""Verify that complete client instructions remain synchronized and usable."""

import importlib.util
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "agent_sync", ROOT / "scripts/sync_agent_instructions.py"
)
agent_sync = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent_sync)

AGENT_ROLES = [role for role, tools in agent_sync.ROLES.items() if tools is not None]
SKILL_ONLY_ROLES = [role for role, tools in agent_sync.ROLES.items() if tools is None]
READ_ONLY_ROLE = "finance-math-reviewer"


def split_agent(text):
    """The front matter lines and the stripped body of a generated Markdown agent."""
    _, header, body = text.split("---\n", 2)
    return header.splitlines(), body.strip()


def listed_tools(header):
    """The items under ``tools:``, which the generator writes last in the front matter."""
    return tuple(line.removeprefix("  - ") for line in header[header.index("tools:") + 1 :])


class AgentInstructionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        shutil.copyfile(ROOT / "AGENTS.md", self.root / "AGENTS.md")
        shutil.copytree(ROOT / ".agents/skills", self.root / ".agents/skills")
        agent_sync.sync(self.root)

    def read(self, relative):
        return (self.root / relative).read_text(encoding="utf-8")

    def write_skill(self, role, header, body="# Workflow\n\nDo the work.\n"):
        path = self.root / f".agents/skills/{role}/SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\n{header}\n---\n\n{body}", encoding="utf-8")

    def test_policy_copies_are_identical(self):
        policy = (self.root / "AGENTS.md").read_bytes()
        for name in ("CLAUDE.md", "GEMINI.md"):
            with self.subTest(file=name):
                self.assertEqual((self.root / name).read_bytes(), policy)

    def test_every_skill_is_copied_for_claude_code(self):
        self.assertEqual(
            sorted(path.name for path in (self.root / ".agents/skills").iterdir()),
            sorted(agent_sync.ROLES),
        )
        for role in agent_sync.ROLES:
            with self.subTest(role=role):
                self.assertEqual(
                    self.read(f".claude/skills/{role}/SKILL.md"),
                    self.read(f".agents/skills/{role}/SKILL.md"),
                )

    def test_native_agents_contain_full_skill_procedures(self):
        for role in AGENT_ROLES:
            with self.subTest(role=role):
                body = self.read(f".agents/skills/{role}/SKILL.md").split("---", 2)[2].strip()
                for client in (".claude", ".gemini"):
                    header, agent_body = split_agent(self.read(f"{client}/agents/{role}.md"))
                    self.assertEqual(agent_body, body)
                    self.assertIn(f"name: {role}", header)
                codex = tomllib.loads(self.read(f".codex/agents/{role}.toml"))
                self.assertEqual(codex["developer_instructions"].strip(), body)
                self.assertEqual(codex["name"], role.replace("-", "_"))

    def test_gemini_agents_are_local_with_their_role_tools(self):
        for role in AGENT_ROLES:
            with self.subTest(role=role):
                header, _ = split_agent(self.read(f".gemini/agents/{role}.md"))
                self.assertIn("kind: local", header)
                self.assertTrue(any(line.startswith("description: ") for line in header))
                self.assertEqual(listed_tools(header), agent_sync.ROLES[role])

    def test_skill_only_roles_have_no_agents(self):
        self.assertEqual(sorted(SKILL_ONLY_ROLES), ["post-plan", "valuation-refresh"])
        for role in SKILL_ONLY_ROLES:
            for relative in (
                f".claude/agents/{role}.md",
                f".codex/agents/{role}.toml",
                f".gemini/agents/{role}.md",
            ):
                with self.subTest(file=relative):
                    self.assertFalse((self.root / relative).exists())

    def test_reviewer_is_read_only_in_every_client(self):
        header, _ = split_agent(self.read(f".claude/agents/{READ_ONLY_ROLE}.md"))
        self.assertIn("tools: Read, Grep, Glob", header)
        codex = tomllib.loads(self.read(f".codex/agents/{READ_ONLY_ROLE}.toml"))
        self.assertEqual(codex["sandbox_mode"], "read-only")
        header, _ = split_agent(self.read(f".gemini/agents/{READ_ONLY_ROLE}.md"))
        self.assertEqual(listed_tools(header), ("read_file", "grep_search", "glob", "list_directory"))

    def test_other_agents_keep_session_tools_and_can_run_commands(self):
        for role in AGENT_ROLES:
            if role == READ_ONLY_ROLE:
                continue
            with self.subTest(role=role):
                header, _ = split_agent(self.read(f".claude/agents/{role}.md"))
                self.assertFalse(any(line.startswith("tools:") for line in header))
                self.assertNotIn(
                    "sandbox_mode", tomllib.loads(self.read(f".codex/agents/{role}.toml"))
                )
                header, _ = split_agent(self.read(f".gemini/agents/{role}.md"))
                self.assertIn("run_shell_command", listed_tools(header))

    def test_missing_or_stale_client_files_fail_until_synchronized(self):
        for relative, content in agent_sync.outputs(self.root).items():
            with self.subTest(file=str(relative)):
                path = self.root / relative
                path.unlink()
                self.assertTrue(agent_sync.check(self.root))
                self.assertFalse(path.exists(), "Checking must not silently regenerate files.")
                agent_sync.sync(self.root)
                path.write_text("stale instructions\n", encoding="utf-8")
                self.assertTrue(agent_sync.check(self.root))
                agent_sync.sync(self.root)
                self.assertEqual(path.read_text(encoding="utf-8"), content)
                self.assertEqual(agent_sync.check(self.root), [])

    def test_source_edits_propagate_and_unmanaged_files_survive(self):
        policy = self.root / "AGENTS.md"
        policy.write_text(
            policy.read_text(encoding="utf-8") + "\nUse the project's café fixture.\n",
            encoding="utf-8",
        )
        skill = self.root / ".agents/skills/committer/SKILL.md"
        skill.write_text(
            skill.read_text(encoding="utf-8") + '\nExplain "quoted" paths and C:\\work.\n',
            encoding="utf-8",
        )
        extras = [self.root / ".claude/agents/custom.md", self.root / ".gemini/agents/custom.md"]
        for extra in extras:
            extra.write_text("project-specific agent\n", encoding="utf-8")
        self.assertTrue(agent_sync.check(self.root))
        agent_sync.sync(self.root)
        self.assertEqual(agent_sync.check(self.root), [])
        for name in ("CLAUDE.md", "GEMINI.md"):
            self.assertEqual(self.read(name), policy.read_text(encoding="utf-8"))
        config = tomllib.loads(self.read(".codex/agents/committer.toml"))
        self.assertIn('Explain "quoted" paths and C:\\work.', config["developer_instructions"])
        self.assertIn(
            'Explain "quoted" paths and C:\\work.', self.read(".gemini/agents/committer.md")
        )
        for extra in extras:
            self.assertEqual(extra.read_text(encoding="utf-8"), "project-specific agent\n")

    def test_invalid_skill_source_is_reported(self):
        (self.root / ".agents/skills/committer/SKILL.md").write_text(
            "No frontmatter\n", encoding="utf-8"
        )
        self.assertTrue(any("frontmatter" in error for error in agent_sync.check(self.root)))

    def test_unregistered_skill_folder_is_reported(self):
        self.write_skill("new-workflow", "name: new-workflow\ndescription: Do a new thing.")
        errors = agent_sync.check(self.root)
        self.assertTrue(any("add new-workflow to ROLES" in error for error in errors), errors)

    def test_unsupported_frontmatter_fields_are_reported(self):
        self.write_skill(
            "post-plan", "name: post-plan\ndescription: Post a plan.\nallowed-tools: Read"
        )
        self.assertTrue(
            any("extend this generator" in error for error in agent_sync.check(self.root))
        )

    def test_description_must_be_one_plain_yaml_line(self):
        for description in (
            "Note: this breaks YAML",
            "Post a plan # not a comment",
            "- a list item",
            '"quoted"',
            "ends with a colon:",
            "",
        ):
            with self.subTest(description=description):
                self.write_skill("post-plan", f"name: post-plan\ndescription: {description}")
                errors = agent_sync.check(self.root)
                self.assertTrue(
                    any("plain YAML line" in error or "frontmatter" in error for error in errors),
                    errors,
                )


if __name__ == "__main__":
    unittest.main()
