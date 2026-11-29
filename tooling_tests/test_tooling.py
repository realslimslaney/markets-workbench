"""Behavioral tests for commit safety, staged versions, and documentation validation."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


gate = module("gate_commit", ROOT / "scripts/gate_commit.py")
checker = module("check_repo", ROOT / "scripts/check_repo.py")


class CommandTests(unittest.TestCase):
    def test_noncommit(self):
        self.assertIsNone(gate.commit_target("git status --short", ROOT))

    def test_commit_mentions_do_not_block_read_commands(self):
        for command in [
            'rg "git commit" README.md',
            "git log --grep commit",
            "git help commit",
            'echo "git commit -m example"',
            "python -c 'print(\"git commit\")'",
        ]:
            with self.subTest(command=command):
                self.assertIsNone(gate.commit_target(command, ROOT))

    def test_multiline_commit_sequence_denies(self):
        with self.assertRaises(gate.Denied):
            gate.commit_target('git add .\ngit commit -m "fix: combined"', ROOT)

    def test_quotes_and_target(self):
        target = ROOT / "directory with spaces"
        self.assertEqual(
            gate.commit_target(f'git -C "{target}" commit -m "fix: semicolon; is prose"', ROOT),
            target,
        )

    def test_rejected_forms(self):
        for command in [
            'git commit --no-verify -m "fix: bypass"',
            'git commit -n -m "fix: bypass"',
            'git commit -am "fix: auto stage"',
            'git commit file.py -m "fix: partial"',
            'git -c core.hooksPath=x commit -m "fix: override"',
            'git add .; git commit -m "fix: combined"',
            'cd elsewhere && git commit -m "fix: target"',
            'git commit -m "$MESSAGE"',
            'git commit -m "unclosed',
            # a path-qualified git is still git, so its flags are checked
            '/usr/bin/git commit -n -m "fix: bypass"',
            '"C:/Program Files/Git/cmd/git.exe" commit --no-verify -m "fix: bypass"',
            # an environment prefix or wrapper would change what is committed
            'GIT_DIR=/tmp/other git commit -m "fix: elsewhere"',
            'env git commit -m "fix: wrapped"',
            # a script handed to another shell cannot be parsed here
            'bash -lc "git commit --no-verify -m x"',
            'pwsh -Command "git commit -m x"',
            # nor can a commit behind any other command word
            'time git commit -n -m "fix: x"',
            'nohup git commit --no-verify -m "fix: x"',
            'timeout 60 git commit -n -m "fix: x"',
            'uv run git commit -n -m "fix: x"',
            "xargs git commit -n",
        ]:
            with self.subTest(command=command), self.assertRaises(gate.Denied):
                gate.commit_target(command, ROOT)

    def test_malformed_payload_denies(self):
        for payload in (None, {}, {"tool_input": "oops"}, {"tool_input": {"command": 3}}):
            with self.subTest(payload=payload), self.assertRaises(gate.Denied):
                gate.check_payload(payload)

    def test_actual_hook_protocol(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/gate_commit.py")],
            input="{broken",
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0)
        decision = json.loads(result.stdout)["hookSpecificOutput"]
        self.assertEqual(decision["permissionDecision"], "deny")
        self.assertIn("BLOCKED", decision["permissionDecisionReason"])


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="hook-test with spaces-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.git("init", "-b", "main")
        self.git("config", "user.name", "Template Test")
        self.git("config", "user.email", "test@example.invalid")
        self.policy = {
            "default_branch": "main",
            "version_policy": "manual-python",
            "check_command": [sys.executable, "check.py"],
            "check_timeout_seconds": 30,
        }
        (self.root / ".github").mkdir()
        (self.root / ".github/repository-policy.json").write_text(
            json.dumps(self.policy), encoding="utf-8"
        )
        self.project("0.1.0")
        self.lock()
        (self.root / "check.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
        self.git("add", ".github/repository-policy.json", "pyproject.toml", "uv.lock", "check.py")

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.root), *args], check=True, capture_output=True, text=True
        )

    def project(self, version, dependencies="[]"):
        (self.root / "pyproject.toml").write_text(
            f'[project]\nname = "example"\nversion = "{version}"\ndependencies = {dependencies}\n',
            encoding="utf-8",
        )

    def lock(self, version="0.1.0", dependency_version="1.0.0"):
        (self.root / "uv.lock").write_text(
            f'[[package]]\nname = "example"\nversion = "{version}"\nsource = {{ editable = "." }}\n'
            f'[[package]]\nname = "dependency"\nversion = "{dependency_version}"\n',
            encoding="utf-8",
        )

    def baseline(self):
        self.git("commit", "-m", "chore: fixture")
        self.git("switch", "-c", "feat/example")

    def payload(self, directory=None):
        return {
            "cwd": str(directory or self.root),
            "tool_input": {"command": 'git commit -m "feat: example"'},
        }

    def test_configured_hook_launchers_preserve_denial(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        (scripts / "gate_commit.py").write_text(
            (ROOT / "scripts/gate_commit.py").read_text(encoding="utf-8"), encoding="utf-8"
        )
        nested = self.root / "nested"
        nested.mkdir()
        # A branch under review could plant modules where the hook starts. -I keeps the
        # current folder off sys.path, so the launcher imports only the standard library.
        planted = "open('PLANTED', 'w').write('ran')\nraise ImportError('planted module ran')\n"
        for module in ("subprocess", "runpy", "pathlib"):
            (nested / f"{module}.py").write_text(planted, encoding="utf-8")
        import os

        commands = set()
        for name in (".claude/settings.json", ".codex/hooks.json"):
            config = json.loads((ROOT / name).read_text(encoding="utf-8"))
            handler = config["hooks"]["PreToolUse"][0]["hooks"][0]
            # One launcher for every platform: uv supplies the interpreter, so no handler
            # needs a per-system variant or a python on PATH.
            self.assertEqual(set(handler), {"type", "command", "timeout"}, name)
            self.assertTrue(handler["command"].startswith("uv run --no-project python -I -S -c "))
            commands.add(handler["command"])
        self.assertEqual(len(commands), 1, "both clients run the same launcher")
        command = commands.pop()
        shells = [None]  # the system shell: cmd.exe on Windows, sh elsewhere
        if os.name == "nt":
            shells.append(["powershell.exe", "-NoProfile", "-Command", command])
        for shell in shells:
            result = subprocess.run(
                command if shell is None else shell,
                shell=shell is None,
                cwd=nested,
                input=json.dumps(self.payload(nested)),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads(result.stdout)["hookSpecificOutput"]["permissionDecision"], "deny"
            )
        self.assertFalse((nested / "PLANTED").exists(), "a planted module ran in the hook")

    def test_staged_check_gets_no_keys(self):
        """The staged check runs the branch's own code, so it gets no keys or tokens."""
        import os

        self.baseline()
        names = ("DATABENTO_API_KEY", "FRED_API_KEY", "SCHWAB_APP_SECRET", "GH_TOKEN", "MW_HOME")
        (self.root / "check.py").write_text(
            "import os\n"
            f"names = {[*names, 'SEC_EDGAR_USER_AGENT']!r}\n"
            "raise SystemExit(1 if any(name in os.environ for name in names) else 0)\n",
            encoding="utf-8",
        )
        self.git("add", "check.py")
        secrets = dict.fromkeys(names, "not-a-real-secret")
        secrets["SEC_EDGAR_USER_AGENT"] = "Jane Smith jane@example.com"
        with patch.dict(os.environ, secrets):
            gate.check_payload(self.payload())

    def test_unborn_default_branch_denies(self):
        with self.assertRaisesRegex(gate.Denied, "feature branch"):
            gate.check_payload(self.payload())

    def test_first_feature_commit_passes(self):
        self.git("switch", "-c", "chore/bootstrap")
        gate.check_payload(self.payload())

    def test_existing_default_and_detached_deny(self):
        self.git("commit", "-m", "chore: fixture")
        with self.assertRaisesRegex(gate.Denied, "feature branch"):
            gate.check_payload(self.payload())
        self.git("checkout", "--detach")
        with self.assertRaisesRegex(gate.Denied, "feature branch"):
            gate.check_payload(self.payload())

    def test_remote_default_takes_precedence(self):
        self.baseline()
        self.git("update-ref", "refs/remotes/origin/feat/example", "HEAD")
        self.git("symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/feat/example")
        with self.assertRaisesRegex(gate.Denied, "feature branch"):
            gate.check_payload(self.payload())

    def test_subdirectory_and_cmd_workdir(self):
        self.baseline()
        directory = self.root / "nested directory"
        directory.mkdir()
        gate.check_payload(self.payload(directory))
        gate.check_payload(
            {
                "cwd": str(ROOT),
                "tool_input": {"cmd": "git commit --dry-run", "workdir": str(directory)},
            }
        )

    def test_dependency_change_without_bump_denies(self):
        self.baseline()
        self.project("0.1.0", '["dependency>=2"]')
        self.git("add", "pyproject.toml")
        with self.assertRaisesRegex(gate.Denied, "version increase"):
            gate.check_payload(self.payload())

    def test_lock_only_dependency_update_denies(self):
        self.baseline()
        self.lock(dependency_version="2.0.0")
        self.git("add", "uv.lock")
        with self.assertRaisesRegex(gate.Denied, "version increase"):
            gate.check_payload(self.payload())

    def test_dependency_change_with_bump_passes(self):
        self.baseline()
        self.project("0.2.0", '["dependency>=2"]')
        self.lock("0.2.0", "2.0.0")
        self.git("add", "pyproject.toml", "uv.lock")
        gate.check_payload(self.payload())

    def test_unstaged_bump_does_not_count(self):
        self.baseline()
        self.lock(dependency_version="2.0.0")
        self.git("add", "uv.lock")
        self.project("0.2.0")
        with self.assertRaisesRegex(gate.Denied, "version increase"):
            gate.check_payload(self.payload())

    def test_formatting_and_root_version_are_not_dependencies(self):
        self.baseline()
        with (self.root / "uv.lock").open("a", encoding="utf-8") as stream:
            stream.write("\n# Formatting only\n")
        self.git("add", "uv.lock")
        gate.check_payload(self.payload())
        self.project("0.1.1")
        self.lock("0.1.1")
        self.git("add", "pyproject.toml", "uv.lock")
        gate.check_payload(self.payload())

    def test_unstaged_fix_cannot_hide_broken_index(self):
        self.baseline()
        (self.root / "check.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
        self.git("add", "check.py")
        (self.root / "check.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
        with self.assertRaisesRegex(gate.Denied, "Staged checks failed"):
            gate.check_payload(self.payload())
        self.assertEqual((self.root / "check.py").read_text(), "raise SystemExit(0)\n")

    def test_missing_tool_denies(self):
        self.policy["check_command"] = ["no-such-template-check-tool"]
        with self.assertRaisesRegex(gate.Denied, "missing from PATH"):
            gate.check_snapshot(self.root, self.policy)

    def test_timeout_denies(self):
        real_run = subprocess.run

        def run(command, **kwargs):
            if command[0] == "git":
                return real_run(command, **kwargs)
            raise subprocess.TimeoutExpired(command, 5)

        with patch.object(gate.subprocess, "run", side_effect=run):
            with self.assertRaisesRegex(gate.Denied, "timed out"):
                gate.check_snapshot(self.root, self.policy)

    def test_manual_version_decrease_denies(self):
        self.baseline()
        self.project("0.0.9")
        self.git("add", "pyproject.toml")
        with self.assertRaisesRegex(gate.Denied, "decrease"):
            gate.check_payload(self.payload())

    def test_release_policy_does_not_require_python(self):
        self.policy["version_policy"] = "release-please"
        self.git("rm", "--cached", "pyproject.toml", "uv.lock")
        gate.check_version(self.root, self.policy)

    def test_check_timeout_above_the_cap_denies(self):
        self.policy["check_timeout_seconds"] = gate.MAX_CHECK_TIMEOUT_SECONDS + 1
        with self.assertRaisesRegex(gate.Denied, "between 1 and"):
            gate.check_snapshot(self.root, self.policy)


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_complete_documentation_passes(self):
        for section in checker.DOC_SECTIONS:
            self.write(f"docs/{section}/page.md", "# Page\n\n[Home](../index.qmd)\n")
        self.write("docs/index.qmd", "[Start](tutorials/page.md)\n")
        self.write("README.md", "[Docs](docs/index.qmd) and [example](https://example.invalid/)\n")
        self.assertEqual(checker.check_documents(self.root), [])

    def test_missing_section_is_reported(self):
        self.write("docs/tutorials/page.md", "# Page\n")
        errors = checker.check_documents(self.root)
        self.assertIn("docs/explanation needs at least one Markdown page.", errors)

    def test_broken_link_is_reported(self):
        self.write("README.md", "[Missing](does-not-exist.md)\n")
        self.assertTrue(any("does-not-exist.md" in item for item in checker.check(self.root)))


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def copy(self, *paths):
        for relative in paths:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)

    def edit(self, relative, old, new):
        path = self.root / relative
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new), encoding="utf-8")

    def test_repository_configuration_is_valid(self):
        # Documentation pages are checked by just docs-check; this covers the tooling.
        self.assertEqual(checker.check_configuration(ROOT), [])

    def test_hook_that_could_stop_the_staged_check_is_reported(self):
        self.copy(".github/repository-policy.json", *checker.HOOK_FILES)
        self.assertEqual(checker.check_hooks(self.root), [])
        minimum = gate.MAX_CHECK_TIMEOUT_SECONDS + checker.HOOK_MARGIN_SECONDS
        config = json.loads((self.root / ".codex/hooks.json").read_text(encoding="utf-8"))
        config["hooks"]["PreToolUse"][0]["hooks"][0]["timeout"] = minimum - 1
        (self.root / ".codex/hooks.json").write_text(json.dumps(config), encoding="utf-8")
        errors = checker.check_hooks(self.root)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn(".codex/hooks.json", errors[0])

    def test_policy_timeout_above_the_gate_cap_is_reported(self):
        self.copy(*checker.HOOK_FILES)
        policy = {"check_timeout_seconds": gate.MAX_CHECK_TIMEOUT_SECONDS + 1}
        (self.root / ".github").mkdir()
        (self.root / ".github/repository-policy.json").write_text(
            json.dumps(policy), encoding="utf-8"
        )
        self.assertTrue(
            any("check_timeout_seconds" in item for item in checker.check_hooks(self.root))
        )

    def test_private_details_in_shared_instructions_are_reported(self):
        # Assembled at run time, so this file itself holds no local path or address.
        windows_home = "\\".join(["C:", "Users", "someone", "code"])
        posix_home = "/".join(["", "home", "someone", "plans"])
        address = "@".join(["someone", "example.invalid"])
        (self.root / "AGENTS.md").write_text(
            f"Clone into {windows_home} and mail {address}.\n", encoding="utf-8"
        )
        skill = self.root / ".agents/skills/committer/SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(f"Plans live in {posix_home}.\n", encoding="utf-8")
        self.assertEqual(len(checker.check_public_sources(self.root)), 3)

    def test_widened_read_only_agent_is_reported(self):
        role = "finance-math-reviewer"
        self.copy(
            f".agents/skills/{role}/SKILL.md",
            f".claude/agents/{role}.md",
            f".codex/agents/{role}.toml",
            f".gemini/agents/{role}.md",
        )
        self.assertEqual([item for item in checker.check_agents(self.root) if role in item], [])
        self.edit(f".claude/agents/{role}.md", "tools: Read, Grep, Glob\n", "")
        self.edit(f".codex/agents/{role}.toml", 'sandbox_mode = "read-only"\n', "")
        self.edit(f".gemini/agents/{role}.md", "  - list_directory\n", "  - write_file\n")
        errors = [item for item in checker.check_agents(self.root) if role in item]
        self.assertEqual(len(errors), 3, errors)


if __name__ == "__main__":
    unittest.main()
