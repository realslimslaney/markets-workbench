# Contributing

## Who can do what

- Anyone can open an issue, using the bug report or feature request form in
  `.github/ISSUE_TEMPLATE/`. Report security problems privately, as
  [SECURITY.md](SECURITY.md) describes, never in a public issue.
- Pull requests from forks are welcome. The maintainer reviews every pull request and is
  the only one who merges into `main`.
- Before opening a pull request, run `just check`. Never include API keys, `.env`, or files
  from `workspace/` or `.data/`, and use synthetic data only in tests and examples.

## Make a change

Follow the README setup, create a focused feature branch, and keep one logical change per
commit. `just check` also renders the documentation, which needs the
[Quarto CLI](https://quarto.org/docs/get-started/); CI uses Quarto 1.11.9 and just 1.43.1.
Everything works the same on Windows, macOS and Linux: the recipes run through uv, the
documentation recipes also run Quarto inside `docs/`, and CI runs `just check` on all three.
Use Conventional Commits, for example `fix: handle an empty option chain`. Open a pull
request that states the problem, the resulting behavior and the checks performed; the pull
request template has a section for each.

Run `just check` before committing. When setup, commands, configuration or behavior change,
update the page that covers them. The docs are few on purpose: the
[configuration reference](docs/reference/configuration.md) lists environment variables,
workspace files, recipes and the CLI, and [methodology](docs/explanation/methodology.md)
explains the formulas and conventions.

`pyproject.toml` owns the version. Bump the minor version for a feature or a dependency
change and the patch version for a fix, then run `uv lock` and commit both files.
Documentation and tooling changes need no bump.

Keep tests, examples and docs on synthetic data, with fictional companies such as ACME,
BLTZ and CORA. Keep credentials, your own files, machine-specific paths and generated
output out of Git. Quotes from Yahoo Finance, Databento, Schwab and OPRA are licensed to
you for your own analysis and must not be republished; `markets_workbench.provenance`
checks the source of anything bound for a shared output. Stage explicit files and preserve
unrelated work.

## AI assistants

[AGENTS.md](AGENTS.md) is the one rule set for AI assistants. Codex and Gemini (Antigravity
CLI) read it directly; `CLAUDE.md` and `GEMINI.md` are generated copies of it. Each workflow
(committer, pr-manager, docs-maintainer, finance-math-reviewer, post-plan and
valuation-refresh) has a single source, `.agents/skills/<name>/SKILL.md`, which Codex and
Gemini read as a skill.

### Install an assistant

Optional: the workbench runs without one. Each link is the vendor's own install guide. After
installing, run the command once in the project folder to sign in.

- **Claude Code** (`claude`): [setup guide](https://code.claude.com/docs/en/setup)
- **Codex CLI** (`codex`): [quickstart](https://developers.openai.com/codex/cli)
- **Antigravity CLI** (`agy`, for Gemini): [get started](https://antigravity.google/docs/getting-started/).
  Coming from the Gemini CLI? See the
  [migration guide](https://antigravity.google/docs/cli/gcli-migration).

### How the files fit together

`just agents-sync` regenerates the client files from those sources: the Claude Code skills
in `.claude/skills/`, and the custom agents in `.claude/agents/`, `.codex/agents/` and
`.gemini/agents/`. `ROLES` in `scripts/sync_agent_instructions.py` lists every workflow and
says which ones get agents and with which tools; finance-math-reviewer is read-only in all
three clients. Edit the sources, never the generated files, and commit both:
`just agents-check` reports drift, and `just check` fails on it. Model choice is left to
each client's settings.

Claude Code and Codex run a commit gate before every `git commit` (`scripts/gate_commit.py`,
wired in `.claude/settings.json` and `.codex/hooks.json`). It refuses commits on the default
branch or a detached HEAD, verification bypasses, combined or expanded shell commands, and
dependency changes without a version increase, then runs `just check` on the staged
snapshot. Gemini has no hook and follows the same rules from AGENTS.md. The hooks
supplement review; they do not replace it or GitHub permissions. Read a hook before you
trust it in your client.

The hooks run the checked-out branch's own files, so before you start an assistant on
someone else's branch, read what the branch changes in:

- `.claude/`, `.codex/`, `.gemini/` and `.agents/`;
- `scripts/` and the `justfile`;
- `.github/repository-policy.json`, whose `check_command` runs at every commit;
- the instruction files `AGENTS.md`, `CLAUDE.md` and `GEMINI.md`;
- any file it adds at the repository root.

The staged check runs without the usual key, token and password variables and without
`MW_HOME`, but it still runs the branch's code with your user's access to files.
