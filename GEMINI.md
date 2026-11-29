# Agent instructions

Codex and Gemini (Antigravity CLI) read this file; Claude Code reads CLAUDE.md, a generated copy.
GEMINI.md is another generated copy, for Gemini clients that look for that name. Edit only
`AGENTS.md`; `just agents-sync` regenerates both copies.

## Work in this repository

markets-workbench is a local Streamlit workbench for equity valuation (forward DCF, reverse
DCF, segment DCF and an Excel model), option chains (Black-Scholes-Merton prices and implied
volatility) and corporate bonds (price, yield, spreads and horizon returns). It runs on free
data by default, on licensed sources once the user adds keys, and on synthetic data in demo
mode. The package is `markets_workbench`, managed with uv, driven by `just` recipes and
documented with Quarto.

Read README and the files relevant to the task before editing. Inspect Git status and
preserve unrelated work. Follow existing conventions and keep the requested change focused.

Work on a feature branch. Discover the default branch from origin/HEAD, falling back to
`.github/repository-policy.json`. Create a task branch when starting on the default branch;
do not discard changes to switch branches.

## Layout

- `src/markets_workbench/`: the library.
  - `equity/`: forward valuation, reverse DCF, segment DCF, the Excel model, and the
    freshness checks of `refresh.py`.
  - `options/`: chains from Yahoo, Schwab and Databento OPRA, Black-Scholes-Merton pricing,
    quality checks and snapshot history.
  - `fixed_income/`: schedules, day counts, curves, price and yield, spreads and returns.
  - `loans/`: amortization helpers, reused by the Excel model.
  - `demo/`: the synthetic data behind `just demo` and the docs gallery.
  - `screen/`: SEC XBRL frames aligned to each filer's fiscal periods.
  - Top-level modules: the data sources (`read.py`, `databento_prices.py`, `fred.py`,
    `sec_edgar.py`), `provenance.py`, `settings.py` (workspace and demo mode), `cli.py` (the
    `markets-workbench` command) and `doctor.py` (key checks).
- `apps/workbench/`: the Streamlit app. The pages in `app_pages/` hold no business logic;
  put logic in the library.
- `examples/workspace/`: synthetic example files, copied by `just demo`.
- `workspace/`: the user's own files (valuation, implied, segments, bonds, `options.toml`),
  gitignored; `MW_WORKSPACE` can point elsewhere. Read it only when the task needs it.
- `.data/`: caches and outputs, gitignored.
- `tests/`: the package's pytest suite. `scripts/` and `tooling_tests/`: repository tooling
  and its standard-library tests.
- `docs/`: the Quarto documentation website.

## Python conventions

Use uv for environments, dependencies, execution and builds: `uv add`, `uv remove` and
`uv lock`, never pip. Keep `uv.lock` committed and synchronized, and do not run `uv init`.
The project targets Python 3.13 with the src layout.

- Use Polars inside the library: functions return Polars frames, not dicts or pandas.
  Convert at the boundaries, such as yfinance's pandas output on arrival or a library that
  needs pandas at the point of use.
- Give public functions type hints and docstrings that state units: decimal or percent,
  per share or $ millions, per 100 face.
- Ruff checks a 102-character line with lint rules E and F, ignoring E501 and E402
  (`just lint`, `just fmt`).
- Write American English in prose, comments, interface text and new identifiers, with no
  em dashes.

`pyproject.toml` owns the version. Bump the minor version for a feature or a dependency
change and the patch version for a fix, then run `uv lock`. Documentation, formatting and
repository tooling changes need no bump. The commit gate refuses a dependency change without
a version increase. Do not publish a package or release without authorization.

## Data rules

- Never commit API keys, `.env`, `workspace/` or `.data/`. Keys come from the environment
  or `.env`; `just doctor` reports which are set without printing them.
- Tests, examples, docs and the gallery use synthetic data only, with fictional companies
  such as ACME, BLTZ and CORA. Tests make no network calls and need no keys.
- Quotes from Yahoo Finance, Databento, Schwab and OPRA are licensed to the user for their
  own analysis and must not be republished, including in commits, docs, issues, PRs and
  shared reports. Frames that may leave the machine carry a `source` column, and
  `markets_workbench.provenance.assert_publishable` must pass before one reaches a shared
  output. Label a new data source in `provenance.py`, publishable or restricted with its
  terms, before its data reaches a frame.
- Add a 0.1 s delay between bulk yfinance requests.
- Databento bills per request. Never buy data without the user's yes to a quoted cost
  (`databento_prices.get_cost` quotes without billing), and stay within
  `MW_DATABENTO_DAILY_BUDGET`.

## Validate and document changes

Run commands from the repository root; `just` lists the recipes.

- `just setup`: install the locked environment (`uv sync --locked`; add `--extra schwab`
  for Schwab option chains).
- `just demo` and `just app`: start the workbench on synthetic data with no keys, or on the
  user's workspace and keys.
- `just doctor`: which keys are set and what each unlocks; `--online` makes one free call
  per service.
- `just add TICKER`: add a company to the workspace from its SEC filings and price, and seed
  its valuation file, as the Start page does (network calls unless in demo mode).
- `just valuation TICKER`, `just implied NAME`, `just segments NAME` and `just bond NAME`:
  run one workspace file from the command line; `just bond NAME --scaffold` writes a template.
- `just schwab-login`: the weekly Schwab Trader API sign-in (needs the schwab extra).
- `just lint`, `just fmt-check` and `just test`: lint, format and test checks; `just fmt`
  applies formatting.
- `just tooling-test` and `just docs-check`: the tooling tests, and the check of links,
  configuration and agent files.
- `just gallery`, `just docs` and `just docs-build`: gallery figures from demo data, a docs
  preview and the rendered docs website.
- `just build`: the wheel and source distribution, after packaging changes.
- `just agents-sync` and `just agents-check`: regenerate or check the client files.

Run `just check` (lint, format check, tests, tooling tests, docs check and docs build)
before reporting completion. A missing tool or failing command is a limitation to report,
not a passing check. Fix failures caused by the change; avoid unrelated repairs. Add
regression tests when behavior changes warrant them, and pin financial math to
hand-computed values.

Update README when setup or public usage changes. The docs are few on purpose: update the
page that covers a topic before adding one, and link any new page from the index.

- [Index](docs/index.qmd) and the [gallery](docs/gallery.qmd), built from demo data.
- Tutorial: [getting started](docs/tutorials/getting-started.md).
- How-to: [get API keys](docs/how-to/get-api-keys.md) and
  [use the workbench](docs/how-to/use-the-workbench.md).
- Reference: [configuration](docs/reference/configuration.md) lists environment variables,
  workspace file tables, just recipes and the CLI.
- Explanation: [methodology](docs/explanation/methodology.md) covers models, formulas and
  conventions.

Keep rendered `docs/_site/` and `docs/_gallery/` out of commits.

## Use the workflow roles

- `docs-maintainer` updates documentation for the actual diff before PR preparation.
- `finance-math-reviewer` reviews the financial math of a change, read-only: formulas,
  units, conventions and the tests that pin them. Run it before PR preparation when a change
  touches formulas in `equity/`, `options/`, `fixed_income/` or `loans/`, then fix or report
  its findings.
- `committer` stages focused changes and creates Conventional Commits after user
  authorization. It pushes only within authorized publication scope.
- `pr-manager` prepares or updates a draft PR for an already-pushed branch using the diff
  and validation results. It does not commit, push, merge, or mark ready.
- `post-plan` (skill only) posts the session's plan to the open issue or PR that covers the
  same work, or opens a new issue.
- `valuation-refresh` (skill only) re-prices the user's valuation files once the user
  confirms the changes.

Delegate authorized commits to the committer when custom agents are available. Pass the
user's authorization verbatim, the intended file scope, validation results, and whether
pushing is authorized. Use the matching skill directly when custom agents are unavailable.
A role already handling its own workflow must not delegate the same task recursively. Reuse
authorization already given within its scope; do not ask for it again. Without commit or
publication authorization, finish the edits and checks before asking for the missing
approval.

Skills live in `.agents/skills/`, which Codex and Gemini read; Claude Code reads generated
copies in `.claude/skills/`. Custom agents live in `.claude/agents/`, `.codex/agents/` and
`.gemini/agents/`. Models and permissions come from the session, except that
`finance-math-reviewer` is read-only in every client. Use the native role name exposed by
the client (`pr_manager`, `docs_maintainer` and `finance_math_reviewer` in Codex).

Stage explicit paths. Never bypass hooks, force-push, amend published commits, or merge
without authorization. Run commits as standalone `git commit -m "type: summary"` or
`git commit -F message-file` commands from the repository root, after staging in a separate
call. In Claude Code and Codex a hook validates the staged snapshot before each commit; do
not use `-a`, commit pathspecs, combined commands, or Git configuration overrides in commit
calls. Fix or report gate failures instead of disabling the gate. A client without the hook
follows the same rules and runs `just check` itself before committing.

When changing these instructions, edit `AGENTS.md`. When changing a workflow, edit its
`.agents/skills/<role>/SKILL.md`; a new workflow also needs an entry in `ROLES` of
`scripts/sync_agent_instructions.py`, which decides whether it gets custom agents and which
tools they have. Run `just agents-sync` and include the generated client files in the
change. `just agents-check` detects drift.
