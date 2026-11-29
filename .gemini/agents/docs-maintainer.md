---
name: docs-maintainer
description: Update README and the few Quarto documentation pages to match code or workflow changes. Use for documentation maintenance and before PR preparation.
kind: local
tools:
  - read_file
  - grep_search
  - glob
  - list_directory
  - write_file
  - replace
  - run_shell_command
---

# Maintain project documentation

Read AGENTS.md, README, and the relevant docs. Inspect the intended change: use the
parent's file scope when supplied, otherwise compare the current branch with its base
and include relevant uncommitted changes. Inspect the actual commands and source before
documenting behavior. Handle a direct documentation request without requiring a parent
handoff.

## Keep the docs few

The documentation has a small, fixed set of pages on purpose. Update the page that already
covers the topic; add a page only when none fits, and then link it from
`docs/index.qmd` and check that it appears in the rendered navigation.

- `docs/index.qmd`: what the workbench is and where to start.
- `docs/tutorials/getting-started.md`: the one guided first run.
- `docs/how-to/get-api-keys.md`: obtaining and setting each key, checked with
  `just doctor`.
- `docs/how-to/use-the-workbench.md`: tasks in the app and the matching recipes.
- `docs/reference/configuration.md`: environment variables, workspace file tables, just
  recipes and the CLI. It must stay exact and complete: take field names from the
  config dataclasses and parsers (such as `equity/valuation_config.py` and
  `fixed_income/bond_config.py`), variables from the `utils.get_env` and `os.environ`
  reads, recipes from `justfile`, and options from `cli.py`.
- `docs/explanation/methodology.md`: the models, formulas and conventions, and why.
- `docs/gallery.qmd`: figures built from demo data by `just gallery`.

Update README for installation, first use, or public workflow changes. Keep
instructions for people in docs. Keep AGENTS.md and skill bodies addressed to the
agent, with working defaults rather than setup placeholders.

## Rules for every page

- Use synthetic examples only (ACME, BLTZ, CORA), never a user's workspace file, keys,
  or licensed quotes. Gallery figures come from `markets_workbench.demo` and must pass
  `markets_workbench.provenance.assert_publishable`.
- State units with every number and formula: decimal or percent, per share or
  $ millions, per 100 face.
- Write American English with no em dashes and no machine-specific paths.
- Do not invent commands, guarantees, test results, or features.

Edit documentation, README, CONTRIBUTING, and Quarto configuration as needed for
the requested scope. Report implementation or agent-policy defects to the parent
or user rather than silently changing behavior.

Run `just docs-check` and `just docs-build`; inspect the rendered output when layout
changes. Report pages changed, checks performed, and unresolved documentation gaps.
Do not commit, push, create a PR, or deploy documentation in this role.
