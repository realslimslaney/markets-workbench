set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

default:
    @just --list

# ----------------------------------------------------------------------- use the workbench

# Install the locked environment; `just setup --extra schwab` adds Schwab option chains.
setup *args:
    uv sync --locked {{args}}

# Start the workbench on synthetic data: no keys, no network.
demo *args:
    uv run --locked markets-workbench demo {{args}}

# Start the workbench on your own workspace and keys.
app *args:
    uv run --locked markets-workbench app {{args}}

# Which keys are set and what each unlocks; --online makes one free call per service.
doctor *args:
    uv run --locked markets-workbench doctor {{args}}

# Add a company by ticker (SEC filings, price, beta) and seed workspace/valuation/<TICKER>.toml.
add ticker *args:
    uv run --locked markets-workbench add {{ticker}} {{args}}

# Run a forward valuation file: workspace/valuation/<TICKER>.toml.
valuation ticker *args:
    uv run --locked markets-workbench valuation {{ticker}} {{args}}

# Run a reverse-DCF file: workspace/implied/<name>.toml.
implied name *args:
    uv run --locked markets-workbench implied {{name}} {{args}}

# Run a segment DCF file: workspace/segments/<name>.toml.
segments name *args:
    uv run --locked markets-workbench segments {{name}} {{args}}

# Analyze a bond (workspace/bonds/<name>.toml); --scaffold writes a template.
bond name *args:
    uv run --locked markets-workbench bond {{name}} {{args}}

# Sign in to the Schwab Trader API once a week (needs the schwab extra and your app keys).
schwab-login:
    uv run --locked --extra schwab markets-workbench schwab-login

# ----------------------------------------------------------------------- develop

lint:
    uv run --locked ruff check .

fmt:
    uv run --locked ruff format .

fmt-check:
    uv run --locked ruff format --check .

test *args:
    uv run --locked pytest {{args}}

# Validate repository tooling without application dependencies.
tooling-test:
    uv run --locked python -m unittest discover -s tooling_tests -v

# Check links, configuration, and complete agent instructions and skills.
docs-check:
    uv run --locked python scripts/check_repo.py

# Build the gallery figures from the demo data into docs/_gallery/.
gallery:
    uv run --locked python scripts/build_gallery.py

# The docs recipes start Quarto inside docs/, so it never reads the root .env.example as a
# list of required variables. `cd docs; ...` works in both sh and PowerShell.

# Preview documentation without opening a browser.
docs: gallery
    cd docs; quarto preview --no-browser

# Render the documentation website.
docs-build: gallery
    cd docs; quarto render

build:
    uv build

check: lint fmt-check test tooling-test docs-check docs-build

# Update complete client files after editing AGENTS.md or a shared skill.
agents-sync:
    uv run --locked python scripts/sync_agent_instructions.py

# Detect missing or stale client instruction and skill files.
agents-check:
    uv run --locked python scripts/sync_agent_instructions.py --check
