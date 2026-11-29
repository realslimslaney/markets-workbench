# Get started

Install markets-workbench, explore it on synthetic data, then value a real company.

This takes about twenty minutes. You will finish with a valuation file for a company of
your choice, running on the Valuation page of the app.

## 1. Install the tools

You need three command-line tools, on Windows, macOS or Linux:

- [Git](https://git-scm.com/downloads), to download the code.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.13
  and every dependency for you.
- [just](https://just.systems/man/en/packages.html), which runs the project's commands.

Install them with your system's package manager:

```powershell
# Windows (PowerShell)
winget install --id Git.Git -e --source winget
winget install --id astral-sh.uv -e
winget install --id Casey.Just -e
```

```bash
# macOS, with Homebrew
brew install git uv just
```

```bash
# Linux: install Git with your package manager if it is missing, then uv
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Linux, open a new terminal so it finds `uv`, or run the command the uv installer prints,
then install just:

```bash
uv tool install rust-just
```

Each tool's page above lists other ways to install it. Then open a new terminal, so it finds
the new tools, and check them: `git --version`, `uv --version` and `just --version` each
print a version.

## 2. Download and set up

```bash
git clone https://github.com/realslimslaney/markets-workbench.git
cd markets-workbench
just setup
```

`just setup` creates a local environment in `.venv/` with the exact versions in `uv.lock`,
downloading Python 3.13 first if your machine lacks it, so the first run needs an internet
connection. Run the commands that follow from this `markets-workbench` folder.

## 3. Explore the demo

```bash
just demo
```

The terminal prints the app's address, normally `http://localhost:8501`, and your browser
opens it; if no browser opens, open that address yourself. The app runs on synthetic data,
with no keys and no network. Look around:

- **Start** lists three fictional companies (ACME, BLTZ and CORA).
- **Options** prices a synthetic chain: smile, term structure, greeks and the surface.
- **Valuation** runs the example file for ACME: change the sliders and watch the value per
  share move; download the Excel model.
- **What the price implies** shows the growth the ACME price assumes against the scenarios.
- **Segments** values ACME as the sum of its three businesses.
- **Bond analysis** prices a fictional ACME note against the Treasury curve in its example
  file, with synthetic rating-index spreads.
- **Methodology** explains the models behind every page.

Stop the app with Ctrl+C in the terminal. Nothing you change in the demo touches your own
files: it works on a copy of `examples/workspace/` in `.data/demo/`, made fresh each time
`just demo` starts.

## 4. Add your first key

Real companies need one setting and are better with a second. Settings go in a file named
`.env` in the `markets-workbench` folder, the one that holds `pyproject.toml`.

1. Copy the template:

   ```bash
   cp .env.example .env            # macOS and Linux
   ```

   ```powershell
   Copy-Item .env.example .env     # Windows PowerShell
   ```

2. Open `.env` in a text editor and set `SEC_EDGAR_USER_AGENT` to your name and email, for
   example `SEC_EDGAR_USER_AGENT="Jane Smith jane@example.com"`. SEC asks every automated
   client to identify itself this way; there is no key to apply for.
3. Optional but recommended: get a free FRED key and set `FRED_API_KEY`, so the risk-free
   rate and the Treasury curve are current. [Get API keys](../how-to/get-api-keys.md) walks
   through it.
4. Check what is set:

   ```bash
   just doctor
   ```

   The `Project root` line names the folder `.env` must be in. The `SEC_EDGAR_USER_AGENT`
   row should show `ok`: `missing` means the workbench found no value, and `warn` means the
   value has no email address in it.

## 5. Value a real company

```bash
just app
```

1. On **Start**, type the ticker of a company that files 10-K and 10-Q reports with the SEC
   and select **Add company**. The workbench reads its filings from SEC EDGAR, its latest
   close and two years of prices (for its beta) from Yahoo Finance, and the 10-year
   Treasury yield from FRED, then shows the key numbers.
2. Select **Create valuation file**. It writes `workspace/valuation/<TICKER>.toml`, seeded
   with the company's revenue, margins, reinvestment and cost of capital, with a comment
   beside every value saying where it came from.
3. Open **Valuation**. A value the filings could not supply is left commented out, and the
   page names it until you fill it in. Every seeded number is a starting point, not a
   forecast: open the TOML in an editor, set the growth path, margins and scenarios you
   believe, save, and rerun the page (press R in the app).

Your files in `workspace/` are yours: they are gitignored, so they never end up in the
repository.

## Next

- [Use the workbench](../how-to/use-the-workbench.md) for the reverse DCF, segments, options
  and bonds.
- [Configuration](../reference/configuration.md) for every field of a valuation file.
- [Methodology](../explanation/methodology.md) for what each model computes.
