# Get started

Install markets-workbench, explore it on synthetic data, then value a real company.

This takes about twenty minutes. You will finish with a valuation file for a company of
your choice and the app showing what its share price implies.

## 1. Install the tools

You need three command-line tools:

- [Git](https://git-scm.com/downloads), to download the code.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.13
  and every dependency for you.
- [just](https://just.systems/man/en/packages.html), which runs the project's commands.

Check them in a terminal: `git --version`, `uv --version` and `just --version` each print
a version.

## 2. Download and set up

```bash
git clone https://github.com/realslimslaney/markets-workbench.git
cd markets-workbench
just setup
```

`just setup` creates a local environment in `.venv/` with the exact versions in `uv.lock`.

## 3. Explore the demo

```bash
just demo
```

Your browser opens the workbench on synthetic data. Look around:

- **Start** lists three fictional companies (ACME, BLTZ and CORA).
- **Valuation** runs `examples/workspace/valuation/ACME.toml`: change the sliders and watch
  the value per share move; download the Excel model.
- **What the price implies** shows the growth the ACME price assumes against the scenarios.
- **Options** prices a synthetic chain: smile, term structure, greeks and the surface.
- **Bond analysis** prices a fictional ACME note against a demo Treasury curve.

Stop the app with Ctrl+C in the terminal. Nothing you change in the demo touches your own
files: it works on a copy in `.data/demo/`.

## 4. Add your first key

Real companies need one setting and are better with a second:

1. Copy `.env.example` to `.env` in the project folder.
2. Set `SEC_EDGAR_USER_AGENT` to your name and email, for example
   `SEC_EDGAR_USER_AGENT="Jane Smith jane@example.com"`. SEC asks every client to identify
   itself this way; there is no key to apply for.
3. Optional but recommended: get a free FRED key and set `FRED_API_KEY`, so the risk-free
   rate and the Treasury curve are current. [Get API keys](../how-to/get-api-keys.md) walks
   through it.
4. Check what is set:

   ```bash
   just doctor
   ```

## 5. Value a real company

```bash
just app
```

1. On **Start**, type a ticker (any company that files with the SEC) and select
   **Add company**. The workbench reads its filings from SEC EDGAR and its latest price from
   Yahoo Finance, then shows the key numbers.
2. Select **Create valuation file**. It writes `workspace/valuation/<TICKER>.toml`, seeded
   with the company's revenue, margins, reinvestment and cost of capital, with a comment
   beside every value saying where it came from.
3. Open **Valuation**. The file runs at once. Every seeded number is a starting point, not
   a forecast: open the TOML in an editor, set the growth path, margins and scenarios you
   believe, save, and rerun the page.

Your files in `workspace/` are yours: they are gitignored, so they never end up in the
repository.

## Next

- [Use the workbench](../how-to/use-the-workbench.md) for the reverse DCF, segments, options
  and bonds.
- [Configuration](../reference/configuration.md) for every field of a valuation file.
- [Methodology](../explanation/methodology.md) for what each model computes.
