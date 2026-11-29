# markets-workbench

Equity valuation, option chains and corporate bonds in one local workbench: a
[Streamlit](https://streamlit.io) app and a Python package that run on free data by
default.

**Documentation: [realslimslaney.github.io/markets-workbench](https://realslimslaney.github.io/markets-workbench/)**

- **Value a company**: a two-stage DCF with scenarios and sensitivity grids, residual
  income, a dividend discount model, peer multiples and a formula-driven Excel model, from
  one TOML file per company seeded from its SEC filings.
- **See what the price implies**: a reverse DCF solves for the growth, margin or cost of
  capital in the share price; a segment DCF values a company as the sum of its businesses.
- **Read an option chain**: smiles, term structures, greeks and surfaces priced with
  Black-Scholes-Merton on the Treasury curve, with a quote-quality verdict and a history
  of every fetch.
- **Analyze a corporate bond**: price and yield, duration and convexity, G-spread and
  Z-spread, rating-index comparisons and horizon returns.

![The Valuation page for the fictional ACME: the target price against the share price, value per share by model, and the assumption controls](docs/images/valuation.png)

| What the price implies | An option smile |
|---|---|
| ![The reverse DCF for ACME: the growth its share price implies, and the scenarios against the price](docs/images/implied.png) | ![The volatility smile of a synthetic ACME chain across three expiries](docs/images/options.png) |

These screenshots come from `just demo`, which runs on synthetic data. See every chart in the
[gallery](https://realslimslaney.github.io/markets-workbench/gallery.html).

## Quick start

You need [Git](https://git-scm.com/downloads),
[uv](https://docs.astral.sh/uv/getting-started/installation/) and
[just](https://just.systems/man/en/packages.html), on Windows, macOS or Linux.
uv installs Python 3.13 and every dependency for you. The
[tutorial](docs/tutorials/getting-started.md) gives the install commands for each system.

```bash
git clone https://github.com/realslimslaney/markets-workbench.git
cd markets-workbench
just setup
just demo
```

`just demo` starts the workbench on synthetic data, with no keys and no network, and opens
it in your browser at the address the terminal prints, normally `http://localhost:8501`.
Press Ctrl+C in the terminal to stop it.

To work on real companies, copy `.env.example` to `.env` in the project folder
(`cp .env.example .env`, or `Copy-Item .env.example .env` in Windows PowerShell), set
`SEC_EDGAR_USER_AGENT` (and a free `FRED_API_KEY`), run `just doctor`, then `just app`. The
[tutorial](docs/tutorials/getting-started.md) walks through each step.

## Documentation

- [Get started](docs/tutorials/getting-started.md): install, the demo, then your first
  company.
- [Get API keys](docs/how-to/get-api-keys.md): SEC EDGAR, FRED, Yahoo Finance, Databento and
  Schwab, with what each costs and unlocks.
- [Use the workbench](docs/how-to/use-the-workbench.md): every page and command.
- [Configuration](docs/reference/configuration.md): environment variables, workspace files
  and commands.
- [Methodology](docs/explanation/methodology.md): the models and their conventions.

The same pages are published at
[realslimslaney.github.io/markets-workbench](https://realslimslaney.github.io/markets-workbench/).

## Data and privacy

Everything runs on your machine. Keys live in `.env`; your files live in `workspace/`; caches
live in `.data/`. All three are gitignored. Market data from Yahoo Finance, Databento and
Schwab is licensed to you for your own use: the workbench labels the source of the data it
fetches, so you can keep licensed data out of anything you share. Read those labels before
you share an export.

This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank
of St. Louis.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Anyone can open an issue; report security issues
privately as described in [SECURITY.md](SECURITY.md).

The repository ships ready-made rules and workflows for AI coding assistants.
[Install Claude Code, Codex or the Antigravity CLI](CONTRIBUTING.md#install-an-assistant)
and each picks them up on its own.

## Disclaimer

This project is for education and analysis. It is not investment advice, and nothing it
produces is a recommendation to buy or sell any security. The examples describe fictional
companies. Models are simplifications and data can be wrong or late; check anything that
matters against the original source.

## License

[MIT](LICENSE).
