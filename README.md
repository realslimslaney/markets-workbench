# markets-workbench

Equity valuation, option chains and corporate bonds in one local workbench: a
[Streamlit](https://streamlit.io) app and a Python package that run on free data by
default.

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

See every chart in the [gallery](https://realslimslaney.github.io/markets-workbench/gallery.html).

## Quick start

You need [Git](https://git-scm.com/downloads), [uv](https://docs.astral.sh/uv/) and
[just](https://just.systems/man/en/).

```bash
git clone https://github.com/realslimslaney/markets-workbench.git
cd markets-workbench
just setup
just demo
```

`just demo` opens the workbench on synthetic data, with no keys and no network. To work on
real companies, copy `.env.example` to `.env`, set `SEC_EDGAR_USER_AGENT` (and a free
`FRED_API_KEY`), run `just doctor`, then `just app`.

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
Schwab is licensed to you for your own use: the workbench labels where every number came
from, so you can keep licensed data out of anything you share.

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
