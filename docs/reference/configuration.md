# Configuration

Every setting, workspace file and command, in one place.

## Environment variables

Set these in `.env` in the project folder (copy `.env.example`) or in your shell; the shell
wins. An empty value counts as unset.

| Variable | Default | Used for |
|---|---|---|
| `SEC_EDGAR_USER_AGENT` | a generic agent, with a warning | Name and email sent to SEC EDGAR with every request |
| `FRED_API_KEY` | unset: flat default rates | Treasury yields, the par curve and ICE BofA spread indexes |
| `DATABENTO_API_KEY` | unset | Databento daily closes and OPRA option chains |
| `MW_DATABENTO_DAILY_BUDGET` | `0.25` | Most Databento may charge per day, in US dollars |
| `MW_PRICE_SOURCE` | `yfinance` | Price backend: `yfinance` or `databento` |
| `SCHWAB_APP_KEY`, `SCHWAB_APP_SECRET` | unset | Schwab Trader API app credentials |
| `SCHWAB_CALLBACK_URL` | `https://127.0.0.1:8182` | Callback URL registered for the Schwab app |
| `MW_WORKSPACE` | `workspace/` | Folder of your files; a relative path is read from the project folder |
| `MW_DEMO` | unset | `1` makes every source synthetic; `just demo` sets it |
| `MW_OPTIONS_SNAPSHOT_DIR` | `.data/options/snapshots/` | Where option chain fetches are saved |
| `MW_HOME` | the folder holding `pyproject.toml` | Project folder, for an installed copy run from elsewhere |

## Folders

| Folder | In git | Holds |
|---|---|---|
| `workspace/` | No | Your files, below |
| `examples/workspace/` | Yes | One synthetic example of each file; `just demo` runs on a copy |
| `.data/` | No | Caches and outputs: `fred/`, `edgar/`, `options/snapshots/`, `schwab/token.json`, `databento_spend.json`, `equity/`, `fixed_income/`, `demo/` |

## Workspace files

Rates are annual decimals (`0.045` is 4.5%). Money totals are in dollars and shares are
actual counts, as in a company's filings (`9_800_000_000.0`, not 9,800 for \$9.8 billion);
per-share fields are in dollars. A loader that meets an unknown key stops and lists the
allowed ones.

### `valuation/<TICKER>.toml`

Forward valuation, written by **Create valuation file** on the Start page.

| Table | Fields |
|---|---|
| `[company]` | `ticker`, `name`, `lens` (`corporate`), `as_of`, `price_source` |
| `[market]` | `price`, `price_date`, `shares`, `net_debt`, `minority_interest`, `preferred`, `non_operating_assets`, `target_years` |
| `[wacc]` | `risk_free`, `equity_risk_premium`, `beta`, `pretax_cost_of_debt`, `tax_rate`, `debt_weight`, `size_premium` |
| `[dcf]` | Required: `revenue`, `revenue_growth`, `ebit_margin`, `terminal_growth`. Optional: `horizon`, `tax_rate`, `sales_to_capital`, `da_pct_revenue`, `capex_pct_revenue`, `nwc_pct_revenue`, `terminal_roic`, `exit_ev_ebitda`, `nol`, `wacc`, `mid_year` |
| `[multiples]` | The company's own trailing metrics, which the peers' multiples are applied to: `revenue` (defaults to `[dcf]` revenue), `ebitda`, `earnings`, `book_value` |
| `[scenarios.<name>]` | `probability` plus any `[dcf]` field to override; probabilities sum to 1 |
| `[[grids]]` | `name`, `rows` and `cols`, each `{ field = "...", values = [...] }` over `[dcf]` fields |
| `[residual_income]`, `[ddm]`, `[lbo]`, `[beneish.current]` with `[beneish.prior]`, `[merger]` | Optional models: residual income, dividend discount, a paper LBO, the Beneish M-score and an all-stock merger grid |

A per-year field (`revenue_growth`, `ebit_margin`, `tax_rate`, `da_pct_revenue`,
`capex_pct_revenue`, `nwc_pct_revenue`) takes a number, a list with one value per year, or
a shape: `{ shape = "flat", start = ... }`, `{ shape = "linear", start = ..., end = ... }`,
`{ shape = "curve", start = ..., end = ..., curvature = ... }` (curvature optional) or
`{ shape = "table", values = [...] }`.

### `implied/<name>.toml`

Reverse DCF: what the price implies.

| Table | Fields |
|---|---|
| `[company]` | `ticker`, `name`, `as_of`, `source` |
| `[base]` | `revenue`, `operating_margin`, `high_growth`, `high_years`, `horizon`, `target_margin`, `margin_years`, `sales_to_capital`, `tax_rate`, `nol`, `cost_of_capital`, `mature_cost_of_capital`, `terminal_growth`, `terminal_roic`, `failure_probability`, `failure_recovery`, `liquidation_value`, `cash`, `debt`, `shares`, and the `shock_*` fields for a one-year shock |
| `[market]` | `price`, `price_date`, `label`, plus `"<name>" = <equity value>` pairs to compare against |
| `[[grids]]` | `solve_for` (a `[base]` field), `rows`, `cols` |
| `[scenarios.<name>]` | `[base]` overrides plus `description` and `source` |
| `[weights]` | `<scenario> = <probability>` |
| `[commitments]`, `[funding]`, `[regulation]` | Optional: committed spending, a funding plan with offerings, a probability tree of outcomes |

### `segments/<name>.toml`

Segment DCF: the company as the sum of its businesses.

| Table | Fields |
|---|---|
| `[company]` | `ticker`, `name`, `as_of`, `label`, `source` |
| `[model]` | `years`, `switch_year`, `cost_of_capital`, `terminal_cost_of_capital`, `terminal_growth`, `terminal_roic`, `tax_rate`, `marginal_tax_rate`, `nol`, `failure_probability`, `failure_recovery`, `debt`, `cash`, `ipo_proceeds`, `minority_interests`, `non_operating_assets`, `shares`, `price` |
| `[segments.<name>]` | `revenue`, `target_revenue`, `margin`, `target_margin`, `sales_to_capital`, `sales_to_capital_late`, `shape`, `revenue_path`, `mid_share`, `label`, `description`, `source` |

### `bonds/<name>.toml`

One corporate bond; `just bond <name> --scaffold` writes a template. Prices are per 100 face.

| Table | Fields |
|---|---|
| `[bond]` | `issuer_ticker`, `issuer_name`, `description`, `cusip`, `seniority`, `rating_sp`, `rating_moodys`, `rating_fitch`, `rating_bucket`, `coupon_rate`, `maturity`, `frequency`, `day_count`, `face`, `calls` |
| `[market]` | `settlement`, `clean_price` or `yield`, `price_source`, `source`, `oas_index_bp` |
| `[curve]` | `as_of`, `source`, `par_yields` (`{ "<years>" = <yield> }`); without it the curve comes from FRED |
| `[horizon]` | `years`, `rate_shifts_bp`, `spread_shifts_bp`, `reinvestment_rate`, `annual_default_probability`, `loss_given_default` |
| `[thresholds]` | `spread_tolerance_bp`, `coverage_min`, `leverage_max`, `max_drawdown_return`, `min_breakeven_vs_12m_wide`, `min_coverage_percentile` |
| `[view]` | `direction` (`for` or `against`), `thesis`, `risks` |
| `[sources]` | `"<table>.<field>" = "<where it came from>"` |

Thresholds not set in the file come from `src/markets_workbench/fixed_income/bond_defaults.toml`.

### `options.toml`

The Options page's watch list: `default` (ticker), `[groups]` (`"<group>" = [tickers]`),
`[notes]` (`<ticker> = "<note>"`) and `[dividend_yield]` (`<ticker> = <continuous yield>`).

### `screen.csv`

One row per company added on the Start page or with `just add`: its metrics from SEC
filings, the latest close, a two-year weekly beta against SPY, the risk-free rate and equity
risk premium used, the date and the `source` of the price. **Create valuation file** seeds
from it, and a valuation's peer multiples compare against the other rows in the same sector.
The workbench writes this file; do not edit it by hand.

## Commands

Each `just` recipe runs the `markets-workbench` command line, which also works directly as
`uv run markets-workbench <command>`.

| Recipe | Does |
|---|---|
| `just setup` | Install the locked environment |
| `just demo` | Start the app on synthetic data |
| `just app [--headless] [--address A]` | Start the app on your workspace; it serves on `localhost` only unless `--address` says otherwise |
| `just doctor [--online]` | Show which keys are set; `--online` makes one free call to each service |
| `just add <TICKER> [--no-file] [--overwrite]` | Add a company to `screen.csv` from its filings and price, and seed `valuation/<TICKER>.toml` |
| `just valuation <TICKER> [--out DIR]` | Run `valuation/<TICKER>.toml` and save its tables |
| `just implied <name> [--price P] [--out DIR]` | Run `implied/<name>.toml` and write an HTML report |
| `just segments <name> [--out DIR]` | Run `segments/<name>.toml` |
| `just bond <name> [--scaffold] [--ticker T] [--overwrite] [--no-fred] [--curve-date YYYY-MM-DD] [--out DIR]` | Analyze `bonds/<name>.toml`, or write a template |
| `just schwab-login` | Sign in to Schwab in the browser and save the token (weekly; needs the `schwab` extra) |
| `just check` | Lint, format check, tests, tooling checks and the docs build |
| `just test [args]` | Run pytest |
| `just gallery` | Build the gallery figures into `docs/_gallery/` |
| `just docs` / `just docs-build` | Preview or render the documentation |
| `just agents-sync` / `just agents-check` | Regenerate or check the AI assistant files |

Outputs go to `.data/equity/` and `.data/fixed_income/<name>/` unless `--out` says otherwise.
