# Configuration

Every setting, workspace file and command, in one place.

## Environment variables

Set these in your shell or in a `.env` file. `.env` belongs in the project folder, the one
that holds `pyproject.toml`, which `just doctor` prints as `Project root`; the workbench
reads it from there whatever folder you run a command from. Start from the template with
`cp .env.example .env` on macOS and Linux, or `Copy-Item .env.example .env` in Windows
PowerShell.

- A variable set in your shell wins over `.env`, even when it is empty: an empty shell
  variable hides the `.env` line.
- An empty value counts as unset, so the default applies.
- `.env` is read when a value is first needed. Restart the app after you edit it, because a
  running app keeps the values it has already read.

| Variable | Default | Effect |
|---|---|---|
| `SEC_EDGAR_USER_AGENT` | unset: a generic agent, with a warning | Name and contact email sent to SEC EDGAR with every request. SEC may block the generic agent, and the Start page warns while it is unset |
| `FRED_API_KEY` | unset | Treasury yields, the par curve and the ICE BofA spread indexes. Unset: the Start page uses a risk-free rate of 0.042, the Options page a flat 0.04, rating-index comparisons are left out, and a bond file needs its own `[curve]` table |
| `DATABENTO_API_KEY` | unset | Databento daily closes and OPRA option chains; unset, those sources stop with a message |
| `MW_DATABENTO_DAILY_BUDGET` | `0.25` | Most Databento may charge per calendar day, in US dollars. A value that is not a number of zero or more stops every purchase with an error |
| `MW_PRICE_SOURCE` | `yfinance` | Backend for daily closes, `yfinance` or `databento`: the latest close and the two-year beta that the Start page and `just add` record |
| `SCHWAB_APP_KEY`, `SCHWAB_APP_SECRET` | unset | Schwab Trader API app credentials, for the Schwab option source and `just schwab-login` |
| `SCHWAB_CALLBACK_URL` | `https://127.0.0.1:8182` | Callback URL that `just schwab-login` uses; it must match the one registered for your Schwab app exactly |
| `MW_WORKSPACE` | `workspace` in the project folder | Folder of your files; a relative path is read from the project folder, and `~` is your home folder |
| `MW_DEMO` | unset | `1`, `true` or `yes` (any case) makes every data source synthetic. `just demo` sets it and also points `MW_WORKSPACE` and `MW_OPTIONS_SNAPSHOT_DIR` at fresh copies under `.data/demo/` |
| `MW_OPTIONS_SNAPSHOT_DIR` | `.data/options/snapshots` | Where option chain fetches are saved; a relative path is read from the project folder |
| `MW_HOME` | your clone: the nearest folder above the package that holds `pyproject.toml` or `.git`, else the nearest above the current folder, else the current folder | The project folder itself: where `.env`, `.data/` and the default `workspace/` live, and where `just app` and `just demo` look for `apps/` and `examples/`. Set it in your shell: `.env` cannot set it, since this is the folder `.env` is read from, and a line there is ignored with a warning. Leave it unset in a clone |

## Folders

| Folder | In git | Holds |
|---|---|---|
| `workspace/` | No | Your files, below; `MW_WORKSPACE` can point elsewhere |
| `examples/workspace/` | Yes | One synthetic example of each file; `just demo` runs on a copy |
| `.data/` | No | Caches and outputs: `fred/`, `edgar/`, `options/snapshots/`, `options/opra/chains/`, `schwab/token.json`, `databento_spend.json`, `equity/`, `fixed_income/`, `demo/` |

## Workspace files

| Path in the workspace | Written by | Holds |
|---|---|---|
| `valuation/<TICKER>.toml` | **Create valuation file**, `just add`, `just valuation <TICKER> --scaffold`, or you | A forward valuation; the ticker in upper case |
| `implied/<name>.toml` | You | A reverse DCF; the name in lower case |
| `segments/<name>.toml` | You | A segment DCF; the name in lower case |
| `bonds/<name>.toml` | `just bond <name> --scaffold`, or you | One corporate bond |
| `bonds/bond_defaults.toml` | You, optionally | Replaces the shipped bond defaults for that folder as a whole, so start from a copy of the shipped file |
| `options.toml` | You | The Options page's watch list |
| `screen.csv` | The Start page and `just add` | One row per company |
| `notes/<TICKER>.md` | You, optionally | Your notes; the Valuation page says whether one exists |
| `research/` | You | The CSVs a reverse DCF's `[commitments]` table reads |

Rates are annual decimals (`0.045` is 4.5%). Money totals are in dollars and shares are
actual counts, as in a company's filings (`9_800_000_000.0`, not 9,800 for \$9.8 billion);
per-share fields are in dollars. Dates are text (`"2026-11-18"`) except in bond files,
which use TOML dates (`2026-11-18`).

An unknown table or key stops the load with a message that names it, except in three places
that ignore what they do not use: `options.toml`, a segment file's `[company]`, and a
reverse-DCF file's extra tables and its `[company]` keys. An unknown `[base]` key in a
reverse-DCF file stops the load too, with the name of the nearest input.

### `valuation/<TICKER>.toml`

A forward valuation. `[company]`, `[market]`, `[wacc]` and `[dcf]` are required; each other
table adds its model.

| Table | Required | Optional (default) |
|---|---|---|
| `[company]` | `ticker`; `lens`: `corporate`, `insurance_life` or `insurance_health` | `name` (the ticker), `as_of`, `price_source` (`user`) |
| `[market]` | `price` (\$ per share); `shares` (the current count plus in-the-money dilution) | `price_date`; `net_debt` (\$, negative for net cash), `minority_interest`, `preferred`, `non_operating_assets` (\$; each 0); `target_years` (0 to 5 years; 0 values the scenarios today, 1 rolls each forward one year at the cost of equity, as a 12-month target) |
| `[wacc]` | `risk_free`, `equity_risk_premium`, `beta` (raw; the cost of equity uses 0.67 x raw + 0.33), `pretax_cost_of_debt`, `tax_rate` (0 to 1), `debt_weight` (debt / capital) | `size_premium` (0) |
| `[dcf]` | `revenue` (\$, base year), `revenue_growth`, `ebit_margin`, `terminal_growth` (below the discount rate); exactly one of `sales_to_capital` (a multiple) and `capex_pct_revenue`; `horizon` (whole years) unless a per-year field is a list, whose length sets it | `tax_rate` (0.25), `da_pct_revenue` (needed with `capex_pct_revenue` or `exit_ev_ebitda`), `nwc_pct_revenue` (with `capex_pct_revenue` only; 0), `terminal_roic`, `exit_ev_ebitda` (a multiple), `nol` (\$; 0), `wacc` (the `[wacc]` result), `mid_year` (`false`) |
| `[multiples]` | | The company's own trailing metrics in \$, which the peers' multiples are applied to: `revenue` (the `[dcf]` revenue), `ebitda`, `earnings`, `book_value`; a missing or non-positive one skips its multiple |
| `[scenarios.<name>]` | `probability`; the probabilities sum to 1 | Any `[dcf]` field, which it overrides |
| `[[grids]]` | `rows` and `cols`, each `{ field = "...", values = [...] }` on two different `[dcf]` fields other than `horizon` and `mid_year` | `name` (letters, digits, `_` and `-`; `<rows field>_by_<cols field>`) |
| `[residual_income]` | `book_value` (\$, or \$ per share with `earnings` per share too); exactly one of `roe` and `earnings`; `horizon` unless a per-year field is a list | `cost_of_equity` (the CAPM cost of equity of `[wacc]`), `payout_ratio` (0), `persistence` (0 to 1; 0) |
| `[ddm]` | `last_dividend` (\$ per share, just paid), `terminal_growth` (below the required return) | `required_return` (the CAPM cost of equity), `high_growth` and `high_years` (whole years; 0) for a first stage, `h_model` (`false`; needs both) |
| `[lbo]` | `ebitda` (\$), `entry_multiple`, `exit_multiple`, `debt_pct` (0 to below 1) | `horizon` (5 years), `ebitda_growth`, `da_pct_ebitda`, `capex_pct_ebitda`, `interest_rate`, `tax_rate` (each 0), `cash_sweep` (0 to 1; 1), `transaction_fees` (\$; 0) |
| `[beneish.current]` and `[beneish.prior]` | Both tables, each with `sales`, `cogs`, `receivables`, `current_assets`, `ppe`, `depreciation`, `total_assets`, `sga`, `current_liabilities` and `long_term_debt` (\$); the current year also `income_continuing` and `cfo` | `[beneish]` `zero_change_as_one` (`false`): an index whose numerator and base are both zero reads 1 |
| `[merger]` | `target_name`, `target_price` (\$ per share), `target_shares` (a count), `premiums` (a list, each at least -1), `probabilities` (a list, each 0 to 1) | `synergies` (a list of present values in \$; `[0.0]`), `target_price_date`, `source` |

A per-year field takes a number, a list with one value per year, or, in `[dcf]` and the
scenarios, a shape. The per-year fields are `revenue_growth`, `ebit_margin`, `tax_rate`,
`da_pct_revenue`, `capex_pct_revenue` and `nwc_pct_revenue` in `[dcf]`; `roe`, `earnings`
and `payout_ratio` in `[residual_income]`; and `ebitda_growth`, `da_pct_ebitda` and
`capex_pct_ebitda` in `[lbo]`. The shapes are `{ shape = "flat", start = ... }`,
`{ shape = "linear", start = ..., end = ... }`,
`{ shape = "curve", start = ..., end = ..., curvature = ... }` (`curvature` defaults to 1,
the linear path) and `{ shape = "table", values = [...] }` (exactly one value per year). A
shape needs `horizon` unless a list in the same table sets the number of years.

### `implied/<name>.toml`

A reverse DCF: what the price implies. Name it for the ticker in lower case
(`implied/acme.toml`): `just implied ACME` looks for that file, and the Valuation page pairs
it with `valuation/ACME.toml` for its consistency checks.

| Table | Required | Optional (default) |
|---|---|---|
| `[company]` | `ticker` | `name` (the ticker), `as_of` (a date; `[commitments]` and `[funding]` need it), `source` (`user`) |
| `[base]` | `revenue` (\$), `operating_margin`, `high_growth`, `target_margin`, `cost_of_capital` | `high_years` (5), `horizon` (10), `margin_years` (10), `sales_to_capital` (3.0), `tax_rate` (0.25), `nol` (\$; 0), `mature_cost_of_capital` (`cost_of_capital`), `terminal_growth` (0.04), `terminal_roic` (the terminal cost of capital), `failure_probability` (0), `failure_recovery` (0.5), `liquidation_value`, `cash`, `debt` (\$; each 0), `shares` (a count; without it the price gives no market value); a shift from `shock_year` on: `shock_growth_delta`, `shock_margin_delta`, `shock_cost_of_capital_delta` (each 0); and `compute_ratio`, `target_compute_ratio`, `committed_firm`, `committed_conditional`, `conditional_weight` (1) and `committed_capital`, which a `[commitments]` table sets instead |
| `[market]` | | `price` (\$ per share; with `[base] shares` it gives the market value to solve for), `price_date`, `label` (`Market cap`), and `"<name>" = <equity value in $>` pairs to solve for too |
| `[[grids]]` | `solve_for`: `high_growth`, `target_margin`, `cost_of_capital`, `sales_to_capital` or `failure_probability`; `rows` and `cols`, each `{ field = "...", values = [...] }` on two other single-number `[base]` inputs, with at least one number in `values` | |
| `[scenarios.<name>]` | | `[base]` overrides, plus `description` and `source` text. `expected value` and names that start with `implied at` are reserved |
| `[weights]` | | `<scenario> = <weight>`, scaled to sum to 1 |
| `[regulation]` | `event_year`, `probability`, and `[regulation.branches.<name>]` tables, each a `probability` plus `[base]` overrides | |
| `[commitments]` | `file` (a CSV in the workspace's `research/` folder), `compute_ratio` (0 to 1), `stated_total_usd_m` (\$ millions) | `target_compute_ratio` (0 to 1), `conditional_weight` (0 to 1; 1), `stated_conditional_usd_m`, `tolerance_usd_m` (\$ millions; 0.1% of each stated total), `in_value` (`true`), `discount_rate` (above 0 and below 1), `capital_floor` (`false`) |
| `[funding]` | `[base] shares` and a `[company] as_of` date | `minimum_cash` (\$; 0), `debt_cap` (\$; no cap), `cash_yield`, `cost_of_debt`, `debt_share`, `auto_discount`, `issue_cost` (each 0), `auto_fund` (`true`), and `[[funding.offerings]]` entries: `year` (a calendar year inside the projection) and `amount` (\$), required; `basis` (`model` or `fixed`; `model`), `discount` (`model` basis only; 0), `price` (\$ per share, `fixed` basis only), `label` |

The `[commitments]` CSV has one row per disclosed amount and exactly the columns
`year_start`, `year_end`, `category`, `flow`, `certainty`, `timing`, `amount_usd_m`
(\$ millions), `counterparty`, `source_id` and `note`; only `counterparty` and `note` may be
blank. `category` is `purchase_commitment`, `operating_lease`, `finance_lease`,
`lease_not_commenced`, `post_period_commitment` or `short_term_commitment`; `flow` is
`operating` or `capital`; `certainty` is `firm` or `conditional`; and `timing` is `filed`,
`window` or `assumed`. When `research/<TICKER>_sources.csv` exists, every `source_id` must
appear in its `source_id` column.

### `segments/<name>.toml`

A segment DCF: the company as the sum of its businesses.

| Table | Required | Optional (default) |
|---|---|---|
| `[company]` | `ticker` | `name` (the ticker), `as_of`, `label`, `source` |
| `[model]` | `cost_of_capital`, `terminal_cost_of_capital`, `terminal_growth` (below the terminal cost of capital), `terminal_roic`, `tax_rate` (through the switch year), `marginal_tax_rate` (the final year and after), `shares` (a count) | `years` (10, at least 2), `switch_year` (5, from 1 to `years` - 1), `nol` (\$; 0), `failure_probability` (0), `failure_recovery` (0.5), `debt`, `cash`, `ipo_proceeds`, `minority_interests`, `non_operating_assets` (\$; each 0), `price` (\$ per share, for the upside) |
| `[segments.<name>]`, one or more | `revenue` and `target_revenue` (\$, base and final year), `margin` and `target_margin`, `sales_to_capital` (through the switch year) | `sales_to_capital_late` (after the switch year; `sales_to_capital`), `shape` (`catch_up`, `late_linear` or `linear`; `catch_up`), `revenue_path` (\$, one value per year; replaces the shape), `mid_share` (the share of the gap a `catch_up` closes by the switch year; 1/3), `label` (the name in title case), `description`, `source` |

### `bonds/<name>.toml`

One fixed-rate corporate bond; `just bond <name> --scaffold` writes a template. Prices,
accrued interest and call prices are per 100 face.

| Table | Required | Optional (default) |
|---|---|---|
| `[bond]` | `coupon_rate`, `maturity` (a date) | `frequency` (coupons a year: 1, 2, 4 or 12; 2), `day_count` (`30/360` or `ACT/ACT`; `30/360`), `face` (100), `calls` (`[{ date = ..., price = ... }]` on coupon dates before maturity; none), `issuer_ticker` (matched against `screen.csv` for the issuer comparisons), `issuer_name`, `description` (the file name), `cusip`, `seniority`, `rating_sp`, `rating_moodys`, `rating_fitch`, `rating_bucket` (`AAA`, `AA`, `A`, `BBB`, `BB`, `B` or `CCC`; else the worse of two agency ratings or the middle of three) |
| `[market]` | `settlement` (a date); exactly one of `clean_price` (per 100) and `yield` | `price_source` (text: where the quote came from), `source` (the provenance label: `user`, `edgar`, `fred`, `demo`, `yfinance`, `databento`, `fred_restricted`, `schwab` or `opra`; `user`), `oas_index_bp` (basis points: replaces the latest rating-index spread) |
| `[curve]` | `as_of` (a date, on or before settlement) and `par_yields` (`{ "<years>" = <par yield> }`), when the table is present | `source` (`user`). Without the table the curve comes from FRED |
| `[horizon]` | | `years` (a whole number of months, in years, ending before maturity; 1.0), `rate_shifts_bp` (`[-200, -100, -50, 0, 50, 100, 200]`), `spread_shifts_bp` (`[-50, 0, 50, 100, 200]`), `reinvestment_rate` (the bond's yield), `annual_default_probability` (0), `loss_given_default` (0.6) |
| `[thresholds]` | | `spread_tolerance_bp` (25), `min_breakeven_vs_12m_wide` (a ratio; 1.0), `max_drawdown_return` (-0.05), `min_coverage_percentile` (50), `leverage_max` and `coverage_min` (net debt / EBITDA and EBITDA / interest by rating bucket: all seven buckets, in rating order) |
| `[view]` | | `direction` (`for`, `against` or blank), `thesis`, `risks` |
| `[sources]` | `"bond.coupon_rate"`, `"bond.maturity"` and `"market.clean_price"` or `"market.yield"`; also `"bond.calls"` with calls, `"bond.ratings"` with any rating, `"curve.par_yields"` with a `[curve]`, `"market.oas_index_bp"` when it is set and `"horizon.annual_default_probability"` when it is above 0 | Any other `"<table>.<field>" = "<where it came from>"` |

Horizon settings and thresholds that a file leaves out come from `bond_defaults.toml` in the
same folder when there is one, else from the shipped
`src/markets_workbench/fixed_income/bond_defaults.toml`; the defaults above are the shipped
ones.

### `options.toml`

The Options page's watch list: `default` (a ticker), `[groups]` (`"<group>" = [tickers]`;
a flat `tickers = [...]` list works instead), `[notes]` (`<ticker> = "<note>"`) and
`[dividend_yield]` (`<ticker> = <continuous yield, annual decimal>`, zero unless set).
Without the file, or with no tickers in it, the page offers SPY.

### `screen.csv`

One row per company added on the Start page or with `just add`: its metrics from SEC
filings, the latest close, a two-year weekly beta against SPY, the risk-free rate and equity
risk premium used, the date and the `source` of the price. **Create valuation file** seeds
from it, and a valuation's peer multiples compare against the other rows in the same sector.
The workbench writes this file; do not edit it by hand.

## Commands

Run every recipe from the project folder; `just` alone lists them. The recipes in the first
table run the `markets-workbench` command line, which also works as
`uv run markets-workbench <command>`, and `markets-workbench <command> --help` lists each
command's options. For `valuation`, `implied`, `segments` and `bond`, the `<TICKER>` or
`<name>` may also be the path of a TOML file.

| Recipe | Does |
|---|---|
| `just setup [--extra schwab]` | Install the locked environment (`uv sync --locked`); `--extra schwab` adds the Schwab client, and a plain run removes it |
| `just demo [--headless] [--address A]` | Copy `examples/workspace/` to `.data/demo/workspace/` and start the app on synthetic data |
| `just app [--headless] [--address A]` | Start the app on your workspace, normally at `http://localhost:8501`; `--headless` opens no browser, and the app serves on `localhost` only unless `--address` says otherwise |
| `just doctor [--online]` | Show which keys are set and what each unlocks; `--online` makes one free call to SEC EDGAR, and to FRED and Databento when their keys are set, and exits with code 1 when one fails |
| `just add <TICKER> [--no-file] [--overwrite]` | Add a company to `screen.csv` from its filings and price, and seed `valuation/<TICKER>.toml`; `--no-file` saves the row only, and `--overwrite` replaces an existing file |
| `just valuation <TICKER> [--out DIR] [--scaffold] [--overwrite]` | Run `valuation/<TICKER>.toml` and save its tables; `--scaffold` instead seeds the file from the company's row of `screen.csv`, with no network call, and `--overwrite` lets it replace a file |
| `just implied <name> [--price P] [--out DIR]` | Run `implied/<name>.toml` and save its tables and an HTML report; `--price` replaces the file's share price (\$) |
| `just segments <name> [--out DIR]` | Run `segments/<name>.toml` and save its tables |
| `just bond <name> [--scaffold] [--ticker T] [--overwrite] [--no-fred] [--curve-date YYYY-MM-DD] [--out DIR]` | Analyze `bonds/<name>.toml` and save its tables, or with `--scaffold` write a template (`--ticker` names the issuer from `screen.csv`, and `--overwrite` replaces a file); `--no-fred` makes no FRED requests, and `--curve-date` dates the FRED curve of a file without `[curve]` |
| `just schwab-login` | Sign in to Schwab in the browser and save the token (weekly; installs the `schwab` extra) |

Outputs go to `.data/equity/valuation/<TICKER>/`, `.data/equity/implied/`,
`.data/equity/segments/` and `.data/fixed_income/<name>/` in the project folder, not the
workspace, unless `--out` names another folder.

| Recipe | Does, for contributors |
|---|---|
| `just lint` / `just fmt` / `just fmt-check` | Ruff lint, format, or check the formatting |
| `just test [args]` | Run pytest, passing any arguments |
| `just tooling-test` | Run the repository tooling tests |
| `just docs-check` | Check local links, configuration and the AI assistant files |
| `just gallery` | Build the gallery figures into `docs/_gallery/` |
| `just docs` / `just docs-build` | Build the gallery, then preview or render the documentation (needs Quarto) |
| `just check` | `lint`, `fmt-check`, `test`, `tooling-test`, `docs-check` and `docs-build` |
| `just build` | Build the wheel and source distribution |
| `just agents-sync` / `just agents-check` | Regenerate or check the AI assistant files |
