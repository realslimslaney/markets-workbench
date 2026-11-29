# Use the workbench

Value a company, test what its price implies, read an option chain and analyze a bond.

Start the app with `just app` (or `just demo` for synthetic data). Your files live in
`workspace/` (gitignored); `examples/workspace/` has a filled-in file of every kind to copy
from. Field-by-field tables are in [Configuration](../reference/configuration.md).

## Value a company

1. On **Start**, add the ticker, then select **Create valuation file**. This writes
   `workspace/valuation/<TICKER>.toml`, seeded from the company's filings and price. From a
   terminal, `just add TICKER` does both steps.
2. Edit the file. The `[dcf]` table drives the value: `revenue_growth` and `ebit_margin`
   take one number, a list of yearly values, or a shape such as
   `{ shape = "linear", start = 0.08, end = 0.03 }`. Add `[scenarios.<name>]` tables with a
   `probability` each (they must sum to 1) and `[[grids]]` for sensitivity tables.
3. Open **Valuation**. Sliders override any input for a what-if without changing the file;
   the downloads include a formula-driven Excel model of the same valuation. Keep your
   reasoning in `workspace/notes/<TICKER>.md` if you like; the page says whether one exists.
4. From a terminal, `just valuation TICKER` prints the summary and saves every table to
   `.data/equity/valuation/<TICKER>/`.

## Test what the price implies

1. Copy `examples/workspace/implied/acme.toml` to `workspace/implied/<ticker>.toml` and set
   the company's revenue, margins, cost of capital, cash, debt, shares and price.
2. Open **What the price implies**. The headline is the growth rate that makes the model's
   value equal the price; the grids solve for one input across two others, and the
   scenarios show where your cases sit against the market.
3. `just implied <ticker>` writes the tables and a self-contained HTML report to
   `.data/equity/implied/`.

## Value a company by its businesses

1. Copy `examples/workspace/segments/acme.toml` to `workspace/segments/<name>.toml` and
   give each business its revenue, target revenue, margins and reinvestment.
2. Open **Segments**, or run `just segments <name>`.

## Read an option chain

1. Open **Options** and pick a ticker. The groups come from `workspace/options.toml` (copy
   the example to start one), plus a "Your companies" group of everything you added on
   Start. Any ticker typed into the box works too.
2. Choose the source: yfinance (free, may be delayed), Schwab (real time, needs the Schwab
   setup) or Databento OPRA (last released close, paid).
3. Pick a view: the smile and term structure, the greeks, the surface and full chain, the
   liquidity table, or the history of saved fetches. Every price, implied volatility and
   greek is computed here with Black-Scholes-Merton on the Treasury curve, whatever the
   source; the quality badge says how far to trust the quotes.

Each fetch is saved once to `.data/options/snapshots/`, which is what the History view
draws.

## Analyze a bond

1. Write a template, then fill in the terms, the quote and the sources:

   ```bash
   just bond acme_2031 --scaffold
   ```

2. Open **Bond analysis**, or run `just bond acme_2031`. Without a `[curve]` table in the
   file the Treasury curve comes from FRED; add `--no-fred` to use only the file.
3. The downloads (tables, Markdown summary and a ZIP of everything) use the inputs on screen,
   including temporary overrides; the saved file is not changed.

## Refresh prices in your files

A valuation file keeps the price and risk-free rate it was written with. To update them,
change `[market] price`, `price_date` and `[wacc] risk_free` by hand, or ask an AI assistant
to run the `valuation-refresh` skill, which shows a before-and-after table and edits only
those fields once you confirm.
