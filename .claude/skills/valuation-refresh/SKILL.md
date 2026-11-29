---
name: valuation-refresh
description: Bring the user's valuation and reverse-DCF files up to date - fetch the latest close and the 10-year Treasury yield, show a before and after table, flag files that cite an older filing than the company's latest, and after the user confirms edit only the price, its date and the risk-free rate. Use when the user asks to refresh, re-price or update their valuation files, or how stale they are. Never changes a beta, scenario, probability, growth or margin path, or thesis text.
---

# Refresh the valuation files

Move each valuation file's market inputs to the latest data and nothing else. A refresh
changes market data; every judgment in the file stays the user's. The workspace is
gitignored: never commit it or copy its files into the repository.

## Steps

1. **Find the files.** The workspace is `markets_workbench.settings.workspace_dir()`
   (`workspace/`, or the folder in `MW_WORKSPACE`). Read `valuation/*.toml` (forward
   valuations) and `implied/*.toml` (reverse DCFs) with
   `markets_workbench.equity.refresh.valuation_files(workspace)`, which gives each file's
   ticker, `[market] price` and `price_date`. Read `[wacc] risk_free` from each forward
   valuation; reverse DCFs have no `[wacc]` table. Segment files are out of scope. If
   there are no files, say so and stop. In demo mode (`MW_DEMO=1`) the workspace is a
   scratch copy of the examples: tell the user instead of editing it.
2. **Fetch the latest close** in one batched call on yfinance, which needs no key:
   `markets_workbench.read.get_latest_closes(tickers, source="yfinance")`. Pass the
   source explicitly, because `MW_PRICE_SOURCE` may otherwise route the call to
   Databento, which bills. That helper returns closes without dates, so take each
   `price_date` from the same window of
   `read.get_prices(tickers, start, end, source="yfinance")`: the date of the last
   non-null close per ticker. During a trading session the newest bar is a partial bar,
   not a close; use the previous session unless the user wants the intraday price, and
   say which you used. Report a ticker with no bar instead of guessing.
3. **Fetch the risk-free rate** when `FRED_API_KEY` is set:
   `markets_workbench.fred.get_fred_series(["DGS10"])`, its last non-null value. FRED
   quotes percent and the files store decimals, so 4.18 becomes 0.0418. Note the
   observation date: the series runs a day behind the market and is cached for 24 hours.
   Without the key, leave `risk_free` unchanged and say so.
4. **Check the filings.** For each ticker, call
   `sec_edgar.get_recent_filings(ticker, forms=refresh.REPORT_FORMS)` (it needs
   `SEC_EDGAR_USER_AGENT`) and `refresh.latest_report(filings)`. Build the status with
   `refresh.file_status(files, closes, reports)`, where `closes` holds the columns
   `ticker`, `date` and `close` from step 2, and show `refresh.lines(status)` and
   `refresh.summary(status, reports_checked=...)`, passing False when the filing lookup
   did not run. A file that does not cite the latest report keeps its filing figures:
   list it for the user. Rebasing it on the new report is separate work, done only on
   request.
5. **Show the table and ask.** One row per file: file, ticker, `price` before and after,
   `price_date` before and after, `risk_free` before and after (n/a for a reverse DCF),
   and whether the latest report is cited. Ask the user to confirm all, some or none of
   the rows. Change nothing before the answer.
6. **Edit only the confirmed fields:** `[market] price`, `[market] price_date` and, in
   forward valuations, `[wacc] risk_free`. Edit the values in place and keep the file's
   quoting, comments and layout (a date stays a quoted ISO string); do not rewrite the
   file through a TOML serializer. Never change a beta, equity risk premium, scenario,
   probability, growth or margin path, multiple, grid, share count, net debt, `as_of`,
   or any comment or thesis text. If `[company] price_source` names a different source
   from the one you used, point it out and change it only if the user asks.
7. **Verify.** Run `just valuation <TICKER>` for each forward valuation and
   `just implied <name>` for each reverse DCF that changed, and report the new headline
   values. Return the before and after table, each file skipped and why, each file whose
   latest filing is not cited, and what was not checked (no FRED key, no EDGAR user
   agent, a ticker without a close).

## Databento

Use Databento only when the user asks for it. Quote first with
`markets_workbench.databento_prices.get_cost(tickers, start, end)`, which reads metadata
and bills nothing. Set `end` to the last completed session, because the quote leaves out
the intraday tail that a later end would buy. Show the quote with the daily budget in
`MW_DATABENTO_DAILY_BUDGET`, and fetch with `read.get_prices(..., source="databento")`
only after the user agrees to that cost.
