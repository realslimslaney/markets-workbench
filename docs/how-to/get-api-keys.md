# Get API keys

Set up each data source the workbench can use, from the free defaults to the optional paid
upgrades.

Every setting goes in a `.env` file in the project folder (copy `.env.example` to start).
`.env` is gitignored. After any change, run `just doctor` to see what is set and what it
unlocks, and `just doctor --online` to make one free call to each service.

| Source | Cost | Key | Unlocks |
|---|---|---|---|
| SEC EDGAR | Free | None, but set a contact string | Company filings: the Start page, valuation seeds |
| FRED | Free | `FRED_API_KEY` | Risk-free rate, Treasury curve, credit-spread indexes |
| Yahoo Finance (yfinance) | Free | None | Default prices, dividends and option chains |
| Databento | Paid, per use | `DATABENTO_API_KEY` | Official daily closes, OPRA option chains |
| Schwab Trader API | Free with a Schwab account | `SCHWAB_APP_KEY`, `SCHWAB_APP_SECRET` | Real-time option chains with greeks |

## SEC EDGAR

SEC asks every automated client to identify itself with a name and a contact email, and to
stay under ten requests a second. There is nothing to apply for.

1. Add your name and email to `.env`:

   ```bash
   SEC_EDGAR_USER_AGENT="Jane Smith jane@example.com"
   ```

2. Run `just doctor`. The `SEC_EDGAR_USER_AGENT` row shows `ok`.

Filings are public domain, so anything derived from them may be shared.

## FRED

[FRED](https://fred.stlouisfed.org), run by the Federal Reserve Bank of St. Louis, supplies
the 10-year Treasury yield (the default risk-free rate), the Treasury par curve that options
and bonds are priced against, and the ICE BofA option-adjusted spread indexes by rating.
Without a key these fall back to flat defaults.

1. Create a free account at [fred.stlouisfed.org](https://fred.stlouisfed.org).
2. Request an API key from the [API keys page](https://fred.stlouisfed.org/docs/api/api_key.html)
   of your account. It is a string of 32 lowercase letters and digits.
3. Add it to `.env`:

   ```bash
   FRED_API_KEY=your32characterkey
   ```

4. Run `just doctor --online`. The FRED row shows the latest 10-year yield.

Responses are cached for a day in `.data/fred/`. The ICE BofA indexes carry third-party
copyright: the workbench labels them `fred_restricted`, so keep them out of anything you share.

## Yahoo Finance

yfinance reads Yahoo Finance's public pages. It needs no key and is the default for prices,
dividends and option chains. It is unofficial: Yahoo can change the pages, slow down bulk
requests or break the library, and its terms allow personal use only. Do not republish
the data. If a request fails, try again later, or switch prices to Databento with
`MW_PRICE_SOURCE=databento`.

## Databento (optional, paid)

[Databento](https://databento.com) sells licensed market data by usage. The workbench uses
`EQUS.SUMMARY` for official daily closes, `EQUS.MINI` for today's partial session, and
`OPRA.PILLAR` for option chains at the close of the last released session.

1. Sign up at [databento.com](https://databento.com) and check the current pricing and any
   free credit for new accounts.
2. Copy your API key from the portal's API Keys page. It starts with `db-`.
3. Add it to `.env`, with a daily spending cap in US dollars:

   ```bash
   DATABENTO_API_KEY=db-yourkey
   MW_DATABENTO_DAILY_BUDGET=0.25
   ```

4. Run `just doctor --online`. The Databento row lists the datasets your key can see; that
   call is free.
5. To use Databento for prices everywhere, add `MW_PRICE_SOURCE=databento`. On the Options
   page, choose the Databento OPRA source.

Every request is priced first with Databento's free cost endpoint, and refused if it
would take the day's spend past `MW_DATABENTO_DAILY_BUDGET` (default \$0.25). The day's
spend is kept in `.data/databento_spend.json`. Your Databento license covers your own use;
check its redistribution terms before you share anything derived from it.

## Schwab Trader API (optional)

Schwab gives account holders real-time option chains, with Schwab's own greeks to compare
against. You need a Schwab brokerage account.

1. Register at [developer.schwab.com](https://developer.schwab.com) and create an app for
   the individual Trader API (market data).
2. Set the app's callback URL to exactly `https://127.0.0.1:8182`. Approval can take a few
   days.
3. Add the app key and secret to `.env`:

   ```bash
   SCHWAB_APP_KEY=your-app-key
   SCHWAB_APP_SECRET=your-app-secret
   ```

4. Install the extra and sign in:

   ```bash
   just setup --extra schwab
   just schwab-login
   ```

   Rerun setup with `--extra schwab` whenever you run it again: a plain `just setup`
   installs the base packages only.

   A browser opens for the Schwab sign-in, which writes `.data/schwab/token.json`. Your
   browser may warn about the local certificate on `127.0.0.1`; that page is the sign-in
   callback on your own machine.
5. Run `just doctor`. The Schwab row shows the token's age.

The token lasts seven days; run `just schwab-login` again when the doctor or the Options
page says it has expired. Schwab's terms allow personal, non-commercial use only.

## Keep keys safe

- Keys belong in `.env` only. Never paste them into a workspace file, an issue or a commit.
- `.env`, `.data/` and `workspace/` are gitignored; keep it that way.
- If a key leaks, revoke it on the provider's site and create a new one.
