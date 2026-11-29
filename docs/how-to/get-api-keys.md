# Get API keys

Set up each data source the workbench can use, from the free defaults to the optional
upgrades.

| Source | Cost | Setting | Unlocks |
|---|---|---|---|
| SEC EDGAR | Free, no account | `SEC_EDGAR_USER_AGENT`, a contact string rather than a key | Company filings: the Start page, `just add` and valuation seeds |
| FRED | Free, with an account | `FRED_API_KEY` | Risk-free rate, Treasury curve, credit-spread indexes |
| Yahoo Finance (yfinance) | Free, no account | None | Default prices, dividends and option chains |
| Databento | \$125 of free credit for new accounts, then per use | `DATABENTO_API_KEY` | Official daily closes, OPRA option chains |
| Schwab Trader API | Free with a Schwab brokerage account | `SCHWAB_APP_KEY`, `SCHWAB_APP_SECRET` | Real-time option chains with greeks |

## Where settings go

1. Copy the template to a file named `.env` in the project folder, the one that holds
   `pyproject.toml`:

   ```bash
   cp .env.example .env            # macOS and Linux
   ```

   ```powershell
   Copy-Item .env.example .env     # Windows PowerShell
   ```

2. Edit `.env` with one `NAME=value` per line, quoting a value that contains spaces. `.env`
   is gitignored, and the workbench reads it from the project folder whichever folder you
   start a command in.
3. Run `just doctor`. It prints the project root, the folder `.env` must be in, and one row
   per key with what it unlocks. It never prints a secret, only its length.
   `just doctor --online` also makes one free call to SEC EDGAR, and to FRED and Databento
   when their keys are set.
4. Restart `just app` after each edit to `.env`: a running app keeps the values it has read.

A variable set in your shell wins over `.env`, even when it is empty, and an empty value
counts as unset. [Configuration](../reference/configuration.md) lists every variable.

## SEC EDGAR

Cost: free, with nothing to sign up for. SEC asks every automated client to identify itself
with a name and a contact email and to stay under ten requests a second
([accessing EDGAR data](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data));
the workbench sends about two a second.

1. Add a name (yours, or your app's) and a contact email to `.env`:

   ```bash
   SEC_EDGAR_USER_AGENT="Jane Smith jane@example.com"
   ```

2. Run `just doctor`. The `SEC_EDGAR_USER_AGENT` row shows `ok`; `warn` means the value has
   no email address in it. `just doctor --online` also reads SEC's ticker list and shows
   how many tickers it maps.

Without the setting, the workbench sends a generic agent and logs a warning, and SEC may
block it. EDGAR data is free for anyone to download, and the workbench labels it `edgar`, a
source it treats as shareable.

## FRED

Cost: free, with a FRED account. [FRED](https://fred.stlouisfed.org), run by the Federal
Reserve Bank of St. Louis, supplies the 10-year Treasury yield (the default risk-free rate),
the Treasury par curve that options and bonds are priced against, and the ICE BofA
option-adjusted spread indexes by rating.

1. Create a free account and sign in at
   [fredaccount.stlouisfed.org](https://fredaccount.stlouisfed.org).
2. Request an API key from your account, as the
   [API key page](https://fred.stlouisfed.org/docs/api/api_key.html) describes. The key is a
   string of 32 lowercase letters and digits.
3. Add it to `.env`:

   ```bash
   FRED_API_KEY=your32characterkey
   ```

4. Run `just doctor`: the `FRED_API_KEY` row shows `set (32 characters)`. Then run
   `just doctor --online`: the FRED row shows the latest 10-year yield and its date.

Without a key, the Start page uses a risk-free rate of 0.042 (4.2%), the Options page prices
at a flat 0.04 (4%), the rating-index comparisons are left out, and a bond file needs its
own `[curve]` table. Responses are cached for a day in `.data/fred/`.

FRED's [terms of use](https://fred.stlouisfed.org/legal/) note that some series belong to
third parties and carry copyright. The ICE BofA indexes are among them, so the workbench
labels them `fred_restricted`: keep them out of anything you share. FRED asks every
application that uses its API to carry this notice: This product uses the FRED® API but is
not endorsed or certified by the Federal Reserve Bank of St. Louis.

## Yahoo Finance

Cost: free, with no key and no account. yfinance reads Yahoo Finance's public pages and is
the default for prices and option chains; dividends always come from it. `just doctor`
always shows its row as `ok`, since there is nothing to set.

It is unofficial: Yahoo can change the pages, slow down bulk requests or break the library,
and its terms allow personal use only, so do not republish the data. The workbench pauses
0.1 seconds between bulk requests and labels the data `yfinance`. If a request fails, try
again later, or switch prices to Databento with `MW_PRICE_SOURCE=databento`.

## Databento (optional)

Cost: new accounts get \$125 of free credit for historical data, which is what the workbench
buys. The credit lasts six months and is shared by your Databento team. At the default cap of
\$0.25 a day, one copy of the workbench spends at most about \$46 in that time, so the credit
covers it unless other use on the account drains it first. Once the credit is used up or has
expired, Databento bills your card per use, and the cap still limits the workbench to \$0.25
a day. Databento's
[pricing FAQ](https://databento.com/docs/faqs/usage-pricing-and-data-credits) has the current
terms.

[Databento](https://databento.com) sells licensed market data. The workbench uses
`EQUS.SUMMARY` for official daily closes, `EQUS.MINI` for today's partial session, and
`OPRA.PILLAR` for option chains at the close of the last released session.

1. Sign up at [databento.com](https://databento.com). Signup asks for a card, which Databento
   charges only for data beyond your credit.
2. Copy a key from the portal's API Keys page, or create one there. A key is 32 characters
   and starts with `db-`.
3. Add it to `.env`, with a daily spending cap in US dollars:

   ```bash
   DATABENTO_API_KEY=db-yourkey
   MW_DATABENTO_DAILY_BUDGET=0.25
   ```

4. Run `just doctor`. The `DATABENTO_API_KEY` row shows the key's length, the daily budget
   and today's spend. `just doctor --online` adds how many datasets the key can see; that
   call is free.
5. To take daily closes from Databento instead of Yahoo, add `MW_PRICE_SOURCE=databento`;
   each company you add on the Start page or with `just add` then buys its price history
   within the budget. On the Options page, choose the Databento OPRA source.

Every request is priced first with Databento's free cost endpoint, and refused if it would
take the day's spend past `MW_DATABENTO_DAILY_BUDGET` (default \$0.25). A request retried
after a Databento server error counts again, since the failed attempt may still have been
billed. The day's spend is kept in `.data/databento_spend.json`. If that file is damaged,
purchases stop with a message until you fix it or delete it; deleting it resets today's
recorded spend to \$0. That cap is a soft guard, so also set a team monthly limit under Billing
in the Databento portal. Your Databento license covers your own use: check its redistribution
terms before you share anything derived from it, and note that OPRA data needs an OPRA
agreement to be redistributed.

## Schwab Trader API (optional)

Cost: free with a Schwab brokerage account. Schwab gives account holders real-time option
chains, with Schwab's own greeks to compare against.

1. Register at [developer.schwab.com](https://developer.schwab.com) and create an app for
   the individual Trader API with its market data product.
2. Set the app's callback URL to exactly `https://127.0.0.1:8182`, with no trailing slash,
   or set `SCHWAB_CALLBACK_URL` in `.env` to exactly the URL you registered. Approval can
   take a few days; the app is ready when its status reads Ready For Use.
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
   removes the Schwab client.

   A browser opens for the Schwab sign-in, which writes `.data/schwab/token.json`; on
   macOS and Linux the workbench makes it and its folder readable by you only. Your
   browser may warn about the local certificate on `127.0.0.1`; that page is the sign-in
   callback on your own machine.
5. Run `just doctor`. The Schwab row shows the token's age; `warn` means there is no token
   yet or it has expired.

The token lasts seven days. The doctor and the Options page ask for a new sign-in after six
and a half days: run `just schwab-login` again then. Schwab's terms allow personal,
non-commercial use only.

## Keep keys safe

- Keys belong in `.env` only. Never paste them into a workspace file, an issue or a commit.
- `.env`, `.data/` and `workspace/` are gitignored; keep it that way.
- If a key leaks, revoke it on the provider's site and create a new one.
