# Methodology

This page explains what each model in markets-workbench computes, the conventions it follows and the rules for its data, so that any number the workbench shows can be traced to a formula and a source.

Rates are annual decimals (0.045 is 4.5 percent). Money totals are in dollars and share counts are actual counts, not millions, so values per share come out in dollars, and the pages, charts and the Excel model format money in millions and billions (\$M and \$B) on that basis. Bond prices are per 100 of face value. Year 0 is the base year from filings, and years 1 to n are the explicit forecast. A ratio over a zero or negative base is left empty, not zero, and inputs that make a model meaningless, such as terminal growth at or above the discount rate, stop the run with a message naming the field.

## Data sources

The workbench runs on free data by default, on Databento and Schwab once you add their keys, and on synthetic data in demo mode, with caches under .data/. SEC EDGAR and FRED degrade to an empty result or a stale cached copy when a request fails, while Databento and Schwab stop with a message when the budget or the sign-in blocks a request.

**SEC EDGAR.** Statement items come from the XBRL Company Facts document and the company profile from the submissions document (sec_edgar.py), requested at about two a second with the name and email in SEC_EDGAR_USER_AGENT, as the SEC's fair-access policy asks. Only 10-K and 10-Q facts and their amendments count, and the latest filing of a period wins, so restatements replace originals. Each item's XBRL tag aliases are merged period by period, the alias with the freshest data first, because companies change tags. Quarters filed only as year-to-date totals are recovered by differencing, except per-share and weighted-share items. Total debt is a combined debt tag, or else the noncurrent and current portions together, never one alone. statements.py derives margins, net debt and growth from these items, falls back to Yahoo Finance when EDGAR has nothing and labels each ticker's rows with their source.

**The Start page.** Adding a ticker runs its company facts through the screen's metric code (screen/frames.py) and writes one row of workspace/screen.csv. Trailing twelve months is the latest fiscal year plus the quarters since, less the same quarters a year earlier, and is left empty when the two sets differ in count. Net cash is cash plus short-term investments less total debt, and the operating tax rate is the effective rate on positive pretax income, capped at 35 percent, else 21 percent. The row adds the latest close, a raw beta (the least-squares slope of two years of weekly log returns on a broad US equity index fund's, with at least 52 weeks), the 10-year Treasury yield from FRED as the risk-free rate (0.042 without FRED) and an equity risk premium of 0.045.

**Yahoo Finance.** The default price source, through yfinance with no key (read.py). Closes are adjusted for splits but not dividends, matching official prints, and dividends are fetched separately, since adding them to an adjusted close would count them twice. Yahoo also supplies option chains; yfinance reads Yahoo's site, so its data is for your own analysis.

**Databento.** With MW_PRICE_SOURCE set to databento, completed sessions come from the EQUS.SUMMARY official daily bars and a session in progress from EQUS.MINI one-minute bars in regular hours (databento_prices.py). Each query is priced first with Databento's cost endpoint and refused if today's spend plus its cost would pass MW_DATABENTO_DAILY_BUDGET (\$0.25 by default); spend accrues per day in .data/databento_spend.json.

**FRED.** Treasury yields and rating-index spreads come from the FRED API with a free FRED_API_KEY, cached for 24 hours and converted from percent (fred.py, fixed_income/curve.py). Without a key the Options page uses a flat rate and a bond run needs its own [curve] table.

**Schwab and OPRA.** Option chains can also come from the Schwab Trader API (an optional extra and a weekly sign-in) or from OPRA through Databento (options/opra.py), which sells only released sessions: that chain is each standard contract's last best bid and offer in the five minutes before the last released close, bought within the same budget and cached so no session is bought twice.

**Demo mode.** MW_DEMO=1, set by the demo command, replaces every network source with fixed synthetic data (demo/): an option chain priced from a known smile, a Treasury curve, rating-index spreads, and the filings and prices of three fictional companies. The workspace is a fresh copy of examples/workspace/, and every demo frame is labeled demo.

## Provenance

Every frame that may leave your machine carries a source column, and provenance.py decides which labels may be shared. Publishable: edgar (SEC filings, public domain), fred (FRED series without third-party copyright), user (your own estimates) and demo. Restricted, with the reason each error gives: yfinance (Yahoo Finance terms), databento (redistribution depends on your plan), fred_restricted (series under third-party copyright, such as the ICE BofA indices), schwab (personal, non-commercial use) and opra (redistribution needs an OPRA agreement).

assert_publishable raises unless every row's label is publishable, and a frame without a source column fails, because unlabeled data is not presumed public; filter_publishable keeps the publishable rows, which is how statement summaries drop their Yahoo Finance fallback. A combined result keeps the strictest label: a bond output takes the first restricted label among its inputs, so any comparison with an ICE BofA index is fred_restricted, and a Start page row takes its price backend's label. Saved option chains stay local, and the valuation, reverse-DCF and segment exports are not checked, so read their price sources before sharing.

## Valuation models

equity/valuation.py holds the forward models in textbook form, after Damodaran's Investment Valuation and Koller, Goedhart and Wessels's Valuation. A per-year input takes one number or one value per year, and cash flows arrive at year end unless the mid-year convention is on.

**Cost of capital.** The [CAPM](https://www.investopedia.com/terms/c/capm.asp) cost of equity is rf + beta x ERP + size premium, on an adjusted beta of 0.67 x raw + 0.33 that pulls a regression estimate toward one. [WACC](https://www.investopedia.com/terms/w/wacc.asp) = w_e x r_e + w_d x r_d x (1 - t), with w_e = 1 - w_d; [dcf] may set its own discount rate instead.

**Two-stage FCFF DCF.** Revenue grows at each year's rate and EBIT = revenue x margin. Tax = t x (EBIT - NOL used) on positive EBIT, with NOL used = min(opening loss balance, EBIT); a loss pays no tax and adds to the balance, which never expires. FCFF = NOPAT - reinvestment, where reinvestment is either the change in revenue / sales_to_capital or capex - D&A + nwc_pct x change in revenue, exactly one per file. Year t is discounted by (1 + WACC)^t, or by (1 + WACC)^(t - 0.5) under mid-year.

The terminal year is taxed in full, with no loss shield or refund: NOPAT_N+1 = EBIT_N x (1 + g) less tax when positive. Terminal reinvestment is g x revenue_N / sales_to_capital, or in capex mode year-N net capex x (1 + g) + nwc_pct x g x revenue_N, or max(NOPAT_N+1, 0) x g / terminal_roic when terminal_roic is set. The [Gordon growth](https://www.investopedia.com/terms/g/gordongrowthmodel.asp) terminal value = FCFF_N+1 / (WACC - g), discounted from year N (N - 0.5 under mid-year); an optional exit value = exit_ev_ebitda x EBITDA_N, discounted from year N. Each method reports the input that would make the other agree, the implied exit multiple and the implied terminal growth, the latter empty when no unique root exists. Equity = EV - net debt - minority interest - preferred + non-operating assets, divided by diluted shares. A loss balance left at the horizon is reported but not valued, since a perpetuity would capitalize a one-time saving.

**Residual income.** RI_t = E_t - r x B_t-1, with clean surplus B_t = B_t-1 + E_t - D_t and D_t = payout x max(E_t, 0). Value = B_0 + PV of RI over the horizon + RI_T x omega / (1 + r - omega) discounted from year T, where persistence omega runs from 0 (residual income ends) to 1 (it holds level). The single-stage value is B_0 + (ROE - r) x B_0 / (r - g), so justified P/B = (ROE - g) / (r - g).

**Dividend discount.** Gordon: V = D_0 x (1 + g) / (r - g). Two-stage: the PV of D_0 x (1 + g_S)^t for t = 1 to n, plus D_n x (1 + g_L) / (r - g_L) discounted from year n. H-model, with growth falling linearly from g_S to g_L over n years: V = (D_0 x (1 + g_L) + D_0 x H x (g_S - g_L)) / (r - g_L), H = n / 2. Residual income and the dividend models discount at the CAPM cost of equity unless their table sets a rate.

**Peer multiples.** Peers are the other companies in workspace/screen.csv with the same sector and lens that pass its filters; on the Start page the sector is the SEC industry description. Non-positive and missing EV/EBITDA, EV/sales, P/E and P/B values are dropped, and each multiple's first quartile, median and third quartile (linear interpolation, like Excel's QUARTILE.INC) are applied to the company's own trailing metric in [multiples]; an enterprise multiple gives EV, less net debt and the other claims.

**Scenarios and the target.** A scenario table such as [scenarios.bull] overrides [dcf] fields and carries a probability; probabilities must sum to 1 within one part in a million and are never rescaled. The target = sum of probability x the scenario's FCFF Gordon value per share, and upside = target / price - 1. With [market] target_years above zero (at most 5), each scenario value grows by (1 + CAPM cost of equity)^target_years with no dividends, as a 12-month price target is quoted; the FCFF summary rows stay values today.

**Sensitivity grids.** A [[grids]] entry names two numeric [dcf] fields and their values; each cell reruns the FCFF model for the Gordon value per share, a single value on a per-year field applying to every year. Invalid combinations, such as terminal growth at or above WACC, are left empty and marked unsolved.

**Beneish M-score.** The [M-score](https://www.investopedia.com/terms/b/beneishmodel.asp) of Beneish (1999) compares two fiscal years through eight indices: DSRI, SGAI and LVGI are receivables / sales, SG&A / sales and (current liabilities + long-term debt) / total assets, each this year over last; GMI is last year's gross margin over this year's; AQI is the share of assets outside current assets and net PP&E, this year over last; SGI is sales growth; DEPI is last year's depreciation rate over this year's; and TATA = (income from continuing operations - operating cash flow) / total assets. M = -4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI - 0.172 SGAI + 4.679 TATA - 0.327 LVGI. A score above -1.78, the paper's cutoff, flags a likely manipulator, and -2.22, often quoted for the five-variable version, flags more. The normal CDF of M shown beside it ranks companies but is not a calibrated probability, because the sample oversampled manipulators.

**Paper LBO.** Entry EV = entry multiple x EBITDA_0, debt = debt_pct x EV and equity = EV + fees - debt. Each year interest = rate x beginning debt, tax = t x max(EBIT - interest, 0) and free cash flow = net income + D&A - capex, which repays debt up to the cash_sweep share; a shortfall draws cash, then debt. Exit equity = exit multiple x EBITDA_N - debt + cash, multiple of money = max(exit equity, 0) / entry equity, and IRR = MoM^(1/N) - 1, with no loss carryforward and no interest on cash.

## Valuation files

Each company's forward assumptions are one TOML file in workspace/valuation/ named for its ticker (equity/valuation_config.py). [company], [market], [wacc] and [dcf] are required; [multiples], [residual_income], [ddm], [lbo], [beneish.current] with [beneish.prior], scenario tables, [[grids]] and [merger] are optional, each model running only with its table. Unknown keys, missing required values and lists where a number belongs stop the load with a message, and [market] shares is the current count plus in-the-money dilution.

A per-year field of [dcf] or a scenario takes a number, a list with one value per year, or a shape table expanded over the horizon (equity/paths.py). With n years and f = t / (n - 1) for t = 0 to n - 1, flat repeats its start, linear is start + (end - start) x f, curve is start + (end - start) x f^k (a curvature k above 1 back-loads the move, below 1 front-loads it), and table lists the values; the final year lands exactly on the end. On the Valuation page a what-if path can be rebuilt from a shape, and a listed path is resampled to a new horizon by linear interpolation that keeps both ends.

The Start page seeds a file from the company's screen row and never replaces an existing one. Every value carries a comment naming its column or default, notes at the top list what could not be seeded, and an unseeded required value is written commented out, so the file will not load until you fill it in. Rates are rounded to four decimals.

- Market: price is the latest close; shares the current count (else the fiscal-year diluted average, with a note); net debt is total debt less cash and short-term investments; other claims start at 0.
- Cost of capital: the row's risk-free rate and equity risk premium; the raw beta, floored at 0.2 with a note, since a beta at or below zero puts the cost of equity at or below the risk-free rate; pretax cost of debt = interest expense / total debt clipped to 0.02 to 0.12, else risk-free + 0.02; tax rate = the operating rate clipped to 0 to 0.35, else 0.21; debt weight = debt / (debt + market capitalization).
- DCF: trailing revenue over five years; growth starting at the two-year revenue CAGR (else trailing growth), clipped to -0.50 to 1.00 and fading linearly to the 0.025 terminal growth by year 5, g_t = g_1 + (0.025 - g_1) x (t - 1) / 4; the fiscal-year EBIT margin, flat; capex and D&A as shares of revenue when both are filed, else sales_to_capital 2.0.
- Other models: [multiples] takes fiscal-year EBITDA, trailing net income and year-end equity; a dividend payer gets [ddm] (fiscal-year dividends per diluted share, growth 0.025) and an insurer lens [residual_income] (payout 0.4, persistence 0.6).
- Scenarios and grids: bull, base and bear at 0.25, 0.50 and 0.25, bull adding 0.02 to every year's growth and to the margin and bear subtracting it; WACC (seed plus and minus 0.01 and 0.02) by terminal growth (0.025 plus and minus 0.005 and 0.01), and EBIT margin by a flat revenue growth (each plus and minus 0.02 and 0.04).

## The Excel model

The Valuation page's Excel download writes the file and its run as live formulas (equity/excel_model.py), so changing an input recalculates the projection, values, target and grids. Formulas cache their Python values, and the file has no external links, hyperlinks or data tables. Its sheets:

- Assumptions: every file value as a named input (blue on yellow) with its comment, the cost of capital as formulas, and a scenario selector whose choice each live driver reads with INDEX and MATCH.
- Historical: the screen row the file was seeded from, with the seed ratios as formulas, or EDGAR figures by fiscal year with their XBRL tags when a statement history is supplied.
- Projected: the FCFF projection, the terminal values and the bridge to equity and per share.
- Analysis: values by model, the scenario target, the grids, peer multiples, residual income and the dividend discount model.
- Sources: run details, the sheet map, every file comment and every defined name.

Per-year drivers are named with their year (growth_y1, ebit_margin_y1, tax_y1 and so on), single values plainly (revenue_0, nol_0, sales_to_capital, wacc, g_terminal, terminal_roic, exit_multiple, mid_year, share_price, shares, net_debt, claims, cost_of_equity, wacc_capm), and results as ev_gordon, equity_gordon, value_per_share, value_per_share_exit and target_price. The dcf discount rate links to wacc_capm unless [dcf] sets its own.

Check rows hold the Python run of [dcf] beside each workbook value, and a status cell reads OK when the absolute differences sum below 0.01, else Check, so the checks pass only while the selector is dcf or a scenario without overrides. Each scenario value and grid cell is the whole FCFF model in one formula; a grid cell's formula grows with the square of the horizon, so a long horizon can pass Excel's 8,192-character limit, and the build then stops naming the cell. The workbook needs one horizon across [dcf] and the scenarios, leaves out the LBO, Beneish and merger tables, and formats money in millions, which assumes the file's totals are in dollars.

## The merger grid

With a [merger] table the file's company is the acquirer in an all-stock offer, at its own [market] price and shares, for a target whose price and shares the table gives (equity/merger.py):

- offer price = target price x (1 + premium), and exchange ratio = offer price / acquirer price;
- new shares = exchange ratio x target shares;
- combined equity = acquirer price x acquirer shares + target price x target shares + the present value of synergies;
- value per share after = combined equity / (acquirer shares + new shares), and repricing = that value / acquirer price - 1;
- value transfer = premium x target price x target shares; value per share is unchanged when synergies equal it.

An acquirer at \$100 with 10 shares buying a target at \$50 with 4 shares at a 20 percent premium issues 2.4 shares, an exchange ratio of 0.6; without synergies the \$1,200 of combined equity is worth \$96.77 a share, a repricing of -3.23 percent, and \$40 of synergies would hold it at \$100. The grid crosses every premium with every synergy value. The weighted table values the acquirer's share at (1 - p) x standalone + p x pro forma for each deal probability p and premium, where the standalone value is the file's FCFF Gordon value per share and the pro forma is at zero synergies; since the pro forma rests on market prices and the standalone value on the model, read the blend as a range, not a price. There is no cash consideration, financing or deal cost.

## Reverse DCF

The What the price implies page and the implied command run the forward model of equity/implied.py backwards, finding the value of one input at which the model's equity value equals a market value. The model is a ten-year FCFF valuation in the shape Aswath Damodaran uses for young, high-growth companies; the structure follows his approach, while the implementation, the inversion and the scenario extensions are the author's and are not reviewed or endorsed by Professor Damodaran.

**The model.** Revenue grows at high_growth for high_years, then fades linearly so the year after the horizon grows at terminal_growth: g_t = high_growth + (terminal_growth - high_growth) x (t - high_years) / (horizon - high_years + 1). The margin moves linearly to target_margin over margin_years, and the cost of capital holds through high_years, then drifts linearly to mature_cost_of_capital by the final year, with discount factors compounding each year's rate. Reinvestment = change in revenue / sales_to_capital, and taxes work as in the forward model. Terminal value = FCFF_N+1 / (terminal cost of capital - g), with FCFF_N+1 = NOPAT_N+1 - max(NOPAT_N+1, 0) x g / terminal ROIC; terminal ROIC defaults to the terminal cost of capital, at which growth adds no value. An optional shock adds growth, margin and rate deltas from shock_year on.

**Failure.** The failure branch is max(recovery x value, liquidation value), and the adjusted value = value - p x max(value - branch, 0): (1 - p) x value + p x branch above the branch, and the value unchanged otherwise, so a higher failure probability never lifts a value or makes a negative one less negative. Equity = adjusted value + cash - debt.

**Solving.** The market values are the price times [base] shares and any named equity values, and the report solves each for high_growth, target_margin and cost_of_capital. The solver evaluates 61 evenly spaced points across the input's bracket (by default 0 to 3.0 for growth, -0.5 to 0.9 for the target margin and 0.045 to 0.40 for the cost of capital), skips invalid points, bisects each sign change and returns the root nearest the current input, because equity need not be monotone: growth destroys value when margins and sales_to_capital cannot cover the cost of capital. No crossing, or a flat objective, means no solution, and the growth bracket starts at zero to avoid a meaningless root where shrinking revenue releases capital. The headline is the growth rate the price implies, with its revenue CAGR and final-year revenue.

**Grids, scenarios and weights.** [[grids]] solve one input across two others, leaving unsolved cells empty. Scenario tables override [base] inputs, and the price-implied cases join them. [weights] are scaled to sum to one and give an expected value and a discrete distribution: the mean, the population standard deviation, p10, median and p90 as lower quantiles (each one of the scenario values), and the chance of beating each market value, the weight of the scenarios strictly above it. A [regulation] table adds a one-time event with a probability and conditional branches, each run as a shock from the event year.

**Commitments.** A [commitments] table reads a CSV of the filing's commitments, checked against the stated totals and spread evenly over each row's years. With a compute ratio, the take-or-pay shortfall is committed spend above compute need (revenue x the ratio), EBIT = revenue x margin - shortfall, and conditional amounts count at conditional_weight, which between 0 and 1 gives a lower bound on the expected cost of all-or-nothing amounts. The terminal value keeps the full-use margin, and shortfalls after the horizon are deducted once. The table can instead show the schedule beside the value (in_value = false), floor reinvestment at committed capital (capital_floor), and compare equity with the payments valued as debt (discount_rate).

**Funding.** A [funding] table adds a funding and dilution plan that leaves today's equity value unchanged (equity/funding.py): operating value rolls forward at the cost of capital, V_t = V_t-1 x (1 + r_t) - FCFF_t, cash rolls with after-tax interest, and with auto_fund a year ending below minimum_cash is funded by debt for debt_share of the gap and by an offering at the fair value per share less auto_discount for the rest. An offering of R at price p adds R / p shares, so at fair value with no fee value per share is unchanged, while a discount moves value to new holders.

## Consistency checks

When a company has a forward valuation file and a reverse-DCF file (workspace/implied/, the ticker in lower case), the Valuation page lines up their shared inputs (equity/consistency.py) and flags each pair beyond its tolerance. Relative checks divide the difference by the larger absolute value, absolute checks use the plain difference, and exact checks flag any difference.

- Price, relative 0.5 percent; shares, relative 1 percent; net debt (the reverse DCF's debt less cash), relative 2 percent; base revenue, relative 1 percent.
- Operating margin in the first explicit year, absolute 0.005, and in the final year, absolute 0.02, read from the reverse DCF's convergence path.
- Sales to capital, relative 10 percent; explicit years, exact; first-year tax rate, absolute 0.005; net operating losses, relative 1 percent.
- Cost of capital (the valuation's WACC against the reverse DCF's initial rate), absolute 0.005; terminal growth, absolute 0.0025.

A check reads n/a when a file does not state the input, such as sales to capital in a capex-based valuation. Nothing edits either file: which value is right is the owner's call.

## Segment DCFs

A segment file in workspace/segments/ values a company as the sum of its businesses, after the segment workbooks Damodaran publishes (equity/segments.py). Each business has its own base and target revenue, base and target margin and sales-to-capital ratios, and the company shares one tax path, one cost of capital path and one terminal value. With n explicit years (default 10) and a switch year k (default 5):

- Revenue: catch_up reaches base + (target - base) x mid_share by year k (a third by default), year j of a stage of m years closing (j + 1) / (2m) of the gap left until the stage's last year lands on its end; late_linear holds the base through year k, then steps evenly to the target; linear steps evenly throughout; a listed revenue_path replaces the shape.
- Margin: target - (target - base) x (n - t) / n.
- Tax rate and cost of capital hold through year k, then step evenly to the marginal tax rate and the terminal cost of capital in year n; a loss carryforward shields company EBIT first.
- Reinvestment: each segment's change in revenue over sales_to_capital, or sales_to_capital_late after year k; FCFF = after-tax EBIT - reinvestment.

The terminal year grows revenue at g at final-year margins, taxes EBIT at the marginal rate and reinvests (g / terminal_roic) x after-tax EBIT, and terminal value = FCFF / (terminal cost of capital - g). Operating value = going-concern value x (1 - p + p x recovery). Unlike the other models, this terminal year taxes EBIT whatever its sign and the failure weighting applies to negative values too, so a business still losing money in the final year earns a perpetual tax credit; keep final-year margins positive. Equity = operating value - debt - minority interests + cash + IPO proceeds + non-operating assets, and with proceeds P raised at the value per share, value per share = (equity - P) / shares. By segment, each business's EBIT is taxed at the company's effective rate of the year, so a loss-making segment is credited with the tax it saves the others, and the parts sum to the operating value.

## Option chains

Every option price, implied volatility and greek is computed here from the source's quotes, whatever the source (options/chains.py, options/pricing.py); a source's own volatility and greeks are kept only for comparison. The model is [Black-Scholes](https://www.investopedia.com/terms/b/blackscholes.asp)-Merton for European options with a continuous dividend yield q: d1 = (ln(S/K) + (r - q + sigma^2 / 2) T) / (sigma sqrt(T)), d2 = d1 - sigma sqrt(T), call = S e^(-qT) N(d1) - K e^(-rT) N(d2) and put = K e^(-rT) N(-d2) - S e^(-qT) N(-d1).

**Inputs.** T runs in 365-day years from the fetch to 16:00 Eastern on the expiry date. The rate is r = 2 ln(1 + z / 2), the continuous equivalent of the semiannual spot rate z on the Treasury curve (see Corporate bonds), or a flat 0.04 without a curve. The dividend yield is the ticker's continuous yield in workspace/options.toml (zero unless set), a fixed value, or the [put-call parity](https://www.investopedia.com/terms/p/putcallparity.asp) yield q = -ln((C - P + K e^(-rT)) / S) / T at each expiry's quoted pair nearest the spot. The forward is F = S e^((r - q) T), moneyness is ln(K/F), and a call is out of the money at or above the forward, a put below it.

**Quotes and the solve.** The mid is the bid-ask midpoint when the bid is positive and the ask at or above it, and a quote whose spread is at most 50 percent of the mid is usable. Only usable quotes get an [implied volatility](https://www.investopedia.com/terms/i/iv.asp), solved by Newton steps on vega from 0.3 inside a shrinking bracket of 0.0001 to 5.0, with bisection for what does not converge. US single-stock options are American, and early exercise adds value to puts, and to calls before a dividend, which a European model reads as high volatility deep in the money; so the smile and surface use out-of-the-money contracts only, and each strike's greeks use the out-of-the-money volatility for both the call and the put.

**Greeks.** Delta per \$1 of the underlying, gamma as the change in delta per \$1, vega per volatility point (0.01), theta per calendar day (annual theta / 365) and rho per rate point (0.01).

**Per expiry.** At-the-money IV is interpolated linearly in log-moneyness at the forward between the nearest out-of-the-money contracts on each side. The 25-delta risk reversal is call IV less put IV at the out-of-the-money contracts with deltas nearest +0.25 and -0.25; negative means puts are richer. The expected move is the at-the-money straddle over spot, about 0.8 of the one-standard-deviation move IV x sqrt(days / 365) shown beside it. The headline 30-day IV interpolates linearly in total variance (sigma^2 x T) between the expiries around 30 days, flat beyond the ends.

**Quality verdict.** For strikes within 20 percent of spot: **not reliable** when under 30 percent have usable quotes or one side has under 15 percent; **use with care** when under 60 percent are usable, the median spread exceeds 25 percent of the mid, or prices come from closing trades; **reliable** otherwise. Yahoo drops most quotes overnight, so after hours, when the quotes are unusable, the page prices each contract that traded in the 30 minutes before the 16:00 Eastern close at its last trade, with time measured from the close.

**History.** Each fetch is saved once under .data/options/snapshots/ (options/history.py), the raw chain as a parquet file and a headline row in the ticker's summary. Headline rows are priced on a fixed basis, the Treasury curve (else the flat rate) and the options.toml dividend yield, so a change between rows is a market move, and a previous value is the latest earlier row from the same source and basis whose quotes were reliable or usable with care. Chain files are pruned after 30 days; headline rows are kept.

## Corporate bonds

A bond file in workspace/bonds/ holds one fixed-rate bond's terms, a quote and its sources, and the workbench and the bond command run one pure analysis on it (fixed_income/). Prices, accrued interest and DV01 are per 100 face, and only flows after settlement count. The Treasury curve and rating-index history are loaded first, from the file's [curve] table, FRED or demo data; a curve dated after settlement is refused.

**Schedule and day counts.** Coupon dates step back from maturity in whole periods, so only regular coupons are modeled and calls fall on coupon dates. Accrued interest = coupon per period x the elapsed fraction: under 30/360, days / (360 / frequency) with days = 360 x (Y2 - Y1) + 30 x (M2 - M1) + (D2 - D1), D1 capped at 30 and D2 too when D1 is 30 or 31, with no February rules; under ACT/ACT, actual days elapsed over actual days in the period.

**Price, yield and risk.** With w = 1 - elapsed fraction, dirty price = sum of CF_i / (1 + y / f)^(i + w) over flows i = 0, 1, 2 and on, and clean = dirty - accrued; the street yield is solved from the clean quote by Newton steps with a bisection fallback. [Yield to worst](https://www.investopedia.com/terms/y/yieldtoworst.asp) is the lowest of the yields to maturity and to each future call at its price, a comparison of contractual redemptions, not option pricing. With t_i = i + w, Macaulay duration = sum of t_i x PV_i / P / f years, modified duration = Macaulay / (1 + y / f), convexity = sum of t_i x (t_i + 1) x PV_i / (P x (1 + y / f)^2 x f^2), and DV01 = modified duration x dirty x 0.0001.

**Treasury curve.** Par yields are FRED's eleven constant-maturity series from one month to 30 years, each the latest on or before settlement, interpolated linearly with flat ends. The one- and three-month yields serve as zero rates; from six months to 30 years each semiannual discount factor is bootstrapped from par, DF_k = (100 - c x the sum of earlier factors) / (100 + c) with c = 100 x par / 2, and z_k = 2 x (DF_k^(-1/k) - 1). A flow at t years is discounted at (1 + (z + spread) / 2)^(-2t).

**Spreads.** The G-spread is the bond-equivalent yield to maturity less the par yield interpolated at the years to maturity. The [Z-spread](https://www.investopedia.com/terms/z/zero-volatilityspread.asp) is the constant spread over the spot curve that prices every promised flow to the dirty price, and effective duration and convexity shift the spot curve 10 basis points each way at that Z-spread. None of these model call exercise, and no option-adjusted spread is computed.

**Rating index.** The rating bucket comes from the file or from up to three agency ratings, the worse of two or the middle of three. Its benchmark is the ICE BofA option-adjusted spread index for the bucket from FRED, labeled fred_restricted, with its latest value and trailing-year high, low, median and percentile. The G-spread is over par Treasuries and the index is option-adjusted, so the comparison is indicative.

**Horizon returns.** For a horizon of whole months, the return per 100 face splits into income (coupons reinvested at the yield or a set rate over ACT/365.25 time), rolldown (the price change on an unchanged curve at the starting G-spread), the rate move, the spread move, and expected credit loss = annual default probability x years x loss given default (0.6 by default), with no call exercised. Breakevens use the aged modified duration: spread widening = starting G-spread x horizon / duration, and yield rise = (income + rolldown + credit loss) / duration. A grid of rate shifts (-200 to +200 basis points by default) and spread shifts (-50 to +200) repeats the calculation.

**Readings.** Six neutral readings use editable thresholds (fixed_income/bond_defaults.toml): the spread against the index (wide or tight beyond 25 basis points), carry and roll, duration risk (the worst scenario return against -5 percent), the issuer's credit trend, whether the spread breakeven covers the gap to the index's 12-month wide, and rating consistency, which checks the G-spread against the index and the screen's net debt / EBITDA and EBITDA / interest against the bucket's leverage ceiling (1.0x for AAA to 6.0x for B) and coverage floor (20x for AAA to 1.5x for B). These grids are indicators, not agency ratings.

## Limitations

- Every value rests on stated assumptions, and a DCF often depends mostly on its terminal value.
- Data arrives as filed or quoted: tags vary, total debt leaves out untagged leases, trailing figures stay empty when quarters do not line up, and Yahoo quotes can be delayed or missing after hours.
- The option model is European on American contracts, with a continuous dividend yield and no holiday calendar.
- Bonds are regular fixed-rate bonds only, with no option-adjusted pricing and a first-order credit loss.
- The reverse DCF returns the root nearest the file's value, so other answers may exist.
- Sources are labeled, but only some outputs are checked, so read the labels before sharing.
- This is software for learning and analysis, not investment advice; the examples are fictional.

## References

- Damodaran, A. Investment Valuation: Tools and Techniques for Determining the Value of Any Asset.
- Damodaran, A. [Damodaran Online](https://pages.stern.nyu.edu/~adamodar/), the data, spreadsheets and posts behind the young-company and segment valuations the reverse and segment DCFs follow.
- Koller, T., Goedhart, M. and Wessels, D. Valuation: Measuring and Managing the Value of Companies.
- Hull, J. C. Options, Futures, and Other Derivatives.
- Black, F. and Scholes, M. (1973). [The Pricing of Options and Corporate Liabilities](https://doi.org/10.1086/260062). Journal of Political Economy 81 (3), pages 637 to 654.
- Merton, R. C. (1973). [Theory of Rational Option Pricing](https://doi.org/10.2307/3003143). Bell Journal of Economics and Management Science 4 (1), pages 141 to 183.
- Fabozzi, F. J. Bond Markets, Analysis, and Strategies.
- Beneish, M. D. (1999). [The Detection of Earnings Manipulation](https://doi.org/10.2469/faj.v55.n5.2296). Financial Analysts Journal 55 (5), pages 24 to 36.
- U.S. Securities and Exchange Commission. [EDGAR application programming interfaces](https://www.sec.gov/edgar/sec-api-documentation).
- Federal Reserve Bank of St. Louis. [FRED API documentation](https://fred.stlouisfed.org/docs/api/fred/).
