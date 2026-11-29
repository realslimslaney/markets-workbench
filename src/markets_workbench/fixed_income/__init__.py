"""Regular fixed-rate corporate bond analytics and the workbench workflow.

Quotes, accrued interest, DV01 and quote tables use amounts per 100 face, independent
of Bond.face. Bond.coupon and schedule.cash_flows use actual face-scaled cash amounts.
HorizonReturn cash components are per 100 face. Yields and rates are annual decimals.
The street yield compounds at coupon frequency, including a fractional first period.
Dates are datetime.date, settlement is the valuation date, and only later flows count.

Modules: daycount (30/360 and ACT/ACT), schedule (regular coupons and calls), bond
(price, yield and risk), curve (Treasury par/spot curves and rating OAS indices),
spreads (G/Z spreads and fixed-cash-flow curve risk), returns (horizon decomposition).
The curve fetch functions load markets_workbench.fred on demand. The math runs offline.
Output frames include source labels; ICE index data remains fred_restricted.
Workflow: credit (optional issuer context), bond_config (validated inputs and one
pure BondRun), data_inputs (explicit FRED resolution), reporting (shared Markdown,
CSV, effective TOML and ZIP), charts (workbench) and onepager (Quarto/Typst PDF).

Limits: no odd coupons, February-specific 30/360 variants, off-coupon calls, default
timing model, or option-adjusted pricing. A callable's Z-spread and fixed-cash-flow
curve risk do not model exercise; horizon returns also assume no call exercise.
Horizon end duration and convexity are baseline aged risk for the breakevens, not
risk at the shifted scenario yield. Ratios with a non-positive base are unavailable.
"""

from __future__ import annotations
