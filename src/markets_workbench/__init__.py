"""markets-workbench: equity valuation, option chains and corporate bonds in one workbench.

The subpackages are ``equity`` (forward valuation, reverse DCF, segment DCF and the Excel
model), ``options`` (chains, Black-Scholes-Merton prices, implied volatility and the figures),
``fixed_income`` (bond schedules, price and yield, spreads and horizon returns), ``loans``
(the amortization helpers the Excel model reuses) and ``demo`` (synthetic data, so every page
runs offline). The Streamlit app is in ``apps/workbench/`` and the command line in
:mod:`markets_workbench.cli`.
"""
