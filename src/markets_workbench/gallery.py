"""The documentation gallery: every figure built from the bundled examples and demo data.

Nothing here touches the network or your workspace: the valuation, reverse-DCF, segment and
bond figures come from ``examples/workspace/``, and the option figures from the synthetic
chain of :mod:`markets_workbench.demo`. The frames that carry a ``source`` label (the option
chain and the bond's measures and scenarios) pass
:func:`markets_workbench.provenance.assert_publishable` before they are drawn; the equity
examples hold your own (``user``) assumptions and no market data.
``scripts/build_gallery.py`` writes each section to ``docs/_gallery/`` for the docs site.
"""

from __future__ import annotations

from collections.abc import Callable

import plotly.graph_objects as go

from markets_workbench import demo, provenance
from markets_workbench.equity import implied_charts
from markets_workbench.equity import implied_report as ir
from markets_workbench.equity import segments as sg
from markets_workbench.equity import segments_charts
from markets_workbench.equity import valuation_config as vc
from markets_workbench.fixed_income import bond_config as bc
from markets_workbench.fixed_income import charts as bond_charts
from markets_workbench.options import chains
from markets_workbench.options import charts as option_charts
from markets_workbench.options import synthetic

Figures = list[tuple[str, go.Figure]]


def valuation_figures() -> Figures:
    cfg = vc.load_config(demo.examples_dir() / "valuation" / "ACME.toml")
    run = vc.run(cfg)
    title = f"{cfg.company.ticker}: value per share by model against the price"
    figure = implied_charts.valuation_summary_figure(
        run.summary(), price=cfg.market.price, title=title
    )
    return [("Value per share by model", figure)]


def implied_figures() -> Figures:
    cfg = ir.load_config(demo.examples_dir() / "implied" / "acme.toml")
    return ir._figures(ir.run(cfg))


def segment_figures() -> Figures:
    cfg = sg.load_config(demo.examples_dir() / "segments" / "acme.toml")
    result = sg.segment_dcf(cfg.model)
    return [
        ("Value per share by business", segments_charts.value_figure(result.by_segment, price=cfg.model.price)),
        ("Revenue by business", segments_charts.revenue_figure(result.segment_projection)),
    ]  # fmt: skip


def option_figures() -> Figures:
    snapshot = demo.option_chain("ACME")
    provenance.assert_publishable(snapshot.frame, what="the demo option chain")
    priced = chains.enrich(snapshot, rate=synthetic.RATE)
    expiries = synthetic.expiries()
    return [
        ("Volatility smile", option_charts.smile_figure(priced.frame, expiries)),
        ("Term structure", option_charts.term_figure(chains.term_structure(priced))),
        ("Greeks", option_charts.greeks_figure(priced.frame, expiries[1])),
        ("Volatility surface", option_charts.surface_figure(priced.frame)),
    ]


def bond_figures() -> Figures:
    cfg = bc.load_config(
        demo.examples_dir() / "bonds" / "acme_2031.toml", defaults_path=bc.default_path()
    )
    result = bc.run(cfg)
    provenance.assert_publishable(result.measures_frame(), what="the example bond's measures")
    provenance.assert_publishable(result.scenarios, what="the example bond's scenarios")
    return [
        ("Price and yield", bond_charts.price_yield(result)),
        ("Horizon returns by rate and spread move", bond_charts.scenario_heatmap(result)),
    ]


#: Section slug -> (heading, builder), in page order.
SECTIONS: dict[str, tuple[str, Callable[[], Figures]]] = {
    "valuation": ("Forward valuation", valuation_figures),
    "implied": ("What the price implies", implied_figures),
    "segments": ("Sum of the parts", segment_figures),
    "options": ("Option chains", option_figures),
    "bonds": ("Corporate bonds", bond_figures),
}
