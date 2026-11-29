"""The ``markets-workbench`` command line (also ``python -m markets_workbench``).

Each subcommand is a thin wrapper over the package: it parses the arguments, calls the
library and prints the result. ``just`` recipes call these; ``markets-workbench --help``
lists them. Files are read from the workspace (``workspace/`` or ``MW_WORKSPACE``) and
outputs go to ``.data/``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from markets_workbench import settings, utils

APP = Path("apps") / "workbench" / "app.py"


def package_version() -> str:
    """The installed version, or ``unknown`` when the package is not installed."""
    try:
        return version("markets-workbench")
    except PackageNotFoundError:
        return "unknown"


def _find(folder: str, name: str, *, lower: bool) -> Path:
    """``name`` as a path, else ``<workspace>/<folder>/<name>.toml``; exits when missing."""
    supplied = Path(name)
    if supplied.suffix.lower() == ".toml" or supplied.exists():
        path = supplied
    else:
        stem = name.lower() if lower else name.upper()
        path = settings.workspace_dir() / folder / f"{stem}.toml"
    if not path.exists():
        raise SystemExit(f"No file at {name} or {path}")
    return path


def _out(args: argparse.Namespace, *parts: str) -> Path:
    return Path(args.out) if getattr(args, "out", None) else settings.data_dir().joinpath(*parts)


def cmd_app(args: argparse.Namespace) -> int:
    """Start the Streamlit workbench (blocks until you stop it with Ctrl+C).

    It serves on ``localhost`` only unless ``--address`` says otherwise: Streamlit's own
    default listens on every network interface, which puts the app on your network and makes
    a desktop firewall ask about it.
    """
    app = utils.get_project_root() / APP
    command = [sys.executable, "-m", "streamlit", "run", str(app)]
    command += ["--server.address", args.address]
    if args.headless:
        command += ["--server.headless", "true"]
    return subprocess.call(command, env=os.environ.copy())


def cmd_demo(args: argparse.Namespace) -> int:
    """Copy the examples to a scratch workspace and start the workbench on synthetic data."""
    from markets_workbench import demo

    os.environ[settings.DEMO_ENV] = "1"
    workspace = demo.prepare_workspace()
    print(f"Demo mode: synthetic data, workspace {workspace}")
    return cmd_app(args)


def cmd_doctor(args: argparse.Namespace) -> int:
    from markets_workbench import doctor

    lines, code = doctor.report(online=args.online)
    print("\n".join(lines))
    return code


def cmd_add(args: argparse.Namespace) -> int:
    """Add a company by ticker, as the Start page does: one row of ``screen.csv`` from its
    SEC filings, latest close, beta and the risk-free rate, then its valuation file."""
    from markets_workbench import sec_edgar
    from markets_workbench.chart_theme import money
    from markets_workbench.equity import start

    try:
        row = start.add_company(args.ticker)
    except (start.StartError, sec_edgar.EdgarUnavailable) as exc:
        raise SystemExit(str(exc)) from exc
    numbers = start.key_numbers(row)

    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.1%}"

    beta = "n/a" if numbers["beta"] is None else f"{numbers['beta']:.2f}"
    price = "n/a" if numbers["price"] is None else f"${numbers['price']:,.2f}"
    print(f"Added {row['company_name']} ({row['ticker']}) to {start.screen_path()}")
    print(
        f"  Price {price}, market cap {money(numbers['market_cap'])}, "
        f"revenue TTM {money(numbers['revenue_ttm'])}, EBIT margin {pct(numbers['ebit_margin'])}, "
        f"beta {beta}, risk-free {pct(numbers['risk_free'])} (source: {row['source']})"
    )
    missing = start.missing_inputs(row)
    if missing:
        print(f"  Not found: {', '.join(missing)}. The valuation file leaves these for you.")
    if args.no_file:
        return 0
    try:
        path, notes = start.write_valuation_file(row, overwrite=args.overwrite)
    except FileExistsError:
        target = start.valuation_dir() / f"{row['ticker']}.toml"
        print(f"{target} already exists and was left unchanged (--overwrite replaces it).")
        return 0
    print(f"Wrote {path}. Check each value against the filings, then run it:")
    print(f"  just valuation {row['ticker']}")
    for note in notes:
        print(f"  Note: {note}")
    return 0


def _scaffold_valuation(ticker: str, *, overwrite: bool) -> int:
    """Seed ``valuation/<TICKER>.toml`` from the company's saved row of ``screen.csv``, with
    no network call: the Valuation page's "Scaffold from the screen" button, from a terminal."""
    import polars as pl

    from markets_workbench.equity import start

    symbol = ticker.strip().upper()
    screen = start.screen_path()
    if not screen.is_file():
        raise SystemExit(f"No {screen} yet. Add the company first: just add {symbol}")
    scores = pl.read_csv(screen, infer_schema_length=None)
    rows = (
        scores.filter(pl.col("ticker").cast(pl.String).str.to_uppercase() == symbol)
        if "ticker" in scores.columns
        else scores.clear()
    )
    if rows.is_empty():
        raise SystemExit(f"{symbol} is not in {screen}. Add it first: just add {symbol}")
    try:
        path, notes = start.write_valuation_file(rows.row(0, named=True), overwrite=overwrite)
    except FileExistsError as exc:
        target = start.valuation_dir() / f"{symbol}.toml"
        raise SystemExit(f"{target} already exists; use --overwrite to replace it") from exc
    print(f"Wrote {path}. Check each value against the filings, then run: just valuation {symbol}")
    for note in notes:
        print(f"  Note: {note}")
    return 0


def cmd_schwab_login(args: argparse.Namespace) -> int:
    """Sign in to the Schwab Trader API in the browser and save the token (weekly)."""
    try:
        from markets_workbench.options import schwab
    except ImportError as exc:  # schwab-py is the optional extra
        raise SystemExit("Install the extra first: just setup --extra schwab") from exc
    try:
        path = schwab.login()
    except schwab.SchwabAuthNeeded as exc:
        raise SystemExit(str(exc)) from exc
    except ImportError as exc:
        raise SystemExit("Install the extra first: just setup --extra schwab") from exc
    print(f"Saved the Schwab token to {path}; it lasts seven days.")
    return 0


def cmd_valuation(args: argparse.Namespace) -> int:
    """Run a forward valuation file and save its tables, or seed one with ``--scaffold``."""
    import polars as pl

    from markets_workbench.equity import valuation_config as vc
    from markets_workbench.equity import valuation_live

    if args.scaffold:
        return _scaffold_valuation(args.ticker, overwrite=args.overwrite)
    path = _find("valuation", args.ticker, lower=False)
    try:
        config = vc.load_config(path)
    except ValueError as exc:
        raise SystemExit(f"{path}: {exc}") from exc
    screen = settings.workspace_dir() / "screen.csv"
    peers = (
        vc.peers_for(pl.read_csv(screen, infer_schema_length=None), config.company.ticker)
        if screen.is_file()
        else None
    )
    result = vc.run(config, peers)
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_hide_column_data_types=True):
        print(
            f"{config.company.name} ({config.company.ticker}) at ${config.market.price:,.2f}, "
            f"WACC {result.wacc.wacc:.2%}"
        )
        print(result.summary())
    for caution in valuation_live.cautions(result):
        print(f"Caution: {caution}")
    for written in vc.write_outputs(result, _out(args, "equity", "valuation", path.stem)):
        print(f"Saved {written}")
    return 0


def cmd_implied(args: argparse.Namespace) -> int:
    """Run a reverse-DCF file: what the price implies. Saves CSVs and an HTML report."""
    import tomllib

    from markets_workbench.equity import implied_report

    path = _find("implied", args.name, lower=True)

    def stop(exc: Exception, detail: str) -> SystemExit:
        return SystemExit(detail if str(path) in detail else f"{path}: {detail}")

    try:
        config = implied_report.load_config(path, price=args.price)
    except (ValueError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
        # The file's fault: KeyError is a missing table, TypeError a [base] missing an input.
        raise stop(exc, f"missing {exc}" if isinstance(exc, KeyError) else str(exc)) from exc
    try:
        result = implied_report.run(config)
    except ValueError as exc:  # inputs that cannot be solved; any other error is a bug
        raise stop(exc, str(exc)) from exc
    print("\n".join(implied_report.summary_lines(result)))
    for written in implied_report.write_report(result, _out(args, "equity", "implied")):
        print(f"Saved {written}")
    return 0


def cmd_segments(args: argparse.Namespace) -> int:
    """Run a segment DCF file: a company as the sum of its businesses."""
    from markets_workbench.equity import segments

    path = _find("segments", args.name, lower=True)
    try:
        config = segments.load_config(path)
    except ValueError as exc:
        raise SystemExit(f"{path}: {exc}") from exc
    result = segments.segment_dcf(config.model)
    print("\n".join(segments.summary_lines(config, result)))
    stem = f"{path.stem}_{config.as_of}" if config.as_of else path.stem
    for written in segments.write_outputs(config, result, _out(args, "equity", "segments"), stem):
        print(f"Saved {written}")
    return 0


def cmd_bond(args: argparse.Namespace) -> int:
    """Analyze one bond from its inputs file, or write a template with ``--scaffold``."""
    import polars as pl

    from markets_workbench.fixed_income import bond_config as bonds
    from markets_workbench.fixed_income import data_inputs as bond_data

    supplied = Path(args.name)
    path = (
        supplied
        if supplied.is_absolute() or supplied.suffix.lower() == ".toml" or supplied.exists()
        else settings.workspace_dir() / "bonds" / f"{args.name}.toml"
    )
    scores, screen_warning = (
        bond_data.issuer_scores() if not args.scaffold or args.ticker else (pl.DataFrame(), None)
    )
    if screen_warning:
        print(screen_warning)
    if args.scaffold:
        if path.exists() and not args.overwrite:
            raise SystemExit(f"{path} already exists; use --overwrite to replace it")
        row = None
        if args.ticker and not scores.is_empty() and "ticker" in scores.columns:
            matches = scores.filter(
                pl.col("ticker").cast(pl.String).str.to_uppercase() == args.ticker.upper()
            )
            row = matches.row(0, named=True) if matches.height else None
        if row is None and args.ticker:
            row = {"ticker": args.ticker.strip().upper()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(bonds.scaffold(path.stem, row), encoding="utf-8")
        print(
            f"Wrote {path}. Fill the commented inputs and [sources], then run just bond {path.stem}."
        )
        return 0
    try:
        config = bonds.load_config(path)
        if config.curve is not None and args.curve_date is not None:
            print("--curve-date ignored: the supplied file curve takes priority.")
        par, history = bond_data.resolve(
            config, use_fred=not args.no_fred, curve_date=args.curve_date
        )
        result = bonds.run(config, scores=scores, par_curve=par, oas_history=history)
        saved = bonds.write_outputs(result, _out(args, "fixed_income", path.stem))
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(bonds.render_summary(result))
    if result.issuer is None:
        print(
            "Issuer comparisons unavailable: no matching company row dated on or before settlement."
        )
    for saved_path in saved:
        print(f"Saved {saved_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="markets-workbench",
        description="Equity valuation, option chains and corporate bonds.",
    )
    parser.add_argument("--version", action="version", version=package_version())
    sub = parser.add_subparsers(dest="command", metavar="command")

    app = sub.add_parser("app", help="start the Streamlit workbench")
    app.add_argument("--headless", action="store_true", help="do not open a browser")
    app.add_argument(
        "--address",
        default="localhost",
        help="address to serve on (default localhost: this machine only)",
    )
    app.set_defaults(func=cmd_app)

    demo = sub.add_parser("demo", help="start the workbench on synthetic data (no keys)")
    demo.add_argument("--headless", action="store_true", help="do not open a browser")
    demo.add_argument(
        "--address",
        default="localhost",
        help="address to serve on (default localhost: this machine only)",
    )
    demo.set_defaults(func=cmd_demo)

    doctor = sub.add_parser("doctor", help="which keys are set and what each unlocks")
    doctor.add_argument("--online", action="store_true", help="also make one free call each")
    doctor.set_defaults(func=cmd_doctor)

    add = sub.add_parser("add", help="add a company by ticker and seed its valuation file")
    add.add_argument("ticker", help="any company that files 10-K and 10-Q reports with the SEC")
    add.add_argument("--no-file", action="store_true", help="save the row only, no valuation file")
    add.add_argument("--overwrite", action="store_true", help="replace an existing valuation file")
    add.set_defaults(func=cmd_add)

    valuation = sub.add_parser("valuation", help="run a forward valuation file")
    valuation.add_argument("ticker", help="ticker (workspace/valuation/<TICKER>.toml) or a path")
    valuation.add_argument("--out", help="output folder (default .data/equity/valuation/<TICKER>/)")
    valuation.add_argument(
        "--scaffold",
        action="store_true",
        help="seed the file from the company's row in screen.csv instead of running it",
    )
    valuation.add_argument(
        "--overwrite", action="store_true", help="with --scaffold, replace an existing file"
    )
    valuation.set_defaults(func=cmd_valuation)

    implied = sub.add_parser("implied", help="reverse DCF: what the price implies")
    implied.add_argument("name", help="name (workspace/implied/<name>.toml) or a path")
    implied.add_argument("--price", type=float, help="override the file's share price")
    implied.add_argument("--out", help="output folder (default .data/equity/implied/)")
    implied.set_defaults(func=cmd_implied)

    seg = sub.add_parser("segments", help="segment DCF: a company as the sum of its businesses")
    seg.add_argument("name", help="name (workspace/segments/<name>.toml) or a path")
    seg.add_argument("--out", help="output folder (default .data/equity/segments/)")
    seg.set_defaults(func=cmd_segments)

    bond = sub.add_parser("bond", help="analyze one corporate bond from its inputs file")
    bond.add_argument("name", help="name (workspace/bonds/<name>.toml) or a path")
    bond.add_argument("--scaffold", action="store_true", help="write an unfilled input template")
    bond.add_argument("--ticker", help="optional issuer to seed from screen.csv")
    bond.add_argument("--overwrite", action="store_true", help="allow scaffold replacement")
    bond.add_argument(
        "--curve-date",
        type=date.fromisoformat,
        default=None,
        help="date of the FRED Treasury curve for a file without [curve], YYYY-MM-DD "
        "(default the settlement date; not after it)",
    )
    bond.add_argument(
        "--no-fred", action="store_true", help="use the file curve and make no FRED requests"
    )
    bond.add_argument("--out", help="output folder (default .data/fixed_income/<NAME>/)")
    bond.set_defaults(func=cmd_bond)

    login = sub.add_parser("schwab-login", help="sign in to the Schwab Trader API (weekly)")
    login.set_defaults(func=cmd_schwab_login)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "func", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args) or 0)
