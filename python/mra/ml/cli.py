"""mra-train: train, compare and serve volatility forecasters from a config file.

    mra-train evaluate     walk-forward report for every configured model
    mra-train train        evaluate, register new versions, let the gate pick champions
    mra-train forecast     today's forecasts from the live champions

Each command snapshots the lake as of now; pass --snapshot <id> to reuse a snapshot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from mra.ml.config import load_config
from mra.ml.data import Panel, load_panel
from mra.ml.evaluate import evaluate, format_report
from mra.ml.forecast import format_forecast, latest_forecast
from mra.ml.metrics import proxy_bias
from mra.ml.registry import ModelRegistry
from mra.ml.train import format_decisions, train
from mra.paths import DataPaths
from mra.snapshot import Snapshot
from mra.views import register_views

DEFAULT_CONFIG = "configs/vol_forecast.toml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mra-train", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("evaluate", "walk-forward evaluation of every configured model"),
        ("train", "evaluate, register new versions and run the promotion gate"),
        ("forecast", "today's volatility forecasts from the live champions"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", default=DEFAULT_CONFIG)
        command.add_argument("--snapshot", help="snapshot id to reuse; default: snapshot the lake now")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    paths = DataPaths.from_env().ensure()
    conn = duckdb.connect()
    register_views(conn, paths)

    if args.snapshot:
        snapshot = Snapshot.load(paths, args.snapshot)
        if not snapshot.verify(conn):
            parser.error(f"snapshot {snapshot.id} no longer matches the lake")
    else:
        snapshot = Snapshot.create(conn, paths, config.symbols)

    panel = load_panel(conn, snapshot, config.start)
    print(f"snapshot {snapshot.id}: {len(panel.symbols)} symbols, {panel.n_rows} dates "
          f"({panel.dates[0]} to {panel.dates[-1]})\n")

    registry = ModelRegistry(paths)
    if args.command == "evaluate":
        _print_proxy_bias(panel)
        print(format_report(evaluate(config, panel)))
    elif args.command == "train":
        run = train(config, Path(args.config).read_text(), panel, snapshot, registry)
        print(format_report(run.results))
        print()
        print(format_decisions(run))
    else:
        print(format_forecast(latest_forecast(registry, panel)))
    return 0


def _print_proxy_bias(panel: Panel) -> None:
    print("proxy bias, mean(rv) / mean(r^2) (near 1 = rv and r^2 agree on the level):")
    for symbol, bias in zip(panel.symbols, proxy_bias(panel.rv, panel.returns)):
        print(f"  {symbol:<6}{bias:.2f}")
    print()


if __name__ == "__main__":
    raise SystemExit(main())