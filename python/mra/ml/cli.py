"""mra-train: run the volatility-forecaster pipeline from a config file.

    mra-train evaluate: new snapshot of the lake as of now
    mra-train evaluate --snapshot 3f9a1c0d2b7e4a61: re-run against an existing snapshot (example)
"""

from __future__ import annotations

import argparse

import duckdb

from mra.ml.config import load_config
from mra.ml.data import load_panel
from mra.ml.evaluate import evaluate, format_report
from mra.ml.metrics import proxy_bias
from mra.paths import DataPaths
from mra.snapshot import Snapshot
from mra.views import register_views

DEFAULT_CONFIG = "configs/vol_forecast.toml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mra-train", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("evaluate", help="walk-forward evaluation of every configured model")
    run.add_argument("--config", default=DEFAULT_CONFIG)
    run.add_argument("--snapshot", help="snapshot id to reuse; default: snapshot the lake now")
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
          f"({panel.dates[0]} to {panel.dates[-1]})")

    print("\nproxy bias, mean(rv) / mean(r^2) (near 1 = rv and r^2 agree on the level):")
    for symbol, bias in zip(panel.symbols, proxy_bias(panel.rv, panel.returns)):
        print(f"  {symbol:<6}{bias:.2f}")

    print()
    print(format_report(evaluate(config, panel)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())