"""Dataset snapshots: pin a model to the exact bars it was trained on.

A snapshot records which symbols were used, the `as_of` ingest time the views were read at,
and a hash of exactly the rows those views returned. The lake is append only, so the same
`as_of` always returns the same rows. The hash proves that is still true.

Snapshots are JSON files under MRA_DATA_DIR/snapshots/<id>.json, where the id is the start
of the content hash. Two snapshots of identical data therefore share one file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from mra.paths import DataPaths

# Every column of the latest bar version, in a fixed order, hashed in a fixed row order.
# The hash depends on DuckDB's float-to-text formatting, so a DuckDB upgrade can change it.
CONTENT_HASH = """
select sha256(string_agg(
           concat_ws('|', symbol, date, open, high, low, close, volume, div_cash, split_factor),
           chr(10) order by symbol, date))
from bars_asof(as_of := $as_of)
where symbol in (select unnest($symbols))
"""

SYMBOLS_PRESENT = """
select distinct symbol
from bars_asof(as_of := $as_of)
where symbol in (select unnest($symbols))
"""

ID_LENGTH = 16


@dataclass(frozen=True)
class Snapshot:
    id: str
    as_of: datetime
    symbols: tuple[str, ...]
    content_hash: str

    @classmethod
    def create(
        cls,
        conn: duckdb.DuckDBPyConnection,
        paths: DataPaths,
        symbols: list[str] | tuple[str, ...],
        as_of: datetime | None = None,
    ) -> Snapshot:
        """Freeze the lake as of now (or `as_of`) for these symbols and save the manifest.

        `conn` must have the lake views registered (mra.views.register_views).
        """
        as_of = as_of or datetime.now(UTC)
        symbols = tuple(sorted(set(symbols)))
        _require_symbols_present(conn, symbols, as_of)

        digest = content_hash(conn, symbols, as_of)
        snapshot = cls(id=digest[:ID_LENGTH], as_of=as_of, symbols=symbols, content_hash=digest)
        if not snapshot.path(paths).exists():
            snapshot.save(paths)
        return Snapshot.load(paths, snapshot.id)  # an existing identical snapshot wins

    @classmethod
    def load(cls, paths: DataPaths, snapshot_id: str) -> Snapshot:
        raw = json.loads((paths.snapshots / f"{snapshot_id}.json").read_text())
        return cls(
            id=raw["id"],
            as_of=datetime.fromisoformat(raw["as_of"]),
            symbols=tuple(raw["symbols"]),
            content_hash=raw["content_hash"],
        )

    def path(self, paths: DataPaths) -> Path:
        return paths.snapshots / f"{self.id}.json"

    def save(self, paths: DataPaths) -> None:
        manifest = {
            "id": self.id,
            "as_of": self.as_of.isoformat(),
            "symbols": list(self.symbols),
            "content_hash": self.content_hash,
        }
        final = self.path(paths)
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_suffix(".json.tmp")  # write then rename, so readers never see half a file
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(final)

    @classmethod
    def resolve(
        cls,
        conn: duckdb.DuckDBPyConnection,
        paths: DataPaths,
        symbols: list[str] | tuple[str, ...],
        snapshot_id: str | None = None,
    ) -> Snapshot:
        """The snapshot with this id, checked against the lake, or a new one as of now."""
        if snapshot_id is None:
            return cls.create(conn, paths, symbols)
        snapshot = cls.load(paths, snapshot_id)
        if not snapshot.verify(conn):
            raise ValueError(f"snapshot {snapshot.id} no longer matches the lake")
        return snapshot

    def verify(self, conn: duckdb.DuckDBPyConnection) -> bool:
        """True if the lake still returns exactly the rows this snapshot was made from."""
        return content_hash(conn, self.symbols, self.as_of) == self.content_hash


def content_hash(conn: duckdb.DuckDBPyConnection, symbols: tuple[str, ...], as_of: datetime) -> str:
    params = {"as_of": as_of, "symbols": list(symbols)}
    [(digest,)] = conn.execute(CONTENT_HASH, params).fetchall()  # fetchall closes the result
    return digest


def _require_symbols_present(conn, symbols: tuple[str, ...], as_of: datetime) -> None:
    rows = conn.execute(SYMBOLS_PRESENT, {"as_of": as_of, "symbols": list(symbols)}).fetchall()
    missing = sorted(set(symbols) - {symbol for (symbol,) in rows})
    if missing:
        raise ValueError(f"no bars for {missing} as of {as_of:%Y-%m-%d %H:%M}; run mra-ingest first")