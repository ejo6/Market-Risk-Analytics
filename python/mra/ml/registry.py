"""The model registry: fitted parameters, the evidence for them, and which version is live.

Layout under MRA_DATA_DIR/models/vol_forecast/:

    champions.json                   the live version for each horizon, and why it won
    <model>/<version>/params.json    fitted parameters per horizon: what serving runs
    <model>/<version>/metrics.json   out-of-sample scores from the run that trained it
    <model>/<version>/card.json      where it came from: snapshot, config, code version

Versions are immutable: saving over an existing one is an error. Everything is plain
JSON so the C++ API can serve from the registry without Python.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mra.ml.models.base import Params
from mra.paths import DataPaths

FAMILY = "vol_forecast"


@dataclass(frozen=True)
class VersionRef:
    model: str     # recipe name from the config, e.g. "har"
    version: str   # UTC training time, e.g. "20261206T140512Z"

    def __str__(self) -> str:
        return f"{self.model}/{self.version}"

    @classmethod
    def parse(cls, text: str) -> VersionRef:
        model, version = text.split("/")
        return cls(model, version)


@dataclass(frozen=True)
class Champion:
    ref: VersionRef
    reason: str        # the gate's decision, in words
    promoted_at: str   # ISO time of the training run that made it live


class ModelRegistry:
    def __init__(self, paths: DataPaths) -> None:
        self.root = paths.models / FAMILY

    # ---- versions ----

    def save_version(
        self,
        ref: VersionRef,
        params_by_horizon: dict[int, Params],
        metrics_by_horizon: dict[int, dict[str, Any]],
        card: dict[str, Any],
    ) -> None:
        directory = self._directory(ref)
        if directory.exists():
            raise FileExistsError(f"{ref} is already registered; versions are immutable")
        directory.mkdir(parents=True)
        # JSON object keys are strings, so horizons are stored as "1", "5", "21".
        _write_json(directory / "params.json", {str(h): p for h, p in params_by_horizon.items()})
        _write_json(directory / "metrics.json", {str(h): m for h, m in metrics_by_horizon.items()})
        _write_json(directory / "card.json", card)

    def params(self, ref: VersionRef, horizon: int) -> Params:
        by_horizon = _read_json(self._directory(ref) / "params.json")
        if str(horizon) not in by_horizon:
            raise KeyError(f"{ref} has no parameters for horizon {horizon}")
        return by_horizon[str(horizon)]

    def card(self, ref: VersionRef) -> dict[str, Any]:
        return _read_json(self._directory(ref) / "card.json")

    def metrics(self, ref: VersionRef) -> dict[int, dict[str, Any]]:
        """Out-of-sample scores per horizon (mra.ml.evaluate.Score as a dict)."""
        return {int(h): m for h, m in _read_json(self._directory(ref) / "metrics.json").items()}

    def versions(self) -> list[VersionRef]:
        """Every registered version, newest first. card.json is written last, so a version
        that is still being saved isn't listed.
        """
        refs = [VersionRef(p.parent.parent.name, p.parent.name) for p in self.root.glob("*/*/card.json")]
        return sorted(sorted(refs, key=lambda r: r.model), key=lambda r: r.version, reverse=True)

    # ---- champions ----

    def champions(self) -> dict[int, Champion]:
        """The live version per horizon. Empty before the first training run."""
        path = self.root / "champions.json"
        if not path.exists():
            return {}
        return {
            int(horizon): Champion(VersionRef.parse(entry["ref"]), entry["reason"], entry["promoted_at"])
            for horizon, entry in _read_json(path).items()
        }

    def set_champions(self, champions: dict[int, Champion]) -> None:
        entries = {
            str(horizon): {"ref": str(c.ref), "reason": c.reason, "promoted_at": c.promoted_at}
            for horizon, c in sorted(champions.items())
        }
        _write_json(self.root / "champions.json", entries)

    def _directory(self, ref: VersionRef) -> Path:
        return self.root / ref.model / ref.version


def _write_json(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")  # write then rename, so a reader never sees half a file
    tmp.write_text(json.dumps(content, indent=2) + "\n")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())