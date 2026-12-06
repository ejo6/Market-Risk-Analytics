"""The declarative config for a volatility forecaster run (configs/vol_forecast.toml)"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    name: str # key in mra.ml.models.MODELS
    options: dict[str, Any] = field(default_factory=dict)  # constructor keyword arguments


@dataclass(frozen=True)
class VolForecastConfig:
    symbols: tuple[str, ...]
    start: date | None          # first date of the panel: None = as far back as all symbols go
    horizons: tuple[int, ...]   # forecast horizons in trading days
    min_train_days: int         # rows of history before the first out-of-sample forecast
    refit_every_days: int       # rows each fit forecasts before the next refit
    stress_quantile: float      # rows at or above this per-asset quantile of realized variance count as stress
    models: tuple[ModelSpec, ...]  # run order: the first model is the baseline the others are tested against
    gate_max_p_value: float = 0.05  # a challenger replaces the champion only if it wins with p below this

    def __post_init__(self) -> None:
        if not self.symbols:
            raise ValueError("data.symbols is empty")
        if not self.horizons or min(self.horizons) < 1:
            raise ValueError("target.horizons must be positive trading-day counts")
        if self.min_train_days <= max(self.horizons):
            raise ValueError("walk_forward.min_train_days must exceed the longest horizon")
        if self.refit_every_days < 1:
            raise ValueError("walk_forward.refit_every_days must be at least 1")
        if not 0 < self.stress_quantile < 1:
            raise ValueError("walk_forward.stress_quantile must be between 0 and 1")
        if not self.models:
            raise ValueError("no [[models]] configured")
        names = [m.name for m in self.models]
        if len(set(names)) != len(names):
            raise ValueError(f"each model may appear once in [[models]], got {names}")
        if not 0 < self.gate_max_p_value < 1:
            raise ValueError(f"gate.max_p_value must be between 0 and 1")


def load_config(path: str | Path) -> VolForecastConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    data, target, wf = raw["data"], raw["target"], raw["walk_forward"]
    models = []
    for entry in raw.get("models", []):
        options = dict(entry)
        models.append(ModelSpec(name=options.pop("name"), options=options))

    return VolForecastConfig(
        symbols=tuple(data["symbols"]),
        start=data.get("start"),
        horizons=tuple(target["horizons"]),
        min_train_days=wf["min_train_days"],
        refit_every_days=wf["refit_every_days"],
        stress_quantile=wf["stress_quantile"],
        models=tuple(models),
        gate_max_p_value=raw.get("gate", {}).get("max_p_value", 0.05)
    )