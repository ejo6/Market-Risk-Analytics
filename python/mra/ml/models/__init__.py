"""Volatility forecasters available to the harness, by config name."""

from __future__ import annotations

from typing import Any

from mra.ml.models.base import Params, VolModel, fit_horizons
from mra.ml.models.ewma import Ewma
from mra.ml.models.garch import GjrGarch
from mra.ml.models.har import Har

MODELS: dict[str, type] = {
    "ewma": Ewma,
    "gjr_garch": GjrGarch,
    "har": Har,
}


def build_model(name: str, options: dict[str, Any]) -> VolModel:
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}'; choose from {sorted(MODELS)}")
    return MODELS[name](**options)  # an unknown option raises TypeError, never silently ignored


__all__ = ["MODELS", "Params", "VolModel", "build_model", "fit_horizons"]