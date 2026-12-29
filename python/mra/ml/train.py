"""One training run: evaluate, refit on everything, register, and let the gate pick champions.

    1. Walk-forward evaluation of every configured model: the out-of-sample evidence.
    2. Refit every model on the full panel (Fold.final): the parameters serving will run.
    3. Register each as a new version, with its metrics and a model card.
    4. Per horizon, the gate keeps the champion's model or promotes a challenger. The
       winner's new version goes live.
"""

from __future__ import annotations

import dataclasses
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from mra import _core
from mra.ml.config import ModelSpec, VolForecastConfig
from mra.ml.data import Panel
from mra.ml.evaluate import HorizonResult, evaluate
from mra.ml.gate import Decision, decide
from mra.ml.models import build_model, fit_horizons
from mra.ml.registry import Champion, ModelRegistry, VersionRef
from mra.ml.splits import Fold
from mra.snapshot import Snapshot


@dataclass(frozen=True)
class TrainingRun:
    version: str
    results: list[HorizonResult]
    decisions: list[Decision]


def train(
    config: VolForecastConfig,
    config_text: str,
    panel: Panel,
    snapshot: Snapshot,
    registry: ModelRegistry,
    now: datetime | None = None,
) -> TrainingRun:
    now = now or datetime.now(UTC)
    version = now.strftime("%Y%m%dT%H%M%SZ")

    results = evaluate(config, panel)
    for spec in config.models:
        _register(spec, version, results, config, config_text, panel, snapshot, registry, now)

    current = registry.champions()
    baseline = config.models[0].name  # before any champion exists, the baseline holds every horizon
    decisions = [
        decide(
            result,
            incumbent=current[result.horizon].ref.model if result.horizon in current else baseline,
            max_p_value=config.gate_max_p_value,
        )
        for result in results
    ]
    registry.set_champions({
        d.horizon: Champion(VersionRef(d.winner, version), d.reason, now.isoformat())
        for d in decisions
    })
    return TrainingRun(version, results, decisions)


def _register(
    spec: ModelSpec,
    version: str,
    results: list[HorizonResult],
    config: VolForecastConfig,
    config_text: str,
    panel: Panel,
    snapshot: Snapshot,
    registry: ModelRegistry,
    now: datetime,
) -> None:
    model = build_model(spec.name, spec.options)
    everything = Fold.final(panel.n_rows)
    params = fit_horizons(model, panel, everything, config.horizons)
    metrics = {r.horizon: dataclasses.asdict(r.score(spec.name)) for r in results}
    card = model_card(spec, version, config_text, panel, snapshot, now)
    registry.save_version(VersionRef(spec.name, version), params, metrics, card)


def model_card(
    spec: ModelSpec,
    version: str,
    config_text: str,
    panel: Panel,
    snapshot: Snapshot,
    now: datetime,
) -> dict[str, Any]:
    """Everything needed to rebuild this version: same data (snapshot), same recipe
    (config), same code (git commit and core version).
    """
    status = _git("status", "--porcelain")
    return {
        "model": spec.name,
        "options": spec.options,
        "version": version,
        "trained_at": now.isoformat(),
        "snapshot": {"id": snapshot.id, "as_of": snapshot.as_of.isoformat(),
                     "content_hash": snapshot.content_hash},
        "symbols": list(panel.symbols),
        "train_window": {"first": str(panel.dates[0]), "last": str(panel.dates[-1]),
                         "rows": panel.n_rows},
        "config": config_text,
        "code": {"git_commit": _git("rev-parse", "HEAD"),
                 "uncommitted_changes": None if status is None else bool(status),
                 "core_version": _core.version()},
    }


def _git(*args: str) -> str | None:
    """Output of a git command, or None outside a git checkout."""
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def format_decisions(run: TrainingRun) -> str:
    lines = [f"training run {run.version}: champions after the gate"]
    for d in run.decisions:
        outcome = f"promoted over {d.incumbent}" if d.promoted else "kept"
        lines.append(f"{d.horizon:>3}d  {d.winner}/{run.version}  {outcome}: {d.reason}")
    return "\n".join(lines)