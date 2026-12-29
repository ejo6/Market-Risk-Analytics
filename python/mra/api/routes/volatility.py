"""Volatility forecasts, and the trained models behind them."""

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException

from mra.api import schemas
from mra.api.deps import LakeDep, RegistryDep, rejects_bad_input
from mra.ml.forecast import NO_CHAMPIONS, Forecast, forecast_portfolio
from mra.ml.registry import VersionRef

router = APIRouter(prefix="/volatility", tags=["volatility"])


@router.post("/forecast")
def create_forecast(
    body: schemas.ForecastRequest, conn: LakeDep, registry: RegistryDep
) -> schemas.ForecastResponse:
    if not registry.champions():
        raise HTTPException(409, NO_CHAMPIONS)
    known_at = body.known_at or datetime.now(UTC)
    with rejects_bad_input():
        forecast = forecast_portfolio(conn, registry, body.weights, known_at)
    return to_response(forecast, known_at)


def to_response(forecast: Forecast, known_at: datetime) -> schemas.ForecastResponse:
    return schemas.ForecastResponse(
        data_through=forecast.as_of.item(),
        known_at=known_at,
        annualized_volatility=[
            schemas.HorizonForecast(
                horizon_days=h, model=forecast.champions[h].model, version=forecast.champions[h].version,
                portfolio=portfolio, assets=dict(zip(forecast.symbols, assets)),
            )
            for h, portfolio, assets in zip(
                forecast.horizons,
                forecast.annualized_portfolio_vol().tolist(),
                forecast.annualized_vol().tolist(),
            )
        ],
    )


@router.get("/champions")
def list_champions(registry: RegistryDep) -> list[schemas.ChampionInfo]:
    return [
        schemas.ChampionInfo(horizon_days=h, model=c.ref.model, version=c.ref.version,
                             reason=c.reason, promoted_at=c.promoted_at)
        for h, c in registry.champions().items()
    ]


@router.get("/models")
def list_versions(registry: RegistryDep) -> list[schemas.ModelVersion]:
    """Newest first."""
    return [schemas.ModelVersion(model=r.model, version=r.version) for r in registry.versions()]


@router.get("/models/{model}/{version}")
def get_version(model: str, version: str, registry: RegistryDep) -> schemas.ModelVersionDetail:
    ref = VersionRef(model, version)
    if ref not in registry.versions():  # also keeps made-up paths off the filesystem
        raise HTTPException(404, f"no model {ref}")
    return schemas.ModelVersionDetail(model=model, version=version,
                                      metrics=registry.metrics(ref), card=registry.card(ref))
