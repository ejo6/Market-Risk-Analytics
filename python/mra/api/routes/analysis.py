"""One portfolio analysis from start to finish, and the last one that was run."""

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter
from pydantic import ValidationError

from mra import analysis
from mra.api import schemas
from mra.api.deps import ProviderDep, Services, ServicesDep, rejects_bad_input
from mra.api.routes.risk import to_response as risk_response
from mra.api.routes.volatility import to_response as forecast_response
from mra.ingest.providers.base import PriceProvider
from mra.ml.config import load_config
from mra.risk import ModelChoice

log = logging.getLogger(__name__)
router = APIRouter(prefix="/analysis", tags=["analysis"])


@router.post("", status_code=202)
def start_analysis(body: schemas.AnalysisRequest, provider: ProviderDep, services: ServicesDep) -> schemas.JobInfo:
    """Fetches new prices, then builds the report and forecast. Read it from /analysis/latest."""
    with rejects_bad_input():
        weights = body.portfolio.weights()
    return services.jobs.submit("analysis", lambda: _analyze(body, weights, provider, services))


@router.get("/latest")
def latest_analysis(services: ServicesDep) -> schemas.AnalysisResponse | None:
    """null before the first analysis."""
    saved = analysis.load_latest(services.paths)
    if saved is None:
        return None
    try:
        return schemas.AnalysisResponse.model_validate(saved)
    except ValidationError:  # saved by an older version; running again replaces it
        log.warning("ignoring %s: it doesn't match the current format", services.paths.latest_analysis)
        return None


def _analyze(
    body: schemas.AnalysisRequest, weights: dict[str, float], provider: PriceProvider, services: Services
) -> dict[str, Any]:
    result = analysis.analyze(
        weights, provider, services.paths, load_config(services.train_config),
        ModelChoice(body.covariance.model, body.covariance.params),
        ModelChoice(body.tail_risk.model, body.tail_risk.params),
    )
    now = datetime.now(UTC)
    report, gap = result.report, result.gap
    response = schemas.AnalysisResponse(
        ran_at=now,
        request=body,
        value=body.portfolio.value(),
        report=risk_response(report, now),
        history=schemas.PortfolioHistory(
            dates=report.dates.tolist(),
            returns=report.returns.round(6).tolist(),
            drawdowns=report.drawdown_path().round(6).tolist(),
        ),
        forecast=forecast_response(result.forecast, now) if result.forecast else None,
        forecast_gap=schemas.ForecastGap(
            uncovered=gap.uncovered, train_from=gap.train_from,
            limited_by=gap.limited_by, can_train=gap.can_train,
        ) if gap else None,
        warnings=result.warnings,
    )
    analysis.save_latest(services.paths, response.model_dump(mode="json"))
    return {"data_through": response.report.window.last.isoformat()}
