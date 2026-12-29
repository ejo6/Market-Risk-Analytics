"""The portfolio risk report."""

import math
from datetime import UTC, date, datetime

from fastapi import APIRouter

from mra.api import schemas
from mra.api.deps import LakeDep, rejects_bad_input
from mra.ml.forecast import TRADING_DAYS
from mra.risk import ModelChoice, RiskReport, risk_report

router = APIRouter(prefix="/risk", tags=["risk"])


@router.post("/report")
def create_report(body: schemas.RiskRequest, conn: LakeDep) -> schemas.RiskResponse:
    known_at = body.known_at or datetime.now(UTC)
    with rejects_bad_input():
        report = risk_report(
            conn,
            body.weights,
            covariance=ModelChoice(body.covariance.model, body.covariance.params),
            tail_risk=ModelChoice(body.tail_risk.model, body.tail_risk.params),
            as_of=known_at,
            start=body.start,
        )
    return _to_response(report, known_at)


def _to_response(report: RiskReport, known_at: datetime) -> schemas.RiskResponse:
    dates: list[date] = report.dates.tolist()
    vol, fall = report.volatility, report.drawdown
    fell = fall.max_drawdown > 0
    return schemas.RiskResponse(
        window=schemas.Window(first=dates[0], last=dates[-1], days=len(dates),
                              dates_dropped=report.dates_dropped, known_at=known_at),
        volatility=schemas.Volatility(daily=vol, annualized=vol * math.sqrt(TRADING_DAYS)),
        assets=[
            schemas.AssetRisk(symbol=s, weight=w, daily_contribution=c, share=c / vol if vol else 0.0,
                              estimated_days=n)
            for s, w, c, n in zip(report.symbols, report.weights.tolist(),
                                  report.contributions.tolist(), report.estimated_days.tolist())
        ],
        tail_risk=schemas.TailRisk(var=report.tail.var, es=report.tail.es),
        drawdown=schemas.Drawdown(
            max=fall.max_drawdown,
            peak=dates[fall.peak] if fell and fall.peak >= 0 else None,
            trough=dates[fall.trough] if fell else None,
            longest_underwater_days=fall.longest_underwater,
        ),
        correlation=schemas.Correlation(symbols=list(report.symbols), matrix=report.correlation.tolist()),
    )
