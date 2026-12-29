# API

A FastAPI layer over the Python package. The numerics still run in the C++ core through `mra._core`.

```bash
pip install -e ".[dev,ml,api]"
mra-api                          # http://127.0.0.1:8000, interactive docs at /docs
```

It listens on localhost only and has no login, so don't expose it. `TIINGO_KEY` can be set through the API, which saves it to `.env`, but no endpoint returns it.

If `ui/dist` exists, the same server also serves the [web page](ui.md) at `/`.

## Endpoints

All under `/api/v1`. The full request and response shapes are at `/docs`, and `/openapi.json` is the spec to generate the TypeScript client from.

| Endpoint | What it does |
|---|---|
| `GET /setup` | Whether an API key is set |
| `PUT /setup/api-key` | Check a key with Tiingo and save it to `.env` |
| `GET /health` | Core version and the latest bar date |
| `GET /symbols` | Each symbol's first and last bar |
| `GET /symbols/{symbol}/bars?start&end` | Raw bars plus total return |
| `GET /tickers?prefix=&limit=` | US stocks and ETFs on Tiingo, from its public list (cached for a week, no key needed) |
| `GET /models?family=` | Estimators and their defaults (`null` = supplied by training) |
| `POST /analysis` | Start a full analysis: fetch new prices, then the report and forecast; returns `202` and a job |
| `GET /analysis/latest` | The last finished analysis, or `null` |
| `POST /risk/report` | Volatility, contributions, VaR/ES, drawdown and correlation, all on one data window |
| `POST /volatility/forecast` | Per-asset and portfolio volatility from the live champions |
| `GET /volatility/champions` | Live version per horizon, and why |
| `GET /volatility/models` | Every registered version |
| `GET /volatility/models/{model}/{version}` | One version's metrics and card |
| `POST /jobs/ingest`, `POST /jobs/train` | Start a job; returns `202` and its id |
| `GET /jobs`, `GET /jobs/{id}` | Poll for status, result or error |

```bash
curl localhost:8000/api/v1/risk/report -H 'content-type: application/json' \
  -d '{"weights": {"SPY": 0.6, "TLT": 0.3, "GLD": 0.1}, "start": "2015-01-01"}'
```

## Layers

```
routes/      validate, call one domain function, shape the response
   |
mra.analysis, mra.risk, mra.market, mra.ml, mra.ingest      SQL, files, orchestration; no HTTP
   |
mra._core    maths
```

| File in `python/mra/api/` | Holds |
|---|---|
| `app.py` | `create_app()` and the `mra-api` command |
| `schemas.py` | Request and response bodies |
| `deps.py` | What handlers ask for: a lake connection, the registry, the provider, the job runner |
| `jobs.py` | The background job runner |
| `routes/` | One file per area |

Nothing outside `mra/api` may import it or FastAPI; `tests/python/test_api.py` checks this.

## Conventions

- **Units**: fractions, losses positive. A volatility says whether it is daily or annualized.
- **Weights** needn't sum to 1; the rest is cash earning 0. Historical figures assume daily rebalancing.
- **`known_at`** is when data was ingested (pass it to reproduce an old report). `first`, `last` and `data_through` are market dates.
- **Late listings** are filled in with estimates (see [Assets with short histories](analytics-core.md#assets-with-short-histories)), counted per asset in `estimated_days`. The API adds `SPY` for this itself and leaves it out of the results if it isn't held. The window never starts before the oldest holding, or before `SPY` when something needs estimating.
- **Forecasts** cover only the symbols the champions were trained on; holding anything else is a `422`.
- **`/analysis`** takes a portfolio as typed: percentages (up to 100, the rest is cash) or dollar amounts, long only. It skips symbols that can't have a newer bar yet, so re-running doesn't use up the rate limit. A failed run leaves the last analysis in place.
- **Errors**: `404` no such thing, `422` unusable input, `409` not possible right now (empty lake, no champion, no API key, a job already running).

## Jobs

`POST /jobs/train` with `holdings` trains on those symbols as well as the configured ones, fetching their prices first. The champions it picks replace the live ones. Training only uses dates every symbol has, so a recent listing shortens the history for all of them; `forecast_gap` in an analysis says from when, and whether enough is left.

One job runs at a time, because ingest and training write to the same data directory and ingest runs share one rate limit. A second one gets a `409`. The job list is in memory and is lost on restart, but ingest runs stay in `meta.sqlite` and models in the registry.

An ingest run ends as `ok`, `partial` (some symbols failed) or `rate_limited` (it stopped early; run it again later). Check this in the job's `result`: the job itself still says `succeeded`. Set `TIINGO_TIER` in `.env` if you have a paid plan.
