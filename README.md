# Market Risk Analytics (`mra`)

**Motivation:** I consider myself a bit too financially risk-averse sometimes, so I wanted to build a portfolio risk analytics application to give me some peace of mind.

Enter what you hold, and see how much it could lose, which holdings the risk comes from, and how volatile it's likely to be over the next month. It runs entirely on your own machine.

![The app analyzing a sample portfolio of SPY, QQQ, TLT and GLD](docs/images/app.png)

**Bring your own key:** the project does not ship data, enter your own API key to pull your portfolio data.

## Quick start

With [Docker](https://docs.docker.com/get-started/get-docker/), there is nothing else to install:

```bash
git clone https://github.com/ejo6/Market-Risk-Analytics.git
cd Market-Risk-Analytics
docker compose up --build
```

Open http://localhost:8000. Your prices, models and API key are kept in a Docker volume: `docker compose down` keeps them, `docker compose down -v` deletes them.

To run it without Docker, see [Development](#development).

## How to use

1. **Save your Tiingo API key.** You only do this once.
2. **Enter your portfolio** as weights (%) or dollar amounts. If the weights add up to less than 100%, the rest is treated as cash.
3. **Run the analysis.** It downloads the prices it needs, then shows the report. The default models are a good place to start.
4. **Train the forecast models** when the page offers to. The rest of the report works without them.

Your last analysis is there when you come back. Edit the portfolio and run it again to compare.

## How to read the results

The examples are from the screenshot: a $10,000 portfolio of 45% SPY, 25% TLT, 15% QQQ and 15% GLD.

| Result | Example | What it tells you |
|---|---|---|
| **Bad day** (99% VaR) | 1.99% | On 99 days out of 100, expect to lose less than this ($199). It is not the most you can lose. |
| **Average very bad day** (ES) | 2.75% | The average loss on that 1 day in 100. |
| **Yearly swing** (volatility) | 12.0% | The usual size of a year's move, up or down. |
| **Worst fall** (max drawdown) | 32.6% | The largest drop from a peak. Ask yourself if you could sit through it without selling. |
| **Share of risk** | SPY 63% | A share well above the holding's weight means it drives your risk. A negative share means it lowers the total. |
| **Correlation** | SPY and TLT −0.29 | Near 1, two holdings move together and diversify little. Near or below 0, they help offset each other. |
| **Volatility forecast** | 11.8% next month | Compare it with the yearly swing: higher means rougher than usual, lower means calmer. |

**Keep in mind:**

- Results come from past prices, as if you had held these weights throughout. The future can be worse than anything in the history.
- If a holding started trading later than the others, its earlier returns are estimated from how it moves with SPY. The report says how much is estimated.
- Holdings tend to fall together in a crisis, so diversification can help less than the numbers suggest.
- The forecast is about the size of moves, not their direction. None of this is financial advice.

## How it works

**Risk report.** Your weights $w$ are applied to each day's past returns to get the portfolio's daily returns $r_t$ and its value over time $V_t$. The covariance matrix $\Sigma$ describes how much each holding moves, and how they move together.

| Figure | Formula |
|---|---|
| Volatility (yearly) | $\sigma_p = \sqrt{w^\top \Sigma w} \times \sqrt{252}$ |
| Share of risk | $w_i (\Sigma w)_i / (w^\top \Sigma w)$ |
| VaR (99%) | the loss exceeded on only 1% of days |
| ES | the average loss on those 1% of days |
| Max drawdown | the largest value of $1 - V_t / \text{(highest value so far)}$ |

By default, $\Sigma$ uses Ledoit-Wolf shrinkage, which tones down flukes in the data, and VaR and ES are read directly from past returns. The page offers alternatives for both.

**Volatility forecast.** Returns are close to unpredictable, but volatility generally isn't: calm days tend to follow calm days, and rough days follow rough ones. Three (as of now) models compete on past data they haven't seen: EWMA (the baseline), GJR-GARCH and HAR. One replaces the model in use only if it is clearly more accurate, and no worse on the most volatile days.

HAR has consistently won so far. It predicts variance from its average over the last day, week and month, plus an extra term for days when the price fell:

$$\log \hat{v} = b_0 + b_1 \log v_{day} + b_2 \log v_{week} + b_3 \log v_{month} + b_4 \min(r_t, 0)$$

The forecasts for each holding are then combined, using recent correlations, into one for the portfolio.

More detail: [risk models](docs/analytics-core.md) and [volatility forecasting](docs/ml-vol-forecast.md).

## Development

You need Python 3.11+, CMake 3.20+, a C++20 compiler (Clang or GCC) and Node 22+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ml,api]"
(cd ui && npm install && npm run build)
mra-api                          # http://127.0.0.1:8000
```

The page saves your API key to `.env`. To set it by hand, or to change the other settings, run `cp .env.example .env` and edit it:

| Variable       | Purpose                                                             |
| -------------- | ------------------------------------------------------------------- |
| `TIINGO_KEY`   | Your Tiingo API key (with Docker, save it from the page instead)    |
| `TIINGO_TIER`  | Your Tiingo plan, for the API server's rate limits (default `free`) |
| `MRA_DATA_DIR` | Where all data is stored (default `./data`; always `/data` in Docker) |

### Tests

```bash
pytest                           # Python; rerun the pip install first if you changed C++

cmake -S . -B build -DMRA_BUILD_TESTS=ON -DMRA_BUILD_PYTHON=OFF -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
./build/mra_tests                # C++
```

### Layout

- `cpp/`, `bindings/`: C++ analytics core, and its pybind11 module (`mra._core`)
- `python/mra/`: ingestion, risk report, forecasting and the API
- `ui/`: web page (React and TypeScript)
- `tests/`: Python and C++ tests

### Branches

- `main`: stable
- `develop`: features in test, and usually the most up to date
- `data/*`, `model/*`, `feature/*`: ingestion, model training, and everything else

### Documentation

- [Data ingestion](docs/data-ingestion.md): pipeline, lake schema, and the returns views
- [Analytics core](docs/analytics-core.md): conventions, risk models, and how to add one
- [Volatility forecasting](docs/ml-vol-forecast.md): training, evaluation, and the promotion gate
- [API](docs/api.md): endpoints, layers, and background jobs
- [Web page](docs/ui.md): how `ui/` is organized and how to work on it
