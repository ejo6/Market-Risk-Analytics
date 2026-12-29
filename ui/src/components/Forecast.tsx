import type { Analysis, ForecastGap } from "../api/client";
import { day, horizon, list, modelName, percent } from "../format";

export function Forecast({ analysis, running, onTrain }: { analysis: Analysis; running: boolean; onTrain: () => void }) {
  const { forecast, forecast_gap: gap, report } = analysis;
  if (!forecast) return gap && <Gap gap={gap} running={running} onTrain={onTrain} />;

  const horizons = forecast.annualized_volatility;
  const held = report.assets.map((a) => a.symbol);
  return (
    <>
      <p className="note">
        Expected volatility from the champion models, per year. Your portfolio's level over the whole history is {percent(report.volatility.annualized)}.
        {forecast.data_through !== report.window.last && ` Uses prices up to ${day(forecast.data_through)}.`}
      </p>
      <table className="forecast">
        <thead>
          <tr>
            <th>Symbol</th>
            {horizons.map((h) => <th key={h.horizon_days} className="number">{horizon(h.horizon_days)}</th>)}
          </tr>
        </thead>
        <tbody>
          <tr className="total">
            <th scope="row">Portfolio</th>
            {horizons.map((h) => <td key={h.horizon_days} className="number">{percent(h.portfolio)}</td>)}
          </tr>
          {held.map((symbol) => (
            <tr key={symbol}>
              <th scope="row">{symbol}</th>
              {horizons.map((h) => <td key={h.horizon_days} className="number">{percent(h.assets[symbol]!)}</td>)}
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row">Model</th>
            {horizons.map((h) => <td key={h.horizon_days} className="number">{modelName(h.model)}</td>)}
          </tr>
        </tfoot>
      </table>
    </>
  );
}

function Gap({ gap, running, onTrain }: { gap: ForecastGap; running: boolean; onTrain: () => void }) {
  const untrained = gap.uncovered.length === 0;
  return (
    <>
      <p>
        {untrained
          ? "No forecast models have been trained yet."
          : `There's no forecast because the current models weren't trained on ${list(gap.uncovered)}.`}
      </p>
      {gap.can_train ? (
        <>
          <p className="note">
            {untrained
              ? "Training uses a set of large ETFs plus your holdings. "
              : "Retraining adds your holdings to the training data and replaces the current champion models. "}
            {gap.limited_by &&
              `${gap.limited_by} only has prices from ${day(gap.train_from)}, so every symbol would be trained from that date. `}
          </p>
          <button type="button" disabled={running} onClick={onTrain}>
            {untrained ? "Train forecast models" : "Retrain with my holdings"}
          </button>
        </>
      ) : (
        <p className="note">
          {gap.limited_by} only has prices from {day(gap.train_from)}, which is too short to train and test on.
          The rest of this report isn't affected.
        </p>
      )}
    </>
  );
}
