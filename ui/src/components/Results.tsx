import { sentence, type Analysis } from "../api/client";
import { Drawdown } from "../charts/Drawdown";
import { Returns } from "../charts/Returns";
import { day, dollars, list, moment, percent } from "../format";
import { Correlations } from "./Correlations";
import { Forecast } from "./Forecast";
import { RiskByHolding } from "./RiskByHolding";

interface Props {
  analysis: Analysis;
  changed: boolean; // the portfolio was edited since
  running: boolean;
  onTrain: () => void;
}

export function Results({ analysis, changed, running, onTrain }: Props) {
  const { report, history, value } = analysis;
  const { window, tail_risk: tail, drawdown, volatility } = report;
  const estimated = report.assets.filter((a) => a.estimated_days > 0);

  const figures: [name: string, term: string, fraction: number, digits: number, meaning: string][] = [
    ["Bad day", "99% VaR", tail.var, 2, "On 99 days out of 100, you'd expect to lose less than this."],
    ["Average very bad day", "ES", tail.es, 2, "The average loss on that 1 day in 100."],
    ["Yearly swing", "Volatility", volatility.annualized, 1, "The usual size of a year's move, up or down."],
    ["Worst fall", "Max drawdown", drawdown.max, 1, fall(drawdown)],
  ];
  const single = report.correlation.symbols.length < 2;
  const wide = report.correlation.symbols.length > 5; // the matrix needs the full width

  return (
    <>
      {changed && <p className="notice">You've changed the portfolio or models. Run the analysis to update these results.</p>}
      {analysis.warnings.length > 0 && (
        <div className="notice">
          Some prices couldn't be updated, so these results may be missing the latest days.
          <ul>{analysis.warnings.map((w) => <li key={w}>{sentence(w)}</li>)}</ul>
        </div>
      )}

      <section className="panel full">
        <div className="panel-head">
          <h2>Risk of your portfolio</h2>
          <span className="note">Run {moment(analysis.ran_at)}</span>
        </div>
        <dl className="figures">
          {figures.map(([name, term, fraction, digits, meaning]) => (
            <div key={term}>
              <dt>{name} <span className="note">{term}</span></dt>
              <dd className="value">{percent(fraction, digits)}</dd>
              {value !== null && <dd className="usd">{dollars(fraction * value)} of {dollars(value)}</dd>}
              <dd className="note">{meaning}</dd>
            </div>
          ))}
        </dl>
        <p className="note footer">
          Based on {window.days.toLocaleString("en-US")} trading days, {day(window.first)} to {day(window.last)}, as if you had held these weights throughout.
          {estimated.length > 0 && (
            <>
              {" "}{list(estimated.map((a) => a.symbol))} started trading later, so earlier returns are estimated from
              how {estimated.length === 1 ? "it moves" : "they move"} with SPY:{" "}
              {list(estimated.map((a) => `${percent(a.estimated_days / window.days, 0)} of days for ${a.symbol}`))}.
            </>
          )}
        </p>
      </section>

      <section className={single || wide ? "panel full" : "panel"}>
        <h2>Where the risk comes from</h2>
        <RiskByHolding assets={report.assets} />
      </section>

      {!single && (
        <section className={wide ? "panel full" : "panel"}>
          <h2>How your holdings move together</h2>
          <p className="note">Correlation. 1: move in step. 0: no link. Below 0: tend to offset each other.</p>
          <Correlations {...report.correlation} />
        </section>
      )}

      <section className="panel">
        <h2>Daily gains and losses</h2>
        <p className="note">Days by size of return. Orange marks the days beyond the VaR.</p>
        <Returns returns={history.returns} valueAtRisk={tail.var} />
      </section>

      <section className="panel">
        <h2>Falls from the previous peak</h2>
        <p className="note">Longest wait to get back to a peak: {drawdown.longest_underwater_days.toLocaleString("en-US")} trading days.</p>
        <Drawdown dates={history.dates} drawdowns={history.drawdowns} />
      </section>

      <section className="panel full">
        <h2>Volatility forecast</h2>
        <Forecast analysis={analysis} running={running} onTrain={onTrain} />
      </section>
    </>
  );
}

function fall({ peak, trough }: Analysis["report"]["drawdown"]): string {
  if (!trough) return "The portfolio never fell below its starting value.";
  return `From ${peak ? day(peak) : "the first day"} to ${day(trough)}.`;
}
