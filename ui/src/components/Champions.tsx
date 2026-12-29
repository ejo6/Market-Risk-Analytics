import { Fragment, useEffect, useState } from "react";
import { api, type Champion, type VersionDetail } from "../api/client";
import { day, horizon, list, modelName, moment, percent } from "../format";

interface Loaded {
  champions: Champion[];
  versions: VersionDetail[]; // every model from the runs that produced the champions
}

/** Which forecast model is in use at each horizon, and the test results that decided it. */
export function Champions({ reload }: { reload: number }) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    load().then(setLoaded, (e: Error) => setError(e.message));
  }, [reload]);

  if (error) return <section className="panel full"><h2>Champion models</h2><p className="error">{error}</p></section>;
  if (!loaded || loaded.champions.length === 0) return null;
  const { champions, versions } = loaded;
  const card = versions.find((v) => v.model === champions[0]!.model && v.version === champions[0]!.version)?.card as Card | undefined;

  return (
    <section className="panel full">
      <h2>Champion models</h2>
      <p className="note">
        These models make the volatility forecast. Each was tested on past days it hadn't seen. A challenger replaces the
        champion only if its error is lower, the gap is unlikely to be luck (p below 0.05), and it does no worse on the most volatile days.
      </p>
      <div>
        <table className="champions">
          <thead>
            <tr>
              <th>Model</th>
              <th className="number">Error (QLIKE)</th>
              <th className="number">On volatile days</th>
              <th className="number">Against the baseline</th>
            </tr>
          </thead>
          <tbody>
            {champions.map((champion) => (
              <Fragment key={champion.horizon_days}>
                <tr className="group">
                  <th colSpan={4} scope="rowgroup">
                    {horizon(champion.horizon_days)}: {modelName(champion.model)}
                    <span className="note">Why: {readable(champion.reason, versions)}.</span>
                  </th>
                </tr>
                {scoresFor(champion, versions).map((score) => (
                  <tr key={score.model} className={score.model === champion.model ? "winner" : undefined}>
                    <th scope="row">{modelName(score.model)}{score.model === champion.model && " (in use)"}</th>
                    <td className="number">{score.qlike.toFixed(3)}</td>
                    <td className="number">{score.qlike_stress.toFixed(3)}</td>
                    <td className="number">{score.change}</td>
                  </tr>
                ))}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
      {card && (
        <p className="note">
          Trained {moment(card.trained_at)} on {list(card.symbols)}, {day(card.train_window.first)} to {day(card.train_window.last)}.
        </p>
      )}
    </section>
  );
}

/** The parts of a model card shown here (mra/ml/train.py: model_card). */
interface Card {
  trained_at: string;
  symbols: string[];
  train_window: { first: string; last: string };
}

async function load(): Promise<Loaded> {
  const champions = await api.champions();
  const runs = new Set(champions.map((c) => c.version));
  const refs = (await api.versions()).filter((v) => runs.has(v.version));
  return { champions, versions: await Promise.all(refs.map((v) => api.version(v.model, v.version))) };
}

/** Scores from the champion's own run: errors from different runs aren't comparable. */
function scoresFor(champion: Champion, versions: VersionDetail[]) {
  const scores = versions
    .filter((v) => v.version === champion.version)
    .flatMap((v) => v.metrics[champion.horizon_days] ?? [])
    .sort((a, b) => a.qlike - b.qlike);
  const baseline = scores.find((s) => s.vs_baseline === null);
  return scores.map((s) => ({ ...s, change: against(s, baseline) }));
}

function against(score: VersionDetail["metrics"][string], baseline: typeof score | undefined): string {
  if (!score.vs_baseline || !baseline) return "Baseline";
  const change = score.qlike / baseline.qlike - 1;
  const p = score.vs_baseline.p_value;
  return `${change > 0 ? "+" : ""}${percent(change, 0)} (p ${p < 0.001 ? "< 0.001" : `= ${p.toFixed(3)}`})`;
}

function readable(reason: string, versions: VersionDetail[]): string {
  const names = new Set(versions.map((v) => v.model));
  return reason.replace(/\w+/g, (word) => (names.has(word) ? modelName(word) : word)).replace("p = 0.000", "p < 0.001");
}
