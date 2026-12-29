import { useCallback, useEffect, useState, type ReactNode } from "react";
import { api, type Analysis, type AnalysisRequest, type ModelInfo } from "./api/client";
import { ApiKey } from "./components/ApiKey";
import { Champions } from "./components/Champions";
import { PortfolioEditor } from "./components/PortfolioEditor";
import { Results } from "./components/Results";
import { RunControls } from "./components/RunControls";
import { EMPTY, fromRequest, problem, toRequest, type Draft } from "./portfolio";
import { useJob } from "./useJob";

interface Loaded {
  covariance: ModelInfo[];
  tailRisk: ModelInfo[];
}

export function App() {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [hasKey, setHasKey] = useState(false);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [draft, setDraft] = useState<Draft>(EMPTY);
  const [covariance, setCovariance] = useState("ledoit_wolf");
  const [tailRisk, setTailRisk] = useState("historical");
  const [trainings, setTrainings] = useState(0); // reloads the champions after each one

  useEffect(() => {
    Promise.all([api.setup(), api.latest(), api.models("covariance"), api.models("tail_risk")]).then(
      ([setup, latest, covarianceModels, tailRiskModels]) => {
        setHasKey(setup.api_key_set);
        if (latest) {
          setAnalysis(latest);
          setDraft(fromRequest(latest.request.portfolio));
          setCovariance(latest.request.covariance.model);
          setTailRisk(latest.request.tail_risk.model);
        }
        setLoaded({ covariance: covarianceModels, tailRisk: tailRiskModels });
      },
      (error: Error) => setLoadError(error.message),
    );
  }, []);

  const { job, error, start } = useJob(async (finished) => {
    if (finished.kind === "analysis") {
      const latest = await api.latest().catch(() => null);
      if (!latest) return;
      setAnalysis(latest);
      if (!analysis) window.scrollTo(0, 0); // the first run swaps the setup steps for the results
    } else if (finished.kind === "train") {
      setTrainings((n) => n + 1);
      // The saved analysis has no forecast from the new models yet.
      if (analysis) start(() => api.analyze(analysis.request));
    }
  });

  const run = useCallback((request: AnalysisRequest) => start(() => api.analyze(request)), [start]);

  if (loadError) return <main className="first-run"><p className="error" role="alert">{loadError}</p></main>;
  if (!loaded) return null;

  const blocked = problem(draft);
  const request: AnalysisRequest = {
    portfolio: toRequest(draft),
    covariance: { model: covariance, params: {} },
    tail_risk: { model: tailRisk, params: {} },
  };
  const changed = analysis !== null && JSON.stringify(request) !== JSON.stringify(analysis.request);

  const editor = <PortfolioEditor draft={draft} onChange={setDraft} />;
  const controls = (
    <>
      <RunControls
        covarianceModels={loaded.covariance}
        tailRiskModels={loaded.tailRisk}
        covariance={covariance}
        tailRisk={tailRisk}
        onCovariance={setCovariance}
        onTailRisk={setTailRisk}
        blocked={hasKey ? blocked : "Save your API key first."}
        running={job?.kind ?? null}
        again={analysis !== null && !changed}
        onRun={() => run(request)}
      />
      {error && <p className="error" role="alert">{error}</p>}
    </>
  );

  return (
    <>
      <header>
        <h1>Market Risk Analytics</h1>
        {hasKey && <ApiKey saved onSaved={() => setHasKey(true)} />}
      </header>

      {analysis ? (
        <main className="dashboard">
          <aside>
            <section className="panel">
              <h2>Portfolio</h2>
              {editor}
            </section>
            <section className="panel">
              <h2>Analysis</h2>
              {controls}
            </section>
          </aside>
          <div className="results">
            <Results
              analysis={analysis}
              changed={changed}
              running={job !== null}
              onTrain={() => start(() => api.train(analysis.request.portfolio.holdings.map((h) => h.symbol)))}
            />
            <Champions reload={trainings} />
          </div>
        </main>
      ) : (
        <main className="first-run">
          <p className="intro">
            See how much your portfolio could lose, and which holdings the risk comes from.
            Save a key, enter what you hold, then run the analysis.
          </p>
          <Step number={1} title="Tiingo API key">
            {hasKey
              ? <p>Your key is saved. It's used to download daily prices.</p>
              : <ApiKey saved={false} onSaved={() => setHasKey(true)} />}
          </Step>
          <Step number={2} title="Portfolio">{editor}</Step>
          <Step number={3} title="Analysis">{controls}</Step>
        </main>
      )}
    </>
  );
}

function Step({ number, title, children }: { number: number; title: string; children: ReactNode }) {
  return (
    <section className="panel step">
      <h2><span className="step-number">{number}</span>{title}</h2>
      {children}
    </section>
  );
}
