import type { ModelInfo } from "../api/client";
import { modelName } from "../format";

// Plain-language notes. A model without one shows the description from the core's registry.
const NOTES: Record<string, string> = {
  ledoit_wolf: "Uses the whole history and tones down flukes in it. A good default.",
  sample: "Uses the whole history, every day counting the same.",
  ewma: "Mostly the last 75 trading days, so it shows risk as it is now.",
  historical: "Looks at the worst days that really happened.",
  parametric_normal: "Assumes a bell curve. Steadier, but understates extreme losses.",
};

interface Props {
  covarianceModels: ModelInfo[];
  tailRiskModels: ModelInfo[];
  covariance: string;
  tailRisk: string;
  onCovariance: (model: string) => void;
  onTailRisk: (model: string) => void;
  blocked: string | null; // why it can't run yet
  running: string | null; // kind of the running job
  again: boolean;         // nothing changed since the last analysis
  onRun: () => void;
}

export function RunControls(props: Props) {
  const { blocked, running, again, onRun } = props;
  return (
    <form onSubmit={(e) => { e.preventDefault(); onRun(); }}>
      <ModelSelect label="Volatility model" models={props.covarianceModels} value={props.covariance} onChange={props.onCovariance} />
      <ModelSelect label="Tail loss model" models={props.tailRiskModels} value={props.tailRisk} onChange={props.onTailRisk} />
      <button type="submit" className="primary" disabled={blocked !== null || running !== null}>
        {again ? "Run again with the newest prices" : "Run analysis"}
      </button>
      <p className="note" role="status">{running ? PROGRESS[running] ?? "Working…" : blocked}</p>
    </form>
  );
}

const PROGRESS: Record<string, string> = {
  analysis: "Fetching prices and calculating risk…",
  train: "Training and comparing forecast models…",
  ingest: "Fetching prices…",
};

function ModelSelect({ label, models, value, onChange }: {
  label: string; models: ModelInfo[]; value: string; onChange: (model: string) => void;
}) {
  const chosen = models.find((m) => m.name === value);
  return (
    <label className="model">
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {models.map((m) => <option key={m.name} value={m.name}>{modelName(m.name)}</option>)}
      </select>
      <span className="note">{NOTES[value] ?? chosen?.description}</span>
    </label>
  );
}
