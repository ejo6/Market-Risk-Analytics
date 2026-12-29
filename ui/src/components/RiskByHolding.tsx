import type { Analysis } from "../api/client";
import { percent } from "../format";

type Asset = Analysis["report"]["assets"][number];

/** Weight against share of risk. Every bar's value is printed beside it. */
export function RiskByHolding({ assets }: { assets: Asset[] }) {
  const sorted = [...assets].sort((a, b) => b.share - a.share);
  const cash = 1 - assets.reduce((sum, a) => sum + a.weight, 0);
  const values = assets.flatMap((a) => [a.weight, a.share]);
  const low = Math.min(0, ...values);
  const span = Math.max(cash, ...values) - low || 1;
  const bar = (value: number) => ({
    left: `${((Math.min(0, value) - low) / span) * 100}%`,
    width: `${(Math.abs(value) / span) * 100}%`,
  });

  return (
    <>
      <p>{takeaway(assets)}</p>
      <table className="by-holding">
        <thead>
          <tr>
            <th>Symbol</th>
            <th className="number"><span className="key weight" />Weight</th>
            <th className="number"><span className="key share" />Share of risk</th>
            <th><span className="visually-hidden">Chart</span></th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((a) => (
            <tr key={a.symbol}>
              <th scope="row">{a.symbol}</th>
              <td className="number">{percent(a.weight)}</td>
              <td className="number">{percent(a.share)}</td>
              <td aria-hidden="true">
                <div className="bars">
                  <span className="weight" style={bar(a.weight)} />
                  <span className={a.share < 0 ? "share negative" : "share"} style={bar(a.share)} />
                </div>
              </td>
            </tr>
          ))}
          {cash > 0.0005 && (
            <tr>
              <th scope="row">Cash</th>
              <td className="number">{percent(cash)}</td>
              <td className="number">{percent(0)}</td>
              <td aria-hidden="true"><div className="bars"><span className="weight" style={bar(cash)} /></div></td>
            </tr>
          )}
        </tbody>
      </table>
    </>
  );
}

function takeaway(assets: Asset[]): string {
  const top = assets.reduce((a, b) => (b.share - b.weight > a.share - a.weight ? b : a));
  const hedges = assets.filter((a) => a.share < 0).map((a) => a.symbol);
  const main = top.share - top.weight > 0.02
    ? `${top.symbol} is ${percent(top.weight, 0)} of the portfolio but ${percent(top.share, 0)} of its risk.`
    : "Each holding adds about as much risk as its weight.";
  return hedges.length ? `${main} A negative share (${hedges.join(", ")}) lowers the total.` : main;
}
