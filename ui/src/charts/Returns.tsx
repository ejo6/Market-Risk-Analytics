import { useMemo, useState } from "react";
import { percent } from "../format";
import { Tip } from "./Drawdown";
import { useWidth } from "./useWidth";

const HEIGHT = 200;
const MARGIN = { top: 24, right: 8, bottom: 22, left: 44 };

interface Bin {
  from: number;
  to: number;
  count: number;
}

/** How often each size of daily gain or loss happened, with the VaR marked. */
export function Returns({ returns, valueAtRisk }: { returns: number[]; valueAtRisk: number }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const { bins, beyond, limit } = useMemo(() => histogram(returns, valueAtRisk), [returns, valueAtRisk]);

  const inner = Math.max(0, width - MARGIN.left - MARGIN.right);
  const bottom = HEIGHT - MARGIN.bottom;
  const tallest = Math.max(...bins.map((b) => b.count));
  const step = niceStep(tallest / 4);
  const top = Math.ceil(tallest / step) * step;
  const x = (value: number) => MARGIN.left + ((value + limit) / (2 * limit)) * inner;
  const y = (count: number) => bottom - (count / top) * (bottom - MARGIN.top);
  const labelStep = niceStep(limit / 3);
  const labels = [-2, -1, 0, 1, 2].map((n) => n * labelStep).filter((v) => Math.abs(v) < limit * 0.95);
  const active = hover === null ? null : bins[hover]!;

  function describe(bin: Bin, i: number) {
    if (i === 0) return `${percent(bin.to, 2)} or worse`;
    if (i === bins.length - 1) return `${percent(bin.from, 2)} or better`;
    return `${percent(bin.from, 2)} to ${percent(bin.to, 2)}`;
  }

  return (
    <div className="chart" ref={ref}>
      {inner > 0 && (
        <svg width={width} height={HEIGHT} role="img" onPointerLeave={() => setHover(null)}
          aria-label={`Histogram of ${returns.length} daily returns. The value at risk is a loss of ${percent(valueAtRisk, 2)}.`}>
          {Array.from({ length: Math.round(top / step) + 1 }, (_, i) => i * step).map((t) => (
            <g key={t}>
              <line className={t === 0 ? "axis" : "grid"} x1={MARGIN.left} x2={width - MARGIN.right} y1={y(t)} y2={y(t)} />
              <text x={MARGIN.left - 6} y={y(t)} dy="0.32em" textAnchor="end">{t.toLocaleString("en-US")}</text>
            </g>
          ))}
          {bins.map((bin, i) => {
            const left = x(bin.from) + 1;
            const wide = Math.max(1, x(bin.to) - x(bin.from) - 2);
            return (
              <g key={i} onPointerEnter={() => setHover(i)}>
                <rect className={i < beyond ? "bar tail" : "bar"} x={left} width={wide} y={y(bin.count)} height={bottom - y(bin.count)} />
                <rect className="hit" x={left - 1} width={wide + 2} y={MARGIN.top} height={bottom - MARGIN.top} />
              </g>
            );
          })}
          <line className="reference" x1={x(-valueAtRisk)} x2={x(-valueAtRisk)} y1={MARGIN.top - 8} y2={bottom} />
          <text x={x(-valueAtRisk)} y={MARGIN.top - 13} textAnchor="middle">VaR {percent(-valueAtRisk, 2)}</text>
          {labels.map((v) => (
            <text key={v} x={x(v)} y={HEIGHT - 6} textAnchor="middle">{percent(v, 1)}</text>
          ))}
        </svg>
      )}
      {active && (
        <Tip x={x((active.from + active.to) / 2)} width={width}>
          <strong>{active.count.toLocaleString("en-US")} {active.count === 1 ? "day" : "days"}</strong> {describe(active, hover!)}
        </Tip>
      )}
    </div>
  );
}

/** About 40 bins, with the VaR on a bin edge so the bins beyond it are exactly the tail.
 * The end bins also hold everything further out.
 */
function histogram(returns: number[], valueAtRisk: number) {
  const sorted = returns.map(Math.abs).sort((a, b) => a - b);
  const typical = sorted[Math.floor(sorted.length * 0.995)] ?? 0;
  const reach = Math.max(typical, valueAtRisk * 1.4, 0.0001);
  const upToVaR = Math.max(1, Math.round((20 * valueAtRisk) / reach));
  const size = valueAtRisk > 0 ? valueAtRisk / upToVaR : reach / 20;
  const half = Math.ceil(reach / size);
  const bins: Bin[] = Array.from({ length: 2 * half }, (_, i) => ({ from: (i - half) * size, to: (i - half + 1) * size, count: 0 }));
  for (const r of returns) {
    bins[Math.max(0, Math.min(bins.length - 1, Math.floor(r / size) + half))]!.count++;
  }
  return { bins, beyond: valueAtRisk > 0 ? half - upToVaR : 0, limit: half * size };
}

/** 1, 2 or 5 times a power of ten, at least as large as the value. */
function niceStep(value: number): number {
  const power = 10 ** Math.floor(Math.log10(value));
  return ([1, 2, 5, 10].find((n) => n * power >= value) ?? 10) * power;
}
