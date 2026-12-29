import { useMemo, useState } from "react";
import { day, percent } from "../format";
import { useWidth } from "./useWidth";

const HEIGHT = 200;
const MARGIN = { top: 8, right: 8, bottom: 22, left: 44 };

/** How far below its previous peak the portfolio was on each day. */
export function Drawdown({ dates, drawdowns }: { dates: string[]; drawdowns: number[] }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const inner = Math.max(0, width - MARGIN.left - MARGIN.right);
  const bottom = HEIGHT - MARGIN.bottom;

  const last = dates.length - 1;
  const max = drawdowns.reduce((a, b) => Math.max(a, b), 0.01);
  const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25].find((s) => max / s <= 4) ?? 0.25;
  const depth = Math.ceil(max / step) * step;
  const x = (i: number) => MARGIN.left + (last ? (i / last) * inner : 0);
  const y = (drawdown: number) => MARGIN.top + (drawdown / depth) * (bottom - MARGIN.top);

  // One point per pixel at most, keeping the deepest day of each so no fall is hidden.
  const line = useMemo(() => {
    const bucket = Math.max(1, Math.ceil(dates.length / Math.max(1, inner)));
    const points: string[] = [];
    for (let start = 0; start < dates.length; start += bucket) {
      let deepest = start;
      for (let i = start; i < Math.min(start + bucket, dates.length); i++) {
        if (drawdowns[i]! > drawdowns[deepest]!) deepest = i;
      }
      points.push(`${x(deepest).toFixed(1)},${y(drawdowns[deepest]!).toFixed(1)}`);
    }
    return points.join(" L");
  }, [dates, drawdowns, inner]);

  const ticks = Array.from({ length: Math.round(depth / step) + 1 }, (_, i) => i * step);

  function onPointerMove(event: React.PointerEvent<SVGSVGElement>) {
    const px = event.clientX - event.currentTarget.getBoundingClientRect().left - MARGIN.left;
    setHover(Math.max(0, Math.min(last, Math.round((px / inner) * last))));
  }

  return (
    <div className="chart" ref={ref}>
      {inner > 0 && (
        <svg
          width={width}
          height={HEIGHT}
          role="img"
          aria-label={`Drawdown from ${day(dates[0]!)} to ${day(dates[last]!)}. The deepest was ${percent(max)}.`}
          onPointerMove={onPointerMove}
          onPointerLeave={() => setHover(null)}
        >
          {ticks.map((t) => (
            <g key={t}>
              <line className={t === 0 ? "axis" : "grid"} x1={MARGIN.left} x2={width - MARGIN.right} y1={y(t)} y2={y(t)} />
              <text x={MARGIN.left - 6} y={y(t)} dy="0.32em" textAnchor="end">{percent(-t, 0)}</text>
            </g>
          ))}
          {yearTicks(dates, inner).map(({ index, year }) => (
            <text key={year} x={x(index)} y={HEIGHT - 6} textAnchor="middle">{year}</text>
          ))}
          <path className="area" d={`M${x(0)},${y(0)} L${line} L${x(last)},${y(0)} Z`} />
          <path className="line" d={`M${line}`} />
          {hover !== null && (
            <>
              <line className="crosshair" x1={x(hover)} x2={x(hover)} y1={MARGIN.top} y2={bottom} />
              <circle className="dot" cx={x(hover)} cy={y(drawdowns[hover]!)} r={4} />
            </>
          )}
        </svg>
      )}
      {hover !== null && (
        <Tip x={x(hover)} width={width}>
          <strong>{drawdowns[hover]! > 0 ? `${percent(drawdowns[hover]!)} below the peak` : "At a new peak"}</strong> {day(dates[hover]!)}
        </Tip>
      )}
    </div>
  );
}

/** First trading day of evenly spaced years, about one label per 70px. */
function yearTicks(dates: string[], inner: number) {
  const starts = dates.flatMap((date, index) =>
    index > 0 && date.slice(0, 4) !== dates[index - 1]!.slice(0, 4) ? [{ index, year: Number(date.slice(0, 4)) }] : []);
  const room = Math.max(1, Math.floor(inner / 70));
  const every = [1, 2, 5, 10, 20].find((n) => starts.length / n <= room) ?? 20;
  return starts.filter(({ year, index }) => year % every === 0 && index / dates.length < 0.98);
}

export function Tip({ x, width, children }: { x: number; width: number; children: React.ReactNode }) {
  const side = x > width / 2 ? { right: width - x + 10 } : { left: x + 10 };
  return <div className="tip" style={side}>{children}</div>;
}
