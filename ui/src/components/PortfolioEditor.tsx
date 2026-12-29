import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { dollars, percent } from "../format";
import { droppedCash, move, parseAmount, scaleTo100, switchUnit, total, type Draft, type Unit } from "../portfolio";
import { AddSymbol } from "./AddSymbol";

const UNITS: [Unit, string][] = [["percent", "Weight (%)"], ["usd", "Amount ($)"]];

export function PortfolioEditor({ draft, onChange }: { draft: Draft; onChange: (draft: Draft) => void }) {
  const { unit, rows } = draft;
  const sum = total(draft);
  const inPercent = unit === "percent";
  const edit = (changes: Partial<Draft>) => onChange({ ...draft, ...changes, switchedFrom: undefined });
  const cash = droppedCash(draft);
  const addInput = useRef<HTMLInputElement>(null);
  const [justAdded, setJustAdded] = useState<string | null>(null);
  const { body, dragging, startDrag } = useRowDrag((from, to) => edit({ rows: move(rows, from, to) }));

  function setAmount(symbol: string, text: string) {
    edit({ rows: rows.map((row) => (row.symbol === symbol ? { ...row, [unit]: text } : row)) });
  }

  function add(symbol: string) {
    edit({ rows: [...rows, { symbol, percent: "", usd: "" }] });
    setJustAdded(symbol); // its amount field takes focus, so a portfolio can be typed without the mouse
  }

  function moveWithKeys(event: KeyboardEvent, index: number) {
    const step = { ArrowUp: -1, ArrowDown: 1 }[event.key];
    if (!step) return;
    event.preventDefault();
    edit({ rows: move(rows, index, index + step) });
  }

  /** The unit that isn't being typed: dollars for a percentage and the other way round. */
  function other(amount: number): string {
    if (Number.isNaN(amount)) return "";
    if (!inPercent) return percent(amount / sum);
    const value = parseAmount(draft.totalUsd);
    return value ? dollars((amount / 100) * value) : "";
  }

  return (
    <div className="editor">
      <div>
        <fieldset className="units">
          <legend className="visually-hidden">Enter holdings as</legend>
          {UNITS.map(([value, label]) => (
            <label key={value}>
              <input type="radio" name="unit" checked={unit === value} onChange={() => onChange(switchUnit(draft, value))} />
              {label}
            </label>
          ))}
        </fieldset>

        {rows.length === 0 && <p className="empty-table">Nothing added yet. Pick a symbol from the list.</p>}
        {rows.length > 0 && (
          <table className="portfolio">
            <thead>
              <tr>
                <th><span className="visually-hidden">Reorder</span></th>
                <th>Symbol</th>
                <th className="number">{inPercent ? "Weight (%)" : "Amount ($)"}</th>
                <th className="number">{inPercent ? "Amount" : "Weight"}</th>
                <th><span className="visually-hidden">Remove</span></th>
              </tr>
            </thead>
            <tbody ref={body}>
              {rows.map((row, index) => (
                <tr key={row.symbol} className={dragging === index ? "dragging" : undefined}>
                  <td>
                    <button
                      type="button"
                      className="handle"
                      aria-label={`Move ${row.symbol}. Drag, or use the up and down arrow keys.`}
                      title="Drag to reorder"
                      onPointerDown={(e) => startDrag(e, index)}
                      onKeyDown={(e) => moveWithKeys(e, index)}
                    >
                      ⠿
                    </button>
                  </td>
                  <th scope="row">{row.symbol}</th>
                  <td className="number">
                    <input
                      inputMode="decimal"
                      aria-label={`${row.symbol} ${inPercent ? "weight in percent" : "amount in dollars"}`}
                      autoFocus={row.symbol === justAdded}
                      value={row[unit]}
                      onChange={(e) => setAmount(row.symbol, e.target.value)}
                      onKeyDown={(e) => e.key === "Enter" && addInput.current?.focus()}
                    />
                  </td>
                  <td className="number">{other(parseAmount(row[unit]))}</td>
                  <td>
                    <button
                      type="button"
                      className="link"
                      aria-label={`Remove ${row.symbol}`}
                      title="Remove"
                      onClick={() => edit({ rows: rows.filter((r) => r !== row) })}
                    >
                      ✕
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <td />
                <th scope="row">Total</th>
                <td className="number">{inPercent ? percent(sum / 100) : dollars(sum)}</td>
                <td className="number">
                  {inPercent ? (
                    <input
                      inputMode="decimal"
                      aria-label="Portfolio value in dollars, optional"
                      placeholder="Total $"
                      title="Portfolio value. Fill it in to see losses in dollars."
                      value={draft.totalUsd}
                      onChange={(e) => edit({ totalUsd: e.target.value })}
                    />
                  ) : sum > 0 ? "100.0%" : ""}
                </td>
                <td />
              </tr>
            </tfoot>
          </table>
        )}

        {inPercent && sum > 0 && Math.abs(sum - 100) > 0.05 && (
          <p className="note">
            {sum < 100 ? `The other ${percent(1 - sum / 100)} counts as cash. ` : "That's more than 100%. "}
            <button type="button" className="link" onClick={() => edit({ rows: scaleTo100(draft) })}>Scale to 100%</button>
          </p>
        )}

        {cash > 0 && (
          <p className="note">The {dollars(cash)} in cash isn't in these amounts, so every weight is higher than before.</p>
        )}
        {inPercent && rows.length > 0 && !draft.totalUsd && (
          <p className="note">Fill in the total amount if you want losses in dollars too.</p>
        )}

      </div>
      <AddSymbol inputRef={addInput} held={rows.map((row) => row.symbol)} onAdd={add} />
    </div>
  );
}

/** Reorders table rows as one is dragged. */
function useRowDrag(onMove: (from: number, to: number) => void) {
  const body = useRef<HTMLTableSectionElement>(null);
  const [dragging, setDragging] = useState<number | null>(null);
  const latest = useRef(onMove);
  latest.current = onMove;

  useEffect(() => {
    if (dragging === null) return;
    // On window, not the handle: moving the row in the DOM would end a pointer capture.
    function drag(event: PointerEvent) {
      const rows = [...(body.current?.rows ?? [])];
      const to = rows.filter((row, i) => {
        const box = row.getBoundingClientRect();
        return i !== dragging && box.top + box.height / 2 < event.clientY;
      }).length;
      if (to !== dragging) {
        latest.current(dragging!, to);
        setDragging(to);
      }
    }
    const stop = () => setDragging(null);
    window.addEventListener("pointermove", drag);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
    return () => {
      window.removeEventListener("pointermove", drag);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
    };
  }, [dragging]);

  return {
    body,
    dragging,
    startDrag(event: React.PointerEvent, index: number) {
      if (event.button !== 0) return;
      event.preventDefault(); // no text selection while dragging
      event.currentTarget instanceof HTMLElement && event.currentTarget.focus();
      setDragging(index);
    },
  };
}
