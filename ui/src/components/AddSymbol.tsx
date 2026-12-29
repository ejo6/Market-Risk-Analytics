import { useEffect, useRef, useState, type KeyboardEvent, type Ref } from "react";
import { api, type Ticker } from "../api/client";
import { COMMON_TICKERS } from "../commonTickers";

const SYMBOL = /^[A-Z0-9][A-Z0-9.-]{0,15}$/; // same rule as the API

interface Option {
  symbol: string;
  note: string;
}

interface Props {
  inputRef: Ref<HTMLInputElement>;
  held: string[];
  onAdd: (symbol: string) => void;
}

export function AddSymbol({ inputRef, held, onAdd }: Props) {
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const { tickers, loading, unavailable } = useTickers(query.trim());
  const listbox = useRef<HTMLUListElement>(null);
  const options = suggest(query.trim(), tickers, loading).filter((o) => !held.includes(o.symbol));
  const selected = Math.min(active, options.length - 1);

  useEffect(() => {
    const list = listbox.current;
    const option = list?.children[selected] as HTMLElement | undefined;
    if (!list || !option) return;
    // Not scrollIntoView: that would also scroll the page.
    if (option.offsetTop < list.scrollTop) list.scrollTop = option.offsetTop;
    const overflow = option.offsetTop + option.offsetHeight - list.clientHeight;
    if (overflow > list.scrollTop) list.scrollTop = overflow;
  }, [selected]);

  function add(symbol: string) {
    onAdd(symbol);
    setQuery("");
    setActive(0);
  }

  function onKeyDown(event: KeyboardEvent) {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (step && options.length) {
      event.preventDefault();
      setActive(Math.max(0, Math.min(options.length - 1, selected + step)));
    } else if (event.key === "Enter" && query.trim() && options[selected]) {
      event.preventDefault();
      add(options[selected].symbol);
    }
  }

  return (
    <div className="add-symbol">
      <label htmlFor="add-symbol">Add a symbol</label>
      <input
        id="add-symbol"
        ref={inputRef}
        role="combobox"
        aria-expanded="true"
        aria-controls="symbol-options"
        aria-activedescendant={options[selected] ? `option-${options[selected].symbol}` : undefined}
        autoComplete="off"
        spellCheck={false}
        placeholder="Ticker or name, like AAPL or gold"
        value={query}
        onChange={(e) => { setQuery(e.target.value); setActive(0); }}
        onKeyDown={onKeyDown}
      />
      <ul id="symbol-options" role="listbox" aria-label="Matching symbols" ref={listbox}>
        {options.map((option, i) => (
          <li
            key={option.symbol}
            id={`option-${option.symbol}`}
            role="option"
            aria-selected={query.trim() !== "" && i === selected}
            onClick={() => add(option.symbol)}
          >
            <span className="symbol">{option.symbol}</span> {option.note}
          </li>
        ))}
        {options.length === 0 && <li className="empty">No match.</li>}
      </ul>
      {unavailable && <p className="note">Tiingo's full ticker list isn't available right now. You can still type any US ticker.</p>}
    </div>
  );
}

/** Common tickers by symbol or name, then everything on Tiingo by symbol. An exact match leads. */
function suggest(query: string, tickers: Ticker[], loading: boolean): Option[] {
  if (!query) return COMMON_TICKERS.map(([symbol, name]) => ({ symbol, note: name }));
  const upper = query.toUpperCase();
  const common = COMMON_TICKERS.map(([symbol, name]) => ({ symbol, note: name }));
  const found = new Map<string, Option>();
  const add = (option: Option) => found.has(option.symbol) || found.set(option.symbol, option);

  common.filter((o) => o.symbol === upper).forEach(add);
  tickers.filter((t) => t.symbol === upper).map(describe).forEach(add);
  common.filter((o) => o.symbol.startsWith(upper)).forEach(add);
  common.filter((o) => o.note.toUpperCase().includes(upper)).forEach(add);
  tickers.map(describe).forEach(add);
  if (!found.has(upper) && SYMBOL.test(upper)) add({ symbol: upper, note: loading ? "" : "Not in Tiingo's list of US stocks and ETFs. Add it anyway" });
  return [...found.values()];
}

const describe = (t: Ticker): Option => ({ symbol: t.symbol, note: `${t.kind}, ${t.exchange}` });

function useTickers(query: string) {
  const [tickers, setTickers] = useState<Ticker[]>([]);
  const [loadedFor, setLoadedFor] = useState("");
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    if (!SYMBOL.test(query.toUpperCase())) return setTickers([]);
    const abort = new AbortController();
    const timer = setTimeout(() => {
      api.tickers(query, abort.signal).then(
        (found) => { setTickers(found); setLoadedFor(query); setUnavailable(false); },
        () => abort.signal.aborted || (setTickers([]), setUnavailable(true)),
      );
    }, 120);
    return () => { clearTimeout(timer); abort.abort(); };
  }, [query]);

  return { tickers, loading: loadedFor !== query, unavailable };
}
