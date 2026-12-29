# Web page

One page in `ui/`, built with React, TypeScript and Vite. It has no logic of its own beyond editing a portfolio: every figure comes from the [API](api.md).

```bash
cd ui
npm install
npm run build      # type-checks, then writes ui/dist, which mra-api serves at /
npm run dev        # live reload on http://localhost:5173, with mra-api running beside it
npm run types      # regenerate src/api/schema.d.ts after an API change, with mra-api running
```

| Path in `ui/src/` | Holds |
|---|---|
| `App.tsx` | Page layout and state |
| `api/` | The API client; `schema.d.ts` is generated, don't edit it |
| `portfolio.ts` | The portfolio being edited: parsing, checks, switching between % and $ |
| `useJob.ts` | Follows the server's background job |
| `components/` | One file per part of the page |
| `charts/` | The two SVG charts; no chart library |
| `commonTickers.ts` | Tickers offered before typing. They have names, which Tiingo's list doesn't |

Before the first analysis the page is three numbered steps: API key, portfolio, analysis. After it, the last analysis is always loaded, with the portfolio beside it ready to edit and run again.

It's light mode and desktop only for now: colors are defined once at the top of `styles.css`, and the layout assumes a window at least 1100px wide.

The volatility forecast needs every holding to be in the champions' training data. When one isn't, the page offers to retrain with the holdings added, which replaces the champions.
