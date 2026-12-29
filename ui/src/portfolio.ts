// The portfolio while it is being edited, and its conversion to what the API takes.

import type { AnalysisRequest } from "./api/client";

type ApiPortfolio = AnalysisRequest["portfolio"];
export type Unit = ApiPortfolio["unit"];

/** Text as typed, in each unit. */
export interface Row {
  symbol: string;
  percent: string;
  usd: string;
}

export interface Draft {
  unit: Unit;
  rows: Row[];
  totalUsd: string; // optional, only used with percent
  switchedFrom?: Draft; // before the last unit switch, until something is edited
}

export const EMPTY: Draft = { unit: "percent", rows: [], totalUsd: "" };
const ROUNDING = 0.05; // same tolerance as the API

/** NaN for anything that isn't a positive number. Accepts "$1,000" and "12.5%". */
export function parseAmount(text: string): number {
  const cleaned = text.replace(/[$,%\s]/g, "");
  const value = cleaned === "" ? NaN : Number(cleaned);
  return value > 0 && Number.isFinite(value) ? value : NaN;
}

const trim = (value: number) => String(Number(value.toFixed(2)));

/** Sum of the entries that are valid so far. */
export function total(draft: Draft): number {
  return draft.rows.reduce((sum, row) => sum + (parseAmount(row[draft.unit]) || 0), 0);
}

export function fromRequest(portfolio: ApiPortfolio): Draft {
  return {
    unit: portfolio.unit,
    rows: portfolio.holdings.map(({ symbol, amount }) => ({
      symbol,
      percent: portfolio.unit === "percent" ? String(amount) : "",
      usd: portfolio.unit === "usd" ? String(amount) : "",
    })),
    totalUsd: portfolio.total_usd ? String(portfolio.total_usd) : "",
  };
}

export function toRequest(draft: Draft): ApiPortfolio {
  const totalUsd = parseAmount(draft.totalUsd);
  return {
    unit: draft.unit,
    holdings: draft.rows.map((row) => ({ symbol: row.symbol, amount: parseAmount(row[draft.unit]) })),
    total_usd: draft.unit === "percent" && totalUsd ? totalUsd : null,
  };
}

/** What still has to be fixed before the analysis can run, or null. */
export function problem(draft: Draft): string | null {
  if (draft.rows.length === 0) return "Add at least one symbol.";
  const missing = draft.rows.find((row) => Number.isNaN(parseAmount(row[draft.unit])));
  if (missing) return `Enter ${draft.unit === "percent" ? "a weight" : "an amount"} above 0 for ${missing.symbol}.`;
  if (draft.unit === "percent") {
    if (total(draft) > 100 + ROUNDING) return "Weights can't add up to more than 100%.";
    if (draft.totalUsd.trim() && Number.isNaN(parseAmount(draft.totalUsd))) return "The portfolio value isn't a number.";
  }
  return null;
}

/** Switch units, converting the entries when the portfolio's value is known. Switching back
 * without an edit restores exactly what was typed: dollars can't express the cash part.
 */
export function switchUnit(draft: Draft, unit: Unit): Draft {
  if (unit === draft.unit) return draft;
  if (draft.switchedFrom) return draft.switchedFrom;
  return { ...convertTo(draft, unit), switchedFrom: draft };
}

/** Dollars of cash that a switch from percentages to amounts left out. */
export function droppedCash({ unit, switchedFrom }: Draft): number {
  if (unit !== "usd" || !switchedFrom) return 0;
  const share = 1 - total(switchedFrom) / 100;
  return share > ROUNDING / 100 ? share * (parseAmount(switchedFrom.totalUsd) || 0) : 0;
}

function convertTo(draft: Draft, unit: Unit): Draft {
  if (unit === "usd") {
    const value = parseAmount(draft.totalUsd);
    if (!value) return { ...draft, unit };
    return { ...draft, unit, rows: draft.rows.map((row) => ({ ...row, usd: convert(row.percent, value / 100) })) };
  }
  const value = total(draft);
  if (!value) return { ...draft, unit };
  return {
    unit,
    rows: draft.rows.map((row) => ({ ...row, percent: convert(row.usd, 100 / value) })),
    totalUsd: trim(value),
  };
}

function convert(text: string, factor: number): string {
  const value = parseAmount(text);
  return Number.isNaN(value) ? "" : trim(value * factor);
}

export function scaleTo100(draft: Draft): Row[] {
  const factor = 100 / total(draft);
  return draft.rows.map((row) => ({ ...row, percent: convert(row.percent, factor) }));
}

export function move(rows: Row[], from: number, to: number): Row[] {
  const row = rows[from];
  if (!row || to < 0 || to >= rows.length) return rows;
  return rows.toSpliced(from, 1).toSpliced(to, 0, row);
}
