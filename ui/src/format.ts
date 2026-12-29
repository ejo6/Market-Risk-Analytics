export function percent(fraction: number, digits = 1): string {
  return (Math.abs(fraction) < 0.5 / 10 ** (digits + 2) ? 0 : fraction).toLocaleString("en-US", {
    style: "percent",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).replace("-", "−");
}

export function dollars(value: number): string {
  return value.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
}

/** Market dates have no time zone, so they are formatted as UTC. */
export function day(iso: string): string {
  return new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-US", {
    year: "numeric", month: "short", day: "numeric", timeZone: "UTC",
  });
}

export function moment(iso: string): string {
  return new Date(iso).toLocaleString("en-US", {
    year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
  });
}

export function list(items: string[]): string {
  return new Intl.ListFormat("en-US").format(items);
}

const MODEL_NAMES: Record<string, string> = {
  ewma: "EWMA",
  gjr_garch: "GJR-GARCH",
  har: "HAR",
  ledoit_wolf: "Ledoit-Wolf",
  sample: "Sample",
  historical: "Historical",
  parametric_normal: "Normal distribution",
};

/** Falls back to the registry's own name, so a new model shows up without a UI change. */
export function modelName(name: string): string {
  return MODEL_NAMES[name] ?? name;
}

export function horizon(days: number): string {
  return { 1: "Next day", 5: "Next week", 21: "Next month" }[days] ?? `Next ${days} days`;
}
