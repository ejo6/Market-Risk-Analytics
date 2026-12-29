import { useState, type FormEvent } from "react";
import { api } from "../api/client";

export function ApiKey({ saved, onSaved }: { saved: boolean; onSaved: () => void }) {
  const [open, setOpen] = useState(!saved);
  const [key, setKey] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) {
    return <button type="button" className="link" onClick={() => setOpen(true)}>Change API key</button>;
  }

  async function save(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError(null);
    try {
      await api.saveKey(key.trim());
      setKey("");
      setOpen(false);
      onSaved();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <form className="api-key" onSubmit={save}>
      {!saved && (
        <p>
          A free key works. Copy it from{" "}
          <a href="https://www.tiingo.com/account/api/token" target="_blank" rel="noreferrer">your Tiingo account</a>.
          It's saved in the <code>.env</code> file on this computer and only sent to Tiingo.
        </p>
      )}
      <div className="inline">
        <input
          type="password"
          autoComplete="off"
          aria-label="Tiingo API key"
          placeholder="Tiingo API key"
          value={key}
          onChange={(e) => setKey(e.target.value)}
        />
        <button type="submit" disabled={!key.trim() || saving}>{saving ? "Checking…" : "Save key"}</button>
        {saved && <button type="button" className="link" onClick={() => setOpen(false)}>Cancel</button>}
      </div>
      {error && <p className="error" role="alert">{error}</p>}
    </form>
  );
}
