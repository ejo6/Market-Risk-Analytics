import { useCallback, useEffect, useRef, useState } from "react";
import { api, sentence, type Job } from "./api/client";

const POLL_MS = 700;

/** Follows the server's one background job, including one started before the page was opened. */
export function useJob(onSuccess: (job: Job) => void) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const succeeded = useRef(onSuccess);
  succeeded.current = onSuccess;

  useEffect(() => {
    api.jobs().then((jobs) => setJob(jobs.find((j) => j.status === "running") ?? null), () => {});
  }, []);

  useEffect(() => {
    if (!job) return;
    const timer = setTimeout(async () => {
      try {
        const latest = await api.job(job.id);
        if (latest.status === "running") return setJob(latest); // a new object, so this effect polls again
        setJob(null);
        if (latest.status === "failed") setError(sentence(latest.error ?? "The run failed"));
        else succeeded.current(latest);
      } catch (e) {
        setJob(null);
        setError((e as Error).message);
      }
    }, POLL_MS);
    return () => clearTimeout(timer);
  }, [job]);

  const start = useCallback(async (request: () => Promise<Job>) => {
    setError(null);
    try {
      setJob(await request());
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  return { job, error, start };
}
