import type { AppConfig, Insights, JobEvent, Lab, Lesson, Result, VideoItem, VideoStatus, Agreement, PerLab } from "./types";

export class ApiError extends Error {}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(msg);
  }
  return r.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  config: () => req<AppConfig>("/api/config"),
  videos: () => req<VideoItem[]>("/api/videos"),
  videoStatus: () => req<Record<string, VideoStatus>>("/api/videos/status"),
  run: (b: { video: string; sheet: string | null; offset: number; teacher: string | null; device: string; use_cv: boolean }) =>
    req<{ job: string }>("/api/run", json(b)),
  result: (id: string) => req<Result>(`/api/results/${id}`),
  open: (video: string, use_cv: boolean) => req<{ result: string }>("/api/open", json({ video, use_cv })),
  videoUrl: (id: string, overlay = false) => `/api/results/${id}/video${overlay ? "?overlay=1" : ""}`,
  exportUrl: (id: string) => `/api/results/${id}/export`,
  overlay: (id: string) => req<{ job: string }>(`/api/results/${id}/overlay`, { method: "POST" }),
  insights: () => req<PerLab<Insights>>("/api/insights"),
  predictedSpans: (id: string) => req<Record<string, string>[]>(`/api/results/${id}/teach/predicted-spans`),
  preview: (id: string, b: SpansBody) =>
    req<{ source: string; spans: number | null; codes: Record<Lab, { lines: number; pct_time: number }> }>(
      `/api/results/${id}/teach/preview`,
      json(b),
    ),
  addLesson: (id: string, b: SpansBody) =>
    req<{ video_name: string; lines: number; before_learning: PerLab<Agreement> }>(`/api/results/${id}/teach/add`, json(b)),
  lessons: () => req<Lesson[]>("/api/lessons"),
  removeLesson: (key: string) => req<{ ok: boolean }>(`/api/lessons/${key}`, { method: "DELETE" }),
  retrain: () => req<{ job: string }>("/api/retrain", { method: "POST" }),
  parseSpans: (f: File) => {
    const fd = new FormData();
    fd.append("file", f);
    return req<{ file_name: string; columns: string[]; rows: Record<string, unknown>[] }>("/api/teach/parse", {
      method: "POST",
      body: fd,
    });
  },
};

export interface SpansBody {
  mode: "spans" | "sheet" | "lines";
  columns: string[];
  rows: Record<string, unknown>[];
  file_name: string | null;
  labels?: Record<string, number[]>;
  source?: string;
}

/** Upload with progress (fetch has no upload progress). */
export function upload<T>(url: string, f: File, onProgress: (frac: number) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", url);
    x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    x.onload = () => {
      let body: any = null;
      try {
        body = JSON.parse(x.responseText);
      } catch {
        /* not JSON */
      }
      if (x.status >= 200 && x.status < 300) resolve(body as T);
      else reject(new ApiError(body?.detail ?? `${x.status} ${x.statusText}`));
    };
    x.onerror = () => reject(new ApiError("upload failed: the server did not answer"));
    const fd = new FormData();
    fd.append("file", f);
    x.send(fd);
  });
}

/** Follow a job's events until done/error. Returns a function that stops listening. */
export function follow(job: string, on: (e: JobEvent) => void): () => void {
  const es = new EventSource(`/api/jobs/${job}/stream`);
  es.onmessage = (m) => {
    const e = JSON.parse(m.data) as JobEvent;
    on(e);
    if (e.type === "done" || e.type === "error") es.close();
  };
  es.onerror = () => {
    if (es.readyState === EventSource.CLOSED) return;
    es.close();
    on({ type: "error", message: "lost the connection to the dashboard server", trace: null });
  };
  return () => es.close();
}
