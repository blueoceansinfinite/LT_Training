import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, follow } from "./api";
import type { DrawerItem, Lab, Result } from "./types";

export type Page = "lessons" | "workspace" | "review" | "insights";

export interface RunArgs {
  video: string;
  name: string;
  sheet: string | null;
  offset: number;
  teacher: string;
  device: string;
  useCv: boolean;
}

export interface RunState {
  video: string | null;
  name: string;
  active: boolean;
  frac: number;
  msg: string;
  log: string[];
  error: { message: string; trace: string | null } | null;
}

export interface Recent {
  id: string;
  name: string;
  video: string;
  cv: boolean;
}

/** what a reviewer decided about one review item */
export type Decision =
  | { kind: "keep" } //                     the model is right here
  | { kind: "set"; labs: Lab[] } //          the activity's theories should be these
  | { kind: "surround" } //                   a brief change should follow the activity around it
  | { kind: "note"; value: "model" | "coder" | "unsure" }; // coded episodes: notes only, nothing is trained

interface Ctx {
  res: Result | null;
  current: { video: string; cv: boolean } | null;
  loading: boolean;
  openError: string | null;
  openLesson: (video: string, cv: boolean, at?: number) => Promise<void>;
  t: number;
  seek: (t: number) => void;
  togglePlay: () => void;
  attachVideo: (el: HTMLVideoElement | null) => void;
  onVideoTime: (videoTime: number) => void;
  drawer: DrawerItem | null;
  openDrawer: (d: DrawerItem | null) => void;
  about: boolean;
  setAbout: (v: boolean) => void;
  page: Page;
  setPage: (p: Page) => void;
  run: RunState;
  startRun: (a: RunArgs) => Promise<void>;
  recent: Recent[];
  decisions: Record<string, Decision>;
  decide: (itemId: string, d: Decision | null) => void;
  clearDecisions: () => void;
}

const IDLE: RunState = { video: null, name: "", active: false, frac: 0, msg: "", log: [], error: null };
const C = createContext<Ctx | null>(null);
const keyFor = (r: Result) => `lt-review:${r.video_name}:${r.cv_episode != null ? "cv" : "final"}`;

function readHash() {
  const h = window.location.hash.replace(/^#\/?/, "");
  const [p, q] = h.split("?");
  const qs = new URLSearchParams(q ?? "");
  const page = (["lessons", "workspace", "review", "insights"].includes(p) ? p : "lessons") as Page;
  return { page, video: qs.get("video"), cv: qs.get("cv") !== "0", t: Number(qs.get("t") ?? 0) || 0 };
}

export function StoreProvider({ children }: { children: ReactNode }) {
  const [res, setRes] = useState<Result | null>(null);
  const [current, setCurrent] = useState<{ video: string; cv: boolean } | null>(null);
  const [loading, setLoading] = useState(false);
  const [openError, setOpenError] = useState<string | null>(null);
  const [t, setT] = useState(0);
  const [drawer, setDrawer] = useState<DrawerItem | null>(null);
  const [about, setAbout] = useState(false);
  const [page, setPageState] = useState<Page>(readHash().page);
  const [run, setRun] = useState<RunState>(IDLE);
  const [recent, setRecent] = useState<Recent[]>([]);
  const [decisions, setDecisions] = useState<Record<string, Decision>>({});
  const video = useRef<HTMLVideoElement | null>(null);
  const offRef = useRef(0);
  const stop = useRef<() => void>(() => {});

  const openDrawer = useCallback((d: DrawerItem | null) => setDrawer(d), []);
  const setPage = useCallback((p: Page) => {
    setPageState(p);
    setDrawer(null);
  }, []);

  const show = useCallback(async (id: string, where: { video: string; cv: boolean }, at = 0) => {
    const r = await api.result(id);
    offRef.current = r.offset;
    setRes(r);
    setCurrent(where);
    setT(at);
    setDrawer(null);
    try {
      setDecisions(JSON.parse(localStorage.getItem(keyFor(r)) ?? "{}"));
    } catch {
      setDecisions({});
    }
    setRecent((xs) => [{ id: r.id, name: r.video_name, video: where.video, cv: where.cv }, ...xs.filter((x) => !(x.video === where.video && x.cv === where.cv))].slice(0, 6));
  }, []);

  const openLesson = useCallback(
    async (videoPath: string, cv: boolean, at = 0) => {
      setLoading(true);
      setOpenError(null);
      try {
        const { result } = await api.open(videoPath, cv);
        await show(result, { video: videoPath, cv }, at);
        setPageState((p) => (p === "lessons" || p === "insights" ? "workspace" : p));
      } catch (e: any) {
        setOpenError(e.message);
        setPageState("lessons");
      } finally {
        setLoading(false);
      }
    },
    [show],
  );

  const startRun = useCallback(
    async (a: RunArgs) => {
      stop.current();
      setRun({ ...IDLE, video: a.video, name: a.name, active: true, msg: "starting" });
      try {
        const { job } = await api.run({ video: a.video, sheet: a.sheet, offset: a.offset, teacher: a.teacher || null, device: a.device, use_cv: a.useCv });
        stop.current = follow(job, async (e) => {
          if (e.type === "progress") setRun((r) => ({ ...r, frac: e.frac, msg: e.msg }));
          else if (e.type === "log") setRun((r) => ({ ...r, log: [...r.log, e.msg] }));
          else if (e.type === "error") setRun((r) => ({ ...r, active: false, error: { message: e.message, trace: e.trace } }));
          else if (e.type === "done" && e.result) {
            try {
              await show(e.result, { video: a.video, cv: a.useCv });
              setRun((r) => ({ ...r, active: false, frac: 1, msg: "done" }));
              setPageState("workspace");
            } catch (err: any) {
              setRun((r) => ({ ...r, active: false, error: { message: err.message, trace: null } }));
            }
          }
        });
      } catch (e: any) {
        setRun({ ...IDLE, video: a.video, name: a.name, error: { message: e.message, trace: null } });
      }
    },
    [show],
  );

  const decide = useCallback(
    (itemId: string, d: Decision | null) => {
      setDecisions((ds) => {
        const next = { ...ds };
        if (d) next[itemId] = d;
        else delete next[itemId];
        if (res) localStorage.setItem(keyFor(res), JSON.stringify(next));
        return next;
      });
    },
    [res],
  );
  const clearDecisions = useCallback(() => {
    setDecisions({});
    if (res) localStorage.removeItem(keyFor(res));
  }, [res]);

  const seek = useCallback((nt: number) => {
    setT(nt);
    const v = video.current;
    if (v) v.currentTime = Math.max(nt + offRef.current, 0);
  }, []);
  const togglePlay = useCallback(() => {
    const v = video.current;
    if (!v) return;
    if (v.paused) v.play().catch(() => {});
    else v.pause();
  }, []);
  const attachVideo = useCallback((el: HTMLVideoElement | null) => {
    video.current = el;
  }, []);
  const onVideoTime = useCallback((vt: number) => setT(vt - offRef.current), []);

  // the address keeps page, lesson and time, so reload and shared links come back to the same moment
  const booted = useRef(false);
  const booting = useRef(!!readHash().video); // until the lesson in the address is open, leave the address alone
  const pending = useRef<string | null>(null);
  useEffect(() => {
    if (booted.current) return;
    booted.current = true;
    const h = readHash();
    if (h.video) {
      pending.current = `${h.video}|${h.cv}`;
      openLesson(h.video, h.cv, h.t)
        .then(() => setPageState(h.page === "lessons" ? "workspace" : h.page))
        .finally(() => {
          booting.current = false;
          pending.current = null;
        });
    }
  }, [openLesson]);
  // typed addresses, back and forward (replaceState above does not fire hashchange, so this is the user's own move)
  const curRef = useRef(current);
  curRef.current = current;
  useEffect(() => {
    const h = () => {
      const x = readHash();
      const c = curRef.current;
      const key = `${x.video}|${x.cv}`;
      if (x.video && pending.current === key) return; // already opening this one
      if (x.video && (!c || c.video !== x.video || c.cv !== x.cv)) {
        pending.current = key;
        openLesson(x.video, x.cv, x.t)
          .then(() => setPageState(x.page))
          .finally(() => (pending.current = null));
      } else setPageState(x.page);
    };
    window.addEventListener("hashchange", h);
    return () => window.removeEventListener("hashchange", h);
  }, [openLesson]);
  const sec = Math.floor(Math.max(t, 0));
  useEffect(() => {
    if (booting.current) return;
    const qs = new URLSearchParams();
    if (current && page !== "lessons" && page !== "insights") {
      qs.set("video", current.video);
      qs.set("cv", current.cv ? "1" : "0");
      qs.set("t", String(sec));
    }
    const h = `#/${page}${qs.toString() ? `?${qs}` : ""}`;
    if (window.location.hash !== h) window.history.replaceState(null, "", h);
  }, [page, current, sec]);

  const value = useMemo(
    () => ({
      res, current, loading, openError, openLesson, t, seek, togglePlay, attachVideo, onVideoTime, drawer, openDrawer,
      about, setAbout, page, setPage, run, startRun, recent, decisions, decide, clearDecisions,
    }),
    [res, current, loading, openError, openLesson, t, seek, togglePlay, attachVideo, onVideoTime, drawer, openDrawer, about, page, setPage, run, startRun, recent, decisions, decide, clearDecisions],
  );
  return <C.Provider value={value}>{children}</C.Provider>;
}

export function useStore(): Ctx {
  const v = useContext(C);
  if (!v) throw new Error("StoreProvider missing");
  return v;
}
