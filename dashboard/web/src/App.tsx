import { useEffect, useState } from "react";
import { api } from "./api";
import { Drawer } from "./components/Drawer";
import { Rail } from "./components/Frame";
import { InsightsView } from "./components/Insights";
import { Workspace } from "./components/Lesson";
import { LessonsPage } from "./components/Lessons";
import { ReviewPage } from "./components/Review";
import { ErrorBox } from "./components/ui";
import { useStore } from "./store";
import type { AppConfig } from "./types";
import { ViewOnly } from "./viewOnly";

function Skeleton() {
  return (
    <>
      <div className="sk" style={{ height: 70, borderRadius: 12 }} />
      <div className="ws" aria-label="Opening the lesson">
        <div className="sk" style={{ aspectRatio: "16 / 9" }} />
        <div className="sk" style={{ height: 420 }} />
      </div>
    </>
  );
}

export function App() {
  const { res, page, loading } = useStore();
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [cfgErr, setCfgErr] = useState<string | null>(null);
  useEffect(() => {
    api.config().then(setCfg, (e) => setCfgErr(e.message));
  }, []);

  const lessonPage = page === "workspace" || page === "review";
  return (
    <ViewOnly.Provider value={!!cfg?.view_only}>
    <div className="frame">
      <Rail cfg={cfg} />
      <main className="canvas">
        {cfgErr && <ErrorBox title="The dashboard server is not answering" message={`${cfgErr}. Start it with: python dashboard/server.py`} />}
        {page === "lessons" && <LessonsPage cfg={cfg} />}
        {page === "insights" && <InsightsView />}
        {lessonPage && loading && <Skeleton />}
        {lessonPage && !loading && res && page === "workspace" && <Workspace res={res} />}
        {lessonPage && !loading && res && page === "review" && <ReviewPage res={res} />}
        {lessonPage && !loading && !res && <LessonsPage cfg={cfg} />}
      </main>
      {res && <Drawer res={res} />}
    </div>
    </ViewOnly.Provider>
  );
}
