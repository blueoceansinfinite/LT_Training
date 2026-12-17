import { createContext, useContext } from "react";

/** true when the server runs with --view-only (the public site): uploads, runs, saves and retraining are refused there,
 * so the page hides those controls. The server enforces it; this only keeps the page honest. */
export const ViewOnly = createContext(false);
export const useViewOnly = () => useContext(ViewOnly);
