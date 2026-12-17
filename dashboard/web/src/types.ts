export type Lab = "behaviourism" | "cognitivism" | "constructivism";
export const LABS: Lab[] = ["behaviourism", "cognitivism", "constructivism"];
export const NAME: Record<Lab, string> = {
  behaviourism: "Behaviourism",
  cognitivism: "Cognitivism",
  constructivism: "Constructivism",
};
export const SHORT: Record<Lab, string> = { behaviourism: "BEH", cognitivism: "COG", constructivism: "CON" };
export type PerLab<T> = Record<Lab, T>;

export interface Line {
  i: number;
  start: number;
  end: number;
  speaker: string;
  text: string;
  p: PerLab<number | null>;
  thr: PerLab<number | null>;
  pred: PerLab<number>;
  human: PerLab<number | null> | null;
  cues: PerLab<string>;
  rules: string;
  highlight: [number, number][];
  gestures: string;
}

export interface LabConfig {
  text: string | null;
  video: boolean;
  threshold: number | null;
  threshold_source?: string | null;
  rules_status?: string | null;
  video_config?: string | null;
  extra_lessons?: number | null;
}

export interface Summary {
  pct_time: number;
  segments: number;
  transitions: number;
  longest_sec: number;
  lines_predicted: number;
  lines: number;
  pct_time_human: number | null;
  lines_human: number | null;
  kappa: number | null;
  f1: number | null;
}

export interface GestureTrack {
  gesture: string;
  actor: string;
  spans: [number, number][];
}

export interface Minute {
  minute: number;
  lines: number;
  means: PerLab<number | null>;
  dominant: Lab | null;
}

export interface Result {
  id: string;
  video_name: string;
  offset: number;
  duration: number;
  cv_episode: number | null;
  has_truth: boolean;
  has_video_track: boolean;
  can_teach: boolean;
  can_overlay: boolean;
  overlay_ready: boolean;
  meta: {
    transcript_source: string;
    teacher_speaker: string | null;
    offset: number;
    configs: PerLab<LabConfig>;
  };
  warnings: { label: Lab; kind: "draft" | "threshold"; text: string }[];
  lines: Line[];
  segments: PerLab<[number, number][]>;
  human_segments: PerLab<[number, number][]> | null;
  events: GestureTrack[];
  summary: PerLab<Summary>;
  con_longest: { start: number; end: number; minutes: number }[];
  minutes: Minute[];
  thresholds: PerLab<number | null>;
  speakers: string[];
  activities: Activity[];
  review: ReviewItem[];
  rules: { min_activity_sec: number; border: number; border_share: number; agree: number };
}

export interface ActivityTheory {
  mean_p: number | null;
  predicted_share: number | null;
  borderline_share: number | null;
  confidence: "clear" | "borderline";
  human_share: number | null;
  agreement: number | null;
}

export interface Activity {
  index: number;
  i0: number;
  i1: number;
  start: number;
  end: number;
  labs: Lab[];
  brief: { start: number; end: number; labs: Lab[] }[];
  lines: number;
  theories: PerLab<ActivityTheory>;
  cues: string[];
  gestures: { gesture: string; actor: string; seconds: number }[];
  human_labs: Lab[] | null;
  matches: boolean | null;
}

export type ReviewItem =
  | { id: string; kind: "borderline"; activity: number; start: number; end: number; lab: Lab; predicted: boolean; share: number }
  | { id: string; kind: "brief"; activity: number; start: number; end: number; labs: Lab[] }
  | { id: string; kind: "disagree"; activity: number; start: number; end: number; labs: Lab[] };

export interface VideoItem {
  path: string;
  name: string;
  episode: number | null;
  uploaded?: boolean;
}

export interface VideoStatus {
  processed: boolean;
  last_run: string | null;
}

export interface AppConfig {
  demo: boolean;
  view_only?: boolean;
  video_dir: string;
  video_dir_exists: boolean;
  devices: string[];
  default_teacher: string;
}

export type JobEvent =
  | { type: "progress"; step: string; frac: number; msg: string }
  | { type: "log"; msg: string }
  | { type: "done"; result: string | null }
  | { type: "error"; message: string; trace: string | null };

export interface Insights {
  text: { ngram: string; z: number }[] | null;
  video: { feature: string; OR: number; log2_OR: number | null; OR_lo: number | null; OR_hi: number | null; n_x: number }[] | null;
}

export interface Agreement {
  positives: number;
  predicted: number;
  F1: number | null;
  kappa: number | null;
}

export interface Lesson {
  key: string;
  video_name: string;
  added: string;
  lines: number;
  label_source: string;
  in_model: boolean;
  before_learning: PerLab<Agreement>;
}

/** What the drawer shows: one transcript line, or one predicted segment of one theory. */
export type DrawerItem = { kind: "line"; line: number } | { kind: "segment"; lab: Lab; start: number; end: number };
