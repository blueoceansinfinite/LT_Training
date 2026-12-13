"""All paths, constants, model names and thresholds.

Anything marked  # GUESS - tune  is a starting value, not a fact about the data.
Paths can be overridden with environment variables (useful on the Windows GPU box), e.g.
    set LT_EXCEL=D:\\kviiisc_mp4data_48epi\\kviisc_48epi_compress\\transcription.xlsx
    set LT_VIDEO_DIR=D:\\kviiisc_mp4data_48epi\\kviisc_48epi_compress
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Machine-specific paths live in ROOT/local.env (gitignored), one KEY=VALUE per line, e.g.
#   LT_EXCEL=D:\kviiisc_mp4data_48epi\kviisc_48epi_compress\transcription.xlsx
# Real environment variables win over local.env.
_le = ROOT / "local.env"
if _le.exists():
    for _line in _le.read_text(encoding="utf-8-sig").splitlines():      # -sig: Notepad/PowerShell BOM
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"'))

# Windows consoles default to cp1252: never crash on a non-ASCII title or transcript line.
import sys as _sys  # noqa: E402
for _s in (_sys.stdout, _sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def _p(env, default):
    return Path(os.environ.get(env, default))


# ---------- paths ----------
DATA_DIR = _p("LT_DATA_DIR", ROOT / "data")
EXCEL_PATH = _p("LT_EXCEL", DATA_DIR / "transcription.xlsx")
SHEET_NAME = os.environ.get("LT_SHEET") or None     # None = first sheet that has a 'Transcript' header
EPISODE_MAP = _p("LT_EPISODE_MAP", DATA_DIR / "episode_map.csv")
VIDEO_DIR = _p("LT_VIDEO_DIR", DATA_DIR / "videos")
VIDEO_NAME_PATTERN = "{episode_id}.mp4"               # videos on the GPU box are 1.mp4 ... 48.mp4
RULES_DIR = _p("LT_RULES_DIR", ROOT / "rules")
WORK = _p("LT_WORK", ROOT / "work")

LINES_PARQUET = WORK / "lines.parquet"
DATASET_PARQUET = WORK / "dataset.parquet"
REPORTS = WORK / "reports"
PREDS = WORK / "preds"
LOGS = WORK / "logs"

# ---------- task ----------
LABELS = ["behaviourism", "cognitivism", "constructivism"]
SHORT = {"behaviourism": "BEH", "cognitivism": "COG", "constructivism": "CON"}
N_EPISODES_EXPECTED = 48
N_FOLDS = 6
SEED = 42
HIDESIGN_IDS: list = []          # episode_ids of the Hi-Design class (parked); also via is_hidesign in episode_map

# ---------- ingest ----------
MAX_LINE_SEC = 20                # end = min(next start, start + MAX_LINE_SEC)
LAST_LINE_SEC = 5                # last line / out-of-order next start -> start + 5 s
GAP_FLAG_SEC = 60                # report gaps larger than this
RESET_PREV_MIN_SEC = 120         # GUESS - tune: a "timestamp reset" = previous start >= this ...
RESET_CUR_MAX_SEC = 90           # GUESS - tune: ... and current start <= this
LABEL_BLANK_AS = 0               # GUESS - tune: blank LT cell on a coded line counts as 0 (reported per episode)
KEEP_INLINE_ANNOTATIONS_IN_TEXT = False
DEFAULT_TEACHER_SPEAKER = "Speaker1"

# ---------- dataset / prompts ----------
CONTEXT = 5                      # lines of context before/after the target
# Brief says 1536, but the draft rule JSONs alone render to ~1.6k tokens (BEH zero-shot) and ~2.9k with all
# few-shot examples (word-count estimate; smoke test prints exact Qwen counts). 1536 cannot hold COG few-shot
# even after every allowed drop. GUESS - tune after the smoke test:
MAX_PROMPT_TOKENS = int(os.environ.get("LT_MAX_PROMPT_TOKENS", 2048))              # LoRA prompts (rules + context)
MAX_PROMPT_TOKENS_INFER = int(os.environ.get("LT_MAX_PROMPT_TOKENS_INFER", 3072))  # zero/few-shot/RAG scoring
K_PER_CLASS = 4                  # RAG examples per class
FEWSHOT_RAG_FIXED_PER_CLASS = 2  # fewshot_rag_rules: fixed rule-file examples per class (in the cached prefix)
FEWSHOT_RAG_K = 2                # fewshot_rag_rules: retrieved examples per class (fits MAX_PROMPT_TOKENS_INFER)
RAG_MAX_PER_EPISODE = 2          # GUESS - tune: neighbours from one episode are near-duplicates of one chunk
MIN_FEWSHOT_PER_CLASS = 2        # trimming never goes below this
N_MINED_CUES = 15                # GUESS - tune: fold-mined cue phrases appended to the prompt (rules+mined configs)

# ---------- mining ----------
MIN_EPISODE_SUPPORT = 5          # n-gram must occur in >= 5 episodes
NGRAM_MAX = 3
MINING_PRIOR_SCALE = 0.01        # GUESS - tune: informative Dirichlet prior strength (Monroe et al. 2008)

# ---------- models ----------
LLM = "Qwen/Qwen2.5-14B-Instruct"
LLM_FALLBACK = "Qwen/Qwen2.5-7B-Instruct"
EMB = "BAAI/bge-base-en-v1.5"

# ---------- LoRA ----------
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_BS = 1                      # RTX 4090 24 GB, shared GPU: start at bs 1-2 (brief); measure in smoke test
LORA_ACCUM = 32                  # effective batch 32
LORA_LR = 1e-4
LORA_EPOCHS = 1
LORA_MAX_POS_WEIGHT = 5.0        # mild class reweighting: w1 = min(sqrt(neg/pos), this)
LORA_MAX_TRAIN = 0               # 0 = all training lines; e.g. 6000 = stratified subsample (rare positives kept)
MAX_GPU_MEM = "20GiB"            # GPU is shared; leave headroom
# Plain (non-prefix-cached) scoring: padded tokens per forward pass. bs 8 x ~3k tokens OOMed at a 17 GiB cap on the
# RTX 4090 (14B 4-bit). 6144 = 2 full 3072-token prompts. GUESS - tune with the smoke test's peak memory.
PLAIN_BATCH_TOKENS = int(os.environ.get("LT_PLAIN_BATCH_TOKENS", 6144))

# ---------- video (later milestones) ----------
VIDEO_FPS = 2
POSE_WEIGHTS = "yolo11m-pose.pt"
POSE_IMGSZ = 1280
LINE_PAD_SEC = 1
ACTIVITY_WIN_SEC = 30
GROUP_ONSET_SEC = 120            # GUESS - tune: group clusters within this many s after mass movement = groups formed
GROUP_CHANGE_SEC = 60            # GUESS - tune: group_rise compares group share in the next vs previous N s

# ---------- A/V alignment (M1) ----------
ALIGN_DIR = WORK / "align"
ASR_MODEL = "large-v3"           # faster-whisper
# Decoding options shared by every faster-whisper call (alignment check + dashboard transcription).
# condition_on_previous_text=False: with the default (True) a hallucinated "Thank you." on the silent lesson start is
# fed back as the prompt and repeated for the whole window (lesson 46: 0 real words, 0 alignment matches).
ASR_DECODE = dict(language="en", vad_filter=True, beam_size=5, condition_on_previous_text=False)
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"   # dashboard, no sheet; gated: needs HF_TOKEN
ALIGN_WINDOW_SEC = 45            # GUESS - tune: short ASR clips; 300 s windows of this far-field audio came back
ALIGN_N_WINDOWS = 10             #   near-empty with large-v3/turbo/small (DEVLOG 2026-12-13); clips spread evenly
ALIGN_MATCH_MARGIN = 60          # GUESS - tune: a line is compared only with ASR from its own window, +- this many s
                                 #   (so offsets larger than this cannot be found)
ALIGN_MIN_RATIO = 80             # rapidfuzz token_set_ratio threshold (brief)
ALIGN_MIN_WORDS = 4              # GUESS - tune: shorter lines match anything
ALIGN_FLAG_OFFSET = 2.0          # flag |offset| > 2 s
ALIGN_FLAG_DRIFT = 1.0           # flag drift > 1 s per 10 min
ALIGN_MIN_MATCHES = 10
ALIGN_N_CLIPS = 5                # 10-s subtitle clips per episode for eyeballing
# offset convention everywhere: video_time = transcript_time + offset_sec

# ---------- pose / gestures (M5) ----------
POSE_DIR = WORK / "pose"
GESTURE_DIR = WORK / "gestures"
POSE_CONF = 0.25                 # GUESS - tune: person detection threshold
POSE_TRACKER = "bytetrack.yaml"
POSE_PART_SEC = 300              # checkpoint: one parquet part per 5 min of video
POSE_MAX_W = 1280                # ffmpeg downscales frames to this width before YOLO (imgsz is 1280 anyway)
OBJ_WEIGHTS = "yolo11m.pt"       # optional COCO object pass
OBJ_FPS = 0.5
OBJECT_CLASSES = {39: "bottle", 56: "chair", 63: "laptop", 67: "cell_phone", 73: "book"}
GESTURES_JSON = _p("LT_GESTURES_JSON", ROOT / "rules" / "gestures.json")   # read like the rule JSONs
TEACHER_ROI = DATA_DIR / "teacher_roi.csv"   # optional manual teacher pick: video_id,t,x,y (x,y in 0-1)
VIDEO_FEATURES = WORK / "video_features.parquet"

# ---------- fusion / final models / dashboard (M7-M8) ----------
HMM_MIN_PROB = 1e-4
ROLL_LINES = 2                   # rolling mean over +-2 lines
FINAL_DIR = WORK / "final"       # models trained on all 48 episodes (dashboard only, never evaluated)
INFER_DIR = WORK / "infer"       # dashboard cache, one folder per video hash
TRANSCRIBE_MODULE = os.environ.get("LT_TRANSCRIBE_PY", "")   # path to the existing transcribe.py (optional)
