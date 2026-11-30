from pathlib import Path

# ---------- paths ----------
DATA_CSV = Path("data/lines.csv")      # one row per coded line (see README)
VIDEO_DIR = Path("data/videos")        # <video_id>.mp4  (file stem must equal video_id in the CSV)
WORK = Path("work")
WORK.mkdir(exist_ok=True)

# ---------- task ----------
LABELS = ["behaviourism", "cognitivism", "constructivism"]
N_FOLDS = 6            # grouped by video (48 videos -> 8 per fold)
CONTEXT = 3            # lines of context before/after the target line
K_PER_CLASS = 4        # RAG / few-shot examples per class (so 2*K total)

# ---------- models ----------
LLM = "Qwen/Qwen2.5-14B-Instruct"
EMB = "BAAI/bge-base-en-v1.5"
YOLO_WEIGHTS = "yolov8m.pt"
YOLO_STEP_SEC = 5      # run YOLO on one frame every N seconds
YOLO_IMGSZ = 1280      # classroom wide shots have small people -> larger input

# ---------- codebook ----------
# REPLACE these with the exact definitions your human coders used.
CODEBOOK = {
    "behaviourism": (
        "Learning as a change in observable behaviour shaped by stimulus-response, repetition and drill, "
        "reinforcement (praise, rewards, correction, punishment), teacher-directed instruction, "
        "rote memorisation, recall of the single correct answer, commands and compliance."
    ),
    "cognitivism": (
        "Learning as internal mental information processing: explaining concepts, activating prior knowledge, "
        "organising or chunking information, using diagrams/mnemonics/examples, prompting students to reason, "
        "compare, recall or reflect on their thinking so that they build schemas and understanding."
    ),
    "constructivism": (
        "Learners actively construct knowledge through exploration, discussion, collaboration, problem solving, "
        "authentic or open-ended tasks, student-generated ideas and peer interaction; the teacher acts as a "
        "facilitator rather than the sole source of answers."
    ),
}
