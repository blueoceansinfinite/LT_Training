import json
import numpy as np
import pandas as pd
import torch
from config import *

SYSTEM = ("You are an expert coder of classroom discourse. You label ONE utterance from a classroom video "
          "transcript for ONE learning theory at a time, following the codebook definition exactly.")


def load_lines():
    return pd.read_pickle(WORK / "lines.pkl")


def fmt_line(speaker, text):
    return f"{speaker}: {text}" if speaker else text


# ---------- vision text ----------
_cache = {}


def yolo_text(video_id, start, end):
    if video_id not in _cache:
        p = WORK / "yolo" / f"{video_id}.json"
        _cache[video_id] = json.load(open(p)) if p.exists() else []
    fr = _cache[video_id]
    if not fr:
        return "no visual information available."
    half = YOLO_STEP_SEC / 2
    sel = [f for f in fr if start - half <= f["t"] <= end + half]
    if not sel:
        sel = [min(fr, key=lambda f: abs(f["t"] - (start + end) / 2))]
    med = lambda k: float(np.median([f[k] for f in sel]))
    n, st, gr, spread = round(med("n_persons")), round(med("n_standing")), round(med("n_groups")), med("x_spread")
    objs = {}
    for f in sel:
        for k, v in f["objects"].items():
            objs[k] = max(objs.get(k, 0), v)
    s = f"{n} people visible ({st} standing, {n - st} seated); "
    s += (f"{gr} tight cluster(s) of 2+ people (possible group work); " if gr else "no tight clusters of people; ")
    s += "people spread widely across the room." if spread > 0.25 else "people concentrated in one area."
    if objs:
        s += " Objects: " + ", ".join(f"{k} x{v}" for k, v in objs.items()) + "."
    return s


# ---------- prompt ----------
def make_prompt(tok, row, label, examples=(), vision=False):
    u = [f"TASK: decide whether the TARGET line shows **{label}**.",
         f"Definition of {label}: {CODEBOOK[label]}",
         "1 = clearly present in the TARGET line, 0 = not present. Ignore the other theories."]
    if examples:
        u.append("Labelled examples:\n" + "\n".join(f'- "{t}" -> {y}' for t, y in examples))
    if row.ctx_before:
        u.append("Previous lines:\n" + row.ctx_before)
    u.append("TARGET: " + fmt_line(row.speaker, row.text))
    if row.ctx_after:
        u.append("Following lines:\n" + row.ctx_after)
    if vision:
        u.append("Video scene at this moment (automatic detector, may be imperfect): "
                 + yolo_text(row.video_id, row.start, row.end))
    u.append("Answer with a single digit: 1 or 0.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(u)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------- retrieval ----------
def retrieve(E, te, tr, ytr, k):
    """For each test line: top-k most similar TRAIN lines of class 0 and of class 1
    (train videos only -> no leakage). Returned ascending by similarity (most similar last)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Q, C = torch.tensor(E[te], device=dev), torch.tensor(E[tr], device=dev)
    sims = Q @ C.T
    picks = []
    for c in (0, 1):
        m = torch.tensor(ytr == c, device=dev)
        v, ix = sims[:, m].topk(min(k, int(m.sum())), dim=1)
        picks.append((v.cpu().numpy(), tr[ytr == c][ix.cpu().numpy()]))
    out = []
    for i in range(len(te)):
        items = [(picks[c][0][i][j], int(picks[c][1][i][j]), c) for c in (0, 1) for j in range(picks[c][0].shape[1])]
        items.sort(key=lambda x: x[0])
        out.append([(ix, c) for _, ix, c in items])
    return out


# ---------- model ----------
def load_llm():
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(LLM, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(LLM, quantization_config=bnb, device_map="auto",
                                                 torch_dtype=torch.bfloat16)
    ids = (tok.encode("0", add_special_tokens=False)[0], tok.encode("1", add_special_tokens=False)[0])
    return tok, model, ids


@torch.no_grad()
def score(model, tok, prompts, ids, bs=4):
    """P(answer == '1') from the next-token logits of the digits '0' and '1'."""
    res = np.zeros(len(prompts))
    order = np.argsort([len(p) for p in prompts])
    for i in range(0, len(prompts), bs):
        idx = order[i:i + bs]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True).to(model.device)
        lg = model(**enc, logits_to_keep=1).logits[:, -1, :][:, list(ids)].float()
        res[idx] = torch.softmax(lg, -1)[:, 1].cpu().numpy()
        if (i // bs) % 50 == 0:
            print(f"  scored {i}/{len(prompts)}", flush=True)
    return res


def save_preds(label, cfg, new):
    d = WORK / "preds"
    d.mkdir(exist_ok=True)
    f = d / f"{label}__{cfg}.csv"
    if f.exists():
        old = pd.read_csv(f)
        new = pd.concat([old[~old.fold.isin(new.fold.unique())], new])
    new.sort_values("line_id").to_csv(f, index=False)
