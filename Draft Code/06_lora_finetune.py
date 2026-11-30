"""QLoRA fine-tune Qwen for ONE label on the train folds, then score the held-out fold.
Prompt = codebook + context (+ YOLO text), no few-shot examples. Loss = 2-way CE on the '0'/'1' tokens.

  python 06_lora_finetune.py --label constructivism --fold 0
  python 06_lora_finetune.py --label constructivism --fold 0 --yolo
"""
import argparse
import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import get_cosine_schedule_with_warmup
from utils import *

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True, choices=LABELS)
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--yolo", action="store_true")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--limit_train", type=int, default=0)
a = ap.parse_args()

torch.manual_seed(0)
df = load_lines()
y = df[a.label].values
rows = list(df.itertuples())
tr = np.where(df.fold.values != a.fold)[0]
te = np.where(df.fold.values == a.fold)[0]
if a.limit_train:
    tr = np.random.default_rng(0).choice(tr, a.limit_train, replace=False)

tok, model, ids = load_llm()
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.config.use_cache = False

tr_prompts = [make_prompt(tok, rows[i], a.label, (), a.yolo) for i in tr]
pos = y[tr].mean()
w = torch.tensor([1.0, min(((1 - pos) / max(pos, 1e-6)) ** 0.5, 5.0)], device=model.device)  # mild reweighting

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
total = a.epochs * math.ceil(len(tr) / (a.bs * a.accum))
sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)

model.train()
step = 0
for ep in range(a.epochs):
    perm = np.random.default_rng(ep).permutation(len(tr))
    for b, s in enumerate(range(0, len(perm), a.bs)):
        idx = perm[s:s + a.bs]
        enc = tok([tr_prompts[j] for j in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=1536).to(model.device)
        tgt = torch.tensor(y[tr][idx], device=model.device)
        lg = model(**enc, logits_to_keep=1).logits[:, -1, :][:, list(ids)].float()
        loss = F.cross_entropy(lg, tgt, weight=w) / a.accum
        loss.backward()
        if (b + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"epoch {ep} step {step}/{total} loss {loss.item() * a.accum:.4f}", flush=True)

tag = "lora" + ("+yolo" if a.yolo else "")
model.save_pretrained(WORK / f"adapter_{a.label}_f{a.fold}_{tag}")
model.eval()
te_prompts = [make_prompt(tok, rows[i], a.label, (), a.yolo) for i in te]
p = score(model, tok, te_prompts, ids, a.bs)
save_preds(a.label, tag, pd.DataFrame(dict(line_id=df.line_id.values[te], fold=a.fold, y=y[te], p=p)))
