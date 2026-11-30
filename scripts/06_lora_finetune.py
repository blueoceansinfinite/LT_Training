"""QLoRA fine-tune Qwen for ONE LT on the training folds, then score the held-out fold.
Prompt = approved rules + context (no examples), built within MAX_PROMPT_TOKENS (never truncated).
Loss = 2-way cross-entropy on the '0'/'1' logits at the generation position, mild class reweighting.

Fixes vs. the draft: budgeted prompts (no right-truncation), last partial accumulation group is stepped,
correct step count, logged loss = mean over the step's micro-batches, one training episode held out for
validation (best adapter kept), adapter + config + rule hash saved, resumable per fold, GPU memory cap.

  python scripts/06_lora_finetune.py --label constructivism --fold 0
  python scripts/06_lora_finetune.py --label constructivism --fold 0 --limit_train 500 --log_micro   # smoke
"""
import argparse
import json
import math
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import add_gpu_args, get_logger, load_dataset
from lt.dataset import train_test_idx
from lt.lora import accumulation_groups, choose_val_episode, class_weights, total_steps
from lt.preds import done_folds, save_preds
from lt.prompts import PromptBuilder
from lt.rules import load_rules, rule_meta

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True, choices=C.LABELS)
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--epochs", type=int, default=C.LORA_EPOCHS)
ap.add_argument("--accum", type=int, default=C.LORA_ACCUM)
ap.add_argument("--lr", type=float, default=C.LORA_LR)
ap.add_argument("--limit_train", type=int, default=0)
ap.add_argument("--val_limit", type=int, default=400, help="validation lines (fixed subset of the held-out episode)")
ap.add_argument("--eval_every", type=int, default=25, help="optimizer steps between validation passes")
ap.add_argument("--log_micro", action="store_true", help="log every micro-batch loss (smoke test)")
ap.add_argument("--no_score", action="store_true", help="train only (smoke)")
ap.add_argument("--model", default=C.LLM)
ap.add_argument("--out_dir", default=str(C.WORK))
ap.add_argument("--force", action="store_true")
add_gpu_args(ap, bs_default=C.LORA_BS)
a = ap.parse_args()

out = Path(a.out_dir)
tag = "lora_rules"
adir = out / "adapters" / f"{a.label}_f{a.fold}_{tag}"
log = get_logger(f"lora_{a.label}_f{a.fold}")
df = load_dataset()
tr_all, te = train_test_idx(df, a.fold, a.label)
if not a.force and not a.no_score and (adir / "done.json").exists() and a.fold in done_folds(out / "preds", a.label, tag, {a.fold: len(te)}):
    log.info(f"{adir} done and fold scored; skipping (use --force to redo)")
    raise SystemExit(0)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from transformers import get_cosine_schedule_with_warmup  # noqa: E402

from lt.llm import counter, encode, load_llm, peak_mem_gib, renderer, score  # noqa: E402

torch.manual_seed(C.SEED)
rules = load_rules(a.label, allow_draft=a.allow_draft)
val_ep = choose_val_episode(df, tr_all, a.label)
ep = df.episode_id.to_numpy()
tr = tr_all[ep[tr_all] != val_ep]
va = tr_all[ep[tr_all] == val_ep]
if a.limit_train:
    tr = np.sort(np.random.default_rng(C.SEED).choice(tr, min(a.limit_train, len(tr)), replace=False))
va = np.sort(np.random.default_rng(C.SEED).choice(va, min(a.val_limit, len(va)), replace=False))
y = df[a.label].to_numpy().astype(float)
log.info(f"{a.label} fold {a.fold}: train {len(tr)} lines (pos {int(y[tr].sum())}), val episode {val_ep} "
         f"({len(va)} lines, pos {int(y[va].sum())}), test {len(te)}")

tok, model, ids = load_llm(a.model, a.device, a.max_gpu_mem)
render, count = renderer(tok), counter(tok)
builder = PromptBuilder(rules, render, count, C.MAX_PROMPT_TOKENS)
rows = list(df.itertuples(index=False))


def prompts_for(idx):
    ps, drops = [], 0
    for i in idx:
        p, info = builder.build(rows[i])
        assert info["n_tokens"] <= C.MAX_PROMPT_TOKENS
        ps.append(p)
        drops += bool(info["dropped"])
    return ps, drops


t0 = time.time()
tr_prompts, tr_drops = prompts_for(tr)
va_prompts, _ = prompts_for(va)
log.info(f"built prompts in {time.time() - t0:.0f}s; {tr_drops}/{len(tr)} train prompts trimmed to fit "
         f"{C.MAX_PROMPT_TOKENS} tokens")

model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(r=C.LORA_R, lora_alpha=C.LORA_ALPHA, lora_dropout=C.LORA_DROPOUT,
                                         task_type="CAUSAL_LM", target_modules=C.LORA_TARGETS))
model.config.use_cache = False
w = torch.tensor(class_weights(y[tr], C.LORA_MAX_POS_WEIGHT), device=model.device)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
n_total = total_steps(len(tr), a.bs, a.accum, a.epochs)
sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * n_total)), n_total)
ytr = torch.tensor(y[tr].astype(int), device=model.device)
yva = y[va].astype(int)


def logits01(batch_prompts):
    enc = encode(tok, batch_prompts, model.device, C.MAX_PROMPT_TOKENS)
    return model(**enc, logits_to_keep=1).logits[:, -1, :][:, list(ids)].float()


def val_loss():
    model.eval()
    with torch.no_grad():
        losses = []
        for s in range(0, len(va_prompts), a.bs):
            lg = logits01(va_prompts[s:s + a.bs])
            losses.append(F.cross_entropy(lg, torch.tensor(yva[s:s + a.bs], device=model.device), reduction="sum").item())
    model.train()
    return sum(losses) / max(len(va_prompts), 1)


adir.mkdir(parents=True, exist_ok=True)
hist = dict(step=[], train_loss=[], val_loss=[], micro=[])
best = math.inf
step = 0
model.train()
t0 = time.time()
for epoch in range(a.epochs):
    perm = np.random.default_rng(C.SEED + epoch).permutation(len(tr))
    micro = [perm[s:s + a.bs] for s in range(0, len(perm), a.bs)]
    pos = 0
    for gsize in accumulation_groups(len(micro), a.accum):
        group_loss = 0.0
        for idx in micro[pos:pos + gsize]:
            lg = logits01([tr_prompts[j] for j in idx])
            loss = F.cross_entropy(lg, ytr[idx], weight=w)
            (loss / gsize).backward()
            group_loss += loss.item() / gsize
            if a.log_micro:
                hist["micro"].append(loss.item())
                log.info(f"  micro {len(hist['micro'])} loss {loss.item():.4f}")
        pos += gsize
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        hist["step"].append(step)
        hist["train_loss"].append(group_loss)
        if step % a.eval_every == 0 or step == n_total:
            vl = val_loss()
            hist["val_loss"].append((step, vl))
            if vl < best:
                best = vl
                model.save_pretrained(adir / "best")
            log.info(f"epoch {epoch} step {step}/{n_total} train {group_loss:.4f} val {vl:.4f} (best {best:.4f}) "
                     f"{(time.time() - t0) / step:.1f}s/step peak {peak_mem_gib()} GiB")
        elif step % 5 == 0:
            log.info(f"epoch {epoch} step {step}/{n_total} train {group_loss:.4f} {(time.time() - t0) / step:.1f}s/step")

train_sec = time.time() - t0
cfg = dict(label=a.label, fold=a.fold, model=a.model, val_episode=val_ep, n_train=len(tr), n_val=len(va),
           bs=a.bs, accum=a.accum, epochs=a.epochs, lr=a.lr, steps=step, lora_r=C.LORA_R, lora_alpha=C.LORA_ALPHA,
           class_weights=w.tolist(), max_prompt_tokens=C.MAX_PROMPT_TOKENS, best_val_loss=best,
           train_sec=train_sec, sec_per_step=train_sec / max(step, 1), peak_gpu_gib=peak_mem_gib(),
           train_prompts_trimmed=tr_drops, **rule_meta(rules))
(adir / "config.json").write_text(json.dumps(cfg, indent=1))
(adir / "history.json").write_text(json.dumps(hist))

if not a.no_score:
    # score the test fold with the best adapter
    if (adir / "best").exists():
        model.load_adapter(str(adir / "best"), adapter_name="best")
        model.set_adapter("best")
    model.config.use_cache = True
    te_prompts, te_drops = prompts_for(te)
    t1 = time.time()
    p = score(model, tok, te_prompts, ids, C.MAX_PROMPT_TOKENS, max(a.bs, 2))
    preds = pd.DataFrame(dict(line_id=df.line_id.to_numpy()[te], fold=a.fold, y=y[te].astype(int), p=p))
    save_preds(out / "preds", a.label, tag, preds,
               meta=dict(**rule_meta(rules), model=a.model, folds={a.fold: dict(cfg, score_sec=time.time() - t1,
                                                                                  test_prompts_trimmed=te_drops)}))
    (adir / "done.json").write_text(json.dumps(dict(scored=len(te), time=time.time())))
log.info(f"done: {adir}")
