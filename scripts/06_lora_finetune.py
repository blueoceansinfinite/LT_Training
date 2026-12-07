"""QLoRA fine-tune Qwen for ONE LT on the training folds, then score the held-out fold.
Prompt = approved rules + context (no examples), built within MAX_PROMPT_TOKENS (never truncated).
Loss = 2-way cross-entropy on the '0'/'1' logits at the generation position, mild class reweighting.

vs. the draft: budgeted prompts (no right-truncation); the last partial accumulation group is stepped; correct
step count; logged loss = mean over the step's micro-batches; one training episode held out for validation;
adapter + config + rule hash saved; resumable per fold AND mid-fold (checkpoint every --ckpt_every steps);
GPU memory cap; no fp32 up-cast of embeddings/lm_head (saves ~3 GB on 14B); length-grouped batches;
optional subsampling (--max_train); prefix-KV-cached scoring.

  python scripts/06_lora_finetune.py --label constructivism --fold 0
  python scripts/06_lora_finetune.py --label constructivism --fold 0 --limit_train 500 --log_micro   # smoke
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import add_gpu_args, get_logger, load_dataset, refuse_mixed
from lt.dataset import train_test_idx
from lt.lora import (accumulation_groups, choose_val_episode, class_weights, eval_every, length_grouped_batches,
                     subsample_train, total_steps)
from lt.preds import done_folds, save_preds, setting_conflicts
from lt.prompts import PromptBuilder
from lt.rules import load_rules, rule_meta

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True, choices=C.LABELS)
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--epochs", type=int, default=C.LORA_EPOCHS)
ap.add_argument("--accum", type=int, default=C.LORA_ACCUM)
ap.add_argument("--lr", type=float, default=C.LORA_LR)
ap.add_argument("--limit_train", type=int, default=0, help="random subset (smoke tests)")
ap.add_argument("--max_train", type=int, default=C.LORA_MAX_TRAIN, help="stratified subsample keeping rare positives")
ap.add_argument("--compact_rules", action="store_true", help="always drop method_table + subject_patterns (shorter, faster)")
ap.add_argument("--val_limit", type=int, default=200, help="validation lines (fixed subset of the held-out episode)")
ap.add_argument("--val_episode", type=int, default=None, help="override the automatic validation episode")
ap.add_argument("--n_evals", type=int, default=8, help="validation passes per run")
ap.add_argument("--ckpt_every", type=int, default=25, help="optimizer steps between resume checkpoints")
ap.add_argument("--ckpt_minutes", type=float, default=10, help="also checkpoint at least this often (wall clock)")
ap.add_argument("--stop_after_steps", type=int, default=0, help="testing: stop early (leaves a checkpoint)")
ap.add_argument("--log_micro", action="store_true", help="log every micro-batch loss (smoke test)")
ap.add_argument("--score_bs", type=int, default=8, help="batch size for scoring the test fold")
ap.add_argument("--no_score", action="store_true", help="train only (smoke)")
ap.add_argument("--model", default=C.LLM)
ap.add_argument("--out_dir", default=str(C.WORK))
ap.add_argument("--force", action="store_true", help="ignore finished results and checkpoints")
add_gpu_args(ap, bs_default=C.LORA_BS)
a = ap.parse_args()

out = Path(a.out_dir)
tag = "lora_rules" + ("_compact" if a.compact_rules else "")
adir = out / "adapters" / f"{a.label}_f{a.fold}_{tag}"
ck = adir / "ckpt"
log = get_logger(f"lora_{a.label}_f{a.fold}")
df = load_dataset()
tr_all, te = train_test_idx(df, a.fold, a.label)
if not a.force and not a.no_score and (adir / "done.json").exists() and \
        a.fold in done_folds(out / "preds", a.label, tag, {a.fold: len(te)}):
    log.info(f"{adir} done and fold scored; skipping (use --force to redo)")
    raise SystemExit(0)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict  # noqa: E402
from transformers import get_cosine_schedule_with_warmup  # noqa: E402

from lt import progress  # noqa: E402
from lt.llm import counter, encode, load_llm, peak_mem_gib, renderer  # noqa: E402
from lt.prompting import chunked_score  # noqa: E402

torch.manual_seed(C.SEED)
rules = load_rules(a.label, allow_draft=a.allow_draft)
refuse_mixed(setting_conflicts(out / "preds", a.label, tag,
                               dict(model=a.model, max_train=a.max_train, epochs=a.epochs, accum=a.accum, lr=a.lr,
                                    bs=a.bs, compact_rules=a.compact_rules, max_prompt_tokens=C.MAX_PROMPT_TOKENS,
                                    lora_r=C.LORA_R, lora_alpha=C.LORA_ALPHA, **rule_meta(rules)),
                               skip_folds=[a.fold]),
             log, a.allow_mixed, f"{a.label} {tag} fold {a.fold}")
val_ep = a.val_episode if a.val_episode is not None else choose_val_episode(df, tr_all, a.label)
ep = df.episode_id.to_numpy()
assert val_ep in set(ep[tr_all]), f"validation episode {val_ep} is not a training episode of fold {a.fold}"
tr = tr_all[ep[tr_all] != val_ep]
va = tr_all[ep[tr_all] == val_ep]
if a.limit_train:
    tr = np.sort(np.random.default_rng(C.SEED).choice(tr, min(a.limit_train, len(tr)), replace=False))
tr = subsample_train(df, tr, a.label, a.max_train, C.SEED)
va = np.sort(np.random.default_rng(C.SEED).choice(va, min(a.val_limit, len(va)), replace=False))
y = df[a.label].to_numpy().astype(float)
select_best = bool(y[va].sum() > 0)
log.info(f"{a.label} fold {a.fold}: train {len(tr)} lines (pos {int(y[tr].sum())}), val episode {val_ep} "
         f"({len(va)} lines, pos {int(y[va].sum())}), test {len(te)}"
         + ("" if select_best else " | val has NO positives: val loss is monitored only, final adapter is kept"))

tok, model, ids = load_llm(a.model, a.device, a.max_gpu_mem, a.quant)
render, count = renderer(tok), counter(tok)
builder = PromptBuilder(rules, render, count, C.MAX_PROMPT_TOKENS,
                        force_drop=("method_table", "subject_patterns") if a.compact_rules else ())
rows = list(df.itertuples(index=False))


def prompts_for(idx):
    ps, infos = [], []
    for i in idx:
        p, info = builder.build(rows[i])
        ps.append(p)
        infos.append(info)
    return ps, infos


t0 = time.time()
tr_prompts, tr_infos = prompts_for(tr)
va_prompts, _ = prompts_for(va)
tr_len = [i["n_tokens"] for i in tr_infos]
tr_drops = sum(bool([d for d in i["dropped"] if not d.startswith("forced")]) for i in tr_infos)
log.info(f"built prompts in {time.time() - t0:.0f}s; tokens mean {np.mean(tr_len):.0f} max {max(tr_len)}; "
         f"{tr_drops}/{len(tr)} trimmed to fit {C.MAX_PROMPT_TOKENS}")

# No prepare_model_for_kbit_training: it up-casts embeddings and lm_head to fp32 (~3 GB extra on 14B).
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=C.LORA_R, lora_alpha=C.LORA_ALPHA, lora_dropout=C.LORA_DROPOUT,
                                         task_type="CAUSAL_LM", target_modules=C.LORA_TARGETS))
model.config.use_cache = False
w = torch.tensor(class_weights(y[tr], C.LORA_MAX_POS_WEIGHT), device=model.device)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
n_total = total_steps(len(tr), a.bs, a.accum, a.epochs)
sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * n_total)), n_total)
ytr = torch.tensor(y[tr].astype(int), device=model.device)
yva = y[va].astype(int)
ev_every = eval_every(n_total, a.n_evals)


def logits01(batch_prompts):
    enc = encode(tok, batch_prompts, model.device, C.MAX_PROMPT_TOKENS)
    return model(**enc, logits_to_keep=1).logits[:, -1, :][:, list(ids)].float()


def val_loss():
    model.eval()
    with torch.no_grad():
        tot = 0.0
        for s in range(0, len(va_prompts), max(a.bs, 2)):
            lg = logits01(va_prompts[s:s + max(a.bs, 2)])
            tot += F.cross_entropy(lg, torch.tensor(yva[s:s + max(a.bs, 2)], device=model.device), reduction="sum").item()
    model.train()
    return tot / max(len(va_prompts), 1)


RUN = f"lora__{a.label}__f{a.fold}__{tag}"


def save_ckpt(state):
    ck.mkdir(parents=True, exist_ok=True)
    torch.save(dict(adapter=get_peft_model_state_dict(model), opt=opt.state_dict(), sched=sched.state_dict(),
                    state=state, n_total=n_total, n_train=len(tr)), ck / "ckpt.pt.tmp")
    (ck / "ckpt.pt.tmp").replace(ck / "ckpt.pt")              # atomic: a crash never leaves a broken checkpoint
    log.info(f"checkpoint saved at step {state['step']}/{n_total}")


adir.mkdir(parents=True, exist_ok=True)
state = dict(epoch=0, group=0, step=0, best=math.inf, hist=dict(step=[], train_loss=[], val_loss=[], micro=[]))
if (ck / "ckpt.pt").exists() and not a.force:
    c = torch.load(ck / "ckpt.pt", map_location=model.device, weights_only=False)
    if c["n_total"] == n_total and c["n_train"] == len(tr):
        set_peft_model_state_dict(model, c["adapter"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        state = c["state"]
        log.info(f"resumed from checkpoint at step {state['step']}/{n_total}")
    else:
        log.info("checkpoint does not match this run's settings; starting over")
hist = state["hist"]
model.train()
t0 = time.time()
last_ckpt = time.time()
steps_this_run = 0
stopped = False


def train():
    global steps_this_run, stopped, last_ckpt
    for epoch in range(state["epoch"], a.epochs):
        micro = length_grouped_batches(tr_len, a.bs, C.SEED + epoch)
        groups = accumulation_groups(len(micro), a.accum)
        starts = np.r_[0, np.cumsum(groups)[:-1]] if groups else []
        for g in range(state["group"] if epoch == state["epoch"] else 0, len(groups)):
            gsize, pos = groups[g], int(starts[g])
            group_loss = 0.0
            for idx in micro[pos:pos + gsize]:
                lg = logits01([tr_prompts[j] for j in idx])
                loss = F.cross_entropy(lg, ytr[idx], weight=w)
                (loss / gsize).backward()
                group_loss += loss.item() / gsize
                if a.log_micro:
                    hist["micro"].append(loss.item())
                    log.info(f"  micro {len(hist['micro'])} loss {loss.item():.4f}")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            state["step"] += 1
            steps_this_run += 1
            step = state["step"]
            hist["step"].append(step)
            hist["train_loss"].append(group_loss)
            sps = (time.time() - t0) / steps_this_run
            eta = progress.fmt_eta(sps * (n_total - step))
            vl = None
            if step % ev_every == 0 or step == n_total:
                vl = val_loss()
                hist["val_loss"].append((step, vl))
                if select_best and vl < state["best"]:
                    state["best"] = vl
                    model.save_pretrained(adir / "best")
                log.info(f"epoch {epoch + 1}/{a.epochs} step {step}/{n_total} train {group_loss:.4f} val {vl:.4f} "
                         f"(best {state['best']:.4f}) {sps:.1f}s/step ETA {eta} peak {peak_mem_gib()} GiB")
            else:
                log.info(f"epoch {epoch + 1}/{a.epochs} step {step}/{n_total} train {group_loss:.4f} {sps:.1f}s/step ETA {eta}")
            state.update(epoch=epoch, group=g + 1)
            progress.write(RUN, stage="train", label=a.label, fold=a.fold, epoch=epoch + 1, epochs=a.epochs, step=step,
                           total=n_total, sec_per_step=sps, eta=eta, train_loss=group_loss,
                           val_loss=hist["val_loss"][-1][1] if hist["val_loss"] else None, peak_gpu_gib=peak_mem_gib())
            if step % a.ckpt_every == 0 or time.time() - last_ckpt > a.ckpt_minutes * 60 \
                    or (a.stop_after_steps and steps_this_run >= a.stop_after_steps):
                save_ckpt(state)
                last_ckpt = time.time()
            if a.stop_after_steps and steps_this_run >= a.stop_after_steps:
                stopped = True
                return
            if os.environ.get("LT_TEST_CRASH_AFTER") and steps_this_run == int(os.environ["LT_TEST_CRASH_AFTER"]):
                raise RuntimeError("simulated crash (test hook)")
        state.update(epoch=epoch + 1, group=0)


try:
    train()
except BaseException:                                       # Ctrl+C, OOM, crash: keep the last finished step
    if state["step"] > 0:
        try:
            save_ckpt(state)
            log.info(f"interrupted: checkpoint at step {state['step']} saved; rerun the same command to resume")
        except Exception as e:  # noqa: BLE001
            log.info(f"interrupted and could not save checkpoint: {e!r}")
    raise
if stopped:
    log.info(f"stopped after {steps_this_run} steps (checkpoint saved at step {state['step']})")
    raise SystemExit(0)

train_sec = time.time() - t0
model.save_pretrained(adir / "final")
cfg = dict(label=a.label, fold=a.fold, model=a.model, val_episode=val_ep, n_train=len(tr), n_val=len(va),
           val_selects_best=select_best, bs=a.bs, accum=a.accum, epochs=a.epochs, lr=a.lr, steps=state["step"],
           lora_r=C.LORA_R, lora_alpha=C.LORA_ALPHA, class_weights=w.tolist(), max_prompt_tokens=C.MAX_PROMPT_TOKENS,
           compact_rules=a.compact_rules, max_train=a.max_train, best_val_loss=state["best"],
           train_sec_this_run=train_sec, sec_per_step=train_sec / max(steps_this_run, 1), peak_gpu_gib=peak_mem_gib(),
           train_prompts_trimmed=tr_drops, train_tokens_mean=float(np.mean(tr_len)), **rule_meta(rules))
(adir / "config.json").write_text(json.dumps(cfg, indent=1))
(adir / "history.json").write_text(json.dumps(hist))

if not a.no_score:
    use = adir / ("best" if select_best and (adir / "best").exists() else "final")
    if use.name == "best":
        model.load_adapter(str(use), adapter_name="best")
        model.set_adapter("best")
    model.config.use_cache = True
    te_prompts, te_infos = prompts_for(te)
    t1 = time.time()
    p, st = chunked_score(model, tok, te_prompts, ids, C.MAX_PROMPT_TOKENS, a.score_bs, df.line_id.to_numpy()[te],
                          prefix_chars=[i["prefix_chars"] for i in te_infos], cache_dir=adir / "score_parts",
                          progress_name=RUN, progress_info=dict(label=a.label, fold=a.fold), log=log.info)
    preds = pd.DataFrame(dict(line_id=df.line_id.to_numpy()[te], fold=a.fold, y=y[te].astype(int), p=p))
    save_preds(out / "preds", a.label, tag, preds,
               meta=dict(**rule_meta(rules), model=a.model, folds={a.fold: dict(cfg, adapter_used=use.name,
                                                                                  score_sec=time.time() - t1, **st)}))
    (adir / "done.json").write_text(json.dumps(dict(scored=len(te), adapter=use.name, time=time.time())))
import shutil  # noqa: E402
for d in (ck, adir / "score_parts"):
    shutil.rmtree(d, ignore_errors=True)
progress.write(RUN, stage="done", label=a.label, fold=a.fold, step=state["step"], total=n_total)
log.info(f"done: {adir}")
