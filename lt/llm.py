"""Qwen loading (4-bit NF4) and P("1") scoring from the logits of the '0'/'1' tokens.

Scoring optimisations:
- prompts are tokenized once, in one batched call (no re-tokenization per batch);
- shared-prefix KV cache: all prompts of one LT/fold start with the same long rules prefix (the prompt builder puts
  every static part first). The prefix is encoded once per group, its KV cache is broadcast to the batch, and only
  each line's suffix is run. A token-identity check (prefix ids + suffix ids == full ids) guards the split; any
  prompt failing it is scored the plain way. Equivalence with plain scoring is checked in tests and the smoke test.
"""
import copy
import re
import time
from collections import defaultdict

import numpy as np

MIN_PREFIX_GROUP = 4          # smaller groups are scored plainly


def parse_mem(s):
    """'20GiB' / '20GB' / '20000MiB' -> bytes."""
    m = re.fullmatch(r"\s*([\d.]+)\s*([KMGT]i?B)\s*", s, re.I)
    if not m:
        raise ValueError(f"bad memory spec {s!r}")
    mult = {"k": 1, "m": 2, "g": 3, "t": 4}[m.group(2)[0].lower()]
    base = 1024 if "i" in m.group(2).lower() else 1000
    return int(float(m.group(1)) * base ** mult)


def limit_gpu_memory(device, max_gpu_mem):
    """Hard cap for this process on a shared GPU (OOM here instead of starving other jobs)."""
    import torch
    if not max_gpu_mem or not str(device).startswith("cuda"):
        return
    idx = int(device.split(":")[1]) if ":" in device else 0
    total = torch.cuda.get_device_properties(idx).total_memory
    frac = min(parse_mem(max_gpu_mem) / total, 1.0)
    torch.cuda.set_per_process_memory_fraction(frac, idx)
    print(f"GPU {idx}: {torch.cuda.get_device_name(idx)}, {total / 2**30:.1f} GiB total, capped at "
          f"{frac * total / 2**30:.1f} GiB for this process", flush=True)


def avoid_math_sdpa(device):
    """Windows torch wheels have no flash attention, and the memory-efficient SDPA kernel rejects grouped-query
    attention (Qwen2.5-14B: 40 query / 8 KV heads). transformers asks for enable_gqa whenever a batch has no padding
    mask (bs 1, equal-length batches, LoRA at bs 1), which then falls back to the math kernel: a full fp32
    attention matrix (measured: 3.3 GiB per 2960-token sequence per layer vs 0.18 GiB). Repeating KV heads
    instead keeps the memory-efficient kernel. Same result, only the kernel differs. Returns True if patched."""
    import torch
    if not str(device).startswith("cuda") or torch.backends.cuda.is_flash_attention_available():
        return False
    import transformers.integrations.sdpa_attention as S
    S.use_gqa_in_sdpa = lambda *a, **k: False
    return True


def load_llm(name, device="cuda:0", max_gpu_mem=None, quant="4bit"):
    """quant='4bit' (NF4, CUDA) for real runs; quant='none' loads full precision (CPU tests with tiny models)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    limit_gpu_memory(device, max_gpu_mem)
    if avoid_math_sdpa(device):
        print("SDPA: no flash attention in this torch build -> GQA via repeated KV heads (memory-efficient kernel)",
              flush=True)
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dkey = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"     # renamed in 4.56
    kw = dict(attn_implementation="sdpa")
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_use_double_quant=True)
        kw[dkey] = torch.bfloat16
        idx = int(device.split(":")[1]) if ":" in device else 0
        kw["device_map"] = {"": idx}
    else:
        kw[dkey] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if quant != "4bit":
        model.to(device)
    ids = digit_ids(tok)
    return tok, model, ids


def digit_ids(tok):
    ids = []
    for d in ("0", "1"):
        t = tok.encode(d, add_special_tokens=False)
        assert len(t) == 1, f"digit {d!r} is not a single token: {t}"
        ids.append(t[0])
    return tuple(ids)


def renderer(tok):
    def render(msgs):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return render


def counter(tok):
    def count(s):
        return len(tok(s, add_special_tokens=False).input_ids)
    return count


def tokenize_all(tok, texts):
    return tok(list(texts), add_special_tokens=False).input_ids


def _pad_left(seqs, pad_id):
    L = max(len(s) for s in seqs)
    ids = [[pad_id] * (L - len(s)) + list(s) for s in seqs]
    mask = [[0] * (L - len(s)) + [1] * len(s) for s in seqs]
    return ids, mask


def encode(tok, prompts, device, max_tokens):
    """Left-padded batch for training/plain scoring (asserts the budget)."""
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    n = int(enc.attention_mask.sum(1).max())
    assert n <= max_tokens, f"prompt of {n} tokens exceeds MAX_PROMPT_TOKENS={max_tokens} (builder bug)"
    return enc.to(device)


def _expand_cache(cache, B):
    """Copy a batch-1 KV cache to batch B (the forward pass appends to it, so each batch needs its own copy)."""
    c = copy.deepcopy(cache)
    if B == 1:
        return c
    if hasattr(c, "batch_repeat_interleave"):
        c.batch_repeat_interleave(B)
        return c
    from transformers import DynamicCache                      # very old/new API fallback
    legacy = c.to_legacy_cache() if hasattr(c, "to_legacy_cache") else c
    return DynamicCache.from_legacy_cache(tuple((k.repeat_interleave(B, 0), v.repeat_interleave(B, 0)) for k, v in legacy))


def token_batches(lengths, bs, max_batch_tokens):
    """Longest-first batches of at most bs sequences AND at most max_batch_tokens padded tokens (>= 1 seq each).
    Full ~3k-token prompts at bs 8 OOM a 14B model on a 17 GiB cap (seen on the RTX 4090), so plain scoring
    is bounded by tokens, not only by count."""
    order = np.argsort([-n for n in lengths], kind="stable")
    out, i = [], 0
    while i < len(order):
        L = lengths[order[i]]                                  # longest in this batch (sorted) = padded width
        k = max(1, min(bs, max_batch_tokens // max(L, 1))) if max_batch_tokens else bs
        out.append(order[i:i + k])
        i += k
    return out


def _plain(model, seqs, ids, pad_id, bs, log_every, t0, done, total, max_batch_tokens=None):
    import torch
    import config as C
    out = np.zeros(len(seqs))
    mbt = C.PLAIN_BATCH_TOKENS if max_batch_tokens is None else max_batch_tokens
    for b, idx in enumerate(token_batches([len(s) for s in seqs], bs, mbt)):   # longest first: OOM shows up at once
        x, m = _pad_left([seqs[j] for j in idx], pad_id)
        x = torch.tensor(x, device=model.device)
        m = torch.tensor(m, device=model.device)
        lg = model(input_ids=x, attention_mask=m, logits_to_keep=1).logits[:, -1, :][:, list(ids)].float()
        out[idx] = torch.softmax(lg, -1)[:, 1].cpu().numpy()
        done[0] += len(idx)
        if log_every and b % log_every == 0:
            print(f"  scored {done[0]}/{total}  {time.time() - t0:.0f}s", flush=True)
    return out


def _prefixed(model, pre, sufs, ids, pad_id, bs, log_every, t0, done, total):
    import torch
    P = len(pre)
    out = np.zeros(len(sufs))
    pkv = model(input_ids=torch.tensor([pre], device=model.device), use_cache=True).past_key_values
    order = np.argsort([-len(s) for s in sufs])
    for b, i in enumerate(range(0, len(sufs), bs)):
        idx = order[i:i + bs]
        x, m = _pad_left([sufs[j] for j in idx], pad_id)
        B = len(idx)
        x = torch.tensor(x, device=model.device)
        ms = torch.tensor(m, device=model.device)
        attn = torch.cat([torch.ones(B, P, dtype=ms.dtype, device=ms.device), ms], 1)
        pos = (P + ms.cumsum(1) - 1).clamp(min=P)
        lg = model(input_ids=x, attention_mask=attn, position_ids=pos, past_key_values=_expand_cache(pkv, B),
                   use_cache=True, logits_to_keep=1).logits[:, -1, :][:, list(ids)].float()
        out[idx] = torch.softmax(lg, -1)[:, 1].cpu().numpy()
        done[0] += B
        if log_every and b % log_every == 0:
            print(f"  scored {done[0]}/{total}  {time.time() - t0:.0f}s (prefix {P} tokens)", flush=True)
    del pkv
    return out


def score(model, tok, prompts, ids, max_tokens, bs=4, log_every=50, prefix_chars=None, stats=None):
    """P(answer == '1') = softmax over the next-token logits of '0' and '1'. Length-checked.
    prefix_chars: per prompt, the length of its static prefix (from the prompt builder) -> KV-cache reuse."""
    import torch
    full = tokenize_all(tok, prompts)
    lens = [len(s) for s in full]
    too_long = [i for i, n in enumerate(lens) if n > max_tokens]
    assert not too_long, f"{len(too_long)} prompts exceed {max_tokens} tokens (max {max(lens)})"
    pad_id = tok.pad_token_id
    res = np.full(len(prompts), np.nan)
    t0, done = time.time(), [0]
    plain_idx = list(range(len(prompts)))
    st = dict(prefix_groups=0, prefix_lines=0, plain_lines=0, prefix_tokens=0, suffix_tokens=0, split_mismatch=0)
    model.eval()
    with torch.no_grad():
        if prefix_chars is not None:
            groups = defaultdict(list)
            for i, (p, c) in enumerate(zip(prompts, prefix_chars)):
                if c and c > 0:
                    groups[p[:c]].append(i)
            plain_idx = sorted(set(range(len(prompts))) - {i for g in groups.values() if len(g) >= MIN_PREFIX_GROUP for i in g})
            for pre_text, members in groups.items():
                if len(members) < MIN_PREFIX_GROUP:
                    continue
                pre = tokenize_all(tok, [pre_text])[0]
                sufs = tokenize_all(tok, [prompts[i][len(pre_text):] for i in members])
                ok = [k for k, i in enumerate(members) if pre + sufs[k] == full[i]]
                okset = set(ok)
                bad = [members[k] for k in range(len(members)) if k not in okset]
                st["split_mismatch"] += len(bad)
                plain_idx += bad
                if not ok:
                    continue
                r = _prefixed(model, pre, [sufs[k] for k in ok], ids, pad_id, bs, log_every, t0, done, len(prompts))
                res[[members[k] for k in ok]] = r
                st["prefix_groups"] += 1
                st["prefix_lines"] += len(ok)
                st["prefix_tokens"] += len(pre)
                st["suffix_tokens"] += sum(len(sufs[k]) for k in ok)
        if plain_idx:
            plain_idx = sorted(plain_idx)
            res[plain_idx] = _plain(model, [full[i] for i in plain_idx], ids, pad_id, bs, log_every, t0, done, len(prompts))
            st["plain_lines"] = len(plain_idx)
    assert not np.isnan(res).any()
    if stats is not None:
        stats.update(st)
    return res


def peak_mem_gib():
    try:
        import torch
        return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    except Exception:
        return None
