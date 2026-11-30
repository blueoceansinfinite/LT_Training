"""Qwen loading (4-bit NF4) and P("1") scoring from the logits of the '0'/'1' tokens."""
import re
import time

import numpy as np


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
    if not max_gpu_mem or not device.startswith("cuda"):
        return
    idx = int(device.split(":")[1]) if ":" in device else 0
    total = torch.cuda.get_device_properties(idx).total_memory
    frac = min(parse_mem(max_gpu_mem) / total, 1.0)
    torch.cuda.set_per_process_memory_fraction(frac, idx)
    print(f"GPU {idx}: {torch.cuda.get_device_name(idx)}, {total / 2**30:.1f} GiB total, capped at "
          f"{frac * total / 2**30:.1f} GiB for this process", flush=True)


def load_llm(name, device="cuda:0", max_gpu_mem=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    limit_gpu_memory(device, max_gpu_mem)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    idx = int(device.split(":")[1]) if ":" in device else 0
    model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map={"": idx},
                                                 torch_dtype=torch.bfloat16)
    ids = []
    for d in ("0", "1"):
        t = tok.encode(d, add_special_tokens=False)
        assert len(t) == 1, f"digit {d!r} is not a single token: {t}"
        ids.append(t[0])
    return tok, model, tuple(ids)


def renderer(tok):
    def render(msgs):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return render


def counter(tok):
    def count(s):
        return len(tok(s, add_special_tokens=False).input_ids)
    return count


def encode(tok, prompts, device, max_tokens):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    n = int(enc.attention_mask.sum(1).max())
    assert n <= max_tokens, f"prompt of {n} tokens exceeds MAX_PROMPT_TOKENS={max_tokens} (builder bug)"
    return enc.to(device)


def score(model, tok, prompts, ids, max_tokens, bs=4, log_every=50):
    """P(answer == '1') = softmax over the next-token logits of '0' and '1'. Length-checked."""
    import torch
    lens = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    too_long = [i for i, n in enumerate(lens) if n > max_tokens]
    assert not too_long, f"{len(too_long)} prompts exceed {max_tokens} tokens (max {max(lens)})"
    res = np.zeros(len(prompts))
    order = np.argsort(lens)[::-1]                    # longest first: OOM shows up immediately
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for b, i in enumerate(range(0, len(prompts), bs)):
            idx = order[i:i + bs]
            enc = encode(tok, [prompts[j] for j in idx], model.device, max_tokens)
            lg = model(**enc, logits_to_keep=1).logits[:, -1, :][:, list(ids)].float()
            res[idx] = torch.softmax(lg, -1)[:, 1].cpu().numpy()
            if log_every and b % log_every == 0:
                print(f"  scored {i}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
    return res


def peak_mem_gib():
    try:
        import torch
        return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    except Exception:
        return None
