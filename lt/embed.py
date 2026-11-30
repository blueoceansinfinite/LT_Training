"""bge embeddings of every dataset row: target-only (RAG similarity) and window (target +- context, emb_lr)."""
import numpy as np


def window_strings(df, n_ctx=2):
    from lt.dataset import fmt_line
    out = []
    for r in df.itertuples():
        b = [fmt_line(c["speaker"], c["text"], c["annotation"]) for c in list(r.ctx_before)[-n_ctx:]]
        a = [fmt_line(c["speaker"], c["text"], c["annotation"]) for c in list(r.ctx_after)[:n_ctx]]
        out.append(" | ".join(b + ["TARGET " + r.target_text] + a))
    return out


def build_embeddings(df, model_name, device=None, bs=128):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name, device=device)
    kw = dict(batch_size=bs, normalize_embeddings=True, show_progress_bar=True)
    Et = m.encode(df.target_text.tolist(), **kw).astype("float32")
    Ew = m.encode(window_strings(df), **kw).astype("float32")
    return Et, Ew


def load_or_build(df, work, model_name, device=None):
    p = work / "emb.npz"
    if p.exists():
        z = np.load(p)
        if np.array_equal(z["line_id"], df.line_id.to_numpy()):
            return z["target"], z["window"]
        print("embedding cache does not match the dataset; rebuilding")
    Et, Ew = build_embeddings(df, model_name, device)
    np.savez(p, line_id=df.line_id.to_numpy(), target=Et, window=Ew)
    return Et, Ew
