"""GPU code paths exercised on CPU with a tiny random Qwen2 model: scoring, shared-prefix KV cache,
05 prompting script, 06 LoRA (train, checkpoint, resume, score) and the 07 smoke test."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from lt.llm import counter, load_llm, renderer, score  # noqa: E402
from lt.prompts import PromptBuilder, select_fewshot  # noqa: E402
from lt.rules import load_rules  # noqa: E402
from tests.test_pipeline_cpu import run, synthetic_sheet  # noqa: E402
from tests.tiny_llm import make_tiny  # noqa: E402


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    return make_tiny(tmp_path_factory.mktemp("tiny") / "model")


def _row(i, sec):
    ctx = [dict(speaker=f"Speaker{1 + k % 2}", text=f"context line {k} about leaves {i}", annotation="", role="student")
           for k in range(i % 5)]
    return SimpleNamespace(line_id=i, speaker="Speaker1", text=f"what is the formula number {i}? " * (1 + i % 3),
                           annotation="", is_teacher=True, global_encoding=sec, ctx_before=ctx, ctx_after=ctx[:2])


@pytest.mark.parametrize("static_examples", [False, True])
def test_prefix_cache_equals_plain(tiny, static_examples):
    tok, model, ids = load_llm(str(tiny), device="cpu", quant="none")
    r = load_rules("behaviourism", allow_draft=True)
    ex, _ = select_fewshot(r, [], {})
    pb = PromptBuilder(r, renderer(tok), counter(tok), 20000)
    built = [pb.build(_row(i, ["Teaching", "Assessment", "Preassessment"][i % 3]), ex[:4], static_examples=static_examples)
             for i in range(14)]
    prompts = [p for p, _ in built]
    pcs = [i["prefix_chars"] for _, i in built]
    assert all(i["n_tokens"] == len(tok(p, add_special_tokens=False).input_ids) for p, i in built)
    plain = score(model, tok, prompts, ids, 20000, bs=3, log_every=0)
    st = {}
    cached = score(model, tok, prompts, ids, 20000, bs=3, log_every=0, prefix_chars=pcs, stats=st)
    assert st["prefix_lines"] == 14 and st["split_mismatch"] == 0 and st["prefix_groups"] == 1
    np.testing.assert_allclose(cached, plain, atol=1e-5)
    assert ((plain > 0) & (plain < 1)).all()


def test_score_rejects_over_budget(tiny):
    tok, model, ids = load_llm(str(tiny), device="cpu", quant="none")
    with pytest.raises(AssertionError):
        score(model, tok, ["word " * 300], ids, 50, log_every=0)


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory, tiny):
    """Synthetic sheet -> ingest -> dataset -> mining, plus a fake embedding cache (no sentence-transformers)."""
    tmp = tmp_path_factory.mktemp("pipe")
    x = tmp / "sheet.xlsx"
    synthetic_sheet(x, n_ep=12, per=30)
    env = dict(os.environ, LT_WORK=str(tmp / "work"), LT_EXCEL=str(x), LT_EPISODE_MAP=str(tmp / "map.csv"),
               LT_VIDEO_DIR=str(tmp / "videos"), LT_RULES_DIR=str(tmp / "rules"),
               LT_MAX_PROMPT_TOKENS="20000", LT_MAX_PROMPT_TOKENS_INFER="20000")
    run("00_ingest.py", env, ok=(2,))
    m = pd.read_csv(tmp / "map.csv")
    m["episode_name"] = [f"rec_{e}" for e in m.episode_id]
    m.loc[0, "episode_name"] = "20220801_130515_6A_Sci_Svs"          # a rule-file source episode -> filtered in its fold
    m.to_csv(tmp / "map.csv", index=False)
    run("00_ingest.py", env)
    run("01_build_dataset.py", env)
    run("02_mine_text.py", env)
    d = pd.read_parquet(tmp / "work" / "dataset.parquet")
    rng = np.random.default_rng(0)
    E = rng.normal(size=(len(d), 16)).astype("float32")
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.savez(tmp / "work" / "emb.npz", line_id=d.line_id.to_numpy(), target=E, window=E)
    return tmp, env


GPU = ["--quant", "none", "--device", "cpu", "--allow-draft"]


def test_prompting_script(pipeline, tiny):
    tmp, env = pipeline
    run("05_run_prompting.py", env, "--folds", "0", "1", "--limit", "6", "--bs", "2", "--model", str(tiny), *GPU)
    run("05_run_prompting.py", env, "--folds", "0", "--limit", "6", "--mined", "--config", "rag_rules",
        "--model", str(tiny), *GPU)
    preds = tmp / "work" / "preds"
    for cfg in ("zeroshot_rules", "fewshot_rules", "rag_rules"):
        for lab in ("behaviourism", "cognitivism", "constructivism"):
            d = pd.read_csv(preds / f"{lab}__{cfg}_limit6.csv")
            assert len(d) == 12 and d.p.between(0, 1).all()
    meta = json.loads((preds / "cognitivism__zeroshot_rules_limit6.meta.json").read_text())
    f0 = meta["folds"]["0"]
    assert f0["prefix_lines"] == 6 and f0["split_mismatch"] == 0 and meta["rules_status"] == "draft"
    assert (preds / "cognitivism__rag_rules_mined_limit6.csv").exists()


def test_lora_train_resume_score(pipeline, tiny):
    tmp, env = pipeline
    args = ["--label", "cognitivism", "--fold", "0", "--limit_train", "40", "--bs", "2", "--accum", "3",
            "--val_limit", "10", "--ckpt_every", "100", "--model", str(tiny), *GPU]
    run("06_lora_finetune.py", env, *args, "--stop_after_steps", "2")
    adir = tmp / "work" / "adapters" / "cognitivism_f0_lora_rules"
    assert (adir / "ckpt" / "ckpt.pt").exists() and not (adir / "done.json").exists()
    r = run("06_lora_finetune.py", env, *args)
    assert "resumed from checkpoint at step 2" in r.stdout
    cfg = json.loads((adir / "config.json").read_text())
    assert cfg["steps"] == 7                                  # ceil(ceil(40/2)/3) = 7, partial group stepped
    assert not (adir / "ckpt").exists() and (adir / "done.json").exists()
    d = pd.read_csv(tmp / "work" / "preds" / "cognitivism__lora_rules.csv")
    full_fold = pd.read_parquet(tmp / "work" / "dataset.parquet").query("fold == 0")
    assert len(d) == len(full_fold) and d.p.between(0, 1).all()
    meta = json.loads((tmp / "work" / "preds" / "cognitivism__lora_rules.meta.json").read_text())
    assert meta["folds"]["0"]["split_mismatch"] == 0
    r = run("06_lora_finetune.py", env, *args)                # finished -> skipped
    assert "skipping" in r.stdout


def test_smoke_test_runs(pipeline, tiny):
    tmp, env = pipeline
    run("07_smoke_test.py", env, "--n", "6", "--limit_train", "24", "--bs", "2", "--model", str(tiny), *GPU, ok=(0, 1))
    rep = (tmp / "work" / "reports" / "smoke.md").read_text()
    for must in ("few-shot leakage behaviourism", "RAG pool = training folds only", "prefix cache matches plain scoring",
                 "LoRA smoke run completes", "Runtime projection"):
        assert must in rep, must
    for must_pass in ("rules/behaviourism.json validates", "few-shot leakage constructivism", "RAG pool = training folds only",
                      "mined cues are fold-specific", "Hi-Design excluded from training",
                      "prefix cache matches plain scoring", "LoRA smoke run completes",
                      "zeroshot_rules cognitivism prompts within budget", "rag_rules behaviourism prompts within budget"):
        assert f"| {must_pass} | PASS" in rep, must_pass
