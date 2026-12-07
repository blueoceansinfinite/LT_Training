import numpy as np
import pandas as pd
import pytest

from lt.dataset import build, train_test_idx
from lt.evaluate import evaluate, oof_predictions, segment_metrics, segments, tune_threshold
from lt.lora import accumulation_groups, choose_val_episode, class_weights, total_steps
from lt.mining_text import log_odds, mine, speech_act_features, top_cues
from lt.preds import done_folds, save_preds
from lt.prompting import build_fold_prompts
from lt.prompts import PromptBuilder
from lt.retrieval import LeakageError, retrieve
from lt.rules import cue_hits, load_rules
from tests.test_folds_dataset import fake_lines
from tests.test_rules_prompts import count, render


# ---------------- LoRA step accounting ----------------
@pytest.mark.parametrize("n,acc,groups", [(10, 4, [4, 4, 2]), (8, 4, [4, 4]), (3, 8, [3]), (0, 4, [])])
def test_accumulation_groups(n, acc, groups):
    assert accumulation_groups(n, acc) == groups
    assert sum(groups) == n                                  # every micro-batch is stepped exactly once


def test_total_steps_counts_partial_group():
    # 500 lines, bs 4 -> 125 micro-batches, accum 8 -> 15 full + 1 partial = 16 steps per epoch
    assert total_steps(500, 4, 8, 1) == 16
    assert total_steps(500, 4, 8, 2) == 32


def test_class_weights_mild_and_capped():
    w = class_weights(np.r_[np.ones(10), np.zeros(90)], 5.0)
    assert w[0] == 1.0 and w[1] == pytest.approx(3.0)
    assert class_weights(np.r_[np.ones(1), np.zeros(999)], 5.0)[1] == 5.0


def test_val_episode_is_a_training_episode():
    df = build(fake_lines(), 5, 6, 42)
    tr, te = train_test_idx(df, 0, "cognitivism")
    v = choose_val_episode(df, tr, "cognitivism", min_lines=10)
    assert v in set(df.episode_id.iloc[tr]) and v not in set(df.episode_id.iloc[te])


# ---------------- RAG leakage ----------------
def test_rag_pool_training_only():
    df = build(fake_lines(), 5, 6, 42)
    E = np.random.default_rng(0).normal(size=(len(df), 16)).astype("float32")
    tr, te = train_test_idx(df, 1, "behaviourism")
    y = df.behaviourism.to_numpy().astype(int)
    picks = retrieve(E, te, tr, y[tr], 4, episodes=df.episode_id.to_numpy())
    test_eps = set(df.episode_id.iloc[te])
    for pk in picks:
        assert len(pk) == 8
        assert all(df.episode_id.iloc[j] not in test_eps for j, _ in pk)
        assert all(y[j] == c for j, c in pk)
    with pytest.raises(LeakageError):
        retrieve(E, te, np.r_[tr, te[:1]], y[np.r_[tr, te[:1]]], 4, episodes=df.episode_id.to_numpy())


def test_rag_prompts_use_only_training_lines():
    df = build(fake_lines(), 5, 6, 42)
    rules = load_rules("behaviourism", allow_draft=True)
    E = np.random.default_rng(1).normal(size=(len(df), 16)).astype("float32")
    tr, te = train_test_idx(df, 2, "behaviourism")
    pb = PromptBuilder(rules, render, count, 10**6)
    prompts, infos, _ = build_fold_prompts(df, "behaviourism", "rag_rules", rules, pb, te[:5], tr, {}, E, 2)
    test_texts = set(df.text.iloc[te]) - set(df.text.iloc[tr])
    for p in prompts:
        ex_part = p.split("Query")[0]
        assert not any(f": {t}\n" in ex_part for t in test_texts if t)


# ---------------- mining ----------------
def _mining_df():
    rows = []
    for ep in range(1, 9):
        for k in range(20):
            pos = k % 2 == 0
            rows.append(dict(episode_id=ep, is_teacher=True, constructivism=int(pos),
                             text=("discuss in your group" if pos else "write down the formula") + f" e{ep}",
                             fold=ep % 4))
    rows.append(dict(episode_id=99, is_teacher=True, constructivism=1, text="unique catchphrase", fold=0))
    return pd.DataFrame(rows)


def test_log_odds_direction_and_support():
    m = log_odds(_mining_df(), "constructivism", min_episodes=5)
    z = m.set_index("ngram").z
    assert z["in your group"] > 1.96 and z["write down"] < -1.96
    assert "unique catchphrase" not in z.index                   # < 5 episodes
    assert not any(n.startswith("e") and n[1:].isdigit() for n in z.index)


def test_fold_specific_mining_excludes_test_fold():
    d = _mining_df()
    d.loc[d.fold == 3, "text"] = "only in fold three " + d.loc[d.fold == 3, "episode_id"].astype(str)
    m = mine(d[d.fold != 3], "constructivism", min_episodes=1)
    assert not m.ngram.str.contains("fold three").any()
    pos, neg = top_cues(m, 5)
    assert pos and neg


def test_speech_acts():
    F = speech_act_features(["why is it green?", "write down this", "discuss in groups", "good"])
    assert F.why_how_prompt.tolist() == [1, 0, 0, 0]
    assert F.imperative.tolist()[1] == 1 and F.group_talk.tolist()[2] == 1 and F.praise.tolist()[3] == 1


# ---------------- evaluation ----------------
def test_threshold_never_uses_own_fold():
    d = pd.DataFrame(dict(line_id=range(8), fold=[0, 0, 0, 0, 1, 1, 1, 1], y=[1, 1, 0, 0, 1, 1, 0, 0],
                          p=[.9, .8, .2, .1, .35, .3, .25, .2], episode_id=[1, 1, 2, 2, 3, 3, 4, 4]))
    o = oof_predictions(d)
    assert o[o.fold == 1].thr.iloc[0] == tune_threshold(d.y[:4].to_numpy(), d.p[:4].to_numpy())
    assert o[o.fold == 1].pred.sum() == 0                    # fold-1 scores are all below fold-0's threshold


def test_segments_and_segment_metrics():
    assert segments([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
    d = pd.DataFrame(dict(line_id=range(6), episode_id=1, y=[1, 1, 1, 0, 0, 1], pred=[0, 1, 1, 0, 0, 0]))
    s = segment_metrics(d)
    assert s["seg_recall"] == 0.5 and s["seg_precision"] == 1.0


def test_evaluate_with_fold_without_positives():
    rng = np.random.default_rng(0)
    n = 300
    ep = np.repeat(np.arange(10), 30)
    fold = ep % 5
    y = ((ep < 6) & (rng.random(n) < .3)).astype(int)        # folds 1..? may lack positives
    p = np.clip(y * .5 + rng.random(n) * .5, 0, 1)
    d = pd.DataFrame(dict(line_id=np.arange(n), fold=fold, y=y, p=p, episode_id=ep))
    s, pe, o = evaluate(d, B=50)
    assert 0 <= s["F1"] <= 1 and s["ROC_AUC"] > .7
    assert s["F1_lo"] <= s["F1"] + 1e-9 <= s["F1_hi"] + 1e-9
    assert len(pe) == 10


def test_single_fold_threshold_is_flagged_untuned():
    d = pd.DataFrame(dict(line_id=np.arange(40), fold=0, y=np.r_[np.zeros(20), np.ones(20)].astype(int),
                          p=np.linspace(0, .3, 40), episode_id=np.repeat(np.arange(4), 10)))
    s, _, o = evaluate(d, B=20)
    assert s["thr"] == "0.5" and s["thr_tuned"] is False and (o.pred == 0).all()


def test_setting_conflicts_between_folds(tmp_path):
    from lt.preds import setting_conflicts
    a = pd.DataFrame(dict(line_id=[1, 2], fold=0, y=[0, 1], p=[.1, .9]))
    save_preds(tmp_path, "behaviourism", "lora_rules", a,
               meta=dict(rules_sha256="old", folds={0: dict(max_train=6000, rules_sha256="old")}))
    assert setting_conflicts(tmp_path, "behaviourism", "lora_rules", dict(max_train=6000, rules_sha256="old")) == []
    c = setting_conflicts(tmp_path, "behaviourism", "lora_rules", dict(max_train=0, rules_sha256="new"))
    assert {(f, k) for f, k, *_ in c} == {(0, "max_train"), (0, "rules_sha256")}
    assert setting_conflicts(tmp_path, "behaviourism", "lora_rules", dict(max_train=0), skip_folds=[0]) == []
    assert setting_conflicts(tmp_path, "behaviourism", "missing", dict(max_train=0)) == []


def test_save_preds_merge_and_done(tmp_path):
    a = pd.DataFrame(dict(line_id=[1, 2], fold=0, y=[0, 1], p=[.1, .9]))
    save_preds(tmp_path, "cognitivism", "x", a, meta=dict(folds={0: dict(n=2)}, rules_sha256="abc"))
    b = pd.DataFrame(dict(line_id=[3], fold=1, y=[1], p=[.7]))
    save_preds(tmp_path, "cognitivism", "x", b, meta=dict(folds={1: dict(n=1)}))
    assert done_folds(tmp_path, "cognitivism", "x") == {0, 1}
    assert done_folds(tmp_path, "cognitivism", "x", {0: 2, 1: 5}) == {0}
    save_preds(tmp_path, "cognitivism", "x", a.assign(p=.5))            # re-scoring a fold replaces it
    d = pd.read_csv(tmp_path / "cognitivism__x.csv")
    assert len(d) == 3 and (d[d.fold == 0].p == .5).all()


def test_cue_hits():
    r = load_rules("constructivism", allow_draft=True)
    assert any(h.startswith("CON-I1") for h in cue_hits(r, "Now you have to work in a group, okay"))
    assert not any(h.endswith(":present") for h in cue_hits(r, "a presentation"))   # word boundaries


def test_rag_per_episode_cap():
    df = build(fake_lines(), 5, 6, 42)
    E = np.random.default_rng(3).normal(size=(len(df), 16)).astype("float32")
    tr, te = train_test_idx(df, 0, "cognitivism")
    y = df.cognitivism.to_numpy().astype(int)
    picks = retrieve(E, te[:20], tr, y[tr], 4, episodes=df.episode_id.to_numpy(), max_per_episode=1)
    for pk in picks:
        for c in (0, 1):
            eps = [df.episode_id.iloc[j] for j, cc in pk if cc == c]
            assert len(eps) == len(set(eps)) == 4


def test_ngram_index_fold_equals_direct():
    from lt.mining_text import NgramIndex
    d = _mining_df()
    idx = NgramIndex(d)
    train_eps = sorted(d[d.fold != 2].episode_id.unique())
    a = idx.log_odds("constructivism", train_eps, None, 2).set_index("ngram").sort_index()
    b = log_odds(d[d.episode_id.isin(train_eps)], "constructivism", min_episodes=2).set_index("ngram").sort_index()
    pd.testing.assert_frame_equal(a[["z", "count1", "count0", "episode_support"]], b[["z", "count1", "count0", "episode_support"]])


def test_fast_metrics_equal_sklearn():
    from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score
    from lt.evaluate import _from_counts, f1_grid, fast_average_precision, fast_roc_auc, GRID
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = (rng.random(400) < rng.uniform(.02, .7)).astype(int)
        if y.sum() == 0:
            continue
        p = np.round(rng.random(400) * .6 + y * .3, 2)               # rounding -> many ties
        assert fast_roc_auc(y, p) == pytest.approx(roc_auc_score(y, p))
        assert fast_average_precision(y, p) == pytest.approx(average_precision_score(y, p))
        np.testing.assert_allclose(f1_grid(y, p), [f1_score(y, p >= t, zero_division=0) for t in GRID])
        pr = (p > .5).astype(int)
        tp, fp = ((y == 1) & (pr == 1)).sum(), ((y == 0) & (pr == 1)).sum()
        fn, tn = ((y == 1) & (pr == 0)).sum(), ((y == 0) & (pr == 0)).sum()
        f1, k = _from_counts(tp, fp, fn, tn)
        assert f1 == pytest.approx(f1_score(y, pr)) and k == pytest.approx(cohen_kappa_score(y, pr))
