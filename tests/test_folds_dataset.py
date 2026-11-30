import numpy as np
import pandas as pd

from lt.dataset import build, context_lists, train_test_idx
from lt.folds import assert_grouped, assign_folds, episode_stats


def fake_lines(n_ep=12, per=30, con_eps=(1, 5, 9), hidesign=(12,), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    lid = 0
    for ep in range(1, n_ep + 1):
        for k in range(per):
            ann = k == 3
            rows.append(dict(line_id=lid, episode_id=ep, speaker="" if ann else f"Speaker{1 + k % 2}",
                             text="" if ann else f"e{ep} l{k}", annotation="writing" if ann else "",
                             is_annotation=ann, is_teacher=k % 2 == 0, global_encoding="Teaching",
                             behaviourism=pd.NA if ann else int(rng.random() < .4),
                             cognitivism=pd.NA if ann else int(rng.random() < .7),
                             constructivism=pd.NA if ann else int(ep in con_eps and k > 10),
                             is_hidesign=ep in hidesign))
            lid += 1
    df = pd.DataFrame(rows)
    for l in ("behaviourism", "cognitivism", "constructivism"):
        df[l] = df[l].astype("Int8")
    return df


def test_folds_grouped_and_hidesign_excluded():
    df = build(fake_lines(), context=5, n_folds=6, seed=42)
    assert_grouped(df)
    assert (df[df.episode_id == 12].fold == -1).all()
    assert set(df[df.fold >= 0].fold) == set(range(6))


def test_rare_label_spread_over_folds():
    st = episode_stats(fake_lines())
    f = assign_folds(st, 6, 42)
    assert len({f[e] for e in (1, 5, 9)}) == 3


def test_folds_deterministic():
    st = episode_stats(fake_lines())
    assert assign_folds(st, 6, 42) == assign_folds(st, 6, 42)


def test_annotation_rows_are_not_targets_but_are_context():
    df = build(fake_lines(), 5, 6, 42)
    assert not df.is_annotation.any()
    r = df[(df.episode_id == 1)].iloc[3]               # line after the annotation row
    assert any(c["speaker"] == "(note)" and c["annotation"] == "writing" for c in r.ctx_before)


def test_context_stays_in_episode_and_sheet_order():
    lines = fake_lines()
    before, after = context_lists(lines.reset_index(drop=True), 5)
    first_of_ep2 = lines.index[lines.episode_id == 2][0]
    assert before[first_of_ep2] == []
    assert [c["text"] for c in after[0]] == ["e1 l1", "e1 l2", "", "e1 l4", "e1 l5"]


def test_train_test_disjoint_by_episode():
    df = build(fake_lines(), 5, 6, 42)
    for k in range(6):
        tr, te = train_test_idx(df, k, "constructivism")
        assert not set(df.episode_id.iloc[tr]) & set(df.episode_id.iloc[te])
        assert not (df.fold.iloc[tr] < 0).any()          # hidesign never in training
