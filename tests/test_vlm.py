import numpy as np
import pandas as pd
import pytest

from lt.vlm import ACTIVITIES, PREFIX, line_features, option_token_ids, sample_times, softmax_options


class CharTok:
    """Toy tokenizer: one token per character (ids = code points)."""
    def __call__(self, s, add_special_tokens=False):
        return type("T", (), {"input_ids": [ord(c) for c in s]})()


def test_sample_times_spacing_and_margin():
    t = sample_times(100.0, 10)
    assert t[0] == 2.0 and t[-1] <= 98.0 and np.allclose(np.diff(t), 10)
    assert len(sample_times(3.0, 10)) == 1


def test_option_tokens_distinct_and_collision_detected():
    ids = option_token_ids(CharTok())
    assert set(ids) == set(ACTIVITIES) and len(set(ids.values())) == 4
    assert ids["whole_class"] == ord("w") and ids["small_group"] == ord("s")


def test_option_tokens_collision_raises(monkeypatch):
    import lt.vlm as V
    monkeypatch.setitem(V.ANSWER_WORD, "transition", "taking")
    monkeypatch.setitem(V.ANSWER_WORD, "individual", "tasks")
    with pytest.raises(ValueError):
        V.option_token_ids(CharTok())


def test_softmax_over_options_only():
    ids = {a: i for i, a in enumerate(ACTIVITIES)}
    logits = np.array([2.0, 0.0, 0.0, 0.0, 50.0])         # token 4 is not an option and must be ignored
    p = softmax_options(logits, ids)
    assert abs(sum(p.values()) - 1) < 1e-9 and max(p, key=p.get) == "whole_class"


def test_line_features_window_offset_and_missing():
    V = pd.DataFrame(dict(t=[10.0, 20.0, 200.0],
                          p_whole_class=[0.9, 0.7, 0.1], p_small_group=[0.1, 0.1, 0.8],
                          p_individual=[0.0, 0.1, 0.05], p_transition=[0.0, 0.1, 0.05]))
    L = pd.DataFrame(dict(line_id=[1, 2, 3], start=[0.0, 185.0, 1000.0], end=[4.0, 189.0, 1004.0]))
    F = line_features(L, V, offset=10.0, act_win=30.0)    # line 1 mid = 12 s video time
    r1, r2, r3 = F.set_index("line_id").loc[[1, 2, 3]].itertuples()
    assert r1.vlm_n == 2 and abs(r1.vlm_p_whole_class - 0.8) < 1e-9 and r1.vlm_top_whole_class == 1.0
    assert r2.vlm_n == 1 and r2.vlm_top_small_group == 1.0      # mid 197 s -> only the clip at 200 s
    assert r3.vlm_n == 0 and np.isnan(r3.vlm_p_whole_class)
    assert PREFIX.endswith('"')
