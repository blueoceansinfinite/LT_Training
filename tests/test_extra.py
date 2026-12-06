"""'Teach the model': time spans -> line labels (lt/extra.py)."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from lt import extra as X


def test_parse_time_formats():
    assert X.parse_time("12:30") == 750
    assert X.parse_time("1:02:03") == 3723
    assert X.parse_time("750") == 750 and X.parse_time(750.5) == 750.5
    assert X.parse_time(dt.time(0, 12, 30)) == 750
    assert np.isnan(X.parse_time("")) and np.isnan(X.parse_time(None))
    with pytest.raises(ValueError):
        X.parse_time("12 minutes")


def test_normalise_spans_long_and_wide():
    long = pd.DataFrame(dict(Start=["0:00", "6:30", "21:00", None], End=["6:30", "21:00", "34:15", None],
                             Theory=["Behaviourism", "COG", "Constructivism + behaviorism", None]))
    s = X.normalise_spans(long)                     # empty editor row skipped; 'A + B' -> two rows
    assert len(s) == 4 and set(s.label) == {"behaviourism", "cognitivism", "constructivism"}
    assert s[s.label == "constructivism"].iloc[0].tolist() == [1260.0, 2055.0, "constructivism"]
    wide = pd.DataFrame(dict(start=[0, 100], end=[100, 200], Behaviourism=[1, 0], Cognitivism=[1, 0],
                             Constructivism=[0, 1]))
    assert sorted(X.normalise_spans(wide).label) == ["behaviourism", "cognitivism", "constructivism"]
    with pytest.raises(ValueError, match="End must be after Start"):
        X.normalise_spans(pd.DataFrame(dict(Start=["5:00"], End=["4:00"], Theory=["COG"])))
    with pytest.raises(ValueError, match="unknown theory"):
        X.normalise_spans(pd.DataFrame(dict(Start=["1:00"], End=["4:00"], Theory=["humanism"])))
    with pytest.raises(ValueError, match="no theory"):
        X.normalise_spans(pd.DataFrame(dict(Start=["1:00"], End=["4:00"], Theory=[None])))


def test_spans_to_labels_midpoint_and_offset():
    lines = pd.DataFrame(dict(start=[0.0, 50.0, 95.0, 300.0], end=[10.0, 60.0, 115.0, np.nan]))
    spans = pd.DataFrame(dict(start=[60.0], end=[120.0], label=["constructivism"]))
    # offset 10: line video midpoints 15, 65, 115, 312.5 (no end -> start + 5)
    y = X.spans_to_labels(lines, spans, offset=10.0)
    assert y.constructivism.tolist() == [0, 1, 1, 0]
    assert y.behaviourism.sum() == 0 and y.cognitivism.sum() == 0      # absent = 0, never NaN
