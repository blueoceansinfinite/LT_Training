import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

H1 = ["Global encoding", "Speaker", "Transcript", "Time stamp", "Knowledge", None, None, None,
      "Cognitive Process", None, None, None, None, None, "LT", None, None, "21st CS", None, None, None]
H2 = [None, None, None, None, "Factual", "Conceptual", "Procedural", "Metacognitive",
      "Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create", "Beha", "Cogn", "Constru",
      "PS", "C", "WC", "CT"]


def line(ge=None, spk=None, text=None, ts=None, beh=0, cog=0, con=0, mk=0):
    """One sheet row in the brief's layout. Code columns other than MK are left 0."""
    r = [ge, spk, text, ts, 0, 0, 0, mk, 0, 0, 0, 0, 0, 0, beh, cog, con, 0, 0, 0, 0]
    return tuple(r)


def blank_labels(ge=None, spk=None, text=None, ts=None):
    r = [ge, spk, text, ts] + [None] * 17
    return tuple(r)


def marker(text, col=0):
    r = [None] * 21
    r[col] = text
    return tuple(r)


@pytest.fixture
def sheet_rows():
    """Two episodes with the quirks listed in the brief."""
    return [
        tuple(H1), tuple(H2),
        marker("Episode 1- Leaf venation"),
        line("preassesment", "Speaker 1", "good morning children", "0:00:04", beh=1),
        line(None, None, "sit down all of you (writing on board)", "0:00:09", beh=1),
        line(None, "Speaker 2:yes maam 245", None, "0:00:15", beh=1),
        blank_labels(None, None, "Teacher giving time to write down the definition written on", None),
        line("Teaching", "speaker1", "just like lines on our palm", "00:01:02.22", cog=2),
        line(None, None, "don't talk, 'cleans boards' now", "0:01:30", beh=1, cog=2),
        line(None, None, "out of order line", "0:01:10", cog=2),
        line("Assessment(Formative)", "Speaker1", "this is known as?", "0:03:00", beh=1),
        tuple(H1),                                   # repeated header row
        marker("Episode 2 - Increasing and Decreasing function", col=2),
        line("Preassessment", "Speaker1", "what do you understand by", "0:00:05", cog=1, con=3),
        line(None, "Speaker2", "16", "0:00:12", cog=1),
        line(None, "Speaker1", "you have to work in a group", 0.0161, con=1),
    ]
