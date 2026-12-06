"""Dashboard transcript without a coding sheet: pyannote turns -> Speaker labels, and the teacher default."""
import pandas as pd

from lt import infer


def test_assign_speakers_most_talk_is_speaker1():
    segs = pd.DataFrame({"start": [0.0, 10.0, 12.0, 30.0], "end": [9.0, 11.5, 20.0, 31.0]})
    turns = pd.DataFrame({"start": [0.0, 10.0, 11.8], "end": [9.5, 11.8, 25.0],
                          "label": ["SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]})
    # SPEAKER_01 talks 22.7 s, SPEAKER_00 1.8 s -> SPEAKER_01 becomes Speaker1
    assert infer.assign_speakers(segs, turns) == ["Speaker1", "Speaker2", "Speaker1", "Speaker1"]  # last: nearest turn


def test_assign_speakers_without_diarization():
    segs = pd.DataFrame({"start": [0.0, 5.0], "end": [4.0, 9.0]})
    assert infer.assign_speakers(segs, None) == ["Speaker1", "Speaker1"]


def _lines(speakers):
    return pd.DataFrame({"line_id": range(len(speakers)), "episode_id": 1, "speaker": speakers,
                         "text": ["hi"] * len(speakers),
                         "is_annotation": False})


def test_teacher_defaults_to_speaker1_even_if_students_talk_more():
    df, t = infer.prepare(_lines(["Speaker2", "Speaker2", "Speaker1", "Speaker1&2"]))
    assert t == "Speaker1"
    assert df.is_teacher.tolist() == [False, False, True, False]


def test_teacher_explicit_and_fallback_to_most_frequent():
    _, t = infer.prepare(_lines(["Teacher", "Student A", "Teacher"]))
    assert t == "Teacher"
    df, t = infer.prepare(_lines(["Speaker1", "Speaker2", "Speaker2"]), "Speaker2")
    assert t == "Speaker2" and df.is_teacher.tolist() == [False, True, True]
