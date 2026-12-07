"""Quirks of the real transcription.xlsx (inspected 2026-11-30), each reproduced in a miniature sheet.

Real layout: 8 columns, two header rows, no Global encoding / Knowledge / Cognitive Process / 21st-CS columns.
  row 1: Speaker | Transcript | Time stamp | (blank) | LT | (blank) | (blank) | (blank)
  row 2: (blank) x3 | Behaviourism | Cognitivism | Constructivism | (blank) | Episode
  col G (no header): recording name, only on each episode's first row
  col H: episode number on every row (no marker rows at all)
"""
import datetime as dt

import pytest

from lt import ingest as I

RH1 = ("Speaker", "Transcript", "Time stamp", None, "LT", None, None, None)
RH2 = (None, None, None, "Behaviourism", "Cognitivism", "Constructivism", None, "Episode")


def rl(spk, text, ts, ep, beh=0, cog=0, con=0, name=None):
    return (spk, text, ts, beh, cog, con, name, ep)


def T(m, s):
    return dt.time(0, m, s)


@pytest.fixture
def real_rows():
    return [
        RH1, RH2,
        rl("Speaker1", "you want to come", T(0, 4), 1, 1, 0, 1, name="6th_sci_svs_1_08"),
        rl("Speaker1", 12345, T(0, 34), 1, 1, 0, 1),                       # spoken number loads as int
        rl("Speaker2", 0.0003, T(4, 24), 1, 0, 1),                         # spoken decimal loads as float
        rl("Speaker2", "transcription", T(25, 22), 1, 1),                  # real speech, NOT a header repeat
        rl("Speaker1", "(students working in groups)", T(25, 30), 1, 1, 0, 1),   # whole-text annotation with labels
        rl("Speaker1&2", "yes maam", T(25, 33), 1, 1),
        rl("Speaker1", None, T(25, 40), 1, 1),                             # empty transcript cell
        # episode 2 starts at 0:02:32: above the reset threshold, so only the Episode column catches it
        rl("Speaker1", "good morning", T(2, 32), 2, 0, 1, name="BIO_11_PS_10_08"),
        rl("Speaker2", dt.datetime(2026, 2, 7), T(3, 0), 2, 0, 1),        # Excel auto-converted text to a date
        rl("Speaker2", "two", "\xa000:14:20\xa0", 2, 0, 1),               # string timestamp wrapped in NBSPs
        rl("Speaker1", "three", "00:15:15\xa0 \xa0", 2, 0, 1),
    ]


def test_real_layout_detected(real_rows):
    L = I.find_layout(real_rows)
    assert L.header_row == 0 and L.sub_row == 1
    assert L.core == {"speaker": 0, "transcript": 1, "time": 2, "episode": 7}
    assert L.lt == {"behaviourism": 3, "cognitivism": 4, "constructivism": 5}
    assert L.extra == {}                       # the Episode column is NOT an ignored 'x_lt_episode' code column
    assert L.unnamed == [6]


def test_episode_column_segmentation(real_rows):
    df, D = I.parse_rows(real_rows)
    assert D["episode_method"] == "episode_column"
    assert df.groupby("episode_id").size().to_dict() == {1: 7, 2: 4}
    # the 0:02:32 start is not a timestamp reset: reported, but the column still splits it
    assert D["crosscheck"]["markers_without_reset"] == [dict(episode=2, first_line_row=10)]


def test_episode_column_without_it_would_merge(real_rows):
    rows = [r[:7] for r in real_rows]          # drop column H -> falls back to timestamp resets
    rows[1] = RH2[:7]
    df, D = I.parse_rows(rows)
    assert D["episode_method"] == "timestamp_reset"
    assert df.episode_id.nunique() == 1        # documents why the column matters


def test_word_transcription_is_not_a_header_repeat(real_rows):
    df, D = I.parse_rows(real_rows)
    assert D["header_repeats"] == []
    assert "transcription" in df.text.tolist()


def test_real_header_repeat_still_skipped(real_rows):
    rows = real_rows[:5] + [RH1] + real_rows[5:]
    df, D = I.parse_rows(rows)
    assert D["header_repeats"] == [6] and len(df) == 11


def test_numeric_and_date_transcript_cells(real_rows):
    df, D = I.parse_rows(real_rows)
    assert df.text.tolist()[1:3] == ["12345", "0.0003"]
    assert D["text_cell_kinds"]["number"] == 2 and D["text_cell_kinds"]["date"] == 1
    assert D["text_date_cells"] == [dict(row=11, episode=2, value="2026-02-07")]
    assert df.loc[df.row_in_sheet == 9, "text"].item() == ""


@pytest.mark.parametrize("v,s", [(0.0003, "0.0003"), (1046.5, "1046.5"), (5.0, "5"), (-1000, "-1000"),
                                 (3e-05, "0.00003"), (dt.datetime(2026, 2, 7), "2026-02-07")])
def test_cell_text(v, s):
    assert I.cell_text(v)[0] == s


def test_nbsp_string_timestamps(real_rows):
    df, _ = I.parse_rows(real_rows)
    ep2 = df[df.episode_id == 2]
    assert ep2.start.tolist()[-2:] == [860.0, 915.0]
    assert set(ep2.ts_kind.tolist()[-2:]) == {"str_hms"}


def test_sheet_recording_name_column(real_rows):
    df, D = I.parse_rows(real_rows)
    assert D["sheet_name_column"] == "G"
    assert df.groupby("episode_id").sheet_episode_name.first().to_dict() == {1: "6th_sci_svs_1_08", 2: "BIO_11_PS_10_08"}


def test_combined_speaker_and_no_global_encoding(real_rows):
    df, _ = I.parse_rows(real_rows)
    assert "Speaker1&2" in df.speaker.tolist()
    assert df.global_encoding.isna().all()


def test_whole_text_annotation_with_speaker_and_labels(real_rows):
    df, _ = I.parse_rows(real_rows)
    a = df[df.is_annotation]
    assert a.annotation.tolist() == ["students working in groups"]
    assert int(a.constructivism.item()) == 1 and a.start.item() == 1530.0


def test_non_contiguous_episode_reported(real_rows):
    rows = real_rows + [rl("Speaker1", "back again", T(16, 0), 1, 1)]
    _, D = I.parse_rows(rows)
    assert D["non_contiguous_episodes"] == [dict(row=14, episode=1)]


def test_real_layout_xlsx_roundtrip(real_rows, tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    for r in real_rows:
        ws.append(list(r))
    ws.merge_cells("E1:F1")                    # 'LT' spans the label columns as in the real sheet
    p = tmp_path / "t.xlsx"
    wb.save(p)
    rows, sheet, _ = I.read_rows(p)
    df, D = I.parse_rows(rows)
    assert D["episode_method"] == "episode_column" and df.episode_id.nunique() == 2 and len(df) == 11
