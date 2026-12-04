import datetime as dt

import pandas as pd
import pytest

from lt import ingest as I
from tests.conftest import H1, H2, line, marker


# ---------------- timestamps ----------------
@pytest.mark.parametrize("v,sec,kind", [
    (dt.time(0, 23, 13), 1393, "time"),
    (dt.timedelta(minutes=23, seconds=13), 1393, "timedelta"),
    (dt.datetime(1899, 12, 30, 0, 23, 13), 1393, "datetime"),
    (0.0161, 0.0161 * 86400, "dayfrac"),
    ("0:23:13", 1393, "str_hms"),
    ("00:23:13", 1393, "str_hms"),
    ("23:13", 1393, "str_ms"),
    ("00:03:02.22", 182.22, "str_hms"),
    (" 1:02:03 ", 3723, "str_hms"),
])
def test_parse_timestamp(v, sec, kind):
    s, k = I.parse_timestamp(v)
    assert k == kind
    assert s == pytest.approx(sec, abs=1e-6)


def test_dayfraction_is_not_seconds():
    # the old to_sec() bug: 0.0161 must not be read as 0.0161 seconds
    assert I.parse_timestamp(0.0161)[0] > 1000


@pytest.mark.parametrize("v", [None, "", "  ", float("nan")])
def test_parse_timestamp_blank(v):
    assert I.parse_timestamp(v) == (None, "none")


@pytest.mark.parametrize("v", ["Day1", "abc", "1:2:3:4"])
def test_parse_timestamp_bad(v):
    assert I.parse_timestamp(v) == (None, "bad")


# ---------------- labels ----------------
@pytest.mark.parametrize("v,y,kind", [
    (0, 0, "zero"), (1, 1, "one"), (1.0, 1, "one"), (2, 1, "code"), (3, 1, "code"),
    ("1", 1, "one"), ("0", 0, "zero"), ("3", 1, "code"), (None, None, "blank"), ("", None, "blank"),
    ("yes", 1, "text_yes"), ("??", None, "text_bad"),
])
def test_parse_label(v, y, kind):
    assert I.parse_label(v) == (y, kind)


# ---------------- normalisation ----------------
@pytest.mark.parametrize("v,out", [
    ("preassesment", "Preassessment"), ("Pre-assessment", "Preassessment"), ("Assesment", "Assessment"),
    ("Assessment(Formative)", "Assessment"), ("teaching", "Teaching"), ("Teaching ", "Teaching"),
])
def test_norm_section(v, out):
    assert I.norm_section(v) == (out, True)


def test_norm_section_unknown_is_flagged():
    assert I.norm_section("Recap") == ("Recap", False)


@pytest.mark.parametrize("v,out", [("Speaker 1", "Speaker1"), ("speaker1", "Speaker1"), ("Speaker1", "Speaker1"),
                                   ("SPEAKER  2", "Speaker2"), ("Speaker1&2", "Speaker1&2"),
                                   ("speaker 1 & 2", "Speaker1&2")])
def test_norm_speaker(v, out):
    assert I.norm_speaker(v) == (out, True)


def test_split_glued_speaker_in_speaker_cell():
    assert I.split_glued_speaker("Speaker 2:yes maam 245", None) == ("Speaker 2", "yes maam 245", True)


def test_split_glued_speaker_in_text_cell():
    assert I.split_glued_speaker(None, "Speaker 2: yes maam") == ("Speaker 2", "yes maam", True)


def test_split_not_glued():
    assert I.split_glued_speaker("Speaker1", "speak loudly") == ("Speaker1", "speak loudly", False)


@pytest.mark.parametrize("text,clean,note", [
    ("sit down (writing on board)", "sit down", "writing on board"),
    ("(in unison) yes sir", "yes sir", "in unison"),
    ("don't talk 'cleans boards' now", "don't talk now", "cleans boards"),
    ("the students' books", "the students' books", ""),
    ("(incomprehensible)", "", "incomprehensible"),
    ("see [points at map] here", "see here", "points at map"),
])
def test_extract_annotations(text, clean, note):
    assert I.extract_annotations(text) == (clean, note)


def test_lt_header_prefix():
    assert I.lt_for_header("Beha") == "behaviourism"
    assert I.lt_for_header("Behaviorism") == "behaviourism"
    assert I.lt_for_header("Cogn") == "cognitivism"
    assert I.lt_for_header("Constru") == "constructivism"
    assert I.lt_for_header("Cognitive Process") is None
    assert I.lt_for_header("Conceptual") is None
    assert I.lt_for_header("C") is None


# ---------------- layout ----------------
def test_layout_two_row_header(sheet_rows):
    L = I.find_layout(sheet_rows)
    assert (L.header_row, L.sub_row) == (0, 1)
    assert L.lt == {"behaviourism": 14, "cognitivism": 15, "constructivism": 16}
    assert "x_knowledge_metacognitive" in L.extra
    assert "x_cognitive_process_create" in L.extra


def test_layout_lt_right_after_timestamp():
    # older template: LT columns directly after the timestamp -> mapped by name, never by letter
    h1 = ["Global encoding", "Speaker", "Transcript", "Time stamp", "LT", None, None, "Knowledge", None]
    h2 = [None, None, None, None, "Behaviourism", "Cognitivism", "Constructivism", "Factual", "Conceptual"]
    L = I.find_layout([tuple(h1), tuple(h2)])
    assert L.lt == {"behaviourism": 4, "cognitivism": 5, "constructivism": 6}


def test_layout_single_header_row():
    h = ["Global Encoding", "Speaker", "Transcript", "Time stamp", "Behaviourism", "Cognitivism", "Constructivism"]
    rows = [tuple(h), ("Teaching", "Speaker1", "hello", "00:00:04", 1, 0, 0)]
    L = I.find_layout(rows)
    assert L.sub_row is None
    assert L.lt["cognitivism"] == 5


# ---------------- full parse ----------------
@pytest.fixture
def parsed(sheet_rows):
    return I.parse_rows(sheet_rows)


def test_episode_markers(parsed):
    df, D = parsed
    assert [(m["episode"], m["title"], m["column"]) for m in D["markers"]] == [
        (1, "Leaf venation", "A"), (2, "Increasing and Decreasing function", "C")]
    assert sorted(df.episode_id.unique()) == [1, 2]
    assert D["header_repeats"] == [12]
    # marker and header rows never become lines
    assert not df.text_raw.str.contains("Episode").any()
    assert not (df.text_raw == "Transcript").any()


def test_number_only_marker():
    rows = [tuple(H1), tuple(H2), marker(1), line("Teaching", "Speaker1", "a", "0:00:05", beh=1),
            line(None, None, "b", "0:10:00", beh=1), marker("2", col=2), line("Teaching", "Speaker1", "c", "0:00:03")]
    df, D = I.parse_rows(rows)
    assert [m["method"] for m in D["markers"]] == ["number_only", "number_only"]
    assert df.groupby("episode_id").size().to_dict() == {1: 2, 2: 1}
    assert D["crosscheck"]["markers_without_reset"] == []


def test_out_of_sequence_number_is_not_a_marker():
    rows = [tuple(H1), tuple(H2), marker("Episode 1"), line("Teaching", "Speaker1", "a", "0:00:05"),
            marker(16, col=2)]
    df, D = I.parse_rows(rows)
    assert len(D["markers"]) == 1
    assert D["rejected_number_markers"] == [dict(row=5, value=16)]


def test_timestamp_reset_crosscheck():
    rows = [tuple(H1), tuple(H2), marker("Episode 1"), line("Teaching", "Speaker1", "a", "0:20:00"),
            line(None, None, "b", "0:30:00"), line(None, None, "c", "0:00:10"),   # reset without a marker
            marker("Episode 2"), line("Teaching", "Speaker1", "d", "0:15:00")]       # marker without reset
    df, D = I.parse_rows(rows)
    assert [r["row"] for r in D["crosscheck"]["resets_without_marker"]] == [6]
    assert [m["episode"] for m in D["crosscheck"]["markers_without_reset"]] == [2]


def test_no_markers_falls_back_to_resets():
    rows = [tuple(H1), tuple(H2), line("Teaching", "Speaker1", "a", "0:20:00"),
            line(None, None, "b", "0:30:00"), line("Teaching", "Speaker1", "c", "0:00:10")]
    df, D = I.parse_rows(rows)
    assert D["episode_method"] == "timestamp_reset"
    assert df.episode_id.tolist() == [1, 1, 2]


def test_forward_fill_within_episode(parsed):
    df, _ = parsed
    e1 = df[df.episode_id == 1].set_index("row_in_sheet")
    assert e1.loc[5, "global_encoding"] == "Preassessment"      # inherited
    assert e1.loc[5, "speaker"] == "Speaker1"                    # inherited
    assert e1.loc[8, "global_encoding"] == "Teaching"
    assert e1.loc[11, "global_encoding"] == "Assessment"
    # ffill must not cross episodes: episode 2 starts with its own values
    e2 = df[df.episode_id == 2]
    assert e2.global_encoding.iloc[0] == "Preassessment"


def test_ffill_does_not_cross_episode_boundary():
    rows = [tuple(H1), tuple(H2), marker("Episode 1"), line("Teaching", "Speaker2", "a", "0:00:05"),
            marker("Episode 2"), line(None, None, "b", "0:00:03")]
    df, _ = I.parse_rows(rows)
    b = df[df.episode_id == 2].iloc[0]
    assert pd.isna(b.global_encoding)
    assert b.speaker == ""


def test_glued_speaker_split(parsed):
    df, D = parsed
    r = df.set_index("row_in_sheet").loc[6]
    assert (r.speaker, r.text) == ("Speaker2", "yes maam 245")
    assert 6 in D["glued"]


def test_annotation_row(parsed):
    df, _ = parsed
    r = df.set_index("row_in_sheet").loc[7]
    assert bool(r.is_annotation)
    assert r.annotation.startswith("Teacher giving time")
    assert r.text == ""
    assert r.start == pytest.approx(15.0)                       # previous line's time
    assert pd.isna(r.behaviourism)                              # blank labels stay missing on annotation rows


def test_inline_annotations(parsed):
    df, _ = parsed
    r = df.set_index("row_in_sheet")
    assert (r.loc[5, "text"], r.loc[5, "annotation"]) == ("sit down all of you", "writing on board")
    assert (r.loc[9, "text"], r.loc[9, "annotation"]) == ("don't talk, now", "cleans boards")


def test_label_binarisation_and_style(parsed):
    df, D = parsed
    r = df.set_index("row_in_sheet")
    assert r.loc[8, "cognitivism"] == 1            # '2' in the Cognitivism column -> present
    assert r.loc[14, "constructivism"] == 1        # '3' in Constructivism
    assert D["coding_style"] == {1: "mixed", 2: "mixed"}


def test_binary_style():
    rows = [tuple(H1), tuple(H2), marker("Episode 1"), line("Teaching", "Speaker1", "a", "0:00:05", beh=1)]
    _, D = I.parse_rows(rows)
    assert D["coding_style"] == {1: "binary"}


def test_out_of_order_kept_in_sheet_order(parsed):
    df, _ = parsed
    e1 = df[(df.episode_id == 1) & ~df.is_annotation]
    assert e1.row_in_sheet.is_monotonic_increasing
    r = df.set_index("row_in_sheet")
    assert bool(r.loc[10, "ts_out_of_order"])


def test_end_time_estimation(parsed):
    df, _ = parsed
    r = df.set_index("row_in_sheet")
    assert r.loc[4, "end"] == pytest.approx(9.0)                  # next start
    assert r.loc[8, "end"] == pytest.approx(62.22 + 20)           # capped at start + MAX_LINE_SEC (next is 90 s)
    assert r.loc[9, "end"] == pytest.approx(90 + 5)               # next start (70 s) earlier -> +5 s
    assert r.loc[11, "end"] == pytest.approx(180 + 5)             # last line of episode -> +5 s
    assert r.loc[6, "end"] == pytest.approx(15 + 20)              # annotation row in between is skipped
    assert df.end_is_estimated.all()


def test_dayfraction_timestamp_in_sheet(parsed):
    df, _ = parsed
    assert df.set_index("row_in_sheet").loc[16, "start"] == pytest.approx(0.0161 * 86400)


def test_episode_map_roundtrip(parsed, tmp_path):
    df, _ = parsed
    t = I.episode_map_template(df, tmp_path, "{episode_id}.mp4")
    assert t.episode_id.tolist() == [1, 2]
    assert t.video_file.tolist() == ["1.mp4", "2.mp4"]
    t.loc[0, "episode_name"] = "20220801_130515_6A_Sci_Svs"
    t.loc[1, "episode_name"] = "17_08_math_12a; 20220817_133239_Jkp_Math_12A"
    t.loc[1, "teacher_speaker"] = "Speaker2"
    p = tmp_path / "m.csv"
    t.to_csv(p, index=False)
    m = I.load_episode_map(p)
    n2e = I.name_to_episode(m)
    assert n2e["17_08_math_12a"] == 2 and n2e["20220817_133239_jkp_math_12a"] == 2
    out = I.apply_episode_map(df, m)
    assert out[out.episode_id == 2].set_index("row_in_sheet").loc[15, "is_teacher"] == True  # noqa: E712
    assert out[out.episode_id == 2].set_index("row_in_sheet").loc[16, "is_teacher"] == False  # Speaker1 != Speaker2
    assert out[out.episode_id == 2].set_index("row_in_sheet").loc[16, "video_id"] == "2"


def test_read_rows_xlsx(sheet_rows, tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Other"
    ws.append(["not", "a", "coding", "sheet"])
    ws2 = wb.create_sheet("Coding")
    for r in sheet_rows:
        ws2.append(list(r))
    p = tmp_path / "s.xlsx"
    wb.save(p)
    rows, sheet, sheets = I.read_rows(p)
    assert sheet == "Coding" and sheets == ["Other", "Coding"]
    df, D = I.parse_rows(rows)
    assert sorted(df.episode_id.unique()) == [1, 2]


def test_excel_duration_over_24h():
    assert I.parse_timestamp(dt.datetime(1899, 12, 31, 0, 10, 0))[0] == pytest.approx(86400 + 600)


def test_marker_above_header_row():
    rows = [marker("Episode 1- First lesson"), tuple(H1), tuple(H2),
            line("Teaching", "Speaker1", "a", "0:00:05", beh=1), line(None, None, "b", "0:20:00"),
            marker("Episode 2- Second"), line("Teaching", "Speaker1", "c", "0:00:03")]
    df, D = I.parse_rows(rows)
    assert [m["episode"] for m in D["markers"]] == [1, 2]
    assert df.groupby("episode_id").size().to_dict() == {1: 2, 2: 1}
    assert D["before_first_marker"] == []


def test_number_marker_takes_title_from_other_cell():
    r = [None] * 21
    r[0], r[2] = 3, "Increasing and Decreasing function"
    rows = [tuple(H1), tuple(H2), marker("Episode 2"), line("Teaching", "Speaker1", "a", "0:30:00"),
            tuple(r), line("Teaching", "Speaker1", "b", "0:00:04")]
    _, D = I.parse_rows(rows)
    assert D["markers"][1]["title"] == "Increasing and Decreasing function"


def test_episode_column_single_header():
    """Layout of the real sheet (as in the derived copy): one header row, an 'Episode' column, no marker rows."""
    h = ["Global Encoding", "Speaker", "Transcript", "Time stamp", "Factual", "Behaviourism", "Cognitivism",
         "Constructivism", "Episode"]
    rows = [tuple(h),
            ("Preassessment", "Speaker1", "a", "00:00:04", 0, 1, 0, 1, 1),
            (None, "Speaker2", "b", "00:00:09", 0, 1, 0, 1, None),          # blank -> previous episode
            ("Teaching", "Speaker1", "c", "00:30:00", 0, 0, 1, 0, 1),
            ("Teaching", "Speaker1", "d", "00:31:00", 0, 0, 1, 0, 2),       # no timestamp reset here
            ("Teaching", "Speaker1", "e", "00:00:03", 0, 0, 1, 0, 3)]
    df, D = I.parse_rows(rows)
    assert D["episode_method"] == "episode_column"
    assert df.groupby("episode_id").size().to_dict() == {1: 3, 2: 1, 3: 1}
    assert D["episode_cell_problems"] == [dict(row=3, value=None, inherited=1)]   # blank -> inherited
    assert [m["episode"] for m in D["crosscheck"]["markers_without_reset"]] == [2]
    assert "x_episode" not in df.columns


@pytest.mark.skip(reason="origin/main behaviour (name-valued Episode column -> ids in order of appearance) "
                         "was not adopted in the merge: m4-full-cv ingest wins (validated on the real sheet)")
def test_episode_column_with_names():
    h = ["Speaker", "Transcript", "Time stamp", "Behaviourism", "Cognitivism", "Constructivism", "Episode name"]
    rows = [tuple(h), ("Speaker1", "a", "0:00:01", 1, 0, 0, "20220817_124545_11b_chem_tr"),
            ("Speaker1", "b", "0:00:02", 1, 0, 0, "Episode 7- Leaves"), ("Speaker1", "c", "0:00:03", 1, 0, 0, "17_08_math_12a"),
            ("Speaker1", "d", "0:00:04", 1, 0, 0, "20220817_124545_11b_chem_tr")]
    df, D = I.parse_rows(rows)
    assert df.set_index("row_in_sheet").episode_id.to_dict() == {2: 1, 3: 7, 4: 2, 5: 1}
    assert D["episode_column_noncontiguous"] == [1]
    assert df.episode_title.tolist()[0] == "20220817_124545_11b_chem_tr"
