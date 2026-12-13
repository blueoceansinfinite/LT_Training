"""Every faster-whisper call must decode with condition_on_previous_text=False (lesson 46 hallucination fix)."""
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import config as C
import lt.align as A
import lt.infer as infer


def test_decode_options_disable_text_conditioning():
    assert C.ASR_DECODE["condition_on_previous_text"] is False
    assert C.ASR_DECODE["language"] == "en"


def test_transcribe_windows_passes_decode_options(monkeypatch, tmp_path):
    import lt.video_io as vio

    def fake_extract(video, out, s, d):
        Path(out).write_bytes(b"")
        return Path(out)

    monkeypatch.setattr(vio, "extract_audio", fake_extract)
    monkeypatch.setattr(vio, "read_wav", lambda p: np.zeros(16000, np.float32))
    seen = []

    class Model:
        def transcribe(self, audio, **kw):
            seen.append(kw)
            w = SimpleNamespace(start=0.5, end=1.0, word=" hi")
            return iter([SimpleNamespace(start=0.5, end=1.0, text=" hi", words=[w])]), None

    segs = A.transcribe_windows(Model(), "v.mp4", [(100.0, 300.0)], tmp_path)
    assert seen and seen[0]["condition_on_previous_text"] is False and seen[0]["word_timestamps"] is True
    assert segs[0]["start"] == 100.5 and segs[0]["words"][0]["start"] == 100.5


def test_dashboard_transcription_uses_shared_options():
    src = inspect.getsource(infer)
    calls = [l for l in src.splitlines() if ".transcribe(" in l and "def " not in l]
    assert calls and all("C.ASR_DECODE" in l for l in calls), calls
