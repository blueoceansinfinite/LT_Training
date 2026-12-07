"""ffmpeg helpers shared by alignment, pose extraction, QA overlays and the dashboard.

Decoding goes through an ffmpeg pipe (sequential, multi-threaded, optional NVDEC with hwaccel='cuda'),
never frame-by-frame seeking.
"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


def need_ffmpeg():
    for b in ("ffmpeg", "ffprobe"):
        if not shutil.which(b):
            raise RuntimeError(f"{b} not found on PATH (install ffmpeg; on Windows: winget install Gyan.FFmpeg)")


def probe(path):
    """-> dict(width, height, fps, duration) of the first video stream."""
    need_ffmpeg()
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    num, den = s.get("r_frame_rate", "0/1").split("/")
    return dict(width=int(s["width"]), height=int(s["height"]), fps=float(num) / max(float(den), 1),
                duration=float(j["format"]["duration"]))


def out_size(w, h, max_w):
    if w <= max_w:
        return w, h - h % 2
    return max_w, int(round(h * max_w / w / 2)) * 2


def frames(path, fps, start=0.0, end=None, max_w=1280, hwaccel=None):
    """Yield (t_video_sec, bgr uint8 HxWx3) at `fps` frames per second, starting at `start`.
    The fps filter picks the frame nearest each i/fps tick, so t is accurate to half a source frame."""
    info = probe(path)
    w, h = out_size(info["width"], info["height"], max_w)
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if end is not None:
        cmd += ["-t", f"{max(end - start, 0):.3f}"]
    cmd += ["-an", "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    n = w * h * 3
    # stderr goes to a temp file, never an unread pipe: a video with many decode errors would fill the pipe,
    # block ffmpeg and hang this generator forever
    import tempfile
    errf = tempfile.TemporaryFile()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, bufsize=n * 4)
    i = 0
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield start + i / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        p.stdout.close()
        p.kill()
        p.wait()
        errf.close()


def frame_at(path, t, max_w=1280):
    """One frame at time t (contact sheets; a few calls only)."""
    for _, f in frames(path, 1.0, start=max(t, 0), end=max(t, 0) + 1.0, max_w=max_w):
        return f
    return None


def extract_audio(path, out_wav, start=0.0, dur=None, sr=16000):
    need_ffmpeg()
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(out_wav)]
    subprocess.run(cmd, check=True)
    return Path(out_wav)


def whisper_cuda_dlls():
    """Windows: let faster-whisper (ctranslate2) load cuBLAS 12 / cuDNN 9 from the CUDA torch wheel's own lib folder,
    instead of installing nvidia-cublas-cu12 / nvidia-cudnn-cu12 (pip installs must never touch the CUDA torch).
    No-op elsewhere or when torch has no such folder."""
    import os
    import sys
    if sys.platform != "win32":
        return
    try:
        import torch
    except ImportError:
        return
    lib = Path(torch.__file__).parent / "lib"
    if (lib / "cublas64_12.dll").exists() and str(lib) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")


def read_wav(path):
    """16-bit mono WAV (from extract_audio) -> float32 array in [-1, 1].
    Passed to faster-whisper as an array so it never decodes files itself: faster-whisper 1.2.1's PyAV decoder calls
    av.open(metadata_errors=...), which PyAV 19 rejects (TypeError)."""
    import wave
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, f"{path}: expected 16-bit mono"
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return x.astype(np.float32) / 32768.0


class VideoWriter:
    """H.264 mp4 writer fed with BGR frames through ffmpeg (browser-playable, unlike cv2's mp4v).
    audio_from=(video, start, dur) muxes that audio segment in (used for alignment clips)."""

    def __init__(self, out, w, h, fps, audio_from=None):
        need_ffmpeg()
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
        if audio_from:
            v, s, d = audio_from
            cmd += ["-ss", f"{s:.3f}", "-t", f"{d:.3f}", "-i", str(v), "-map", "0:v", "-map", "1:a", "-c:a", "aac",
                    "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
        import tempfile
        self.errf = tempfile.TemporaryFile()                 # not a pipe: see frames()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.errf)
        self.out = Path(out)

    def write(self, frame):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.p.stdin.close()
        rc = self.p.wait()
        self.errf.seek(0)
        err = self.errf.read().decode(errors="replace")
        self.errf.close()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.out}: {err[-500:]}")
        return self.out


def put_text_block(img, lines, org=(10, 30), scale=0.6, color=(255, 255, 255), bg=(0, 0, 0), thick=1, max_chars=90):
    """Wrapped text with a dark box behind it (cv2 renders ASCII only; others become '?')."""
    import textwrap

    import cv2
    rows = []
    for ln in lines:
        ln = ln.encode("ascii", "replace").decode()
        rows += textwrap.wrap(ln, max_chars) or [""]
    if not rows:
        return img
    lh = int(28 * scale / 0.6)
    x, y = org
    wmax = max(cv2.getTextSize(r, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] for r in rows)
    cv2.rectangle(img, (x - 6, y - lh + 4), (x + wmax + 6, y + lh * (len(rows) - 1) + 10), bg, -1)
    for i, r in enumerate(rows):
        cv2.putText(img, r, (x, y + i * lh), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return img
