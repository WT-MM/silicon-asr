"""Audio loading: anything ffmpeg can read, to 16 kHz mono float32."""

from __future__ import annotations

import shutil
import subprocess
import wave

import numpy as np

SAMPLE_RATE = 16000

_FFMPEG_TIMEOUT = 600.0


def load_audio(path: str) -> np.ndarray:
    """Load a media file as 16 kHz mono float32 in [-1, 1].

    Reads WAV files directly when already in the target format; everything
    else goes through ffmpeg.

    Raises:
        RuntimeError: If the file cannot be decoded.
    """
    if path.lower().endswith(".wav"):
        try:
            with wave.open(path) as w:
                if w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1 and w.getsampwidth() == 2:
                    data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
                    return data.astype(np.float32) / 32768.0
        except wave.Error:
            pass  # fall through to ffmpeg

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; needed to decode audio (brew install ffmpeg)")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, timeout=_FFMPEG_TIMEOUT)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed to decode {path}: {e.stderr.decode(errors='replace').strip()}") from e
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
