"""Baseline runner: parakeet-mlx (Apple GPU via MLX)."""

from __future__ import annotations

import logging
import os
import tempfile
import time
import wave

import numpy as np

from silicon_asr.audio import SAMPLE_RATE, load_audio
from silicon_asr.types import Segment, TranscriptionResult

logger = logging.getLogger(__name__)

MODEL_ID = "mlx-community/parakeet-tdt-0.6b-v3"


class ParakeetMlx:
    name = "parakeet-mlx"

    def __init__(self) -> None:
        from parakeet_mlx import from_pretrained  # noqa: PLC0415

        t0 = time.time()
        self._model = from_pretrained(MODEL_ID)
        logger.info("Loaded %s in %.2fs", MODEL_ID, time.time() - t0)

    def transcribe_file(self, path: str) -> TranscriptionResult:
        result = self._model.transcribe(path, chunk_duration=120.0, overlap_duration=15.0)
        segments = [Segment(start=s.start, end=s.end, text=s.text) for s in result.sentences]
        return TranscriptionResult(text=result.text.strip(), segments=segments)

    def transcribe_array(self, audio: np.ndarray) -> TranscriptionResult:
        """parakeet-mlx wants a file path; round-trip through a temp WAV."""
        fd, wav_path = tempfile.mkstemp(prefix="silicon_asr_", suffix=".wav")
        os.close(fd)
        try:
            with wave.open(wav_path, "w") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            return self.transcribe_file(wav_path)
        finally:
            os.unlink(wav_path)


__all__ = ["ParakeetMlx", "load_audio"]
