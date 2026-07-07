"""Baseline runner: whisper-large-v3-turbo via mlx-whisper (Apple GPU)."""

from __future__ import annotations

import logging

from silicon_asr.types import Segment, TranscriptionResult

logger = logging.getLogger(__name__)

MODEL_ID = "mlx-community/whisper-large-v3-turbo"


class WhisperMlx:
    name = "whisper-mlx-turbo"

    def __init__(self) -> None:
        import mlx_whisper  # noqa: F401, PLC0415

    def transcribe_file(self, path: str) -> TranscriptionResult:
        import mlx_whisper  # noqa: PLC0415

        result = mlx_whisper.transcribe(path, path_or_hf_repo=MODEL_ID, condition_on_previous_text=False)
        segments = [
            Segment(start=float(s["start"]), end=float(s["end"]), text=str(s["text"]).strip())
            for s in result["segments"]
        ]
        return TranscriptionResult(text=str(result["text"]).strip(), segments=segments)
