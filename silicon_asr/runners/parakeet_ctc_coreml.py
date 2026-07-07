"""Parakeet CTC 110M on CoreML — the tiny/fast tier.

FluidInference's conversion of NVIDIA parakeet-ctc-110m. The AudioEncoder
emits CTC logits directly, so decoding is argmax → collapse repeats → drop
blanks, with no autoregressive loop at all.
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np

from silicon_asr.audio import SAMPLE_RATE, load_audio
from silicon_asr.runners.parakeet_coreml import download, encoder_compute_units
from silicon_asr.types import Token, TranscriptionResult, tokens_to_segments
from silicon_asr.windowing import TimedId, iter_windows, stitch_windows

logger = logging.getLogger(__name__)

MODEL_ID = "FluidInference/parakeet-ctc-110m-coreml"

WINDOW_SAMPLES = 15 * SAMPLE_RATE
ENCODER_FRAMES = 188
SECONDS_PER_FRAME = 15.0 / ENCODER_FRAMES
DEFAULT_OVERLAP_SECONDS = 3.0
BLANK_ID = 1024


class ParakeetCtcCoreML:
    name = "parakeet-ctc-coreml"

    def __init__(self, compute_units: str = "auto", overlap_seconds: float = DEFAULT_OVERLAP_SECONDS) -> None:
        import coremltools as ct  # noqa: PLC0415

        units = encoder_compute_units(compute_units)
        self._overlap = int(overlap_seconds * SAMPLE_RATE)
        root = download(MODEL_ID, ["MelSpectrogram.mlmodelc/*", "AudioEncoder.mlmodelc/*", "vocab.json"])

        t0 = time.time()
        self._mel = ct.models.CompiledMLModel(f"{root}/MelSpectrogram.mlmodelc", ct.ComputeUnit.CPU_ONLY)
        self._encoder = ct.models.CompiledMLModel(f"{root}/AudioEncoder.mlmodelc", units)
        with open(f"{root}/vocab.json", encoding="utf-8") as f:
            self._vocab = {int(k): v for k, v in json.load(f).items()}
        logger.info("Loaded %s (%s encoder) in %.2fs", MODEL_ID, compute_units, time.time() - t0)

    def _decode_window(self, audio: np.ndarray, n_valid: int) -> list[TimedId]:
        mel = self._mel.predict({"audio": audio.astype(np.float16)})
        out = self._encoder.predict(
            {
                "melspectrogram_features": mel["melspectrogram_features"],
                "input_1": np.zeros((1, 1, 1, 1), dtype=np.float16),
            }
        )
        logits = out["ctc_head_output"].astype(np.float32)  # (1, 1025, 1, 188)
        ids = logits[0, :, 0, :].argmax(axis=0)  # (188,)

        n_frames = min(ENCODER_FRAMES, int(np.ceil(n_valid / SAMPLE_RATE / SECONDS_PER_FRAME)))
        emitted: list[TimedId] = []
        prev = BLANK_ID
        for t in range(n_frames):
            token = int(ids[t])
            if token not in (BLANK_ID, prev):
                emitted.append((t * SECONDS_PER_FRAME, token))
            prev = token
        return emitted

    def transcribe_array(self, audio: np.ndarray) -> TranscriptionResult:
        """Transcribe 16 kHz mono float32 audio of any length."""
        windows: list[list[TimedId]] = []
        starts: list[int] = []
        for start, chunk, n_valid in iter_windows(audio, WINDOW_SAMPLES, self._overlap):
            base = start / SAMPLE_RATE
            windows.append([(base + at, tok) for at, tok in self._decode_window(chunk, n_valid)])
            starts.append(start)

        merged = stitch_windows(windows, starts, self._overlap)
        tokens = [Token(start=at, text=self._vocab.get(tok, "")) for at, tok in merged]
        text = "".join(t.text for t in tokens).replace("▁", " ").strip()
        return TranscriptionResult(text=text, segments=tokens_to_segments(tokens), tokens=tokens)

    def transcribe_file(self, path: str) -> TranscriptionResult:
        """Transcribe any media file ffmpeg can decode."""
        return self.transcribe_array(load_audio(path))
