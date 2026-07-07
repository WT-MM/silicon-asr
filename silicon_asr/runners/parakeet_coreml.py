"""Parakeet TDT (0.6B v3 / v2) on CoreML — Apple Neural Engine from Python.

Runs FluidInference's CoreML conversions (CC-BY-4.0, converted from NVIDIA's
parakeet-tdt-0.6b checkpoints) via coremltools. The FastConformer encoder
runs on the ANE (or GPU); the LSTM prediction network and joint run on CPU —
the ANE has no LSTM kernel, and the fused JointDecision model already folds
argmax and the TDT duration head into the graph so the Python decode loop
stays cheap.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

import numpy as np

from silicon_asr.audio import SAMPLE_RATE, load_audio
from silicon_asr.types import Token, TranscriptionResult, tokens_to_segments
from silicon_asr.windowing import TimedId, iter_windows, stitch_windows

logger = logging.getLogger(__name__)

WINDOW_SAMPLES = 15 * SAMPLE_RATE  # fixed 15 s encoder input
ENCODER_FRAMES = 188  # per 15 s window
SECONDS_PER_FRAME = 15.0 / ENCODER_FRAMES
DEFAULT_OVERLAP_SECONDS = 3.0
MAX_SYMBOLS_PER_FRAME = 10


@dataclass(frozen=True)
class TdtVariant:
    model_id: str
    vocab_file: str
    blank_id: int  # = the joint's class count minus one; NOT always len(vocab)
    fused_mel_encoder: bool  # v3 ships MelEncoder; v2 ships Melspectrogram + Encoder


TDT_VARIANTS: dict[str, TdtVariant] = {
    "v3": TdtVariant("FluidInference/parakeet-tdt-0.6b-v3-coreml", "parakeet_v3_vocab.json", 8192, True),
    # v2's vocab json has stray entries past 1024; the model's blank is 1024.
    "v2": TdtVariant("FluidInference/parakeet-tdt-0.6b-v2-coreml", "parakeet_vocab.json", 1024, False),
}

ENCODER_UNIT_NAMES = ("auto", "ane", "gpu", "cpu", "all")


def encoder_compute_units(name: str) -> "ct.ComputeUnit":  # type: ignore[name-defined]  # noqa: F821
    """Map a compute-units name to the CoreML enum for the encoder."""
    import coremltools as ct  # noqa: PLC0415

    units = {
        "auto": ct.ComputeUnit.CPU_AND_NE,
        "ane": ct.ComputeUnit.CPU_AND_NE,
        "gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu": ct.ComputeUnit.CPU_ONLY,
        "all": ct.ComputeUnit.ALL,
    }.get(name)
    if units is None:
        raise ValueError(f"compute_units must be one of {'/'.join(ENCODER_UNIT_NAMES)}, got {name!r}")
    return units


def download(model_id: str, patterns: list[str]) -> str:
    """Fetch model files from the Hub, returning the local snapshot root."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return snapshot_download(model_id, allow_patterns=patterns)


class ParakeetCoreML:
    def __init__(
        self,
        variant: str = "v3",
        compute_units: str = "auto",
        overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
    ) -> None:
        import coremltools as ct  # noqa: PLC0415

        spec = TDT_VARIANTS[variant]
        self.name = f"parakeet-{variant}-coreml"
        units = encoder_compute_units(compute_units)
        self._overlap = int(overlap_seconds * SAMPLE_RATE)

        files = ["Decoder.mlmodelc/*", "JointDecision.mlmodelc/*", spec.vocab_file]
        files += (
            ["MelEncoder.mlmodelc/*"]
            if spec.fused_mel_encoder
            else [
                "Melspectrogram_v2.mlmodelc/*",
                "Encoder.mlmodelc/*",
            ]
        )
        root = download(spec.model_id, files)

        t0 = time.time()
        if spec.fused_mel_encoder:
            self._mel = None
            self._encoder = ct.models.CompiledMLModel(f"{root}/MelEncoder.mlmodelc", units)
        else:
            self._mel = ct.models.CompiledMLModel(f"{root}/Melspectrogram_v2.mlmodelc", ct.ComputeUnit.CPU_ONLY)
            self._encoder = ct.models.CompiledMLModel(f"{root}/Encoder.mlmodelc", units)
        # Decoder and joint pinned to CPU: no ANE LSTM kernel, and the tiny
        # per-step calls are fastest there.
        self._decoder = ct.models.CompiledMLModel(f"{root}/Decoder.mlmodelc", ct.ComputeUnit.CPU_ONLY)
        self._joint = ct.models.CompiledMLModel(f"{root}/JointDecision.mlmodelc", ct.ComputeUnit.CPU_ONLY)
        with open(f"{root}/{spec.vocab_file}", encoding="utf-8") as f:
            self._vocab = {int(k): v for k, v in json.load(f).items()}
        self._blank = spec.blank_id
        logger.info("Loaded %s (%s encoder) in %.2fs", spec.model_id, compute_units, time.time() - t0)

    def _encode(self, audio: np.ndarray, n_valid: int) -> tuple[np.ndarray, int]:
        if self._mel is None:
            out = self._encoder.predict(
                {
                    "audio_signal": audio[None, :].astype(np.float32),
                    "audio_length": np.array([n_valid], dtype=np.int32),
                }
            )
        else:
            mel = self._mel.predict(
                {
                    "audio_signal": audio[None, :].astype(np.float32),
                    "audio_length": np.array([n_valid], dtype=np.int32),
                }
            )
            out = self._encoder.predict(
                {
                    "mel": mel["melspectrogram"].astype(np.float32),
                    "mel_length": mel["melspectrogram_length"].astype(np.int32),
                }
            )
        return out["encoder"].astype(np.float32), int(out["encoder_length"][0])

    def _decoder_step(self, token: int, h: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out = self._decoder.predict(
            {
                "targets": np.array([[token]], dtype=np.int32),
                "target_length": np.array([1], dtype=np.int32),
                "h_in": h,
                "c_in": c,
            }
        )
        return (
            out["decoder"].astype(np.float32),
            out["h_out"].astype(np.float32),
            out["c_out"].astype(np.float32),
        )

    def _decode_window(self, audio: np.ndarray, n_valid: int) -> list[TimedId]:
        """TDT greedy decode of one window -> [(window-relative seconds, token id)]."""
        enc, n_frames = self._encode(audio, n_valid)

        h = np.zeros((2, 1, 640), np.float32)
        c = np.zeros((2, 1, 640), np.float32)
        dec_out, h, c = self._decoder_step(self._blank, h, c)

        emitted: list[TimedId] = []
        t = 0
        symbols_here = 0
        while t < n_frames:
            j = self._joint.predict(
                {"encoder_step": np.ascontiguousarray(enc[:, :, t : t + 1]), "decoder_step": dec_out}
            )
            token = int(j["token_id"].reshape(-1)[0])
            duration = int(j["duration"].reshape(-1)[0])
            if token != self._blank:
                emitted.append((t * SECONDS_PER_FRAME, token))
                dec_out, h, c = self._decoder_step(token, h, c)
                symbols_here += 1
            if duration > 0:
                t += duration
                symbols_here = 0
            elif token == self._blank or symbols_here >= MAX_SYMBOLS_PER_FRAME:
                t += 1
                symbols_here = 0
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
