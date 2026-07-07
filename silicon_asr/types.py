"""Result types shared by all runners."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

SENTENCE_ENDINGS = (".", "!", "?", "。", "！", "？")

# Segmenting heuristics for subtitle-friendly output.
MAX_SEGMENT_SECONDS = 6.0
SEGMENT_GAP_SECONDS = 0.8


@dataclass
class Token:
    """A decoded token with its emission time (seconds from audio start)."""

    start: float
    text: str


@dataclass
class Segment:
    """A subtitle-sized span of transcribed speech."""

    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    text: str
    segments: list[Segment]
    tokens: list[Token] = field(default_factory=list)


class Runner(Protocol):
    """A loaded ASR model that can transcribe a media file."""

    name: str

    def transcribe_file(self, path: str) -> TranscriptionResult:
        """Transcribe any media file ffmpeg can decode."""
        ...


def tokens_to_segments(tokens: list[Token]) -> list[Segment]:
    """Group tokens into subtitle-sized segments.

    Splits at sentence-ending punctuation, long inter-token gaps, or when a
    segment exceeds MAX_SEGMENT_SECONDS.
    """
    segments: list[Segment] = []
    current: list[Token] = []

    def flush() -> None:
        if not current:
            return
        text = "".join(t.text for t in current).replace("▁", " ").strip()
        if text:
            segments.append(Segment(start=current[0].start, end=current[-1].start + 0.5, text=text))
        current.clear()

    for token in tokens:
        if current:
            gap = token.start - current[-1].start
            too_long = token.start - current[0].start > MAX_SEGMENT_SECONDS
            ended = current[-1].text.rstrip().endswith(SENTENCE_ENDINGS)
            if ended or gap > SEGMENT_GAP_SECONDS or too_long:
                flush()
        current.append(token)
    flush()
    return segments
