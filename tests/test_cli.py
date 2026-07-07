"""Tests for CLI helpers."""

from silicon_asr.cli import segments_to_srt, word_accuracy
from silicon_asr.types import Segment


def test_srt_format() -> None:
    srt = segments_to_srt([Segment(start=0.0, end=1.5, text="Hello.")])
    assert srt.splitlines()[0] == "1"
    assert "00:00:00,000 --> 00:00:01,500" in srt
    assert "Hello." in srt


def test_word_accuracy_identical() -> None:
    assert word_accuracy("Hello, there!", "hello there") == 1.0


def test_word_accuracy_partial() -> None:
    acc = word_accuracy("the quick brown fox", "the quick brown dog")
    assert 0.6 < acc < 1.0


def test_word_accuracy_disjoint() -> None:
    assert word_accuracy("aaa bbb", "ccc ddd") == 0.0


def test_word_accuracy_survives_repetitive_text() -> None:
    # difflib's autojunk heuristic discards words appearing in >1% of the
    # sequence, collapsing scores to ~0 on repetitive transcripts.
    text = "the quick brown fox jumps over the lazy dog " * 100
    assert word_accuracy(text, text) == 1.0
