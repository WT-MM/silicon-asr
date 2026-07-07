"""Tests for CLI helpers."""

from silicon_asr.cli import segments_to_srt, word_error_rate
from silicon_asr.types import Segment


def test_srt_format() -> None:
    srt = segments_to_srt([Segment(start=0.0, end=1.5, text="Hello.")])
    assert srt.splitlines()[0] == "1"
    assert "00:00:00,000 --> 00:00:01,500" in srt
    assert "Hello." in srt


def test_wer_identical_ignores_case_and_punctuation() -> None:
    assert word_error_rate("Hello, there!", "hello there") == 0.0


def test_wer_counts_substitutions() -> None:
    assert word_error_rate("the quick brown dog", "the quick brown fox") == 0.25


def test_wer_counts_deletions_and_insertions() -> None:
    assert word_error_rate("quick fox", "the quick brown fox") == 0.5
    assert word_error_rate("the very quick brown fox", "the quick brown fox") == 0.25


def test_wer_stays_exact_on_repetitive_text() -> None:
    # difflib's greedy matching collapses on periodic text; the Levenshtein
    # DP must stay globally optimal. One substitution in 900 words.
    ref = "the quick brown fox jumps over the lazy dog " * 100
    hyp = ref.replace("lazy dog " * 1, "crazy dog ", 1)
    assert abs(word_error_rate(hyp, ref) - 1 / 900) < 1e-9


def test_wer_empty_reference() -> None:
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("something", "") == 1.0
