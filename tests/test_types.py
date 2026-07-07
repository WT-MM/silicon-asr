"""Tests for segmenting and result types."""

from silicon_asr.types import Segment, Token, tokens_to_segments


def toks(*pairs: tuple[float, str]) -> list[Token]:
    return [Token(start=at, text=text) for at, text in pairs]


def test_empty() -> None:
    assert tokens_to_segments([]) == []


def test_single_sentence() -> None:
    segments = tokens_to_segments(toks((0.0, "▁Hello"), (0.4, "▁there"), (0.6, ".")))
    assert len(segments) == 1
    assert segments[0].text == "Hello there."
    assert segments[0].start == 0.0


def test_split_on_sentence_end() -> None:
    segments = tokens_to_segments(toks((0.0, "▁Hi"), (0.2, "."), (0.5, "▁Bye"), (0.7, ".")))
    assert [s.text for s in segments] == ["Hi.", "Bye."]


def test_split_on_gap() -> None:
    segments = tokens_to_segments(toks((0.0, "▁one"), (2.0, "▁two")))
    assert len(segments) == 2


def test_split_on_length() -> None:
    tokens = toks(*((i * 0.5, f"▁w{i}") for i in range(20)))
    segments = tokens_to_segments(tokens)
    assert len(segments) > 1
    assert all(s.end - s.start <= 7.0 for s in segments)


def test_segment_dataclass() -> None:
    s = Segment(start=1.0, end=2.0, text="x")
    assert s.end > s.start
