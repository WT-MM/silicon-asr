"""Tests for overlap stitching (silence-gap boundary selection)."""

import numpy as np

from silicon_asr.audio import SAMPLE_RATE
from silicon_asr.windowing import iter_windows, stitch_windows

OVERLAP = 3 * SAMPLE_RATE


def test_single_window_keeps_everything() -> None:
    merged = stitch_windows([[(0.5, 1), (5.0, 2)]], [0], OVERLAP)
    assert merged == [(0.5, 1), (5.0, 2)]


def test_cut_lands_in_silence() -> None:
    # Window 0 covers 0-15s, window 1 covers 12-27s; overlap 12-15s.
    # Both windows heard a word at ~12.2s and one at ~14.8s, with silence
    # between: the cut must fall in that silence so each word is kept once.
    w0 = [(1.0, 1), (12.2, 2), (14.8, 3)]
    w1 = [(12.25, 2), (14.8, 3), (20.0, 4)]
    merged = stitch_windows([w0, w1], [0, 12 * SAMPLE_RATE], OVERLAP)
    ids = [tok for _, tok in merged]
    assert ids == [1, 2, 3, 4]


def test_no_tokens_in_overlap_cuts_at_middle() -> None:
    merged = stitch_windows([[(1.0, 1)], [(20.0, 2)]], [0, 12 * SAMPLE_RATE], OVERLAP)
    assert [tok for _, tok in merged] == [1, 2]


def test_iter_windows_pads_last() -> None:
    audio = np.ones(20 * SAMPLE_RATE, dtype=np.float32)
    windows = list(iter_windows(audio, 15 * SAMPLE_RATE, OVERLAP))
    assert [w[0] for w in windows] == [0, 12 * SAMPLE_RATE]
    start, chunk, n_valid = windows[-1]
    assert len(chunk) == 15 * SAMPLE_RATE
    assert n_valid == 8 * SAMPLE_RATE
    assert chunk[n_valid:].sum() == 0
