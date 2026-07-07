"""Fixed-window scheduling and overlap stitching shared by CoreML runners.

The CoreML models take fixed 15-second inputs, so long audio is decoded in
overlapping windows. Windows are stitched by cutting each overlap at its
largest inter-token gap — i.e. at a silence — so words are never split.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from silicon_asr.audio import SAMPLE_RATE

TimedId = tuple[float, int]  # (absolute seconds, token id)


def iter_windows(audio: np.ndarray, window_samples: int, overlap_samples: int) -> Iterator[tuple[int, np.ndarray, int]]:
    """Yield (start_sample, padded_chunk, n_valid_samples) fixed-size windows."""
    hop = window_samples - overlap_samples
    for start in range(0, max(len(audio) - overlap_samples, 1), hop):
        chunk = audio[start : start + window_samples]
        n_valid = len(chunk)
        if n_valid < window_samples:
            chunk = np.pad(chunk, (0, window_samples - n_valid))
        yield start, chunk, n_valid


def stitch_windows(windows: list[list[TimedId]], starts: list[int], overlap_samples: int) -> list[TimedId]:
    """Merge overlapped windows, cutting each overlap at its largest silence."""
    overlap_s = overlap_samples / SAMPLE_RATE
    merged: list[TimedId] = []
    prev_cut = 0.0
    for i, window in enumerate(windows):
        if i == len(windows) - 1:
            cut = float("inf")
        else:
            ov_lo = starts[i + 1] / SAMPLE_RATE
            ov_hi = ov_lo + overlap_s
            in_overlap = [at for at, _ in window if ov_lo <= at < ov_hi]
            points = [ov_lo, *in_overlap, ov_hi]
            gaps = [(points[j + 1] - points[j], (points[j + 1] + points[j]) / 2) for j in range(len(points) - 1)]
            cut = max(gaps)[1]
        merged.extend(item for item in window if prev_cut <= item[0] < cut)
        prev_cut = cut
    return merged
