"""silicon-asr CLI: transcribe media and benchmark runners."""

from __future__ import annotations

import difflib
import logging
import re
import sys
import time
from argparse import ArgumentParser

from silicon_asr.runners import RUNNER_NAMES, create_runner
from silicon_asr.types import Segment

logger = logging.getLogger(__name__)


def _format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def segments_to_srt(segments: list[Segment]) -> str:
    """Render segments as an SRT document."""
    lines: list[str] = []
    for i, seg in enumerate(segments, start=1):
        lines += [str(i), f"{_format_timestamp(seg.start)} --> {_format_timestamp(seg.end)}", seg.text, ""]
    return "\n".join(lines)


def word_accuracy(hypothesis: str, reference: str) -> float:
    """Similarity of two transcripts in [0, 1] (word-level, case/punct-insensitive)."""
    norm = lambda s: re.sub(r"[^\w\s]", "", s.lower()).split()  # noqa: E731
    # autojunk=False: the default heuristic discards frequent words, which
    # zeroes out scores on repetitive transcripts.
    return difflib.SequenceMatcher(None, norm(reference), norm(hypothesis), autojunk=False).ratio()


def cmd_transcribe(args: "argparse.Namespace") -> None:  # type: ignore[name-defined]  # noqa: F821
    runner = create_runner(args.runner, compute_units=args.compute_units)
    result = runner.transcribe_file(args.media)
    if args.srt:
        with open(args.srt, "w", encoding="utf-8") as f:
            f.write(segments_to_srt(result.segments))
        print(f"Wrote {len(result.segments)} segments: {args.srt}")
    else:
        print(result.text)


def cmd_bench(args: "argparse.Namespace") -> None:  # type: ignore[name-defined]  # noqa: F821
    from silicon_asr.audio import SAMPLE_RATE, load_audio  # noqa: PLC0415

    duration = len(load_audio(args.media)) / SAMPLE_RATE
    reference = None
    if args.reference:
        with open(args.reference, encoding="utf-8") as f:
            reference = f.read()

    rows = []
    for name in args.runners.split(","):
        name = name.strip()
        t0 = time.time()
        try:
            runner = create_runner(name, compute_units=args.compute_units)
        except (RuntimeError, ImportError) as e:
            print(f"skipping {name}: {e}", file=sys.stderr)
            continue
        load_s = time.time() - t0

        # Warmup, then timed runs.
        runner.transcribe_file(args.media)
        times = []
        result = None
        for _ in range(args.runs):
            t0 = time.time()
            result = runner.transcribe_file(args.media)
            times.append(time.time() - t0)
        best = min(times)
        acc = word_accuracy(result.text, reference) if reference and result else None
        rows.append((name, load_s, best, duration / best, acc))

    print(f"\naudio: {args.media} ({duration:.0f}s), best of {args.runs} runs after warmup\n")
    header = "| runner | load (s) | transcribe (s) | x realtime |" + (" word acc |" if reference else "")
    print(header)
    print("|" + "---|" * (5 if reference else 4))
    for name, load_s, best, rtf, acc in rows:
        acc_cell = f" {acc:.3f} |" if acc is not None else (" |" if reference else "")
        print(f"| {name} | {load_s:.2f} | {best:.2f} | {rtf:.0f}x |{acc_cell}")


def main() -> None:
    """Entry point for silicon-asr."""
    parser = ArgumentParser(description="Fast local ASR on Apple silicon")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("transcribe", help="Transcribe a media file")
    p_tr.add_argument("media")
    p_tr.add_argument("--runner", default="parakeet-coreml", choices=RUNNER_NAMES)
    p_tr.add_argument("--compute-units", default="auto", help="CoreML: auto, ane, gpu, cpu, all")
    p_tr.add_argument("--srt", default=None, help="Write subtitles here instead of printing text")
    p_tr.set_defaults(func=cmd_transcribe)

    p_be = sub.add_parser("bench", help="Benchmark runners on a media file")
    p_be.add_argument("media")
    p_be.add_argument("--runners", default="parakeet-coreml,parakeet-mlx")
    p_be.add_argument("--compute-units", default="auto")
    p_be.add_argument("--runs", type=int, default=2)
    p_be.add_argument("--reference", default=None, help="Reference transcript file for word accuracy")
    p_be.set_defaults(func=cmd_bench)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
