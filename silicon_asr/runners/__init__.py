"""Runner registry."""

from __future__ import annotations

from silicon_asr.types import Runner

RUNNER_NAMES = (
    "parakeet-coreml",
    "parakeet-v2-coreml",
    "parakeet-ctc-coreml",
    "parakeet-mlx",
    "whisper-mlx-turbo",
)


def create_runner(name: str, compute_units: str = "auto") -> Runner:
    """Create a runner by name, loading its model.

    Args:
        name: One of RUNNER_NAMES.
        compute_units: For CoreML runners: auto, ane, gpu, cpu, or all.

    Raises:
        ValueError: On an unknown runner name.
        RuntimeError: If the runner's dependencies are missing.
    """
    if name in ("parakeet-coreml", "parakeet-v3-coreml"):
        from silicon_asr.runners.parakeet_coreml import ParakeetCoreML  # noqa: PLC0415

        return ParakeetCoreML(variant="v3", compute_units=compute_units)
    if name == "parakeet-v2-coreml":
        from silicon_asr.runners.parakeet_coreml import ParakeetCoreML  # noqa: PLC0415

        return ParakeetCoreML(variant="v2", compute_units=compute_units)
    if name == "parakeet-ctc-coreml":
        from silicon_asr.runners.parakeet_ctc_coreml import ParakeetCtcCoreML  # noqa: PLC0415

        return ParakeetCtcCoreML(compute_units=compute_units)
    if name == "parakeet-mlx":
        from silicon_asr.runners.parakeet_mlx_runner import ParakeetMlx  # noqa: PLC0415

        return ParakeetMlx()
    if name == "whisper-mlx-turbo":
        from silicon_asr.runners.whisper_mlx_runner import WhisperMlx  # noqa: PLC0415

        return WhisperMlx()
    raise ValueError(f"unknown runner {name!r}; choose from: {', '.join(RUNNER_NAMES)}")
