"""Chunking must not change native frame boundaries or restart the FIR."""

import asyncio
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pipecat")
from integrations.pipecat.harmochrono_filter import HarmoChronoAudioFilter


@pytest.mark.parametrize("model", ["tse_16k", "se_base_48k"])
def test_irregular_packets(model):
    folder = os.getenv("HARMOCHRONO_TEST_V12")
    if not folder:
        pytest.skip("Set HARMOCHRONO_TEST_V12 for real audio filtering")
    model_path = Path(folder) / model / "model_int8.onnx"
    processor = HarmoChronoAudioFilter(
        model_id=model, onnx_path=model_path, threads=1, mode="neutral" if model == "tse_16k" else "keep"
    )
    x = np.random.default_rng(7).integers(-9000, 9000, 9931, dtype=np.int16)

    async def run(size):
        await processor.start(24000)
        output = [await processor.filter(x[i : i + size].tobytes()) for i in range(0, len(x), size)]
        await processor.stop()
        return b"".join(output)

    y = asyncio.run(run(len(x)))
    assert np.any(np.frombuffer(y, dtype=np.int16))
    assert y == asyncio.run(run(137))
