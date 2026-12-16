"""Run the HarmoChrono SDK on a Core ML package.

`CoreMLSession` answers `run(output_names, feeds)` like an ONNX Runtime session, so an SDK
model built from the matching ONNX graph can use Core ML for inference while the SDK keeps
doing the STFT, delay alignment and every state update (including the 10 ms graph's
convolution history shift and K/V ring buffers in `harmochrono/runtime.py`):

    from harmochrono.separation import MusicSeparator
    sep = MusicSeparator("model.onnx")              # reads shapes and metadata from ONNX
    use_coreml(sep, "sep_base_48k_fp32.mlpackage")  # inference now runs in Core ML
    vocals, accompaniment = sep.process_array(wav, 48000)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

UNITS = {"cpu": "CPU_ONLY", "gpu": "CPU_AND_GPU", "ne": "CPU_AND_NE", "all": "ALL"}


class CoreMLSession:
    def __init__(self, mlpackage: str | Path, units: str = "cpu"):
        import coremltools as ct

        self.model = ct.models.MLModel(str(mlpackage), compute_units=getattr(ct.ComputeUnit, UNITS[units]))

    def run(self, output_names, feeds):
        res = self.model.predict({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in feeds.items()})
        return [np.asarray(res[n], dtype=np.float32) for n in output_names]


def use_coreml(model, mlpackage: str | Path, units: str = "cpu"):
    """Swap an SDK model's ONNX Runtime session for Core ML (same graph, CPU path only)."""
    if getattr(model, "use_cuda_iobinding", False):
        raise ValueError("Build the SDK model on the CPU provider before switching to Core ML")
    model.sess = CoreMLSession(mlpackage, units)
    model.reset()
    return model
