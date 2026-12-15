"""Sample-rate contracts and a bounded, phase-continuous resampler."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Geometry:
    sample_rate: int
    n_fft: int
    hop_length: int
    n_bands: int

    @property
    def n_bins(self):
        return self.n_fft // 2 + 1

    @property
    def pad_left(self):
        return self.n_fft - self.hop_length

    @property
    def flush_frames(self):
        return math.ceil(self.pad_left / self.hop_length)

    def hann(self):
        n = np.arange(self.n_fft, dtype=np.float64)
        return (0.5 - 0.5 * np.cos(2 * math.pi * n / self.n_fft)).astype(np.float32)

    def inverse_envelope(self):
        env = np.zeros(self.hop_length, dtype=np.float64)
        w = self.hann().astype(np.float64)
        for i in range(0, self.n_fft, self.hop_length):
            piece = w[i:i + self.hop_length]
            env[:len(piece)] += piece ** 2
        return (1.0 / env).astype(np.float32)


FULLBAND = Geometry(48000, 2048, 480, 46)
WIDEBAND = Geometry(16000, 640, 160, 30)


def geometry(sample_rate):
    for spec in (FULLBAND, WIDEBAND):
        if sample_rate == spec.sample_rate:
            return spec
    raise ValueError(f"Unsupported model sample rate {sample_rate}")


def preset_config(root, preset, variant):
    """Resolve a preset without inheriting another rate's geometry.

    A single-rate legacy config can supply shared defaults at the root. In a
    multi-rate repository each model owns its sample rate and framing.
    """
    models = root.get("models", {})
    if models and preset not in models:
        raise ValueError(f"Preset {preset!r} is missing from config.json")
    selected = models.get(preset, root)
    arch = selected.get("arch_config", {})
    fields = ("sample_rate", "n_fft", "hop_length", "n_bins", "n_bands",
              "lookahead_frames", "block_frames")
    cfg = {**root, **selected, **arch}
    for name in fields:
        if name in selected and name in arch and int(selected[name]) != int(arch[name]):
            raise ValueError(f"Conflicting {name} in {preset}")
        if name not in selected and name not in arch and (
            "sample_rate" in selected or "sample_rate" in arch
        ):
            cfg.pop(name, None)
    native = preset.endswith("_16k")
    rate = 16000 if native else 48000
    if int(cfg.get("sample_rate", rate)) != rate:
        raise ValueError(f"Preset {preset} expects {rate} Hz")
    cfg["sample_rate"] = rate
    frames = 64 if variant == "block64_fp16" else (
        8 if variant.startswith("webgpu_b8_") else 4 if variant.startswith("webgpu_b4_") else 1
    )
    if int(cfg.get("block_frames", frames)) != frames:
        raise ValueError(f"Variant {variant} expects {frames} frame(s)")
    cfg["block_frames"] = frames
    if native and variant == "int4" and "int4" not in selected.get("onnx_files", {}):
        raise ValueError("INT4 is unavailable for native 16 kHz models")
    if native and "onnx_files" not in selected and models:
        cfg.pop("onnx_files", None)
    return cfg


def resolve_geometry(metadata, config, inputs, outputs, block_mode):
    """Require complete native metadata and allow known 48 kHz v1 graphs."""
    fields = ("sample_rate", "n_fft", "hop_length", "n_bands")
    if any(k in metadata for k in fields):
        required = (*fields, "lookahead_frames", "block_frames")
        missing = [k for k in required if k not in metadata]
        if missing:
            raise ValueError(f"Incomplete ONNX audio metadata. Missing {missing}")
    spec = geometry(int(metadata.get("sample_rate", FULLBAND.sample_rate)))
    stereo = "m_in_ri" in inputs
    tse = "e_spk" in inputs
    frames = int(inputs["m_in_ri" if stereo else "x_in_ri"].shape[1])
    lookahead = int(metadata.get("lookahead_frames", config.get("lookahead_frames", 2)))
    if lookahead < 0 or lookahead > 8 or frames < 1 or block_mode != (frames > 1):
        raise ValueError("Inconsistent lookahead or ONNX block shape")
    for source in (config, config.get("arch_config", {}), metadata):
        for name, expected in {**vars(spec), "n_bins": spec.n_bins,
                               "block_frames": frames, "lookahead_frames": lookahead}.items():
            if name in source and (isinstance(source[name], bool) or float(source[name]) != expected):
                raise ValueError(f"Incompatible {name} {source[name]}, expected {expected}")
    expected = (1, frames, spec.n_bins, 2)
    spectra = ("m_in_ri", "s_in_ri", "m_apply_ri", "s_apply_ri") if stereo else ("x_in_ri", "x_apply_ri")
    for key in spectra:
        if tuple(inputs[key].shape) != expected:
            raise ValueError(f"Incompatible {key} for {spec.sample_rate} Hz")
    for key, tensor in inputs.items():
        if key.startswith(("conv_", "ssm_", "k_cache_", "v_cache_")) and tensor.shape[0] != spec.n_bands:
            raise ValueError(f"Wrong number of bands for {key}")
    out_shape = expected if block_mode or tse else (1, spec.n_bins, 2)
    for key in (("delta_vm_ri", "delta_vs_ri") if stereo else ("delta_ri",)):
        if key not in outputs or tuple(outputs[key].shape) != out_shape:
            raise ValueError(f"Incompatible spectral output {key}")
    if tse and (spec != WIDEBAND or tuple(inputs["e_spk"].shape) != (1, 192)
                or tuple(inputs["mode"].shape) != (1,) or tuple(outputs["tsad_logits"].shape) != (1, frames)):
        raise ValueError("Incompatible Voice Lock conditioning or activity output")
    if stereo and spec != FULLBAND:
        raise ValueError("Music separation requires stereo 48 kHz")
    return spec, lookahead


class StreamingResampler:
    """Mono, centered Kaiser FIR. Carry filter history and integer phase between packets.

    A non-final call retains a short lookahead for the symmetric filter. Flush
    with final=True once at EOF. Native-rate calls pass through immediately.
    """

    def __init__(self, source_rate: int, target_rate: int):
        if min(source_rate, target_rate) <= 0:
            raise ValueError("Sample rates must be positive")
        g = math.gcd(source_rate, target_rate)
        self.up, self.down = target_rate // g, source_rate // g
        self.total = self.sent = self.start = 0
        self.buffer = np.empty(0, dtype=np.float32)
        self.closed = False
        self.radius = 0
        if self.up != self.down:
            width = max(self.up, self.down)
            self.half = 10 * width
            self.radius = (self.half + self.up - 1) // self.up
            index = np.arange(-self.half, self.half + 1)
            kernel = np.sinc(index / width) * np.kaiser(index.size, 5.0)
            self.kernel = (kernel * (self.up / kernel.sum())).astype(np.float32)
            self.offsets = np.arange(-self.radius, self.radius + 1)

    def push(self, samples: np.ndarray, *, final: bool = False) -> np.ndarray:
        if self.closed:
            raise RuntimeError("This stream has already been flushed")
        self.closed = final
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if self.up == self.down:
            return x
        self.total += x.size
        x = np.concatenate([self.buffer, x])
        end = self.total if final else max(0, self.total - self.radius)
        stop = (end * self.up + self.down - 1) // self.down
        result = np.empty(stop - self.sent, dtype=np.float32)
        batch = max(1, 65536 // self.offsets.size)
        # Compute y[k] from h[k*down - i*up]. Avoid storing an upsampled signal.
        for begin in range(self.sent, stop, batch):
            ticks = np.arange(begin, min(stop, begin + batch)) * self.down
            centers, phases = np.divmod(ticks, self.up)
            i = centers[:, None] - self.start + self.offsets
            j = self.half + phases[:, None] - self.offsets * self.up
            valid = (i >= 0) & (i < len(x)) & (j >= 0) & (j < len(self.kernel))
            samples_in = x[np.clip(i, 0, len(x) - 1)]
            h = self.kernel[np.clip(j, 0, len(self.kernel) - 1)]
            a = begin - self.sent
            result[a:a + len(ticks)] = np.sum(samples_in * h * valid, axis=1)
        self.sent = stop
        keep = max(0, stop * self.down // self.up - self.radius)
        self.buffer = x[keep - self.start:].copy() if not final else np.empty(0, dtype=np.float32)
        self.start = keep
        return result
