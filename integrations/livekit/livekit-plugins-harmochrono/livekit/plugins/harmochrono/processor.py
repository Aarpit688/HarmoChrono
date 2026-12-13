"""Self-hosted LiveKit `rtc.FrameProcessor[rtc.AudioFrame]` powered by HarmoChrono."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from livekit import rtc

from harmochrono import VoiceIsolator
from harmochrono.audio import StreamingResampler


class HarmoChronoProcessor(rtc.FrameProcessor[rtc.AudioFrame]):
    """Self-hosted 16/48 kHz causal Voice Isolation & Background Voice Cancellation (BVC)
    frame processor implementing `livekit.rtc.FrameProcessor[rtc.AudioFrame]`.

    Drop-in compatible with `livekit.agents.room_io.RoomInputOptions(noise_cancellation=...)`
    and `AudioInputOptions(noise_cancellation=...)`. Runs locally. Packet buffering
    adds up to one model hop plus the lookahead of the two sample-rate filters.

    Args:
        model: Explicit preset or Hugging Face repo ID. Local ONNX paths take priority.
        sample_rate: Configure the pipeline rate. A 16 kHz pipeline defaults to pro_16k.
        variant: ONNX streaming variant (`"int8"` recommended for CPU, `"fp16"` for NVIDIA CUDA,
            `"fp32"`, or `"int4"`). Must be a 1-frame (10 ms) streaming variant.
        onnx_path: Optional local `.onnx` file path (skips Hugging Face Hub, 100% offline).
        device: Target device (`"cpu"`, `"cuda"`, `"cuda:0"`, `"tensorrt"`, or `"auto"`).
        threads: Intra-op CPU threads for ONNX Runtime (default `4`).
        suppression_level: Wet/dry isolation blend in `[0.0, 100.0]` (default `100.0`).
        enabled: Initial enabled state (can be toggled live at runtime).
        cuda_graph: Enable ONNX Runtime CUDA Graph replay when running on NVIDIA CUDA.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        variant: str | None = None,
        onnx_path: str | Path | None = None,
        device: str = "cpu",
        threads: int = 4,
        suppression_level: float = 100.0,
        enabled: bool = True,
        cuda_graph: bool = True,
        sample_rate: int | None = None,
        attenuation_limit_db: float | None = None,
        input_gain_guard: bool = False,
    ) -> None:
        self._enabled = bool(enabled)
        self._closed = False
        self._lock = threading.Lock()

        resolved_variant = variant
        if resolved_variant is None:
            dev_low = device.strip().lower()
            resolved_variant = "fp16" if (dev_low.startswith("cuda") or dev_low.startswith("tensorrt")) else "int8"

        if onnx_path is not None:
            self._isolator = VoiceIsolator.from_onnx(
                onnx_path,
                threads=threads,
                device=device,
                cuda_graph=cuda_graph,
                suppression_level=suppression_level,
                attenuation_limit_db=attenuation_limit_db,
                input_gain_guard=input_gain_guard,
            )
        else:
            self._isolator = VoiceIsolator.from_pretrained(
                model_id=model or ("pro_16k" if sample_rate == 16000 else "pro"),
                variant=resolved_variant,
                threads=threads,
                device=device,
                cuda_graph=cuda_graph,
                suppression_level=suppression_level,
                attenuation_limit_db=attenuation_limit_db,
                input_gain_guard=input_gain_guard,
            )

        if self._isolator.is_block_mode:
            raise ValueError(
                "LiveKit real-time FrameProcessor requires a 1-frame (10 ms) streaming ONNX "
                "variant ('int8', 'fp16', 'fp32', or 'int4'), not a Block-64 model."
            )

        self._pending = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._last_sr: int | None = None
        self._buffering_delay_samples = 0
        self._input_converter: StreamingResampler | None = None
        self._output_converter: StreamingResampler | None = None

    @property
    def isolator(self) -> VoiceIsolator:
        return self._isolator

    @property
    def buffering_delay_samples(self) -> int:
        """Fixed packet and resampler delay, in transport samples, excluding model delay."""
        return self._buffering_delay_samples

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        new_val = bool(value)
        with self._lock:
            if new_val and not self._enabled:
                self._reset_locked()
            self._enabled = new_val

    def reset(self) -> None:
        """Reset internal streaming state (KV caches, X-SSM states, and frame buffers)."""
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._isolator.reset()
        self._pending = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._last_sr = None
        self._buffering_delay_samples = 0
        self._input_converter = self._output_converter = None

    def _on_stream_info_updated(
        self,
        *,
        room_name: str,
        participant_identity: str,
        publication_sid: str,
    ) -> None:
        self.reset()

    def _on_stream_info_cleared(self) -> None:
        self.reset()

    def _process(self, frame: rtc.AudioFrame) -> rtc.AudioFrame:
        if self._closed or not self._enabled:
            return frame

        sr = int(frame.sample_rate)
        n_ch = int(frame.num_channels)
        n_spc = int(frame.samples_per_channel)
        if n_spc <= 0:
            return frame

        with self._lock:
            if self._closed or not self._enabled:
                return frame
            if self._last_sr is not None and self._last_sr != sr:
                self._reset_locked()
            if self._last_sr is None:
                native = self._isolator.sample_rate
                self._input_converter = StreamingResampler(sr, native)
                self._output_converter = StreamingResampler(native, sr)
                # A full hop can be followed by an arbitrarily short packet.
                # Reserve the worst-case deficit once. Padding at every deficit
                # would move the audio timeline and insert silence mid-word.
                pending = self._isolator.hop_samples - 1 + self._output_converter.radius
                self._buffering_delay_samples = (
                    self._input_converter.radius + (pending * sr + native - 1) // native
                )
                self._out_buf = np.zeros(self._buffering_delay_samples, dtype=np.float32)
                self._last_sr = sr

            pcm = np.frombuffer(frame.data, dtype=np.int16)
            if n_ch > 1:
                mono = pcm.reshape(-1, n_ch).astype(np.float32).mean(axis=-1) / 32768.0
            else:
                mono = pcm.astype(np.float32) / 32768.0

            assert self._input_converter is not None and self._output_converter is not None
            converted = self._input_converter.push(mono)
            buf = np.concatenate([self._pending, converted])
            hop = self._isolator.hop_samples
            end = buf.size // hop * hop
            self._pending = buf[end:].copy()
            if end:
                processed = np.concatenate([
                    self._isolator.step_10ms(buf[i:i + hop]) for i in range(0, end, hop)
                ])
                self._out_buf = np.concatenate([self._out_buf, self._output_converter.push(processed)])

            if self._out_buf.size < n_spc:
                raise RuntimeError("Unexpected packet buffer underrun")
            emit = self._out_buf[:n_spc]
            self._out_buf = self._out_buf[n_spc:].copy()

        out_i16 = np.clip(np.round(emit * 32768.0), -32768, 32767).astype(np.int16)
        if n_ch > 1:
            out_i16 = np.repeat(out_i16[:, None], n_ch, axis=1).reshape(-1)

        return rtc.AudioFrame(
            data=out_i16.tobytes(),
            sample_rate=sr,
            num_channels=n_ch,
            samples_per_channel=n_spc,
            userdata=frame.userdata,
        )

    def _close(self) -> None:
        with self._lock:
            self._closed = True
            self._reset_locked()


def BVC(
    *,
    model: str | None = None,
    variant: str | None = None,
    onnx_path: str | Path | None = None,
    device: str = "cpu",
    threads: int = 4,
    suppression_level: float = 100.0,
    enabled: bool = True,
    cuda_graph: bool = True,
    sample_rate: int | None = None,
    attenuation_limit_db: float | None = None,
    input_gain_guard: bool = False,
) -> HarmoChronoProcessor:
    """Create a self-hosted HarmoChrono Background Voice Cancellation (BVC) processor.

    Processes 10 ms hops locally on CPU or NVIDIA GPU (`device="cuda"`).
    Measure service time and packet buffering separately on the target host.
    """
    return HarmoChronoProcessor(
        model=model,
        variant=variant,
        onnx_path=onnx_path,
        device=device,
        threads=threads,
        suppression_level=suppression_level,
        enabled=enabled,
        cuda_graph=cuda_graph,
        sample_rate=sample_rate,
        attenuation_limit_db=attenuation_limit_db,
        input_gain_guard=input_gain_guard,
    )


# Ergonomic aliases
processor = BVC
NC = BVC
