"""Drop-in Pipecat BaseAudioFilter powered by HarmoChrono (16/48 kHz real-time CPU ONNX).

Free Apache-2.0 code alternative to paid cloud noise/babble filters (e.g. KrispVivaFilter)
for local and self-hosted Voice AI Agents. Automatically resamples arbitrary transport
sample rates (8/16/24/16/48 kHz int16 PCM) into HarmoChrono's 16/48 kHz 10 ms streaming engine.
"""

from __future__ import annotations

import numpy as np

from harmochrono.audio import StreamingResampler
from harmochrono.speech import load_speech_model

try:
    from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
    from pipecat.frames.frames import FilterControlFrame, FilterEnableFrame
except ImportError as exc:  # pragma: no cover
    raise ImportError("Pipecat is required for this integration: pip install 'harmochrono[pipecat]'") from exc


class HarmoChronoAudioFilter(BaseAudioFilter):
    """Real-time causal Voice Isolator filter for Pipecat pipelines.

    Example:
        ```python
        from integrations.pipecat.harmochrono_filter import HarmoChronoAudioFilter

        transport = DailyTransport(
            room_url, token, "Assistant",
            DailyParams(
                audio_in_enabled=True,
                audio_in_filter=HarmoChronoAudioFilter(model_id="pro", variant="int8"),
            ),
        )
        ```
    """

    def __init__(
        self,
        model_id: str = "pro",
        variant: str = "int8",
        onnx_path: str | None = None,
        threads: int = 4,
        suppression_level: float = 100.0,
        reference: str | None = None,
        mode: str = "keep",
        encoder_path: str | None = None,
    ) -> None:
        super().__init__()
        self._isolator = load_speech_model(
            model_id,
            variant=variant,
            threads=threads,
            suppression_level=suppression_level,
            onnx_path=onnx_path,
            reference=reference,
            mode=mode,
            encoder_path=encoder_path,
        )
        self._enabled = True
        self._sample_rate = self._isolator.sample_rate
        self._reset()

    def _reset(self):
        self._isolator.reset()
        native = self._isolator.sample_rate
        self._up = StreamingResampler(self._sample_rate, native)
        self._down = StreamingResampler(native, self._sample_rate)
        self._in_buf = np.empty(0, dtype=np.float32)

    async def start(self, sample_rate: int) -> None:
        self._sample_rate = int(sample_rate)
        self._reset()

    async def stop(self) -> None:
        self._reset()

    async def process_frame(self, frame: FilterControlFrame) -> None:
        if isinstance(frame, FilterEnableFrame):
            self._enabled = bool(frame.enable)
            if not self._enabled:
                self._reset()

    async def filter(self, audio: bytes) -> bytes:
        if not self._enabled or not audio:
            return audio

        pcm16 = np.frombuffer(audio, dtype=np.int16)
        x = self._up.push(pcm16.astype(np.float32) / 32768.0)
        buf = np.concatenate((self._in_buf, x))
        hop = self._isolator.hop_samples
        end = len(buf) // hop * hop
        self._in_buf = buf[end:].copy()
        if not end:
            return b""
        y = self._down.push(
            np.concatenate([self._isolator.step_10ms(buf[i : i + hop]) for i in range(0, end, hop)])
        )
        return np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16).tobytes()
