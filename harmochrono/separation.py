"""Stereo, causal vocals and accompaniment with exact mixture alignment."""

from collections import deque
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from .audio import StreamingResampler
from .runtime import _StreamingModel


def _stereo(samples):
    x = np.asarray(samples, np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] not in (1, 2):
        raise ValueError("Use mono or channels-last stereo audio (frames, 2)")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input audio")
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x


def _resample(chunks, source, target):
    if source == target:
        yield from chunks
        return
    converters = [StreamingResampler(source, target) for _ in range(2)]
    for x in chunks:
        yield np.column_stack([c.push(x[:, i]) for i, c in enumerate(converters)])
    yield np.column_stack([c.push([], final=True) for c in converters])


class MusicSeparator(_StreamingModel):
    """48 kHz mid/side separation. Returns (vocals, accompaniment) in L/R order."""

    task = "separate"
    default_preset = "sep_base_48k"
    channels = 2

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.input_gain_guard or self.wet != 1.0:
            raise ValueError("Use remix() for stem gains, not speech suppression controls")

    def _step(self, samples):
        x = _stereo(samples)
        n = self.hop_samples * self.block_frames
        if len(x) != n:
            raise ValueError(f"Expected {n} stereo frames, got {len(x)}")
        return self._process(x.T)

    def _synthesize(self, raw, correction, gains, result):
        mid, side = correction[:, 0], correction[:, 1]
        vocals = raw + np.stack((mid + side, mid - side), axis=1)
        if not np.isfinite(vocals).all():
            raise FloatingPointError("Non-finite stereo output. Reset the stream before reusing it.")

        # Never clip either stem independently. Their sum must equal the delayed L/R input.
        def interleave(x):
            return x.transpose(0, 2, 1).reshape(-1, 2)

        return interleave(vocals), interleave(raw - vocals)

    @staticmethod
    def remix(vocals, accompaniment, *, vocal_gain=1.0, music_gain=1.0):
        """Linear gains. Set vocal_gain=0 for karaoke. Apply playback limiting separately."""
        if not np.isfinite([vocal_gain, music_gain]).all():
            raise ValueError("Stem gains must be finite")
        return vocal_gain * vocals + music_gain * accompaniment

    def _native_vocals(self, chunks):
        self.reset()
        stride = self.block_frames * self.hop_samples
        skip = self.algorithmic_delay_samples
        pending = np.empty((0, 2), np.float32)
        for x in chunks:
            x = np.concatenate((pending, x))
            end = len(x) // stride * stride
            pending = x[end:].copy()
            if end:
                out = np.empty_like(x[:end])
                for i in range(0, end, stride):
                    out[i : i + stride] = self._step(x[i : i + stride])[0]
                yield out[skip:]
                skip = max(0, skip - end)
        needed = len(pending) + self.algorithmic_delay_samples
        padded = np.pad(pending, ((0, needed - len(pending) + (-needed) % stride), (0, 0)))
        for i in range(0, len(padded), stride):
            vocals, _ = self._step(padded[i : i + stride])
            if i + skip < needed:
                yield vocals[skip : needed - i]
            skip = max(0, skip - stride)

    def _pairs(self, chunks, rate):
        # Retain only the source frames waiting for aligned vocals. Subtract after
        # resampling so even non-native files reconstruct the original mixture.
        originals = deque()

        def source():
            for chunk in chunks:
                x = _stereo(chunk)
                if len(x):
                    originals.append(x)
                    yield x

        native = self._native_vocals(_resample(source(), rate, self.sample_rate))
        for v in _resample(native, self.sample_rate, rate):
            while len(v) and originals:
                raw = originals.popleft()
                n = min(len(v), len(raw))
                yield v[:n], raw[:n] - v[:n]
                if n < len(raw):
                    originals.appendleft(raw[n:])
                v = v[n:]
        if originals:
            raise RuntimeError("Missing stereo tail after resampling")

    def process_array(self, wav, sample_rate=48000):
        """Return two float32 stereo arrays at the input rate with delay removed."""
        parts = list(self._pairs([wav], int(sample_rate)))
        empty = np.empty((0, 2), np.float32)
        return tuple(np.concatenate([empty] + [p[i] for p in parts]) for i in range(2))

    def process_file(
        self, in_path, vocals, accompaniment, *, mix=None, vocal_gain=1.0, music_gain=1.0, block_samples=16384
    ):
        """Stream to stereo float WAVs. Optionally render a custom mix in the same pass."""
        src = Path(in_path)
        paths = [Path(vocals), Path(accompaniment)]
        if mix is not None:
            paths.append(Path(mix))
        if block_samples <= 0 or not np.isfinite([vocal_gain, music_gain]).all():
            raise ValueError("Use a positive block size and finite gains")
        for i, path in enumerate(paths):
            if path.suffix.lower() != ".wav" or path.is_dir():
                raise ValueError("Use a WAV filename for each output")
            for other in [src, *paths[:i]]:
                if path.resolve() == other.resolve() or (
                    path.exists() and other.exists() and path.samefile(other)
                ):
                    raise ValueError("Use distinct input and output files")
        with ExitStack() as files:
            staged = []
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                staged.append(Path(files.enter_context(TemporaryDirectory(dir=path.parent))) / "out.wav")
            with sf.SoundFile(src) as source, ExitStack() as outputs:
                rate, frames = source.samplerate, len(source)
                sinks = [
                    outputs.enter_context(sf.SoundFile(p, "w", samplerate=rate, channels=2, subtype="FLOAT"))
                    for p in staged
                ]
                chunks = source.blocks(blocksize=block_samples, dtype="float32", always_2d=True)
                count = 0
                for v, a in self._pairs(chunks, rate):
                    sinks[0].write(v)
                    sinks[1].write(a)
                    if mix is not None:
                        sinks[2].write(self.remix(v, a, vocal_gain=vocal_gain, music_gain=music_gain))
                    count += len(v)
                if count != frames:
                    raise RuntimeError(f"Expected {frames} output frames, got {count}")
            for tmp, path in zip(staged, paths):
                tmp.replace(path)
        return {"input_frames": frames, "output_frames": count, "input_rate": rate, "output_rate": rate}

    process_file_streaming = process_file
