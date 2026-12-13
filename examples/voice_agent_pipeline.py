"""Replay one call through HarmoChrono, Silero VAD and Faster-Whisper on CPU.

Supply a local step model, the Silero 16 kHz ONNX graph and a local
Faster-Whisper model directory. Install faster-whisper separately. The file
pass compensates model delay. Online agents also need to account for input
buffering, isolation time, 32 ms VAD frames and ASR processing time.

HarmoChrono estimates foreground speech from the audio. It has no enrollment
input. Create a separate isolator and VAD state per live stream.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from faster_whisper import WhisperModel
from harmochrono import VoiceIsolator

RATE = 16000
STEP = 512


def utterances(stream, session):
    """Yield bounded speech regions with 128 ms of preroll and a 320 ms hold."""
    context = np.zeros(64, dtype="f")
    state = np.zeros((2, 1, 128), dtype="f")
    sr = np.array(RATE, dtype=np.int64)
    preroll = deque(maxlen=4)
    active = []
    low = 0
    end = 0
    for samples in stream.blocks(blocksize=STEP, dtype="float32"):
        end += len(samples)
        window = np.concatenate([context, np.pad(samples, (0, STEP - len(samples)))])
        prob, state = session.run(None, {"input": window[None], "sr": sr, "state": state})
        context = window[-64:].copy()
        p = float(prob[0, 0])
        if not active and p < 0.5:
            preroll.append(samples)
            continue
        if not active:
            active.extend(preroll)
            preroll.clear()
        active.append(samples)
        low = low + 1 if p < 0.35 else 0
        if low >= 10 or len(active) >= 750:
            segment = np.concatenate(active)
            yield end - len(segment), segment
            active.clear()
            low = 0
    if active:
        segment = np.concatenate(active)
        yield end - len(segment), segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--vad", required=True, type=Path)
    parser.add_argument("--asr-dir", required=True, type=Path)
    parser.add_argument("--language", help="ASR language such as en or vi")
    parser.add_argument("--level", type=float, default=100)
    parser.add_argument("--input-gain-guard", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    iso = VoiceIsolator.from_onnx(
        args.onnx,
        device="cpu",
        threads=args.threads,
        suppression_level=args.level,
        input_gain_guard=args.input_gain_guard,
    )
    if iso.is_block_mode:
        parser.error("Use a 10 ms step model for a voice agent")
    print(
        f"Input model {iso.sample_rate} Hz, algorithmic delay {iso.algorithmic_delay_ms:.2f} ms",
        file=sys.stderr,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    vad = ort.InferenceSession(str(args.vad), opts, providers=["CPUExecutionProvider"])
    asr = WhisperModel(
        str(args.asr_dir), device="cpu", compute_type="int8", cpu_threads=args.threads, local_files_only=True
    )
    with tempfile.TemporaryDirectory() as tmp:
        filtered = Path(tmp) / "speech.wav"
        # A single reset at the start of a call. The SDK preserves filter state
        # while adapting transport audio to the graph and then to the ASR rate.
        iso.process_file_streaming(args.audio, filtered, output_sample_rate=RATE)
        with sf.SoundFile(filtered) as stream:
            for start, audio in utterances(stream, vad):
                words, _ = asr.transcribe(
                    audio,
                    language=args.language,
                    beam_size=1,
                    temperature=0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                )
                print(
                    json.dumps(
                        {
                            "start": start / RATE,
                            "end": (start + len(audio)) / RATE,
                            "text": "".join(part.text for part in words).strip(),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
