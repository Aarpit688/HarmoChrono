# Streaming at 16 and 48 kHz

The HarmoChrono SDK supports native 16 kHz and 48 kHz streaming graphs (`base`, `pro`, `base_16k`, `pro_16k`), as well as local ONNX files via `VoiceIsolator.from_onnx`.

## Process a long file

```python
from harmochrono import VoiceIsolator

iso = VoiceIsolator.from_onnx("model_int8.onnx", device="cpu", threads=4)
info = iso.process_file_streaming(
    "input.wav",
    "clean.wav",
    block_samples=16384,
    progress=lambda read, total: print(read, total),
)
print(info["output_frames"], info["output_rate"])
```

The SDK reads in bounded blocks, mixes channels to mono and preserves filter history across reads. It resets once per file, flushes at the end and removes algorithmic delay before writing the output. An existing destination is replaced after successful completion. Use a different path for the input and output.

The output keeps the original rate by default. Set `preserve_sample_rate=False` for the graph rate or use `output_sample_rate=16000` to feed a speech recognizer. The original `process_file` API still returns the complete output array and its rate. The `clean` CLI uses the bounded API.

```bash
harmochrono clean input.wav output.wav --onnx model_int8.onnx --device cpu --progress
```

## Live packets

Load a step graph. Each stream needs its own state. Reset between independent streams and keep the state through pauses. Provide exactly `iso.hop_samples` mono float samples at `iso.sample_rate` to `iso.step_10ms`. If the microphone or transport uses another rate, preserve the resampler phase across packets. A Block-64 graph needs 640 ms of input for each call.

| Rate | FFT bins | Hop | Bands | Algorithmic delay with two lookahead frames |
|---|---:|---:|---:|---:|
| 16 kHz | 321 | 160 | 30 | 800 samples, 50 ms |
| 48 kHz | 1025 | 480 | 46 | 2528 samples, 52.67 ms |

For a particular graph, inspect `iso.algorithmic_delay_ms`. Account separately for transport buffering, processing time, sample-rate filters and downstream detection windows. The module constants `SAMPLE_RATE`, `N_FFT` and `HOP_SAMPLES` retain their historical 48 kHz values for compatibility.

### Controls

- `suppression_level` specifies the percentage of the estimated correction. At zero the delayed input passes through. The default is 100.
- `attenuation_limit_db` is an optional upper bound on the wet blend. At 12 dB it retains a dry fraction of roughly 25%. The actual acoustic attenuation depends on the correlation between the input and the correction.
- `input_gain_guard` uses earlier hops to estimate a smooth input gain. It removes that gain on the corresponding delayed output. It defaults to false. Always compare quiet speech, pauses and competing voices on the target device before enabling it.

Foreground selection uses acoustic cues. A quiet speaker may be suppressed if they sound like a background voice. There is no speaker registration or identity check.

## Local voice agent replay

[The example](../examples/voice_agent_pipeline.py) processes one call on CPU, then uses a local Silero VAD graph and Faster-Whisper model. It emits JSON lines with delay-compensated audio timestamps. These timestamps describe the signal and exclude the time spent running the pipeline.

```bash
python -m pip install faster-whisper
python examples/voice_agent_pipeline.py input.wav \
    --onnx model_int8.onnx --vad silero_vad.onnx \
    --asr-dir /path/to/faster-whisper-small --language vi
```

The VAD takes 512 samples at 16 kHz. The example uses 128 ms of preroll, a 320 ms hold and a maximum segment of 24 seconds. A VAD event indicates speech-like activity. The application decides whether to interrupt the current turn.
