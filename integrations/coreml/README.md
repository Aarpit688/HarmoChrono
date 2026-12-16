# Core ML (iOS, iPadOS, macOS)

Convert a HarmoChrono ONNX graph to a Core ML ML Program for native Apple apps. The converter keeps the ONNX graph as it is (ONNX → PyTorch with `onnx2torch` → `coremltools`), so recurrent state stays as explicit inputs and outputs, exactly as with ONNX Runtime.

```bash
python -m pip install ".[torch]" "coremltools==9.0" "torch==2.7.0" "onnx2torch==1.5.15" pytest
python integrations/coreml/convert.py --onnx model.onnx --out out/ --name sep_base_48k --precision fp32
python integrations/coreml/drift.py --onnx model.onnx --mlpackage out/sep_base_48k_fp32.mlpackage
python integrations/coreml/bench.py --onnx model.onnx --mlpackage out/sep_base_48k_fp32.mlpackage --units cpu
python -m pytest integrations/coreml/test_convert.py
```

`convert.py` writes `<name>_<precision>.mlpackage` (iOS 18 / macOS 15 target), then checks it against ONNX Runtime CPU on nine feeds, one of them a 0.8 full-scale 750 Hz tone (FFT bin 32 = 409.6). Every output, spectral and state, must be finite and above the SNR limit (80 dB for FP32, 20 dB for FP16); silent reference outputs must stay silent. Any violation exits with status 1. It also works around two converter gaps: an omitted `Clip` bound, and the `greater`/`less`/`resolve_conj` names that coremltools 9.0 does not register.

## Use FP32

| Package | Per-call parity (9 feeds) | 20 s in the SDK, worst segment | 20 s whole |
|---|---:|---:|---:|
| 10 ms graph FP32, CPU | 122.6 dB | 90.3 dB (tone) | 102.6 dB |
| 80 ms graph FP32, CPU + GPU | 115.0 dB | 89.3 dB (tone) | 94.5 dB |
| 10 ms graph FP16, CPU | 48.9 dB | 12.0 dB (tone) | 13.8 dB |
| 80 ms graph FP16, CPU + GPU | 47.1 dB | 23.1 dB (tone) | 45.3 dB |

The 20 s columns come from `drift.py`: the SDK runs once on ONNX Runtime and once on Core ML, each carrying its own state, over noise with a moving "voice", the loud tone at 10–12 s, then noise again. SNR is of the vocals against ONNX Runtime.

FP16 is experimental. Squaring raw FFT coefficients overflows FP16 (409.6² = 167,772 > 65,504), so FP16 packages keep the spectral front end in FP32: every op from `*_in_ri` / `*_apply_ri` to the first linear layer, plus any square with the sum and square root that follow it. With that, outputs stay finite and match per call, but error still accumulates through the recurrent state over long streams. Core ML state buffers (`MLState`) are FP16 only, so keep state as FP32 inputs and outputs.

## State and delay for native hosts

`sdk_session.py` lets the SDK run its normal streaming loop on a Core ML package, which is the reference for what a host has to do:

```python
from harmochrono.separation import MusicSeparator
from sdk_session import use_coreml

sep = use_coreml(MusicSeparator("model.onnx"), "out/sep_base_48k_fp32.mlpackage", units="cpu")
vocals, accompaniment = sep.process_array(wav, 48000)
```

- The **80 ms graph** (`model_wgpu_b8_*.onnx`) returns every next state as `out_*`: feed each one back as the input of the same name.
- The **10 ms graph** (`model.onnx`) returns only the new parts. The host shifts each `conv_i` history left by one frame and appends `u_cur_i`, carries `ssm_out_i` into `ssm_i`, writes `k_cur_j` / `v_cur_j` into the current slot of the `k_cache_j` / `v_cache_j` ring buffers, sets that slot in `kv_valid_j` to 1 and advances the slot. See the [SDK state update](https://github.com/vovanphuc/HarmoChrono/blob/7d26516df6f0cbf1bc63e5c820a5aa2f6029c7b7/harmochrono/runtime.py#L533-L554).
- **Signal offset** is 2,528 samples (52.67 ms) for both graphs: trim this much to align output with input. The 80 ms graph's **streaming delay** is 122.67 ms because it also waits 70 ms to collect a block; do not trim those 70 ms.

## Speed on Apple M1

MacBook Pro M1 (2020), macOS 27.2, coremltools 9.0, ONNX Runtime 1.22.1, [snapshot 7e4eb9a](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/7e4eb9ac9a3d1306b8dbe00a8eda789929dd2e9b). `bench.py` times the model call only (no STFT or I/O, unlike `harmochrono bench`), Python `predict`, 100 warm-up calls.

| Graph | Runtime | Units | p50 ms | p95 ms | p99 ms | RTF | Calls over budget |
|---|---|---|---:|---:|---:|---:|---:|
| 10 ms | ONNX Runtime INT8, 4 threads | CPU | 7.64 | 9.95 | 15.92 | 0.81 | 282 / 6,000 |
| 10 ms | ONNX Runtime FP32, 4 threads | CPU | 8.58 | 11.19 | 17.34 | 0.91 | 778 / 6,000 |
| 10 ms | Core ML FP32 | CPU | 6.22 | 7.25 | 8.89 | 0.64 | 29 / 6,000 |
| 10 ms | Core ML FP32 | CPU + GPU | 10.62 | 12.32 | 12.94 | 1.06 | (300 calls) |
| 80 ms | ONNX Runtime FP32, 4 threads | CPU | 64.8 | 146.2 | 224.0 | 0.81 | (300 calls) |
| 80 ms | Core ML FP32 | CPU + GPU | 23.8 | 25.0 | 25.4 | 0.30 | (300 calls) |
| 80 ms | Core ML FP32 | CPU | 32.5 | 33.1 | 35.7 | 0.41 | (300 calls) |

On the same Mac, `harmochrono bench --model sep_base_48k --variant int8 --device cpu --threads 4` (full step incl. STFT) gave p50 7.68 ms, p99 17.76 ms, RTF 0.85, 743 / 6,000 over budget. Timing runs on a loaded machine kept the same order with longer tails.

Apple M4 Max on battery, macOS 27.2.1, Python 3.12.13, the same versions and snapshot, model calls only, 100 warm-ups, four ONNX Runtime threads (measured by @vovanphuc):

| Graph | Runtime | Units | p50 ms | p95 ms | p99 ms | RTF | Calls over budget |
|---|---|---|---:|---:|---:|---:|---:|
| 10 ms | ONNX Runtime INT8 | CPU | 5.47 | 5.93 | 6.76 | 0.549 | 18 / 6,000 |
| 10 ms | ONNX Runtime FP32 | CPU | 5.97 | 6.34 | 7.20 | 0.599 | 20 / 6,000 |
| 10 ms | Core ML FP32 | CPU | 4.14 | 4.46 | 4.74 | 0.419 | 0 / 6,000 |
| 80 ms | Core ML FP32 | CPU + GPU | 7.94 | 8.78 | 8.96 | 0.100 | 0 / 300 |

On the M4 Max, the full SDK step (STFT and state updates included) on the 10 ms FP32 CPU package had a p99 of 5.56 ms with 0 / 2,000 overruns, and the 20 s vocals SNR against ONNX Runtime was 102.7 dB (10 ms, CPU) and 102.8 dB (80 ms, CPU + GPU).

- Live use in an app: the 10 ms graph in FP32 on the CPU gives the lowest delay, and the CPU keeps running when an iOS app is in the background (apps cannot use the GPU there).
- The 10 ms graph is too small for the GPU and the Neural Engine: per-call overhead dominates. The 80 ms graph suits the GPU.
- Not measured yet: iPhone and iPad devices, energy. FP16 drift is tracked in #3.

The converted packages are derived from the pretrained weights and stay under [CC BY-NC-SA 4.0](../../WEIGHTS_LICENSE.md).
