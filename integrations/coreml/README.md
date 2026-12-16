# Core ML (iOS, iPadOS, macOS)

Convert a HarmoChrono ONNX graph to a Core ML ML Program for native Apple apps. The converter keeps the ONNX graph as it is (ONNX → PyTorch with `onnx2torch` → `coremltools`), so recurrent state stays as explicit inputs and outputs: feed each `out_*` (or the graph's state outputs) back on the next call, as with ONNX Runtime.

```bash
python -m pip install "coremltools==9.0" "torch==2.7.0" "onnx2torch==1.5.15" onnx onnxruntime pytest
python integrations/coreml/convert.py --onnx model.onnx --out out/ --name sep_base_48k
python integrations/coreml/bench.py --onnx model.onnx --mlpackage out/sep_base_48k_fp32.mlpackage --units cpu
python -m pytest integrations/coreml/test_convert.py
```

`convert.py` writes `<name>_fp32.mlpackage` and `<name>_fp16.mlpackage` (iOS 18 / macOS 15 target) and prints the worst output SNR against ONNX Runtime CPU. It works around two converter gaps: an omitted `Clip` bound, and the `greater`/`less`/`resolve_conj` names that coremltools 9.0 does not register.

## sep_base_48k on Apple M1

MacBook Pro M1 (2020), macOS 27.2, coremltools 9.0, ONNX Runtime 1.22.1, [snapshot 7e4eb9a](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/7e4eb9ac9a3d1306b8dbe00a8eda789929dd2e9b). 100 warm-up calls, 6,000 timed calls of the model only (no STFT or I/O, unlike `harmochrono bench`), fixed random inputs, Python `predict`.

10 ms graph (`model.onnx` / `model_int8.onnx`, algorithmic delay 52.67 ms):

| Runtime | Units | p50 ms | p95 ms | p99 ms | RTF | Calls over 10 ms | SNR vs ONNX fp32 |
|---|---|---:|---:|---:|---:|---:|---:|
| ONNX Runtime INT8, 4 threads | CPU | 7.64 | 9.95 | 15.92 | 0.81 | 282 | — |
| ONNX Runtime FP32, 4 threads | CPU | 8.58 | 11.19 | 17.34 | 0.91 | 778 | reference |
| Core ML FP32 | CPU | 6.22 | 7.25 | 8.89 | 0.64 | 29 | 127–131 dB |
| Core ML FP16 | CPU | 4.59 | 5.33 | 6.50 | 0.47 | 11 | 53 dB |
| Core ML FP32 | CPU + GPU | 10.62 | 12.32 | 12.94 | 1.06 | — ¹ | 128 dB |
| Core ML FP16 | CPU + Neural Engine | 8.76 | 9.32 | 9.81 | 0.88 | — ¹ | 43–47 dB |

¹ 300 timed calls instead of 6,000. Runs on a loaded machine (other apps busy) gave the same order with higher tails.

80 ms WebGPU graph (`model_wgpu_b8_fp32.onnx`, algorithmic delay 122.67 ms), 300 timed calls:

| Runtime | Units | p50 ms | p95 ms | p99 ms | RTF | SNR vs ONNX fp32 |
|---|---|---:|---:|---:|---:|---:|
| ONNX Runtime FP32, 4 threads | CPU | 64.8 | 146.2 | 224.0 | 0.81 | reference |
| Core ML FP32 | CPU + GPU | 23.8 | 25.0 | 25.4 | 0.30 | 125–127 dB |
| Core ML FP32 | CPU | 32.5 | 33.1 | 35.7 | 0.41 | 126–129 dB |
| Core ML FP16 | CPU + GPU | 18.5 | 19.7 | 20.3 | 0.23 | 46–51 dB |

With carried state over 250 blocks (20 s), FP32 stayed within 89–123 dB of ONNX Runtime; FP16 drifted to 29–39 dB on the GPU and Neural Engine and dipped to 15 dB on the CPU.

- For live use on Apple devices, the 10 ms graph in FP32 on the CPU is the safest choice: exact output, the lowest delay, and the CPU keeps running when an iOS app is in the background (apps cannot use the GPU there).
- The 10 ms graph is too small for the GPU and the Neural Engine: per-call overhead dominates. The 80 ms graph suits the GPU.
- Core ML state buffers (`MLState`) are FP16 only. Keep state as FP32 inputs and outputs instead.
- The converted files are derived from the pretrained weights and stay under [CC BY-NC-SA 4.0](../../WEIGHTS_LICENSE.md).
