# Voice isolation with the Python SDK

[Back to HarmoChrono](../README.md) · [Streaming API](STREAMING.md) · [Browser tools](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)

## Installation

```bash
pip install harmochrono
# Optional: NVIDIA CUDA / TensorRT acceleration (Ubuntu / Windows)
pip install "harmochrono[gpu]"
# Optional: scipy polyphase resampling
pip install "harmochrono[resample]"
```

## Command line

```bash
# Auto-detects CPU (INT8) or NVIDIA CUDA (Block-64 FP16 + GPU IOBinding + CUDA Graphs)
harmochrono clean noisy.wav clean.wav

# Force NVIDIA CUDA or TensorRT FP16 on Ubuntu/Windows GPUs
harmochrono clean noisy.wav clean.wav --device cuda --variant block64_fp16
harmochrono clean noisy.wav clean.wav --device tensorrt --variant block64_fp16

# Choose native 16 kHz models for ASR / telephony / LiveKit (13.1 MB / 24.7 MB, ~35% fewer MACs)
harmochrono clean noisy.wav clean.wav --model base_16k --variant int8 --device cpu
harmochrono clean noisy.wav clean.wav --model pro_16k --variant int8 --device cpu

# Choose ultra-light Base 48 kHz model on CPU (15.5 MB, 5.68 ms / 10 ms hop)
harmochrono clean noisy.wav clean.wav --model base --variant int8 --device cpu

# Run 100% offline with a local .onnx file
harmochrono clean noisy.wav clean.wav --onnx path/to/model_int8.onnx

# Benchmark real-time 10 ms streaming or Block-64 throughput
harmochrono bench --model pro --variant int8 --device cpu --threads 4
harmochrono bench --model pro --variant block64_fp16 --device cuda
```

## Python

```python
import numpy as np
from harmochrono import VoiceIsolator, HOP_SAMPLES

# CPU real-time 10 ms streaming (no PyTorch! Presets: "pro", "base", "pro_16k", "base_16k")
iso = VoiceIsolator.from_pretrained("pro", variant="int8", device="cpu", threads=4)
clean_wav, sr = iso.process_file("noisy.wav", "clean.wav")

# Native 16 kHz preset for ASR / Voice Agents (zero 48k resampling overhead!)
iso16 = VoiceIsolator.from_pretrained("base_16k", variant="int8", device="cpu", threads=4)
info = iso16.process_file_streaming("long_call.wav", "clean_call.wav")

# NVIDIA GPU (Ubuntu / Windows): zero-copy on-GPU IOBinding + CUDA Graph replay!
gpu_iso = VoiceIsolator.from_pretrained("pro", variant="block64_fp16", device="cuda")
clean_wav, sr = gpu_iso.process_file("noisy.wav", "clean.wav")

# Real-time 10 ms causal streaming mode (480 float32 samples @ 48 kHz)
iso.reset()
frame_480 = np.zeros(HOP_SAMPLES, dtype=np.float32)
clean_frame_480 = iso.step_10ms(frame_480)
```

## Architecture

| Preset | Samples per 10 ms | FFT size | Bands | Blocks | Algorithmic delay |
|---|---:|---:|---:|---:|---:|
| Base · 48 kHz | 480 | 2,048 | 46 | 6 | 52.67 ms |
| Pro · 48 kHz | 480 | 2,048 | 46 | 8 | 52.67 ms |
| Base · 16 kHz | 160 | 640 | 30 | 6 | 50.00 ms |
| Pro · 16 kHz | 160 | 640 | 30 | 8 | 50.00 ms |

<details>
<summary>How a frame moves through Pro at 48 kHz</summary>

1. **Input.** A periodic Hann window covers 2,048 samples and advances by 480. The STFT produces 1,025 complex frequency bins.
2. **Encoder.** The encoder groups bins into 46 nonuniform bands. Each band contributes a 384-dimensional representation per frame.
3. **Core.** Eight blocks combine temporal X-SSM, bidirectional frequency mixing (Bi-HSSD) and a SwiGLU feed-forward network. Blocks 3, 5 and 7 use grouped-query attention over 64, 160 and 256 frames respectively, counting from one.
4. **Decoder.** Narrow bands use full-rank projections. Wider bands use a 12-mode DCT basis. A complex mask and a bounded residual predict the correction with two frames of lookahead.
5. **Output.** The streaming SDK applies an inverse STFT and overlap-add to the correction, then mixes it with the aligned input. The 1,568 samples of window overlap and 960 samples of lookahead give 2,528 samples of algorithmic delay. Device buffering and compute time are additional.

</details>

[Interactive diagram](../media-kit/README.md#architecture) · [Model implementation](../harmochrono/modeling_torch.py)
