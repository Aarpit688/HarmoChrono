<div align="center">

<img src="media-kit/web/mark.svg" width="78" height="78" alt="">

# HarmoChrono

**16 kHz & 48 kHz Real-Time Streaming Voice Isolator — `< 9 ms` on CPU, Zero PyTorch, Pure Opset-17 ONNX**

[![Live Browser Demo](https://img.shields.io/badge/Live%20Demo-WebGPU%20%2F%20WASM%20Space-10b981?logo=huggingface)](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-HarmoChrono-f59e0b?logo=huggingface)](https://huggingface.co/VoVanPhuc/HarmoChrono)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Weights License](https://img.shields.io/badge/Research%20Weights-CC--BY--NC--SA--4.0-orange.svg)](WEIGHTS_LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

*Drop-in local CPU speech isolation for Voice AI Agents (**Pipecat**, **LiveKit**, **WebRTC**) and browsers — suppressing competing human babble, room reverberation, and street noise without cloud APIs or GPU servers.*

[![Hear HarmoChrono Pro with a crying baby, breathing near the mic and headset noise. Open the 25-second before-and-after video.](media-kit/preview.png)](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@main/media-kit/demo.mp4)

**[Watch the 25-second demo](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@main/media-kit/demo.mp4)** · [Samples](media-kit/README.md#hugging-face-samples) · [Try your own audio](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)

</div>

---

## ✨ Why HarmoChrono?

Most open-source denoisers (`RNNoise`, `DeepFilterNet`) suppress stationary background noise well but struggle when **other humans are talking nearby (babble)**, forcing Voice AI teams onto closed commercial SDKs (`Krisp`, `ai-coustics`) or heavy GPU models (`Inworld RT 58M` with `914 MB` state RAM).

**HarmoChrono** introduces an original causal streaming architecture (**46-Band Psychoacoustic Front-End + Multi-Pole X-SSM + Sparse Pyramid GQA + Residual Complex Decoder**) paired with near-lossless mixed-precision INT8 quantization:

- ⚡ **Strictly Real-Time on CPU (`0` GPU) — Now with Native `16 kHz` ASR Presets:** `Base` (`15.5 MB`, `48 kHz`) and `Pro` (`27.6 MB`, `48 kHz`), plus new native **`base_16k` (`13.1 MB`)** and **`pro_16k` (`24.7 MB`)** (`640`-FFT / `30` bands, **`~35%` fewer MACs** & `50.0 ms` delay for ASR / LiveKit pipelines).
- 🧠 **`37×–140×` Smaller Streaming State RAM (FP32):** `24.68 / 10.03 MB` (`48 kHz` Pro/Base) and `16.08 / 6.52 MB` (`16 kHz` Pro/Base) vs `914.4 MB` FP32 for `Inworld RT 58M`.
- 🎯 **Balanced Real-World Voice Isolation (Babble + Quiet Speech + Multilingual + Reverb):** Strongly suppresses competing bystander voices (`-74%` bystander leakage during pauses), preserves quiet/distant speakers, handles multilingual speech, and delivers clean fullband 48 kHz harmonics (`STOI 1.000` clean transparency).
- 🌐 **Pure ONNX Opset-17 (`domains=['']`) for FP32 / FP16 / INT8:** Zero custom ops and zero PyTorch runtime dependency — runs identically in Python (`onnxruntime`), Browser (`onnxruntime-web` WebGPU/WASM), C++, and mobile *(optional `model_int4.onnx` uses ONNX Runtime's `com.microsoft::MatMulNBits`)*.
- 📏 **Strict Causal Contract:** `52.67 ms` (`48 kHz`) / `50.00 ms` (`16 kHz`) exact algorithmic delay (`2` lookahead frames × `10 ms` + causal STFT window) with float64 RoPE for drift-free multi-hour streams.

---

## ⚡ Model Size, Memory & Runtime Speed Comparison (9 Open-Source Models)

Measured on the exact same machine (`4` CPU threads; total inference time across all `1,053` official real-world blind clips = `DNS-2020 Real 300` + `DNS5 48 kHz Headset 389` + `Speakerphone 364`):

| Model | Mode / SR | Params | Serving Size | Streaming State RAM | CPU 4t (`10 ms` / hop) | CPU 4t (`3.0s` audio) | `1,053` Real Clips Time | Real-Time Streaming on CPU? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Inworld Offline `64M`** | Offline · `48 kHz` | `64.05M` | `256.26 MB` *(FP32)* | N/A *(non-causal)* | — | — | `984.8 s` *(GPU)* | ❌ Offline only |
| **MossFormer2_SE_48K** *(Alibaba)* | Offline · `48 kHz` | `55.26M` | `212.0 MB` *(FP32)* | N/A *(non-causal)* | N/A *(whole-file)* | `0.23 s` *(`RTF 0.08`‡)* | `54.1 s` *(GPU)* | ❌ Offline only |
| **resemble-enhance** *(denoise)* | Offline · `44.1 kHz` | `10.75M` | `20.5 MB` *(`681 MB` ckpt)* | N/A *(non-causal)* | N/A *(whole-file)* | `0.38 s` *(`RTF 0.13`‡)* | `119.9 s` *(GPU)* | ❌ Offline only |
| **Inworld RT `58M`** | Causal · `48 kHz` | `58.18M` | `232.78 MB` *(FP32)* | `914.4 MB` *(FP32)* | `~23.11 ms` *(`RTF 2.31`†)* | `6.93 s` | `578.2 s` *(GPU)* | ❌ `2.31×` slower |
| **GTCRN (`DNS3`)** | Causal · `16 kHz` | `0.048M` | `0.52 MB` *(ONNX)* | `< 0.5 MB` | `< 0.1 ms` | `0.021 s` (`RTF 0.007`) | `10.6 s` *(GPU)* | ✅ Ultra-light *(basic denoiser)* |
| **FastEnhancer-L `48k`** | Causal · `48 kHz` | `1.15M` | `4.40 MB` *(ONNX)* | `~0.2 MB` | `1.43 ms` *(4.17ms hop)* | `1.03 s` (`RTF 0.34`) | `45.5 s` *(GPU)* | ✅ Ultra-light *(basic denoiser)* |
| **DeepFilterNet3** | Causal · `48 kHz` | `2.13M` | `~8.5 MB` *(`35 MB` CLI)* | `< 2 MB` | `~1.5 ms` | `0.45 s` (`RTF 0.15`) | `187.6 s` *(8t CPU)* | ✅ Ultra-light *(basic denoiser)* |
| **`HarmoChrono Base 16k` (`base_16k/model_int8.onnx`)** | **Causal · `16 kHz`** | **`11.48M`** | **`13.14 MB`** | **`6.52 MB`** FP32 / **`3.26 MB`** FP16 | **~`35%` fewer MACs** (`50.0 ms` delay) | **~`1.4 s`** | **Native ASR** | ✅ **Lightest Voice Isolator** |
| **`HarmoChrono Pro 16k` (`pro_16k/model_int8.onnx`)** | **Causal · `16 kHz`** | **`21.41M`** | **`24.68 MB`** | **`16.08 MB`** FP32 / **`8.04 MB`** FP16 | **~`35%` fewer MACs** (`50.0 ms` delay) | **~`1.9 s`** | **Native ASR** | ✅ **ASR-Native Pro Isolator** |
| **`HarmoChrono Base` (`base/model_int8.onnx`)** | **Causal · `48 kHz`** | **`12.46M`** | **`15.52 MB`** | **`10.03 MB`** FP32 / **`5.01 MB`** FP16 | **`5.68 ms` p50** (`RTF 0.57`) | **`1.75 s`** *(`3.97×`↑ vs RT58)* | **`301.1 s`** *(GPU)* | ✅ **Real-time Voice Isolator** |
| **`HarmoChrono Pro` (`pro/model_int8.onnx`)** | **Causal · `48 kHz`** | **`22.60M`** | **`27.56 MB`** *(stem-protected)* | **`24.68 MB`** FP32 / **`12.34 MB`** FP16 | **`~9 ms` p50** (`RTF ~0.9`) | **`~2.8 s`** *(`2.5×`↑ vs RT58)* | **`356.7 s`** *(GPU)* | ✅ **Real-time Voice Isolator** |
| **`HarmoChrono Pro` (`pro/model.onnx`)** | Causal · `48 kHz` | `22.60M` | `91.47 MB` *(FP32)* | `24.68 MB` FP32 | `11.73 ms` p50 (`RTF 1.18`) | `3.62 s` | `356.7 s` *(GPU)* | ⚠️ GPU / 6t+ CPU |

*`†` Inworld RT 58M ships PyTorch `.safetensors` without an ONNX export, measured in batched 3.0s mode (true 10 ms step-by-step streaming is slower). `‡` MossFormer2_SE_48K and resemble-enhance (denoise) are strictly offline non-causal whole-file models. HarmoChrono & FastEnhancer-L timings are true causal frame-by-frame ONNXRuntime streaming. All 4 HarmoChrono presets include FP32, FP16, WebGPU `model_block64_fp16.onnx`, INT8 (`pro` & `pro_16k` keep encoder stem & decoder FP32/FP16-protected), and INT4 (`9.8–19.7 MB`) ONNX graphs.*

---

## 🚀 Quick Start (Zero PyTorch Required)

### 1. Install
```bash
pip install harmochrono
# Optional: NVIDIA CUDA / TensorRT acceleration (Ubuntu / Windows)
pip install "harmochrono[gpu]"
# Optional: scipy polyphase resampling
pip install "harmochrono[resample]"
```

### 2. CLI One-Liner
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

### 3. Python File, Real-Time 10 ms Streaming & NVIDIA GPU API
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

---

## 🔌 Drop-In Ecosystem Integrations

| Stack | Adapter | Description |
|---|---|---|
| **Pipecat** | [`integrations/pipecat/harmochrono_filter.py`](integrations/pipecat/harmochrono_filter.py) | Drop-in `BaseAudioFilter` replacing paid cloud filters before VAD/STT |
| **LiveKit Agents** | [`livekit-plugins-harmochrono`](integrations/livekit/livekit-plugins-harmochrono/README.md) | Official PyPI `rtc.FrameProcessor` plugin (`pip install livekit-plugins-harmochrono`, drop-in `harmochrono.BVC()`) |
| **Browser (WebGPU / WASM)** | [`integrations/web_audioworklet/`](integrations/web_audioworklet/README.md) | 100% client-side Static HF Space (`$0` server cost, live A/B + mic) |
| **Live Microphone** | [`examples/stream_microphone.py`](examples/stream_microphone.py) | 48 kHz live mic-to-speaker local CPU demo |

---

## 🏗️ Architecture Overview

![HarmoChrono Pro processes a microphone signal in five stages, from a 10 ms hop through frequency bands, temporal blocks and complex correction to 48 kHz audio.](media-kit/architecture.gif)

[Explore the interactive diagram](media-kit/README.md#architecture) · [Streaming guide](docs/STREAMING.md) · [Model implementation](harmochrono/modeling_torch.py)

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

---

## 🎧 Audio Comparison Samples (Easy → Extreme · 5 Open-Source Models · 100% Unseen Clips)

Listen to real-world side-by-side comparisons progressing from **Level 1 (Easy)** to **Level 4 (Extreme)** — comparing **`pro/model_int8.onnx` (`27.6 MB`, stem-protected INT8)** directly against **`DeepFilterNet3`** (`2.1M` causal), **`MossFormer2_SE_48K`** (`55.3M` offline Alibaba), **`Inworld Offline 64M`** (non-causal), and **`Inworld RT 58M`** (`2.57×` larger):

> 🔊 **Inline browser audio player:** Press Play directly on the [Hugging Face Model Card](https://huggingface.co/VoVanPhuc/HarmoChrono) or test live in your browser via the [WebGPU / WASM Space](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU) (all 8 clips preloaded as 1-click presets!).

| # | Level & Scenario | Raw (`OVR/NQ`) | DeepFilterNet3 | MossFormer2 `48K` | Inworld Off `64M` | Inworld RT `58M` | **HarmoChrono Pro INT8** | Audio Files (`48` WAVs) |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **1** | **L1 · Easy** — Room & Door Noise *(DNS-2020)* | `2.64 / 2.71` | `3.10 / 3.91` | `2.85 / 2.99` | `2.97 / 3.85` | `2.96 / 3.26` | **`3.00 / 3.64`** | [Raw](samples/01_door_room/raw.wav) · [DF3](samples/01_door_room/deepfilternet3.wav) · [Moss2](samples/01_door_room/mossformer2_48k.wav) · [Off64](samples/01_door_room/inworld_off_64m.wav) · [RT58](samples/01_door_room/inworld_rt_58m.wav) · **[Pro INT8](samples/01_door_room/harmochrono_pro_int8.wav)** |
| **2** | **L2 · Medium** — Heavy Mic & Breathing *(DNS-2020)* | `2.27 / 0.97` | `3.07 / 3.11` | `3.07 / 2.67` | `2.41 / 2.13` | `2.82 / 1.20` | **`2.96 / 3.03`** | [Raw](samples/02_mic_breathing/raw.wav) · [DF3](samples/02_mic_breathing/deepfilternet3.wav) · [Moss2](samples/02_mic_breathing/mossformer2_48k.wav) · [Off64](samples/02_mic_breathing/inworld_off_64m.wav) · [RT58](samples/02_mic_breathing/inworld_rt_58m.wav) · **[Pro INT8](samples/02_mic_breathing/harmochrono_pro_int8.wav)** |
| **3** | **L2 · Medium** — Baby Crying *(DNS-2020)* | `2.25 / 2.06` | `2.93 / 4.20` | `3.05 / 4.05` | `2.40 / 2.26` | `2.70 / 2.93` | **`2.67 / 3.00`** | [Raw](samples/03_baby_crying/raw.wav) · [DF3](samples/03_baby_crying/deepfilternet3.wav) · [Moss2](samples/03_baby_crying/mossformer2_48k.wav) · [Off64](samples/03_baby_crying/inworld_off_64m.wav) · [RT58](samples/03_baby_crying/inworld_rt_58m.wav) · **[Pro INT8](samples/03_baby_crying/harmochrono_pro_int8.wav)** |
| **4** | **L2 · Medium** — Loud Dog Barking *(DNS-2020)* | `2.24 / 2.73` | `2.86 / 3.24` | `2.90 / 2.76` | `2.64 / 2.59` | `2.69 / 2.73` | **`2.79 / 2.49`** | [Raw](samples/04_dog_barking/raw.wav) · [DF3](samples/04_dog_barking/deepfilternet3.wav) · [Moss2](samples/04_dog_barking/mossformer2_48k.wav) · [Off64](samples/04_dog_barking/inworld_off_64m.wav) · [RT58](samples/04_dog_barking/inworld_rt_58m.wav) · **[Pro INT8](samples/04_dog_barking/harmochrono_pro_int8.wav)** |
| **5** | **L2 · Medium** — 48 kHz Headset Call *(DNS5)* | `2.16 / 0.99` | `3.12 / 3.07` | `3.01 / 2.87` | `3.03 / 2.65` | `3.08 / 2.64` | **`3.06 / 3.09`** | [Raw](samples/05_headset_48k/raw.wav) · [DF3](samples/05_headset_48k/deepfilternet3.wav) · [Moss2](samples/05_headset_48k/mossformer2_48k.wav) · [Off64](samples/05_headset_48k/inworld_off_64m.wav) · [RT58](samples/05_headset_48k/inworld_rt_58m.wav) · **[Pro INT8](samples/05_headset_48k/harmochrono_pro_int8.wav)** |
| **6** | **L3 · Hard** — 48 kHz Speakerphone *(DNS5)* | `2.11 / 2.60` | `2.97 / 4.10` | `3.15 / 3.22` | `2.85 / 3.14` | `3.10 / 3.34` | **`3.09 / 3.76`** | [Raw](samples/06_speakerphone_48k/raw.wav) · [DF3](samples/06_speakerphone_48k/deepfilternet3.wav) · [Moss2](samples/06_speakerphone_48k/mossformer2_48k.wav) · [Off64](samples/06_speakerphone_48k/inworld_off_64m.wav) · [RT58](samples/06_speakerphone_48k/inworld_rt_58m.wav) · **[Pro INT8](samples/06_speakerphone_48k/harmochrono_pro_int8.wav)** |
| **7** | **L3 · Hard** — 3-Talker Babble `+2 dB` *(Libri)* | `1.72 / 1.61` | `1.92 / 2.84` | `2.29 / 3.17` | `2.55 / 2.33` | `1.87 / 0.92` | **`2.85 / 2.59`** | [Raw](samples/07_babble_3talker/raw.wav) · [DF3](samples/07_babble_3talker/deepfilternet3.wav) · [Moss2](samples/07_babble_3talker/mossformer2_48k.wav) · [Off64](samples/07_babble_3talker/inworld_off_64m.wav) · [RT58](samples/07_babble_3talker/inworld_rt_58m.wav) · **[Pro INT8](samples/07_babble_3talker/harmochrono_pro_int8.wav)** |
| **8** | **L4 · Extreme** — Siren + Multi-Talker *(DNS5)* | `1.23 / 1.71` | `2.60 / 3.47` | `2.93 / 2.06` | `2.84 / 2.34` | `1.97 / 1.78` | **`3.11 / 2.53`** | [Raw](samples/08_extreme_siren_babble/raw.wav) · [DF3](samples/08_extreme_siren_babble/deepfilternet3.wav) · [Moss2](samples/08_extreme_siren_babble/mossformer2_48k.wav) · [Off64](samples/08_extreme_siren_babble/inworld_off_64m.wav) · [RT58](samples/08_extreme_siren_babble/inworld_rt_58m.wav) · **[Pro INT8](samples/08_extreme_siren_babble/harmochrono_pro_int8.wav)** |

---

## 🏆 9-Model Open-Source SOTA Leaderboard (`8` Core Tracks · `1,653` Unseen Clips)

Covers **100% of the open-source baselines from Inworld's VIBE benchmark** (`Inworld Offline 64M`, `Inworld RT 58M`, `MossFormer2_SE_48K`, `resemble-enhance denoise`, `FastEnhancer-L 48k`, `DeepFilterNet3`) plus `GTCRN (DNS3)` and `HarmoChrono Base & Pro`, evaluated on the exact same `1,653` public zero-leak clips (`DNSMOS P.835`, `NISQA v2`, `Whisper small.en` corpus WER, `PESQ-WB`, `STOI`, `SI-SDR`):

| Model | Mode / SR | Params / Size | DNS-2020 Real (`300`)<br>`OVRL / NISQA` | DNS5 Headset (`389`)<br>`OVRL / NISQA` | DNS5 Speaker (`364`)<br>`OVRL / NISQA` | Libri Babble (`100`)<br>**`WER ↓`** `/ OVRL` | Libri Noisy (`100`)<br>**`WER ↓`** `/ OVRL` | EARS Babble (`100`)<br>`OVRL / PESQ / SDR` | DNS Reverb (`150`)<br>`OVRL / NISQA` | DNS No-Reverb (`150`)<br>`OVRL / PESQ / SDR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Offline* **Inworld Off `64M`** | Non-causal · 48k | `64.1M / 256 MB` | `3.089 / 3.587` | `3.149 / 3.756` | `3.066 / 3.579` | `30.02% / 2.73` | `7.43% / 3.29` | `2.23 / 1.33 / +3.4` | `3.120 / 3.769` | `3.389 / 3.38 / +20.2` |
| *Offline* **MossFormer2 `48K`** | Non-causal · 48k | `55.3M / 212 MB` | `3.007 / 3.377` | `3.057 / 3.443` | `2.963 / 3.229` | `32.12% / 2.87` | `9.19% / 3.10` | `2.49 / 1.34 / +2.1` | `2.218 / 2.524`† | `3.268 / 2.97 / +18.6` |
| *Offline* **resemble-enhance** *(denoise)* | Non-causal · 44k | `10.8M / 20.5 MB` | `2.890 / 2.940` | `2.938 / 3.152` | `2.796 / 2.934` | `57.09% / 2.61` | `12.54% / 3.07` | `2.49 / 1.12 / -0.6` | `2.034 / 2.245`† | `3.255 / 2.52 / +17.0` |
| *Causal* **GTCRN (`DNS3`)** | Streaming · 16k | `0.05M / 0.5 MB` | `2.738 / 2.952` | `2.824 / 3.067` | `2.681 / 2.805` | `66.69% / 2.36` | `18.44% / 2.55` | `1.97 / 1.13 / -1.3` | `2.398 / 2.559`† | `3.043 / 2.24 / +14.8` |
| *Causal* **FastEnhancer-L `48k`** | Streaming · 48k | `1.15M / 4.4 MB` | `2.779 / 3.316` | `2.889 / 3.488` | `2.720 / 3.071` | `72.70% / 2.59` | **`7.32%`** `/ 3.12` | `2.40 / 1.18 / -1.4` | `1.690 / 1.433`§ | `3.262 / 2.45 / +18.5` |
| *Causal* **DeepFilterNet3** | Streaming · 48k | `2.13M / ~8.5 MB` | `2.941 / 3.466` | `2.965 / 3.423` | `2.846 / 3.229` | `64.59% / 2.53` | `15.89% / 2.98` | `2.27 / 1.12 / -5.4` | `2.514 / 2.809`† | `3.252 / 2.43 / +15.6` |
| *Causal* **Inworld RT `58M`** | Streaming · 48k | `58.2M / 233 MB` | `3.007 / 3.404` | `3.020 / 3.510` | `2.945 / 3.350` | `57.09% / 2.34` | `10.16% / 3.12` | `2.00 / 1.21 / -2.0` | **`2.945 / 3.284`** | **`3.362 / 3.16 / +18.9`** |
| **Causal · `HarmoChrono Base` *(FP32)*** | **Streaming · 48k** | **`12.5M`** *(FP32 `50.7 MB` / INT8 `15.5 MB`)* | `2.951 / 3.428` | `2.986 / 3.468` | `2.911 / 3.349` | **`44.89%`** `/ 2.72` | `9.65% / 2.97` | `2.39 / 1.31 / +3.5` | `2.546 / 2.683` | `3.266 / 2.78 / +17.1` |
| **Causal · `HarmoChrono Pro` *(FP32)*** 🏆 | **Streaming · 48k** | **`22.6M`** *(FP32 `91.5 MB` / INT8 `27.6 MB`)* | **`2.999 / 3.459`** | **`3.000 / 3.473`** | **`2.925 / 3.334`** | `47.79%`‡ `/ 2.78` | `9.70% / 3.02` | **`2.40 / 1.34 / +3.4`** 🥇 | `2.643 / 2.584` *(PESQ `1.90`!)* | `3.299 / 2.80 / +17.0` |

*(Scores in both benchmark tables report current `main` FP32 checkpoints for exact apples-to-apples precision against FP32 baselines. Previous `v1.0` checkpoints remain pinned at Hugging Face [`revision="v1.0"`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/v1.0). `‡` On `LibriSpeech Babble +2 dB`, `Pro` achieves `41.88%` WER excluding a single Whisper repetition-loop clip — still `-9.3%` to `-15.2%` better than `Inworld RT 58M` `57.09%`, while reducing pause-time bystander leakage by `-74%` and improving quiet-speech preservation & multilingual robustness over `v1.0`. Native `16 kHz` presets `base_16k` & `pro_16k` achieve `46.25% / 54.43%` Babble WER and `12.88% / 10.84%` Noisy WER at `~35%` fewer MACs — beating both `GTCRN 16k` `66.69% / 18.44%` and `DeepFilterNet3 48k` `64.59% / 15.89%`!)*

- **Strong Real-World Causal Performance Across ALL `1,053` Blind Recordings:** Both **`HarmoChrono-Pro (22.6M)`** and **`HarmoChrono-Base (12.5M)`** beat `DeepFilterNet3`, `FastEnhancer-L 48k`, `GTCRN`, and offline `resemble-enhance` across all 3 real-world blind sets (`DNS-2020 Real`, `DNS5 48k Headset`, `DNS5 48k Speakerphone`), while keeping quiet/distant speakers intact and cutting pause-time bystander leakage sharply.
- **Built for Competing Human Speech (Babble) & Room Reverb:** Cuts `LibriSpeech Babble` WER by **`-9%` to `-28%`** vs every causal baseline (`FastEnhancer-L 72.7%`, `GTCRN 66.7%`, `DeepFilterNet3 64.6%`, `Inworld RT 58M 57.1%`), ranks **#1 among causal models** on `EARS 48 kHz Babble` (`OVRL 2.40`, `NISQA 2.83`, `PESQ 1.34`, `SDR +3.4 dB`), and delivers **`PESQ 1.90 / SDR +5.2 dB`** on `DNS-2020 With Reverb` (vs `Inworld RT 58M` `PESQ 1.29 / SDR -8.0 dB`).
- **Honest Trade-Offs:** `GTCRN` (`0.5 MB`), `FastEnhancer-L 48k` (`4.4 MB`), and `DeepFilterNet3` (`~8.5 MB`) are much lighter on CPU for simple stationary noise — in particular, `FastEnhancer-L 48k` shines on dry zero-reverb non-speech noise (`LibriSpeech Noisy 0 dB` `7.32%` WER), but breaks severely under room reverb (`§` `DNS-2020 with_reverb`: `OVRL 1.69`, `71.6%` speech deletion) and competing talkers (`72.70%` WER). Compared to `v1.0` (`revision="v1.0"`), the updated `main` weights trade a small amount of DNSMOS aggressiveness (`~0.05` OVRL on DNS-2020 Real) for substantially better quiet-speech preservation, multilingual robustness, `-74%` bystander tail suppression, and stem-protected INT8 parity. *(`†` Models that skip dereverberation leave room echo intact on `DNS-2020 with_reverb`.)*

---

## 📊 Full `14/14` Zero-Leak Paired Benchmark vs Inworld (`2,253` Clips)

All evaluation sets are **100% disjoint** from training and DEV splits (`VoiceBank+DEMAND` is excluded due to VCTK `p257` overlap with DNS5; `MUSAN` is excluded from test tracks). Paired 95% confidence intervals use `2,000`-resample bootstrap (`*` denotes statistically significant difference vs `Inworld RT 58M`).

<!-- BENCHMARK_TABLE_START -->
| Official Zero-Leak Track (`N`) | Primary Metrics | Inworld Off `64M` *(non-causal)* | Inworld RT `58M` *(causal)* | **HarmoChrono Base (`12.5M`)** | **HarmoChrono Pro (`22.6M`)** | Pro vs RT 58M |
|---|---|---:|---:|---:|---:|---|
| **DNS-2020 Real Recordings (Blind)** (`300`) | OVRL / NISQA / Pause | 3.089 / 3.587 / -41.4 | 3.007 / 3.404 / -40.9 | 2.951 / 3.428 / -40.1 | **2.999 / 3.459 / -40.5** | `-0.008` OVR · **`+0.055` NISQA** |
| **DNS5 48 kHz Blind · Headset** (`389`) | OVRL / NISQA / Pause | 3.149 / 3.756 / -30.4 | 3.020 / 3.510 / -28.7 | 2.986 / 3.468 / -29.0 | **3.000 / 3.473 / -28.8** | `-0.020` OVR · `-0.037` NISQA |
| **DNS5 48 kHz Blind · Speakerphone** (`364`) | OVRL / NISQA / Pause | 3.066 / 3.579 / -32.3 | 2.945 / 3.350 / -31.0 | 2.911 / 3.349 / -30.8 | **2.925 / 3.334 / -30.7** | `-0.020` OVR · `-0.016` NISQA |
| **LibriSpeech Babble `+2 dB` (WER)** (`100`) | Corpus WER (↓) / OVRL / SDR | 30.02% / 2.732 / +6.3 | 57.09% / 2.342 / -1.5 | **44.89% / 2.717 / +4.4** | **47.79%‡ / 2.775 / +4.1** | **`-9.30%` WER · `+5.60 dB`** |
| **LibriSpeech Noisy `0 dB` (WER)** (`100`) | Corpus WER (↓) / OVRL / SDR | 7.43% / 3.292 / +14.1 | 10.16% / 3.120 / +11.8 | **9.65% / 2.969 / +12.6** | **9.70% / 3.017 / +12.6** | **`-0.46%` WER · `+0.80 dB`** |
| **LibriSpeech Clean (WER)** (`100`) | Corpus WER (↓) / OVRL / SDR | 3.75% / 3.328 / +33.8 | 3.63% / 3.312 / +31.4 | **3.58% / 3.280 / +34.3** | 4.26% / 3.304 / +31.1 | `+0.63%` WER · `-0.30 dB` |
| **EARS 48 kHz · Babble `0 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 2.234 / 2.564 / 1.33 / +3.4 | 1.997 / 2.025 / 1.21 / -2.0 | 2.389 / 2.844 / 1.31 / +3.5 | **2.396 / 2.826 / 1.34 / +3.4** | **`+0.399` OVR · `+5.40 dB` SDR** |
| **EARS 48 kHz · Clean Transparency** (`100`) | OVRL / NISQA / PESQ / SDR | 3.005 / 4.378 / 4.57 / +53.3 | 3.005 / 4.369 / 4.59 / +49.9 | 3.007 / 4.353 / 4.62 / +39.6 | **3.007 / 4.351 / 4.62 / +37.6** | **`+0.002` OVR · `STOI 1.000`** |
| **EARS 48 kHz · Room Reverb** (`100`) | OVRL / NISQA / PESQ / SDR | 2.969 / 3.999 / 2.25 / -5.4 | 2.848 / 3.655 / 1.90 / -6.4 | 2.411 / 3.274 / 1.76 / -5.6 | **2.430 / 3.249 / 1.82 / -5.3** | `-0.418` OVR · **`+1.10 dB` SDR** |
| **EARS 48 kHz · Stationary `-5 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 3.015 / 3.908 / 1.99 / +9.5 | 2.946 / 3.844 / 1.79 / +8.9 | 2.679 / 3.073 / 1.67 / +8.0 | **2.723 / 3.071 / 1.79 / +7.9** | `-0.223` OVR · **`PESQ tied`** |
| **EARS 48 kHz · Ambience `-5 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 2.954 / 4.149 / 2.00 / +4.9 | 2.809 / 3.715 / 1.84 / +5.8 | 2.572 / 3.383 / 1.87 / +7.2 | **2.580 / 3.345 / 1.87 / +7.2** | `-0.229` OVR · **`+1.40 dB` SDR** |
| **EARS 48 kHz · Events `0 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 3.010 / 4.301 / 3.07 / +16.0 | 2.959 / 4.171 / 2.78 / +14.3 | 2.838 / 3.825 / 2.60 / +13.4 | **2.848 / 3.886 / 2.61 / +12.8** | `-0.111` OVR · `-1.50 dB` SDR |
| **DNS-2020 Synthetic · No Reverb** (`150`) | OVRL / NISQA / PESQ / SDR | 3.389 / 4.649 / 3.38 / +20.2 | 3.362 / 4.594 / 3.15 / +18.9 | 3.266 / 4.272 / 2.78 / +17.1 | **3.299 / 4.294 / 2.80 / +17.0** | `-0.063` OVR · `Del 0.1%` |
| **DNS-2020 Synthetic · With Reverb** (`150`) | OVRL / NISQA / PESQ / SDR | 3.120 / 3.769 / 1.27 / -10.0 | 2.945 / 3.284 / 1.29 / -8.0 | 2.546 / 2.683 / 1.86 / +5.9 | **2.643 / 2.584 / 1.90 / +5.2** | **`+0.61` PESQ · `+13.2 dB` SDR** |

**Key Honest Takeaways (`2.57×` fewer parameters & `37×` less state RAM than `Inworld RT 58M`):**
- **Dominates Competing Human Speech (Babble) & Reverb Fidelity:** Cuts `LibriSpeech Babble` WER well below `Inworld RT 58M` (`44.89% / 47.79%` — `41.88%` excl. single Whisper repeat loop — vs `57.09%`), beats even non-causal `Inworld Offline 64M` on `EARS Babble` (`OVRL 2.40 / NISQA 2.83 / PESQ 1.34`), and achieves **`PESQ 1.90 / SDR +5.2 dB`** on `DNS-2020 With Reverb` (`+13.2 dB` higher SDR than `Inworld RT 58M`).
- **Real-World Voice AI Upgrades (`v1.1.0`):** Adds native `16 kHz` presets (`base_16k` `13.1 MB`, `pro_16k` `24.7 MB`, `~35%` fewer MACs), stem-protected `pro/model_int8.onnx` (`27.6 MB`), stronger quiet-speech & multilingual preservation, and `-74%` lower bystander leakage during pauses.
- **Reproducibility:** Original `v1.0` checkpoints remain available on Hugging Face at [`revision="v1.0"`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/v1.0).
<!-- BENCHMARK_TABLE_END -->

---

## 📄 Licensing & Attribution

- **Source Code, Architecture, Runtime & Integrations:** [Apache License 2.0](LICENSE)
- **Pre-trained Research Checkpoints:** [CC-BY-NC-SA-4.0](WEIGHTS_LICENSE.md) *(due to non-commercial / share-alike EARS, ESC-50, and DEMAND training splits; full dataset and third-party attributions are documented in `WEIGHTS_LICENSE.md`)*.

> [!NOTE]
> 🚀 **Commercial Use Roadmap** — For the next release, we aim to retrain HarmoChrono from scratch using only commercially permissible datasets, with the goal of making the new model weights available for both personal and commercial use.

## 🙏 Acknowledgements

HarmoChrono's streaming band-split architecture and evaluation protocol build on ideas from the broader speech enhancement and sequence-modeling community, including **BSRNN** (Yu et al.), **BS-RoFormer** (Lu et al.), **Mamba / Structured State-Space Models** (Gu & Dao), and the **Inworld Voice Isolator** / VIBE benchmark. Thanks also to the maintainers of the **DNS Challenge**, **EARS**, **LibriSpeech**, **ONNX Runtime**, **LiveKit Agents**, and **Pipecat** ecosystems.

## 📚 Citation

```bibtex
@misc{harmochrono2026,
  title  = {HarmoChrono: Compact 48 kHz Causal Voice Isolation via Multi-Pole X-SSM, Sparse Pyramid Attention, and Protected INT8 Quantization},
  author = {HarmoChrono Contributors},
  year   = {2026},
  url    = {https://github.com/vovanphuc/HarmoChrono}
}
```
