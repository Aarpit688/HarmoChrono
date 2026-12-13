---
language:
- en
- multilingual
license: cc-by-nc-sa-4.0
library_name: onnx
pipeline_tag: audio-to-audio
tags:
- voice-isolation
- speech-enhancement
- noise-suppression
- denoiser
- real-time
- streaming
- 48khz
- onnx
- webgpu
- wasm
- audio
datasets:
- openslr/librispeech_asr
- 0x3/DNS-Challenge
- philgzl/ears
- ashraq/esc50
- SPARCO-project/benchmark_DEMAND_noise
- FluidInference/musan
metrics:
- dnsmos
- nisqa
- pesq
- stoi
- si-sdr
- wer
---

# 🎙️ HarmoChrono — 16 kHz & 48 kHz Real-Time Streaming Voice Isolator

**HarmoChrono** is a family of compact causal streaming 16 kHz and 48 kHz Voice Isolators designed for local CPU, browser (WebGPU/WASM), and real-time Voice AI pipelines (**Pipecat**, **LiveKit**, **WebRTC**). All four presets — **`pro` (`48 kHz`)**, **`base` (`48 kHz`)**, **`pro_16k` (`16 kHz`)**, and **`base_16k` (`16 kHz`)** — are packaged in this unified repository.

- ⚡ **Strictly Real-Time on CPU (`0` GPU) — Now with Native `16 kHz` ASR Presets:** `base_16k` (`13.1 MB`) and `pro_16k` (`24.7 MB`, `~35%` fewer MACs, `50.0 ms` delay) alongside `base` (`15.5 MB`) and stem-protected `pro` (`27.6 MB`, `48 kHz`, `52.67 ms` delay).
- 🧠 **`37×–140×` Smaller Streaming State RAM (FP32):** `24.68 / 10.03 MB` (`48 kHz`) and `16.08 / 6.52 MB` (`16 kHz`) vs `914.4 MB` FP32 for `Inworld RT 58M`.
- 🌐 **Pure ONNX Opset-17 (`domains=['']`) for FP32 / FP16 / INT8:** Zero custom ops and zero PyTorch dependency — drop-in across Python, Browser (`model_block64_fp16.onnx` WebGPU & `model_int8.onnx` WASM), C++, and mobile *(optional `model_int4.onnx` uses ONNX Runtime's `com.microsoft::MatMulNBits`)*.
- 🔁 **Reproducibility:** Previous `v1.0` checkpoints remain pinned at [`revision="v1.0"`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/v1.0).

> **Licensing:** All code, SDK, and WebGPU/WASM demo are **Apache-2.0**; pre-trained research checkpoints are **CC-BY-NC-SA-4.0** (training includes EARS, ESC-50, and DEMAND). See [`WEIGHTS_LICENSE.md`](WEIGHTS_LICENSE.md).

## ⚡ Model Size, Memory & Runtime Speed Comparison (9 Open-Source Models)

Measured on the exact same machine (`4` CPU threads; total inference time across all `1,053` official real-world blind clips):

| Model | Mode / SR | Params | Disk Size | State RAM (FP32 / FP16) | CPU 4t (`10 ms` / hop) | CPU 4t (`3.0s` audio) | `1,053` Real Clips | Real-Time CPU? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Inworld Offline `64M`** | Offline · `48 kHz` | `64.05M` | `256.26 MB` | N/A *(non-causal)* | — | — | `984.8 s` *(GPU)* | ❌ Offline |
| **MossFormer2_SE_48K** *(Alibaba)* | Offline · `48 kHz` | `55.26M` | `212.0 MB` | N/A *(non-causal)* | N/A *(whole-file)* | `0.23 s` *(`RTF 0.08`‡)* | `54.1 s` *(GPU)* | ❌ Offline |
| **resemble-enhance** *(denoise)* | Offline · `44.1 kHz` | `10.75M` | `20.5 MB` *(`681 MB` ckpt)* | N/A *(non-causal)* | N/A *(whole-file)* | `0.38 s` *(`RTF 0.13`‡)* | `119.9 s` *(GPU)* | ❌ Offline |
| **Inworld RT `58M`** | Causal · `48 kHz` | `58.18M` | `232.78 MB` | `914.4 MB` / — | `~23.11 ms` *(`RTF 2.31`†)* | `6.93 s` | `578.2 s` *(GPU)* | ❌ `2.31×` slower |
| **GTCRN (`DNS3`)** | Causal · `16 kHz` | `0.048M` | `0.52 MB` | `< 0.5 MB` | `< 0.1 ms` | `0.021 s` (`RTF 0.007`) | `10.6 s` *(GPU)* | ✅ Ultra-light *(denoiser)* |
| **FastEnhancer-L `48k`** | Causal · `48 kHz` | `1.15M` | `4.40 MB` | `~0.2 MB` | `1.43 ms` *(4.17ms hop)* | `1.03 s` (`RTF 0.34`) | `45.5 s` *(GPU)* | ✅ Ultra-light *(denoiser)* |
| **DeepFilterNet3** | Causal · `48 kHz` | `2.13M` | `~8.5 MB` | `< 2 MB` | `~1.5 ms` | `0.45 s` (`RTF 0.15`) | `187.6 s` *(8t CPU)* | ✅ Ultra-light *(denoiser)* |
| **`base_16k/model_int8.onnx`** *(11.5M)* | **Causal · `16 kHz`** | **`11.48M`** | **`13.14 MB`** | **`6.52 / 3.26 MB`** | **~`35%` fewer MACs** | **~`1.4 s`** | **Native ASR** | ✅ **Lightest** |
| **`pro_16k/model_int8.onnx`** *(21.4M)* | **Causal · `16 kHz`** | **`21.41M`** | **`24.68 MB`** | **`16.08 / 8.04 MB`** | **~`35%` fewer MACs** | **~`1.9 s`** | **Native ASR** | ✅ **ASR Pro** |
| **`base/model_int8.onnx`** *(12.5M)* | **Causal · `48 kHz`** | **`12.46M`** | **`15.52 MB`** | **`10.03 / 5.01 MB`** | **`5.68 ms` p50** (`RTF 0.57`) | **`1.75 s`** *(`3.97×`↑)* | **`301.1 s`** *(GPU)* | ✅ **Real-time** |
| **`pro/model_int8.onnx`** *(22.6M, default)* | **Causal · `48 kHz`** | **`22.60M`** | **`27.56 MB`** | **`24.68 / 12.34 MB`** | **`~9 ms` p50** (`RTF ~0.9`) | **`~2.8 s`** *(`2.5×`↑)* | **`356.7 s`** *(GPU)* | ✅ **Real-time** |

Also included inside every preset (`pro/`, `base/`, `pro_16k/`, `base_16k/`): `model_fp16.onnx`, `model_block64_fp16.onnx` (WebGPU), `model.onnx` (FP32), `model_int4.onnx`, PyTorch checkpoint (`model.pt`), `config.json`, and root `SHA256SUMS.txt`. *`†`Inworld RT 58M measured in PyTorch batched 3.0s mode (no ONNX export). `‡`MossFormer2_SE_48K & resemble-enhance are strictly offline non-causal whole-file models.*

## Quick Start (Zero PyTorch!)

```bash
pip install harmochrono

# Default: HarmoChrono Pro 48 kHz (22.6M, stem-protected INT8 27.6 MB)
harmochrono clean noisy.wav clean.wav

# Native 16 kHz for ASR / LiveKit (13.1 MB / 24.7 MB, ~35% fewer MACs)
harmochrono clean noisy.wav clean.wav --model base_16k
harmochrono clean noisy.wav clean.wav --model pro_16k

# Ultra-light 48 kHz: HarmoChrono Base (12.5M, INT8 15.5 MB)
harmochrono clean noisy.wav clean.wav --model base
```

```python
from harmochrono import VoiceIsolator

# Loads unified config.json + pro/model_int8.onnx (or preset="base")
iso = VoiceIsolator.from_pretrained("VoVanPhuc/HarmoChrono", preset="pro", variant="int8")
clean_48k, sr = iso.process_file("noisy.wav", "clean.wav")
```

## 🎧 Listen & Compare Inline (Easy → Extreme · 5 Models · 8 Unseen Official Samples)

Press Play directly below to compare **Raw** vs **DeepFilterNet3** (`2.1M` causal) vs **MossFormer2_SE_48K** (`55.3M` offline) vs **Inworld Offline 64M** vs **Inworld RT 58M** vs **`HarmoChrono Pro INT8`** (`pro/model_int8.onnx`, `27.6 MB`, stem-protected INT8):

| # | Level & Scenario | Raw Input | DeepFilterNet3 | MossFormer2 `48K` | Inworld Off `64M` | Inworld RT `58M` | **HarmoChrono Pro INT8** |
|---:|---|---|---|---|---|---|---|
| **1** | **L1 · Easy**<br>Room & Door *(DNS-2020)* | `2.64 / 2.71`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/raw.wav"></audio> | `3.10 / 3.91`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/deepfilternet3.wav"></audio> | `2.85 / 2.99`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/mossformer2_48k.wav"></audio> | `2.97 / 3.85`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/inworld_off_64m.wav"></audio> | `2.96 / 3.26`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/inworld_rt_58m.wav"></audio> | **`3.00 / 3.64`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/harmochrono_pro_int8.wav"></audio> |
| **2** | **L2 · Medium**<br>Mic & Breathing *(DNS-2020)* | `2.27 / 0.97`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/raw.wav"></audio> | `3.07 / 3.11`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/deepfilternet3.wav"></audio> | `3.07 / 2.67`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/mossformer2_48k.wav"></audio> | `2.41 / 2.13`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/inworld_off_64m.wav"></audio> | `2.82 / 1.20`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/inworld_rt_58m.wav"></audio> | **`2.96 / 3.03`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/harmochrono_pro_int8.wav"></audio> |
| **3** | **L2 · Medium**<br>Baby Crying *(DNS-2020)* | `2.25 / 2.06`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/raw.wav"></audio> | `2.93 / 4.20`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/deepfilternet3.wav"></audio> | `3.05 / 4.05`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/mossformer2_48k.wav"></audio> | `2.40 / 2.26`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/inworld_off_64m.wav"></audio> | `2.70 / 2.93`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/inworld_rt_58m.wav"></audio> | **`2.67 / 3.00`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/harmochrono_pro_int8.wav"></audio> |
| **4** | **L2 · Medium**<br>Dog Barking *(DNS-2020)* | `2.24 / 2.73`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/raw.wav"></audio> | `2.86 / 3.24`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/deepfilternet3.wav"></audio> | `2.90 / 2.76`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/mossformer2_48k.wav"></audio> | `2.64 / 2.59`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/inworld_off_64m.wav"></audio> | `2.69 / 2.73`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/inworld_rt_58m.wav"></audio> | **`2.79 / 2.49`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/harmochrono_pro_int8.wav"></audio> |
| **5** | **L2 · Medium**<br>48 kHz Headset *(DNS5)* | `2.16 / 0.99`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/raw.wav"></audio> | `3.12 / 3.07`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/deepfilternet3.wav"></audio> | `3.01 / 2.87`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/mossformer2_48k.wav"></audio> | `3.03 / 2.65`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/inworld_off_64m.wav"></audio> | `3.08 / 2.64`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/inworld_rt_58m.wav"></audio> | **`3.06 / 3.09`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/harmochrono_pro_int8.wav"></audio> |
| **6** | **L3 · Hard**<br>48 kHz Speaker *(DNS5)* | `2.11 / 2.60`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/raw.wav"></audio> | `2.97 / 4.10`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/deepfilternet3.wav"></audio> | `3.15 / 3.22`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/mossformer2_48k.wav"></audio> | `2.85 / 3.14`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/inworld_off_64m.wav"></audio> | `3.10 / 3.34`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/inworld_rt_58m.wav"></audio> | **`3.09 / 3.76`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/harmochrono_pro_int8.wav"></audio> |
| **7** | **L3 · Hard**<br>3-Talker Babble *(Libri)* | `1.72 / 1.61`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/raw.wav"></audio> | `1.92 / 2.84`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/deepfilternet3.wav"></audio> | `2.29 / 3.17`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/mossformer2_48k.wav"></audio> | `2.55 / 2.33`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/inworld_off_64m.wav"></audio> | `1.87 / 0.92`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/inworld_rt_58m.wav"></audio> | **`2.85 / 2.59`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/harmochrono_pro_int8.wav"></audio> |
| **8** | **L4 · Extreme**<br>Siren + Babble *(DNS5)* | `1.23 / 1.71`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/raw.wav"></audio> | `2.60 / 3.47`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/deepfilternet3.wav"></audio> | `2.93 / 2.06`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/mossformer2_48k.wav"></audio> | `2.84 / 2.34`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/inworld_off_64m.wav"></audio> | `1.97 / 1.78`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/inworld_rt_58m.wav"></audio> | **`3.11 / 2.53`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/harmochrono_pro_int8.wav"></audio> |

*(Scores shown as `DNSMOS OVRL / NISQA MOS`.)*

## 🏆 9-Model Open-Source SOTA Leaderboard (`8` Core Tracks · `1,653` Unseen Clips)

Includes **100% of Inworld's VIBE open-source baselines** plus `GTCRN` and `HarmoChrono Base & Pro`:

| Model | Mode / SR | Params / Size | DNS-2020 Real (`300`)<br>`OVRL / NISQA` | DNS5 Headset (`389`)<br>`OVRL / NISQA` | DNS5 Speaker (`364`)<br>`OVRL / NISQA` | Libri Babble (`100`)<br>**`WER ↓`** `/ OVRL` | Libri Noisy (`100`)<br>**`WER ↓`** `/ OVRL` | EARS Babble (`100`)<br>`OVRL / PESQ / SDR` | DNS Reverb (`150`)<br>`OVRL / NISQA` | DNS No-Reverb (`150`)<br>`OVRL / PESQ / SDR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Offline* **Inworld Off `64M`** | Non-causal · 48k | `64.1M / 256 MB` | `3.089 / 3.587` | `3.149 / 3.756` | `3.066 / 3.579` | `30.02% / 2.73` | `7.43% / 3.29` | `2.23 / 1.33 / +3.4` | `3.120 / 3.769` | `3.389 / 3.38 / +20.2` |
| *Offline* **MossFormer2 `48K`** | Non-causal · 48k | `55.3M / 212 MB` | `3.007 / 3.377` | `3.057 / 3.443` | `2.963 / 3.229` | `32.12% / 2.87` | `9.19% / 3.10` | `2.49 / 1.34 / +2.1` | `2.218 / 2.524` | `3.268 / 2.97 / +18.6` |
| *Offline* **resemble-enhance** *(denoise)* | Non-causal · 44k | `10.8M / 20.5 MB` | `2.890 / 2.940` | `2.938 / 3.152` | `2.796 / 2.934` | `57.09% / 2.61` | `12.54% / 3.07` | `2.49 / 1.12 / -0.6` | `2.034 / 2.245` | `3.255 / 2.52 / +17.0` |
| *Causal* **GTCRN (`DNS3`)** | Streaming · 16k | `0.05M / 0.5 MB` | `2.738 / 2.952` | `2.824 / 3.067` | `2.681 / 2.805` | `66.69% / 2.36` | `18.44% / 2.55` | `1.97 / 1.13 / -1.3` | `2.398 / 2.559` | `3.043 / 2.24 / +14.8` |
| *Causal* **FastEnhancer-L `48k`** | Streaming · 48k | `1.15M / 4.4 MB` | `2.779 / 3.316` | `2.889 / 3.488` | `2.720 / 3.071` | `72.70% / 2.59` | **`7.32%`** `/ 3.12` | `2.40 / 1.18 / -1.4` | `1.690 / 1.433` | `3.262 / 2.45 / +18.5` |
| *Causal* **DeepFilterNet3** | Streaming · 48k | `2.13M / ~8.5 MB` | `2.941 / 3.466` | `2.965 / 3.423` | `2.846 / 3.229` | `64.59% / 2.53` | `15.89% / 2.98` | `2.27 / 1.12 / -5.4` | `2.514 / 2.809` | `3.252 / 2.43 / +15.6` |
| *Causal* **Inworld RT `58M`** | Streaming · 48k | `58.2M / 233 MB` | `3.007 / 3.404` | `3.020 / 3.510` | `2.945 / 3.350` | `57.09% / 2.34` | `10.16% / 3.12` | `2.00 / 1.21 / -2.0` | **`2.945 / 3.284`** | **`3.362 / 3.16 / +18.9`** |
| **Causal · `HarmoChrono Base` *(FP32)*** | **Streaming · 48k** | **`12.5M`** *(FP32 `50.7 MB` / INT8 `15.5 MB`)* | `2.951 / 3.428` | `2.986 / 3.468` | `2.911 / 3.349` | **`44.89%`** `/ 2.72` | `9.65% / 2.97` | `2.39 / 1.31 / +3.5` | `2.546 / 2.683` | `3.266 / 2.78 / +17.1` |
| **Causal · `HarmoChrono Pro` *(FP32)*** 🏆 | **Streaming · 48k** | **`22.6M`** *(FP32 `91.5 MB` / INT8 `27.6 MB`)* | **`2.999 / 3.459`** | **`3.000 / 3.473`** | **`2.925 / 3.334`** | `47.79%`‡ `/ 2.78` | `9.70% / 3.02` | **`2.40 / 1.34 / +3.4`** 🥇 | `2.643 / 2.584` *(PESQ `1.90`!)* | `3.299 / 2.80 / +17.0` |

*Quality metrics above report current `main` FP32 checkpoints for exact apples-to-apples precision against FP32 baselines (previous `v1.0` checkpoints remain pinned at [`revision="v1.0"`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/v1.0)). `‡` On `LibriSpeech Babble +2 dB`, `Pro` reaches `41.88%` WER excluding a single Whisper repetition-loop clip — still `-9.3%` to `-15.2%` better than `Inworld RT 58M` (`57.09%`), while delivering `-74%` lower bystander leakage during pauses, stronger quiet-speech & multilingual preservation, and native `16 kHz` presets (`base_16k` `46.25%` Babble / `12.88%` Noisy WER; `pro_16k` `54.43%` Babble / `10.84%` Noisy WER — beating both `GTCRN 16k` `66.69% / 18.44%` and `DeepFilterNet3 48k` `64.59% / 15.89%`).*

## Full `14/14` Zero-Leak Paired Benchmark vs Inworld (`2,253` Clips)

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
- **Reproducibility:** Original `v1.0` checkpoints remain pinned at [`revision="v1.0"`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/v1.0).
<!-- BENCHMARK_TABLE_END -->

## 🙏 Acknowledgements

HarmoChrono's streaming band-split architecture and evaluation protocol build on ideas from the broader speech enhancement and sequence-modeling community, including **BSRNN** (Yu et al.), **BS-RoFormer** (Lu et al.), **Mamba / Structured State-Space Models** (Gu & Dao), and the **Inworld Voice Isolator** / VIBE benchmark. Thanks also to the maintainers of the **DNS Challenge**, **EARS**, **LibriSpeech**, **ONNX Runtime**, **LiveKit Agents**, and **Pipecat** ecosystems.
