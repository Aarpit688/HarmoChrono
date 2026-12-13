---
title: HarmoChrono Real-Time Voice Isolator (WebGPU / WASM)
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: apache-2.0
suggested_hardware: cpu-basic
---

# HarmoChrono Browser Studio

The browser runs inference locally using ONNX Runtime Web. Choose a published 48 kHz model or a local ONNX graph. For native 16 kHz, select **16 kHz · local ONNX**, choose a graph with audio metadata and load it. The demo checks the graph rate and re-decodes the original audio when changing rates.

A step graph consumes a 10 ms packet. A Block-64 graph consumes 640 ms per call. Block inference is intended for files. The demo selects the FP16 block graph when the WebGPU adapter advertises `shader-f16`. Otherwise the default is Base INT8 on WASM. The download preserves the active model rate. The first page load may fetch ONNX Runtime Web from the CDN. The sample audio and local ONNX file stay in the browser.

## Run locally

From the folder containing `index.html`, run the following command.

```bash
python3 -m http.server 8080 --bind 127.0.0.1
```

Open [the demo](http://127.0.0.1:8080/). For a CPU-only session, use [WASM mode](http://127.0.0.1:8080/?provider=wasm). WASM mode skips WebGPU adapter detection.

## Native graph contract

| Sample rate | FFT | Hop | Bins | Bands |
|---|---:|---:|---:|---:|
| 48 kHz | 2048 | 480 | 1025 | 46 |
| 16 kHz | 640 | 160 | 321 | 30 |

Graphs provide `sample_rate`, `n_fft`, `hop_length`, `n_bands`, `lookahead_frames` and `block_frames`. The runtime accepts compatible legacy 48 kHz graphs without custom metadata. It derives algorithmic delay from the FFT length minus the hop plus the model lookahead in samples.

The implementation includes radix-2 and 5 × 128 mixed-radix FFTs with independent scratch buffers for each stream. Each session owns its recurrent state. Call `reset()` between independent live streams and `await close()` when replacing a session.
