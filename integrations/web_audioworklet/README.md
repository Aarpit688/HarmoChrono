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

The standalone page cleans speech locally. Choose 16 or 48 kHz voice isolation, Heavy SE or Pro B8. The page verifies the graph rate and decodes the source again after a rate change.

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


## Reuse the Studio engines

When serving from the repository root, import `integrations/web_audioworklet/studio.js` in a module worker. This entry point shares the Chrome extension's engines and SHA-256 catalog. Include `chrome_extension/audio/` and `chrome_extension/models/` when moving it. The standalone speech page needs neither directory.

```js
import { StereoSepWeb, TSEWeb, CamppEncoderWeb, TSE_MODE_KEEP } from "./studio.js"

const sep = await StereoSepWeb.create(ort, stereoBytes, { provider: "wasm", lookaheadFrames: 2 })
const stems = await sep.stepBlock(left, right)

const encoder = await CamppEncoderWeb.create(ort, encoderBytes)
const speaker = await encoder.encode16k(reference16k)
await encoder.close()
const lock = await TSEWeb.create(ort, speakerModelBytes, { provider: "wasm" })
await lock.setVoiceprint(speaker, TSE_MODE_KEEP)
const { audio, tsadProbs } = await lock.stepBlock(mono)
```

The example uses the Base stereo and Voice Lock B8 graphs with 3,840 samples per channel and 1,280 mono samples respectively. Use a dedicated worker for inference. Pass audio between that worker and the audio worklet as in [Studio](../../chrome_extension/workers/inference_worker.js). Reset between streams and close the engines when finished.
