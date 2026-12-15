# HarmoChrono Studio — P0 Real Chrome 144 Benchmark Report

**Date:** 2026-12-15<br>
**Test Host:** Intel Core i5-11400F (6C / 12T) · NVIDIA GeForce RTX 3060 (driver 580.196.07)<br>
**Browser:** Google Chrome `144.0.7559.96` (`crossOriginIsolated: true`, `SharedArrayBuffer: true`, `WebGPU: true`, `shaderF16: false` in headless Linux Vulkan)<br>
**Runtime:** Local bundled `onnxruntime-web@1.22.0` (0 CDN requests)

---

## 1. Critical P0 Root-Cause Discoveries

1. **WASM SIMD 128-bit cannot run full 12M–14M Base models at `RTF ≤ 0.80` on mid-range CPU:**
   - Even with isolated multi-thread workers (`1T / 2T / 4T / 6T`) and Block-N (`B=4/8/16`), WASM SIMD (`v128`, no AVX2/VNNI) peaks at `RTF = 1.24x` (`Base 16k B=8 4T`), `1.92x` (`Base 48k B=8 4T`), and `2.03x` (`Sep Base 48k B=8 4T`).
   - Also discovered Track B `quantize_dynamic` defaulted to quantizing `Conv` → `ConvInteger(10)` (unsupported in ORT-Web WASM). Fixed `eval_track_b_musdb.py` to enforce `op_types_to_quantize=["MatMul", "Gemm"]`.
2. **Hidden ORT-Web 1.22 WebGPU Cliff (`Softplus` CPU-Fallback Stall — 11× Speedup Fixed!):**
   - Original ONNX graphs ran at `208.3 ms/hop` (`RTF 20.88`) on WebGPU Step-1 and `97–118 ms` on Block-4/8.
   - Root cause: `onnx::Softplus` (**12 nodes**, 2 per layer in `t_ssm` & `BiHSSD`) has **zero WGSL WebGPU kernel** in `onnxruntime-web@1.22.0` (`count_in_bundle = 0`), causing **12 synchronous GPU→CPU→GPU pipeline flushes per call** (~85 ms pure stall)!
   - Fix ([export_p0_webgpu_pure.py](export_p0_webgpu_pure.py)):
     - Replaced `F.softplus(x)` with overflow-safe pure-WGSL `Relu(x) + Log(1 + Exp(-Abs(x)))`.
     - Replaced `BiHSSD.freq_dwconv` (`Conv1d` k=3) with exact 3-term shifted multiply-add (0 `Conv` nodes).
     - Precomputed static attention masks & `ones_f` as constant buffers (0 `GreaterOrEqual/LessOrEqual/And`).
     - Kept recurrent states permanently on GPU via `preferredOutputLocation: "gpu-buffer"`.
   - **Verified PyTorch Parity:** `max_abs_err = 1.56e-7` (`Base 16k`), `1.94e-7` (`Base 48k`), `1.49e-7 / 6.71e-8` (`Sep Base 48k` Mid/Side).
   - **Speedup:** `se_base_16k` WebGPU `B=1` dropped `208.3 ms → 19.09 ms` (**10.9× faster!**).

---

## 2. Final 60-Second Sustained Real Chrome 144 Qualification (`6,000` Hops = 60.0s Continuous Audio)

Saved artifact: [p0_sustained_60s.json](p0_sustained_60s.json)<br>
All algorithmic delays use the exact formula `(N_FFT - Hop + (Lookahead + BlockFrames - 1) * Hop) / SampleRate`.

| Model (Pure WebGPU FP32, GPU-Resident State) | Block | Algo Delay | Size (FP32 / FP16) | p50 / 10ms | p95 / 10ms | p99 / 10ms | Max / 10ms | **60s RTF** | Overruns | **Verdict** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`se_base_16k_wgpu_b4`** (Voice Clean 16k Low-Lat) | 40 ms | **80.0 ms** | 44.3 / 22.8 MB | **6.79 ms** | **8.19 ms** | **8.48 ms** | 9.69 ms | **`0.6912`** | **0.00%** | **`PASS_QUALIFIED`** |
| **`se_base_16k_wgpu_b8`** (Voice Clean 16k Stable) | 80 ms | **120.0 ms** | 44.4 / 22.9 MB | **4.79 ms** | **5.45 ms** | **5.64 ms** | 6.23 ms | **`0.4835`** | **0.00%** | **`PASS_STABLE`** |
| **`se_base_48k_wgpu_b8`** (Voice Clean 48k Studio) | 80 ms | **122.7 ms** | 48.5 / 24.9 MB | **6.45 ms** | **7.15 ms** | **7.68 ms** | 7.97 ms | **`0.6510`** | **0.00%** | **`PASS_QUALIFIED`** |
| **`sep_base_48k_wgpu_b8`** (Music Sep 48k Stereo) | 80 ms | **122.7 ms** | 55.1 / 28.2 MB | **7.56 ms** | **8.22 ms** | **9.36 ms** | 11.98 ms | **`0.7660`** | **0.67%** | **`PASS_QUALIFIED`** |

> Note: Measured in **FP32 worst-case** because Linux headless Vulkan disabled `shader-f16`. On Windows D3D12 and macOS Metal desktop Chrome (where `shader-f16` is enabled by default), the exported FP16 graphs halve model size (`22.8–28.2 MB`) and further reduce memory-bandwidth latency.

---

## 3. Baseline Reference (Step-1 & WASM SIMD 4T on i5-11400F)

Saved artifacts: [p0_mt_200.json](p0_mt_200.json), [p0_blocks_320.json](p0_blocks_320.json)

| Case | EP | Threads | Block | Algo Delay | p50 / 10ms | RTF | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `se_base_16k_int8` | wasm | 1T → 4T | 1 | 50.0 ms | 24.36 → 14.93 ms | 1.514 | FAIL (CPU-only needs Lite ~4M) |
| `se_base_16k_b8_int8` | wasm | 4T | 8 | 120.0 ms | 12.18 ms | 1.243 | FAIL |
| `se_base_48k_b8_int8` | wasm | 4T | 8 | 122.7 ms | 18.92 ms | 1.915 | FAIL |
| `sep_base_48k_b8_int8` | wasm | 4T | 8 | 122.7 ms | 20.03 ms | 2.031 | FAIL |
| `se_base_16k_int4` | wasm | 4T | 1 | 50.0 ms | 25.54 ms | 2.587 | FAIL (`MatMulNBits` slow in WASM) |

---

## 4. P0 Gate Decision

- **P0 Gate PASSED** for **Voice Clean (`16k B4`, `16k B8`, `48k B8`)** AND **Stereo Music Separation (`48k B8`)** on real Chrome WebGPU!
- **CPU-Only Fallback Roadmap:** Devices without WebGPU will need a compact distilled `HarmoChrono-Lite` (~3–4M params) to achieve `RTF ≤ 0.65` in 128-bit WASM SIMD; until then, HarmoChrono Studio cleanly probes WebGPU and auto-bypasses if RTF exceeds real-time.
