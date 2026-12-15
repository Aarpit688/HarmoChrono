/**
 * P0 Real Chrome Benchmark Worker — measures FULL streaming pipeline
 * (STFT + RoPE + ONNX + state carry + iSTFT/OLA) across:
 *   - Step-1 & Block-B (B=1, 4, 8, 16)
 *   - WASM SIMD (1T / 2T / 4T / 6T) INT8 & INT4
 *   - WebGPU FP32 & FP16 with zero-copy GPU-resident state (`preferredOutputLocation: "gpu-buffer"`)
 */

import * as ort from "/vendor/ort/ort.webgpu.bundle.min.mjs";
import { HarmoChronoWeb, audioMetadata, detectWebGPUCapabilities } from "/audio/harmochrono_web.js";
import { StereoSepWeb, SEP_HOP } from "/audio/stereo_sep_web.js";

ort.env.wasm.wasmPaths = "/vendor/ort/";

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx];
}

function classifyRtf(rtf, normP95, normP99) {
  if (rtf <= 0.65 && normP99 <= 10.0) return "PASS_STABLE";
  if (rtf <= 0.80 && normP95 <= 9.0 && normP99 <= 10.0) return "PASS_QUALIFIED";
  if (rtf <= 0.80) return "BORDERLINE_P99";
  if (rtf <= 0.95) return "WARN_HEAVY";
  return "FAIL_NOT_REALTIME";
}

async function fetchModelBytes(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
  const buf = await resp.arrayBuffer();
  return new Uint8Array(buf);
}

async function runCase(cfg, totalHops, warmupHops) {
  const bytes = await fetchModelBytes(cfg.url);
  const sizeMb = +(bytes.byteLength / 1048576).toFixed(2);
  const B = cfg.blockF || 1;
  const nFft = cfg.sr === 16000 ? 640 : 2048;
  const hop = cfg.sr / 100;
  const nBands = cfg.sr === 16000 ? 30 : 46;
  const algoDelayMs = +(((nFft - hop + (cfg.la + B - 1) * hop) * 1000) / cfg.sr).toFixed(2);
  const blockBudgetMs = B * 10.0;

  const tLoad0 = performance.now();
  let stream;
  if (cfg.kind === "se") {
    if (ort.env?.wasm) {
      ort.env.wasm.simd = true;
      ort.env.wasm.numThreads = cfg.threads;
    }
    const graphMeta = audioMetadata(bytes);
    const fallbackGraph = {
      sample_rate: cfg.sr,
      n_fft: nFft,
      hop_length: hop,
      n_bands: nBands,
      lookahead_frames: cfg.la,
      block_frames: B,
    };
    const mergedGraph = graphMeta && graphMeta.sample_rate ? graphMeta : fallbackGraph;
    const opts = {
      executionProviders: [cfg.provider],
      graphOptimizationLevel: "all",
    };
    const wantGpuBuf = cfg.provider === "webgpu" && cfg.stateCarry === true;
    if (wantGpuBuf) opts.preferredOutputLocation = "gpu-buffer";
    if (cfg.provider === "webgpu" && cfg.graphCapture === true) opts.enableGraphCapture = true;
    const sess = await ort.InferenceSession.create(bytes, opts);
    stream = new HarmoChronoWeb(sess, ort, mergedGraph, mergedGraph);
    stream.activeProvider = cfg.provider;
    stream.gpuResidentState = wantGpuBuf && stream.isBlockStateCarry;
  } else {
    stream = await StereoSepWeb.create(ort, bytes, {
      lookaheadFrames: cfg.la,
      provider: cfg.provider,
      wasmThreads: cfg.threads,
      gpuBufferOutputs: cfg.provider === "webgpu" && cfg.stateCarry === true,
      graphCapture: cfg.provider === "webgpu" && cfg.graphCapture === true,
    });
  }
  const loadMs = +(performance.now() - tLoad0).toFixed(1);

  const isBlk = stream.isBlockStateCarry;
  const nCalls = Math.max(8, Math.ceil(totalHops / B));
  const nWarm = Math.max(4, Math.ceil(warmupHops / B));

  // Deterministic non-zero excitation
  const monoChunk = new Float32Array(B * hop);
  const leftChunk = new Float32Array(B * SEP_HOP);
  const rightChunk = new Float32Array(B * SEP_HOP);
  for (let i = 0; i < monoChunk.length; i++) {
    monoChunk[i] = 0.12 * Math.sin(2 * Math.PI * 440 * (i / cfg.sr));
  }
  for (let i = 0; i < leftChunk.length; i++) {
    leftChunk[i] = 0.12 * Math.sin(2 * Math.PI * 440 * (i / 48000));
    rightChunk[i] = 0.12 * Math.cos(2 * Math.PI * 660 * (i / 48000));
  }

  const invoke = async () => {
    if (cfg.kind === "se") {
      return isBlk ? await stream.stepBlock(monoChunk) : await stream.step10ms(monoChunk);
    }
    return isBlk ? await stream.stepBlock(leftChunk, rightChunk) : await stream.step10ms(leftChunk, rightChunk);
  };

  for (let w = 0; w < nWarm; w++) await invoke();

  const blockTimes = new Float64Array(nCalls);
  let overruns = 0;
  let sumMs = 0;
  let outEnergy = 0;
  let nonFinite = 0;
  let outLen = 1;
  const tWall0 = performance.now();

  for (let c = 0; c < nCalls; c++) {
    const t0 = performance.now();
    const outVal = await invoke();
    const dt = performance.now() - t0;
    blockTimes[c] = dt;
    sumMs += dt;
    if (dt > blockBudgetMs) overruns++;

    if (c === nCalls - 1) {
      const arr = cfg.kind === "se" ? outVal : outVal.vocL;
      outLen = arr.length;
      for (let i = 0; i < arr.length; i++) {
        if (!Number.isFinite(arr[i])) nonFinite++;
        else outEnergy += arr[i] * arr[i];
      }
    }

    // Early abort if hopelessly slow (> 4.0x real-time after 12 calls)
    if (c === 11 && sumMs / (12 * blockBudgetMs) > 4.0) {
      const partial = Array.from(blockTimes.subarray(0, 12)).sort((a, b) => a - b);
      await stream.close();
      const meanBlk = sumMs / 12;
      const rtf = +(meanBlk / blockBudgetMs).toFixed(4);
      return {
        id: cfg.id, kind: cfg.kind, sr: cfg.sr, block_frames: B, provider: cfg.provider,
        threads: cfg.threads, gpu_resident: !!stream.gpuResidentState,
        size_mb: sizeMb, algorithmic_delay_ms: algoDelayMs, load_ms: loadMs,
        calls: 12, audio_ms: 12 * blockBudgetMs, early_abort: true,
        block_p50_ms: +percentile(partial, 50).toFixed(3),
        block_p99_ms: +percentile(partial, 99).toFixed(3),
        p50_ms: +(percentile(partial, 50) / B).toFixed(3),
        p95_ms: +(percentile(partial, 95) / B).toFixed(3),
        p99_ms: +(percentile(partial, 99) / B).toFixed(3),
        max_ms: +(partial[partial.length - 1] / B).toFixed(3),
        sustained_rtf: rtf,
        overrun_pct: +((100 * overruns) / 12).toFixed(2),
        verdict: "FAIL_NOT_REALTIME",
      };
    }
  }
  const wallMs = performance.now() - tWall0;
  await stream.close();

  const sorted = Array.from(blockTimes).sort((a, b) => a - b);
  const blkP50 = +percentile(sorted, 50).toFixed(3);
  const blkP95 = +percentile(sorted, 95).toFixed(3);
  const blkP99 = +percentile(sorted, 99).toFixed(3);
  const blkMax = +sorted[sorted.length - 1].toFixed(3);
  const p50 = +(blkP50 / B).toFixed(3);
  const p95 = +(blkP95 / B).toFixed(3);
  const p99 = +(blkP99 / B).toFixed(3);
  const maxMs = +(blkMax / B).toFixed(3);
  const audioMs = nCalls * blockBudgetMs;
  const rtf = +(wallMs / audioMs).toFixed(4);
  const outRms = Math.sqrt(outEnergy / Math.max(1, outLen));
  const validAudio = nonFinite === 0 && outRms > 1e-6;

  return {
    id: cfg.id, kind: cfg.kind, sr: cfg.sr, block_frames: B, provider: cfg.provider,
    threads: cfg.threads, gpu_resident: !!stream.gpuResidentState,
    size_mb: sizeMb, algorithmic_delay_ms: algoDelayMs, load_ms: loadMs,
    calls: nCalls, audio_ms: audioMs, early_abort: false,
    valid_audio: validAudio, out_rms: +outRms.toFixed(6),
    block_p50_ms: blkP50, block_p95_ms: blkP95, block_p99_ms: blkP99, block_max_ms: blkMax,
    p50_ms: p50, p95_ms: p95, p99_ms: p99, max_ms: maxMs,
    sustained_rtf: rtf,
    overrun_pct: +((100 * overruns) / nCalls).toFixed(2),
    verdict: validAudio ? classifyRtf(rtf, p95, p99) : "FAIL_INVALID_AUDIO",
  };
}

self.onmessage = async (ev) => {
  const { singleCfg = null, hops = 240, warmup = 32 } = ev.data || {};
  const caps = await detectWebGPUCapabilities();
  let adapterInfo = null;
  if (caps.webgpu) {
    try {
      const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      adapterInfo = ad?.info
        ? { vendor: ad.info.vendor, arch: ad.info.architecture, device: ad.info.device, desc: ad.info.description }
        : null;
    } catch (_) {}
  }
  const envInfo = {
    userAgent: navigator.userAgent,
    hardwareConcurrency: navigator.hardwareConcurrency || 1,
    crossOriginIsolated: self.crossOriginIsolated === true,
    sharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
    webgpu: caps.webgpu,
    shaderF16: caps.shaderF16,
    adapterInfo,
  };

  if (singleCfg) {
    let result;
    if (singleCfg.provider === "webgpu" && !caps.webgpu) {
      result = { id: singleCfg.id, provider: "webgpu", skipped: true, reason: "WebGPU unavailable" };
    } else if (singleCfg.provider === "webgpu" && singleCfg.url.includes("fp16") && !caps.shaderF16) {
      result = { id: singleCfg.id, provider: "webgpu", skipped: true, reason: "GPU lacks shader-f16" };
    } else if (singleCfg.provider === "wasm" && singleCfg.threads > 1 && !envInfo.sharedArrayBuffer) {
      result = { id: singleCfg.id, provider: "wasm", threads: singleCfg.threads, skipped: true, reason: "No SharedArrayBuffer" };
    } else {
      try {
        result = await runCase(singleCfg, hops, warmup);
      } catch (err) {
        result = { id: singleCfg.id, provider: singleCfg.provider, threads: singleCfg.threads, error: String(err?.message || err) };
      }
    }
    self.postMessage({ type: "single_done", envInfo, result });
  }
};
