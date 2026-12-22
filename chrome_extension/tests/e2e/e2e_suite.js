/**
 * HarmoChrono Studio — Automated Real Chrome 144 End-to-End Verification Suite.
 *
 * Exercises:
 *   1. Core DSP modules: resampler.js, limiter.js, ring_buffer.js, wav_encoder.js
 *   2. Phase P3 modules: enrollment_qa.js (all 5 badges) + tse_web.js (Kaldi 80-Mel Fbank, L2 norm, honest TSAD labels)
 *   3. IndexedDB model_manager.js cache roundtrip + SHA-256 verification & tamper rejection
 *   4. Real-time AudioContext + worklet_processor.js + inference_worker.js on Voice Clean (`se_base_16k_wgpu_b8_fp32.onnx`)
 *      plus offline Local Sandbox pass + 5s replay & 3s enrollment snapshots
 *   5. Real-time AudioContext + worklet_processor.js + inference_worker.js on Stereo Music Sep (`sep_base_48k_wgpu_b8_fp32.onnx`)
 *      plus exact `voc + acc == raw` complement identity (< 1e-5) & 0 underruns
 *   6. Side Panel (`sidepanel/sidepanel.html`) clean load, zero console/runtime errors, assets, canvas, tabs, and TSAD UI labels
 */

import { StatefulResampler } from "../../audio/resampler.js";
import { StereoPeakLimiter } from "../../audio/limiter.js";
import { StereoDelayLine, StereoRingBuffer, VolatileReplayBuffer } from "../../audio/ring_buffer.js";
import { encodeWavPcm16, packPcm16Base64, unpackPcm16Base64 } from "../../audio/wav_encoder.js";
import { evaluateEnrollmentClip } from "../../audio/enrollment_qa.js";
import {
  TSE_EMB_DIM,
  computeKaldiFbank80,
  getTsadDisplayLabel,
  l2NormalizeEmbedding,
} from "../../audio/tse_web.js";
import {
  clearAllCachedModels,
  getCachedModel,
  listCachedModels,
  putCachedModel,
  sha256Hex,
} from "../../models/model_manager.js";
import { getModelEntry } from "../../models/model_registry.js";

const logEl = document.getElementById("log");

function log(msg) {
  logEl.textContent += "\n" + msg;
  fetch("/progress", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ msg }),
  }).catch(() => {});
}

function assert(cond, msg) {
  if (!cond) throw new Error(`Assertion failed: ${msg}`);
}

function isAllFinite(arr) {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) return false;
  }
  return true;
}

function rmsOf(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
  return Math.sqrt(s / Math.max(1, arr.length));
}

function makeSeededRand(seed = 1234567) {
  let x = seed >>> 0;
  return () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return ((x >>> 0) / 4294967296) * 2 - 1;
  };
}

function makeSynthSpeechLike(seconds, sr, { amp = 0.25, noiseAmp = 0.002, speechRatio = 0.8, f0 = 180 } = {}) {
  const n = Math.round(seconds * sr);
  const out = new Float32Array(n);
  const rand = makeSeededRand(42);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    // Syllable envelope (active for speechRatio of time, with realistic clean pauses for SNR floor)
    const cyc = (t * 2.0) % 1.0;
    const active = cyc < speechRatio ? Math.sin((Math.PI * cyc) / speechRatio) : 0.0;
    const voice =
      0.55 * Math.sin(2 * Math.PI * f0 * t) +
      0.30 * Math.sin(2 * Math.PI * f0 * 2.5 * t) +
      0.15 * Math.sin(2 * Math.PI * f0 * 4.2 * t);
    out[i] = amp * active * voice + noiseAmp * rand();
  }
  return out;
}

function createWorkerClient() {
  const worker = new Worker("../../workers/inference_worker.js", { type: "module" });
  let reqId = 1;
  const pending = new Map();
  const telemetryLog = [];
  const errors = [];

  worker.onmessage = (ev) => {
    const msg = ev.data || {};
    if (msg.type === "reply" && pending.has(msg.reqId)) {
      const { resolve, reject } = pending.get(msg.reqId);
      pending.delete(msg.reqId);
      if (msg.ok) resolve(msg.data);
      else reject(new Error(msg.error || "Worker error"));
    } else if (msg.type === "worker_telemetry") {
      telemetryLog.push(msg);
    } else if (msg.type === "worker_error" || msg.type === "worker_overload") {
      errors.push(msg);
    }
  };
  worker.onerror = (e) => errors.push({ type: "crash", error: e.message || String(e) });

  const rpc = (payload, transfer = []) =>
    new Promise((resolve, reject) => {
      const id = reqId++;
      pending.set(id, { resolve, reject });
      worker.postMessage({ ...payload, reqId: id }, transfer);
    });

  return { worker, rpc, telemetryLog, errors };
}

async function runSuite() {
  const results = [];
  const envInfo = {
    userAgent: navigator.userAgent,
    crossOriginIsolated: self.crossOriginIsolated === true,
    sharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
    hardwareConcurrency: navigator.hardwareConcurrency || 1,
    webgpu: !!navigator.gpu,
  };

  async function runCase(name, fn) {
    const t0 = performance.now();
    log(`[RUN] ${name}`);
    try {
      const details = await fn();
      const ms = +(performance.now() - t0).toFixed(1);
      log(`[PASS] ${name} (${ms} ms) -> ${JSON.stringify(details)}`);
      results.push({ name, pass: true, ms, details });
    } catch (err) {
      const ms = +(performance.now() - t0).toFixed(1);
      log(`[FAIL] ${name} (${ms} ms): ${err?.stack || err}`);
      results.push({ name, pass: false, ms, error: String(err?.message || err) });
    }
  }

  // 1. Core DSP Modules
  await runCase("core_dsp_modules", async () => {
    // Resampler 44.1k -> 16k -> 44.1k
    const rDown = new StatefulResampler(44100, 16000);
    const rUp = new StatefulResampler(16000, 44100);
    const src = new Float32Array(4410);
    for (let i = 0; i < src.length; i++) src[i] = 0.5 * Math.sin(2 * Math.PI * 440 * (i / 44100));
    let outCount = 0;
    let outSq = 0;
    for (let off = 0; off < src.length; off += 128) {
      const chunk = src.subarray(off, Math.min(src.length, off + 128));
      const d = new Float32Array(rDown.process(chunk));
      const u = rUp.process(d);
      assert(isAllFinite(u), "Resampler output contains non-finite values");
      for (let i = 0; i < u.length; i++) outSq += u[i] * u[i];
      outCount += u.length;
    }
    const resampRms = Math.sqrt(outSq / Math.max(1, outCount));
    assert(Math.abs(outCount - src.length) < 64, `Unexpected resampler length ${outCount} vs ${src.length}`);
    assert(resampRms > 0.25 && resampRms < 0.45, `Unexpected resampler RMS ${resampRms}`);

    // StereoPeakLimiter
    const lim = new StereoPeakLimiter(48000);
    const ovL = new Float32Array(2048);
    const ovR = new Float32Array(2048);
    for (let i = 0; i < 2048; i++) {
      ovL[i] = 1.5 * Math.sin(2 * Math.PI * 500 * (i / 48000));
      ovR[i] = 1.5 * Math.cos(2 * Math.PI * 500 * (i / 48000));
    }
    const minGain = lim.processInPlace(ovL, ovR);
    let maxPeak = 0;
    for (let i = 0; i < 2048; i++) maxPeak = Math.max(maxPeak, Math.abs(ovL[i]), Math.abs(ovR[i]));
    assert(maxPeak <= 0.9951, `Limiter exceeded ceiling: ${maxPeak}`);
    assert(minGain < 0.75, `Limiter did not reduce overdriven gain: ${minGain}`);

    // StereoRingBuffer + StereoDelayLine + VolatileReplayBuffer
    const rb = new StereoRingBuffer(1024);
    const pL = new Float32Array([1, 2, 3, 4]);
    const pR = new Float32Array([5, 6, 7, 8]);
    rb.push(pL, pR, 4);
    const oL = new Float32Array(4), oR = new Float32Array(4);
    assert(rb.popInto(oL, oR, 4) === 4 && oL[2] === 3 && oR[3] === 8, "RingBuffer pop mismatch");

    const dl = new StereoDelayLine(256);
    const imp = new Float32Array(512);
    imp[0] = 1.0;
    const dOutL = new Float32Array(512), dOutR = new Float32Array(512);
    dl.process(imp, imp, dOutL, dOutR, 512);
    assert(dOutL[256] === 1.0 && dOutL[0] === 0.0, "StereoDelayLine exact sample shift failed");

    const rep = new VolatileReplayBuffer(16000, 2.0);
    const ramp = new Float32Array(16000);
    for (let i = 0; i < ramp.length; i++) ramp[i] = i / 16000;
    rep.append(ramp, ramp, ramp, ramp, ramp.length);
    const snap = rep.snapshot("orig", 0.5);
    assert(snap.left.length === 8000 && Math.abs(snap.left[0] - 0.5) < 1e-4, "Replay snapshot offset mismatch");
    rep.clear();
    assert(rep.filled === 0, "Replay clear failed");

    // WAV encoder + PCM16 base64 transport
    const wavBuf = encodeWavPcm16(ovL, ovR, 48000);
    const dv = new DataView(wavBuf);
    assert(wavBuf.byteLength === 44 + 2048 * 4, "WAV byteLength mismatch");
    assert(dv.getUint32(0, false) === 0x52494646 && dv.getUint32(8, false) === 0x57415645, "WAV RIFF/WAVE header invalid");
    const rt = unpackPcm16Base64(packPcm16Base64(ovL));
    let maxRtErr = 0;
    for (let i = 0; i < ovL.length; i++) maxRtErr = Math.max(maxRtErr, Math.abs(ovL[i] - rt[i]));
    assert(maxRtErr < 1e-4, `PCM16 base64 roundtrip error too high: ${maxRtErr}`);

    return { resampRms: +resampRms.toFixed(3), limiterPeak: +maxPeak.toFixed(4), limiterMinGain: +minGain.toFixed(3), wavBytes: wavBuf.byteLength };
  });

  // 2. Phase P3 Enrollment QA + TSE Contract
  await runCase("tse_enrollment_qa_and_fbank", async () => {
    const sr = 16000;
    const goodClip = makeSynthSpeechLike(3.0, sr, { amp: 0.25, noiseAmp: 0.001, speechRatio: 0.78 });
    const qaGood = evaluateEnrollmentClip(goodClip, sr);
    assert(qaGood.badge === "GOOD" && qaGood.status === "pass", `Expected GOOD, got ${qaGood.badge} (${qaGood.message})`);

    const quietClip = makeSynthSpeechLike(3.0, sr, { amp: 0.0015, noiseAmp: 0.0001 });
    const qaQuiet = evaluateEnrollmentClip(quietClip, sr);
    assert(qaQuiet.badge === "TOO_QUIET" && qaQuiet.status === "fail", `Expected TOO_QUIET, got ${qaQuiet.badge}`);

    const shortClip = makeSynthSpeechLike(0.6, sr, { amp: 0.25 });
    const qaShort = evaluateEnrollmentClip(shortClip, sr);
    assert(qaShort.badge === "TOO_SHORT" && qaShort.status === "fail", `Expected TOO_SHORT, got ${qaShort.badge}`);

    const clipClip = new Float32Array(3 * sr);
    for (let i = 0; i < clipClip.length; i++) {
      const s = 2.4 * goodClip[i];
      clipClip[i] = Math.max(-1.0, Math.min(1.0, s));
    }
    // Add strong overdriven wave during speech segments to guarantee >1% clipped samples
    for (let i = 0; i < 4000; i++) clipClip[i] = i % 2 === 0 ? 1.0 : -1.0;
    const qaClip = evaluateEnrollmentClip(clipClip, sr);
    assert(qaClip.badge === "CLIPPING", `Expected CLIPPING, got ${qaClip.badge} (clipPct=${qaClip.metrics.clipPct})`);

    const rand = makeSeededRand(99);
    const noisyClip = new Float32Array(3 * sr);
    for (let i = 0; i < noisyClip.length; i++) noisyClip[i] = 0.25 * rand();
    const qaNoisy = evaluateEnrollmentClip(noisyClip, sr);
    assert(qaNoisy.badge === "HIGH_NOISE_OR_OVERLAP", `Expected HIGH_NOISE_OR_OVERLAP, got ${qaNoisy.badge}`);

    // Kaldi 80-Mel Fbank + CMN check
    const fb = computeKaldiFbank80(goodClip);
    assert(fb.numBins === 80 && fb.numFrames === 298, `Unexpected Fbank shape ${fb.numFrames}x${fb.numBins}`);
    assert(isAllFinite(fb.features), "Fbank contains non-finite values");
    let maxMean = 0;
    for (let m = 0; m < 80; m++) {
      let s = 0;
      for (let f = 0; f < fb.numFrames; f++) s += fb.features[f * 80 + m];
      maxMean = Math.max(maxMean, Math.abs(s / fb.numFrames));
    }
    assert(maxMean < 1e-4, `CMN mean not zero: ${maxMean}`);

    // L2-normalized 192-dim embedding + honest TSAD labels
    const rawEmb = new Float32Array(TSE_EMB_DIM);
    for (let i = 0; i < TSE_EMB_DIM; i++) rawEmb[i] = i - 96;
    const normEmb = l2NormalizeEmbedding(rawEmb);
    let normSq = 0;
    for (let i = 0; i < TSE_EMB_DIM; i++) normSq += normEmb[i] * normEmb[i];
    assert(Math.abs(Math.sqrt(normSq) - 1.0) < 1e-5, "Embedding L2 norm != 1");
    assert(getTsadDisplayLabel(1.0) === "Target Speaker Active", "Keep TSAD label wrong");
    assert(getTsadDisplayLabel(-1.0) === "Output Voice Activity", "Mute TSAD label wrong");
    assert(getTsadDisplayLabel(0.0) === "Output Voice Activity", "Neutral TSAD label wrong");

    return {
      badges: {
        good: qaGood.badge,
        quiet: qaQuiet.badge,
        short: qaShort.badge,
        clipping: qaClip.badge,
        noisy: qaNoisy.badge,
      },
      fbankShape: [fb.numFrames, fb.numBins],
      cmnMaxAbsMean: +maxMean.toExponential(2),
    };
  });

  // 3. IndexedDB Cache Roundtrip + SHA-256 Verification
  await runCase("indexeddb_cache_and_sha256", async () => {
    await clearAllCachedModels();

    const seResp = await fetch("/.bench_models/se_base_16k_wgpu_b8_fp32.onnx");
    assert(seResp.ok, `Failed to fetch se_base_16k_wgpu_b8_fp32.onnx (${seResp.status})`);
    const seBuf = await seResp.arrayBuffer();
    const seHash = await sha256Hex(seBuf);

    // Verify tamper/mismatch rejection
    let rejectedBadHash = false;
    try {
      await putCachedModel("se_base_16k_b8", seBuf, {
        expectedSha256: "0000000000000000000000000000000000000000000000000000000000000000",
        precision: "fp32",
      });
    } catch (e) {
      rejectedBadHash = /SHA-256 mismatch/i.test(String(e.message || e));
    }
    assert(rejectedBadHash, "putCachedModel did not reject mismatched SHA-256");

    await putCachedModel("se_base_16k_b8", seBuf, {
      expectedSha256: seHash,
      precision: "fp32",
      fileName: "se_base_16k_wgpu_b8_fp32.onnx",
    });

    const sepResp = await fetch("/.bench_models/sep_base_48k_wgpu_b8_fp32.onnx");
    assert(sepResp.ok, `Failed to fetch sep_base_48k_wgpu_b8_fp32.onnx (${sepResp.status})`);
    const sepBuf = await sepResp.arrayBuffer();
    const sepHash = await sha256Hex(sepBuf);
    await putCachedModel("sep_base_48k_b8", sepBuf, {
      expectedSha256: sepHash,
      precision: "fp32",
      fileName: "sep_base_48k_wgpu_b8_fp32.onnx",
    });

    const tseResp = await fetch("/.bench_models/tse_base_16k_wgpu_b8_fp32.onnx");
    assert(tseResp.ok, `Failed to fetch tse_base_16k_wgpu_b8_fp32.onnx (${tseResp.status})`);
    const tseBuf = await tseResp.arrayBuffer();
    const tseHash = await sha256Hex(tseBuf);
    await putCachedModel("tse_base_16k_b8", tseBuf, {
      expectedSha256: tseHash,
      precision: "fp32",
      fileName: "tse_base_16k_wgpu_b8_fp32.onnx",
    });

    const listed = await listCachedModels();
    assert(listed.length === 3, `Expected 3 cached models, got ${listed.length}`);
    const seGot = await getCachedModel("se_base_16k_b8");
    const sepGot = await getCachedModel("sep_base_48k_b8");
    const tseGot = await getCachedModel("tse_base_16k_b8");
    assert(seGot && seGot.sha256 === seHash && seGot.bytes.byteLength === seBuf.byteLength, "SE IDB roundtrip failed");
    assert(sepGot && sepGot.sha256 === sepHash && sepGot.bytes.byteLength === sepBuf.byteLength, "Sep IDB roundtrip failed");
    assert(tseGot && tseGot.sha256 === tseHash && tseGot.bytes.byteLength === tseBuf.byteLength, "TSE IDB roundtrip failed");

    return {
      seMb: +(seBuf.byteLength / 1048576).toFixed(2),
      seSha8: seHash.slice(0, 8),
      sepMb: +(sepBuf.byteLength / 1048576).toFixed(2),
      sepSha8: sepHash.slice(0, 8),
      tseMb: +(tseBuf.byteLength / 1048576).toFixed(2),
      tseSha8: tseHash.slice(0, 8),
      badHashRejected: rejectedBadHash,
    };
  });

  // Shared AudioContext + Inference Worker for real-time end-to-end streaming tests (4 & 5)
  const wClient = createWorkerClient();
  const deviceInfo = await wClient.rpc({ type: "probe_device" });
  envInfo.deviceInfo = deviceInfo;

  async function runRealtimeAudioPipeline({ modelId, mode, vocalGain = 1.0, musicGain = 1.0, durationMs = 1500 }) {
    const spec = getModelEntry(modelId);
    assert(spec, `Missing catalog entry for ${modelId}`);
    const loaded = await wClient.rpc({ type: "load_model", modelId, spec, inputRate: 48000 });

    const ctx = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
    if (ctx.state === "suspended") await ctx.resume();
    await ctx.audioWorklet.addModule("../../audio/worklet_processor.js");

    // Generate continuous 3-second stereo speech/music test signal looped into AudioWorklet
    const srcBuf = ctx.createBuffer(2, 48000 * 3, 48000);
    const ch0 = srcBuf.getChannelData(0);
    const ch1 = srcBuf.getChannelData(1);
    const rand = makeSeededRand(mode === "music_sep" ? 777 : 333);
    for (let i = 0; i < ch0.length; i++) {
      const t = i / 48000;
      const vocal = 0.28 * Math.sin(2 * Math.PI * 220 * t) * (0.5 + 0.5 * Math.sin(2 * Math.PI * 2.5 * t));
      const instrL = 0.22 * Math.sin(2 * Math.PI * 110 * t) + 0.14 * Math.sin(2 * Math.PI * 660 * t);
      const instrR = 0.22 * Math.sin(2 * Math.PI * 110 * t + 0.7) + 0.14 * Math.cos(2 * Math.PI * 880 * t);
      const ns = 0.03 * rand();
      ch0[i] = vocal + instrL + ns;
      ch1[i] = vocal + instrR + ns;
    }

    const src = ctx.createBufferSource();
    src.buffer = srcBuf;
    src.loop = true;

    const blockSamples = Math.round((loaded.blockFrames * 10 * ctx.sampleRate) / 1000);
    const prebufferSamples = Math.round((20 * ctx.sampleRate) / 1000);
    const worklet = new AudioWorkletNode(ctx, "harmochrono-studio-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: { blockSamples, prebufferSamples },
    });

    const muteSink = ctx.createGain();
    muteSink.gain.value = 0.0;
    src.connect(worklet).connect(muteSink).connect(ctx.destination);

    const telSamples = [];
    let enrollSnap = null;
    let replaySnap = null;

    worklet.port.onmessage = (ev) => {
      const d = ev.data || {};
      if (d.type === "telemetry") telSamples.push(d);
      else if (d.type === "enroll_snapshot") enrollSnap = d;
      else if (d.type === "replay_snapshot") replaySnap = d;
    };

    const ch = new MessageChannel();
    await wClient.rpc({ type: "attach_worklet_port", port: ch.port1 }, [ch.port1]);
    worklet.port.postMessage({ type: "attach_worker_port", port: ch.port2 }, [ch.port2]);
    worklet.port.postMessage({
      type: "params",
      enabled: true,
      mode,
      wet: 1.0,
      vocalGain,
      musicGain,
      compareOriginal: false,
    });

    wClient.telemetryLog.length = 0;
    wClient.errors.length = 0;
    src.start();

    // Stream live audio for durationMs (switching Karaoke -> Acapella midway for music_sep)
    await new Promise((r) => setTimeout(r, Math.round(durationMs * 0.55)));
    if (mode === "music_sep") {
      worklet.port.postMessage({ type: "params", mode: "music_sep", vocalGain: 1.0, musicGain: 0.0 });
    }
    await new Promise((r) => setTimeout(r, Math.round(durationMs * 0.45)));

    // Exercise volatile 3s enrollment grab + 5s replay snapshot directly from live Worklet
    worklet.port.postMessage({ type: "snapshot_replay", which: "orig", purpose: "enroll", seconds: 1.0, reqId: "e1" });
    worklet.port.postMessage({ type: "snapshot_replay", which: "proc", seconds: 1.0 });
    await new Promise((r) => setTimeout(r, 120));

    try {
      src.stop();
    } catch (_) {}
    await ctx.close();

    assert(wClient.errors.length === 0, `Worker errors during live stream: ${JSON.stringify(wClient.errors)}`);
    assert(telSamples.length >= 6, `Too few worklet telemetry frames: ${telSamples.length}`);
    assert(wClient.telemetryLog.length >= 1, "No worker telemetry emitted during live stream");

    const primedTels = telSamples.filter((t) => t.primed);
    assert(primedTels.length >= 3, `Worklet never stayed primed (primed=${primedTels.length}/${telSamples.length})`);
    const lastTel = telSamples[telSamples.length - 1];
    const lastWTel = wClient.telemetryLog[wClient.telemetryLog.length - 1];
    const maxRmsIn = Math.max(...primedTels.map((t) => t.rmsIn));
    const maxRmsOut = Math.max(...primedTels.map((t) => t.rmsOut));

    assert(Number.isFinite(maxRmsIn) && maxRmsIn > 0.02, `Invalid rmsIn: ${maxRmsIn}`);
    assert(Number.isFinite(maxRmsOut) && maxRmsOut > 0.002, `Invalid rmsOut: ${maxRmsOut}`);
    assert(lastTel.underruns === 0, `Live stream had ${lastTel.underruns} underruns`);
    assert(!lastTel.failSafe, "Fail-safe unexpectedly triggered");
    assert(enrollSnap && enrollSnap.left.length > 0 && isAllFinite(enrollSnap.left), "Enroll snapshot failed");
    assert(replaySnap && replaySnap.left.length > 0 && isAllFinite(replaySnap.left), "Replay snapshot failed");

    return {
      loaded,
      live: {
        provider: lastWTel.provider,
        gpuResidentState: lastWTel.gpuResidentState,
        algorithmicDelayMs: lastWTel.algorithmicDelayMs,
        hopP50Ms: lastWTel.hopP50Ms,
        rtf: lastWTel.rtf,
        blocksProcessed: lastWTel.blocksProcessed,
        underruns: lastTel.underruns,
        maxRmsIn: +maxRmsIn.toFixed(4),
        maxRmsOut: +maxRmsOut.toFixed(4),
        enrollSamples: enrollSnap.left.length,
        replaySamples: replaySnap.left.length,
      },
    };
  }

  // Send a local file the way the side panel does: begin, then segments, the last one flagged.
  async function runFile(left, right, sampleRate, segmentSeconds = 0.4) {
    const info = await wClient.rpc({ type: "file_begin", sampleRate });
    const segment = Math.round(segmentSeconds * sampleRate);
    const parts = [];
    for (let from = 0; from < left.length; from += segment) {
      const to = Math.min(left.length, from + segment);
      parts.push(await wClient.rpc({
        type: "file_push", left: left.slice(from, to), right: right.slice(from, to), last: to === left.length,
      }));
    }
    const out = {};
    for (const key of ["aL", "aR", "bL", "bR"]) {
      out[key] = new Float32Array(parts.reduce((n, p) => n + p[key].length, 0));
      let at = 0;
      for (const p of parts) {
        out[key].set(p[key], at);
        at += p[key].length;
      }
    }
    const { stepMs, maxComplementErr } = parts[parts.length - 1];
    return { ...out, maxComplementErr, rtf: +(stepMs / 1000 / (out.aL.length / info.sampleRate)).toFixed(3) };
  }

  // 4. End-to-End Voice Clean (`se_base_16k_wgpu_b8_fp32.onnx`) + Offline Local Sandbox Pass
  await runCase("e2e_voice_clean_16k_b8", async () => {
    const { live } = await runRealtimeAudioPipeline({
      modelId: "se_base_16k_b8",
      mode: "voice_clean",
      durationMs: 1600,
    });

    // Offline Local Sandbox pass (44.1 kHz input -> 16 kHz model -> finite non-zero clean output)
    const testL = makeSynthSpeechLike(1.2, 44100, { amp: 0.3, noiseAmp: 0.04 });
    const testR = new Float32Array(testL);
    const off = await runFile(testL, testR, 44100);
    assert(off.aL.length > 16000 && isAllFinite(off.aL), "Offline Voice Clean output invalid");
    const offRms = rmsOf(off.aL);
    assert(offRms > 0.005, `Offline Voice Clean output silent (rms=${offRms})`);

    return {
      ...live,
      offlineSamples: off.aL.length,
      offlineRms: +offRms.toFixed(4),
      offlineRtf: off.rtf,
    };
  });

  // 5. End-to-End Stereo Music Sep (`sep_base_48k_wgpu_b8_fp32.onnx`) + Exact Complement `< 1e-5`
  await runCase("e2e_stereo_music_sep_48k_b8", async () => {
    const { live } = await runRealtimeAudioPipeline({
      modelId: "sep_base_48k_b8",
      mode: "music_sep",
      vocalGain: 0.0,
      musicGain: 1.0,
      durationMs: 1600,
    });

    // Offline Local Sandbox pass at 48 kHz with realistic formant-rich center vocal + stereo accompaniment
    // -> verify finite non-zero vocals & accompaniment AND exact `voc + acc == raw` (< 1e-5)
    const n = 48000; // 1.0s stereo
    const rawL = new Float32Array(n);
    const rawR = new Float32Array(n);
    let ph = 0.0;
    for (let i = 0; i < n; i++) {
      const t = i / 48000;
      // Expressive vibrato singing/speech harmonic source (center-panned) with vowel formants
      const f0 = 210.0 + 18.0 * Math.sin(2 * Math.PI * 5.2 * t) + 25.0 * Math.sin(2 * Math.PI * 1.1 * t);
      ph += (2 * Math.PI * f0) / 48000;
      const env = 0.25 + 0.75 * Math.pow(Math.max(0, Math.sin(2 * Math.PI * 1.7 * t)), 0.7);
      let voc = 0.0;
      for (let h = 1; h <= 10; h++) {
        const fh = h * f0;
        const form1 = Math.exp(-Math.pow((fh - 720) / 260, 2));
        const form2 = 0.7 * Math.exp(-Math.pow((fh - 1650) / 380, 2));
        voc += ((0.18 + form1 + form2) / h) * Math.sin(h * ph);
      }
      voc *= 0.22 * env;
      // Wide stereo accompaniment chords
      const accL = 0.18 * Math.sin(2 * Math.PI * 110 * t) + 0.11 * Math.sin(2 * Math.PI * 330 * t);
      const accR = 0.18 * Math.sin(2 * Math.PI * 110 * t + 0.9) + 0.11 * Math.cos(2 * Math.PI * 440 * t);
      rawL[i] = voc + accL;
      rawR[i] = voc + accR;
    }
    const copyL = new Float32Array(rawL);
    const copyR = new Float32Array(rawR);
    const off = await runFile(copyL, copyR, 48000);
    const whole = await runFile(copyL, copyR, 48000, 10);
    let segmentDiff = 0;
    for (let i = 0; i < n; i++) segmentDiff = Math.max(segmentDiff, Math.abs(off.aL[i] - whole.aL[i]));
    assert(segmentDiff < 1e-4, `Vocals depend on segment length: ${segmentDiff}`);
    assert(off.aL.length === n && isAllFinite(off.aL) && isAllFinite(off.bL), "Offline Sep output invalid");
    const vocRms = rmsOf(off.aL);
    const accRms = rmsOf(off.bL);
    assert(vocRms > 0.005 && accRms > 0.005, `Sep stems too quiet: voc=${vocRms} acc=${accRms}`);

    // Direct stem sum complement verification on returned buffers (skipping first 256 samples of causal edge)
    let maxReturnedCompErr = 0;
    for (let i = 256; i < n - 256; i++) {
      const eL = Math.abs(off.aL[i] + off.bL[i] - rawL[i]);
      const eR = Math.abs(off.aR[i] + off.bR[i] - rawR[i]);
      if (eL > maxReturnedCompErr) maxReturnedCompErr = eL;
      if (eR > maxReturnedCompErr) maxReturnedCompErr = eR;
    }
    assert(off.maxComplementErr < 1e-5, `Worker complement error >= 1e-5: ${off.maxComplementErr}`);
    assert(maxReturnedCompErr < 1e-5, `Returned stem complement error >= 1e-5: ${maxReturnedCompErr}`);

    return {
      ...live,
      vocRms: +vocRms.toFixed(4),
      accRms: +accRms.toFixed(4),
      workerCompErr: +off.maxComplementErr.toExponential(2),
      returnedCompErr: +maxReturnedCompErr.toExponential(2),
      offlineRtf: off.rtf,
    };
  });

  // 5b. End-to-End Voice Lock TSE (`tse_base_16k_wgpu_b8_fp32.onnx` + real `campp_192.onnx`)
  await runCase("e2e_voice_lock_tse_16k_b8", async () => {
    const camResp = await fetch("/.bench_models/campp_192.onnx");
    assert(camResp.ok, `Failed to fetch campp_192.onnx (${camResp.status})`);
    const camBuf = await camResp.arrayBuffer();
    const { CamppEncoderWeb, l2NormalizeEmbedding } = await import("../../audio/tse_web.js");
    const ortMod = await import("../../vendor/ort/ort.webgpu.bundle.min.mjs");
    ortMod.env.wasm.wasmPaths = new URL("../../vendor/ort/", import.meta.url).href;
    const campp = await CamppEncoderWeb.create(ortMod, camBuf, { wasmThreads: 2 });
    const enrolWav = makeSynthSpeechLike(2.5, 16000, { amp: 0.25, noiseAmp: 0.005 });
    const emb = await campp.encode16k(enrolWav);
    assert(emb.length === 192 && isAllFinite(emb), "CAM++ 192-dim embedding invalid");
    const norm = Math.sqrt(emb.reduce((a, v) => a + v * v, 0));
    assert(Math.abs(norm - 1.0) < 1e-3, `CAM++ embedding not unit-norm: ${norm}`);
    await campp.close();

    const { live } = await runRealtimeAudioPipeline({
      modelId: "tse_base_16k_b8",
      mode: "voice_lock",
      durationMs: 1600,
    });
    assert(live.rtf < 0.85, `TSE B8 WebGPU RTF too high: ${live.rtf}`);

    await wClient.rpc({ type: "set_tse_voiceprint", embedding: l2NormalizeEmbedding(emb), modeSign: 1.0 });
    const mixL = makeSynthSpeechLike(1.0, 16000, { amp: 0.28, noiseAmp: 0.02 });
    const mixR = new Float32Array(mixL);
    const keepOut = await runFile(mixL, mixR, 16000);
    await wClient.rpc({ type: "set_tse_mode", modeSign: -1.0 });
    const muteOut = await runFile(mixL, mixR, 16000);
    assert(isAllFinite(keepOut.aL) && isAllFinite(muteOut.aL), "TSE Keep/Mute non-finite");
    let diffSq = 0;
    for (let i = 0; i < keepOut.aL.length; i++) {
      const d = keepOut.aL[i] - muteOut.aL[i];
      diffSq += d * d;
    }
    const kmDiffRms = Math.sqrt(diffSq / keepOut.aL.length);
    assert(kmDiffRms > 1e-3, `Keep(+1) and Mute(-1) produced identical output (diff=${kmDiffRms})`);
    await wClient.rpc({ type: "clear_tse_voiceprint" });

    return {
      ...live,
      camppNorm: +norm.toFixed(4),
      keepRms: +rmsOf(keepOut.aL).toFixed(4),
      muteRms: +rmsOf(muteOut.aL).toFixed(4),
      keepVsMuteDiffRms: +kmDiffRms.toFixed(4),
      offlineRtf: keepOut.rtf,
    };
  });

  await wClient.rpc({ type: "unload" });
  wClient.worker.terminate();

  // 6. Side Panel HTML Clean Load & Interactive UI Verification
  await runCase("sidepanel_ui_clean_load", async () => {
    const stage = document.getElementById("stage");
    const iframe = document.createElement("iframe");
    const consoleErrors = [];
    const pageErrors = [];

    const loadedPromise = new Promise((resolve, reject) => {
      iframe.onload = () => resolve();
      iframe.onerror = (e) => reject(e);
    });
    iframe.src = "../../sidepanel/sidepanel.html";
    stage.appendChild(iframe);
    await loadedPromise;

    const w = iframe.contentWindow;
    const d = iframe.contentDocument;
    w.addEventListener("error", (e) => pageErrors.push(e.message || String(e)));
    w.addEventListener("unhandledrejection", (e) => pageErrors.push(String(e.reason || e)));
    const origErr = w.console.error;
    w.console.error = (...args) => {
      consoleErrors.push(args.map(String).join(" "));
      origErr.apply(w.console, args);
    };

    if (d.fonts?.ready) await d.fonts.ready;
    await new Promise((r) => setTimeout(r, 250));

    // Check images loaded cleanly
    const imgs = Array.from(d.querySelectorAll("img"));
    assert(imgs.length > 0, "No images in sidepanel");
    for (const img of imgs) {
      assert(img.complete && img.naturalWidth > 0, `Broken image asset: ${img.src}`);
    }

    // Check visualizer canvas + key elements
    const canvas = d.getElementById("wave-canvas");
    assert(canvas && canvas.width > 0 && canvas.height > 0, "Waveform canvas did not initialize");
    assert(d.getElementById("btn-reset-state"), "Reset State button missing");
    assert(d.getElementById("inp-dev-url"), "Dev server URL input missing");
    assert(d.getElementById("sandbox-drop"), "Local Sandbox drop zone missing");

    // Exercise all 4 mode tabs + honest TSAD label switching in Voice Lock
    const tabs = Array.from(d.querySelectorAll(".mode-tab"));
    assert(tabs.length === 4, `Expected 4 mode tabs, got ${tabs.length}`);
    for (const tab of tabs) tab.click();

    // Switch to Voice Lock tab & verify honest TSAD LED label for Keep / Mute / Neutral
    tabs.find((t) => t.dataset.mode === "voice_lock").click();
    const tsadLabelEl = d.getElementById("tse-tsad-label");
    d.querySelector('.seg-btn[data-tse-mode="1"]').click();
    assert(tsadLabelEl.textContent === "Target Speaker Active", `Keep label wrong: ${tsadLabelEl.textContent}`);
    d.querySelector('.seg-btn[data-tse-mode="-1"]').click();
    assert(tsadLabelEl.textContent === "Output Voice Activity", `Mute label wrong: ${tsadLabelEl.textContent}`);
    d.querySelector('.seg-btn[data-tse-mode="0"]').click();
    assert(tsadLabelEl.textContent === "Output Voice Activity", `Neutral label wrong: ${tsadLabelEl.textContent}`);

    // Open Model Drawer and verify catalog renders
    d.getElementById("btn-drawer").click();
    await new Promise((r) => setTimeout(r, 100));
    const modelItems = d.querySelectorAll(".model-item");
    assert(modelItems.length >= 4, `Expected >=4 catalog models in drawer, got ${modelItems.length}`);

    assert(pageErrors.length === 0, `Sidepanel page errors: ${JSON.stringify(pageErrors)}`);
    assert(consoleErrors.length === 0, `Sidepanel console errors: ${JSON.stringify(consoleErrors)}`);

    return {
      imagesLoaded: imgs.length,
      canvasDims: `${canvas.width}x${canvas.height}`,
      modeTabs: tabs.length,
      drawerModels: modelItems.length,
      consoleErrors: 0,
      pageErrors: 0,
    };
  });

  // Clean up test cache cleanly
  await clearAllCachedModels();

  const allPassed = results.every((r) => r.pass);
  await fetch("/result", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ allPassed, envInfo, results }),
  });
}

runSuite().catch(async (err) => {
  await fetch("/result", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      allPassed: false,
      fatalError: String(err?.stack || err),
      results: [],
    }),
  });
});
