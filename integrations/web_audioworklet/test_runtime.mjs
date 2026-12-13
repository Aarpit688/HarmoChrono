// node --test test_runtime.mjs. Runs on CPU, with no browser or ONNX dependency.
import test from "node:test";
import assert from "node:assert/strict";
import {createFFT, HarmoChronoWeb, audioMetadata} from "./harmochrono_web.js";

function session(rate, blockF, correction) {
  const bins = rate === 16000 ? 321 : 1025;
  const shape = [1, blockF, bins, 2];
  const outputs = blockF > 1 ? ["delta_ri", "out_conv_0", "out_k_cache_0"] : ["delta_ri"];
  return {
    inputNames: ["x_in_ri", "x_apply_ri", "rope_cos", "rope_sin"],
    inputMetadata: {x_in_ri: {shape}, x_apply_ri: {shape}},
    outputNames: outputs,
    async run(x) {
      return {delta_ri: {data: Float32Array.from(x.x_apply_ri.data, x => correction * x)}};
    }
  };
}
const ort = {Tensor: class {
  constructor(_t, data, dims) { this.data = data; this.dims = dims; }
}};

for (const n of [2048,640]) {
  test("complex transform " + n, () => {
    const fft = createFFT(n);
    const a = Float64Array.from({length:n}, (_,k) => Math.sin(k * .985) + Math.cos(k * .41));
    const b = Float64Array.from({length:n}, (_,k) => Math.sin(k * .2) - Math.cos(k * .14));
    const re = a.slice(), im = b.slice();
    fft(re,im);
    for (let k = 0; k < n; k++) {
      let sr = 0, si = 0;
      for (let j = 0; j < n; j++) {
        const theta = -2 * Math.PI * j * k / n;
        const c = Math.cos(theta), s = Math.sin(theta);
        sr += c*a[j] - s*b[j];
        si += c*b[j] + s*a[j];
      }
      assert.ok(Math.hypot(re[k]-sr,im[k]-si) < 1e-8);
    }
    fft(re,im,true);
    for (let i = 0; i < n; i++) assert.ok(Math.hypot(re[i]-a[i],im[i]-b[i]) < 1e-11);
  });
}

for (const rate of [48000,16000]) {
  for (const frames of [1,64]) {
    for (const la of [1,2]) {
      test([rate,frames,la].join("/") + " length, delay and nonzero correction", async () => {
        const fft = rate === 16000 ? 640 : 2048;
        const hop = rate / 100;
        const meta = {sample_rate:rate, n_fft:fft, hop_length:hop, n_bands:rate===16000?30:46,
                      lookahead_frames:la, block_frames:frames};
        const model = new HarmoChronoWeb(session(rate,frames,-.75),ort,{},meta);
        assert.equal(model.algorithmicDelaySamples,fft-hop+hop*la);
        if (rate===16000) assert.ok(model.invEnv.every(v=>Math.abs(v-2/3)<1e-6));
        for (const len of [0,1,hop-3,hop,hop*3+5,hop*68+37]) {
          const x = Float32Array.from({length:len},(_,k)=>Math.sin(.31*k)*.35);
          if (len) { x[0] = .5; x[len-1] = -.5; }
          const z = await model.processBuffer(x);
          assert.equal(z.audio.length,x.length);
          assert.equal(z.audioSec,x.length/rate);
          assert.ok(z.audio.every((v,k)=>Math.abs(v-x[k]*.25)<1e-6));
        }
        await model.close();
      });
    }
  }
}

test("v1 fallback and malformed geometry", () => {
  const legacy = new HarmoChronoWeb(session(48000,1,0),ort);
  assert.equal(legacy.algorithmicDelaySamples,2528);
  assert.throws(()=>new HarmoChronoWeb(session(16000,1,0),ort), /shape/);
  assert.throws(()=>new HarmoChronoWeb(session(16000,1,0),ort,{}, {sample_rate:16000}), /Incomplete/);
  assert.throws(()=>new HarmoChronoWeb(session(48000,1,0),ort,{n_bands:30}), /n_bands/);
  assert.throws(()=>new HarmoChronoWeb(session(48000,1,0),ort,{lookahead_frames:-1}), /lookahead/);
  assert.throws(()=>audioMetadata(Uint8Array.of(114,33)), /Truncated/);
  assert.throws(()=>audioMetadata(Uint8Array.of(114,255)), /Invalid/);
  assert.throws(()=>createFFT(480), /FFT/);
});
