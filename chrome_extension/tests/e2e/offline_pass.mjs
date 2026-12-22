// Local files are sent in segments. The joined output must not depend on the segment length,
// must line up with the input and must have the expected length. Runs without model weights.
import assert from "node:assert/strict";
import { OfflinePass } from "../../audio/offline_pass.js";
import { getModelEntry } from "../../models/model_registry.js";

// Stands in for a model: the documented delay, plus a one-pole filter whose state exposes a reset or a skipped block.
class FakeStream {
  constructor(spec, { stereo = false } = {}) {
    this.isBlockStateCarry = true;
    this.stereo = stereo;
    this.delay = spec.nFft - spec.hop + spec.lookaheadFrames * spec.hop;
    this.length = spec.blockFrames * spec.hop;
    this._emitFlags = new Array(spec.blockFrames).fill(true);
  }
  reset() {
    this.lines = [new Float32Array(this.delay), new Float32Array(this.delay)];
    this.state = 0;
  }
  _delayed(x, c) {
    const line = new Float32Array(this.delay + x.length);
    line.set(this.lines[c]);
    line.set(x, this.delay);
    this.lines[c] = line.slice(x.length);
    return line.slice(0, x.length);
  }
  async stepBlock(l, r) {
    assert.equal(l.length, this.length);
    const L = this._delayed(l, 0);
    if (!this.stereo) {
      this._rawAlignedBlock = L;
      return L.map((v) => (this.state = 0.9 * this.state + 0.1 * v));
    }
    const R = this._delayed(r, 1);
    this._rawMAlignedBlock = L.map((v, i) => 0.5 * (v + R[i]));
    this._rawSAlignedBlock = L.map((v, i) => 0.5 * (v - R[i]));
    const voc = L.map((v, i) => 0.25 * (v + R[i]));
    return { vocL: voc, vocR: voc, accL: L.map((v, i) => v - voc[i]), accR: R.map((v, i) => v - voc[i]) };
  }
}

function signal(n, rate, phase = 0) {
  return Float32Array.from({ length: n }, (_, i) => 0.3 * Math.sin((2 * Math.PI * 220 * i) / rate + phase) + 0.1 * Math.sin((2 * Math.PI * 1733 * i) / rate));
}

async function run(id, left, right, rate, segments) {
  const spec = getModelEntry(id);
  const pass = new OfflinePass(new FakeStream(spec, { stereo: spec.kind === "sep" }), spec, rate);
  const parts = [];
  let from = 0;
  for (let i = 0; from < left.length; i++) {
    const to = Math.min(left.length, from + segments[i % segments.length]);
    parts.push(await pass.push(left.slice(from, to), right.slice(from, to), to === left.length));
    from = to;
  }
  const join = (key) => Float32Array.from(parts.flatMap((p) => [...p[key]]));
  return { aL: join("aL"), aR: join("aR"), bL: join("bL"), bR: join("bR"), err: pass.maxComplementErr, spec };
}

const maxDiff = (a, b, skip = 0) => {
  assert.equal(a.length, b.length);
  let d = 0;
  for (let i = skip; i < a.length - skip; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
};

for (const [id, rate] of [["se_base_48k_b8", 48000], ["sep_base_48k_b8", 48000], ["sep_base_48k_b8", 44100], ["se_base_16k_b8", 44100]]) {
  const n = Math.round(3.217 * rate);
  const left = signal(n, rate);
  const right = signal(n, rate, 0.7);
  const whole = await run(id, left, right, rate, [n]);
  const split = await run(id, left, right, rate, [Math.round(0.5 * rate), 1, 977, Math.round(0.21 * rate)]);
  const expected = Math.round((n * whole.spec.sampleRate) / rate);
  for (const key of ["aL", "aR", "bL", "bR"]) {
    assert.equal(whole[key].length, expected, `${id} ${rate} ${key} length`);
    // The resampler rounds its phase to 1/256 sample, so segment joins may differ slightly at other rates.
    const limit = rate === whole.spec.sampleRate ? 0 : 2e-3;
    assert(maxDiff(whole[key], split[key]) <= limit, `${id} ${rate} ${key} depends on segment length: ${maxDiff(whole[key], split[key])}`);
  }
  if (rate === whole.spec.sampleRate) {
    const original = whole.spec.kind === "sep" ? whole.aL.map((v, i) => v + whole.bL[i]) : whole.bL;
    const mono = left.map((v, i) => 0.5 * (v + right[i]));
    assert(maxDiff(original, whole.spec.kind === "sep" ? left : mono) < 1e-6, `${id} output is not aligned with the input`);
  }
  if (whole.spec.kind === "sep") assert(whole.err < 1e-6 && split.err < 1e-6);
}
console.log("PASS local files: same output for any segment length, aligned with the input");
