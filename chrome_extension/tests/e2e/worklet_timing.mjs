// CPU-only regression for the timing contract in the production audio worklet.
// No weights, sound hardware or extension API required.
import assert from "node:assert/strict";

let Processor;
globalThis.sampleRate = 48000;
globalThis.currentFrame = 0;
globalThis.AudioWorkletProcessor = class {
  port = { postMessage() {} };
};
globalThis.registerProcessor = (_, ctor) => { Processor = ctor; };
await import("../../audio/worklet_processor.js");

for (const blockFrames of [4, 8]) {
  const blockSamples = blockFrames * 480;
  const prebufferSamples = 960;
  const node = new Processor({ processorOptions: { blockSamples, prebufferSamples } });
  const input = new Float32Array(128).fill(0.125);
  const output = new Float32Array(128);
  const pending = [];
  node.workerPort = {
    postMessage({ inputFrame, left, right, seq }) {
      assert.equal(inputFrame, seq * blockSamples);
      // Every other block arrives ~13 ms later than its predecessor.
      const delay = (seq % 2 ? 9 : 4) * 128;
      pending.push({ due: inputFrame + blockSamples + delay, inputFrame, left, right });
    },
  };
  node._onControlMessage({ type: "params", enabled: true });
  let first = null;
  for (globalThis.currentFrame = 0; currentFrame < 48000; globalThis.currentFrame += input.length) {
    if (pending.length && pending[0].due <= currentFrame) {
      const { inputFrame, left, right } = pending.shift();
      node._onWorkerMessage({ type: "block_out", inputFrame, aL:left, aR:right, bL:left, bR:right });
    }
    node.process([[input,input]], [[output,output]]);
    if (first === null && node.pipelineMs !== null) first = currentFrame;
    assert.equal(output[0], input[0]);
  }
  assert.equal(node.totalUnderruns, 0);
  const lead = first - blockSamples - 4 * 128;
  assert(lead >= prebufferSamples - 128 && lead <= prebufferSamples);
  assert.equal(node.pipelineMs, first * 1000 / sampleRate);
  node._onControlMessage({ type:"fail_safe" });
  assert.equal(node.pipelineMs, null);
  assert.equal(node.primed, false);
  node._onControlMessage({ type:"configure", blockSamples });
  assert.equal(node.failSafeActive, false);
  console.log("PASS B" + blockFrames + " with jitter, bypass and reset");
}
