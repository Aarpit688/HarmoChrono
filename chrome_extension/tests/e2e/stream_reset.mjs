// Deterministic regression: a tab navigation/reset can arrive while WebGPU
// awaits a stereo result. Exercise the real worker with a deferred stepBlock.
import assert from "node:assert/strict";
import { StereoSepWeb } from "../../audio/stereo_sep_web.js";
import { getModelEntry } from "../../models/model_registry.js";

globalThis.self = globalThis;
globalThis.navigator ??= { hardwareConcurrency: 4 };
const replies = [];
self.postMessage = msg => replies.push(msg);
const spec = getModelEntry("sep_base_48k_b8");
const length = spec.blockFrames * spec.hop;
let resolveStep;
let busy = false;
const invalidMutations = [];
const stream = {
  blockF: spec.blockFrames,
  isBlockStateCarry: true,
  reset() { if (busy) invalidMutations.push("reset"); },
  async close() { if (busy) invalidMutations.push("close"); },
  async stepBlock(left, right) {
    busy = true;
    await new Promise(resolve => { resolveStep = resolve; });
    busy = false;
    return { vocL: left, vocR: right, accL: left, accR: right };
  }
};
StereoSepWeb.create = async () => stream;
await import("../../workers/inference_worker.js");
let reqId = 0;
const send = (type, fields = {}) => self.onmessage({data:{type, reqId:++reqId, ...fields}});
const load = () => send("load_model", {modelId:spec.id, spec, bytes:new Uint8Array(2)});
const outputs = [];
const port = {postMessage:msg => outputs.push(msg.inputFrame)};
const feed = inputFrame => port.onmessage({data:{
  type:"block_in", inputFrame, sampleRate:48000,
  left:new Float32Array(length), right:new Float32Array(length),
}});
const tick = () => new Promise(resolve => setTimeout(resolve,0));
await load();
await send("attach_worklet_port", {port});
feed(0);
assert(busy, JSON.stringify(replies));
feed(length);
const resetting = send("reset");
await tick();
resolveStep();
await resetting;
await tick();
feed(2*length);
await tick();
assert.deepEqual(replies.filter(x=>x.type==="worker_error" || x.ok===false),[]);
assert.deepEqual(invalidMutations,[]);
assert.deepEqual(outputs,[]);
assert(busy);
resolveStep();
await tick();
assert.deepEqual(outputs,[2*length]);
feed(3*length);
const stopping = send("unload");
await tick();
resolveStep();
await stopping;
await tick();
assert.deepEqual(invalidMutations,[]);
assert.deepEqual(outputs,[2*length]);
assert.deepEqual(replies.filter(x=>x.type==="worker_error" || x.ok===false),[]);
console.log("PASS stereo reset, discard stale output, resume and unload");
