"""Convert a HarmoChrono ONNX graph to a Core ML ML Program and check it against ONNX Runtime.

The ONNX graph is translated to PyTorch with onnx2torch (same graph, no re-implementation),
traced, and converted with coremltools. Recurrent state stays as explicit inputs and outputs,
exactly as in the ONNX graph, so a host feeds the state outputs back on the next call.

    python integrations/coreml/convert.py --onnx model.onnx --out out/ --name SepBase48k

Tested with coremltools 9.0, torch 2.7.0, onnx2torch 1.5.15 on macOS (Apple silicon).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import onnxruntime as ort
import torch
import coremltools as ct
from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY, register_torch_op
from onnx2torch import convert as onnx_to_torch

AUDIO_INPUTS = {"m_in_ri", "s_in_ri", "m_apply_ri", "s_apply_ri", "x_in_ri", "x_apply_ri", "rope_cos", "rope_sin"}


def fill_omitted_clip_bounds(proto: onnx.ModelProto) -> None:
    """onnx2torch reads an omitted optional Clip bound ("") as a tensor name; make bounds explicit."""
    for node in proto.graph.node:
        if node.op_type != "Clip":
            continue
        ins = list(node.input)
        while ins and ins[-1] == "":
            ins.pop()
        for idx, val in ((1, -np.inf), (2, np.inf)):
            if idx < len(ins) and ins[idx] == "":
                name = f"{node.name or 'clip'}_bound{idx}"
                proto.graph.initializer.append(onnx.numpy_helper.from_array(np.array(val, np.float32), name))
                ins[idx] = name
        del node.input[:]
        node.input.extend(ins)


def register_missing_torch_ops() -> None:
    """onnx2torch emits torch.greater/less and resolve_conj; coremltools 9.0 lacks those names."""
    reg = _TORCH_OPS_REGISTRY.name_to_func_mapping
    for alias, target in (("greater", "gt"), ("less", "lt"), ("greater_equal", "ge"), ("less_equal", "le")):
        if alias not in reg and target in reg:
            reg[alias] = reg[target]

    def _identity(context, node):  # no-ops on real tensors
        context.add(context[node.inputs[0]], node.name)

    missing = [n for n in ("resolve_conj", "resolve_neg") if n not in reg]
    if missing:
        register_torch_op(_identity, torch_alias=missing)


def make_feeds(shapes: dict[str, list[int]], n: int, seed: int = 0) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    feeds = []
    for k in range(n):
        f = {}
        for name, shape in shapes.items():
            if name.startswith("rope_"):
                half = shape[-1]
                pos = (k * shape[0] + np.arange(shape[0]))[:, None]
                ang = pos * 10000.0 ** (-np.arange(half) / half)
                f[name] = (np.cos(ang) if name == "rope_cos" else np.sin(ang)).astype(np.float32)
            elif name.startswith("kv_valid"):
                f[name] = np.ones(shape, np.float32)
            else:
                scale = 0.05 if name in AUDIO_INPUTS else 0.1
                f[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
        feeds.append(f)
    return feeds


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    ref, test = ref.astype(np.float64).ravel(), test.astype(np.float64).ravel()
    return float(10 * np.log10(np.sum(ref**2) / max(np.sum((ref - test) ** 2), 1e-30)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--precision", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    ap.add_argument("--target", default="iOS18", help="coremltools minimum deployment target")
    args = ap.parse_args()

    proto = onnx.load(str(args.onnx))
    in_names = [i.name for i in proto.graph.input]
    out_names = [o.name for o in proto.graph.output]
    shapes = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in proto.graph.input}
    if any(d <= 0 for s in shapes.values() for d in s):
        raise SystemExit("Only fixed-shape graphs are supported")

    fill_omitted_clip_bounds(proto)
    register_missing_torch_ops()
    module = onnx_to_torch(proto).eval()
    feeds = make_feeds(shapes, 8)
    example = tuple(torch.from_numpy(feeds[0][n]) for n in in_names)
    with torch.no_grad():
        traced = torch.jit.trace(module, example, check_trace=False)

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    refs = [sess.run(out_names, f) for f in feeds]
    args.out.mkdir(parents=True, exist_ok=True)

    for prec in args.precision:
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name=n, shape=shapes[n], dtype=np.float32) for n in in_names],
            outputs=[ct.TensorType(name=n, dtype=np.float32) for n in out_names],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT32 if prec == "fp32" else ct.precision.FLOAT16,
            minimum_deployment_target=getattr(ct.target, args.target),
        )
        mlmodel.short_description = f"HarmoChrono {args.name} ({prec}) converted from {args.onnx.name}"
        path = args.out / f"{args.name}_{prec}.mlpackage"
        mlmodel.save(str(path))
        # Parity on the CPU so the check is deterministic; per-unit numbers come from bench.py.
        cpu = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
        worst = min(
            snr_db(r[i], np.asarray(cpu.predict(f)[out_names[i]]))
            for f, r in zip(feeds, refs)
            for i in range(2)  # the two spectral outputs
        )
        print(f"{path}: worst output SNR vs ONNX Runtime = {worst:.1f} dB")


if __name__ == "__main__":
    main()
