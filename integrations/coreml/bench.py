"""Time one model call per hop/block: ONNX Runtime CPU vs a converted Core ML package.

Times the model call only (no STFT, resampling or device I/O), with fixed random inputs.
`harmochrono bench` times the whole streaming step, so its numbers are higher.

    python integrations/coreml/bench.py --onnx model.onnx
    python integrations/coreml/bench.py --onnx model.onnx --mlpackage out/SepBase48k_fp32.mlpackage --units cpu
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import make_feeds  # noqa: E402

UNITS = {"cpu": "CPU_ONLY", "gpu": "CPU_AND_GPU", "ne": "CPU_AND_NE", "all": "ALL"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True, type=Path, help="graph, for input shapes and the ONNX Runtime run")
    ap.add_argument("--mlpackage", type=Path, help="time this Core ML package instead of ONNX Runtime")
    ap.add_argument("--units", default="cpu", choices=sorted(UNITS))
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op threads")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--frames", type=int, default=6000)
    args = ap.parse_args()

    proto = onnx.load(str(args.onnx), load_external_data=False)
    shapes = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in proto.graph.input}
    out_names = [o.name for o in proto.graph.output]
    frames = next(s[1] for n, s in shapes.items() if n.endswith("_in_ri"))
    budget_ms = 10.0 * frames
    feeds = make_feeds(shapes, 16)

    t0 = time.perf_counter()
    if args.mlpackage:
        import coremltools as ct

        model = ct.models.MLModel(str(args.mlpackage), compute_units=getattr(ct.ComputeUnit, UNITS[args.units]))
        predict = model.predict
        label = f"Core ML {args.mlpackage.name} units={UNITS[args.units]}"
    else:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(args.onnx), so, providers=["CPUExecutionProvider"])
        predict = lambda f: sess.run(out_names, f)
        label = f"ONNX Runtime CPU {args.onnx.name} threads={args.threads}"
    load_s = time.perf_counter() - t0

    for i in range(args.warmup):
        predict(feeds[i % len(feeds)])
    times = np.empty(args.frames)
    for i in range(args.frames):
        f = feeds[i % len(feeds)]
        t = time.perf_counter()
        predict(f)
        times[i] = (time.perf_counter() - t) * 1000

    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    print(f"{label}: load {load_s:.1f} s")
    print(
        f"  per {budget_ms:.0f} ms call: mean={times.mean():.2f} p50={p50:.2f} p95={p95:.2f} p99={p99:.2f}"
        f" max={times.max():.1f} ms | RTF={times.mean() / budget_ms:.3f}"
        f" | over budget={(times > budget_ms).sum()}/{args.frames}"
    )


if __name__ == "__main__":
    main()
