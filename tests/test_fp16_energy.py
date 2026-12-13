"""Regression tests for high-energy FFT bins in mixed precision streaming exports."""
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("torch")


@pytest.mark.parametrize("frames", [1, 64])
def test_large_fft_coefficients_remain_finite(frames):
    from harmochrono.modeling_torch import _half_graph

    t, h = onnx.TensorProto, onnx.helper
    shape = [1, frames, 3]
    inputs = [h.make_tensor_value_info(k, t.FLOAT, shape) for k in ("re", "im")]
    out = h.make_tensor_value_info("magnitude", t.FLOAT, shape)
    constants = [h.make_tensor(name, t.FLOAT, [], [x]) for name, x in (("two", 2), ("eps", 1e-8))]
    ops = [
        ("Pow", ["re", "two"], "real_energy"),
        ("Pow", ["im", "two"], "imag_energy"),
        ("Add", ["real_energy", "imag_energy"], "power"),
        ("Add", ["power", "eps"], "safe_power"),
        ("Sqrt", ["safe_power"], "norm"),
        ("Mul", ["norm", "two"], "magnitude"),
    ]
    graph = h.make_graph(
        [h.make_node(op, args, [key], name="op_" + key) for op, args, key in ops],
        "spectral_norm", inputs, [out], constants,
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    half = _half_graph(model)
    onnx.checker.check_model(half, full_check=True)
    nodes = {n.name: n for n in half.graph.node}
    # CPU optimizations can conceal a redundant FP16 round trip. Check the
    # graph edges before running the fixture on the actual runtime.
    for child, index, parent in (
        ("power", 0, "real_energy"), ("power", 1, "imag_energy"),
        ("safe_power", 0, "power"), ("norm", 0, "safe_power"),
    ):
        assert nodes["op_" + child].input[index] == nodes["op_" + parent].output[0]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    engine = ort.InferenceSession(half.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    real = np.tile(np.array([305, 1024, 200], dtype="f"), (1, frames, 1))
    imag = np.tile(np.array([0, 1, 200], dtype="f"), (1, frames, 1))
    result, = engine.run(None, {"re": real, "im": imag})
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, 2 * np.hypot(real, imag), rtol=1e-3)
