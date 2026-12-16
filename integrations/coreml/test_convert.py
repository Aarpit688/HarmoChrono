"""Checks the two converter workarounds on a tiny graph (omitted Clip bound, Greater)."""
import sys

import numpy as np
import pytest

ct = pytest.importorskip("coremltools")
torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnx2torch")
pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Core ML prediction needs macOS")

from onnx import TensorProto, helper  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from convert import fill_omitted_clip_bounds, register_missing_torch_ops  # noqa: E402


def tiny_graph():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    lo = helper.make_tensor("lo", TensorProto.FLOAT, [], [0.1])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])
    nodes = [
        helper.make_node("Clip", ["x", "lo", ""], ["c"], name="clip"),  # max omitted
        helper.make_node("Greater", ["x", "zero"], ["g"]),
        helper.make_node("Cast", ["g"], ["gf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["c", "gf"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "tiny", [x], [y], initializer=[lo, zero])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_tiny_graph_converts_and_matches():
    from onnx2torch import convert as onnx_to_torch

    proto = tiny_graph()
    fill_omitted_clip_bounds(proto)
    register_missing_torch_ops()
    module = onnx_to_torch(proto).eval()
    x = np.linspace(-1, 1, 8, dtype=np.float32)[None]
    traced = torch.jit.trace(module, (torch.from_numpy(x),), check_trace=False)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=x.shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="y", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    expected = np.where(x > 0, np.maximum(x, 0.1), 0.0)
    np.testing.assert_allclose(ml.predict({"x": x})["y"], expected, atol=1e-6)
