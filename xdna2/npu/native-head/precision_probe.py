"""Measure the rounding error of the native head arithmetic on the CPU reference."""
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

sys.path.insert(0, "..")
from quality import scores

source_name = "/mlff2x/conv_out/Relu_output_0"
shape = (-1, 1, 16, 128, 224)
fixture = np.memmap("low-public-input.f32", dtype=np.float32, mode="r").reshape(shape)
image = np.memmap("../public/quality.f32", dtype=np.float32, mode="r").reshape(-1, 1, 3, 256, 448)
expected = np.memmap("../public/reference.f32", dtype=np.float32, mode="r").reshape(-1, 256 * 448)
assert len(fixture) == len(image) == len(expected)

settings = ort.SessionOptions()
settings.intra_op_num_threads = 4
settings.inter_op_num_threads = 1


def bf16(array):
    bits = np.ascontiguousarray(array).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.view(np.float32)


def emulate(mode):
    model = onnx.load("tail-reference.onnx")
    if mode != "original":
        for weight in model.graph.initializer:
            if weight.data_type == TensorProto.FLOAT:
                weight.CopyFrom(numpy_helper.from_array(bf16(numpy_helper.to_array(weight)), weight.name))
    if mode == "weights-and-activations":
        nodes = list(model.graph.node)
        del model.graph.node[:]
        for node in nodes:
            if node.op_type in ("Resize", "Relu") or node.name == "/matting_head_mlff2x/conv_out/Conv":
                name = node.output[0]
                node.output[0] = name + "_float"
                model.graph.node.extend([
                    node,
                    helper.make_node("Cast", [node.output[0]], [name + "_bf16"], to=TensorProto.BFLOAT16),
                    helper.make_node("Cast", [name + "_bf16"], [name], to=TensorProto.FLOAT),
                ])
            else:
                model.graph.node.append(node)
    run = ort.InferenceSession(model.SerializeToString(), settings, providers=["CPUExecutionProvider"])
    return np.asarray([run.run(None, {source_name: bf16(low) if mode != "original" else low,
                                     "img": bf16(rgb) if mode != "original" else rgb})[0]
                       for low, rgb in zip(fixture, image)]).reshape(expected.shape)


for mode in ("original", "weights-and-input", "weights-and-activations"):
    got = emulate(mode)
    print(mode, scores(expected, got))
