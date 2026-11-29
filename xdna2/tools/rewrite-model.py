"""Static, mathematically equivalent PP-MattingV2 rewrites for Vitis AI."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, shape_inference


def attrs(node):
    return {item.name: h.get_attribute_value(item) for item in node.attribute}


class Rewriter:
    def __init__(self, model, resize, mean, pool, prefixes):
        self.model = shape_inference.infer_shapes(model, data_prop=True)
        self.graph = self.model.graph
        self.resize, self.mean, self.pool = resize, mean, pool
        self.prefixes = prefixes
        self.shapes = {value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
                       for value in (*self.graph.input, *self.graph.value_info, *self.graph.output)}
        self.constants = {tensor.name: nh.to_array(tensor) for tensor in self.graph.initializer}
        for node in self.graph.node:
            if node.op_type == "Constant" and "value" in attrs(node):
                self.constants[node.output[0]] = nh.to_array(attrs(node)["value"])
        self.edits = Counter()

    def constant(self, name, value, dtype=None):
        self.graph.initializer.append(nh.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def node(self, op, inputs, output, name, **kwargs):
        return h.make_node(op, inputs, [output], name=name, **kwargs)

    def transform_axis(self, source, output, shape, axis, matrix, name):
        """Dense linear mixing along a static axis as 1×1 convolution."""
        n, c, height, width = shape
        if axis == 2:
            order, packed_height = [0, 2, 1, 3], c * width
            new_shape = [n, matrix.shape[0], c, width]
            channels = height
        else:
            order, packed_height = [0, 3, 1, 2], c * height
            new_shape = [n, matrix.shape[0], c, height]
            channels = width
        inverse = list(np.argsort(order))
        shape1 = self.constant(name+"/pack_shape", [n, channels, packed_height, 1], np.int64)
        shape2 = self.constant(name+"/unpack_shape", new_shape, np.int64)
        weights = self.constant(name+"/kernel", matrix[:, :, None, None], np.float32)
        return [
            self.node("Transpose", [source], name+"/transpose", name+"/transpose", perm=order),
            self.node("Reshape", [name+"/transpose", shape1], name+"/packed", name+"/pack"),
            self.node("Conv", [name+"/packed", weights], name+"/mixed", name+"/conv", kernel_shape=[1, 1]),
            self.node("Reshape", [name+"/mixed", shape2], name+"/unpacked", name+"/unpack"),
            self.node("Transpose", [name+"/unpacked"], output, name+"/restore", perm=inverse),
        ]

    @staticmethod
    def bilinear(in_size, out_size):
        row = np.arange(out_size)
        pos = np.clip((row + 0.5) * (in_size / out_size) - 0.5, 0, in_size - 1)
        low = pos.astype(int)
        high = np.minimum(low + 1, in_size - 1)
        coeff = np.zeros((out_size, in_size), np.float32)
        coeff[row, low] = 1 - (pos - low)
        coeff[row, high] += pos - low
        return coeff

    def replace(self, node):
        if not node.input:
            return [node]
        name = node.name
        source, output = node.input[0], node.output[0]
        shape = self.shapes.get(source, ())
        if node.op_type == "Resize" and len(shape) == 4 and all(shape):
            dest = self.shapes[output]
            if shape == dest:
                self.edits["identity Resize"] += 1
                return [self.node("Identity", [source], output, name)]
            settings = attrs(node)
            if (settings.get("mode") != b"linear" or
                    settings.get("coordinate_transformation_mode") != b"half_pixel" or
                    shape[:2] != dest[:2]):
                return [node]
            if self.resize in ("dpp-conv", "dpp-conv-size") and name.startswith("/dpp/"):
                self.edits["DPP Resize as Conv"] += 1
                midway = name+"/height"
                return (self.transform_axis(source, midway, shape, 2, self.bilinear(shape[2], dest[2]), name+"/h")
                        + self.transform_axis(midway, output, (*shape[:2], dest[2], shape[3]), 3,
                                              self.bilinear(shape[3], dest[3]), name+"/w"))
            if self.resize in ("scales", "dpp-conv") and all(b % a == 0 for a, b in zip(shape, dest)):
                self.edits["Resize with static scales"] += 1
                scale = self.constant(name+"/scale", np.array(dest) / shape, np.float32)
                return [self.node("Resize", [source, "", scale], output, name, **settings)]
        if (node.op_type == "ReduceMean" and self.mean != "original" and len(shape) == 4 and all(shape)
                and (not self.prefixes or any(name.startswith(prefix) for prefix in self.prefixes))
                and attrs(node) == {"axes": [1], "keepdims": 1}):
            self.edits["ReduceMean as " + self.mean] += 1
            channels = shape[1]
            if self.mean == "conv":
                kernel = self.constant(name+"/kernel", np.full((1, channels, 1, 1), 1.0 / channels, np.float32))
                return [self.node("Conv", [source, kernel], output, name, kernel_shape=[1, 1])]
            if self.mean == "sum":
                axes = self.constant(name+"/axes", [1], np.int64)
                scale = self.constant(name+"/divisor", 1.0 / channels, np.float32)
                return [
                    self.node("ReduceSum", [source, axes], name+"/sum", name+"/sum", keepdims=1),
                    self.node("Mul", [name+"/sum", scale], output, name),
                ]
            if self.mean == "last":
                reduction = [self.node("ReduceMean", [name+"/nhwc"], name+"/reduced", name, axes=[3], keepdims=1)]
            else:
                factor = next(k for k in (16, 12, 8, 6, 4, 3, 2, 1) if channels % k == 0)
                pool = [self.node("AveragePool", [name+"/nhwc"], name+"/pool-first" if factor != channels else name+"/reduced",
                                  name+"/first", kernel_shape=[1, factor], strides=[1, factor])]
                if factor != channels:
                    pool.append(self.node("AveragePool", [name+"/pool-first"], name+"/reduced", name+"/second",
                                          kernel_shape=[1, channels//factor], strides=[1, channels//factor]))
                reduction = pool
            return [
                self.node("Transpose", [source], name+"/nhwc", name+"/transpose", perm=[0, 2, 3, 1]),
                *reduction,
                self.node("Transpose", [name+"/reduced"], output, name+"/restore", perm=[0, 3, 1, 2]),
            ]
        if node.op_type == "MatMul" and self.pool and "/attn/" not in name:
            left, right = node.input
            if left in self.constants and len(self.shapes.get(right, ())) == 4:
                self.edits["adaptive pooling as Conv"] += 1
                return self.transform_axis(right, output, self.shapes[right], 2, self.constants[left], name)
            if right in self.constants and len(shape) == 4:
                self.edits["adaptive pooling as Conv"] += 1
                return self.transform_axis(left, output, shape, 3, self.constants[right].T, name)
        return [node]

    def run(self):
        original = list(self.graph.node)
        rewritten = [replacement for node in original for replacement in self.replace(node)]
        used = {name for node in rewritten for name in node.input}
        del self.graph.node[:]
        self.graph.node.extend(node for node in rewritten if node.op_type != "Constant" or node.output[0] in used)
        initializers = [tensor for tensor in self.graph.initializer if tensor.name in used]
        del self.graph.initializer[:]
        self.graph.initializer.extend(initializers)
        self.model = shape_inference.infer_shapes(self.model, data_prop=True)
        onnx.checker.check_model(self.model, full_check=True)
        return self.model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resize", choices=["sizes", "scales", "dpp-conv", "dpp-conv-size"], default="sizes")
    parser.add_argument("--mean-conv", action="store_true")
    parser.add_argument("--mean-mode", choices=["original", "conv", "sum", "last", "pool"], default="original")
    parser.add_argument("--mean-prefix", action="append", default=[])
    parser.add_argument("--adaptive-pool-conv", action="store_true")
    args = parser.parse_args()
    rewriter = Rewriter(onnx.load(args.source), args.resize, "conv" if args.mean_conv else args.mean_mode, args.adaptive_pool_conv, args.mean_prefix)
    model = rewriter.run()
    onnx.save(model, args.output)
    print(dict(rewriter.edits), len(model.graph.node))


if __name__ == "__main__":
    main()
