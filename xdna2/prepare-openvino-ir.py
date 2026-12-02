#!/usr/bin/env python3
"""Prepare the static PP-MattingV2 CPU graph for packaging."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openvino as ov
from openvino import opset13 as ops


def check_ports(model):
    if len(model.inputs) != 1 or len(model.outputs) != 1:
        raise ValueError("Expected one input and one output")
    for port, expected in ((model.input(), (1, 3, 256, 448)), (model.output(), (1, 1, 256, 448))):
        if port.element_type != ov.Type.f32 or not port.partial_shape.is_static or tuple(port.shape) != expected:
            raise ValueError(f"Expected FP32 {expected}, found {port.element_type} {port.partial_shape}")


def is_identity_resize(node):
    # With half-pixel coordinates, sizes equal to the full input dimensions give
    # (x + .5) / 1 - .5 == x along each axis. A rounded scale could give the
    # same output dimensions without being exactly one, so only accept sizes.
    attrs = node.get_attributes()
    sizes = node.input_value(1).node
    return (
        node.get_type_info().version_id == "opset11"
        and node.get_input_size() == 2
        and sizes.get_type_name() == "Constant"
        and attrs["shape_calculation_mode"] == "sizes"
        and attrs["coordinate_transformation_mode"] == "half_pixel"
        and attrs["mode"] == "linear_onnx"
        and not attrs["antialias"]
        and not any(attrs["pads_begin"])
        and not any(attrs["pads_end"])
        and list(sizes.data) == list(node.input_value(0).shape)
    )


def fold_shape_arithmetic(node):
    # Only small integer shape tensors reach evaluate. In particular, never
    # evaluate a Convert/Multiply/Subtract chain used to decompress INT8 weights.
    integer = (ov.Type.i32, ov.Type.i64)
    inputs = node.input_values()
    outputs = node.outputs()
    if any(v.node.get_type_name() != "Constant" or v.element_type not in integer for v in inputs):
        return False
    if any(v.element_type not in integer or not v.partial_shape.is_static or math.prod(v.shape) > 64
           for v in (*inputs, *outputs)):
        return False
    values = [ov.Tensor(v.element_type, v.shape) for v in outputs]
    if not node.evaluate(values, [ov.Tensor(v.node.data) for v in inputs]):
        return False
    for output, value in zip(outputs, values):
        output.replace(ops.constant(value.data).output(0))
    return True


def simplify(model):
    removed_resize = 0
    folded_shape = 0
    folded_reshape = 0
    for node in model.get_ordered_ops():
        kind = node.get_type_name()
        if kind == "ShapeOf" and node.input_value(0).partial_shape.is_static:
            output = node.output(0)
            dims = np.asarray(node.input_value(0).shape, dtype=output.element_type.to_dtype())
            output.replace(ops.constant(dims).output(0))
            folded_shape += 1
        elif kind in {"Concat", "Subtract", "Broadcast", "Divide", "VariadicSplit"}:
            folded_shape += int(fold_shape_arithmetic(node))
        elif kind == "Interpolate" and node.input_value(0).partial_shape.is_static and is_identity_resize(node):
            node.output(0).replace(node.input_value(0))
            removed_resize += 1
    # After releasing the old graph traversal, dead ShapeOf consumers no longer
    # count towards the number of users of a bias or a depthwise kernel.
    for node in model.get_ordered_ops():
        if node.get_type_name() != "Reshape" or node.input_value(1).node.get_type_name() != "Constant":
            continue
        source = node.input_value(0)
        dest = node.output(0)
        if not dest.partial_shape.is_static:
            continue
        if source.partial_shape == dest.partial_shape:
            dest.replace(source)
        elif (source.node.get_type_name() == "Constant" and source.element_type == ov.Type.f32
              and len(source.target_inputs) == 1):
            # Biases and depthwise kernels. Only change their dimensions.
            dest.replace(ops.constant(source.node.data.reshape(tuple(dest.shape))).output(0))
        else:
            continue
        folded_reshape += 1
    model.validate_nodes_and_infer_types()
    return removed_resize, folded_shape, folded_reshape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_onnx", type=Path)
    parser.add_argument("output_xml", type=Path)
    args = parser.parse_args()
    xml = args.output_xml
    if xml.suffix != ".xml" or args.input_onnx.suffix.lower() != ".onnx":
        parser.error("Expected INPUT.onnx OUTPUT.xml")
    model = ov.Core().read_model(args.input_onnx)
    check_ports(model)
    input_names, output_names = model.input().names, model.output().names
    removed_resize, folded_shape, folded_reshape = simplify(model)
    check_ports(model)
    model.input().set_names(input_names)
    model.output().set_names(output_names)

    xml.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=xml.parent) as directory:
        staged = Path(directory) / xml.name
        # Serialize as-is, preserving F32 weights and the ONNX frontend's low-precision graph.
        ov.serialize(model, staged, staged.with_suffix(".bin"), "IR_V11")
        staged.with_suffix(".bin").replace(xml.with_suffix(".bin"))
        staged.replace(xml)
    print(f"Prepared {xml}: {removed_resize} identity resizes, {folded_shape} shape operators "
          f"and {folded_reshape} reshapes removed")


if __name__ == "__main__":
    main()
