"""Prepare FP32 fixtures at the three depthwise outputs of MLFF4x."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

NAMES = [f"/mlff4x/dwconvs.{i}/Relu_output_0" for i in range(3)]
CHANNELS = (64, 64, 3)
FRONT_NAMES = ("/backbone/features.1/relu/Relu_output_0", "/mlff8x/conv_out/Relu_output_0")
FRONT_SHAPES = ((1, 64, 64, 112), (1, 64, 32, 56))
COARSE = "/mlff4x/conv_out/Relu_output_0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb", type=Path, default=Path("../quality.f32"))
    parser.add_argument("--label", default="coarse-attention")
    parser.add_argument("--front", action="store_true")
    parser.add_argument("--stem-high", action="store_true")
    parser.add_argument("--mlff8", action="store_true")
    parser.add_argument("--mlff8-projection", action="store_true")
    parser.add_argument("--mlff8-front", action="store_true")
    parser.add_argument("--mlff16", action="store_true")
    parser.add_argument("--mlff16-front", action="store_true")
    parser.add_argument("--mlff32", action="store_true")
    parser.add_argument("--mlff32-front", action="store_true")
    parser.add_argument("--dpp-tail", action="store_true")
    parser.add_argument("--dpp-mlp", action="store_true")
    parser.add_argument("--dpp-attention", action="store_true")
    parser.add_argument("--dpp-pool", action="store_true")
    parser.add_argument("--dpp-neck", action="store_true")
    parser.add_argument("--backbone-tail", action="store_true")
    args = parser.parse_args()
    args.dpp_neck = args.dpp_neck or args.backbone_tail
    args.dpp_pool = args.dpp_pool or args.dpp_neck
    args.dpp_attention = args.dpp_attention or args.dpp_pool
    args.dpp_mlp = args.dpp_mlp or args.dpp_attention
    args.dpp_tail = args.dpp_tail or args.dpp_mlp
    args.mlff32_front = args.mlff32_front or args.dpp_tail
    args.mlff32 = args.mlff32 or args.mlff32_front
    args.mlff16_front = args.mlff16_front or args.mlff32
    args.mlff16 = args.mlff16 or args.mlff16_front
    args.mlff8_front = args.mlff8_front or args.mlff16
    args.mlff8 = args.mlff8 or args.mlff8_front
    args.mlff8 = args.mlff8 or args.mlff8_projection
    args.stem_high = args.stem_high or args.mlff8
    args.front = args.front or args.stem_high
    names = list(FRONT_NAMES) if args.front else NAMES
    shapes = FRONT_SHAPES if args.front else [(1, c, 64, 112) for c in CHANNELS]
    if args.stem_high:
        names, shapes = names[1:], shapes[1:]
    if args.mlff8:
        names = [f"/mlff8x/dwconvs.{i}/Relu_output_0" for i in range(3)]
        shapes = [(1, 96, 32, 56)] * 3
        if args.mlff8_projection:
            names, shapes = ["/mlff8x/Concat_7_output_0"], [(1, 288, 32, 56)]
        if args.mlff8_front:
            names = ["/backbone/features.3/Concat_output_0", "/mlff16x/conv_out/Relu_output_0",
                     "/dpp/conv_out/Relu_output_0"]
            shapes = [(1, 256, 32, 56), (1, 96, 16, 28), (1, 256, 4, 7)]
        if args.mlff16:
            inputs16 = [f"/mlff16x/dwconvs.{i}/Relu_output_0" for i in range(3)]
            names = [names[0], *inputs16, names[2]]
            shapes = [shapes[0], *([(1, 128, 16, 28)] * 3), shapes[2]]
        if args.mlff16_front:
            inputs16 = ["/backbone/features.5/Concat_output_0", "/mlff32x/conv_out/Relu_output_0", names[-1]]
            names = [names[0], *inputs16]
            shapes = [shapes[0], (1, 512, 16, 28), (1, 128, 8, 14), shapes[-1]]
        if args.mlff32:
            inputs32 = [f"/mlff32x/dwconvs.{i}/Relu_output_0" for i in range(2)]
            names = [*names[:2], *inputs32, names[-1]]
            shapes = [*shapes[:2], (1, 256, 8, 14), (1, 256, 8, 14), shapes[-1]]
            inputs16 = names[1:]
        if args.mlff32_front:
            inputs32 = ["/backbone/features.7/Concat_output_0", names[-1]]
            names = [*names[:2], *inputs32]
            shapes = [*shapes[:2], (1, 1024, 8, 14), shapes[-1]]
            inputs16 = names[1:]
        if args.dpp_tail:
            mid = "/dpp/conv_mid/_conv/Conv_output_0"
            residuals = [f"/dpp/pp2.{i}/pp2.{i}.1/transformer_blocks.0/Add_1_output_0" for i in (2, 1, 0)]
            if args.dpp_mlp:
                residuals = [f"/dpp/pp2.{i}/pp2.{i}.1/transformer_blocks.0/Add_output_0" for i in (2, 1, 0)]
            pool_outputs = [f"/dpp/pp2.{i}/pp2.{i}.0/MatMul_1_output_0" for i in (2, 1, 0)]
            grid_inputs = pool_outputs if args.dpp_attention else residuals
            grid_shapes = [(1, 256, i, i) for i in (6, 4, 2)]
            dpp_inputs = [mid] if args.dpp_pool else [mid, *grid_inputs]
            names = [*names[:-1], *dpp_inputs]
            shapes = [*shapes[:-1], (1, 256, 4, 7), *([] if args.dpp_pool else grid_shapes)]
            inputs32 = names[2:]
            inputs16 = names[1:]
    original_model = "../mean-only.onnx"
    source_model = original_model
    producer_names = names
    if args.dpp_neck:
        # DPP consumes a separately supplied stem tap while the rest of the graph uses
        # the native RGB stem. Keeping an alias preserves that coverage in the FP32 slice.
        stem = "/backbone/features.1/relu/Relu_output_0"
        alias = "dpp_backbone_stem"
        heads = 2 if args.backbone_tail else 3
        producer_names = [*names[:heads], stem]
        names = [*names[:heads], alias]
        shapes = [*shapes[:heads], (1, 64, 64, 112)]
        graph = onnx.load(original_model)
        pool = next(n for n in graph.graph.node if n.name == "/dpp/pp1/AveragePool")
        if pool.input[0] != stem:
            raise ValueError("Unexpected DPP stem input")
        pool.input[0] = alias
        graph.graph.input.append(onnx.helper.make_tensor_value_info(alias, onnx.TensorProto.FLOAT, shapes[-1]))
        source_model = f"{args.label}-dpp-boundary.onnx"
        onnx.save(graph, source_model)
        dpp_inputs = inputs32 = inputs16 = names
    rgb = np.memmap(args.rgb, mode="r", dtype=np.float32).reshape(-1, 1, 3, 256, 448)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    def extract(tag, inputs, outputs, model=source_model):
        path = f"{args.label}-{tag}.onnx"
        onnx.utils.extract_model(model, path, inputs, outputs)
        return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"]), path

    producer, _ = extract("producer", ["img"], producer_names, original_model)
    tail, path = extract("tail", ["img", *names], ["alpha"])
    boundary = ["img", *names] if args.front else names
    coarse, _ = extract("coarse", boundary, [COARSE])
    if args.front:
        front, _ = extract("branches", boundary, NAMES)
    if args.mlff8:
        mlff8, _ = extract("mlff8", names, [FRONT_NAMES[1]])
    if args.mlff8_front:
        outputs = [f"/mlff8x/dwconvs.{i}/Relu_output_0" for i in range(3)]
        upstream, _ = extract("mlff8-branches", names, outputs)
    if args.mlff16:
        output16, _ = extract("mlff16", inputs16, ["/mlff16x/conv_out/Relu_output_0"])
    with (open(f"{args.label}-input.f32", "wb") as feature_file,
          open(f"{args.label}-reference.f32", "wb") as reference):
        for image in rgb:
            values = producer.run(None, {"img": image})
            feed = dict(zip(names, values))
            if args.front:
                feed["img"] = image
            for value in values:
                value.tofile(feature_file)
            coarse.run(None, feed)[0].tofile(reference)
    sizes = [int(np.prod(shape)) for shape in shapes]
    data = np.memmap(f"{args.label}-input.f32", mode="r", dtype=np.float32).reshape(-1, sum(sizes))
    splits = np.cumsum(sizes[:-1])
    feeds = [{"img": image, **{name: chunk.reshape(shape)
                             for name, chunk, shape in zip(names, np.split(frame, splits), shapes)}}
             for image, frame in zip(rgb, data)]
    if args.front:
        with open(f"{args.label}-branches.f32", "wb") as reference:
            for feed in feeds:
                for activity in front.run(None, feed):
                    activity.tofile(reference)
    if args.mlff8:
        with open(f"{args.label}-project.f32", "wb") as reference:
            for feed in feeds:
                mlff8.run(None, {name: feed[name] for name in names})[0].tofile(reference)
    if args.mlff8_front:
        with open(f"{args.label}-upstream.f32", "wb") as reference:
            for feed in feeds:
                for value in upstream.run(None, {name: feed[name] for name in names}):
                    value.tofile(reference)
    if args.mlff16:
        with open(f"{args.label}-project16.f32", "wb") as reference:
            for feed in feeds:
                output16.run(None, {key: feed[key] for key in inputs16})[0].tofile(reference)
    if args.mlff16_front:
        dw16, _ = extract("mlff16-branches", inputs16, [f"/mlff16x/dwconvs.{i}/Relu_output_0" for i in range(3)])
        with open(f"{args.label}-upstream16.f32", "wb") as reference:
            for feed in feeds:
                for activity in dw16.run(None, {key: feed[key] for key in inputs16}):
                    activity.tofile(reference)
    if args.mlff32:
        output32, _ = extract("mlff32", inputs32, ["/mlff32x/conv_out/Relu_output_0"])
        with open(f"{args.label}-project32.f32", "wb") as reference:
            for feed in feeds:
                output32.run(None, {key: feed[key] for key in inputs32})[0].tofile(reference)
    if args.mlff32_front:
        output_branches32, _ = extract("mlff32-branches", inputs32,
                                       [f"/mlff32x/dwconvs.{i}/Relu_output_0" for i in range(2)])
        with open(f"{args.label}-upstream32.f32", "wb") as reference:
            for feed in feeds:
                for value in output_branches32.run(None, {key: feed[key] for key in inputs32}):
                    value.tofile(reference)
    if args.dpp_tail:
        dpp, _ = extract("dpp-tail", dpp_inputs, ["/dpp/conv_out/Relu_output_0"])
        with open(f"{args.label}-dpp.f32", "wb") as reference:
            for feed in feeds:
                dpp.run(None, {key: feed[key] for key in dpp_inputs})[0].tofile(reference)
    if args.dpp_mlp:
        for tag, name in (("mlp-activation", "mlp/act/Clip_output_0"), ("mlp-residual", "Add_1_output_0")):
            outputs = [f"/dpp/pp2.{i}/pp2.{i}.1/transformer_blocks.0/{name}" for i in (2, 1, 0)]
            block, _ = extract(tag, dpp_inputs, outputs)
            with open(f"{args.label}-{tag}.f32", "wb") as reference:
                for feed in feeds:
                    for value in block.run(None, {key: feed[key] for key in dpp_inputs}):
                        value.tofile(reference)
    if args.dpp_attention:
        for tag, outputs in (("attention", residuals), ("adaptive", pool_outputs)):
            block, _ = extract(tag, dpp_inputs, outputs)
            with open(f"{args.label}-{tag}.f32", "wb") as reference:
                for feed in feeds:
                    for value in block.run(None, {key: feed[key] for key in dpp_inputs}):
                        value.tofile(reference)
    if args.dpp_neck:
        neck, _ = extract("mid", dpp_inputs, [mid])
        with open(f"{args.label}-mid.f32", "wb") as reference:
            for feed in feeds:
                neck.run(None, {key: feed[key] for key in dpp_inputs})[0].tofile(reference)
    if args.backbone_tail:
        source_name = "/backbone/features.5/Concat_output_0"
        target_name = "/backbone/features.7/Concat_output_0"
        stdc, _ = extract("stdc", [source_name], [target_name], original_model)
        with open(f"{args.label}-backbone.f32", "wb") as reference:
            for feed in feeds:
                stdc.run(None, {source_name: feed[source_name]})[0].tofile(reference)
    result = []
    for feed in feeds:
        tail.run(None, feed)
    for i in range(180):
        start = perf_counter_ns()
        tail.run(None, feeds[i % len(feeds)])
        result.append((perf_counter_ns() - start) / 1e6)
    print(json.dumps({"nodes": len(onnx.load(path).graph.node), "frames": len(feeds),
                      "p50_ms": np.percentile(result, 50), "p95_ms": np.percentile(result, 95)}))


if __name__ == "__main__":
    main()
