"""FP32 fixtures for the MLFF4x projection feeding the native MLFF2x graph."""
import argparse
import json
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("--rgb", default="../quality.f32")
parser.add_argument("--label", default="coarse-project")
args = parser.parse_args()
graph = "../mean-only.onnx"
input_name = "/mlff4x/Concat_7_output_0"
output_name = "/mlff4x/conv_out/Relu_output_0"
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.add_session_config_entry("session.intra_op.allow_spinning", "0")


def extract(tag, names, outputs):
    file = f"{args.label}-{tag}.onnx"
    onnx.utils.extract_model(graph, file, names, outputs)
    return ort.InferenceSession(file, options, providers=["CPUExecutionProvider"]), file


rgb = np.memmap(args.rgb, mode="r", dtype=np.float32).reshape(-1, 1, 3, 256, 448)
producer, _ = extract("producer", ["img"], [input_name])
with open(f"{args.label}-input.f32", "wb") as out:
    for frame in rgb:
        producer.run(None, {"img": frame})[0].tofile(out)
inputs = np.memmap(f"{args.label}-input.f32", mode="r", dtype=np.float32).reshape(-1, 1, 131, 64, 112)
coarse, _ = extract("reference", [input_name], [output_name])
tail, filename = extract("tail-reference", ["img", input_name], ["alpha"])
with open(f"{args.label}-reference.f32", "wb") as feature_file, open(f"{args.label}-tail.f32", "wb") as mask_file:
    for feature, frame in zip(inputs, rgb):
        coarse.run(None, {input_name: feature})[0].tofile(feature_file)
        tail.run(None, {input_name: feature, "img": frame})[0].tofile(mask_file)
timing = []
for index in range(180):
    before = perf_counter_ns()
    frame = index % len(rgb)
    tail.run(None, {input_name: inputs[frame], "img": rgb[frame]})
    timing.append((perf_counter_ns() - before) / 1e6)
print(json.dumps({"frames": len(rgb), "nodes": len(onnx.load(filename).graph.node),
                  "p50_ms": float(np.percentile(timing, 50)), "p95_ms": float(np.percentile(timing, 95)),
                  "max_ms": max(timing)}))
