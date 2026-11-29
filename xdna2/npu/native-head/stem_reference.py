"""FP32 reference for the image plus coarse MLFF4x input boundary."""
import argparse
import json
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("--rgb", default="../quality.f32")
parser.add_argument("--coarse", default="mlff2x-low-input.f32")
parser.add_argument("--label", default="stem")
args = parser.parse_args()
coarse_name = "/mlff4x/conv_out/Relu_output_0"
path = f"{args.label}-tail-reference.onnx"
onnx.utils.extract_model("../mean-only.onnx", path, ["img", coarse_name], ["alpha"])
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
rgb = np.memmap(args.rgb, mode="r", dtype=np.float32).reshape(-1, 1, 3, 256, 448)
coarse = np.memmap(args.coarse, mode="r", dtype=np.float32).reshape(-1, 1, 32, 64, 112)
if len(rgb) == 0 or len(rgb) != len(coarse):
    raise ValueError("Expected matching nonempty datasets")
feeds = [{"img": color, coarse_name: low} for color, low in zip(rgb, coarse)]
with open(f"{args.label}-tail-reference.f32", "wb") as output:
    for feed in feeds:
        session.run(None, feed)[0].tofile(output)
elapsed = []
for i in range(180):
    before = perf_counter_ns()
    session.run(None, feeds[i % len(feeds)])
    elapsed.append((perf_counter_ns() - before) / 1e6)
print(json.dumps({"frames": len(feeds), "nodes": len(onnx.load(path).graph.node),
                  "p50_ms": float(np.percentile(elapsed, 50)), "p95_ms": float(np.percentile(elapsed, 95)),
                  "max_ms": max(elapsed)}))
