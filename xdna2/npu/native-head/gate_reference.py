"""FP32 fixture at the ungated MLFF2 features and the attention logits."""
import json
import sys
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

paths = [f"/mlff2x/dwconvs.{i}/Relu_output_0" for i in range(3)]
paths.append("/mlff2x/conv_atten/conv_atten.1/_conv/Conv_output_0")
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
rgb = np.memmap("../quality.f32", dtype=np.float32, mode="r").reshape(-1, 1, 3, 256, 448)


def extract(filename, inputs, outputs):
    onnx.utils.extract_model("../mean-only.onnx", filename, inputs, outputs)
    return ort.InferenceSession(filename, options, providers=["CPUExecutionProvider"])


attention = "--attention" in sys.argv
if not attention:
    producer = extract("gate-producer.onnx", ["img"], paths)
    with open("gate-input.f32", "wb") as file:
        for color in rgb:
            for feature in producer.run(paths, {"img": color}):
                feature.tofile(file)

fixture = np.memmap("gate-input.f32", dtype=np.float32, mode="r").reshape(-1, 1, 70, 128, 224)
if attention:
    paths = paths[:3]
stem = "attention" if attention else "gate"
tail = extract(f"{stem}-tail-reference.onnx", [*paths, "img"], ["alpha"])
limits = (0, 32, 64, 67, 70)
inputs = [{**{name: one[:, limits[i]:limits[i + 1]] for i, name in enumerate(paths)}, "img": color}
          for one, color in zip(fixture, rgb)]
with open(f"{stem}-tail-reference.f32", "wb") as file:
    for feed in inputs:
        tail.run(None, feed)[0].tofile(file)
elapsed = []
for i in range(180):
    start = perf_counter_ns()
    tail.run(None, inputs[i % len(inputs)])
    elapsed.append((perf_counter_ns() - start) / 1e6)
print(json.dumps({"source_frames": len(fixture), "nodes": len(onnx.load(f"{stem}-tail-reference.onnx").graph.node), "p50_ms": float(np.percentile(elapsed, 50)),
                  "p95_ms": float(np.percentile(elapsed, 95)), "max_ms": max(elapsed)}))
