"""Four-thread FP32 CPU reference on the same tail inputs used by the NPU."""
import json
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

feature_name = "/mlff2x/conv_out/Relu_output_0"
onnx.utils.extract_model("../mean-only.onnx", "tail-reference.onnx", [feature_name, "img"], ["alpha"])
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
session = ort.InferenceSession("tail-reference.onnx", options, providers=["CPUExecutionProvider"])
features = np.memmap("low.f32", mode="r", dtype=np.float32).reshape(-1, 1, 16, 128, 224)
rgb = np.memmap("../quality.f32", mode="r", dtype=np.float32).reshape(-1, 1, 3, 256, 448)
assert len(features) == len(rgb)
frames = [{feature_name: low, "img": image} for low, image in zip(features, rgb)]
with open("tail-cpu.f32", "wb") as out:
    for frame in frames:
        session.run(None, frame)[0].tofile(out)
times = []
for i in range(180):
    begin = perf_counter_ns()
    session.run(None, frames[i % len(frames)])
    times.append((perf_counter_ns() - begin) / 1e6)
print(json.dumps({"frames": len(times), "p50_ms": float(np.percentile(times, 50)),
                  "p95_ms": float(np.percentile(times, 95)), "max_ms": max(times)}))
