"""Save input features for the native mlff2x projection and verify the FP32 reference."""
import json
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

MODEL = "../mean-only.onnx"
SOURCE = "/mlff2x/Concat_7_output_0"
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.add_session_config_entry("session.intra_op.allow_spinning", "0")


def session(path, inputs, outputs):
    onnx.utils.extract_model(MODEL, path, inputs, outputs)
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


rgb = np.memmap("../quality.f32", mode="r", dtype=np.float32).reshape(-1, 1, 3, 256, 448)
producer = session("projection-producer.onnx", ["img"], [SOURCE])
with open("projection-input.f32", "wb") as out:
    for frame in rgb:
        producer.run(None, {"img": frame})[0].tofile(out)
features = np.memmap("projection-input.f32", mode="r", dtype=np.float32).reshape(-1, 1, 67, 128, 224)
tail = session("projection-tail-reference.onnx", [SOURCE, "img"], ["alpha"])
inputs = [{SOURCE: hidden, "img": color} for hidden, color in zip(features, rgb)]
with open("projection-tail-reference.f32", "wb") as out:
    for frame in inputs:
        tail.run(None, frame)[0].tofile(out)
elapsed = []
for i in range(180):
    start = perf_counter_ns()
    tail.run(None, inputs[i % len(inputs)])
    elapsed.append((perf_counter_ns() - start) / 1e6)
print(json.dumps({"source_frames": len(features), "p50_ms": float(np.percentile(elapsed, 50)),
                  "p95_ms": float(np.percentile(elapsed, 95)), "max_ms": max(elapsed)}))
